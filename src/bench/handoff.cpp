#include "bench/handoff.h"

#include "bench/result_dump.h"
#include "bench/numa.h"
#include "bench/platform.h"
#include "bench/point.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

constexpr size_t kRing = 4096;        // 请求实例环：远大于 80 在途，复用安全
constexpr size_t kQueueCap = 4096;    // 单队列容量：最坏积压 80，留足裕量
constexpr size_t kPageBytes = 4096;
constexpr size_t kCensusStride = 101;
constexpr size_t kCensusChunk = 65536;

enum Phase : int { PH_WARMUP = 0, PH_RUN = 1, PH_DONE = 2 };

// 一个请求实例。在途期间归它的生产者/上层 worker/第 0 层 worker 依次使用；
// 结果写回本实例的 out 槽，只有完成它的 worker 消费，绝不复用仍在运行的槽。
struct HoTask {
    uint64_t seq;
    uint32_t local;          // qid - qid_begin
    uint32_t qid;
    int32_t initial_node;
    int32_t target_node;
    uint32_t entry;          // G 重排后的内部 id
    float entry_dist;        // 上层结束时到入口的距离（诊断 | 核对）
    int32_t upper_worker;
    int32_t l0_worker;
    uint8_t via_help;        // 初始任务是否由别的节点的空闲 worker 帮领
    uint8_t cont_remote;     // 实验九 S：续搜由异地空闲 worker 领取
    uint64_t t_pub;
    uint64_t t_up_start;
    uint64_t t_up_end;
    uint64_t t_dec;          // 7A：决策完成时刻
    uint64_t t_l0_start;
    uint64_t t_done;
    uint32_t action;         // 7A：1 交接, 2 原地
    uint32_t d_dec;          // 7A：决策瞬间目标续搜队列待领条数
    float w_pred_us;         // 7A：C 的预测 W（µs）
    float out_dist[16];
    uint32_t out_label[16];
};

class HoQueue {
  public:
    explicit HoQueue(size_t cap) : cap_(cap), buf_(cap, nullptr) {}
    bool push(HoTask* t) {
        std::lock_guard<std::mutex> g(m_);
        if (n_ == cap_) return false;
        buf_[(head_ + n_) % cap_] = t;
        ++n_;
        if (n_ > peak_) peak_ = n_;
        return true;
    }
    HoTask* pop() {
        std::lock_guard<std::mutex> g(m_);
        if (n_ == 0) return nullptr;
        HoTask* t = buf_[head_];
        head_ = (head_ + 1) % cap_;
        --n_;
        return t;
    }
    // 只查看当前队首（不改变队列）。与 pop_if 一起用于双队首比较：
    // 查看与成功领取在同一把队列锁下按队首指针校验；若查看与领取之间
    // 队首被并发领走，pop_if 返回 nullptr，调用方重新比较并重试。
    HoTask* peek() {
        std::lock_guard<std::mutex> g(m_);
        return n_ == 0 ? nullptr : buf_[head_];
    }
    HoTask* pop_if(HoTask* expect) {
        std::lock_guard<std::mutex> g(m_);
        if (n_ == 0 || buf_[head_] != expect) return nullptr;
        HoTask* t = buf_[head_];
        head_ = (head_ + 1) % cap_;
        --n_;
        return t;
    }
    size_t peak() {
        std::lock_guard<std::mutex> g(m_);
        return peak_;
    }
    // 7A：决策瞬间的待领条数。取同一把锁，读数与任何 push/pop 串行。
    size_t depth() {
        std::lock_guard<std::mutex> g(m_);
        return n_;
    }
    // 7A 标定：入队并在同一把锁下返回入队前待领条数（不含当前请求）。
    // 实验九修订：d_dec 是消费者会在 finish/diag 中读取的生产者字段。
    // 原实现由调用方在 push 返回、锁释放且任务已发布之后才写 d_dec，
    // 此时其他 worker 可能已经 pop 并读取，构成数据竞争。这里把写入
    // 移到同一临界区内、++n_ 发布之前；队列满时提前返回，不写字段。
    bool push_with_depth(HoTask* t, size_t* depth_before) {
        std::lock_guard<std::mutex> g(m_);
        if (n_ == cap_) return false;
        const size_t db = n_;
        if (depth_before != nullptr) *depth_before = db;
        t->d_dec = static_cast<uint32_t>(db);
        buf_[(head_ + n_) % cap_] = t;
        ++n_;
        if (n_ > peak_) peak_ = n_;
        return true;
    }
    char* data() { return reinterpret_cast<char*>(buf_.data()); }
    size_t bytes() const { return buf_.size() * sizeof(HoTask*); }

  private:
    std::mutex m_;
    size_t cap_, head_ = 0, n_ = 0, peak_ = 0;
    std::vector<HoTask*> buf_;
};

// ---- 领取规则 --------------------------------------------------
// 5C 只切换本轮两项规则；A/G2 走原 5B 领取序列（续搜优先、仅本地）。
enum class PickRule { ContFirst, BySeq };

struct LocalPick {
    HoTask* task = nullptr;
    bool from_cont = false;
};

// 本节点两条队列的本地选择。
//   ContFirst：5B 原规则，先 pop 续搜队列，再 pop 初始队列。
//   BySeq    ：先 peek 两个队首；只有一个非空时直接取它；都有任务时取
//              发布序号较小者（续搜沿用原请求序号）。查看->选择->领取
//              用 peek/pop_if 保证队首一致；并发竞争失败则重试。
LocalPick pop_local(HoQueue* initq, HoQueue* contq, PickRule rule,
                    size_t* retries) {
    if (rule == PickRule::ContFirst) {
        HoTask* t = contq->pop();
        if (t != nullptr) return {t, true};
        return {initq->pop(), false};
    }
    for (;;) {
        HoTask* c = contq->peek();
        HoTask* i = initq->peek();
        if (c == nullptr && i == nullptr) return {};
        HoTask* t = nullptr;
        bool from_cont = false;
        if (c == nullptr) {
            t = initq->pop_if(i);
        } else if (i == nullptr) {
            t = contq->pop_if(c);
            from_cont = true;
        } else if (c->seq <= i->seq) {
            // 序号在实例内唯一，等号只作确定性兜底：相等时续搜先领。
            t = contq->pop_if(c);
            from_cont = true;
        } else {
            t = initq->pop_if(i);
        }
        if (t != nullptr) return {t, from_cont};
        if (retries != nullptr) ++*retries;
    }
}

struct RemotePick {
    HoTask* task = nullptr;
    int node = -1;
};

// 空闲帮领：只探查其他三个节点的**初始**队列；每次成功只取一条。
// 每个 worker 独立的轮转游标：第 r 轮从远端序号 cursor 开始，探查
// {my_node+1, my_node+2, my_node+3} 的一个旋转顺序，至多三个队列；
// 一轮结束后 cursor 前进一位，使下一次探查从不同远端开始。
// 只按单队列加锁，绝不与本地队列锁同时持有。
RemotePick probe_remote(HoQueue* const initq[4], int my_node, size_t& cursor,
                        size_t& probes, size_t& rounds) {
    ++rounds;
    const size_t start = cursor % 3;
    cursor = (cursor + 1) % 3;
    for (size_t k = 0; k < 3; ++k) {
        const int nd = (my_node + 1 + static_cast<int>((start + k) % 3)) % 4;
        ++probes;
        HoTask* t = initq[nd]->pop();
        if (t != nullptr) return {t, nd};
    }
    return {};
}

// 实验九 S：空闲帮领续搜。先完整走 B 的路径（本地两队列、再帮领初始任务）；
// 只有这些都失败、worker 本应空转/退避时，才按固定循环次序探查其他三个
// 节点的**续搜**队列，每个节点至多一次，成功即停。每个 worker 独立轮转
// 起点，一轮结束（无论成败）后前进一位，使下一轮从下一目的地开始。
// 成功 pop 是唯一的所有权转移点，与本地消费者共用同一种多消费者安全出队。
RemotePick probe_remote_cont(HoQueue* const contq[4], int my_node,
                             size_t& cursor, size_t& probes) {
    const size_t start = cursor % 3;
    cursor = (cursor + 1) % 3;
    for (size_t k = 0; k < 3; ++k) {
        const int nd = (my_node + 1 + static_cast<int>((start + k) % 3)) % 4;
        ++probes;
        HoTask* t = contq[nd]->pop();
        if (t != nullptr) return {t, nd};
    }
    return {};
}

struct RegionCensus {
    size_t bytes = 0;
    long per_node[8] = {0};
    long sampled = 0;
    long failed = 0;
};

void sample_region(const char* base, size_t bytes, size_t stride_pages,
                   RegionCensus& rc) {
    rc.bytes = bytes;
    if (base == nullptr || bytes == 0) return;
    const size_t npages = (bytes + kPageBytes - 1) / kPageBytes;
    std::vector<void*> addrs;
    addrs.reserve((npages + stride_pages - 1) / stride_pages);
    for (size_t p = 0; p < npages; p += stride_pages)
        addrs.push_back(const_cast<char*>(base) + p * kPageBytes);
    for (size_t off = 0; off < addrs.size(); off += kCensusChunk) {
        const size_t m = std::min(kCensusChunk, addrs.size() - off);
        std::vector<void*> chunk(addrs.begin() + static_cast<std::ptrdiff_t>(off),
                                 addrs.begin() +
                                     static_cast<std::ptrdiff_t>(off + m));
        const std::vector<int> st = page_nodes_via_move_pages(chunk);
        for (int nd : st) {
            if (nd >= 0 && nd < 8) {
                ++rc.per_node[nd];
                ++rc.sampled;
            } else {
                ++rc.failed;
            }
        }
    }
}

std::string hist_json(const long per[8]) {
    std::string s = "[";
    for (int i = 0; i < 8; ++i) {
        if (i) s += ",";
        s += std::to_string(per[i]);
    }
    return s + "]";
}

std::string jesc2(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (c == '\n' || c == '\r' || c == '\t') { o += ' '; continue; }
        o += c;
    }
    return o;
}

// /proc/self/task/<tid>/stat 第 39 字段（processor）。
bool read_proc_cpu(int& out) {
    out = -1;
    const long tid = syscall(SYS_gettid);
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%ld/stat", tid);
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) return false;
    char buf[4096];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    if (n == 0) return false;
    buf[n] = '\0';
    char* rp = std::strrchr(buf, ')');
    if (rp == nullptr) return false;
    char* p = rp + 1;
    int idx = 0;
    while (*p != '\0') {
        while (*p == ' ') ++p;
        if (*p == '\0') break;
        char* e = p;
        while (*e != '\0' && *e != ' ') ++e;
        if (idx == 36) {
            out = std::atoi(p);
            return true;
        }
        ++idx;
        p = e;
    }
    return false;
}

inline bool index_seg_enabled(const hnswlib::HierarchicalNSW<float>& ix) {
#ifdef HNSW_SEG_LEVEL0
    return ix.segEnabled();
#else
    (void)ix;
    return false;
#endif
}

// G 重排 id -> 所属分区。与 level0RecordPtr 的段查找规则逐字一致。
int part_of(const hnswlib::HierarchicalNSW<float>& ix, uint32_t id) {
#ifdef HNSW_SEG_LEVEL0
    size_t p = 0;
    while (p + 1 < ix.segCount() && id >= ix.segAt(p + 1).new_start) ++p;
    return static_cast<int>(p);
#else
    (void)ix;
    (void)id;
    return -1;
#endif
}

uint64_t ns_between(uint64_t a, uint64_t b) { return b > a ? b - a : 0; }

}  // namespace

// 7A：冻结决策表（纯文本；见 handoff.h 的格式说明）。
bool load_decision_table(const std::string& path, HoDecisionTable& t,
                         std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "打不开决策表 " + path;
        return false;
    }
    HoDecisionTable nt;
    int nb = 0;
    std::string line;
    while (std::getline(f, line)) {
        const size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        std::istringstream ss(line);
        std::string tok;
        if (!(ss >> tok)) continue;
        if (tok == "delta_s_us") {
            if (!(ss >> nt.delta_s_us)) {
                err = "delta_s_us 解析失败";
                return false;
            }
        } else if (tok == "bucket") {
            size_t i = 0, lo = 0, hi = 0, n = 0;
            double w = 0.0;
            if (!(ss >> i >> lo >> hi >> w >> n) || i >= 4 || lo > hi) {
                err = "bucket 行非法: " + line;
                return false;
            }
            nt.b[i].lo = lo;
            nt.b[i].hi = hi;
            nt.b[i].w_us = w;
            nt.b[i].n = n;
            if (static_cast<int>(i) + 1 > nb) nb = static_cast<int>(i) + 1;
        } else {
            err = "未知字段 " + tok;
            return false;
        }
    }
    if (nb != 4) {
        err = "决策表必须有 4 档";
        return false;
    }
    nt.n_buckets = nb;
    nt.enabled = true;
    t = nt;
    return true;
}

HoResult run_handoff(hnswlib::HierarchicalNSW<float>& index,
                     const vecio::VecSet& queries,
                     const std::vector<int>& cpus,
                     const std::vector<int>& cpu_to_node,
                     const HoSpec& spec) {
    const bool check = (spec.kind == HoKind::Check);
    const bool stress = (spec.kind == HoKind::Stress);
    const bool diag = (spec.kind == HoKind::Diag);
    const bool perf_mode = (spec.kind == HoKind::Perf);
    const bool arm_a = (spec.arm == "A");
    const bool arm_g0 = (spec.arm == "G0");   // 5B 兼容臂（不运行）
    const bool arm_g1 = (spec.arm == "G1");   // 5B 兼容臂（不运行）
    const bool arm_g2 = (spec.arm == "G2");
    const bool arm_ord = (spec.arm == "G2-序");
    const bool arm_help = (spec.arm == "G2-帮");
    const bool arm_ordhelp = (spec.arm == "G2-序帮");
    const bool arm_c = (spec.arm == "C");     // 7A：看等待决定
    // 实验九：B = 7A 的 B（= G2-帮，逐字不变）；S = B + 空闲帮领异地续搜；
    // I0/I1 = 5C 原页交错索引上的整条搜索（I1 增加帮领初始任务）。
    const bool arm_b = (spec.arm == "B");
    const bool arm_s = (spec.arm == "S");
    const bool arm_i0 = (spec.arm == "I0");
    const bool arm_i1 = (spec.arm == "I1");
    if (!arm_a && !arm_g0 && !arm_g1 && !arm_g2 && !arm_ord && !arm_help &&
        !arm_ordhelp && !arm_c && !arm_b && !arm_s && !arm_i0 && !arm_i1)
        throw std::runtime_error("handoff: 未知臂 " + spec.arm);
    const bool queue_arm =
        arm_g1 || arm_g2 || arm_ord || arm_help || arm_ordhelp || arm_c ||
        arm_b || arm_s;
    const bool ordered = arm_ord || arm_ordhelp;   // 双队首按发布序号
    // B/S/I1 与 7A 的 A 都允许空闲 worker 帮领其他节点的初始任务。
    const bool help =
        arm_help || arm_ordhelp || arm_c || arm_a || arm_b || arm_s || arm_i1;
    const bool seg_arm =
        arm_a || arm_c || arm_g0 || arm_g1 || arm_g2 || arm_ord || arm_help ||
        arm_ordhelp || arm_b || arm_s;
    const PickRule pick_rule =
        ordered ? PickRule::BySeq : PickRule::ContFirst;
    if (spec.k == 0 || spec.k > 16)
        throw std::runtime_error("handoff: k 必须在 1..16");
    if (spec.threads == 0 || spec.threads % 4 != 0)
        throw std::runtime_error("handoff: threads 必须是 4 的正倍数");
    // queries 已是 qid_begin..qid_begin+count-1 的子集，local 下标从 0 起。
    if (spec.qid_count == 0 || spec.qid_count > queries.n)
        throw std::runtime_error("handoff: qid 子集越界");
    if (spec.inflight == 0 || spec.inflight > kRing / 2)
        throw std::runtime_error("handoff: inflight 非法");
    if (seg_arm && !index_seg_enabled(index))
        throw std::runtime_error("handoff: 该臂需要分段 G 索引");
    if ((arm_i0 || arm_i1) && index_seg_enabled(index))
        throw std::runtime_error("handoff: I0/I1 使用 5C 原页交错索引（非分段）");
    if (arm_c && !spec.decisions.enabled)
        throw std::runtime_error("handoff: C 臂需要冻结决策表");
    if (stress && (spec.qid_count == 0 || spec.warmup_requests != 0 ||
                   spec.stress_cycles < 2))
        throw std::runtime_error(
            "handoff-stress: 无预热、完整输入循环数 >= 2");
    if (!spec.order.empty()) {
        if (spec.order.size() != spec.qid_count)
            throw std::runtime_error("handoff: 发布顺序长度 != qid_count");
        std::vector<uint8_t> seen(spec.qid_count, 0);
        for (uint32_t v : spec.order) {
            if (v >= spec.qid_count || seen[v])
                throw std::runtime_error("handoff: 发布顺序不是排列");
            seen[v] = 1;
        }
    }

    const size_t nq = spec.qid_count;
    const size_t k = spec.k;
    const size_t threads = spec.threads;
    const size_t per_node_threads = threads / 4;
    const size_t warmup_total = (check || stress) ? 0 : spec.warmup_requests;
    const size_t after_warmup =
        check ? nq
              : (stress ? spec.stress_cycles * nq
                        : (diag ? spec.diag_cycles * nq : spec.timed_requests));
    const size_t total_requests = warmup_total + after_warmup;
    if (diag && spec.diag_cycles < 4)
        throw std::runtime_error("handoff: diag 至少记录 4 个完整输入循环");
    if (check && (nq == 0 || spec.warmup_requests != 0))
        throw std::runtime_error("handoff-check: 只跑一轮输入、无预热");

    std::vector<std::vector<int>> cpus_by_node(4);
    for (int c : cpus) {
        if (c < 0 || static_cast<size_t>(c) >= cpu_to_node.size()) continue;
        const int nd = cpu_to_node[static_cast<size_t>(c)];
        if (nd >= 0 && nd < 4) cpus_by_node[static_cast<size_t>(nd)].push_back(c);
    }
    std::vector<int> worker_cpu(threads), worker_node(threads);
    for (size_t t = 0; t < threads; ++t) {
        const size_t nd = t % 4;
        const size_t idx = t / 4;
        if (cpus_by_node[nd].size() < per_node_threads)
            throw std::runtime_error("handoff: node " + std::to_string(nd) +
                                     " CPU 数不足");
        worker_node[t] = static_cast<int>(nd);
        worker_cpu[t] = cpus_by_node[nd][idx];
    }

    HoResult r;
    r.arm = spec.arm;
    r.kind = check ? "check"
                   : (stress ? "stress" : (diag ? "diag" : "perf"));
    r.k = k;
    r.threads = threads;
    r.qid_begin = spec.qid_begin;
    r.qid_count = nq;
    r.inflight = spec.inflight;
    r.warmup_requests = warmup_total;
    r.timed_or_diag_requests = after_warmup;
    r.total_requests = total_requests;
    r.init_enq_by_node.assign(4, 0);
    r.cont_enq_by_node.assign(4, 0);
    r.cont_pop_by_node.assign(4, 0);
    r.init_pop_by_node.assign(4, 0);
    r.queue_peak.assign(8, 0);
    r.worker_node = worker_node;
    r.index_layout = index_seg_enabled(index) ? "segmented_mbind" : "interleave";
    r.seg_mbind_rc = index.placementLevel0MbindRc();
#ifdef HNSW_SEG_LEVEL0
    for (size_t p = 0; p < index.segCount(); ++p) {
        r.seg_node.push_back(index.segAt(p).node);
        r.seg_start.push_back(static_cast<long>(index.segAt(p).new_start));
        r.seg_count.push_back(static_cast<long>(index.segAt(p).count));
    }
#endif

    // 请求实例与队列。全部预分配：热路径不分配、不阻塞在入队。
    std::vector<HoTask> ring(kRing);
    std::unique_ptr<HoQueue> init_q[4];
    std::unique_ptr<HoQueue> cont_q[4];
    for (size_t n = 0; n < 4; ++n) {
        init_q[n].reset(new HoQueue(kQueueCap));
        cont_q[n].reset(new HoQueue(kQueueCap));
    }

    // 核对/诊断数组（正式计时路径不触碰）。
    std::vector<HoRouteRec> routes(check ? nq : 0);
    std::vector<uint8_t> c_pub, c_up_start, c_up_done, c_l0_start, c_comp,
        c_enq, c_pop;
    std::vector<NeighborResult> slots;
    std::vector<uint32_t> counts;
    if (check) {
        c_pub.assign(nq, 0);
        c_up_start.assign(nq, 0);
        c_up_done.assign(nq, 0);
        c_l0_start.assign(nq, 0);
        c_comp.assign(nq, 0);
        c_enq.assign(nq, 0);
        c_pop.assign(nq, 0);
        slots.assign(nq * k, NeighborResult{});
        counts.assign(nq, 0);
    }
    // 实验九 Stress：按请求实例（seq）而不是 qid 计数；输入循环可回绕，
    // 用于核对每个实例发布/上层/第 0 层/消费/入队/领取各恰好一次。
    std::vector<uint8_t> s_pub, s_up_start, s_up_done, s_l0_start, s_comp,
        s_consume, s_enq, s_pop;
    std::vector<uint32_t> s_qid_count;
    if (stress) {
        s_pub.assign(after_warmup, 0);
        s_up_start.assign(after_warmup, 0);
        s_up_done.assign(after_warmup, 0);
        s_l0_start.assign(after_warmup, 0);
        s_comp.assign(after_warmup, 0);
        s_consume.assign(after_warmup, 0);
        s_enq.assign(after_warmup, 0);
        s_pop.assign(after_warmup, 0);
        s_qid_count.assign(nq, 0);
    }
    std::vector<HoDiagRec> drec(diag ? after_warmup : 0);
    std::vector<uint32_t> n2o;
    if ((check || stress) && !spec.n2o.empty()) {
        std::ifstream f(spec.n2o, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("handoff: 打不开 n2o " + spec.n2o);
        const std::streamoff bytes = f.tellg();
        if (bytes <= 0 || bytes % 4 != 0)
            throw std::runtime_error("handoff: n2o 大小非法");
        n2o.resize(static_cast<size_t>(bytes / 4));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(n2o.data()), bytes);
        if (!f) throw std::runtime_error("handoff: 读 n2o 失败");
        if (n2o.size() != index.getCurrentElementCount())
            throw std::runtime_error("handoff: n2o 行数与索引元素数不符");
    }

    std::atomic<uint64_t> next_seq{0};
    std::atomic<uint64_t> done_count{0};
    std::atomic<uint64_t> inflight{0};
    std::atomic<uint64_t> peak_inflight{0};
    std::atomic<uint64_t> published{0};
    std::atomic<uint64_t> completed_total{0};
    std::atomic<uint64_t> completed_after_warmup{0};
    std::atomic<uint64_t> cont_enq_total{0};
    std::atomic<uint64_t> cont_pop_total{0};
    std::atomic<uint64_t> cross_total{0};
    std::atomic<uint64_t> same_total{0};
    std::atomic<uint64_t> act_inplace_total{0};
    std::atomic<uint64_t> act_handoff_total{0};
    std::atomic<uint64_t> cross_decisions_total{0};
    std::atomic<uint64_t> cross_handoff_total{0};
    std::atomic<uint64_t> cross_inplace_total{0};
    std::atomic<size_t> init_enq_by_node[4];
    std::atomic<size_t> cont_enq_by_node[4];
    std::atomic<size_t> cont_pop_by_node[4];
    std::atomic<size_t> init_pop_by_node[4];
    // 实验九 S：异地续搜成功矩阵 [帮领者节点*4 + 目标节点]。
    std::atomic<size_t> cont_success_matrix[16];
    for (size_t n = 0; n < 4; ++n) {
        init_enq_by_node[n].store(0);
        cont_enq_by_node[n].store(0);
        cont_pop_by_node[n].store(0);
        init_pop_by_node[n].store(0);
    }
    for (size_t n = 0; n < 16; ++n) cont_success_matrix[n].store(0);
    std::atomic<int> phase{(check || stress) ? PH_RUN : PH_WARMUP};
    std::atomic<int> fatal{0};
    std::atomic<size_t> bad_count{0};
    std::atomic<int> transition_done{0};

    std::vector<HoWorkerInfo> workers(threads);
    std::vector<ThreadStat> stats(threads);
    std::vector<std::thread> pool;
    pool.reserve(threads);

    const uint64_t start_ns = now_ns();

    // 发布一条请求：CAS 分配序号（不会越过 limit），写入实例并投向初始节点。
    auto publish_one = [&](uint64_t limit) -> bool {
        uint64_t s = next_seq.load(std::memory_order_relaxed);
        while (s < limit) {
            if (next_seq.compare_exchange_weak(s, s + 1,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed))
                break;
        }
        if (s >= limit) return false;
        HoTask* t = &ring[s % kRing];
        const uint32_t local = spec.order.empty()
                                   ? static_cast<uint32_t>(s % nq)
                                   : spec.order[s % nq];
        t->seq = s;
        t->local = local;
        t->qid = static_cast<uint32_t>(spec.qid_begin + local);
        t->initial_node = static_cast<int32_t>(t->qid % 4);
        t->target_node = t->initial_node;
        t->entry = 0;
        t->entry_dist = 0;
        t->upper_worker = -1;
        t->l0_worker = -1;
        t->via_help = 0;
        if (arm_s) t->cont_remote = 0;
        t->action = 0;
        t->d_dec = 0;
        t->w_pred_us = 0.0f;
        t->t_pub = diag ? now_ns() : 0;
        t->t_up_start = t->t_up_end = t->t_dec = 0;
        t->t_l0_start = t->t_done = 0;
        if (check) {
            HoRouteRec& rr = routes[local];
            rr.seq = static_cast<uint32_t>(s);
            rr.qid = t->qid;
            rr.init_node = t->initial_node;
            rr.target_node = t->initial_node;
            ++c_pub[local];
        }
        if (stress) {
            ++s_pub[s];
            ++s_qid_count[local];
        }
        published.fetch_add(1, std::memory_order_relaxed);
        const uint64_t v = inflight.fetch_add(1, std::memory_order_relaxed) + 1;
        uint64_t pk = peak_inflight.load(std::memory_order_relaxed);
        while (v > pk && !peak_inflight.compare_exchange_weak(
                             pk, v, std::memory_order_relaxed))
            ;
        const size_t nd = static_cast<size_t>(t->initial_node);
        init_enq_by_node[nd].fetch_add(1, std::memory_order_relaxed);
        if (!init_q[nd]->push(t)) {
            fatal.store(1, std::memory_order_relaxed);
            return false;
        }
        return true;
    };

    auto publish_burst = [&](size_t n, uint64_t limit) {
        for (size_t i = 0; i < n; ++i) {
            if (!publish_one(limit)) break;
        }
    };

    // 最终结果由唯一请求实例写回；只有完成它的 worker 消费。
    auto consume = [&](HoTask* t,
                       std::priority_queue<std::pair<float, hnswlib::labeltype>>&
                           res) {
        size_t cnt = 0;
        while (!res.empty()) {
            if (cnt < k) {
                t->out_dist[cnt] = res.top().first;
                t->out_label[cnt] = static_cast<uint32_t>(res.top().second);
            }
            res.pop();
            ++cnt;
        }
        if (cnt != k) {
            bad_count.fetch_add(1, std::memory_order_relaxed);
            fatal.store(1, std::memory_order_relaxed);
        }
        if (check) {
            const size_t local = t->local;
            counts[local] = static_cast<uint32_t>(cnt);
            for (size_t i = 0; i < cnt && i < k; ++i) {
                slots[local * k + i].dist = t->out_dist[i];
                slots[local * k + i].label = t->out_label[i];
            }
        }
        if (stress) ++s_consume[t->seq];
    };

    // 完成：先记账（消费已在上一步发生），再释放名额并发布下一条。
    auto finish = [&](HoTask* t, int worker) {
        t->l0_worker = worker;
        if (diag) {
            t->t_done = now_ns();
            if (t->seq >= warmup_total) {
                HoDiagRec& d = drec[t->seq - warmup_total];
                d.seq = t->seq;
                d.qid = t->qid;
                d.init_node = t->initial_node;
                d.up_node = t->upper_worker >= 0
                                ? worker_node[static_cast<size_t>(t->upper_worker)]
                                : -1;
                d.l0_node = t->l0_worker >= 0
                                ? worker_node[static_cast<size_t>(t->l0_worker)]
                                : -1;
                d.target_node = t->target_node;
                d.up_worker = t->upper_worker;
                d.l0_worker = t->l0_worker;
                d.via_help = t->via_help;
                d.cont_remote = t->cont_remote;
                d.entry_new = t->entry;
                d.entry_part = t->entry ? part_of(index, t->entry) : -1;
                d.entry_dist = t->entry_dist;
                d.t_pub = t->t_pub;
                d.t_up_start = t->t_up_start;
                d.t_up_end = t->t_up_end;
                d.t_dec = t->t_dec;
                d.t_l0_start = t->t_l0_start;
                d.t_done = t->t_done;
                d.action = t->action;
                d.d_dec = t->d_dec;
                d.w_pred_us = t->w_pred_us;
            }
        }
        if (check) {
            ++c_comp[t->local];
            HoRouteRec& rr = routes[t->local];
            rr.target_node = t->target_node;
            rr.entry_new = t->entry;
            rr.entry_old = (!n2o.empty() && t->entry < n2o.size()) ? n2o[t->entry] : 0;
            rr.up_worker = t->upper_worker;
            rr.l0_worker = t->l0_worker;
            rr.up_node = t->upper_worker >= 0 ? worker_node[t->upper_worker] : -1;
            rr.l0_node = worker_node[t->l0_worker];
            rr.entry_dist = t->entry_dist;
            rr.via_help = t->via_help;
            rr.cont_remote = t->cont_remote;
            rr.action = t->action;
            rr.d_dec = t->d_dec;
            rr.w_pred_us = t->w_pred_us;
        }
        if (stress) ++s_comp[t->seq];
        completed_total.fetch_add(1, std::memory_order_relaxed);
        // 发布上限由**该请求自己的**序号决定，而不是当前阶段的计数器：
        // 预热结束后 done_count 会清零，用阶段计数器会把正式阶段的前
        // warmup_total 条误判成预热请求（曾导致窗口排空后停滞）。
        const bool warm_seq = (t->seq < warmup_total);
        const uint64_t limit = warm_seq ? warmup_total : total_requests;
        if (!warm_seq)
            completed_after_warmup.fetch_add(1, std::memory_order_relaxed);
        const uint64_t d = done_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        inflight.fetch_sub(1, std::memory_order_relaxed);
        if (!warm_seq && d == after_warmup) {
            r.t1_ns = now_ns();
            phase.store(PH_DONE, std::memory_order_release);
        } else {
            publish_one(limit);
        }
    };

    // 页落点普查（只读页表；pre 在预热排空后、t0 前；post 在 t1 后）。
    auto do_census = [&](const char* tag) -> std::string {
        RegionCensus idx;
        const char* base = index.placementDataLevel0Base();
        const size_t bytes = index.getCurrentElementCount() *
                             index.placementSizeDataPerElement();
        if (!index_seg_enabled(index))
            sample_region(base, bytes, kCensusStride, idx);
        RegionCensus qz, tz;
        for (size_t n = 0; n < 4; ++n) {
            RegionCensus a, b;
            sample_region(init_q[n]->data(), init_q[n]->bytes(), 1, a);
            sample_region(cont_q[n]->data(), cont_q[n]->bytes(), 1, b);
            for (int x = 0; x < 8; ++x)
                qz.per_node[x] += a.per_node[x] + b.per_node[x];
            qz.sampled += a.sampled + b.sampled;
            qz.failed += a.failed + b.failed;
        }
        qz.bytes = 4 * (init_q[0]->bytes() + cont_q[0]->bytes());
        sample_region(reinterpret_cast<const char*>(ring.data()),
                      ring.size() * sizeof(HoTask), kCensusStride, tz);

        std::vector<long>& ih =
            std::string(tag) == "pre" ? r.index_pages_pre : r.index_pages_post;
        ih.assign(idx.per_node, idx.per_node + 8);
        long& samp = std::string(tag) == "pre" ? r.index_sampled_pre
                                               : r.index_sampled_post;
        long& fail = std::string(tag) == "pre" ? r.index_failed_pre
                                               : r.index_failed_post;
        samp = idx.sampled;
        fail = idx.failed;
        if (std::string(tag) == "pre") {
            r.queue_pages_pre.assign(qz.per_node, qz.per_node + 8);
            r.task_pages_pre.assign(tz.per_node, tz.per_node + 8);
            r.queue_sampled_pre = qz.sampled;
            r.queue_failed_pre = qz.failed;
            r.task_sampled_pre = tz.sampled;
            r.task_failed_pre = tz.failed;
        }

        const std::string path = spec.census_prefix + "." + tag + ".json";
        std::ofstream cf(path, std::ios::trunc);
        if (!cf) throw std::runtime_error("handoff: 打不开普查输出");
        cf << "{\n  \"arm\": \"" << spec.arm << "\",\n"
           << "  \"phase\": \"" << tag << "\",\n"
           << "  \"page_bytes\": 4096,\n"
           << "  \"index_region\": {\"present\": "
           << (index_seg_enabled(index) ? 0 : 1) << ", \"bytes\": " << idx.bytes
           << ", \"stride_pages\": " << kCensusStride
           << ", \"sampled_pages\": " << idx.sampled
           << ", \"per_node\": " << hist_json(idx.per_node)
           << ", \"probe_failed\": " << idx.failed
           << ", \"mbind_rc\": " << index.placementLevel0MbindRc()
           << ", \"policy\": \"" << jesc2(index.placementLevel0Policy())
           << "\"},\n"
           << "  \"queues\": {\"bytes\": " << qz.bytes
           << ", \"sampled_pages\": " << qz.sampled
           << ", \"per_node\": " << hist_json(qz.per_node)
           << ", \"probe_failed\": " << qz.failed << "},\n"
           << "  \"tasks\": {\"bytes\": " << tz.bytes
           << ", \"stride_pages\": " << kCensusStride
           << ", \"sampled_pages\": " << tz.sampled
           << ", \"per_node\": " << hist_json(tz.per_node)
           << ", \"probe_failed\": " << tz.failed << "}\n"
           << "}\n";
        if (!cf) throw std::runtime_error("handoff: 写普查输出失败");
        if (std::string(tag) == "pre") r.census_pre = path;
        else r.census_post = path;
#ifdef HNSW_SEG_LEVEL0
        // 6B: probe the segments both before t0 and after t1.  The post probe
        // runs outside the timed window and only reads the page table.
        if (index_seg_enabled(index)) {
            std::string err;
            const std::string sp = spec.census_prefix + "." + tag + ".seg.json";
            if (!index.dumpSegmentedEvidence(sp, err))
                throw std::runtime_error("handoff: 分段普查失败: " + err);
            if (std::string(tag) == "pre") r.seg_evidence_pre = sp;
            else r.seg_evidence_post = sp;
        }
#endif
        return path;
    };

    // 首批投放：窗口一开始就有 min(inflight, 总数) 条在途。
    publish_burst(std::min(spec.inflight, total_requests),
                  (check || stress) ? total_requests : warmup_total);

    for (size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            ThreadStat& st = stats[t];
            HoWorkerInfo& wi = workers[t];
            const int my_cpu = worker_cpu[t];
            const int my_node = worker_node[t];
            wi.node = my_node;
            wi.requested_cpu = my_cpu;
            pin_to_cpu(my_cpu, st);
            wi.pin_rc = st.pin_rc;
            wi.observed_cpu = st.observed_cpu;
            int pc = -1;
            wi.proc_cpu = read_proc_cpu(pc) ? pc : -1;
            if (st.pin_rc != 0 || st.observed_cpu != my_cpu)
                fatal.store(1, std::memory_order_relaxed);

            // 每 worker 独占 visited 工作区，绑核后首次触页：落点在本 node。
            // 5C：先显式 mbind 到本 node 再触页。2026-11-25 的系统首触页会
            // 整机回退到 node1（未改动的 5B 二进制同样复现），若不显式绑定，
            // 30/40 个 worker 的 visited 会跨 socket，破坏 5B 的工作区策略。
            hnswlib::VisitedList* vl =
                new hnswlib::VisitedList(static_cast<int>(index.getMaxElements()));
            const int bind_rc =
                bind_range_to_node(vl->mass, vl->memoryBytes(), my_node);
            wi.ws_bind_rc = bind_rc;
            if (bind_rc != 0) fatal.store(1, std::memory_order_relaxed);
            vl->touchPages();
            {
                // move_pages 取前 64 页的多数落点（与普查同口径）。
                std::vector<void*> probe;
                const size_t probe_pages = vl->memoryBytes() / kPageBytes < 64
                                               ? vl->memoryBytes() / kPageBytes
                                               : 64;
                for (size_t pg = 0; pg < probe_pages; ++pg)
                    probe.push_back(reinterpret_cast<char*>(vl->mass) +
                                    pg * kPageBytes);
                const std::vector<int> nds = page_nodes_via_move_pages(probe);
                long hist[8] = {0};
                for (int nd : nds)
                    if (nd >= 0 && nd < 8) ++hist[nd];
                int best = -1;
                long bestn = 0;
                for (int x = 0; x < 8; ++x)
                    if (hist[x] > bestn) { bestn = hist[x]; best = x; }
                wi.ws_node = best;
            }

            size_t my_done = 0, my_upper = 0, my_l0 = 0;
            size_t my_help = 0, my_probes = 0, my_rounds = 0, my_empty = 0;
            size_t my_retries = 0;
            // 实验九 S：异地续搜探查账本（每个 worker 本地，无原子竞争）。
            size_t my_cont_opps = 0, my_cont_probes = 0, my_cont_fail = 0,
                   my_cont_success = 0;
            // 每 worker 独立的远端探查起点，错开首次探查位置。
            size_t probe_cursor = static_cast<size_t>(t) % 3;
            size_t cont_cursor = static_cast<size_t>(t) % 3;
            HoQueue* init_raw[4] = {init_q[0].get(), init_q[1].get(),
                                    init_q[2].get(), init_q[3].get()};
            HoQueue* cont_raw[4] = {cont_q[0].get(), cont_q[1].get(),
                                    cont_q[2].get(), cont_q[3].get()};
            for (;;) {
                if (phase.load(std::memory_order_acquire) == PH_DONE) break;
                bool via_help = false;
                bool cont_remote_flag = false;
                LocalPick lp = pop_local(init_q[my_node].get(),
                                         cont_q[my_node].get(), pick_rule,
                                         &my_retries);
                HoTask* task = lp.task;
                bool is_cont = lp.from_cont;
                if (is_cont) {
                    cont_pop_by_node[my_node].fetch_add(
                        1, std::memory_order_relaxed);
                    cont_pop_total.fetch_add(1, std::memory_order_relaxed);
                    if (check) ++c_pop[task->local];
                    if (stress) ++s_pop[task->seq];
                } else if (task != nullptr) {
                    init_pop_by_node[my_node].fetch_add(
                        1, std::memory_order_relaxed);
                } else if (help) {
                    // 本地两类队列都取不到，才探查其他三节点的初始队列。
                    // 每轮至多三条；成功只领一条并当场执行上层；失败后
                    // 沿用 5B 的空闲 CPU_PAUSE 作为退避，再回到本地领取。
                    RemotePick rp = probe_remote(init_raw, my_node,
                                                 probe_cursor, my_probes,
                                                 my_rounds);
                    if (rp.task != nullptr) {
                        task = rp.task;
                        via_help = true;
                        ++my_help;
                        init_pop_by_node[static_cast<size_t>(rp.node)]
                            .fetch_add(1, std::memory_order_relaxed);
                    } else {
                        ++my_empty;
                        // 实验九 S：B 的整条领取路径都失败（本地两队列为空、
                        // 帮领初始任务也没领到），下一步本来就空转/退避；
                        // 此时才按轮转次序探查其他三节点的续搜队列。
                        if (arm_s) {
                            ++my_cont_opps;
                            RemotePick cp = probe_remote_cont(
                                cont_raw, my_node, cont_cursor,
                                my_cont_probes);
                            if (cp.task != nullptr) {
                                task = cp.task;
                                is_cont = true;
                                cont_remote_flag = true;
                                ++my_cont_success;
                                cont_pop_by_node[static_cast<size_t>(cp.node)]
                                    .fetch_add(1, std::memory_order_relaxed);
                                cont_pop_total.fetch_add(
                                    1, std::memory_order_relaxed);
                                cont_success_matrix[static_cast<size_t>(my_node) *
                                                        4 +
                                                    static_cast<size_t>(
                                                        cp.node)]
                                    .fetch_add(1, std::memory_order_relaxed);
                                if (check) ++c_pop[task->local];
                                if (stress) ++s_pop[task->seq];
                            } else {
                                ++my_cont_fail;
                            }
                        }
                    }
                }

                if (task != nullptr) {
                    // 只在上层阶段写一次；续搜领取不能覆盖初始任务是否被帮领。
                    if (!is_cont) task->via_help = via_help ? 1 : 0;
                    if (is_cont && arm_s)
                        task->cont_remote = cont_remote_flag ? 1 : 0;
                    const float* q = queries.data.data() +
                                     static_cast<size_t>(task->local) *
                                         queries.dim;
                    if (is_cont) {
                        // 续搜：目标 worker 就地用自己的工作区。
                        if (check) ++c_l0_start[task->local];
                        if (stress) ++s_l0_start[task->seq];
                        if (diag) task->t_l0_start = now_ns();
                        auto res = index.searchLevel0FromEntry(
                            task->entry, q, k, nullptr, vl);
                        ++my_l0;
                        task->l0_worker = static_cast<int32_t>(t);
                        consume(task, res);
                        ++my_done;
                        finish(task, static_cast<int>(t));
                        continue;
                    }

                    // 初始任务。
                    task->upper_worker = static_cast<int32_t>(t);
                    if (check) {
                        ++c_up_start[task->local];
                        routes[task->local].up_worker =
                            static_cast<int32_t>(t);
                    }
                    if (stress) ++s_up_start[task->seq];
                    if (diag) task->t_up_start = now_ns();

                    // 实验九 I0/I1：5C 原页交错索引上的整条搜索路径。
                    // I0 不帮领；I1 帮领初始任务，领取后由该线程搜完。
                    if (arm_i0 || arm_i1) {
                        if (diag) task->t_up_end = task->t_l0_start = now_ns();
                        auto res = index.searchKnnWithVisited(q, k, vl);
                        task->target_node = my_node;
                        if (check) {
                            ++c_up_done[task->local];
                            ++c_l0_start[task->local];
                        }
                        if (stress) {
                            ++s_up_done[task->seq];
                            ++s_l0_start[task->seq];
                        }
                        ++my_upper;
                        ++my_l0;
                        task->l0_worker = static_cast<int32_t>(t);
                        consume(task, res);
                        ++my_done;
                        finish(task, static_cast<int>(t));
                        continue;
                    }

                    // 7A A：上层贪心下降后，当前 worker 直接执行整个第 0 层，
                    // 不入续搜队列、不再领取。target_node 仍记录入口所属分区
                    // （信息性），实际第 0 层节点由 l0_worker 决定。
                    if (arm_a) {
                        float edist = 0;
                        const hnswlib::tableint entry =
                            index.searchUpperGreedy(q, &edist);
                        task->entry = entry;
                        task->entry_dist = static_cast<float>(edist);
                        task->target_node = part_of(index, entry);
                        if (task->target_node != task->initial_node)
                            cross_total.fetch_add(1, std::memory_order_relaxed);
                        else
                            same_total.fetch_add(1, std::memory_order_relaxed);
                        if (diag) {
                            task->t_up_end = now_ns();
                            task->t_dec = task->t_up_end;
                        }
                        if (check) {
                            ++c_up_done[task->local];
                            ++c_l0_start[task->local];
                        }
                        if (stress) {
                            ++s_up_done[task->seq];
                            ++s_l0_start[task->seq];
                        }
                        if (!perf_mode) {
                            task->action = 2;   // 7A A：始终原地
                            act_inplace_total.fetch_add(
                                1, std::memory_order_relaxed);
                        }
                        ++my_upper;
                        if (diag) {
                            task->t_l0_start = now_ns();
                        }
                        auto res = index.searchLevel0FromEntry(
                            entry, q, k, nullptr, vl);
                        ++my_l0;
                        task->l0_worker = static_cast<int32_t>(t);
                        consume(task, res);
                        ++my_done;
                        finish(task, static_cast<int>(t));
                        continue;
                    }

                    // G0/G1/G2：上层贪心下降，切点在第 0 层工作区使用之前。
                    float edist = 0;
                    const hnswlib::tableint entry =
                        index.searchUpperGreedy(q, &edist);
                    task->entry = entry;
                    task->entry_dist = static_cast<float>(edist);
                    if (diag) task->t_up_end = now_ns();
                    if (check) ++c_up_done[task->local];
                    if (stress) ++s_up_done[task->seq];
                    ++my_upper;

                    if (arm_g0) {
                        if (check) ++c_l0_start[task->local];
                        if (stress) ++s_l0_start[task->seq];
                        if (diag) task->t_l0_start = now_ns();
                        task->target_node = my_node;
                        auto res = index.searchLevel0FromEntry(
                            entry, q, k, nullptr, vl);
                        ++my_l0;
                        task->l0_worker = static_cast<int32_t>(t);
                        consume(task, res);
                        ++my_done;
                        finish(task, static_cast<int>(t));
                        continue;
                    }

                    // G1：目标恒为 s（本节点）；G2：入口所属分区。
                    const int target =
                        arm_g1 ? my_node : part_of(index, entry);
                    if (target < 0 || target >= 4) {
                        fatal.store(1, std::memory_order_relaxed);
                        continue;
                    }
                    task->target_node = target;
                    // cross/same 始终按「入口分区 vs 初始归属节点」记账，
                    // 与是否被别的节点帮领执行上层无关；帮领后的实际上层
                    // 节点与第 0 层节点的差异由 diag/route 单独统计。
                    if (target != task->initial_node)
                        cross_total.fetch_add(1, std::memory_order_relaxed);
                    else
                        same_total.fetch_add(1, std::memory_order_relaxed);

                    // 7A：B 恒交接；C 同节点完全沿用 B，跨节点才查冻结表。
                    // 正式计时路径只做决策本身（C 的队列读数/查表/分支）；
                    // 动作记账只在 check/diag 打开，避免给 A/B 增加新开销。
                    size_t d = 0;
                    bool do_handoff = true;
                    if (arm_c) {
                        if (target == my_node) {
                            do_handoff = true;   // 完全沿用 B 的同节点路径
                        } else {
                            // 在线只读：目标续搜队列的待领条数（不含本请求）。
                            d = cont_q[static_cast<size_t>(target)]->depth();
                            const double wp = spec.decisions.predict(d);
                            do_handoff = spec.decisions.delta_s_us > wp;
                            if (!perf_mode) {
                                task->d_dec = static_cast<uint32_t>(d);
                                task->w_pred_us = static_cast<float>(wp);
                            }
                        }
                        if (!perf_mode) {
                            task->action = do_handoff ? 1 : 2;
                            if (target == my_node) {
                                act_handoff_total.fetch_add(
                                    1, std::memory_order_relaxed);
                            } else {
                                cross_decisions_total.fetch_add(
                                    1, std::memory_order_relaxed);
                                if (do_handoff) {
                                    act_handoff_total.fetch_add(
                                        1, std::memory_order_relaxed);
                                    cross_handoff_total.fetch_add(
                                        1, std::memory_order_relaxed);
                                } else {
                                    act_inplace_total.fetch_add(
                                        1, std::memory_order_relaxed);
                                    cross_inplace_total.fetch_add(
                                        1, std::memory_order_relaxed);
                                }
                            }
                        }
                    } else if (!perf_mode) {
                        task->action = 1;   // B / 6B G2-帮：总是交接
                        act_handoff_total.fetch_add(
                            1, std::memory_order_relaxed);
                    }
                    if (diag) task->t_dec = now_ns();

                    if (!do_handoff) {
                        // C 跨节点判为原地：当前 worker 用自己的工作区直接搜完。
                        if (check) ++c_l0_start[task->local];
                        if (stress) ++s_l0_start[task->seq];
                        if (diag) task->t_l0_start = now_ns();
                        auto res = index.searchLevel0FromEntry(
                            entry, q, k, nullptr, vl);
                        ++my_l0;
                        task->l0_worker = static_cast<int32_t>(t);
                        consume(task, res);
                        ++my_done;
                        finish(task, static_cast<int>(t));
                        continue;
                    }

                    if (check) ++c_enq[task->local];
                    if (stress) ++s_enq[task->seq];
                    cont_enq_by_node[static_cast<size_t>(target)].fetch_add(
                        1, std::memory_order_relaxed);
                    cont_enq_total.fetch_add(1, std::memory_order_relaxed);
                    bool pushed = false;
                    if (diag && !arm_c) {
                        // 标定：入队锁内顺带取入队前待领条数；d_dec 已在
                        // push_with_depth 的同一临界区内、发布前写好。
                        pushed = cont_q[static_cast<size_t>(target)]
                                     ->push_with_depth(task, nullptr);
                    } else if (arm_c) {
                        // C 的 d 已在决策时读取；这里保持与 B 相同的入队行为。
                        pushed = cont_q[static_cast<size_t>(target)]->push(task);
                    } else {
                        pushed = cont_q[static_cast<size_t>(target)]->push(task);
                    }
                    if (!pushed) {
                        fatal.store(1, std::memory_order_relaxed);
                        continue;
                    }
                    // 源 worker 入队后立即返回领取下一个任务，绝不等自己提交的续搜。
                    continue;
                }

                // 没有任务：按阶段决定等待/收尾。
                const int ph = phase.load(std::memory_order_acquire);
                if (ph == PH_WARMUP) {
                    if (done_count.load(std::memory_order_acquire) >=
                        warmup_total) {
                        if (t == 0 &&
                            transition_done.exchange(1) == 0) {
                            // 等所有预热请求的“下一条发布”都结束，序号恰好停在
                            // warmup_total，正式第一条才从干净边界开始。
                            while (next_seq.load(std::memory_order_acquire) <
                                   warmup_total)
                                CPU_PAUSE();
                            r.warmup_end_ns = now_ns();
                            if (!spec.census_prefix.empty()) {
                                // 预热后、t0 前的落点普查（正式窗口外）。
                                try {
                                    do_census("pre");
                                } catch (...) {
                                    fatal.store(1, std::memory_order_relaxed);
                                }
                            }
                            if (inflight.load(std::memory_order_relaxed) != 0)
                                fatal.store(1, std::memory_order_relaxed);
                            done_count.store(0, std::memory_order_relaxed);
                            r.t0_ns = now_ns();
                            phase.store(PH_RUN, std::memory_order_release);
                            publish_burst(spec.inflight, total_requests);
                        }
                    } else {
                        CPU_PAUSE();
                    }
                    continue;
                }
                if (ph == PH_RUN) {
                    if (done_count.load(std::memory_order_acquire) >=
                        after_warmup) {
                        phase.store(PH_DONE, std::memory_order_release);
                        break;
                    }
                    CPU_PAUSE();
                    continue;
                }
                break;
            }

            wi.done = my_done;
            wi.upper_done = my_upper;
            wi.l0_done = my_l0;
            wi.help_success = my_help;
            wi.remote_probes = my_probes;
            wi.probe_rounds = my_rounds;
            wi.probe_empty = my_empty;
            wi.pop_retries = my_retries;
            wi.cont_opps = my_cont_opps;
            wi.cont_probes = my_cont_probes;
            wi.cont_fail = my_cont_fail;
            wi.cont_success = my_cont_success;
            int pp = -1;
            wi.post_cpu = read_proc_cpu(pp) ? pp : -1;
            delete vl;
        });
    }
    for (auto& th : pool) th.join();

    if (fatal.load(std::memory_order_relaxed))
        throw std::runtime_error(
            "handoff: 运行失败（绑核/队列溢出/结果条数/" +
            std::to_string(bad_count.load()) + "）");

    r.published = published.load();
    r.completed = completed_total.load();
    r.completed_after_warmup = completed_after_warmup.load();
    r.cont_enqueued = cont_enq_total.load();
    r.cont_popped = cont_pop_total.load();
    if (!check) {
        r.cross_node = cross_total.load();
        r.same_node = same_total.load();
        r.act_inplace = act_inplace_total.load();
        r.act_handoff = act_handoff_total.load();
        r.cross_decisions = cross_decisions_total.load();
        r.cross_handoff = cross_handoff_total.load();
        r.cross_inplace = cross_inplace_total.load();
    }
    r.peak_inflight = peak_inflight.load();
    r.bad_count_queries = bad_count.load();
    for (size_t n = 0; n < 4; ++n) {
        r.init_enq_by_node[n] = init_enq_by_node[n].load();
        r.cont_enq_by_node[n] = cont_enq_by_node[n].load();
        r.cont_pop_by_node[n] = cont_pop_by_node[n].load();
        r.init_pop_by_node[n] = init_pop_by_node[n].load();
        r.queue_peak[n] = init_q[n]->peak();
        r.queue_peak[4 + n] = cont_q[n]->peak();
    }
    r.workers = workers;
    for (const HoWorkerInfo& w : workers) {
        r.help_success_total += w.help_success;
        r.remote_probes_total += w.remote_probes;
        r.probe_rounds_total += w.probe_rounds;
        r.probe_empty_total += w.probe_empty;
        r.pop_retries_total += w.pop_retries;
        r.cont_opps_total += w.cont_opps;
        r.cont_probes_total += w.cont_probes;
        r.cont_fail_total += w.cont_fail;
        r.cont_success_total += w.cont_success;
    }
    r.cont_success_matrix.assign(16, 0);
    for (size_t n = 0; n < 16; ++n)
        r.cont_success_matrix[n] = cont_success_matrix[n].load();
    r.cont_remote_done = r.cont_success_total;
    if (!check) r.helped_requests = r.help_success_total;

    if (!check && !stress && r.t1_ns > r.t0_ns && after_warmup > 0 &&
        r.completed_after_warmup == after_warmup) {
        r.window_seconds = static_cast<double>(r.t1_ns - r.t0_ns) / 1e9;
        r.warmup_seconds =
            static_cast<double>(r.t0_ns - start_ns) / 1e9;
        if (!diag)
            r.qps = static_cast<double>(after_warmup) / r.window_seconds;
    }

    if (check) {
        bool once = true;
        size_t dup = 0, miss = 0, badc = 0;
        for (size_t i = 0; i < nq; ++i) {
            // 7A C：交接时恰好一次入队/领取；原地时两者都必须为 0。
            bool q_ok = true;
            if (arm_c) {
                const bool ho = routes[i].action == 1;
                q_ok = c_enq[i] == c_pop[i] &&
                       (c_enq[i] == (ho ? 1 : 0));
            } else if (queue_arm) {
                q_ok = c_enq[i] == 1 && c_pop[i] == 1;
            } else {
                q_ok = c_enq[i] == 0 && c_pop[i] == 0;
            }
            const bool ok = c_pub[i] == 1 && c_up_start[i] == 1 &&
                            c_up_done[i] == 1 && c_l0_start[i] == 1 &&
                            c_comp[i] == 1 && q_ok;
            if (c_pub[i] != 1) ++miss;
            if (c_comp[i] > 1) ++dup;
            if (counts[i] != k) ++badc;
            if (!ok) once = false;
            if (routes[i].action == 1) ++r.act_handoff;
            else if (routes[i].action == 2) ++r.act_inplace;
            if (routes[i].target_node != routes[i].init_node)
                ++r.cross_node;
            else
                ++r.same_node;
            if (routes[i].up_node != routes[i].l0_node)
                ++r.actual_handoff;
            if (routes[i].up_node != routes[i].init_node)
                ++r.helped_requests;
            if (arm_c && routes[i].up_node != routes[i].target_node) {
                ++r.cross_decisions;
                if (routes[i].action == 1) ++r.cross_handoff;
                else ++r.cross_inplace;
            }
            if (arm_g1 && routes[i].target_node != routes[i].init_node)
                ++r.g1_violations;
        }
        r.duplicate_queries = dup;
        r.missing_queries = miss;
        r.bad_count_queries = badc;
        r.exactly_once = once;
        r.routes = routes;

        if (!spec.dump.empty())
            write_check_dump_v1(spec.dump, slots, counts, nq, k);
        r.dump_path = spec.dump;
        if (!spec.route.empty()) {
            std::ofstream f(spec.route, std::ios::trunc);
            if (!f) throw std::runtime_error("handoff: 打不开 route");
            f << "qid\tseq\tinit_node\ttarget_node\tup_worker\tup_node"
                 "\tl0_worker\tl0_node\tentry_new\tentry_old\tentry_dist"
                 "\tpub\tup_start\tup_done\tl0_start\tcomp\tcont_enq\tcont_pop"
                 "\tvia_help\tcont_remote\taction\td_dec\tw_pred_us\n";
            f << std::setprecision(9);
            for (size_t i = 0; i < nq; ++i) {
                const HoRouteRec& rr = routes[i];
                f << rr.qid << '\t' << rr.seq << '\t' << rr.init_node << '\t'
                  << rr.target_node << '\t' << rr.up_worker << '\t'
                  << rr.up_node << '\t' << rr.l0_worker << '\t' << rr.l0_node
                  << '\t' << rr.entry_new << '\t' << rr.entry_old << '\t'
                  << rr.entry_dist << '\t' << static_cast<int>(c_pub[i])
                  << '\t' << static_cast<int>(c_up_start[i]) << '\t'
                  << static_cast<int>(c_up_done[i]) << '\t'
                  << static_cast<int>(c_l0_start[i]) << '\t'
                  << static_cast<int>(c_comp[i]) << '\t'
                  << static_cast<int>(c_enq[i]) << '\t'
                  << static_cast<int>(c_pop[i]) << '\t' << rr.via_help
                  << '\t' << rr.cont_remote
                  << '\t' << rr.action << '\t' << rr.d_dec << '\t'
                  << rr.w_pred_us << '\n';
            }
        }
        r.route_path = spec.route;
    }

    // 实验九 Stress：逐请求实例（seq）核对恰好一次，覆盖跨输入循环与
    // 请求环回绕。每个实例必须：发布、上层开始、上层结束、第 0 层开始、
    // 消费、完成各一次；入队/领取按臂规则各一次（无队列臂均为 0）。
    if (stress) {
        size_t bad = 0;
        for (size_t s = 0; s < after_warmup; ++s) {
            bool ok = s_pub[s] == 1 && s_up_start[s] == 1 &&
                      s_up_done[s] == 1 && s_l0_start[s] == 1 &&
                      s_consume[s] == 1 && s_comp[s] == 1;
            if (queue_arm)
                ok = ok && s_enq[s] == 1 && s_pop[s] == 1;
            else
                ok = ok && s_enq[s] == 0 && s_pop[s] == 0;
            if (!ok) ++bad;
        }
        bool qid_ok = true;
        for (size_t q = 0; q < nq; ++q)
            if (s_qid_count[q] != spec.stress_cycles) qid_ok = false;
        r.stress_instances = after_warmup;
        r.stress_bad_instances = bad;
        r.exactly_once = (bad == 0 && qid_ok);
    }

    if (diag) {
        if (spec.diag_out.empty())
            throw std::runtime_error("handoff-diag: 需要 --ho-diag-out");
        std::ofstream f(spec.diag_out, std::ios::trunc);
        if (!f) throw std::runtime_error("handoff: 打不开 diag 输出");
        f << "seq\tqid\tinit_node\tup_node\tl0_node\ttarget_node"
             "\tup_worker\tl0_worker\tvia_help\tcont_remote\tentry_new"
             "\tentry_part\tentry_dist\tt_pub\tt_up_start\tt_up_end\tt_dec"
             "\tt_l0_start\tt_done\taction\td_dec\tw_pred_us\n";
        f << std::setprecision(17);
        for (const HoDiagRec& d : drec) {
            f << d.seq << '\t' << d.qid << '\t' << d.init_node << '\t'
              << d.up_node << '\t' << d.l0_node << '\t' << d.target_node
              << '\t' << d.up_worker << '\t' << d.l0_worker << '\t'
              << d.via_help << '\t' << d.cont_remote << '\t' << d.entry_new
              << '\t' << d.entry_part
              << '\t' << d.entry_dist << '\t' << d.t_pub << '\t'
              << d.t_up_start << '\t' << d.t_up_end << '\t' << d.t_dec
              << '\t' << d.t_l0_start << '\t' << d.t_done << '\t'
              << d.action << '\t' << d.d_dec << '\t' << d.w_pred_us << '\n';
        }
        r.diag_path = spec.diag_out;
        r.diag_records = drec.size();
    }

    // t1 之后、对象释放之前的落点普查（正式窗口外）。
    if (!spec.census_prefix.empty()) {
        if (phase.load(std::memory_order_acquire) != PH_DONE)
            throw std::runtime_error("handoff: 未正常结束，拒绝补写 post 普查");
        do_census("post");
    }

    return r;
}

// ------------------------------------------------------------------
// splitcheck：同一 G 索引上，原整条 searchKnn 与显式拆分（上层 + 第 0 层）
// 的入口、上层访问序列、第 0 层展开序列、新候选序列与 top-k 位型。
// 只在 HNSW_VISIT_TRACE 构建里可用。
// ------------------------------------------------------------------
size_t run_splitcheck(hnswlib::HierarchicalNSW<float>& index,
                      const vecio::VecSet& queries,
                      const std::vector<size_t>& locals,
                      const std::string& out_json,
                      std::string& summary_json) {
#ifndef HNSW_VISIT_TRACE
    (void)index;
    (void)queries;
    (void)locals;
    (void)out_json;
    summary_json = "{\"ok\":false,\"error\":\"需要 HNSW_VISIT_TRACE 构建\"}";
    return locals.size();
#else
    using hnswlib::HnswQueryTrace;
    hnswlib::VisitedList vl(static_cast<int>(index.getMaxElements()));
    size_t bad = 0;
    std::string rows;
    rows.reserve(locals.size() * 160);
    HnswQueryTrace t1, t2;
    t1.reserve(4096);
    t2.reserve(4096);
    for (size_t li = 0; li < locals.size(); ++li) {
        const size_t q = locals[li];
        const float* qv = queries.data.data() + q * queries.dim;
        auto pop = [](std::priority_queue<std::pair<float, hnswlib::labeltype>>&
                          src,
                      std::vector<std::pair<float, uint32_t>>& dst, size_t k) {
            dst.clear();
            while (!src.empty() && dst.size() < k) {
                dst.emplace_back(src.top().first,
                                 static_cast<uint32_t>(src.top().second));
                src.pop();
            }
        };
        std::vector<std::pair<float, uint32_t>> r1, r2;

        t1.clear();
        hnswlib::g_hnsw_query_trace = &t1;
        auto a = index.searchKnnWithVisited(qv, 10, &vl);
        hnswlib::g_hnsw_query_trace = nullptr;
        pop(a, r1, 10);

        t2.clear();
        hnswlib::g_hnsw_query_trace = &t2;
        float d = 0;
        const hnswlib::tableint e = index.searchUpperGreedy(qv, &d);
        auto b = index.searchLevel0FromEntry(e, qv, 10, nullptr, &vl);
        hnswlib::g_hnsw_query_trace = nullptr;
        pop(b, r2, 10);

        bool same = (t1.entry == t2.entry) && (t1.upper == t2.upper) &&
                    (t1.upper_scan == t2.upper_scan) &&
                    (t1.upper_nb == t2.upper_nb) &&
                    (t1.new_ids == t2.new_ids) &&
                    (t1.exps.size() == t2.exps.size()) && (r1 == r2);
        if (same) {
            for (size_t i = 0; i < t1.exps.size(); ++i) {
                if (t1.exps[i].parent != t2.exps[i].parent ||
                    t1.exps[i].n_scan != t2.exps[i].n_scan ||
                    t1.exps[i].new_begin != t2.exps[i].new_begin) {
                    same = false;
                    break;
                }
            }
        }
        if (!same) ++bad;
        rows += "{\"local\":" + std::to_string(q) +
                ",\"ok\":" + (same ? "true" : "false") +
                ",\"entry\":[" + std::to_string(t1.entry) + "," +
                std::to_string(t2.entry) + "]" +
                ",\"expansions\":[" + std::to_string(t1.exps.size()) + "," +
                std::to_string(t2.exps.size()) + "]" +
                ",\"new_ids\":[" + std::to_string(t1.new_ids.size()) + "," +
                std::to_string(t2.new_ids.size()) + "]}";
        if (li + 1 < locals.size()) rows += ",";
    }
    std::ofstream f(out_json, std::ios::trunc);
    if (!f) throw std::runtime_error("splitcheck: 打不开 " + out_json);
    f << "{\"count\":" << locals.size() << ",\"mismatch\":" << bad
      << ",\"rows\":[" << rows << "]}\n";
    summary_json = "{\"ok\":" + std::string(bad == 0 ? "true" : "false") +
                   ",\"count\":" + std::to_string(locals.size()) +
                   ",\"mismatch\":" + std::to_string(bad) + "}";
    return bad;
#endif
}

// ------------------------------------------------------------------
// schedcheck：领取规则的受控小例（不加载索引、不参与计时）。
//   1. 双队首按发布序号合并；
//   2. 只有一个队列非空时直接取它；
//   3. 两线程并发 peek/pop_if：每队列仍 FIFO、不丢不重；
//   4. 空闲帮领只探查初始队列、每次只取一条、远端续搜不可拿；
//   5. 本地有任务时绝不先帮领（即使远端序号更早）；
//   6. 每 worker 轮转游标使首次探查从不同远端开始。
// ------------------------------------------------------------------
size_t run_schedcheck(const std::string& out_json) {
    struct Case {
        std::string name;
        bool ok = true;
        std::string detail;
    };
    std::vector<Case> cases;
    auto task = [](uint64_t seq) {
        HoTask t{};
        t.seq = seq;
        return t;
    };
    auto add = [&](const char* name, bool ok, const std::string& detail) {
        cases.push_back({name, ok, detail});
    };

    // 1. 合并顺序：init 10,30,50；cont 20,40,60 -> 10,20,30,40,50,60
    {
        HoQueue iq(64), cq(64);
        HoTask a = task(10), b = task(30), c = task(50);
        HoTask d = task(20), e = task(40), f = task(60);
        iq.push(&a); iq.push(&b); iq.push(&c);
        cq.push(&d); cq.push(&e); cq.push(&f);
        std::vector<uint64_t> got;
        std::vector<bool> cont;
        size_t retries = 0;
        for (;;) {
            LocalPick p = pop_local(&iq, &cq, PickRule::BySeq, &retries);
            if (p.task == nullptr) break;
            got.push_back(p.task->seq);
            cont.push_back(p.from_cont);
        }
        const std::vector<uint64_t> want{10, 20, 30, 40, 50, 60};
        const std::vector<bool> wantc{false, true, false, true, false, true};
        add("by_seq_merge", got == want && cont == wantc,
            "got=" + std::to_string(got.size()) + " first=" +
                (got.empty() ? std::string("-") : std::to_string(got[0])));
    }

    // 2. 只有一个队列非空
    {
        HoQueue iq(8), cq(8);
        HoTask a = task(7);
        iq.push(&a);
        LocalPick p1 = pop_local(&iq, &cq, PickRule::BySeq, nullptr);
        HoTask b = task(5);
        cq.push(&b);
        LocalPick p2 = pop_local(&iq, &cq, PickRule::BySeq, nullptr);
        LocalPick p3 = pop_local(&iq, &cq, PickRule::BySeq, nullptr);
        add("single_queue", p1.task == &a && !p1.from_cont && p2.task == &b &&
                                p2.from_cont && p3.task == nullptr,
            "p1=" + std::to_string(p1.task ? p1.task->seq : 0) +
                " p2=" + std::to_string(p2.task ? p2.task->seq : 0));
    }

    // 3. 两线程并发领取：每线程各自看到每个队列严格递增，合并不丢不重。
    {
        HoQueue iq(4096), cq(4096);
        constexpr size_t N = 1000;
        std::vector<HoTask> it(N), ct(N);
        for (size_t i = 0; i < N; ++i) {
            it[i] = task(2 * i + 1);
            ct[i] = task(2 * i + 2);
            iq.push(&it[i]);
            cq.push(&ct[i]);
        }
        struct Out {
            std::vector<uint64_t> init, cont;
            size_t retries = 0;
        } o[2];
        auto worker = [&](int w) {
            for (;;) {
                LocalPick p = pop_local(&iq, &cq, PickRule::BySeq,
                                        &o[w].retries);
                if (p.task == nullptr) break;
                if (p.from_cont) o[w].cont.push_back(p.task->seq);
                else o[w].init.push_back(p.task->seq);
            }
        };
        std::thread t0(worker, 0), t1(worker, 1);
        t0.join();
        t1.join();
        bool ok = true;
        size_t n_init = 0, n_cont = 0;
        std::vector<int> seen(2 * N + 2, 0);
        for (const Out& x : o) {
            uint64_t last = 0;
            for (uint64_t s : x.init) {
                if (s <= last) ok = false;
                last = s;
                ++n_init;
                if (s < seen.size()) ++seen[s];
            }
            last = 0;
            for (uint64_t s : x.cont) {
                if (s <= last) ok = false;
                last = s;
                ++n_cont;
                if (s < seen.size()) ++seen[s];
            }
        }
        for (size_t s = 1; s <= 2 * N; ++s)
            if (seen[s] != 1) ok = false;
        add("concurrent_peek_pop", ok && n_init == N && n_cont == N,
            "init=" + std::to_string(n_init) + " cont=" +
                std::to_string(n_cont) + " retries=" +
                std::to_string(o[0].retries + o[1].retries));
    }

    // 4. 空闲帮领：只探查初始队列，每次一条；远端续搜不可领。
    {
        std::unique_ptr<HoQueue> iq[4], cq[4];
        for (int n = 0; n < 4; ++n) {
            iq[n].reset(new HoQueue(16));
            cq[n].reset(new HoQueue(16));
        }
        HoQueue* raw[4] = {iq[0].get(), iq[1].get(), iq[2].get(), iq[3].get()};
        HoTask a = task(1), b = task(2), ct = task(3);
        iq[1]->push(&a);
        iq[2]->push(&b);
        cq[1]->push(&ct);
        size_t cursor = 0, probes = 0, rounds = 0;
        RemotePick r1 = probe_remote(raw, 0, cursor, probes, rounds);
        RemotePick r2 = probe_remote(raw, 0, cursor, probes, rounds);
        RemotePick r3 = probe_remote(raw, 0, cursor, probes, rounds);
        // cursor 0 -> 先探查 node1（seq 1），cursor 1 -> 先探查 node2（seq 2）。
        bool ok = r1.task == &a && r1.node == 1 && r2.task == &b &&
                  r2.node == 2 && r3.task == nullptr && probes == 5 &&
                  rounds == 3;
        // 远端续搜仍在，且只能由该节点本地领取。
        HoTask* c1 = cq[1]->pop();
        ok = ok && c1 == &ct;
        add("remote_help_init_only", ok,
            "r1=" + std::to_string(r1.task ? r1.task->seq : 0) +
                " r2=" + std::to_string(r2.task ? r2.task->seq : 0) +
                " probes=" + std::to_string(probes));
    }

    // 5. 本地优先：远端序号更早也不先帮领。
    {
        std::unique_ptr<HoQueue> iq[4], cq[4];
        for (int n = 0; n < 4; ++n) {
            iq[n].reset(new HoQueue(16));
            cq[n].reset(new HoQueue(16));
        }
        HoQueue* raw[4] = {iq[0].get(), iq[1].get(), iq[2].get(), iq[3].get()};
        HoTask local = task(100), remote = task(1);
        iq[0]->push(&local);
        iq[1]->push(&remote);
        LocalPick p = pop_local(iq[0].get(), cq[0].get(), PickRule::BySeq,
                                 nullptr);
        size_t cursor = 0, probes = 0, rounds = 0;
        bool ok = p.task == &local && !p.from_cont;
        if (p.task == nullptr) {
            RemotePick r = probe_remote(raw, 0, cursor, probes, rounds);
            ok = false;
            (void)r;
        }
        add("local_first", ok, "local seq=100 remote seq=1");
    }

    // 6. 轮转游标：三个远端都有任务时，连续三轮的首次探查节点依次轮转。
    {
        std::unique_ptr<HoQueue> iq[4];
        for (int n = 0; n < 4; ++n) iq[n].reset(new HoQueue(16));
        HoQueue* raw[4] = {iq[0].get(), iq[1].get(), iq[2].get(), iq[3].get()};
        HoTask a = task(11), b = task(22), c = task(33);
        iq[1]->push(&a);
        iq[2]->push(&b);
        iq[3]->push(&c);
        size_t cursor = 0, probes = 0, rounds = 0;
        RemotePick r1 = probe_remote(raw, 0, cursor, probes, rounds);
        RemotePick r2 = probe_remote(raw, 0, cursor, probes, rounds);
        RemotePick r3 = probe_remote(raw, 0, cursor, probes, rounds);
        add("cursor_rotation",
            r1.node == 1 && r2.node == 2 && r3.node == 3 && probes == 3,
            "nodes=" + std::to_string(r1.node) + "," +
                std::to_string(r2.node) + "," + std::to_string(r3.node));
    }

    size_t bad = 0;
    std::string rows;
    for (size_t i = 0; i < cases.size(); ++i) {
        if (!cases[i].ok) ++bad;
        rows += std::string(i ? ",\n" : "") + "  {\"case\":\"" + cases[i].name +
                "\",\"ok\":" + (cases[i].ok ? "true" : "false") +
                ",\"detail\":\"" + jesc2(cases[i].detail) + "\"}";
    }
    std::ofstream f(out_json, std::ios::trunc);
    if (!f) throw std::runtime_error("schedcheck: 打不开 " + out_json);
    f << "{\n  \"ok\":" << (bad == 0 ? "true" : "false")
      << ",\n  \"cases\":[\n" << rows << "\n  ]\n}\n";
    return bad;
}
