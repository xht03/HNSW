#include "bench/point.h"
#include "bench/numa.h"
#include "bench/platform.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>

void pin_to_cpu(int cpu, ThreadStat& st) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    st.pin_rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    st.observed_cpu = sched_getcpu();
}

double percentile(const std::vector<uint32_t>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    double idx = p * (static_cast<double>(sorted.size()) - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - static_cast<double>(lo);
    return static_cast<double>(sorted[lo]) * (1.0 - frac) +
           static_cast<double>(sorted[hi]) * frac;
}

namespace {

// Phase 2B v1.2：取 /proc/self/numa_maps 中该地址对应 VMA 的一行（去掉起始
// 地址，保留策略与 N* 页数）。level-0 是独立 mmap，基址就是 VMA 起点，
// 因此按起始地址精确匹配；匹配不到返回空串，由验收判失败，不做猜测。
std::string numa_maps_detail_for_address_impl(const void* addr) {
    if (addr == nullptr) return std::string();
    const unsigned long want = reinterpret_cast<unsigned long>(addr);
    std::ifstream in("/proc/self/numa_maps");
    if (!in) return std::string();
    std::string line;
    while (std::getline(in, line)) {
        char* end = nullptr;
        const unsigned long start = std::strtoul(line.c_str(), &end, 16);
        if (end == line.c_str()) continue;
        if (start > want) break;   // 按起始地址升序，后面的不可能命中
        if (start != want) continue;
        std::string rest(end);
        const size_t first = rest.find_first_not_of(" \t");
        return first == std::string::npos ? std::string() : rest.substr(first);
    }
    return std::string();
}

// 抽样核对一块分配的**实际页面落点**（move_pages，不迁移任何页）。
// 调用点必须在计时外：这里只读页表，不触碰被测代码路径。
// total = 成功读到 node 的页数；failed = move_pages 失败/未知的页数。
// failed 必须单独记录，不能从分母里静默消失。
void sample_alloc_pages(void* base, size_t bytes, long (&per_node)[8],
                        long& total, long& failed) {
    for (int i = 0; i < 8; ++i) per_node[i] = 0;
    total = 0;
    failed = 0;
    if (base == nullptr || bytes == 0) return;
    const size_t page = 4096;
    const size_t npages = std::max<size_t>(1, bytes / page);
    const size_t want = std::min<size_t>(128, npages);
    std::vector<void*> addrs;
    addrs.reserve(want);
    for (size_t s = 0; s < want; ++s) {
        const size_t p = (want > 1) ? (npages - 1) * s / (want - 1) : 0;
        addrs.push_back(static_cast<char*>(base) + p * page);
    }
    const std::vector<int> status = page_nodes_via_move_pages(addrs);
    for (int nd : status) {
        if (nd >= 0 && nd < 8) {
            ++per_node[nd];
            ++total;
        } else {
            ++failed;
        }
    }
}

// 索引 level-0 主数据块抽样。步长强制为奇数，避免与四路 page interleave
// 的周期 4 同相；这样每个 node 的样本份额不会被抽样节拍系统性放大/缩小。
// 只读 move_pages，不迁移页面；调用点都在计时窗口之外。
void sample_index_pages(hnswlib::HierarchicalNSW<float>* ix,
                        std::vector<long>& per_node,
                        long& total, long& failed) {
    per_node.assign(8, 0);
    total = 0;
    failed = 0;
    if (ix == nullptr) return;
    const char* base = ix->placementDataLevel0Base();
    const size_t bytes = ix->getCurrentElementCount() * ix->placementSizeDataPerElement();
    if (base == nullptr || bytes == 0) return;
    const size_t page = 4096;
    const size_t npages = std::max<size_t>(1, bytes / page);
    const size_t want = std::min<size_t>(128, npages);
    size_t stride = std::max<size_t>(1, npages / want);
    if ((stride % 4) == 0) ++stride;   // 与 4-way interleave 脱相
    std::vector<void*> addrs;
    addrs.reserve(want);
    for (size_t s = 0; s < want; ++s) {
        const size_t p = (s * stride) % npages;
        addrs.push_back(const_cast<char*>(base) + p * page);
    }
    const std::vector<int> status = page_nodes_via_move_pages(addrs);
    for (int nd : status) {
        if (nd >= 0 && nd < 8) {
            ++per_node[nd];
            ++total;
        } else {
            ++failed;
        }
    }
}

// Phase 2B v1.1：采样一个 worker 的四类工作区。post=false 记到 ws_pre_*，
// post=true 记到 ws_post_*。只在计时窗口之外调用；只读页表，不迁移页面。
// 调用时四类工作区都必须仍然存活（visited 在 post 采样之后才释放）。
void sample_worker_workspace(ThreadStat& st, bool post) {
    long (*pages)[8] = post ? st.ws_post_pages : st.ws_pre_pages;
    long* total = post ? st.ws_post_total : st.ws_pre_total;
    long* failed = post ? st.ws_post_failed : st.ws_pre_failed;
    if (st.visited != nullptr) {
        sample_alloc_pages(st.visited->mass, st.visited->memoryBytes(),
                           pages[0], total[0], failed[0]);
    }
    sample_alloc_pages(st.qcopy.data(), st.qcopy.size() * sizeof(float),
                       pages[1], total[1], failed[1]);
    sample_alloc_pages(st.gtcopy.data(), st.gtcopy.size() * sizeof(int32_t),
                       pages[2], total[2], failed[2]);
    sample_alloc_pages(st.lat_ns.data(), st.lat_ns.capacity() * sizeof(uint32_t),
                       pages[3], total[3], failed[3]);
}

// Phase 2C-1：热点副本证据快照（数据区与映射区分开）。
// post=false 记 after_warmup，post=true 记 after_run。只在计时窗口外调用；
// 只读页表（move_pages）与 /proc/self/numa_maps，不迁移任何页。
// 每个区域记录：逐 node 的页分布、抽样页数、探测失败数、numa_maps 策略。
void sample_hot_snapshot(hnswlib::HierarchicalNSW<float>* ix, bool post,
                         PointResult& r) {
    if (ix == nullptr || !ix->hotEnabled()) return;
    const auto infos = ix->hotNodeInfos();
    const size_t n = infos.size();

    std::vector<std::vector<long>>& data_pages =
        post ? r.hot_data_pages_after_run : r.hot_data_pages_after_warmup;
    std::vector<long>& data_sampled =
        post ? r.hot_data_sampled_after_run : r.hot_data_sampled_after_warmup;
    std::vector<long>& data_failed =
        post ? r.hot_data_failed_after_run : r.hot_data_failed_after_warmup;
    std::vector<std::string>& data_maps =
        post ? r.hot_data_numa_maps_after_run : r.hot_data_numa_maps_after_warmup;
    std::vector<std::vector<long>>& map_pages =
        post ? r.hot_mapping_pages_after_run : r.hot_mapping_pages_after_warmup;
    std::vector<long>& map_sampled =
        post ? r.hot_mapping_sampled_after_run : r.hot_mapping_sampled_after_warmup;
    std::vector<long>& map_failed =
        post ? r.hot_mapping_failed_after_run : r.hot_mapping_failed_after_warmup;
    std::vector<std::string>& map_maps =
        post ? r.hot_mapping_numa_maps_after_run : r.hot_mapping_numa_maps_after_warmup;

    data_pages.assign(n, std::vector<long>(8, 0));
    data_sampled.assign(n, 0);
    data_failed.assign(n, 0);
    data_maps.assign(n, std::string());
    map_pages.assign(n, std::vector<long>(8, 0));
    map_sampled.assign(n, 0);
    map_failed.assign(n, 0);
    map_maps.assign(n, std::string());

    for (size_t i = 0; i < n; ++i) {
        long per_node[8];
        void* dbase = reinterpret_cast<void*>(static_cast<uintptr_t>(infos[i].base));
        sample_alloc_pages(dbase, infos[i].mapped_bytes,
                           per_node, data_sampled[i], data_failed[i]);
        for (int k = 0; k < 8; ++k) data_pages[i][k] = per_node[k];
        if (dbase != nullptr) data_maps[i] = numa_maps_line_for_address(dbase);

        void* mbase = reinterpret_cast<void*>(
            static_cast<uintptr_t>(infos[i].mapping_base));
        sample_alloc_pages(mbase, infos[i].mapping_mapped_bytes,
                           per_node, map_sampled[i], map_failed[i]);
        for (int k = 0; k < 8; ++k) map_pages[i][k] = per_node[k];
        if (mbase != nullptr) map_maps[i] = numa_maps_line_for_address(mbase);
    }
}

// 热点副本身份（与采样无关的常量字段）。
void fill_hot_identity(hnswlib::HierarchicalNSW<float>* ix, PointResult& r) {
    if (ix == nullptr) return;
    r.hot_evidence_state = ix->hotEnabled() ? "collected" : "not_applicable";
    if (!ix->hotEnabled()) return;
    r.hot_layout = ix->hotDirect() ? "direct" : "bitmap";
    r.hot_slots = ix->hotSlots();
    r.hot_total_bytes = ix->hotTotalBytes();
    r.hot_control_bytes = ix->hotControlBytes();
    r.hot_budget_bytes = ix->hotBudgetBytes();
    r.hot_budget_fraction_x1000 =
        static_cast<long>(ix->hotBudgetFraction() * 1000.0 + 0.5);
    r.hot_source = ix->hotSource();
    r.hot_mapping_bytes_per_node = ix->hotMappingBytesPerNodeValue();
    const auto infos = ix->hotNodeInfos();
    r.hot_node_count = infos.size();
    r.hot_data_base.clear();
    r.hot_mapping_base.clear();
    r.hot_data_mapped_bytes.clear();
    r.hot_mapping_mapped_bytes.clear();
    for (const auto& i : infos) {
        r.hot_data_base.push_back(static_cast<long>(i.base));
        r.hot_mapping_base.push_back(static_cast<long>(i.mapping_base));
        r.hot_data_mapped_bytes.push_back(static_cast<long>(i.mapped_bytes));
        r.hot_mapping_mapped_bytes.push_back(static_cast<long>(i.mapping_mapped_bytes));
    }
}

}  // namespace

std::string numa_maps_line_for_address(const void* addr) {
    return numa_maps_detail_for_address_impl(addr);
}

// P3-05：把匿名命名空间里的只读采样原样导出给 batch4。
void sample_worker_workspace_ext(ThreadStat& st, bool post) {
    sample_worker_workspace(st, post);
}

void sample_region_pages_ext(void* base, size_t bytes, long (&per_node)[8],
                             long& total, long& failed) {
    sample_alloc_pages(base, bytes, per_node, total, failed);
}

void sample_index_pages_ext(hnswlib::HierarchicalNSW<float>* ix,
                            std::vector<long>& per_node, long& total,
                            long& failed) {
    sample_index_pages(ix, per_node, total, failed);
}

// Phase 2C-0：从 /proc/self/status 读 VmRSS / VmHWM（kB）。只读，不改任何状态。
namespace {
void read_status_kb(long& rss_kb, long& hwm_kb) {
    rss_kb = 0;
    hwm_kb = 0;
    std::ifstream in("/proc/self/status");
    std::string key;
    while (in >> key) {
        if (key == "VmRSS:") {
            long v = 0;
            in >> v;
            rss_kb = v;
        } else if (key == "VmHWM:") {
            long v = 0;
            in >> v;
            hwm_kb = v;
        }
        std::string rest;
        std::getline(in, rest);
    }
}
}  // namespace

void init_worker_workspace(ThreadStat& st, int node, size_t element_cap,
                           const vecio::VecSet& queries, const vecio::IntSet& gt,
                           size_t lat_cap) {
    st.ws_node = node;
    // 绑核之后才调用：只影响本线程之后发生的分配。
    st.ws_bind_rc = (node >= 0) ? bind_allocations_to_node(node) : -1;

    // visited：容量覆盖整个索引的元素上限；独占，不进共享池。
    st.visited = new hnswlib::VisitedList(static_cast<int>(element_cap));
    st.visited->touchPages();

    // 查询向量 / GT：每 worker 一份本 node 副本。chunked 调度下任何 worker
    // 都可能领到任何查询，所以复制全集而不是静态分区。
    st.qcopy.resize(queries.n * queries.dim);
    if (!queries.data.empty()) {
        std::memcpy(st.qcopy.data(), queries.data.data(),
                    st.qcopy.size() * sizeof(float));
    }
    st.gtcopy.resize(gt.n * gt.dim);
    if (!gt.data.empty()) {
        std::memcpy(st.gtcopy.data(), gt.data.data(),
                    st.gtcopy.size() * sizeof(int32_t));
    }

    // 延迟缓冲：容量一次到位并写满触页，计时循环内不再 realloc。
    if (lat_cap > 0) {
        st.lat_ns.resize(lat_cap);
        std::memset(st.lat_ns.data(), 0, st.lat_ns.size() * sizeof(uint32_t));
        st.lat_ns.clear();
    }

    // 计时外核查实际落点；不满足本地由验收端拒收，而不是"相信 malloc 的线程"。
    sample_alloc_pages(st.visited->mass, st.visited->memoryBytes(),
                       st.ws_visited_pages, st.ws_visited_total, st.ws_visited_failed);
    sample_alloc_pages(st.qcopy.data(), st.qcopy.size() * sizeof(float),
                       st.ws_q_pages, st.ws_q_total, st.ws_q_failed);
    sample_alloc_pages(st.gtcopy.data(), st.gtcopy.size() * sizeof(int32_t),
                       st.ws_gt_pages, st.ws_gt_total, st.ws_gt_failed);
    sample_alloc_pages(st.lat_ns.data(), st.lat_ns.capacity() * sizeof(uint32_t),
                       st.ws_lat_pages, st.ws_lat_total, st.ws_lat_failed);

    // 恢复本线程默认策略；工作区已由首次触页落位。
    if (node >= 0) reset_allocation_policy();
}

// 两阶段启动：所有线程绑好核、就位后，主线程才放行并计时。
//
// indices/replica_nodes/cpu_to_node：单副本时 indices.size()==1，每线程用它；
// REPLICATED 时每个 worker 按**自己 CPU 所在的 node** 选对应副本。
// 这就是"同一 harness 只切换索引地址与副本选择"，进程模型/查询划分/计时
// 架构与 SINGLE/INTERLEAVE 完全相同。
PointResult run_point(const std::vector<hnswlib::HierarchicalNSW<float>*>& indices,
                             const std::vector<int>& replica_nodes,
                             const std::vector<int>& cpu_to_node,
                             const vecio::VecSet& queries,
                             const vecio::IntSet& gt,
                             size_t k,
                             size_t threads,
                             const std::vector<int>& cpus,
                             size_t warmup,
                             double min_seconds,
                             size_t lat_cap,
                             const std::string& sched,
                             const std::string& runtime) {
    const size_t nq = queries.n;
    const bool controlled = (runtime == "controlled");
    PointResult r;
    r.replica_workers.assign(indices.size(), 0);
    r.replica_queries.assign(indices.size(), 0);
    if (indices.empty()) throw std::runtime_error("run_point: indices 为空");

    // visited 数组的容量必须覆盖所有副本的元素上限（内部 id 是 0..n-1）。
    size_t element_cap = 0;
    for (auto* ix : indices) element_cap = std::max(element_cap, ix->getMaxElements());

    // ---- 每个 worker 各自预热 ----
    // 【为什么不在主线程上统一预热】
    //   原先的写法是主线程未绑核、单线程预热一遍，然后 worker 线程直接开跑。
    //   但 worker 各自的 TLB / 分支预测 / 私有缓存状态是冷的，而 T=1 时 reps
    //   只有 2~3，冷的第一遍占了测量窗口的 1/3 到 1/2 —— T=1 是被系统性压低的，
    //   而 T=1 又是 speedup 的分母，于是所有 speedup/efficiency 数字都被抬高。
    //   现在改成：每个 worker 先绑核、在自己的分区上热身，热完才放行计时。
    const size_t chunk = (nq + threads - 1) / threads;

    std::vector<ThreadStat> stats(threads);

    std::atomic<int> warmed{0};      // 阶段一：已绑核 + 已热身
    std::atomic<bool> reps_ready{false};  // 主线程算好 reps 后置位
    std::atomic<int> armed{0};       // 阶段二：已读到 reps、在等放行
    std::atomic<bool> go{false};
    size_t reps = 1;
    uint64_t t0 = 0;

    for (size_t t = 0; t < threads; ++t) {
        // 先按一个保守上界预留，避免计时循环里 realloc（reps 稍后会修正）
        // controlled 的缓冲必须由 worker 自己在本 node 分配，主线程不预分配。
        if (!controlled) {
            stats[t].lat_ns.reserve(std::min(lat_cap, chunk * 4 + 16));
        }
    }

    // ---- 三种调度器 ----
    //   static  : 每条线程分到固定的一块查询，零共享状态、零同步开销。
    //             但线程速度不均时会浪费 —— 快的先干完就空等，墙钟由最慢那条决定。
    //   atomic  : 共享游标，一条一条领。快的自动多领，负载自动均衡；
    //             代价是每条查询都要一次跨核原子操作（共享 cache line 来回搬）。
    //   chunked : 共享游标，一次领 CHUNK_GRAB 条。均衡性接近 atomic，
    //             同步开销摊薄到 1/CHUNK_GRAB（真实系统常用这种）。
    std::atomic<size_t> cursor{0};
    // 动态调度（atomic/chunked）的稳态校准：一轮跑完整个查询集，
    // 两轮之间用 atomic 相位做 barrier。所有 worker 都参与，
    // 因此测到的是与计时阶段相同的并发条件。
    std::atomic<size_t> cal_cursor{0};
    std::atomic<int> cal_arrived{0};
    std::atomic<int> cal_phase{0};
    // 【踩过的坑】total_work 必须在 reps 算出来之后再赋值。
    // 原实现写成 `const size_t total_work = nq * reps;`，此时 reps 还是 1，
    // 于是 atomic/chunked 只跑了 nq 条查询（实测窗口 0.15 s），
    // 而 static 分支用的是 reps 变量本身、窗口正常。实验一的 atomic/chunked
    // 点因此全部是 0.15 s 窗口，不能与 static 的 10 s 窗口直接比较。
    size_t total_work = 0;
    const size_t CHUNK_GRAB = 32;

    std::vector<std::thread> pool;
    pool.reserve(threads);

    for (size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            ThreadStat& st = stats[t];
            pin_to_cpu(cpus[t % cpus.size()], st);

            // 选副本：只看"这条线程钉在哪个 CPU"，与查询内容无关，
            // 因此不会把查询调度（谁跑哪条查询）变成第二个变量。
            const int my_cpu = cpus[t % cpus.size()];
            const int my_node = (my_cpu >= 0 && my_cpu < static_cast<int>(cpu_to_node.size()))
                                    ? cpu_to_node[static_cast<size_t>(my_cpu)] : -1;
            // Phase 2C-0：热点副本按 worker 所在 node 选择。未启用热点时为
            // 无效设置（TLS 值不参与任何判断）。
            hnswlib::setHotNode(my_node);
#ifdef HNSW_HOT_COUNT
            hnswlib::resetHotCounters();
#endif
            size_t ri = 0;
            if (indices.size() > 1) {
                ri = indices.size();
                for (size_t r2 = 0; r2 < indices.size(); ++r2) {
                    if (replica_nodes[r2] == my_node) { ri = r2; break; }
                }
                if (ri == indices.size()) { ri = 0; ++st.replica_fallback; }
            }
            st.replica = static_cast<int>(ri);
            hnswlib::HierarchicalNSW<float>& index = *indices[ri];

            // controlled：绑核之后立即分配本 worker 的查询上下文，并首次触页。
            // 分配、触页、落点核查都在计时外（以及 reps 校准之前）。
            if (controlled) {
                init_worker_workspace(st, my_node, element_cap, queries, gt, lat_cap);
            }

            // 统一的查询入口：old 走共享 visited 池（借还锁），controlled 用
            // 本 worker 独占的 visited 数组。搜索算法/预取/ef 同一条代码路径。
            auto search_one = [&](size_t q) {
                if (controlled) {
                    const void* qp = st.qcopy.data() + q * queries.dim;
                    return index.searchKnnWithVisited(qp, k, st.visited);
                }
                return index.searchKnn(queries[q], k);
            };

            const size_t begin = std::min(nq, t * chunk);
            const size_t end = std::min(nq, begin + chunk);
            const size_t mine = end - begin;

            // 阶段一：热身（不计时）。正好 warmup 条，按需绕着分区循环。
            if (mine > 0 && warmup > 0) {
                const uint64_t w0 = now_ns();
                for (size_t i = 0; i < warmup; ++i) {
                    auto res = search_one(begin + (i % mine));
                    while (!res.empty()) res.pop();
                }
                const uint64_t w1 = now_ns();
                st.per_query_ns = static_cast<double>(w1 - w0) / static_cast<double>(warmup);
            } else {
                st.per_query_ns = 1e5;
            }

            // 稳态校准遍（不计时）。
            // 【为什么需要】预热的前几条是冷的（TLB/LLC/分支预测），用它们
            // 估出的 per_query 偏慢，reps 会被算小，实测窗口只有 14–18 s，
            // 达不到计划要求的 ≥20 s。这里用**与计时同并发**的完整分区
            // 重新测 per_query，之后主线程再按它算 reps。
            // 跑两遍、只计第二遍：第一遍把各线程的 TLB/LLC 带到稳态，
            // 第二遍才接近计时阶段的真实速度（踩过：只跑一遍仍偏慢 28%）。
            // 只对 static 有意义（atomic/chunked 的份额由共享游标决定）。
            if (sched == "static" && mine > 0) {
                for (int pass = 0; pass < 2; ++pass) {
                    const uint64_t c0 = now_ns();
                    for (size_t i = begin; i < end; ++i) {
                        auto res = search_one(i);
                        while (!res.empty()) res.pop();
                    }
                    const uint64_t c1 = now_ns();
                    st.per_query_ns = static_cast<double>(c1 - c0) / static_cast<double>(mine);
                }
            } else if (sched != "static") {
                // 动态调度：所有 worker 共享 cal_cursor，两轮之间 barrier。
                // 测到的 per_query 是"该线程在真实并发下的每查询耗时"。
                //
                // 【必须所有 worker 都进来，不能加 mine>0 守卫】
                // 校准走的是共享 cal_cursor，与静态分区无关；而 barrier 等的是
                // threads 个到达者。nq < threads 时（如 nq=33,T=32,chunk=2，
                // 只有 17 个线程有非空静态分区）旧代码用 mine>0 过滤，那 17 个
                // 永远等不到第 32 个到达者，主线程也等不到 warmed==threads，
                // 整批任务卡死（源码审查 F6）。
                // mine==0 的线程在这里照样领到 cal_cursor 的块，cnt>0。
                for (int pass = 0; pass < 2; ++pass) {
                    while (cal_phase.load() < pass) CPU_PAUSE();
                    const uint64_t c0 = now_ns();
                    size_t cnt = 0;
                    size_t idx2;
                    while ((idx2 = cal_cursor.fetch_add(CHUNK_GRAB)) < nq) {
                        const size_t stop2 = std::min(idx2 + CHUNK_GRAB, nq);
                        for (size_t q = idx2; q < stop2; ++q) {
                            auto res = search_one(q);
                            while (!res.empty()) res.pop();
                            ++cnt;
                        }
                    }
                    const uint64_t c1 = now_ns();
                    st.per_query_ns = cnt ? static_cast<double>(c1 - c0) / static_cast<double>(cnt)
                                          : 1e5;
                    const int arrived = cal_arrived.fetch_add(1) + 1;
                    if (arrived == static_cast<int>(threads)) {
                        cal_arrived.store(0);
                        cal_cursor.store(0);
                        cal_phase.fetch_add(1);
                    } else {
                        while (cal_phase.load() == pass) CPU_PAUSE();
                    }
                }
            }

            // 跑一条查询：三种调度器共用。count_recall 保证每个查询只计一次召回。
            auto do_query = [&](size_t q, bool count_recall) {
                const uint64_t q0 = now_ns();
                auto res = search_one(q);
                const uint64_t q1 = now_ns();

                if (st.lat_ns.size() < lat_cap) {
                    st.lat_ns.push_back(static_cast<uint32_t>(std::min<uint64_t>(q1 - q0, 0xFFFFFFFFull)));
                }
                if (count_recall) {
                    // hnswlib 返回的是最大堆（堆顶最远），取 label 做集合召回
                    const int32_t* truth = controlled
                        ? (st.gtcopy.data() + q * gt.dim)
                        : gt[q];
                    while (!res.empty()) {
                        const hnswlib::labeltype label = res.top().second;
                        res.pop();
                        const size_t gk = std::min(k, gt.dim);
                        for (size_t g = 0; g < gk; ++g) {
                            if (static_cast<hnswlib::labeltype>(truth[g]) == label) { ++st.hits; break; }
                        }
                        ++st.recall_total;
                    }
                } else {
                    while (!res.empty()) res.pop();
                }
                ++st.done;
            };

            warmed.fetch_add(1, std::memory_order_release);
            while (!reps_ready.load(std::memory_order_acquire)) CPU_PAUSE();

            // 阶段二：拿到 reps，就位等放行（reps_ready 带 release/acquire，reps 可见）
            armed.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) CPU_PAUSE();

            if (sched == "static") {
                for (size_t rep = 0; rep < reps; ++rep) {
                    // rep == 0 那一遍顺便算 recall（只算一遍，别重复记）
                    for (size_t i = begin; i < end; ++i) do_query(i, rep == 0);
                }
            } else if (sched == "atomic") {
                size_t i;
                while ((i = cursor.fetch_add(1, std::memory_order_relaxed)) < total_work) {
                    do_query(i % nq, i < nq);   // 第一轮（i < nq）顺便算 recall
                }
            } else {   // chunked
                while (true) {
                    const size_t start = cursor.fetch_add(CHUNK_GRAB, std::memory_order_relaxed);
                    if (start >= total_work) break;
                    const size_t stop = std::min(start + CHUNK_GRAB, total_work);
                    for (size_t i = start; i < stop; ++i) do_query(i % nq, i < nq);
                }
            }

            // 生命周期：visited 数组归本 worker，但**不在线程退出时释放**。
            // Phase 2B v1.1 要求在计时结束后、工作区仍存活时再采样一次落点，
            // 因此由 run_point 在 post 采样完成后统一释放（t1 之后，计时窗口外）。
        });
    }

    // 等所有 worker 热完身
    while (warmed.load(std::memory_order_acquire) < static_cast<int>(threads)) CPU_PAUSE();

    // 预热/校准完成、放行计时之前的工作区落点基线。此时所有 worker 都在
    // 等 reps_ready，不产生新分配；采样只读页表，且在计时窗口之外。
    if (controlled) {
        for (auto& s : stats) sample_worker_workspace(s, false);
    }

    // 预热后、计时前的索引落点基线。所有 worker 此时都在等 reps_ready，
    // 不产生内存流量；本函数只读页表。
    r.index_pages_after_warmup.resize(indices.size());
    r.index_sampled_after_warmup.assign(indices.size(), 0);
    r.index_failed_after_warmup.assign(indices.size(), 0);
    // Phase 2B v1.2：逐对象记录 level-0 区域身份、mbind 返回值和 numa_maps
    // 策略。这些是“对象归属”证据，与进程级分布分开保存。
    r.index_level0_policy.clear();
    r.index_level0_base.clear();
    r.index_level0_mapped_bytes.clear();
    r.index_level0_capacity_bytes.clear();
    r.index_level0_used_bytes.clear();
    r.index_level0_mbind_rc.clear();
    r.index_level0_is_mmap.clear();
    r.index_level0_numa_maps_after_warmup.clear();
    r.index_level0_numa_maps_after_run.clear();
    for (size_t i = 0; i < indices.size(); ++i) {
        const char* b = indices[i]->placementDataLevel0Base();
        r.index_level0_policy.push_back(indices[i]->placementLevel0Policy());
        r.index_level0_base.push_back(reinterpret_cast<long>(b));
        r.index_level0_mapped_bytes.push_back(
            static_cast<long>(indices[i]->placementLevel0MappedBytes()));
        r.index_level0_capacity_bytes.push_back(
            static_cast<long>(indices[i]->placementLevel0CapacityBytes()));
        r.index_level0_used_bytes.push_back(
            static_cast<long>(indices[i]->getCurrentElementCount() *
                              indices[i]->placementSizeDataPerElement()));
        r.index_level0_mbind_rc.push_back(
            static_cast<long>(indices[i]->placementLevel0MbindRc()));
        r.index_level0_is_mmap.push_back(
            indices[i]->placementLevel0IsMmap() ? 1 : 0);
        r.index_level0_numa_maps_after_warmup.push_back(
            numa_maps_line_for_address(b));
        r.index_level0_numa_maps_after_run.push_back(std::string());
    }
    for (size_t i = 0; i < indices.size(); ++i) {
        sample_index_pages(indices[i], r.index_pages_after_warmup[i],
                           r.index_sampled_after_warmup[i],
                           r.index_failed_after_warmup[i]);
    }

    // Phase 2C-1：预热后、计时前的热点数据区/映射区落点，以及工作区仍存活
    // 时的 RSS/HWM。此刻所有 worker 都在等 reps_ready，不产生新分配；
    // 采样只读页表与 /proc，且全在计时窗口之外。
    fill_hot_identity(indices[0], r);
    sample_hot_snapshot(indices[0], false, r);
    read_status_kb(r.rss_kb_after_warmup, r.hwm_kb_after_warmup);

    // 用每查询耗时来定 reps，保证测量时长 >= min_seconds。
    // 【static vs 动态调度】static 每个线程固定分区，墙钟由最慢线程决定，用 worst；
    // 动态调度（atomic/chunked）快的线程会多领，墙钟由**平均**每查询耗时决定，
    // 用 worst 会把 reps 算小（实测窗口只有 15–16 s）。所以动态用 mean。
    double worst_per_query_ns = 1.0;
    double sum_per_query_ns = 0.0;
    for (const auto& s : stats) {
        worst_per_query_ns = std::max(worst_per_query_ns, s.per_query_ns);
        sum_per_query_ns += s.per_query_ns;
    }
    const double typical_per_query_ns =
        (sched == "static") ? worst_per_query_ns
                            : std::max(1.0, sum_per_query_ns / static_cast<double>(threads));
    if (chunk > 0) {
        const double pass_ns = typical_per_query_ns * static_cast<double>(chunk);
        // 安全系数：校准遍比计时阶段冷（查询集/索引页还没被反复踩热），
        // 动态调度上实测校准偏慢约 35–40%，所以用 1.60；static 用 1.20。
        // 宁可窗口略长，也不要短于承诺的 ≥20 s。
        const double safety = (sched == "static") ? 1.20 : 1.60;
        reps = static_cast<size_t>(std::ceil(safety * min_seconds * 1e9 / std::max(pass_ns, 1.0)));
    }
    // 下限 3 遍：避免任何一个单独的一遍主导整个测量窗口
    reps = std::max<size_t>(3, std::min<size_t>(reps, 100000));
    r.reps = reps;
    for (auto& s : stats) {
        if (s.lat_ns.capacity() < std::min(lat_cap, chunk * reps + 16)) {
            s.lat_ns.reserve(std::min(lat_cap, chunk * reps + 16));
        }
    }

    reps_ready.store(true, std::memory_order_release);
    while (armed.load(std::memory_order_acquire) < static_cast<int>(threads)) CPU_PAUSE();

    total_work = nq * reps;   // 必须在 reps 确定之后、放行之前
    t0 = now_ns();
    go.store(true, std::memory_order_release);
    for (auto& th : pool) th.join();
    const uint64_t t1 = now_ns();

    // 计时窗口结束、worker 已退出后的索引落点。用于判断 AutoNUMA 是否在
    // 测量期间把索引页迁走；与 after_warmup 比较，而不是拿进程级比例顶替。
    r.index_pages_after_run.resize(indices.size());
    r.index_sampled_after_run.assign(indices.size(), 0);
    r.index_failed_after_run.assign(indices.size(), 0);
    for (size_t i = 0; i < indices.size(); ++i) {
        sample_index_pages(indices[i], r.index_pages_after_run[i],
                           r.index_sampled_after_run[i],
                           r.index_failed_after_run[i]);
        r.index_level0_numa_maps_after_run[i] =
            numa_maps_line_for_address(indices[i]->placementDataLevel0Base());
    }

    // Phase 2C-1：测量后的热点数据区/映射区落点；RSS/HWM 在 visited 释放前读。
    // 与 after_warmup 比较，判断测量期间 AutoNUMA 是否把热点页迁走。
    sample_hot_snapshot(indices[0], true, r);
    read_status_kb(r.rss_kb_after_run, r.hwm_kb_after_run);

    // 计时结束（t1 已记录）后的工作区落点。visited 仍在，query/GT/latency
    // 仍是本 worker 的存活缓冲；采样完再统一释放 visited。全部在窗口外。
    if (controlled) {
        for (auto& s : stats) sample_worker_workspace(s, true);
        for (auto& s : stats) {
            delete s.visited;
            s.visited = nullptr;
        }
    }

    // ---- 汇总 ----
    r.wall_s = static_cast<double>(t1 - t0) / 1e9;
    std::vector<uint32_t> merged;
    long long hits = 0, recall_total = 0;
    if (controlled) {
        r.ws_init_node_pages.assign(4, std::vector<long>(8, 0));
        r.ws_pre_node_pages.assign(4, std::vector<long>(8, 0));
        r.ws_post_node_pages.assign(4, std::vector<long>(8, 0));
        r.ws_pre_remote.assign(4, 0);
        r.ws_pre_sampled.assign(4, 0);
        r.ws_pre_failed.assign(4, 0);
        r.ws_post_remote.assign(4, 0);
        r.ws_post_sampled.assign(4, 0);
        r.ws_post_failed.assign(4, 0);
    }
    for (auto& s : stats) {
        r.total_queries += s.done;
        hits += s.hits;
        recall_total += s.recall_total;
        if (s.pin_rc != 0 && r.pin_err.empty()) {
            r.pin_err = "pthread_setaffinity_np rc=" + std::to_string(s.pin_rc);
        }
        if (s.observed_cpu >= 0) r.observed_cpus.push_back(s.observed_cpu);
        if (s.replica >= 0 && static_cast<size_t>(s.replica) < r.replica_workers.size()) {
            r.replica_workers[static_cast<size_t>(s.replica)] += 1;
            r.replica_queries[static_cast<size_t>(s.replica)] += s.done;
        }
        r.replica_fallbacks += static_cast<size_t>(s.replica_fallback);
        r.per_thread_done.push_back(s.done);
        r.per_thread_cpu.push_back(s.observed_cpu);
        r.per_thread_replica.push_back(s.replica);
        if (controlled) {
            r.per_thread_ws_node.push_back(s.ws_node);
            r.per_thread_ws_bind_rc.push_back(s.ws_bind_rc);
            auto remote = [&](long (&pages)[8], long total) -> long {
                const long local = (s.ws_node >= 0 && s.ws_node < 8) ? pages[s.ws_node] : 0;
                return total > 0 ? total - local : 0;
            };
            r.per_thread_ws_visited_remote.push_back(
                remote(s.ws_visited_pages, s.ws_visited_total));
            r.per_thread_ws_visited_total.push_back(s.ws_visited_total);
            r.per_thread_ws_visited_failed.push_back(s.ws_visited_failed);
            r.per_thread_ws_q_remote.push_back(remote(s.ws_q_pages, s.ws_q_total));
            r.per_thread_ws_q_total.push_back(s.ws_q_total);
            r.per_thread_ws_q_failed.push_back(s.ws_q_failed);
            r.per_thread_ws_gt_remote.push_back(remote(s.ws_gt_pages, s.ws_gt_total));
            r.per_thread_ws_gt_total.push_back(s.ws_gt_total);
            r.per_thread_ws_gt_failed.push_back(s.ws_gt_failed);
            r.per_thread_ws_lat_remote.push_back(remote(s.ws_lat_pages, s.ws_lat_total));
            r.per_thread_ws_lat_total.push_back(s.ws_lat_total);
            r.per_thread_ws_lat_failed.push_back(s.ws_lat_failed);

            // 三次快照的逐 node 分布（区域顺序 visited/query/gt/lat）。
            const long* init_pages[4] = {s.ws_visited_pages, s.ws_q_pages,
                                         s.ws_gt_pages, s.ws_lat_pages};
            for (int rg = 0; rg < 4; ++rg) {
                for (int nd = 0; nd < 8; ++nd) {
                    r.ws_init_node_pages[rg][nd] += init_pages[rg][nd];
                    r.ws_pre_node_pages[rg][nd] += s.ws_pre_pages[rg][nd];
                    r.ws_post_node_pages[rg][nd] += s.ws_post_pages[rg][nd];
                }
                auto add_snapshot = [&](const long (&pages)[8], long total, long failed,
                                        std::vector<long>& out_remote,
                                        std::vector<long>& out_sampled,
                                        std::vector<long>& out_failed) {
                    const long local = (s.ws_node >= 0 && s.ws_node < 8)
                                           ? pages[s.ws_node] : 0;
                    out_remote[rg] += (total > 0 ? total - local : 0);
                    out_sampled[rg] += total;
                    out_failed[rg] += failed;
                };
                add_snapshot(s.ws_pre_pages[rg], s.ws_pre_total[rg], s.ws_pre_failed[rg],
                             r.ws_pre_remote, r.ws_pre_sampled, r.ws_pre_failed);
                add_snapshot(s.ws_post_pages[rg], s.ws_post_total[rg], s.ws_post_failed[rg],
                             r.ws_post_remote, r.ws_post_sampled, r.ws_post_failed);
            }
        }
        merged.insert(merged.end(), s.lat_ns.begin(), s.lat_ns.end());
    }
    std::sort(merged.begin(), merged.end());
    r.samples = merged.size();
    r.recall = recall_total > 0 ? static_cast<double>(hits) / static_cast<double>(recall_total) : 0.0;
    r.qps = r.wall_s > 0 ? static_cast<double>(r.total_queries) / r.wall_s : 0.0;
    if (!merged.empty()) {
        double sum = 0;
        for (uint32_t v : merged) sum += v;
        r.mean_us = sum / static_cast<double>(merged.size()) / 1000.0;
        r.p50_us = percentile(merged, 0.50) / 1000.0;
        r.p95_us = percentile(merged, 0.95) / 1000.0;
        r.p99_us = percentile(merged, 0.99) / 1000.0;
        r.p999_us = percentile(merged, 0.999) / 1000.0;
    }
    std::sort(r.observed_cpus.begin(), r.observed_cpus.end());
    r.observed_cpus.erase(std::unique(r.observed_cpus.begin(), r.observed_cpus.end()),
                          r.observed_cpus.end());
    return r;
}

// ============================================================ Phase 2A 正确性门
//
// 目的：先证明 old 与 controlled 在**完整查询集**上逐查询返回相同的
// (label, distance)，再谈性能。Recall 相同不能代替逐查询一致。
//
// 并发与 tag 回绕：
//   * 每遍所有 worker 并发处理整个查询集（chunked 共享游标）。
//   * 16-bit visited tag 每个 worker 每查询 +1；每个 worker 跑够 >65536 条后
//     才记录最后一并，覆盖 reset() 的回绕路径。
//   * 第 0 遍与回绕后的最后一并必须逐查询一致（规范化排序后）。
//
// 输出是二进制 dump，跨进程比较由脚本完成；本函数只保证不变量 + 自洽。
namespace {

struct CheckSlot {
    float dist = 0;
    uint32_t label = 0;
};

void write_check_dump(const std::string& path, const std::vector<CheckSlot>& slots,
                      const std::vector<uint32_t>& counts, size_t nq, size_t k) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("打不开 check dump: " + path);
    f.write("HNSWCHK1", 8);
    const uint32_t nq32 = static_cast<uint32_t>(nq);
    const uint32_t k32 = static_cast<uint32_t>(k);
    const uint32_t ver = 1, reserved = 0;
    f.write(reinterpret_cast<const char*>(&nq32), sizeof(nq32));
    f.write(reinterpret_cast<const char*>(&k32), sizeof(k32));
    f.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    f.write(reinterpret_cast<const char*>(&reserved), sizeof(reserved));
    for (size_t q = 0; q < nq; ++q) {
        const uint32_t qid = static_cast<uint32_t>(q);
        const uint32_t n = counts[q];
        f.write(reinterpret_cast<const char*>(&qid), sizeof(qid));
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (uint32_t i = 0; i < n; ++i) {
            const CheckSlot& s = slots[q * k + i];
            uint32_t bits = 0;
            std::memcpy(&bits, &s.dist, sizeof(bits));
            f.write(reinterpret_cast<const char*>(&s.label), sizeof(s.label));
            f.write(reinterpret_cast<const char*>(&bits), sizeof(bits));
        }
    }
}

}  // namespace

CheckResult run_check(const std::vector<hnswlib::HierarchicalNSW<float>*>& indices,
                      const std::vector<int>& replica_nodes,
                      const std::vector<int>& cpu_to_node,
                      const vecio::VecSet& queries,
                      const vecio::IntSet& gt,
                      size_t k,
                      size_t threads,
                      const std::vector<int>& cpus,
                      const std::string& runtime,
                      const std::string& dump_prefix,
                      size_t max_passes,
                      size_t exact_passes) {
    const size_t nq = queries.n;
    const bool controlled = (runtime == "controlled");
    const size_t CHUNK_GRAB = 32;
    if (indices.empty()) throw std::runtime_error("run_check: indices 为空");
    if (threads == 0) throw std::runtime_error("run_check: threads=0");

    size_t element_cap = 0;
    for (auto* ix : indices) element_cap = std::max(element_cap, ix->getMaxElements());

    CheckResult cr;
    cr.query_count = nq;
    cr.k = k;
    cr.threads = threads;

    std::vector<CheckSlot> slotsA(nq * k), slotsB(nq * k);
    std::vector<uint32_t> countA(nq, 0), countB(nq, 0);
    std::vector<ThreadStat> stats(threads);
    std::vector<size_t> total_count(threads, 0);   // 每个 worker 累计执行的查询数
    std::vector<size_t> count_at_decision(threads, 0);
    std::vector<size_t> passes_per_thread(threads, 0);
#ifdef HNSW_HOT_COUNT
    // Phase 2C-0：每 worker 的热点查找计数（仅诊断二进制）。
    std::vector<unsigned long long> hot_lookups(threads, 0), hot_hits(threads, 0),
                                    hot_no_node(threads, 0);
    std::vector<std::vector<unsigned long long>> hot_used(
        threads, std::vector<unsigned long long>(8, 0));
#endif

    std::atomic<size_t> cursor{0};
    std::atomic<int> bar_count{0};
    std::atomic<int> bar_gen{0};
    std::atomic<int> pass_decision{0};   // 只由 0 号 worker 在两次 barrier 之间发布

    auto pass_barrier = [&]() {
        const int g = bar_gen.load(std::memory_order_acquire);
        if (bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<int>(threads)) {
            bar_count.store(0, std::memory_order_relaxed);
            cursor.store(0, std::memory_order_relaxed);   // 下一遍从头开始
            bar_gen.fetch_add(1, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) == g) CPU_PAUSE();
        }
    };

    const size_t kk = k;
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (size_t t = 0; t < threads; ++t) {
        stats[t].lat_ns.clear();
        pool.emplace_back([&, t]() {
            ThreadStat& st = stats[t];
            pin_to_cpu(cpus[t % cpus.size()], st);
            const int my_cpu = cpus[t % cpus.size()];
            const int my_node = (my_cpu >= 0 && my_cpu < static_cast<int>(cpu_to_node.size()))
                                    ? cpu_to_node[static_cast<size_t>(my_cpu)] : -1;
            // Phase 2C-0：worker 的热点查找按自己 node 选副本。
            hnswlib::setHotNode(my_node);
#ifdef HNSW_HOT_COUNT
            hnswlib::resetHotCounters();
#endif
            size_t ri = 0;
            if (indices.size() > 1) {
                ri = indices.size();
                for (size_t r2 = 0; r2 < indices.size(); ++r2) {
                    if (replica_nodes[r2] == my_node) { ri = r2; break; }
                }
                if (ri == indices.size()) { ri = 0; ++st.replica_fallback; }
            }
            st.replica = static_cast<int>(ri);
            hnswlib::HierarchicalNSW<float>& index = *indices[ri];

            if (controlled) {
                init_worker_workspace(st, my_node, element_cap, queries, gt, 0);
            }

            auto search_one = [&](size_t q) {
                if (controlled) {
                    const void* qp = st.qcopy.data() + q * queries.dim;
                    return index.searchKnnWithVisited(qp, kk, st.visited);
                }
                return index.searchKnn(queries[q], kk);
            };

            auto run_pass = [&](int which) {   // 0 -> dump A, 1 -> dump B, 2 -> 不记录
                size_t start;
                while ((start = cursor.fetch_add(CHUNK_GRAB, std::memory_order_relaxed)) < nq) {
                    const size_t stop = std::min(start + CHUNK_GRAB, nq);
                    for (size_t q = start; q < stop; ++q) {
                        auto res = search_one(q);
                        uint32_t cnt = 0;
                        while (!res.empty()) {
                            if (which != 2 && cnt < kk) {
                                CheckSlot& s = (which == 0 ? slotsA[q * kk + cnt]
                                                           : slotsB[q * kk + cnt]);
                                s.dist = res.top().first;
                                s.label = static_cast<uint32_t>(res.top().second);
                            }
                            res.pop();
                            ++cnt;
                        }
                        ++st.done;
                        if (which == 0) countA[q] = std::min<uint32_t>(cnt, static_cast<uint32_t>(kk));
                        else if (which == 1) countB[q] = std::min<uint32_t>(cnt, static_cast<uint32_t>(kk));
                    }
                }
            };

            size_t passes = 0;
            if (exact_passes > 0) {
                // P3-05：L 的 check 驱动固定跑 exactly N 遍（首遍记 A，末遍记 B）。
                // 不做 65536 回绕的自动加跑；回绕由小的构造用例单独覆盖。
                for (size_t pass = 0; pass < exact_passes; ++pass) {
                    const int which = (pass == 0) ? 0
                                      : (pass + 1 == exact_passes ? 1 : 2);
                    run_pass(which);
                    ++passes;
                    total_count[t] = st.done;
                    pass_barrier();
                }
                count_at_decision[t] = st.done;
            } else {
            for (size_t pass = 0; pass < max_passes; ++pass) {
                run_pass(pass == 0 ? 0 : 2);
                ++passes;
                total_count[t] = st.done;

                // 阶段 1：所有 worker 的计数发布完毕。
                pass_barrier();

                // 阶段 2：只由 0 号 worker 读取同一份快照并发布统一决定。
                // 其它 worker 在这一阶段不读 total_count，因此不会与下一遍的
                // 写回竞争；也不能把 total_count 各元素改成 atomic 就认为
                // 集体决定一致 —— 决定本身必须单点发布。
                if (t == 0) {
                    size_t mn = total_count[0];
                    for (size_t x = 1; x < threads; ++x) mn = std::min(mn, total_count[x]);
                    pass_decision.store((pass > 0 && mn > 65536) ? 1 : 0,
                                        std::memory_order_release);
                }

                // 阶段 3：决定对所有 worker 可见后才继续。
                pass_barrier();

                if (pass_decision.load(std::memory_order_acquire) != 0) {
                    count_at_decision[t] = st.done;
                    run_pass(1);
                    ++passes;
                    total_count[t] = st.done;
                    pass_barrier();
                    break;
                }
            }
            }
            passes_per_thread[t] = passes;

#ifdef HNSW_HOT_COUNT
            {
                const hnswlib::HotCounters& hc = hnswlib::hotCounters();
                hot_lookups[t] = hc.lookups;
                hot_hits[t] = hc.hits;
                hot_no_node[t] = hc.no_node;
                for (int nd = 0; nd < 8; ++nd) hot_used[t][nd] = hc.used_node[nd];
            }
#endif
            // visited 数组不在线程退出时释放：Phase 2C-0 的内存证据必须在
            // 全部工作区仍存活时采集，由 run_check 在 join 之后统一释放。
        });
    }
    for (auto& th : pool) th.join();

    // Phase 2C-0：工作区仍存活、计时窗口之外，采集进程级内存证据。
    read_status_kb(cr.rss_kb_alive, cr.hwm_kb_alive);
    if (controlled) {
        for (auto& s : stats) { delete s.visited; s.visited = nullptr; }
    }

    size_t passes = 0;
    for (size_t v : passes_per_thread) passes = std::max(passes, v);
    cr.passes = passes;
    size_t mn = count_at_decision.empty() ? 0 : count_at_decision[0];
    for (size_t v : count_at_decision) mn = std::min(mn, v);
    cr.min_queries_per_worker = mn;
    cr.wrap_covered = (mn > 65536);

    // Phase 2C-0：热点计数。非诊断二进制里保持长度一致、值全 0。
    cr.per_thread_hot_lookups.assign(threads, 0);
    cr.per_thread_hot_hits.assign(threads, 0);
    cr.per_thread_hot_no_node.assign(threads, 0);
    cr.per_thread_hot_used_node.assign(threads, std::vector<unsigned long long>(8, 0));
#ifdef HNSW_HOT_COUNT
    cr.per_thread_hot_lookups = hot_lookups;
    cr.per_thread_hot_hits = hot_hits;
    cr.per_thread_hot_no_node = hot_no_node;
    cr.per_thread_hot_used_node = hot_used;
#endif

    // ---- 规范化排序 + 自洽比较 ----
    std::vector<std::pair<float, uint32_t>> va, vb;
    size_t mismatch = 0;
    for (size_t q = 0; q < nq; ++q) {
        va.clear();
        vb.clear();
        for (uint32_t i = 0; i < countA[q]; ++i)
            va.emplace_back(slotsA[q * k + i].dist, slotsA[q * k + i].label);
        for (uint32_t i = 0; i < countB[q]; ++i)
            vb.emplace_back(slotsB[q * k + i].dist, slotsB[q * k + i].label);
        auto cmp = [](const std::pair<float, uint32_t>& a,
                      const std::pair<float, uint32_t>& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        };
        std::sort(va.begin(), va.end(), cmp);
        std::sort(vb.begin(), vb.end(), cmp);
        if (va != vb) ++mismatch;
    }
    cr.mismatch_queries = mismatch;
    cr.pass0_equals_last = (mismatch == 0);

    if (!dump_prefix.empty()) {
        cr.pass0_path = dump_prefix + ".pass0.bin";
        cr.passlast_path = dump_prefix + ".passlast.bin";
        write_check_dump(cr.pass0_path, slotsA, countA, nq, k);
        write_check_dump(cr.passlast_path, slotsB, countB, nq, k);
    }

    if (controlled) {
        long vr = 0, vt = 0, vf = 0, qr = 0, qt = 0, qf = 0, gr = 0, gtot = 0, gf = 0;
        for (auto& s : stats) {
            cr.per_thread_ws_node.push_back(s.ws_node);
            cr.per_thread_ws_bind_rc.push_back(s.ws_bind_rc);
            auto remote = [&](long (&pages)[8], long total) -> long {
                const long local = (s.ws_node >= 0 && s.ws_node < 8) ? pages[s.ws_node] : 0;
                return total > 0 ? total - local : 0;
            };
            vr += remote(s.ws_visited_pages, s.ws_visited_total);
            vt += s.ws_visited_total;
            vf += s.ws_visited_failed;
            qr += remote(s.ws_q_pages, s.ws_q_total);
            qt += s.ws_q_total;
            qf += s.ws_q_failed;
            gr += remote(s.ws_gt_pages, s.ws_gt_total);
            gtot += s.ws_gt_total;
            gf += s.ws_gt_failed;
        }
        cr.ws_visited_remote_pages = vr;
        cr.ws_visited_sampled_pages = vt;
        cr.ws_visited_probe_failed = vf;
        cr.ws_query_remote_pages = qr;
        cr.ws_query_sampled_pages = qt;
        cr.ws_query_probe_failed = qf;
        cr.ws_gt_remote_pages = gr;
        cr.ws_gt_sampled_pages = gtot;
        cr.ws_gt_probe_failed = gf;
    }
    return cr;
}
