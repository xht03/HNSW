#pragma once
// 实验五 5C：入口交接下的首次领取等待（5B 的调度补充实验）。
//
// 五臂共用发布、初始队列、领取与结果消费；四个 G 臂共用 5B 的 G 重排索引、
// 分段寻址与页归属，每条查询只运行一次上层下降，按运行时实际入口 entry0 的
// 分区入队一次，由该分区 worker 执行整个第 0 层；同节点续搜也入队。
//   A       ：5B 原始 A：原编号连续加载 + 四路页交错，初始 worker 搜到底。
//   G2      ：仅初始归属节点可领；两类队列都就绪时续搜优先（5B 原规则）。
//   G2-序   ：仅初始归属节点可领；比较两个队首的原始发布序号，较早者先领。
//   G2-帮   ：本地优先；本地两队列都取不到时，空闲节点可帮领别的节点的
//             初始任务；本地两类队列都就绪时续搜优先。
//   G2-序帮 ：同 G2-帮，但本地选择按原始发布序号比较两个队首。
//
// 负载：固定 80 条在途，按固定循环顺序发布（qid = begin + seq % count），
// 每消费一条完整结果才释放名额并发布下一条。帮领只探查其他三个节点的初始
// 队列，每 worker 独立轮转游标，每轮至多三个远端队列，每次成功只领一条；
// 续搜仍然只允许目标分区节点领取。
//
// 四种模式：
//   Check：4,000 条开发查询各一次，写 HNSWCHK1 结果 dump 与逐 qid 路由 TSV；
//          发布/起始/完成/续搜入队/领取全部逐条计数并校验恰好一次。
//   Perf ：预热 N 条并排空，然后连续计时 M 条；窗口内不写 trace/dump/逐条日志。
//   Diag ：沿用同一并发与发布规则；预热后记录 K 个完整输入循环的逐请求时刻。
//   SchedCheck：受控小例，单线程/双线程检查双队首选择、空闲帮领与续搜
//          只能本节点领取（不加载索引、不参与计时）。

#include "hnswlib/hnswlib.h"
#include "vec_io.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

enum class HoKind { Check, Perf, Diag, Stress };

// 实验七 7A：C 臂冻结决策表。ΔS 单位 µs；四档 d 的预测等候 W 也以 µs 计。
// 文件为纯文本，便于哈希与逐行复核：
//   # comment
//   delta_s_us <double>
//   bucket <i> <lo> <hi> <w_us> <n>
// 空档在标定阶段已按「最近有样本档、并列取较低档」填好，运行时只查表。
struct HoDecisionTable {
    bool enabled = false;
    double delta_s_us = 0.0;
    struct Bucket {
        size_t lo = 0, hi = 0, n = 0;
        double w_us = 0.0;
    };
    Bucket b[4];
    int n_buckets = 0;
    double predict(size_t d) const {
        for (int i = 0; i < n_buckets; ++i)
            if (d >= b[i].lo && d <= b[i].hi) return b[i].w_us;
        // 不应发生：冻结表必须覆盖 0..SIZE_MAX
        return n_buckets > 0 ? b[n_buckets - 1].w_us : 0.0;
    }
};

struct HoSpec {
    std::string arm;              // A | C | G2 | G2-序 | G2-帮 | G2-序帮
    HoKind kind = HoKind::Perf;
    size_t k = 10;
    size_t ef = 120;
    size_t threads = 40;
    size_t qid_begin = 6000;
    size_t qid_count = 4000;
    size_t inflight = 80;
    size_t warmup_requests = 320000;
    size_t timed_requests = 1200000;
    size_t diag_cycles = 4;
    std::string dump;             // check：HNSWCHK1
    std::string route;            // check：逐 qid 路由 TSV
    std::string diag_out;         // diag：逐请求时间戳 TSV
    std::string census_prefix;    // perf：<prefix>.{pre,post}.json
    std::string n2o;              // check/diag：新 id -> 原图 id
    std::vector<uint32_t> order;  // 7A：发布顺序（本地下标排列；空=原序）
    HoDecisionTable decisions;    // 7A：C 臂冻结决策表
    size_t stress_cycles = 3;     // 9：Stress 检查的完整输入循环数
};

struct HoRouteRec {
    uint32_t seq = 0;
    uint32_t qid = 0;
    uint32_t entry_new = 0;
    uint32_t entry_old = 0;
    int32_t init_node = -1;
    int32_t target_node = -1;
    int32_t up_worker = -1;
    int32_t up_node = -1;
    int32_t l0_worker = -1;
    int32_t l0_node = -1;
    float entry_dist = 0;
    uint32_t pub = 0, up_start = 0, up_done = 0, l0_start = 0, comp = 0;
    uint32_t cont_enq = 0, cont_pop = 0;
    uint32_t via_help = 0;       // 初始任务是否由别的节点的空闲 worker 帮领
    uint32_t cont_remote = 0;    // 实验九 S：续搜是否由异地空闲 worker 领取
    uint32_t action = 0;         // 7A：0 未记录, 1 交接, 2 原地
    uint32_t d_dec = 0;          // 7A：决策瞬间目标续搜队列待领条数（同节点记 0）
    float w_pred_us = 0;         // 7A：C 的预测 W
};

struct HoWorkerInfo {
    int node = -1;
    int requested_cpu = -1;
    int observed_cpu = -1;
    int proc_cpu = -1;
    int post_cpu = -1;
    int pin_rc = -1;
    size_t done = 0;
    size_t upper_done = 0;
    size_t l0_done = 0;
    size_t help_success = 0;   // 帮领成功并当场执行上层的次数
    size_t remote_probes = 0;  // 远端初始队列探查次数（含空/失败）
    size_t probe_rounds = 0;   // 完整探查轮次数
    size_t probe_empty = 0;    // 一整轮都未取到任务的轮次数（进入空闲退避）
    size_t pop_retries = 0;    // 双队首 peek/pop_if 竞争失败后的重试次数
    // 实验九 S：B 路径（本地领取 + 帮领初始任务）全部失败后，才探查其他三
    // 个节点的续搜队列。opps = 进入这条异地续搜探查分支的次数；
    // probes = 实际探查的队列数（每轮 0..3）；fail = 探查后未领取的轮次数；
    // success = 成功领到一条异地续搜的次数（每轮至多一条）。
    size_t cont_opps = 0;
    size_t cont_probes = 0;
    size_t cont_fail = 0;
    size_t cont_success = 0;
    int ws_node = -1;          // visited 工作区绑定的 node
    int ws_bind_rc = 0;        // 5C：visited 区间 mbind 到本 node 的返回码
};

struct HoResult {
    std::string arm;
    std::string kind;
    size_t k = 0;
    size_t threads = 0;
    size_t qid_begin = 0;
    size_t qid_count = 0;
    size_t inflight = 0;

    // 请求计数
    size_t warmup_requests = 0;
    size_t timed_or_diag_requests = 0;
    size_t total_requests = 0;
    size_t published = 0;
    size_t completed = 0;
    size_t completed_after_warmup = 0;
    size_t cont_enqueued = 0;
    size_t cont_popped = 0;
    size_t peak_inflight = 0;
    size_t duplicate_queries = 0;
    size_t missing_queries = 0;
    size_t bad_count_queries = 0;
    bool exactly_once = false;

    // 计时（perf/diag）
    uint64_t t0_ns = 0;
    uint64_t t1_ns = 0;
    uint64_t warmup_end_ns = 0;
    double window_seconds = 0.0;
    double qps = 0.0;
    double warmup_seconds = 0.0;

    // 节点/队列账本
    std::vector<size_t> init_enq_by_node;    // [4]
    std::vector<size_t> cont_enq_by_node;    // [4]
    std::vector<size_t> cont_pop_by_node;    // [4]
    std::vector<size_t> init_pop_by_node;    // [4]
    std::vector<size_t> queue_peak;          // [8] init0-3, cont0-3
    std::vector<HoWorkerInfo> workers;
    std::vector<int> worker_node;

    // check 路由与判定
    std::vector<HoRouteRec> routes;          // [qid_count]
    size_t cross_node = 0;                   // 初始归属节点 != 入口分区（信息性）
    size_t same_node = 0;
    // 7A：动作账本（C 两种动作、A 原地、B 交接）
    size_t act_inplace = 0;                  // action == 2
    size_t act_handoff = 0;                  // action == 1
    size_t cross_decisions = 0;              // 入口 != 上层节点、进入 C 判据的次数
    size_t cross_handoff = 0;
    size_t cross_inplace = 0;
    size_t actual_handoff = 0;               // 实际上层节点 != 实际第 0 层节点
    size_t helped_requests = 0;              // 实际上层节点 != 初始归属节点
    size_t g1_violations = 0;

    // 帮领账本（help 臂；perf/diag/check 都记账，worker 本地计数，无原子竞争）
    size_t help_success_total = 0;
    size_t remote_probes_total = 0;
    size_t probe_rounds_total = 0;
    size_t probe_empty_total = 0;
    size_t pop_retries_total = 0;
    // 实验九 S：异地续搜探查/成功账本；matrix 为 [帮领者节点][续搜目标节点]。
    size_t cont_opps_total = 0;
    size_t cont_probes_total = 0;
    size_t cont_fail_total = 0;
    size_t cont_success_total = 0;
    std::vector<size_t> cont_success_matrix;  // [16]
    size_t cont_remote_done = 0;              // 实际由异地 worker 完成的续搜条数
    // 实验九 Stress：每请求实例（seq）的恰好一次计数（只用于压力检查）。
    size_t stress_instances = 0;
    size_t stress_bad_instances = 0;
    std::string dump_path;
    std::string route_path;

    // diag
    std::string diag_path;
    size_t diag_records = 0;

    // 页落点（窗口外）
    std::string census_pre;
    std::string census_post;
    std::vector<long> index_pages_pre;       // [8]
    std::vector<long> index_pages_post;      // [8]
    long index_sampled_pre = 0, index_failed_pre = 0;
    long index_sampled_post = 0, index_failed_post = 0;
    std::vector<long> queue_pages_pre;       // [8]
    std::vector<long> task_pages_pre;        // [8]
    long queue_sampled_pre = 0, queue_failed_pre = 0;
    long task_sampled_pre = 0, task_failed_pre = 0;
    std::string seg_evidence_pre;
    std::string seg_evidence_post;  // 6B: same full segment probe after t1
    std::vector<int> seg_node;               // [4]
    std::vector<long> seg_start;             // [4]
    std::vector<long> seg_count;             // [4]
    std::string index_layout;
    int seg_mbind_rc = 0;

    double index_load_seconds = 0.0;
};

// 逐请求诊断记录（diag 模式）。
struct HoDiagRec {
    uint64_t seq = 0;
    uint32_t qid = 0;
    int32_t init_node = -1;      // 初始归属节点
    int32_t up_node = -1;        // 实际上层节点（帮领时可能 != init_node）
    int32_t l0_node = -1;        // 实际第 0 层节点（= 入口分区）
    int32_t target_node = -1;    // 续搜目标（= 入口分区）
    int32_t up_worker = -1;
    int32_t l0_worker = -1;
    uint32_t via_help = 0;       // 初始任务是否被别的节点帮领
    uint32_t cont_remote = 0;    // 实验九 S：续搜是否被异地 worker 领取
    uint32_t entry_new = 0;
    int32_t entry_part = -1;
    float entry_dist = 0;
    uint64_t t_pub = 0;
    uint64_t t_up_start = 0;
    uint64_t t_up_end = 0;
    uint64_t t_dec = 0;          // 7A：决策完成时刻（A/B 等于 t_up_end）
    uint64_t t_l0_start = 0;
    uint64_t t_done = 0;
    uint32_t action = 0;         // 7A：1 交接, 2 原地
    uint32_t d_dec = 0;          // 7A：决策瞬间目标续搜队列待领条数（同节点 0）
    float w_pred_us = 0;         // 7A：C 的预测 W（µs）
};

// 7A：读取冻结决策表；失败时返回 false 并写 err。
bool load_decision_table(const std::string& path, HoDecisionTable& t,
                         std::string& err);

HoResult run_handoff(hnswlib::HierarchicalNSW<float>& index,
                     const vecio::VecSet& queries,
                     const std::vector<int>& cpus,
                     const std::vector<int>& cpu_to_node,
                     const HoSpec& spec);

// splitcheck：单线程比较「原整条 searchKnn」与「searchUpperGreedy +
// searchLevel0FromEntry」在 G 索引上的结果与第 0 层展开/新候选序列。
// 需要 HNSW_VISIT_TRACE 构建。返回不相等条数（0 = 通过）。
size_t run_splitcheck(hnswlib::HierarchicalNSW<float>& index,
                      const vecio::VecSet& queries,
                      const std::vector<size_t>& locals,
                      const std::string& out_json,
                      std::string& summary_json);

// schedcheck：受控小例。检查双队首「发布序号较早者先领」、空闲帮领只领
// 一条且只探查初始队列、续搜只能本节点领取、peek/pop_if 竞争失败重试后
// 每个队列仍保持 FIFO 且不丢不重。返回失败项数（0 = 通过），并写 JSON。
size_t run_schedcheck(const std::string& out_json);
