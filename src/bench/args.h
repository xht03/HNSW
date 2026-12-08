#pragma once
// 命令行参数。

#include <cstddef>
#include <string>
#include <vector>

// ============================================================ 参数

struct Args {
    std::string mode = "point";
    std::string base, query, gt, index, out;
    std::string trace_csv;   // trace 模式：节点访问分布的 CDF 输出
    std::string trace_bin;   // collect 模式：有序访问序列（二进制）
    std::string map_bin;     // pagemap 模式：每页的 node 编号（u8/页）
    std::string dataset = "sift1m";
    std::string tag;
    std::string cpus = "0-15,32-47";
    std::string sched = "static";   // static | atomic | chunked
    // Phase 2A：old = 旧查询运行时（共享 visited 池 + 借还锁）；
    // controlled = 每 worker 独占 visited / 查询向量 / GT / 延迟缓冲。
    // 两者搜索算法、ef、预取、调度、warmup、计时完全相同。
    std::string runtime = "old";
    std::string check_dump;         // --mode check：逐查询结果 dump 的前缀
    size_t check_max_passes = 400;  // --mode check：回绕覆盖的最大 pass 数（防死循环）
    std::string memory_policy = "unspecified";
    // Phase 2B：只作用于索引加载这一段分配的 NUMA 策略。
    // default | bind:N | interleave:N,N,...。加载后立即恢复 MPOL_DEFAULT；
    // worker 工作区仍由 init_worker_workspace() 各自绑到本 node。
    std::string index_policy = "default";
    // 4B C 臂：分区段直接寻址账本。空 = 走原 loader（A/B/E）。
    std::string seg_layout;
    // 4B 2e 归因对照：段内页绑核策略。node=每段绑自己的 node（C/D 默认），
    // interleave=每段 MPOL_INTERLEAVE {0,1,2,3}（Bseg/Eseg）；虚拟分段不变。
    std::string seg_bind;
    // 4B C 臂：加载完成后把逐段页归属证据写到该路径（只读页表）。
    std::string seg_evidence;
    // 4B D/E 臂：4A 冻结预测器（32 中心 + 每簇四列 a 均值 + d 均值 + cap）。
    // 非空时 ref/collect 在搜索前用查询向量完成预测/排序/派发，逐查询绑到
    // 目标 node 的 CPU 执行；三段耗时单独记录，不混入搜索时间。
    std::string predict_model;
    double predict_cap = 1.05;
    std::string dispatch_out;        // 逐 qid 分配 TSV（qid node cluster）
    size_t predict_qid_base = 0;     // 分配文件里的原始 qid = base + 局部下标
    // 上层贪心的共享原子统计（metric_hops/metric_distance_computations）开关。
    // 默认 on 保持旧行为；计时消融时必须显式传 off（源码审查 F1）。
    bool metrics = true;
    size_t M = 16, efc = 200, seed = 100, k = 10;
    size_t limit_n = 0, limit_nq = 0;
    std::vector<size_t> efs{200};
    std::vector<size_t> threads{1};
    size_t warmup = 2000;
    double min_seconds = 3.0;
    size_t repeats = 1;
    size_t lat_cap = 200000;
    size_t build_threads = 1;
    double query_skew = 0.0;   // trace 模式：>0 时按 Zipf(s) 采样查询，模拟真实倾斜负载
    bool no_recall = false;
    // REPLICATED：同一进程加载 replicas 份完整索引，每份绑定到一个 node；
    // worker 按自己 CPU 所在 node 选副本。replicas=1 时行为与旧版完全一致。
    size_t replicas = 1;
    std::vector<int> replica_nodes;   // 长度 = replicas；为空时按 0..replicas-1 填

    // Phase 2C-0：热点 level-0 副本。
    // hot_budget_pct < 0 表示不启用（搜索路径与 v6 完全一致）；
    // 0 / 10 / 30 分别对应 0%、0.10×B0、0.30×B0 三档（B0 = level-0 逻辑字节）。
    // pct == 0 时仍然分配映射结构并走同一条查找路径，只是热点集合为空。
    std::string hot_ids;              // 热点 id 文件（按排名降序）
    int hot_budget_pct = -1;
    size_t hot_nodes = 4;             // 建立副本的 node 数（默认四 node）
    // P3-02：直接偏移表示。hot_direct=true 时，重排后的新内部 id 就是槽位；
    // hot_slots 是热点前缀长度；hot_budget_bytes 是持久预算上限。
    // 与 hot_budget_pct 互斥（直接模式不使用 bitmap/rank）。
    bool hot_direct = false;
    size_t hot_slots = 0;
    size_t hot_budget_bytes = 0;

    // P3-04：最小四集合 / 同步批处理正确性门。
    // arm = N0 | Q0 | G | B | U；routing 由 arm 决定，不允许在线动态路由。
    std::string arm = "N0";
    // 4B 2d：五臂并发运行时（--mode fivearms）的臂开关。A/B/C=编号轮转，
    // D/E=冻结预测器；布局由 --index/--seg-layout 决定，mode 层校验。
    std::string five_arm;
    // 4B 2e：轮次/预热/诊断。rounds>0 且 target=0 表示固定轮数；
    // target>0 表示计时阶段连续整轮跑到累计墙钟达标（末轮必须完整）。
    size_t five_rounds = 1;
    size_t five_warmup = 0;
    double five_target_seconds = 0.0;
    size_t five_expect_rounds = 0;    // 仅用于预分配诊断数组
    bool five_diag = true;            // 逐查询/逐块计时采集
    std::string latency_prefix;       // <prefix>.wNN.query.u32 + .meta.json
    std::string rounds_out;           // 每轮墙钟 TSV
    std::string trace_qid_bin;        // HNSWTRC1（按 qid 顺序，qid=局部下标）
    std::string page_census;          // 逐页 move_pages 普查证据 JSON
    std::string centers_bin;          // P3-04 routing centers（4×dim float64）
    std::string hot_sets_dir;         // 含 H_G.txt / H_0.txt..H_3.txt
    size_t qid_begin = 0;             // 子集在原 query 文件中的起始 qid
    size_t qid_count = 0;             // 0 = 到文件末尾
    size_t batch_passes = 2;          // 正确性门固定两个完整 pass

    // P3-05：batch4-check / batch4-perf 的显式参数。
    // 没有任何 10M 隐含默认值：热点臂的槽位上限、预算、预留必须显式给出。
    std::string batch_mode = "check";   // check | perf
    size_t hot_set_k = 0;               // 每 node 预留槽位上限 K（必须显式）
    size_t hot_reserve_bytes = 0;       // 元数据/中心/队列/控制预留（必须显式）
    size_t batch_warmup_batches = 0;    // perf：完整批次预热数
    double batch_target_seconds = 0.0;  // perf：计时目标秒数
    size_t check_exact_passes = 0;      // check：>0 时固定跑 N 遍（L 的 check 驱动用 2）
    double calib_target = 0.0;          // calib-strict：达到即停的严格召回阈值

    // 4B 收尾：每批现场派发的端到端吞吐（--mode e2e，仅 A/D/E）。
    std::string e2e_arm;                // A | D | E
    std::string e2e_kind = "perf";      // check | perf
    size_t e2e_warmup = 73;             // perf：完整预热批次数
    double e2e_target_seconds = 30.0;   // perf：连续窗口目标
    size_t e2e_batches = 2;             // check：完整批次数（固定 2）
    size_t e2e_expect_batches = 300;    // 仅用于预分配逐批记录
    std::string e2e_batch_out;          // perf：逐批小表 TSV
    std::string e2e_dump_prefix;        // check：<prefix>.batchN.dump
    std::string e2e_census_prefix;      // 计时前后落点普查 <prefix>.{pre,post}.json

    // 实验五 5C：入口交接下的首次领取等待（--mode handoff）。
    // 五臂 A/G2/G2-序/G2-帮/G2-序帮；固定 80 在途、逐条补充。
    std::string ho_arm;                 // A|C|G2|G2-序|G2-帮|G2-序帮|B|S|I0|I1
    std::string ho_kind = "perf";       // check | perf | diag | stress
    size_t ho_inflight = 80;            // 在途窗口
    size_t ho_warmup_requests = 320000; // perf/diag：预热请求数（80 个输入循环）
    size_t ho_timed_requests = 1200000; // perf：正式请求数（300 个输入循环）
    size_t ho_diag_cycles = 4;          // diag：预热后记录的完整输入循环数
    size_t ho_stress_cycles = 3;        // stress：完整输入循环数（>=2）
    std::string ho_dump;                // check：HNSWCHK1 结果 dump
    std::string ho_route;               // check：逐 qid 路由 TSV
    std::string ho_diag_out;            // diag：逐请求时间戳 TSV
    std::string ho_census_prefix;       // perf：<prefix>.{pre,post}.json
    std::string ho_n2o;                 // check/diag：new->old 映射（仅核对）
    // 实验七 7A：冻结的发布顺序（u32 本地下标的一个排列；空 = 原序）。
    std::string ho_qid_order;
    // 实验七 7A：C 臂冻结决策表（ΔS + 四档 W）。
    std::string ho_decision;
    // splitcheck：单线程比较「原整条 searchKnn」与「显式拆分」的展开序列。
    std::string ho_split_qids;          // 逗号分隔的 local 下标；空=前 N 条
    size_t ho_split_limit = 64;
    std::string ho_split_out;           // splitcheck 输出 JSON
    std::string ho_sched_out;           // schedcheck 输出 JSON
};

std::vector<size_t> parse_size_list(const std::string& s);
void usage();
Args parse_args(int argc, char** argv);
