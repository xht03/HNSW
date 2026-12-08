#pragma once
// 单点测量：线程池、绑核、调度器、延迟与召回统计。

#include "hnswlib/hnswlib.h"
#include "page_alloc.h"
#include "vec_io.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct alignas(64) ThreadStat {
    size_t done = 0;
    long long hits = 0;         // 第一遍的 recall 命中数
    long long recall_total = 0; // 第一遍计入 recall 的结果数
    int observed_cpu = -1;      // 绑核后实际跑在哪个核
    int pin_rc = 0;             // pthread_setaffinity_np 返回值
    double per_query_ns = 0;    // 本线程自己预热段测出的单查询耗时（用于定 reps）
    int replica = -1;           // REPLICATED：本线程用第几份副本；-1 = 单副本
    int replica_fallback = 0;   // 本线程的 node 没有对应副本时被迫用 0 号
    bench::PageAlignedVector<uint32_t> lat_ns;

    // ---- Phase 2A controlled runtime：每 worker 独占查询上下文 ----
    // 绑核 -> MPOL_BIND 本 node -> 分配/首次触页 -> 恢复默认策略。
    // visited / qcopy / gtcopy 只归本线程所有，查询路径不碰共享 visited 池。
    hnswlib::VisitedList* visited = nullptr;
    bench::PageAlignedVector<float> qcopy;       // 本 worker 的查询向量副本（本 node）
    bench::PageAlignedVector<int32_t> gtcopy;    // 本 worker 的 GT 副本（本 node）
    int ws_node = -1;               // 分配时绑定的 node
    int ws_bind_rc = 0;             // set_mempolicy(MPOL_BIND) 返回值
    // 首次触页后抽样核对的实际落点（按 node 分桶的页数）
    long ws_visited_pages[8] = {};
    long ws_visited_total = 0;
    long ws_visited_failed = 0;
    long ws_q_pages[8] = {};
    long ws_q_total = 0;
    long ws_q_failed = 0;
    long ws_gt_pages[8] = {};
    long ws_gt_total = 0;
    long ws_gt_failed = 0;
    long ws_lat_pages[8] = {};
    long ws_lat_total = 0;
    long ws_lat_failed = 0;

    // ---- Phase 2B v1.1：计时前/计时后的工作区落点 ----
    // 区域下标固定为 0=visited, 1=query, 2=gt, 3=latency。
    // pre：所有 worker 预热/校准完成、放行计时之前；post：t1 已记录、worker
    // 已退出但工作区仍存活时。两次采样都在计时窗口之外。
    long ws_pre_pages[4][8] = {};
    long ws_pre_total[4] = {};
    long ws_pre_failed[4] = {};
    long ws_post_pages[4][8] = {};
    long ws_post_total[4] = {};
    long ws_post_failed[4] = {};
};

void pin_to_cpu(int cpu, ThreadStat& st);
double percentile(const std::vector<uint32_t>& sorted, double p);

// controlled runtime 的每 worker 查询上下文：绑 node、分配、首次触页、核查落点。
// 必须在 worker 已绑核之后、计时之前调用。查询向量/GT/visited/延迟缓冲
// 使用同一条放置规则：MPOL_BIND 本 node，分配后立即写满以触发缺页。
void init_worker_workspace(ThreadStat& st, int node, size_t element_cap,
                           const vecio::VecSet& queries, const vecio::IntSet& gt,
                           size_t lat_cap);

struct PointResult {
    double wall_s = 0;
    double qps = 0;
    double mean_us = 0, p50_us = 0, p95_us = 0, p99_us = 0, p999_us = 0;
    double recall = 0;
    size_t total_queries = 0;
    size_t samples = 0;
    size_t reps = 0;
    std::vector<int> observed_cpus;
    std::string pin_err;
    std::vector<size_t> replica_workers;   // REPLICATED：每个副本被多少 worker 使用
    std::vector<size_t> replica_queries;   // REPLICATED：每个副本完成了多少查询
    size_t replica_fallbacks = 0;
    std::vector<size_t> per_thread_done;   // 每个 worker 完成的查询数（不让平均数掩盖快慢线程）
    std::vector<int> per_thread_cpu;       // 每个 worker 实际所在的 CPU
    std::vector<int> per_thread_replica;   // 每个 worker 用的副本下标
    // controlled runtime：每 worker 的工作区落点（node、本地/远端抽样页数）
    std::vector<int> per_thread_ws_node;
    std::vector<int> per_thread_ws_bind_rc;
    std::vector<long> per_thread_ws_visited_remote;
    std::vector<long> per_thread_ws_visited_total;
    std::vector<long> per_thread_ws_visited_failed;
    std::vector<long> per_thread_ws_q_remote;
    std::vector<long> per_thread_ws_q_total;
    std::vector<long> per_thread_ws_q_failed;
    std::vector<long> per_thread_ws_gt_remote;
    std::vector<long> per_thread_ws_gt_total;
    std::vector<long> per_thread_ws_gt_failed;
    std::vector<long> per_thread_ws_lat_remote;
    std::vector<long> per_thread_ws_lat_total;
    std::vector<long> per_thread_ws_lat_failed;
    // 索引 level-0 主数据块的逐副本落点快照（每副本 8 个 node 桶）。
    // after_warmup 在计时前、after_run 在计时后；只读页表，不迁移页面。
    std::vector<std::vector<long>> index_pages_after_warmup;
    std::vector<long> index_sampled_after_warmup;
    std::vector<long> index_failed_after_warmup;
    std::vector<std::vector<long>> index_pages_after_run;
    std::vector<long> index_sampled_after_run;
    std::vector<long> index_failed_after_run;

    // Phase 2B v1.2：level-0 区域的逐对象身份与持久策略证据。
    // 与上面的页分布一一对应（下标 = 副本编号）。
    std::vector<std::string> index_level0_policy;        // bind:N / interleave:...
    std::vector<long> index_level0_base;                 // mmap 返回地址
    std::vector<long> index_level0_mapped_bytes;         // mmap 长度（页对齐）
    std::vector<long> index_level0_capacity_bytes;       // max_elements*stride
    std::vector<long> index_level0_used_bytes;           // cur_elements*stride
    std::vector<long> index_level0_mbind_rc;             // 0 = 成功
    std::vector<long> index_level0_is_mmap;              // 1 = mmap 区域
    std::vector<std::string> index_level0_numa_maps_after_warmup;
    std::vector<std::string> index_level0_numa_maps_after_run;

    // ---- Phase 2C-1：正式计时路径上的热点副本与内存证据 ----
    // 两次快照都在计时窗口之外：after_warmup 在所有 worker 预热/校准完成、
    // 放行计时之前；after_run 在 t1 已记录、visited 仍存活时。
    // 热点数据区与映射区分别记录 [node][8] 页分布、抽样页数、探测失败数
    // 和每个区域的 numa_maps 策略。A0（Phase 2B 冻结二进制）没有这些字段。
    std::string hot_evidence_state;   // collected / not_applicable
    std::string hot_layout;           // P3-02: bitmap / direct
    size_t hot_slots = 0;
    size_t hot_total_bytes = 0;
    size_t hot_control_bytes = 0;     // P3-02: 持久控制结构（直接偏移）
    size_t hot_budget_bytes = 0;
    long hot_budget_fraction_x1000 = 0;
    std::string hot_source;
    size_t hot_mapping_bytes_per_node = 0;
    size_t hot_node_count = 0;
    std::vector<long> hot_data_base;            // 下标 = node
    std::vector<long> hot_mapping_base;
    std::vector<long> hot_data_mapped_bytes;
    std::vector<long> hot_mapping_mapped_bytes;
    std::vector<std::vector<long>> hot_data_pages_after_warmup;     // [node][8]
    std::vector<long> hot_data_sampled_after_warmup;                // [node]
    std::vector<long> hot_data_failed_after_warmup;                 // [node]
    std::vector<std::string> hot_data_numa_maps_after_warmup;       // [node]
    std::vector<std::vector<long>> hot_data_pages_after_run;
    std::vector<long> hot_data_sampled_after_run;
    std::vector<long> hot_data_failed_after_run;
    std::vector<std::string> hot_data_numa_maps_after_run;
    std::vector<std::vector<long>> hot_mapping_pages_after_warmup;
    std::vector<long> hot_mapping_sampled_after_warmup;
    std::vector<long> hot_mapping_failed_after_warmup;
    std::vector<std::string> hot_mapping_numa_maps_after_warmup;
    std::vector<std::vector<long>> hot_mapping_pages_after_run;
    std::vector<long> hot_mapping_sampled_after_run;
    std::vector<long> hot_mapping_failed_after_run;
    std::vector<std::string> hot_mapping_numa_maps_after_run;
    // 工作区仍存活、计时窗口之外的 VmRSS / VmHWM（kB）。
    // 两个时刻都采；-1 表示未采集（旧二进制）。
    long rss_kb_after_warmup = -1;
    long hwm_kb_after_warmup = -1;
    long rss_kb_after_run = -1;
    long hwm_kb_after_run = -1;

    // Phase 2B v1.1：工作区落点三次快照。区域顺序固定为
    // 0=visited, 1=query, 2=gt, 3=latency。
    // init 在分配/首次触页后；pre 在预热/校准后、放行计时前；
    // post 在 t1 记录后、工作区释放前。pre/post 是验收依据。
    std::vector<std::vector<long>> ws_init_node_pages;   // [4][8]
    std::vector<std::vector<long>> ws_pre_node_pages;    // [4][8]
    std::vector<std::vector<long>> ws_post_node_pages;   // [4][8]
    std::vector<long> ws_pre_remote;   // [4]
    std::vector<long> ws_pre_sampled;  // [4]
    std::vector<long> ws_pre_failed;   // [4]
    std::vector<long> ws_post_remote;
    std::vector<long> ws_post_sampled;
    std::vector<long> ws_post_failed;
};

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
                             const std::string& runtime);

// Phase 2A 正确性门：在完整查询集上逐查询比较，并强制 visited tag 回绕。
// 每个 worker 先跑第 0 遍记录结果，再持续跑到每个 worker 的查询数 > 65536
// （16-bit tag 至少回绕一次），最后再跑一遍记录结果；两遍必须逐查询一致。
// 输出 .pass0.bin / .passlast.bin 供 old vs controlled 的跨进程比较。
struct CheckResult {
    size_t query_count = 0;
    size_t k = 0;
    size_t threads = 0;
    size_t passes = 0;
    size_t min_queries_per_worker = 0;
    bool wrap_covered = false;
    bool pass0_equals_last = false;
    size_t mismatch_queries = 0;
    std::string pass0_path, passlast_path;
    std::vector<int> per_thread_ws_node;
    std::vector<int> per_thread_ws_bind_rc;
    long ws_visited_remote_pages = 0, ws_visited_sampled_pages = 0, ws_visited_probe_failed = 0;
    long ws_query_remote_pages = 0, ws_query_sampled_pages = 0, ws_query_probe_failed = 0;
    long ws_gt_remote_pages = 0, ws_gt_sampled_pages = 0, ws_gt_probe_failed = 0;

    // Phase 2C-0：热点查找诊断（只有 -DHNSW_HOT_COUNT 的诊断二进制有值）。
    // per_thread_hot_used_node[t][k] = 第 t 个 worker 实际命中第 k 份副本的次数，
    // 用来核对“四 node worker 各读自己的副本”。
    std::vector<unsigned long long> per_thread_hot_lookups;
    std::vector<unsigned long long> per_thread_hot_hits;
    std::vector<unsigned long long> per_thread_hot_no_node;
    std::vector<std::vector<unsigned long long>> per_thread_hot_used_node;

    // Phase 2C-0：内存证据。在全部工作区仍存活、计时窗口之外采集。
    // rss_kb_alive 是采集时刻的 VmRSS；hwm_kb_alive 是进程峰值 VmHWM。
    // 两者都不是热点结构的精确字节成本（精确值见索引对象的映射长度）。
    long rss_kb_alive = 0;
    long hwm_kb_alive = 0;
};

// /proc/self/numa_maps 中该 VMA 起始地址对应的一行（策略 token + N* 页数）。
// 只读，不迁移页面；地址必须正好是 VMA 起点（独立 mmap 满足）。
std::string numa_maps_line_for_address(const void* addr);

// P3-05：把本文件内部的只读页采样暴露给 batch4 运行时。
// 全部只读 move_pages，不迁移页面；调用点必须在计时窗口之外，
// 且被采样对象仍然存活。三者的语义与 point.cpp 内部实现完全一致。
void sample_worker_workspace_ext(ThreadStat& st, bool post);
void sample_region_pages_ext(void* base, size_t bytes, long (&per_node)[8],
                             long& total, long& failed);
void sample_index_pages_ext(hnswlib::HierarchicalNSW<float>* ix,
                            std::vector<long>& per_node, long& total,
                            long& failed);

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
                      size_t exact_passes);
