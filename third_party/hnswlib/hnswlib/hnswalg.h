#pragma once

#include "visited_list_pool.h"
#include "hnswlib.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <random>
#include <stdlib.h>
#include <assert.h>
#include <unordered_set>
#include <list>
#include <memory>
#include <vector>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_INTERLEAVE
#define MPOL_INTERLEAVE 3
#endif

// ===================================================================
// 【本地补丁，非 hnswlib 原版】—— 见 third_party/HNSWLIB-PATCH.md
//
// 用途：统计每个节点在一次查询中被访问的次数（实验二「热点谱」用）。
//
// 【为什么不改原版行为】宏 HNSW_VISIT_TRACE 不定义时，HNSW_TRACE_VISIT
//   展开成空语句，全部被编译器消掉，零开销。所以：
//     计时的二进制  -> 不定义该宏（与上游 hnswlib 行为完全一致）
//     统计的二进制  -> 定义该宏
//   **绝不能用统计版二进制去测时间。**
//
// 【并发警告】只保证单线程正确。多线程并发 ++ 同一元素会丢计数。
//   热点谱是"给定图 + 给定查询集"的静态属性，与线程数无关，单线程测即可。
//
// 定义方（hnsw_bench.cpp）把 g_hnsw_visit_counts 指向一块长度 >= max_elements
// 的 unsigned int 数组；置为 nullptr 则本补丁完全静默。
// ===================================================================
#ifdef HNSW_VISIT_TRACE
namespace hnswlib {

// -------------------------------------------------------------------
// 【2026-10-22 新增】有序访问序列（采集实验）
//
// 旧的三个计数器只回答"每个节点被访问了多少次"（聚合量）。
// 采集实验要的是**顺序**：一条查询先看了谁、后看了谁、每次展开产生了哪些
// 新访问。这样才能在离线重放里算"连续同 node 的跳长"和"一次展开的批大小"。
//
// 两个概念必须分开（踩过一次坑，见 HNSWLIB-PATCH.md §5）：
//   * new_ids  = 新看到的节点（每个都触发一次向量读取 + 距离计算）
//   * exps     = 被弹出并展开的节点（每个会读它的邻居表）
// 一次查询大约 new_ids ~1000 个、exps ~ef 个，数量级不同。
//
// 仍然只保证单线程正确；指针为 nullptr 时全部静默。
// -------------------------------------------------------------------
struct HnswTraceExpansion {
    unsigned int parent;     // 被弹出、正在展开的节点
    unsigned int n_scan;     // 这次读了多少条邻居（getListCount）
    unsigned int new_begin;  // 本次展开的第一个新访问在 new_ids 里的下标
};

struct HnswQueryTrace {
    unsigned int entry;                     // 第 0 层的入口点
    std::vector<unsigned int> upper;        // 上层贪心依次访问的节点
    std::vector<unsigned int> upper_scan;   // 每个上层节点读了多少条邻居
    std::vector<unsigned int> upper_nb;     // 上层贪心**要算距离**的邻居 id（扁平）
                                            // 上层对每个邻居都读向量，必须记 id
                                            // 才能算远端字节；只有条数是不够的
    std::vector<HnswTraceExpansion> exps;   // 第 0 层展开，按弹出顺序
    std::vector<unsigned int> new_ids;      // 第 0 层新访问的邻居，按访问顺序

    HnswQueryTrace() : entry(0xFFFFFFFFu) {}
    void clear() {
        entry = 0xFFFFFFFFu;
        upper.clear();
        upper_scan.clear();
        upper_nb.clear();
        exps.clear();
        new_ids.clear();
    }
    void reserve(size_t n_expected) {
        upper.reserve(64);
        upper_scan.reserve(64);
        upper_nb.reserve(1024);
        exps.reserve(n_expected);
        new_ids.reserve(n_expected * 20);
    }
};

extern unsigned int *g_hnsw_visit_counts;
extern unsigned long long *g_hnsw_list_reads;   // 邻居表被读的次数
extern unsigned long long *g_hnsw_neighbors_scanned;  // 一共扫过多少条邻居
// 4B 40 线程：thread_local，每个 worker 写自己的 trace，互不覆盖。
extern thread_local HnswQueryTrace *g_hnsw_query_trace;  // nullptr = 不记

}  // namespace hnswlib

#define HNSW_TRACE_VISIT(id) \
    do { if (::hnswlib::g_hnsw_visit_counts) ++(::hnswlib::g_hnsw_visit_counts[(id)]); } while (0)
// 补丁：统计"确实读了邻居表"的次数与扫过的邻居条数 ——
// 访问一个节点 ≠ 读它的邻居表（只有进了候选队列的才会被弹出并读表）
#define HNSW_TRACE_LIST(size) \
    do { if (::hnswlib::g_hnsw_list_reads) { \
            ++(*::hnswlib::g_hnsw_list_reads); \
            *::hnswlib::g_hnsw_neighbors_scanned += (size); } } while (0)

// ---- 有序序列 ------------------------------------------------------
// 上层贪心的一次访问：踩到的节点 + 它在这一层读了多少条邻居
#define HNSW_TRACE_UPPER(id, nscan) \
    do { if (::hnswlib::g_hnsw_query_trace) { \
            ::hnswlib::g_hnsw_query_trace->upper.push_back((unsigned int)(id)); \
            ::hnswlib::g_hnsw_query_trace->upper_scan.push_back((unsigned int)(nscan)); } } while (0)
// 上层贪心要对其每个邻居算距离（读向量）——只记条数算不准远端字节
#define HNSW_TRACE_UPPER_NB(id) \
    do { if (::hnswlib::g_hnsw_query_trace) \
            ::hnswlib::g_hnsw_query_trace->upper_nb.push_back((unsigned int)(id)); } while (0)
// 第 0 层入口点（它不是任何一次展开的产物，单独记）
#define HNSW_TRACE_ENTRY(id) \
    do { if (::hnswlib::g_hnsw_query_trace) \
            ::hnswlib::g_hnsw_query_trace->entry = (unsigned int)(id); } while (0)
// 打开一次展开：被弹出的节点 + 它读了多少条邻居
#define HNSW_TRACE_POP(id, nscan) \
    do { if (::hnswlib::g_hnsw_query_trace) { \
            ::hnswlib::HnswTraceExpansion _e; \
            _e.parent = (unsigned int)(id); \
            _e.n_scan = (unsigned int)(nscan); \
            _e.new_begin = (unsigned int)::hnswlib::g_hnsw_query_trace->new_ids.size(); \
            ::hnswlib::g_hnsw_query_trace->exps.push_back(_e); } } while (0)
// 新看到一个邻居（会触发向量读取 + 距离计算）
#define HNSW_TRACE_NEW(id) \
    do { if (::hnswlib::g_hnsw_query_trace) \
            ::hnswlib::g_hnsw_query_trace->new_ids.push_back((unsigned int)(id)); } while (0)

#else
#define HNSW_TRACE_VISIT(id) do {} while (0)
#define HNSW_TRACE_LIST(size) do { (void)(size); } while (0)
#define HNSW_TRACE_UPPER(id, nscan) do { (void)(id); (void)(nscan); } while (0)
#define HNSW_TRACE_UPPER_NB(id) do { (void)(id); } while (0)
#define HNSW_TRACE_ENTRY(id) do { (void)(id); } while (0)
#define HNSW_TRACE_POP(id, nscan) do { (void)(id); (void)(nscan); } while (0)
#define HNSW_TRACE_NEW(id) do { (void)(id); } while (0)
#endif
// ===================================================================

namespace hnswlib {
typedef unsigned int tableint;
typedef unsigned int linklistsizeint;

// Phase 2B v1.2：level-0 主数据块的**持久** VMA 策略。
//
// 与 set_mempolicy 的区别：
//   set_mempolicy 只影响调用线程之后的分配，不给匿名映射打 VMA 策略；
//   AutoNUMA 仍可把页迁走。
//   mbind(addr, len, mode, mask, 0) 把策略写到 VMA 上，AutoNUMA 迁移会尊重
//   掩码，因此 level-0 在加载后的整个运行期保持指定落点。
//
// mode = -1 表示不启用持久策略（仍用 malloc，保持原有语义）。
// 区域由本类独占：mmap 长度按页向上取整，起点页对齐，不与别的对象共享边界页。
struct Level0PersistentPolicy {
    int mode = -1;                    // -1 / MPOL_BIND / MPOL_INTERLEAVE
    unsigned long nodemask = 0;       // node 0..63
    unsigned long maxnode = sizeof(unsigned long) * 8;
    std::string desc = "default";     // 证据记录用：bind:N / interleave:N,...

    bool active() const { return mode >= 0; }
};

// ===================================================================
// Phase 2C-0：热点 level-0 记录的本地只读副本（最小原型）
//
// 用途：同一份索引（原始 I4 数据完整保留）里，把静态选中的热点 level-0
// 记录在四个 node 各放一份只读副本。worker 按**自己所在 node** 读本地副本，
// 未命中则回原始区域。本轮只做静态选择，不做动态路由/在线迁移。
//
// 复制粒度：level-0 记录整块 = [linklistsize][M0 邻接][向量][label]，
// 即 size_data_per_element_ 字节。上层邻接表（linkLists_）**不复制**；
// 上层搜索读向量走 getDataByInternalId，因此会命中热点副本；读上层邻接
// 走 get_linklist，仍在原始区域。
//
// 映射结构（每 node 一份，大小与热点条数无关）：
//   bitmap : ceil(max_elements/64) 个 u64（1 bit/元素）
//   prefix : 每 512 个元素（8 个 u64）一个 u32 前缀和，长度 = 块数 + 1
//   slot   = rank(id) = 内部 id 小于该元素且被选中的个数（按 id 升序）
//   因此槽位顺序由内部 id 决定，与热点排名文件里的先后无关；排名只决定
//   “取哪前 N 条”。
//
// 预算：调用方给总字节上限，本类按页取整精确求解每 node 槽位数。
// 计数的诊断版本由 -DHNSW_HOT_COUNT 打开，计时二进制不带计数。
// ===================================================================
struct Level0HotNode {
    char *base = nullptr;              // 本 node 的热点记录区
    size_t data_bytes = 0;             // slots * stride（未页取整）
    size_t mapped_bytes = 0;           // 数据区 mmap 长度（页取整）
    size_t slots = 0;                  // 本 node 有效记录数（<= slot_capacity）
    size_t slot_capacity = 0;          // 本 node 预留容量 K（P3-05）
    int mbind_rc = 0;

    char *mapping_base = nullptr;      // bitmap + prefix 所在区域
    size_t mapping_mapped_bytes = 0;
    int mapping_mbind_rc = 0;
    size_t bitmap_words = 0;
    size_t prefix_blocks = 0;
    unsigned long long *bitmap = nullptr;
    uint32_t *prefix = nullptr;
};

// ===================================================================
// 4B C 臂：分区段直接寻址。
//
// 重排后的索引是标准 saveIndex 文件；运行时按 manifest 的账本把每个
// 分区的 level-0 记录读进各自独立的匿名映射，并把该 VMA mbind 到
// 目标 node。段内地址：
//     record(nid) = base + (nid - new_start) * stride
// 段长 mapped_bytes = round_up(count * stride, page)，因此每段起点页对齐、
// 互不共享边界页。上层区仍按新 ID 连续读取（不受本结构影响）。
// ===================================================================
struct Level0SegmentSpec {
    size_t new_start = 0;
    size_t count = 0;
    size_t mapped_bytes = 0;
    int node = -1;
    char *base = nullptr;              // 运行时 mmap 结果
    int mbind_rc = 0;
};

// 当前线程所属 node：worker 绑核后设置；-1 表示未设置（加载/主线程），
// 此时热点查找一律回原始区域。函数内 static thread_local 保证全程序一份。
inline int &hotNodeRef() { static thread_local int node = -1; return node; }
inline void setHotNode(int node) { hotNodeRef() = node; }
inline int getHotNode() { return hotNodeRef(); }

inline size_t hotPageSize() {
    static const size_t pg = []() -> size_t {
        const long v = sysconf(_SC_PAGESIZE);
        return v > 0 ? static_cast<size_t>(v) : 4096;
    }();
    return pg;
}

inline size_t hotRoundUpPages(size_t n) {
    const size_t pg = hotPageSize();
    return ((n + pg - 1) / pg) * pg;
}

#ifdef HNSW_HOT_COUNT
// 只用于诊断二进制：统计查找/命中及实际使用的副本编号，
// 用来核对“四 node worker 是否各读自己的副本”。
struct HotCounters {
    unsigned long long lookups = 0;
    unsigned long long hits = 0;
    unsigned long long used_node[8] = {};
    unsigned long long no_node = 0;    // TLS node 未设置，回退原始区域
};
inline HotCounters &hotCountersRef() { static thread_local HotCounters c; return c; }
inline HotCounters &hotCounters() { return hotCountersRef(); }
inline void resetHotCounters() { hotCountersRef() = HotCounters(); }
#endif

template<typename dist_t>
class HierarchicalNSW : public AlgorithmInterface<dist_t> {
 public:
    static const tableint MAX_LABEL_OPERATION_LOCKS = 65536;
    static const unsigned char DELETE_MARK = 0x01;

    size_t max_elements_{0};
    mutable std::atomic<size_t> cur_element_count{0};  // current number of elements
    size_t size_data_per_element_{0};
    size_t size_links_per_element_{0};
    mutable std::atomic<size_t> num_deleted_{0};  // number of deleted elements
    size_t M_{0};
    size_t maxM_{0};
    size_t maxM0_{0};
    size_t ef_construction_{0};
    size_t ef_{ 0 };

    double mult_{0.0}, revSize_{0.0};
    int maxlevel_{0};

    std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};

    // Locks operations with element by label value
    mutable std::vector<std::mutex> label_op_locks_;

    std::mutex global;
    std::vector<std::mutex> link_list_locks_;

    tableint enterpoint_node_{0};

    size_t size_links_level0_{0};
    size_t offsetData_{0}, offsetLevel0_{0}, label_offset_{ 0 };

    char *data_level0_memory_{nullptr};
    // Phase 2B v1.2：level-0 的持久区域元数据。
    // mapped_bytes_ == 0 表示 malloc 分配（free）；否则是 mmap 分配（munmap）。
    size_t data_level0_mapped_bytes_{0};
    int data_level0_mbind_rc_{0};
    std::string data_level0_policy_desc_{"default"};
    Level0PersistentPolicy level0_policy_;   // 重复 loadIndex 时沿用

    // Phase 2C-0：热点副本状态。hot_enabled_ == false 时搜索路径与 v6 完全一致。
    bool hot_enabled_{false};
    // P3-02：直接偏移表示。hot_direct_ == true 时新内部 id 就是副本槽位，
    // 命中判据是 id < hot_slots_，不再访问 bitmap/prefix。
    bool hot_direct_{false};
    size_t hot_slots_{0};                 // P3-05 前：每 node 槽位数（= 选中顶点数）
    // P3-05：每 node 的数据区都按同一上限 K 预留并触页；有效记录数各 node
    // 可以不同（<= hot_slot_capacity_）。hot_slots_ 在固定容量构建下为各 node
    // 有效数的最大值，仅作记录；校验/证据一律用 hotNodeInfos() 的逐 node 值。
    size_t hot_slot_capacity_{0};         // 每 node 预留槽位上限 K
    size_t hot_total_bytes_{0};           // 四 node 实际新增映射字节（含页取整）
    size_t hot_data_bytes_{0};            // 四 node 数据区 mmap 字节（不含映射结构）
    size_t hot_budget_bytes_{0};          // 本轮预算上限（字节）
    double hot_budget_fraction_{0.0};     // 0 / 0.10 / 0.30，仅记录
    std::string hot_source_{"none"};      // 热点来源描述（文件/规则）
    std::vector<Level0HotNode> hot_nodes_;  // 下标 = node 编号

#ifdef HNSW_SEG_LEVEL0
    // 4B C 臂状态。seg_enabled_ == false 时 level-0 仍走原 data_level0_memory_。
    bool seg_enabled_{false};
    std::vector<Level0SegmentSpec> segments_;
    double seg_load_seconds_{0.0};
    // 4B 2e 归因对照：段内页的 mbind 策略。false=每段绑定自己的 node（C/D），
    // true=每段 MPOL_INTERLEAVE {0,1,2,3}（Bseg/Eseg），虚拟分段布局不变。
    bool seg_bind_interleaved_{false};
#endif
    char **linkLists_{nullptr};
    std::vector<int> element_levels_;  // keeps level of each element

    size_t data_size_{0};

    DISTFUNC<dist_t> fstdistfunc_;
    void *dist_func_param_{nullptr};

    mutable std::mutex label_lookup_lock;  // lock for label_lookup_
    std::unordered_map<labeltype, tableint> label_lookup_;

    std::default_random_engine level_generator_;
    std::default_random_engine update_probability_generator_;

    mutable std::atomic<long> metric_distance_computations{0};
    mutable std::atomic<long> metric_hops{0};
    // 【补丁 2026-10-29 / 源码审查 F1】上层贪心的统计更新不受 HNSW_VISIT_TRACE
    // 控制，也不会被 searchBaseLayerST 的 collect_metrics=false 关掉。计时实验
    // 必须能显式关掉这两个共享原子写，否则复制的收益里混着"计数器被拆成两份"。
    bool metrics_enabled_{true};

    bool allow_replace_deleted_ = false;  // flag to replace deleted elements (marked as deleted) during insertions

    std::mutex deleted_elements_lock;  // lock for deleted_elements
    std::unordered_set<tableint> deleted_elements;  // contains internal ids of deleted elements


    HierarchicalNSW(SpaceInterface<dist_t> *s) {
    }


    HierarchicalNSW(
        SpaceInterface<dist_t> *s,
        const std::string &location,
        bool nmslib = false,
        size_t max_elements = 0,
        bool allow_replace_deleted = false)
        : allow_replace_deleted_(allow_replace_deleted) {
        loadIndex(location, s, max_elements);
    }

    // Phase 2B v1.2：加载时对 level-0 主数据块施加持久 VMA 策略。
    // 其余对象（上层链接、label 表等）仍按调用线程的初始放置规则分配。
    HierarchicalNSW(
        SpaceInterface<dist_t> *s,
        const std::string &location,
        const Level0PersistentPolicy &level0_policy)
        : level0_policy_(level0_policy) {
        loadIndex(location, s, 0);
    }


    HierarchicalNSW(
        SpaceInterface<dist_t> *s,
        size_t max_elements,
        size_t M = 16,
        size_t ef_construction = 200,
        size_t random_seed = 100,
        bool allow_replace_deleted = false)
        : label_op_locks_(MAX_LABEL_OPERATION_LOCKS),
            link_list_locks_(max_elements),
            element_levels_(max_elements),
            allow_replace_deleted_(allow_replace_deleted) {
        max_elements_ = max_elements;
        num_deleted_ = 0;
        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();
        if ( M <= 10000 ) {
            M_ = M;
        } else {
            HNSWERR << "warning: M parameter exceeds 10000 which may lead to adverse effects." << std::endl;
            HNSWERR << "         Cap to 10000 will be applied for the rest of the processing." << std::endl;
            M_ = 10000;
        }
        maxM_ = M_;
        maxM0_ = M_ * 2;
        ef_construction_ = std::max(ef_construction, M_);
        ef_ = 10;

        level_generator_.seed(random_seed);
        update_probability_generator_.seed(random_seed + 1);

        size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
        size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(labeltype);
        offsetData_ = size_links_level0_;
        label_offset_ = size_links_level0_ + data_size_;
        offsetLevel0_ = 0;

        data_level0_memory_ = (char *) malloc(max_elements_ * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            throw std::runtime_error("Not enough memory");

        cur_element_count = 0;

        visited_list_pool_ = std::unique_ptr<VisitedListPool>(new VisitedListPool(1, max_elements));

        // initializations for special treatment of the first node
        enterpoint_node_ = -1;
        maxlevel_ = -1;

        linkLists_ = (char **) malloc(sizeof(void *) * max_elements_);
        if (linkLists_ == nullptr)
            throw std::runtime_error("Not enough memory: HierarchicalNSW failed to allocate linklists");
        size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
        mult_ = 1 / log(1.0 * M_);
        revSize_ = 1.0 / mult_;
    }


    ~HierarchicalNSW() {
        clear();
    }

    // 释放 level-0 区域：mmap 对应 munmap，malloc 对应 free，绝不混用。
    void release_level0_storage() {
#ifdef HNSW_SEG_LEVEL0
        if (seg_enabled_) {
            for (Level0SegmentSpec &s : segments_) {
                if (s.base != nullptr)
                    munmap(s.base, s.mapped_bytes);
                s.base = nullptr;
            }
            segments_.clear();
            seg_enabled_ = false;
            data_level0_memory_ = nullptr;
            data_level0_mapped_bytes_ = 0;
            data_level0_mbind_rc_ = 0;
            return;
        }
#endif
        if (data_level0_memory_ != nullptr) {
            if (data_level0_mapped_bytes_ != 0)
                munmap(data_level0_memory_, data_level0_mapped_bytes_);
            else
                free(data_level0_memory_);
        }
        data_level0_memory_ = nullptr;
        data_level0_mapped_bytes_ = 0;
        data_level0_mbind_rc_ = 0;
    }

    // Phase 2C-0：热点副本是原始 level-0 的静态只读拷贝。任何写路径都会让
    // 副本与原件不一致，因此显式拒绝，而不是让查询悄悄读到旧数据。
    void requireNoHotCopies(const char *what) const {
        if (hot_enabled_) {
            throw std::runtime_error(
                std::string("Phase 2C-0: 热点副本为只读，写路径被拒绝: ") + what);
        }
    }

    void clear() {
        releaseHotCopies();
        release_level0_storage();
        for (tableint i = 0; i < cur_element_count; i++) {
            if (element_levels_[i] > 0)
                free(linkLists_[i]);
        }
        free(linkLists_);
        linkLists_ = nullptr;
        cur_element_count = 0;
        visited_list_pool_.reset(nullptr);
    }


    struct CompareByFirst {
        constexpr bool operator()(std::pair<dist_t, tableint> const& a,
            std::pair<dist_t, tableint> const& b) const noexcept {
            return a.first < b.first;
        }
    };


    void setEf(size_t ef) {
        ef_ = ef;
    }


    // 计时实验显式开关上层共享原子统计（见 metrics_enabled_ 的注释）。
    void setMetricsEnabled(bool on) { metrics_enabled_ = on; }
    bool metricsEnabled() const { return metrics_enabled_; }
    // 只读诊断访问器（单线程下有意义；多线程下这些计数本来就没有稳定值）
    long getMetricHops() const { return metric_hops.load(); }
    long getMetricDistanceComputations() const { return metric_distance_computations.load(); }


    inline std::mutex& getLabelOpMutex(labeltype label) const {
        // calculate hash
        size_t lock_id = label & (MAX_LABEL_OPERATION_LOCKS - 1);
        return label_op_locks_[lock_id];
    }


    inline labeltype getExternalLabel(tableint internal_id) const {
        // Phase 2C-0：label 是 level-0 记录的一部分，和向量、level-0 邻接表
        // 走同一个解析入口；否则热点记录的 label 仍会从原始区域（远端）读。
        labeltype return_label;
        memcpy(&return_label, (level0RecordPtr(internal_id) + label_offset_), sizeof(labeltype));
        return return_label;
    }


    inline void setExternalLabel(tableint internal_id, labeltype label) const {
        // Phase 2C-0：label 也是被复制的记录字段，写原件会让副本过期。
        requireNoHotCopies("setExternalLabel");
        memcpy((data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), &label, sizeof(labeltype));
    }


    inline labeltype *getExternalLabeLp(tableint internal_id) const {
        // 返回可写指针，只被 addPoint 使用（热点副本存在时 addPoint 已拒绝）。
        // 因此这里保持指向原始区域，不参与只读搜索路径。
        return (labeltype *) (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_);
    }


    // Phase 2C-0：槽位 = 该 id 之前被选中的元素个数（按内部 id 升序）。
    static size_t hotRank(const Level0HotNode &hn, tableint internal_id) {
        const size_t w = static_cast<size_t>(internal_id) >> 6;
        const size_t blk = w >> 3;
        size_t rank = hn.prefix[blk];
        for (size_t k = (blk << 3); k < w; ++k)
            rank += static_cast<size_t>(__builtin_popcountll(hn.bitmap[k]));
        rank += static_cast<size_t>(__builtin_popcountll(
            hn.bitmap[w] & ((1ULL << (internal_id & 63)) - 1ULL)));
        return rank;
    }

    // Phase 2C-0：level-0 记录地址的唯一解析入口。
    // 热点集合为空时，bitmap 已经分配且全 0，查找路径与命中时完全相同，
    // 因此空热点版本可以单独用来量查找开销。
    inline char *level0RecordPtr(tableint internal_id) const {
        const size_t id = static_cast<size_t>(internal_id);
#ifdef HNSW_SEG_LEVEL0
        // 4B C 臂：分区段直接寻址。ID 区间连续且有序，段数固定为 4，
        // 线性比较 3 次即得 p；未启用分段时整段编译掉，旧路径逐字不变。
        if (seg_enabled_) {
            size_t p = 0;
            while (p + 1 < segments_.size() &&
                   id >= segments_[p + 1].new_start) {
                ++p;
            }
            const Level0SegmentSpec &s = segments_[p];
            return s.base + (id - s.new_start) * size_data_per_element_;
        }
#endif
        if (hot_enabled_) {
            const int node = hotNodeRef();
#ifdef HNSW_HOT_COUNT
            HotCounters &hc = hotCountersRef();
            ++hc.lookups;
#endif
            const bool has_node =
                (node >= 0 && static_cast<size_t>(node) < hot_nodes_.size());
#ifdef HNSW_HOT_COUNT
            if (!has_node) ++hc.no_node;
#endif
            if (has_node) {
                const Level0HotNode &hn = hot_nodes_[static_cast<size_t>(node)];
                if (hot_direct_) {
                    // P3-02：新内部 id 即槽位。E 臂 slots=0 时这条比较恒假，
                    // 仍付 TLS node + 比较的固定成本；R 臂命中后直接偏移。
                    if (id < hot_slots_) {
#ifdef HNSW_HOT_COUNT
                        ++hc.hits;
                        ++hc.used_node[node < 8 ? node : 7];
#endif
                        return hn.base + id * size_data_per_element_;
                    }
                } else {
                    const size_t w = id >> 6;
                    if (w < hn.bitmap_words && (hn.bitmap[w] & (1ULL << (id & 63)))) {
                        const size_t slot = hotRank(hn, internal_id);
#ifdef HNSW_HOT_COUNT
                        ++hc.hits;
                        ++hc.used_node[node < 8 ? node : 7];
#endif
                        return hn.base + slot * size_data_per_element_;
                    }
                }
            }
        }
        return data_level0_memory_ + id * size_data_per_element_;
    }

    inline char *getDataByInternalId(tableint internal_id) const {
        return (level0RecordPtr(internal_id) + offsetData_);
    }


    int getRandomLevel(double reverse_size) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int) r;
    }

    size_t getMaxElements() {
        return max_elements_;
    }

    size_t getCurrentElementCount() {
        return cur_element_count;
    }

    // 页面落点审计用：只暴露 level-0 数据块基址与每元素步长。
    // 不参与搜索路径、不带计数器，计时二进制也可用。
    const char *placementDataLevel0Base() const { return data_level0_memory_; }
    size_t placementSizeDataPerElement() const { return size_data_per_element_; }
#ifdef HNSW_SEG_LEVEL0
    bool segEnabled() const { return seg_enabled_; }
    size_t segCount() const { return segments_.size(); }
    const Level0SegmentSpec &segAt(size_t p) const { return segments_[p]; }
    double segLoadSeconds() const { return seg_load_seconds_; }
    bool segBindInterleaved() const { return seg_bind_interleaved_; }
#endif

    // Phase 2B v1.2 证据：level-0 区域的身份与持久策略。
    // 这些 getter 不触碰搜索路径，计时二进制也可用。
    const char *placementLevel0Policy() const { return data_level0_policy_desc_.c_str(); }
    size_t placementLevel0MappedBytes() const { return data_level0_mapped_bytes_; }
    size_t placementLevel0CapacityBytes() const {
        return max_elements_ * size_data_per_element_;
    }
    int placementLevel0MbindRc() const { return data_level0_mbind_rc_; }
    bool placementLevel0IsMmap() const { return data_level0_mapped_bytes_ != 0; }

    // ---- Phase 2C-0：热点副本构建 / 释放 / 证据访问器 ----

    // 每 node 的映射结构字节：bitmap + prefix，按页取整。
    // 与热点条数无关；热点集合为空时同样分配，保证查找路径一致。
    static size_t hotMappingBytesPerNode(size_t max_elements) {
        const size_t words = (max_elements + 63) / 64;
        const size_t blocks = (words + 7) / 8;
        const size_t bytes = words * sizeof(unsigned long long) +
                             (blocks + 1) * sizeof(uint32_t);
        return hotRoundUpPages(bytes);
    }

    // 在给定预算下求每 node 可容纳的槽位数（按页取整精确求解）。
    // 总字节 = nodes × (页取整(slots×stride) + 每 node 映射结构)。
    static size_t solveHotSlots(size_t stride, size_t nodes, size_t max_elements,
                                size_t budget_bytes, size_t &fixed_total_out) {
        const size_t pg = hotPageSize();
        const size_t fixed = hotMappingBytesPerNode(max_elements);
        fixed_total_out = fixed * nodes;
        if (fixed_total_out > budget_bytes) return 0;
        size_t lo = 0;
        size_t hi = (budget_bytes - fixed_total_out) / nodes / stride + 1;
        while (lo < hi) {
            const size_t mid = (lo + hi + 1) / 2;
            const size_t per_data = ((mid * stride + pg - 1) / pg) * pg;
            if (nodes * (per_data + fixed) <= budget_bytes) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }

    // 释放热点副本（clear() 与重复构建都会调用）。失败不抛异常。
    void releaseHotCopies() {
        for (size_t n = 0; n < hot_nodes_.size(); ++n) {
            Level0HotNode &hn = hot_nodes_[n];
            if (hn.base != nullptr && hn.mapped_bytes != 0)
                munmap(hn.base, hn.mapped_bytes);
            if (hn.mapping_base != nullptr && hn.mapping_mapped_bytes != 0)
                munmap(hn.mapping_base, hn.mapping_mapped_bytes);
            hn = Level0HotNode();
        }
        hot_nodes_.clear();
        hot_enabled_ = false;
        hot_direct_ = false;
        hot_slots_ = 0;
        hot_slot_capacity_ = 0;
        hot_total_bytes_ = 0;
        hot_data_bytes_ = 0;
    }

    // 建立热点副本。ranked_ids 必须按热点排名降序给出；只取前 N 条（N 由
    // 预算解出）。槽位顺序由内部 id 升序决定，与文件顺序无关。
    // 返回实际槽位数（= 选中顶点数）。任何失败都抛异常并已回收全部映射。
    size_t buildHotLevel0Copies(const std::vector<tableint> &ranked_ids,
                                size_t budget_bytes,
                                size_t num_nodes,
                                const std::string &source_desc) {
        releaseHotCopies();
        if (num_nodes < 1 || num_nodes > 8)
            throw std::runtime_error("Phase 2C-0: num_nodes 必须在 1..8");
        const size_t n_cur = cur_element_count.load();
        const size_t stride = size_data_per_element_;
        size_t fixed_total = 0;
        size_t slots = solveHotSlots(stride, num_nodes, max_elements_,
                                     budget_bytes, fixed_total);
        if (fixed_total > budget_bytes) {
            throw std::runtime_error(
                "Phase 2C-0: 固定映射结构 " + std::to_string(fixed_total) +
                " B（" + std::to_string(num_nodes) + " node × " +
                std::to_string(fixed_total / num_nodes) + " B）已超过预算 " +
                std::to_string(budget_bytes) + " B");
        }
        if (slots > n_cur) slots = n_cur;
        if (ranked_ids.size() < slots) slots = ranked_ids.size();

        const size_t words = (max_elements_ + 63) / 64;
        const size_t blocks = (words + 7) / 8;
        const size_t map_bytes = hotMappingBytesPerNode(max_elements_);
        const size_t data_bytes = slots * stride;
        const size_t data_map_bytes = (slots > 0) ? hotRoundUpPages(data_bytes) : 0;

        hot_budget_bytes_ = budget_bytes;
        hot_source_ = source_desc;

        try {
            hot_nodes_.assign(num_nodes, Level0HotNode());
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                hn.slots = slots;
                hn.bitmap_words = words;
                hn.prefix_blocks = blocks;
                const unsigned long mask = 1UL << n;

                hn.mapping_base = static_cast<char *>(mmap(
                    nullptr, map_bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                if (hn.mapping_base == MAP_FAILED) {
                    hn.mapping_base = nullptr;
                    throw std::runtime_error(
                        "Phase 2C-0: 热点映射区 mmap 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(errno));
                }
                hn.mapping_mapped_bytes = map_bytes;
                hn.mapping_mbind_rc = static_cast<int>(syscall(
                    SYS_mbind, hn.mapping_base, map_bytes, MPOL_BIND, &mask,
                    sizeof(unsigned long) * 8, 0));
                if (hn.mapping_mbind_rc != 0) {
                    const int e = errno;
                    throw std::runtime_error(
                        "Phase 2C-0: 热点映射区 mbind 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(e));
                }
                // 先清零再建索引：映射区必须真的落到本 node（mbind 后首触）。
                memset(hn.mapping_base, 0, map_bytes);
                hn.bitmap = reinterpret_cast<unsigned long long *>(hn.mapping_base);
                hn.prefix = reinterpret_cast<uint32_t *>(
                    hn.mapping_base + words * sizeof(unsigned long long));

                if (data_map_bytes != 0) {
                    hn.base = static_cast<char *>(mmap(
                        nullptr, data_map_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                    if (hn.base == MAP_FAILED) {
                        hn.base = nullptr;
                        throw std::runtime_error(
                            "Phase 2C-0: 热点数据区 mmap 失败, node=" +
                            std::to_string(n) + ", errno=" + std::to_string(errno));
                    }
                    hn.mapped_bytes = data_map_bytes;
                    hn.data_bytes = data_bytes;
                    hn.mbind_rc = static_cast<int>(syscall(
                        SYS_mbind, hn.base, data_map_bytes, MPOL_BIND, &mask,
                        sizeof(unsigned long) * 8, 0));
                    if (hn.mbind_rc != 0) {
                        const int e = errno;
                        throw std::runtime_error(
                            "Phase 2C-0: 热点数据区 mbind 失败, node=" +
                            std::to_string(n) + ", errno=" + std::to_string(e));
                    }
                }
            }

            // 位图只由 node 0 填充：越界与重复在这里报错。
            Level0HotNode &h0 = hot_nodes_[0];
            for (size_t i = 0; i < slots; ++i) {
                const tableint id = ranked_ids[i];
                if (static_cast<size_t>(id) >= n_cur) {
                    throw std::runtime_error(
                        "Phase 2C-0: 热点 id 越界: " + std::to_string(id) +
                        " >= cur_element_count " + std::to_string(n_cur));
                }
                const size_t w = static_cast<size_t>(id) >> 6;
                const unsigned long long bit = 1ULL << (id & 63);
                if (h0.bitmap[w] & bit) {
                    throw std::runtime_error(
                        "Phase 2C-0: 热点 id 重复: " + std::to_string(id));
                }
                h0.bitmap[w] |= bit;
            }

            // 前缀和：prefix[b] = 元素 [0, b*512) 中被选中的个数。
            size_t acc = 0;
            h0.prefix[0] = 0;
            for (size_t b = 0; b < blocks; ++b) {
                h0.prefix[b] = static_cast<uint32_t>(acc);
                const size_t w0 = b * 8;
                const size_t w1 = std::min(w0 + 8, words);
                for (size_t w = w0; w < w1; ++w)
                    acc += static_cast<size_t>(__builtin_popcountll(h0.bitmap[w]));
            }
            h0.prefix[blocks] = static_cast<uint32_t>(acc);

            if (static_cast<size_t>(h0.prefix[blocks]) != slots) {
                throw std::runtime_error("Phase 2C-0: 前缀和与槽位数不一致");
            }

            // 其余 node 的映射结构与 node 0 完全相同。
            for (size_t n = 1; n < num_nodes; ++n)
                memcpy(hot_nodes_[n].mapping_base, h0.mapping_base, map_bytes);

            // 记录按整块复制；槽位由 rank 决定，因此写入位置与文件顺序无关。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                for (size_t i = 0; i < slots; ++i) {
                    const tableint id = ranked_ids[i];
                    const size_t slot = hotRank(h0, id);
                    memcpy(hn.base + slot * stride,
                           data_level0_memory_ + static_cast<size_t>(id) * stride,
                           stride);
                }
            }

            // 全部填好之后才改成只读；此后写路径必须被显式拒绝。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                if (hn.base != nullptr &&
                    mprotect(hn.base, hn.mapped_bytes, PROT_READ) != 0) {
                    throw std::runtime_error(
                        "Phase 2C-0: 热点数据区 mprotect 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(errno));
                }
                if (mprotect(hn.mapping_base, map_bytes, PROT_READ) != 0) {
                    throw std::runtime_error(
                        "Phase 2C-0: 热点映射区 mprotect 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(errno));
                }
            }
        } catch (...) {
            hot_source_ = "none";
            hot_budget_bytes_ = 0;
            releaseHotCopies();
            throw;
        }

        hot_enabled_ = true;
        hot_slots_ = slots;
        hot_total_bytes_ = num_nodes * (data_map_bytes + map_bytes);
        return slots;
    }

    // P3-04：每 node 各自一份热点集合。与 buildHotLevel0Copies 的旧原型不同，
    // 这里不会有“node 0 建位图、其余 node memcpy”的共享结构：
    //   * 每个 node 独立 mmap bitmap/prefix，独立填位、独立算前缀和；
    //   * 每条记录按本 node 自己的 hotRank 定位并复制；
    //   * 允许四个集合互不相同（B 臂），也允许四份相同（G/U 臂）。
    // ranked_ids_per_node[n] 只取前 slots 条；slots 由同一预算与各集合
    // 长度的最小值确定。返回实际 slots。
    size_t buildPerNodeHotLevel0Copies(
        const std::vector<std::vector<tableint>> &ranked_ids_per_node,
        size_t budget_bytes, size_t num_nodes,
        const std::string &source_desc) {
        releaseHotCopies();
        if (num_nodes < 1 || num_nodes > 8)
            throw std::runtime_error("P3-04: num_nodes 必须在 1..8");
        if (ranked_ids_per_node.size() != num_nodes)
            throw std::runtime_error(
                "P3-04: 每 node 集合数 " +
                std::to_string(ranked_ids_per_node.size()) +
                " 与 num_nodes=" + std::to_string(num_nodes) + " 不一致");
        const size_t n_cur = cur_element_count.load();
        const size_t stride = size_data_per_element_;
        size_t fixed_total = 0;
        size_t slots = solveHotSlots(stride, num_nodes, max_elements_,
                                     budget_bytes, fixed_total);
        if (fixed_total > budget_bytes) {
            throw std::runtime_error(
                "P3-04: 固定映射结构 " + std::to_string(fixed_total) +
                " B 已超过预算 " + std::to_string(budget_bytes) + " B");
        }
        if (slots > n_cur) slots = n_cur;
        for (const auto &ids : ranked_ids_per_node)
            slots = std::min(slots, ids.size());

        const size_t words = (max_elements_ + 63) / 64;
        const size_t blocks = (words + 7) / 8;
        const size_t map_bytes = hotMappingBytesPerNode(max_elements_);
        const size_t data_bytes = slots * stride;
        const size_t data_map_bytes =
            (slots > 0) ? hotRoundUpPages(data_bytes) : 0;

        hot_budget_bytes_ = budget_bytes;
        hot_source_ = source_desc;

        try {
            hot_nodes_.assign(num_nodes, Level0HotNode());
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                hn.slots = slots;
                hn.bitmap_words = words;
                hn.prefix_blocks = blocks;
                const unsigned long mask = 1UL << n;

                hn.mapping_base = static_cast<char *>(mmap(
                    nullptr, map_bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                if (hn.mapping_base == MAP_FAILED) {
                    hn.mapping_base = nullptr;
                    throw std::runtime_error(
                        "P3-04: 热点映射区 mmap 失败, node=" +
                        std::to_string(n) + ", errno=" +
                        std::to_string(errno));
                }
                hn.mapping_mapped_bytes = map_bytes;
                hn.mapping_mbind_rc = static_cast<int>(syscall(
                    SYS_mbind, hn.mapping_base, map_bytes, MPOL_BIND, &mask,
                    sizeof(unsigned long) * 8, 0));
                if (hn.mapping_mbind_rc != 0) {
                    const int e = errno;
                    throw std::runtime_error(
                        "P3-04: 热点映射区 mbind 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(e));
                }
                memset(hn.mapping_base, 0, map_bytes);
                hn.bitmap =
                    reinterpret_cast<unsigned long long *>(hn.mapping_base);
                hn.prefix = reinterpret_cast<uint32_t *>(
                    hn.mapping_base +
                    words * sizeof(unsigned long long));

                if (data_map_bytes != 0) {
                    hn.base = static_cast<char *>(mmap(
                        nullptr, data_map_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                    if (hn.base == MAP_FAILED) {
                        hn.base = nullptr;
                        throw std::runtime_error(
                            "P3-04: 热点数据区 mmap 失败, node=" +
                            std::to_string(n) + ", errno=" +
                            std::to_string(errno));
                    }
                    hn.mapped_bytes = data_map_bytes;
                    hn.data_bytes = data_bytes;
                    hn.mbind_rc = static_cast<int>(syscall(
                        SYS_mbind, hn.base, data_map_bytes, MPOL_BIND, &mask,
                        sizeof(unsigned long) * 8, 0));
                    if (hn.mbind_rc != 0) {
                        const int e = errno;
                        throw std::runtime_error(
                            "P3-04: 热点数据区 mbind 失败, node=" +
                            std::to_string(n) + ", errno=" +
                            std::to_string(e));
                    }
                }
            }

            // 每个 node 用自己的集合独立填位图；越界/重复在该 node 报错。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                const std::vector<tableint> &ids = ranked_ids_per_node[n];
                for (size_t i = 0; i < slots; ++i) {
                    const tableint id = ids[i];
                    if (static_cast<size_t>(id) >= n_cur) {
                        throw std::runtime_error(
                            "P3-04: node " + std::to_string(n) +
                            " 热点 id 越界: " + std::to_string(id) +
                            " >= cur_element_count " + std::to_string(n_cur));
                    }
                    const size_t w = static_cast<size_t>(id) >> 6;
                    const unsigned long long bit = 1ULL << (id & 63);
                    if (hn.bitmap[w] & bit) {
                        throw std::runtime_error(
                            "P3-04: node " + std::to_string(n) +
                            " 热点 id 重复: " + std::to_string(id));
                    }
                    hn.bitmap[w] |= bit;
                }
            }

            // 每个 node 独立算前缀和，并核对总数恰好是 slots。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                size_t acc = 0;
                hn.prefix[0] = 0;
                for (size_t b = 0; b < blocks; ++b) {
                    hn.prefix[b] = static_cast<uint32_t>(acc);
                    const size_t w0 = b * 8;
                    const size_t w1 = std::min(w0 + 8, words);
                    for (size_t w = w0; w < w1; ++w)
                        acc += static_cast<size_t>(
                            __builtin_popcountll(hn.bitmap[w]));
                }
                hn.prefix[blocks] = static_cast<uint32_t>(acc);
                if (acc != slots) {
                    throw std::runtime_error(
                        "P3-04: node " + std::to_string(n) +
                        " 前缀和 " + std::to_string(acc) +
                        " 与槽位数 " + std::to_string(slots) + " 不一致");
                }
            }

            // 独立复制：本 node 的槽位只用本 node 的 bitmap/prefix 计算。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                const std::vector<tableint> &ids = ranked_ids_per_node[n];
                for (size_t i = 0; i < slots; ++i) {
                    const tableint id = ids[i];
                    const size_t slot = hotRank(hn, id);
                    if (slot >= slots)
                        throw std::runtime_error(
                            "P3-04: node " + std::to_string(n) +
                            " rank 越界: " + std::to_string(slot));
                    memcpy(hn.base + slot * stride,
                           data_level0_memory_ +
                               static_cast<size_t>(id) * stride,
                           stride);
                }
            }

            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                if (hn.base != nullptr &&
                    mprotect(hn.base, hn.mapped_bytes, PROT_READ) != 0) {
                    throw std::runtime_error(
                        "P3-04: 热点数据区 mprotect 失败, node=" +
                        std::to_string(n) + ", errno=" +
                        std::to_string(errno));
                }
                if (mprotect(hn.mapping_base, map_bytes, PROT_READ) != 0) {
                    throw std::runtime_error(
                        "P3-04: 热点映射区 mprotect 失败, node=" +
                        std::to_string(n) + ", errno=" +
                        std::to_string(errno));
                }
            }
        } catch (...) {
            hot_source_ = "none";
            hot_budget_bytes_ = 0;
            releaseHotCopies();
            throw;
        }

        hot_enabled_ = true;
        hot_slots_ = slots;
        hot_total_bytes_ = num_nodes * (data_map_bytes + map_bytes);
        return slots;
    }

    // P3-05：固定容量的每 node 独立热点副本。
    //   * 每 node 数据区一律按 slot_capacity 槽位 mmap 并整块触页（写零），
    //     即使该 node 的有效集合更短 —— 四 node 的容量上限相同；
    //   * 有效记录数 = 该 node 集合的实际长度（<= slot_capacity），可以不同；
    //   * bitmap/prefix 只反映本 node 的有效集合，prefix 总数 == 有效数；
    //   * rank 只会落在 [0, 有效数)，未用槽位不可能被命中；
    //   * 预算：num_nodes × 数据 slab + reserve_bytes <= budget_bytes。
    // reserve_bytes 是元数据/中心/队列/控制等预留（P3-05 用 10 MiB），
    // 映射结构本身也在其中，由调用方按实际值核对。
    size_t buildPerNodeHotLevel0CopiesFixed(
        const std::vector<std::vector<tableint>> &ranked_ids_per_node,
        size_t slot_capacity, size_t budget_bytes, size_t reserve_bytes,
        size_t num_nodes, const std::string &source_desc) {
        releaseHotCopies();
        if (num_nodes < 1 || num_nodes > 8)
            throw std::runtime_error("P3-05: num_nodes 必须在 1..8");
        if (ranked_ids_per_node.size() != num_nodes)
            throw std::runtime_error(
                "P3-05: 每 node 集合数 " +
                std::to_string(ranked_ids_per_node.size()) +
                " 与 num_nodes=" + std::to_string(num_nodes) + " 不一致");
        if (slot_capacity == 0)
            throw std::runtime_error("P3-05: slot_capacity 必须显式给正值");
        const size_t n_cur = cur_element_count.load();
        const size_t stride = size_data_per_element_;
        const size_t words = (max_elements_ + 63) / 64;
        const size_t blocks = (words + 7) / 8;
        const size_t map_bytes = hotMappingBytesPerNode(max_elements_);
        const size_t data_bytes = slot_capacity * stride;   // 预留逻辑字节
        const size_t data_map_bytes = hotRoundUpPages(data_bytes);
        const size_t data_total = num_nodes * data_map_bytes;
        if (data_total + reserve_bytes > budget_bytes) {
            throw std::runtime_error(
                "P3-05: 四 node 数据 slab " + std::to_string(data_total) +
                " B + 预留 " + std::to_string(reserve_bytes) +
                " B 超过预算 " + std::to_string(budget_bytes) + " B");
        }
        std::vector<size_t> eff(num_nodes, 0);
        for (size_t n = 0; n < num_nodes; ++n) {
            eff[n] = ranked_ids_per_node[n].size();
            if (eff[n] > slot_capacity)
                throw std::runtime_error(
                    "P3-05: node " + std::to_string(n) + " 集合长度 " +
                    std::to_string(eff[n]) + " 超过槽位上限 " +
                    std::to_string(slot_capacity));
            if (eff[n] > n_cur)
                throw std::runtime_error(
                    "P3-05: node " + std::to_string(n) + " 集合长度 " +
                    std::to_string(eff[n]) + " 超过索引元素数 " +
                    std::to_string(n_cur));
        }

        hot_budget_bytes_ = budget_bytes;
        hot_source_ = source_desc;

        try {
            hot_nodes_.assign(num_nodes, Level0HotNode());
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                hn.slots = eff[n];
                hn.slot_capacity = slot_capacity;
                hn.bitmap_words = words;
                hn.prefix_blocks = blocks;
                const unsigned long mask = 1UL << n;

                hn.mapping_base = static_cast<char *>(mmap(
                    nullptr, map_bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                if (hn.mapping_base == MAP_FAILED) {
                    hn.mapping_base = nullptr;
                    throw std::runtime_error(
                        "P3-05: 热点映射区 mmap 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(errno));
                }
                hn.mapping_mapped_bytes = map_bytes;
                hn.mapping_mbind_rc = static_cast<int>(syscall(
                    SYS_mbind, hn.mapping_base, map_bytes, MPOL_BIND, &mask,
                    sizeof(unsigned long) * 8, 0));
                if (hn.mapping_mbind_rc != 0) {
                    const int e = errno;
                    throw std::runtime_error(
                        "P3-05: 热点映射区 mbind 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(e));
                }
                memset(hn.mapping_base, 0, map_bytes);
                hn.bitmap =
                    reinterpret_cast<unsigned long long *>(hn.mapping_base);
                hn.prefix = reinterpret_cast<uint32_t *>(
                    hn.mapping_base + words * sizeof(unsigned long long));

                // 数据区永远按 K 预留：mmap、mbind，然后整块写零触页。
                hn.base = static_cast<char *>(mmap(
                    nullptr, data_map_bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                if (hn.base == MAP_FAILED) {
                    hn.base = nullptr;
                    throw std::runtime_error(
                        "P3-05: 热点数据区 mmap 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(errno));
                }
                hn.mapped_bytes = data_map_bytes;
                hn.data_bytes = data_bytes;
                hn.mbind_rc = static_cast<int>(syscall(
                    SYS_mbind, hn.base, data_map_bytes, MPOL_BIND, &mask,
                    sizeof(unsigned long) * 8, 0));
                if (hn.mbind_rc != 0) {
                    const int e = errno;
                    throw std::runtime_error(
                        "P3-05: 热点数据区 mbind 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(e));
                }
                memset(hn.base, 0, data_map_bytes);
            }

            // 每个 node 用自己的集合独立填位图；越界/重复在该 node 报错。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                const std::vector<tableint> &ids = ranked_ids_per_node[n];
                for (size_t i = 0; i < eff[n]; ++i) {
                    const tableint id = ids[i];
                    if (static_cast<size_t>(id) >= n_cur) {
                        throw std::runtime_error(
                            "P3-05: node " + std::to_string(n) +
                            " 热点 id 越界: " + std::to_string(id) +
                            " >= cur_element_count " + std::to_string(n_cur));
                    }
                    const size_t w = static_cast<size_t>(id) >> 6;
                    const unsigned long long bit = 1ULL << (id & 63);
                    if (hn.bitmap[w] & bit) {
                        throw std::runtime_error(
                            "P3-05: node " + std::to_string(n) +
                            " 热点 id 重复: " + std::to_string(id));
                    }
                    hn.bitmap[w] |= bit;
                }
            }

            // 每个 node 独立算前缀和，并核对总数恰好是有效记录数。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                size_t acc = 0;
                hn.prefix[0] = 0;
                for (size_t b = 0; b < blocks; ++b) {
                    hn.prefix[b] = static_cast<uint32_t>(acc);
                    const size_t w0 = b * 8;
                    const size_t w1 = std::min(w0 + 8, words);
                    for (size_t w = w0; w < w1; ++w)
                        acc += static_cast<size_t>(
                            __builtin_popcountll(hn.bitmap[w]));
                }
                hn.prefix[blocks] = static_cast<uint32_t>(acc);
                if (acc != eff[n]) {
                    throw std::runtime_error(
                        "P3-05: node " + std::to_string(n) +
                        " 前缀和 " + std::to_string(acc) + " 与有效记录数 " +
                        std::to_string(eff[n]) + " 不一致");
                }
            }

            // 独立复制：本 node 的槽位只用本 node 的 bitmap/prefix 计算。
            // 槽位必然 < 有效数，未用槽位保持全零且不会被 rank 指到。
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                const std::vector<tableint> &ids = ranked_ids_per_node[n];
                for (size_t i = 0; i < eff[n]; ++i) {
                    const tableint id = ids[i];
                    const size_t slot = hotRank(hn, id);
                    if (slot >= eff[n])
                        throw std::runtime_error(
                            "P3-05: node " + std::to_string(n) +
                            " rank 越界: " + std::to_string(slot) + " >= " +
                            std::to_string(eff[n]));
                    memcpy(hn.base + slot * stride,
                           data_level0_memory_ +
                               static_cast<size_t>(id) * stride,
                           stride);
                }
            }

            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                if (mprotect(hn.base, hn.mapped_bytes, PROT_READ) != 0) {
                    throw std::runtime_error(
                        "P3-05: 热点数据区 mprotect 失败, node=" +
                        std::to_string(n) + ", errno=" +
                        std::to_string(errno));
                }
                if (mprotect(hn.mapping_base, map_bytes, PROT_READ) != 0) {
                    throw std::runtime_error(
                        "P3-05: 热点映射区 mprotect 失败, node=" +
                        std::to_string(n) + ", errno=" +
                        std::to_string(errno));
                }
            }
        } catch (...) {
            hot_source_ = "none";
            hot_budget_bytes_ = 0;
            releaseHotCopies();
            throw;
        }

        size_t max_eff = 0;
        for (size_t n = 0; n < num_nodes; ++n) max_eff = std::max(max_eff, eff[n]);
        hot_enabled_ = true;
        hot_slots_ = max_eff;
        hot_slot_capacity_ = slot_capacity;
        hot_data_bytes_ = data_total;
        hot_total_bytes_ = data_total + num_nodes * map_bytes;
        return max_eff;
    }

    // P3-02：直接偏移表示的热点副本。要求索引已按热点前缀重排：
    // 新内部 id [0, slots) 就是热点记录，槽位 = 新 id。
    // 每 node 一份只读 slab，逐条复制 level-0 记录（含向量、label、
    // count/delete 与已重映射的邻接）。不建 bitmap/prefix。
    // slots == 0 时只建立状态，不分配数据区（E 臂的空路径对照）。
    size_t buildDirectHotCopies(size_t slots, size_t num_nodes,
                                size_t budget_bytes,
                                const std::string &source_desc) {
        releaseHotCopies();
        if (num_nodes < 1 || num_nodes > 8)
            throw std::runtime_error("P3-02: num_nodes 必须在 1..8");
        const size_t n_cur = cur_element_count.load();
        const size_t stride = size_data_per_element_;
        if (slots > n_cur) slots = n_cur;
        const size_t data_bytes = slots * stride;
        const size_t data_map_bytes = (slots > 0) ? hotRoundUpPages(data_bytes) : 0;
        const size_t total = num_nodes * data_map_bytes;
        if (total > budget_bytes) {
            throw std::runtime_error(
                "P3-02: 直接偏移副本 " + std::to_string(total) +
                " B 超过预算 " + std::to_string(budget_bytes) + " B");
        }

        hot_budget_bytes_ = budget_bytes;
        hot_source_ = source_desc;
        try {
            hot_nodes_.assign(num_nodes, Level0HotNode());
            for (size_t n = 0; n < num_nodes; ++n) {
                Level0HotNode &hn = hot_nodes_[n];
                hn.slots = slots;
                hn.data_bytes = data_bytes;
                hn.mapped_bytes = data_map_bytes;
                if (data_map_bytes == 0) continue;

                const unsigned long mask = 1UL << n;
                hn.base = static_cast<char *>(mmap(
                    nullptr, data_map_bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
                if (hn.base == MAP_FAILED) {
                    hn.base = nullptr;
                    throw std::runtime_error(
                        "P3-02: 热点数据区 mmap 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(errno));
                }
                hn.mbind_rc = static_cast<int>(syscall(
                    SYS_mbind, hn.base, data_map_bytes, MPOL_BIND, &mask,
                    sizeof(unsigned long) * 8, 0));
                if (hn.mbind_rc != 0) {
                    const int e = errno;
                    throw std::runtime_error(
                        "P3-02: 热点数据区 mbind 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(e));
                }
                // 槽位 = 新内部 id；源记录在重排后的 level-0 区域。
                for (size_t id = 0; id < slots; ++id) {
                    std::memcpy(hn.base + id * stride,
                                data_level0_memory_ + id * stride, stride);
                }
                if (mprotect(hn.base, data_map_bytes, PROT_READ) != 0) {
                    throw std::runtime_error(
                        "P3-02: 热点数据区 mprotect 失败, node=" +
                        std::to_string(n) + ", errno=" + std::to_string(errno));
                }
            }
        } catch (...) {
            hot_source_ = "none";
            hot_budget_bytes_ = 0;
            releaseHotCopies();
            throw;
        }

        hot_direct_ = true;
        hot_enabled_ = true;
        hot_slots_ = slots;
        hot_total_bytes_ = total;
        return slots;
    }

    struct HotNodeInfo {
        int node;
        unsigned long long base;
        unsigned long long mapping_base;
        size_t mapped_bytes;
        size_t data_bytes;
        size_t slots;
        size_t slot_capacity;
        size_t mapping_mapped_bytes;
        int mbind_rc;
        int mapping_mbind_rc;
    };

    std::vector<HotNodeInfo> hotNodeInfos() const {
        std::vector<HotNodeInfo> out;
        out.reserve(hot_nodes_.size());
        for (size_t n = 0; n < hot_nodes_.size(); ++n) {
            const Level0HotNode &hn = hot_nodes_[n];
            HotNodeInfo i{};
            i.node = static_cast<int>(n);
            i.base = reinterpret_cast<unsigned long long>(hn.base);
            i.mapping_base = reinterpret_cast<unsigned long long>(hn.mapping_base);
            i.mapped_bytes = hn.mapped_bytes;
            i.data_bytes = hn.data_bytes;
            i.slots = hn.slots;
            i.slot_capacity = hn.slot_capacity;
            i.mapping_mapped_bytes = hn.mapping_mapped_bytes;
            i.mbind_rc = hn.mbind_rc;
            i.mapping_mbind_rc = hn.mapping_mbind_rc;
            out.push_back(i);
        }
        return out;
    }

    bool hotEnabled() const { return hot_enabled_; }
    bool hotDirect() const { return hot_direct_; }
    // P3-05：固定容量构建下 hotSlots() 是各 node 有效数的最大值；
    // 逐 node 有效数与预留容量请用 hotNodeInfos()。
    size_t hotSlots() const { return hot_slots_; }
    size_t hotSlotCapacity() const { return hot_slot_capacity_; }
    size_t hotDataBytes() const { return hot_data_bytes_; }
    size_t hotTotalBytes() const { return hot_total_bytes_; }
    size_t hotBudgetBytes() const { return hot_budget_bytes_; }
    void setHotBudgetFraction(double f) { hot_budget_fraction_ = f; }
    double hotBudgetFraction() const { return hot_budget_fraction_; }
    const char *hotSource() const { return hot_source_.c_str(); }
    size_t hotNodeCount() const { return hot_nodes_.size(); }
    size_t hotMappingBytesPerNodeValue() const {
        return hot_direct_ ? 0 : hotMappingBytesPerNode(max_elements_);
    }
    // P3-02：直接偏移表示的持久控制结构字节（本实例新增部分）。
    // 只用于证据与预算核对；不进搜索路径。
    size_t hotControlBytes() const {
        return hot_nodes_.capacity() * sizeof(Level0HotNode)
             + hot_source_.capacity() + 1
             + sizeof(hot_direct_) + sizeof(hot_slots_)
             + sizeof(hot_slot_capacity_)
             + sizeof(hot_total_bytes_) + sizeof(hot_data_bytes_)
             + sizeof(hot_budget_bytes_)
             + sizeof(hot_budget_fraction_);
    }

    // P3-04：选中判定必须带 node —— 四份集合可以不同，不能再看 node 0 的位图。
    bool hotIsSelected(tableint id, size_t node) const {
        if (!hot_enabled_ || node >= hot_nodes_.size()) return false;
        const Level0HotNode &hn = hot_nodes_[node];
        if (hot_direct_) return static_cast<size_t>(id) < hot_slots_;
        const size_t w = static_cast<size_t>(id) >> 6;
        if (w >= hn.bitmap_words) return false;
        return (hn.bitmap[w] & (1ULL << (id & 63))) != 0;
    }
    bool hotIsSelected(tableint id) const { return hotIsSelected(id, 0); }

    // P3-04：每 node 独立校验。expected[n] 是该 node 的完整集合（顺序不限），
    // 必须与 buildPerNodeHotLevel0Copies 的输入一致。检查：
    //   * 集合大小、bitmap 归属、prefix 总数；
    //   * 每个选中 id 的 rank 与按 id 升序的期望 rank 完全相同；
    //   * 每个选中 id 的槽位记录与原始 level-0 记录逐字节相同；
    //   * 每 node 抽样 unselected_samples 个未选中 id：bit 未置位、指针为 null。
    // 任一失败写入 err 并返回 false；否则返回 true 并填 stats。
    struct HotPerNodeVerifyStats {
        size_t checked_selected = 0;
        size_t checked_slot_records = 0;
        size_t checked_slot_bytes = 0;
        size_t checked_unselected = 0;
    };

    bool verifyPerNodeHotCopies(
        const std::vector<std::vector<tableint>> &expected,
        size_t unselected_samples, std::string &err,
        HotPerNodeVerifyStats &stats) const {
        stats = HotPerNodeVerifyStats();
        err.clear();
        if (!hot_enabled_ || hot_direct_) {
            err = "hot copies 未启用或不是 bitmap 布局";
            return false;
        }
        if (expected.size() != hot_nodes_.size()) {
            err = "期望集合数 " + std::to_string(expected.size()) +
                  " != hot node 数 " + std::to_string(hot_nodes_.size());
            return false;
        }
        const size_t stride = size_data_per_element_;
        const size_t n_cur = cur_element_count.load();
        for (size_t n = 0; n < hot_nodes_.size(); ++n) {
            const Level0HotNode &hn = hot_nodes_[n];
            if (expected[n].size() != hn.slots) {
                err = "node " + std::to_string(n) + " 集合大小 " +
                      std::to_string(expected[n].size()) + " != 该 node 有效记录数 " +
                      std::to_string(hn.slots);
                return false;
            }
            if (static_cast<size_t>(hn.prefix[hn.prefix_blocks]) != hn.slots) {
                err = "node " + std::to_string(n) + " 前缀和 " +
                      std::to_string(hn.prefix[hn.prefix_blocks]) +
                      " != 有效记录数 " + std::to_string(hn.slots);
                return false;
            }
            if (hn.slot_capacity != 0 && hn.slots > hn.slot_capacity) {
                err = "node " + std::to_string(n) + " 有效记录数超过预留容量";
                return false;
            }
            std::vector<tableint> sorted = expected[n];
            std::sort(sorted.begin(), sorted.end());
            for (size_t i = 0; i < sorted.size(); ++i) {
                const tableint id = sorted[i];
                if (static_cast<size_t>(id) >= n_cur) {
                    err = "node " + std::to_string(n) + " 期望 id 越界 " +
                          std::to_string(id);
                    return false;
                }
                if (i > 0 && sorted[i - 1] == id) {
                    err = "node " + std::to_string(n) + " 期望 id 重复 " +
                          std::to_string(id);
                    return false;
                }
                if (!hotIsSelected(id, n)) {
                    err = "node " + std::to_string(n) + " 位图漏选 id " +
                          std::to_string(id);
                    return false;
                }
                const size_t got = hotRank(hn, id);
                if (got != i) {
                    err = "node " + std::to_string(n) + " id " +
                          std::to_string(id) + " rank=" +
                          std::to_string(got) + " 期望 " + std::to_string(i);
                    return false;
                }
                const char *dst = hn.base + got * stride;
                const char *src =
                    data_level0_memory_ + static_cast<size_t>(id) * stride;
                if (memcmp(dst, src, stride) != 0) {
                    err = "node " + std::to_string(n) + " id " +
                          std::to_string(id) + " 槽位记录与原件不同";
                    return false;
                }
                ++stats.checked_selected;
                ++stats.checked_slot_records;
                stats.checked_slot_bytes += stride;
            }
            // 未选中抽样：确定性地跨 id 空间取样，不依赖随机数。
            const size_t want = std::min(unselected_samples, n_cur);
            size_t considered = 0;
            for (size_t s = 0; s < want; ++s) {
                const tableint id = static_cast<tableint>(
                    (n_cur - 1) * s / std::max<size_t>(want, 1));
                if (std::binary_search(sorted.begin(), sorted.end(), id))
                    continue;
                ++considered;
                if (hotIsSelected(id, n)) {
                    err = "node " + std::to_string(n) + " 位图多选 id " +
                          std::to_string(id);
                    return false;
                }
                if (hotRecordPtr(n, id) != nullptr) {
                    err = "node " + std::to_string(n) +
                          " 未选中 id 仍有热点指针 " + std::to_string(id);
                    return false;
                }
                ++stats.checked_unselected;
            }
            if (considered == 0 && want > 0) {
                err = "node " + std::to_string(n) + " 未选中抽样为空";
                return false;
            }
        }
        return true;
    }

    // 证据用：第 node 份副本中该 id 的记录地址；未选中返回 nullptr。
    const char *hotRecordPtr(size_t node, tableint id) const {
        if (!hot_enabled_ || node >= hot_nodes_.size()) return nullptr;
        const Level0HotNode &hn = hot_nodes_[node];
        if (hot_direct_) {
            if (static_cast<size_t>(id) >= hot_slots_) return nullptr;
            return hn.base + static_cast<size_t>(id) * size_data_per_element_;
        }
        const size_t w = static_cast<size_t>(id) >> 6;
        if (w >= hn.bitmap_words) return nullptr;
        if (!(hn.bitmap[w] & (1ULL << (id & 63)))) return nullptr;
        return hn.base + hotRank(hn, id) * size_data_per_element_;
    }

    // 索引结构分配字节（供内存证据区分解）：level-0 映射 + 上层邻接表。
    size_t indexLevel0MappedBytes() const { return data_level0_mapped_bytes_; }
    size_t indexUpperLinkBytes() const {
        size_t total = 0;
        const size_t n = cur_element_count.load();
        for (size_t i = 0; i < n; ++i) {
            if (element_levels_[i] > 0)
                total += static_cast<size_t>(element_levels_[i]) * size_links_per_element_;
        }
        return total;
    }

#ifdef HNSW_VISIT_TRACE
    // 补丁：把节点所在层暴露出来，热点谱要按层统计访问贡献
    //（上层只有几千个点却出现在每条查询路径上，是"结构性热点"的来源）
    int traceElementLevel(tableint internal_id) const { return element_levels_[internal_id]; }
    int traceMaxLevel() const { return maxlevel_; }

    // 采集实验/页映射用：暴露内存布局常量，让分析端能精确算出
    // "第 i 个节点的块在哪个地址"，而不是靠猜。
    //   块地址 = traceDataLevel0Base() + i * traceSizeDataPerElement()
    //   块内 = [邻居表(offsetLevel0)][向量(offsetData)][label]
    const char *traceDataLevel0Base() const { return data_level0_memory_; }
    size_t traceSizeDataPerElement() const { return size_data_per_element_; }
    size_t traceOffsetData() const { return offsetData_; }
    size_t traceOffsetLevel0() const { return offsetLevel0_; }
#endif

    size_t getDeletedCount() {
        return num_deleted_;
    }

    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayer(tableint ep_id, const void *data_point, int layer) {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;

        dist_t lowerBound;
        if (!isMarkedDeleted(ep_id)) {
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            top_candidates.emplace(dist, ep_id);
            lowerBound = dist;
            candidateSet.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidateSet.emplace(-lowerBound, ep_id);
        }
        visited_array[ep_id] = visited_array_tag;

        while (!candidateSet.empty()) {
            std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
            if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_) {
                break;
            }
            candidateSet.pop();

            tableint curNodeNum = curr_el_pair.second;

            std::unique_lock <std::mutex> lock(link_list_locks_[curNodeNum]);

            int *data;  // = (int *)(linkList0_ + curNodeNum * size_links_per_element0_);
            if (layer == 0) {
                data = (int*)get_linklist0(curNodeNum);
            } else {
                data = (int*)get_linklist(curNodeNum, layer);
//                    data = (int *) (linkLists_[curNodeNum] + (layer - 1) * size_links_per_element_);
            }
            size_t size = getListCount((linklistsizeint*)data);
            tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
            _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
            _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
            _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
            _mm_prefetch(getDataByInternalId(*(datal + 1)), _MM_HINT_T0);
#endif

            for (size_t j = 0; j < size; j++) {
                tableint candidate_id = *(datal + j);
//                    if (candidate_id == 0) continue;
#ifdef USE_SSE
                _mm_prefetch((char *) (visited_array + *(datal + j + 1)), _MM_HINT_T0);
                _mm_prefetch(getDataByInternalId(*(datal + j + 1)), _MM_HINT_T0);
#endif
                if (visited_array[candidate_id] == visited_array_tag) continue;
                visited_array[candidate_id] = visited_array_tag;
                char *currObj1 = (getDataByInternalId(candidate_id));

                dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
                if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
                    candidateSet.emplace(-dist1, candidate_id);
#ifdef USE_SSE
                    _mm_prefetch(getDataByInternalId(candidateSet.top().second), _MM_HINT_T0);
#endif

                    if (!isMarkedDeleted(candidate_id))
                        top_candidates.emplace(dist1, candidate_id);

                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();

                    if (!top_candidates.empty())
                        lowerBound = top_candidates.top().first;
                }
            }
        }
        visited_list_pool_->releaseVisitedList(vl);

        return top_candidates;
    }


    // bare_bone_search means there is no check for deletions and stop condition is ignored in return of extra performance
    //
    // 【Phase 2A / external_vl】非空时使用调用方提供的 visited 数组，不碰
    // visited_list_pool_ 的借还锁。列表归调用方所有，调用方负责容量与生命周期
    // （每 worker 独占；搜索前在这里 reset 推进 tag，回绕时自动清零）。
    // 为空时完全保持旧行为：从共享池借一个、用完归还。
    template <bool bare_bone_search = true, bool collect_metrics = false>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerST(
        tableint ep_id,
        const void *data_point,
        size_t ef,
        BaseFilterFunctor* isIdAllowed = nullptr,
        BaseSearchStopCondition<dist_t>* stop_condition = nullptr,
        VisitedList* external_vl = nullptr) const {
        VisitedList *vl = nullptr;
        bool borrowed_from_pool = false;
        if (external_vl != nullptr) {
            vl = external_vl;
            vl->reset();
        } else {
            vl = visited_list_pool_->getFreeVisitedList();
            borrowed_from_pool = true;
        }
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;


        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

        dist_t lowerBound;
        if (bare_bone_search || 
            (!isMarkedDeleted(ep_id) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(ep_id))))) {
            char* ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            if (!bare_bone_search && stop_condition) {
                stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
            }
            candidate_set.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidate_set.emplace(-lowerBound, ep_id);
        }

        visited_array[ep_id] = visited_array_tag;
        HNSW_TRACE_VISIT(ep_id);   // 补丁：第 0 层的入口点也算一次访问
        HNSW_TRACE_ENTRY(ep_id);   // 采集实验：记录入口点（不属于任何一次展开）

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t candidate_dist = -current_node_pair.first;

            bool flag_stop_search;
            if (bare_bone_search) {
                flag_stop_search = candidate_dist > lowerBound;
            } else {
                if (stop_condition) {
                    flag_stop_search = stop_condition->should_stop_search(candidate_dist, lowerBound);
                } else {
                    flag_stop_search = candidate_dist > lowerBound && top_candidates.size() == ef;
                }
            }
            if (flag_stop_search) {
                break;
            }
            candidate_set.pop();

            tableint current_node_id = current_node_pair.second;
            int *data = (int *) get_linklist0(current_node_id);
            size_t size = getListCount((linklistsizeint*)data);
            HNSW_TRACE_LIST(size);
            HNSW_TRACE_POP(current_node_id, size);   // 采集实验：一次展开（弹出顺序）
//                bool cur_node_deleted = isMarkedDeleted(current_node_id);
            if (collect_metrics) {
                metric_hops++;
                metric_distance_computations+=size;
            }

#ifdef USE_SSE
            _mm_prefetch((char *) (visited_array + *(data + 1)), _MM_HINT_T0);
            _mm_prefetch((char *) (visited_array + *(data + 1) + 64), _MM_HINT_T0);
            // Phase 2C-0：预取也必须走热点解析，否则热点记录仍会被
            // 预取到原始区域（远端），收益被抵消。
            _mm_prefetch(level0RecordPtr(*(data + 1)) + offsetData_, _MM_HINT_T0);
            _mm_prefetch((char *) (data + 2), _MM_HINT_T0);
#endif

            for (size_t j = 1; j <= size; j++) {
                int candidate_id = *(data + j);
//                    if (candidate_id == 0) continue;
#ifdef USE_SSE
                _mm_prefetch((char *) (visited_array + *(data + j + 1)), _MM_HINT_T0);
                _mm_prefetch(level0RecordPtr(*(data + j + 1)) + offsetData_,
                                _MM_HINT_T0);  ////////////
#endif
                if (!(visited_array[candidate_id] == visited_array_tag)) {
                    visited_array[candidate_id] = visited_array_tag;
                    HNSW_TRACE_VISIT(candidate_id);   // 补丁：首次访问一个节点
                    HNSW_TRACE_NEW(candidate_id);     // 采集实验：本次展开新看到的邻居

                    char *currObj1 = (getDataByInternalId(candidate_id));
                    dist_t dist = fstdistfunc_(data_point, currObj1, dist_func_param_);

                    bool flag_consider_candidate;
                    if (!bare_bone_search && stop_condition) {
                        flag_consider_candidate = stop_condition->should_consider_candidate(dist, lowerBound);
                    } else {
                        flag_consider_candidate = top_candidates.size() < ef || lowerBound > dist;
                    }

                    if (flag_consider_candidate) {
                        candidate_set.emplace(-dist, candidate_id);
#ifdef USE_SSE
                        _mm_prefetch(level0RecordPtr(candidate_set.top().second) +
                                        offsetLevel0_,  ///////////
                                        _MM_HINT_T0);  ////////////////////////
#endif

                        if (bare_bone_search || 
                            (!isMarkedDeleted(candidate_id) && ((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(candidate_id))))) {
                            top_candidates.emplace(dist, candidate_id);
                            if (!bare_bone_search && stop_condition) {
                                stop_condition->add_point_to_result(getExternalLabel(candidate_id), currObj1, dist);
                            }
                        }

                        bool flag_remove_extra = false;
                        if (!bare_bone_search && stop_condition) {
                            flag_remove_extra = stop_condition->should_remove_extra();
                        } else {
                            flag_remove_extra = top_candidates.size() > ef;
                        }
                        while (flag_remove_extra) {
                            tableint id = top_candidates.top().second;
                            top_candidates.pop();
                            if (!bare_bone_search && stop_condition) {
                                stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id), dist);
                                flag_remove_extra = stop_condition->should_remove_extra();
                            } else {
                                flag_remove_extra = top_candidates.size() > ef;
                            }
                        }

                        if (!top_candidates.empty())
                            lowerBound = top_candidates.top().first;
                    }
                }
            }
        }

        if (borrowed_from_pool) visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }


    void getNeighborsByHeuristic2(
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
        if (top_candidates.size() < M) {
            return;
        }

        std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
        std::vector<std::pair<dist_t, tableint>> return_list;
        while (top_candidates.size() > 0) {
            queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
            top_candidates.pop();
        }

        while (queue_closest.size()) {
            if (return_list.size() >= M)
                break;
            std::pair<dist_t, tableint> curent_pair = queue_closest.top();
            dist_t dist_to_query = -curent_pair.first;
            queue_closest.pop();
            bool good = true;

            for (std::pair<dist_t, tableint> second_pair : return_list) {
                dist_t curdist =
                        fstdistfunc_(getDataByInternalId(second_pair.second),
                                        getDataByInternalId(curent_pair.second),
                                        dist_func_param_);
                if (curdist < dist_to_query) {
                    good = false;
                    break;
                }
            }
            if (good) {
                return_list.push_back(curent_pair);
            }
        }

        for (std::pair<dist_t, tableint> curent_pair : return_list) {
            top_candidates.emplace(-curent_pair.first, curent_pair.second);
        }
    }


    linklistsizeint *get_linklist0(tableint internal_id) const {
        // Phase 2C-0：level-0 邻接表与向量一起复制，走同一套热点解析。
        return (linklistsizeint *) (level0RecordPtr(internal_id) + offsetLevel0_);
    }


    linklistsizeint *get_linklist0(tableint internal_id, char *data_level0_memory_) const {
        return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }


    linklistsizeint *get_linklist(tableint internal_id, int level) const {
        return (linklistsizeint *) (linkLists_[internal_id] + (level - 1) * size_links_per_element_);
    }


    linklistsizeint *get_linklist_at_level(tableint internal_id, int level) const {
        return level == 0 ? get_linklist0(internal_id) : get_linklist(internal_id, level);
    }


    tableint mutuallyConnectNewElement(
        const void *data_point,
        tableint cur_c,
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level,
        bool isUpdate) {
        size_t Mcurmax = level ? maxM_ : maxM0_;
        getNeighborsByHeuristic2(top_candidates, M_);
        if (top_candidates.size() > M_)
            throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

        std::vector<tableint> selectedNeighbors;
        selectedNeighbors.reserve(M_);
        while (top_candidates.size() > 0) {
            selectedNeighbors.push_back(top_candidates.top().second);
            top_candidates.pop();
        }

        tableint next_closest_entry_point = selectedNeighbors.back();

        {
            // lock only during the update
            // because during the addition the lock for cur_c is already acquired
            std::unique_lock <std::mutex> lock(link_list_locks_[cur_c], std::defer_lock);
            if (isUpdate) {
                lock.lock();
            }
            linklistsizeint *ll_cur;
            if (level == 0)
                ll_cur = get_linklist0(cur_c);
            else
                ll_cur = get_linklist(cur_c, level);

            if (*ll_cur && !isUpdate) {
                throw std::runtime_error("The newly inserted element should have blank link list");
            }
            setListCount(ll_cur, selectedNeighbors.size());
            tableint *data = (tableint *) (ll_cur + 1);
            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                if (data[idx] && !isUpdate)
                    throw std::runtime_error("Possible memory corruption");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                data[idx] = selectedNeighbors[idx];
            }
        }

        for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
            std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

            linklistsizeint *ll_other;
            if (level == 0)
                ll_other = get_linklist0(selectedNeighbors[idx]);
            else
                ll_other = get_linklist(selectedNeighbors[idx], level);

            size_t sz_link_list_other = getListCount(ll_other);

            if (sz_link_list_other > Mcurmax)
                throw std::runtime_error("Bad value of sz_link_list_other");
            if (selectedNeighbors[idx] == cur_c)
                throw std::runtime_error("Trying to connect an element to itself");
            if (level > element_levels_[selectedNeighbors[idx]])
                throw std::runtime_error("Trying to make a link on a non-existent level");

            tableint *data = (tableint *) (ll_other + 1);

            bool is_cur_c_present = false;
            if (isUpdate) {
                for (size_t j = 0; j < sz_link_list_other; j++) {
                    if (data[j] == cur_c) {
                        is_cur_c_present = true;
                        break;
                    }
                }
            }

            // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
            if (!is_cur_c_present) {
                if (sz_link_list_other < Mcurmax) {
                    data[sz_link_list_other] = cur_c;
                    setListCount(ll_other, sz_link_list_other + 1);
                } else {
                    // finding the "weakest" element to replace it with the new one
                    dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                dist_func_param_);
                    // Heuristic:
                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                    candidates.emplace(d_max, cur_c);

                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        candidates.emplace(
                                fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                dist_func_param_), data[j]);
                    }

                    getNeighborsByHeuristic2(candidates, Mcurmax);

                    int indx = 0;
                    while (candidates.size() > 0) {
                        data[indx] = candidates.top().second;
                        candidates.pop();
                        indx++;
                    }

                    setListCount(ll_other, indx);
                    // Nearest K:
                    /*int indx = -1;
                    for (int j = 0; j < sz_link_list_other; j++) {
                        dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                        if (d > d_max) {
                            indx = j;
                            d_max = d;
                        }
                    }
                    if (indx >= 0) {
                        data[indx] = cur_c;
                    } */
                }
            }
        }

        return next_closest_entry_point;
    }


    void resizeIndex(size_t new_max_elements) {
        requireNoHotCopies("resizeIndex");
        // Phase 2B v1.2：mmap 区域不能交给 realloc；本实验不 resize。
        // 明确拒绝，避免混用分配器。
        if (data_level0_mapped_bytes_ != 0)
            throw std::runtime_error("resizeIndex 不支持持久 mmap 的 level-0 区域");
        if (new_max_elements < cur_element_count)
            throw std::runtime_error("Cannot resize, max element is less than the current number of elements");

        visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));

        element_levels_.resize(new_max_elements);

        std::vector<std::mutex>(new_max_elements).swap(link_list_locks_);

        // Reallocate base layer
        char * data_level0_memory_new = (char *) realloc(data_level0_memory_, new_max_elements * size_data_per_element_);
        if (data_level0_memory_new == nullptr)
            throw std::runtime_error("Not enough memory: resizeIndex failed to allocate base layer");
        data_level0_memory_ = data_level0_memory_new;

        // Reallocate all other layers
        char ** linkLists_new = (char **) realloc(linkLists_, sizeof(void *) * new_max_elements);
        if (linkLists_new == nullptr)
            throw std::runtime_error("Not enough memory: resizeIndex failed to allocate other layers");
        linkLists_ = linkLists_new;

        max_elements_ = new_max_elements;
    }

    size_t indexFileSize() const {
        size_t size = 0;
        size += sizeof(offsetLevel0_);
        size += sizeof(max_elements_);
        size += sizeof(cur_element_count);
        size += sizeof(size_data_per_element_);
        size += sizeof(label_offset_);
        size += sizeof(offsetData_);
        size += sizeof(maxlevel_);
        size += sizeof(enterpoint_node_);
        size += sizeof(maxM_);

        size += sizeof(maxM0_);
        size += sizeof(M_);
        size += sizeof(mult_);
        size += sizeof(ef_construction_);

        size += cur_element_count * size_data_per_element_;

        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
            size += sizeof(linkListSize);
            size += linkListSize;
        }
        return size;
    }

    void saveIndex(const std::string &location) {
        std::ofstream output(location, std::ios::binary);
        std::streampos position;

        writeBinaryPOD(output, offsetLevel0_);
        writeBinaryPOD(output, max_elements_);
        writeBinaryPOD(output, cur_element_count);
        writeBinaryPOD(output, size_data_per_element_);
        writeBinaryPOD(output, label_offset_);
        writeBinaryPOD(output, offsetData_);
        writeBinaryPOD(output, maxlevel_);
        writeBinaryPOD(output, enterpoint_node_);
        writeBinaryPOD(output, maxM_);

        writeBinaryPOD(output, maxM0_);
        writeBinaryPOD(output, M_);
        writeBinaryPOD(output, mult_);
        writeBinaryPOD(output, ef_construction_);

        output.write(data_level0_memory_, cur_element_count * size_data_per_element_);

        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
            writeBinaryPOD(output, linkListSize);
            if (linkListSize)
                output.write(linkLists_[i], linkListSize);
        }
        output.close();
    }


    void loadIndex(const std::string &location, SpaceInterface<dist_t> *s, size_t max_elements_i = 0) {
        loadIndexImpl(location, s, max_elements_i, level0_policy_);
    }

    // level-0 分配：启用持久策略时用 mmap + mbind（flags=0，不迁页），
    // 否则保持原有 malloc。失败直接抛异常，并在消息里带 errno，不降级。
    static char *alloc_level0(size_t bytes, const Level0PersistentPolicy &p,
                              size_t &mapped_bytes, int &mbind_rc) {
        mapped_bytes = 0;
        mbind_rc = 0;
        if (!p.active()) {
            char *ptr = (char *) malloc(bytes);
            if (ptr == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate level0");
            return ptr;
        }
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0)
            throw std::runtime_error("level-0 mmap: sysconf(_SC_PAGESIZE) 失败");
        const size_t pg = static_cast<size_t>(page);
        const size_t map_bytes = ((bytes + pg - 1) / pg) * pg;
        void *base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED)
            throw std::runtime_error("level-0 mmap 失败, errno=" +
                                     std::to_string(errno));
        unsigned long mask = p.nodemask;
        long rc = syscall(SYS_mbind, base, map_bytes, p.mode, &mask, p.maxnode, 0);
        if (rc != 0) {
            const int e = errno;
            munmap(base, map_bytes);
            mbind_rc = static_cast<int>(rc);
            throw std::runtime_error("level-0 mbind 失败, policy=" + p.desc +
                                     ", errno=" + std::to_string(e));
        }
        mapped_bytes = map_bytes;
        return static_cast<char *>(base);
    }

#ifdef HNSW_SEG_LEVEL0
    // ================================================================
    // 4B C 臂：分段直接寻址加载器。
    //
    // 输入必须是重排后的标准 saveIndex 文件：level-0 记录按新 ID 连续
    // 排列，new_start[p] 处的记录在文件偏移 header + new_start*stride。
    // 每段单独 mmap（页对齐）并 mbind 到 spec.node，再把该段字节从文件
    // 读进映射；所有页由这次读首次触页，因此落点由 VMA 策略决定。
    //
    // 与 loadIndexImpl 的差别只在 level-0 的分配/填充；上层区、label 表、
    // visited 池、删除标记扫描逐行复用原有逻辑。
    // ================================================================
    void loadIndexSegmented(const std::string &location,
                            SpaceInterface<dist_t> *s,
                            std::vector<Level0SegmentSpec> segs,
                            bool interleave_pages = false) {
        std::ifstream input(location, std::ios::binary);
        if (!input.is_open())
            throw std::runtime_error("Cannot open file");

        clear();
        input.seekg(0, input.end);
        const std::streampos total_filesize = input.tellg();
        input.seekg(0, input.beg);

        readBinaryPOD(input, offsetLevel0_);
        readBinaryPOD(input, max_elements_);
        readBinaryPOD(input, cur_element_count);
        readBinaryPOD(input, size_data_per_element_);
        readBinaryPOD(input, label_offset_);
        readBinaryPOD(input, offsetData_);
        readBinaryPOD(input, maxlevel_);
        readBinaryPOD(input, enterpoint_node_);
        readBinaryPOD(input, maxM_);
        readBinaryPOD(input, maxM0_);
        readBinaryPOD(input, M_);
        readBinaryPOD(input, mult_);
        readBinaryPOD(input, ef_construction_);

        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();

        const std::streamoff level0_pos =
            static_cast<std::streamoff>(input.tellg());
        const size_t stride = size_data_per_element_;
        const size_t n = cur_element_count;
        if (stride == 0 || n == 0)
            throw std::runtime_error("segmented load: 空索引/stride=0");

        // 段账本必须恰好覆盖 [0, n)，且按新 ID 升序首尾相接。
        size_t expect_start = 0;
        for (size_t p = 0; p < segs.size(); ++p) {
            if (segs[p].new_start != expect_start)
                throw std::runtime_error(
                    "segmented load: 分区 " + std::to_string(p) +
                    " new_start=" + std::to_string(segs[p].new_start) +
                    " 期望 " + std::to_string(expect_start));
            if (segs[p].node < 0 || segs[p].node >= 64)
                throw std::runtime_error("segmented load: 分区 " +
                                         std::to_string(p) + " node 越界");
            expect_start += segs[p].count;
        }
        if (expect_start != n)
            throw std::runtime_error(
                "segmented load: 段计数合计 " + std::to_string(expect_start) +
                " != cur " + std::to_string(n));

        // 原 loader 的结构检查：逐元素跳过上层 list，最后必须正好到文件尾。
        input.seekg(level0_pos + static_cast<std::streamoff>(n * stride));
        for (size_t i = 0; i < n; i++) {
            if (input.tellg() < 0 || input.tellg() >= total_filesize)
                throw std::runtime_error("Index seems to be corrupted or unsupported");
            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize != 0)
                input.seekg(linkListSize, input.cur);
        }
        if (input.tellg() != total_filesize)
            throw std::runtime_error("Index seems to be corrupted or unsupported");

        const long page_l = sysconf(_SC_PAGESIZE);
        if (page_l <= 0)
            throw std::runtime_error("segmented load: sysconf(_SC_PAGESIZE) 失败");
        const size_t page = static_cast<size_t>(page_l);

        const auto t0 = std::chrono::steady_clock::now();
        size_t total_map = 0;
        try {
            for (size_t p = 0; p < segs.size(); ++p) {
                Level0SegmentSpec &sp = segs[p];
                if (sp.count == 0) {
                    sp.base = nullptr;
                    sp.mapped_bytes = 0;
                    sp.mbind_rc = 0;
                    continue;
                }
                const size_t data_bytes = sp.count * stride;
                const size_t map_bytes =
                    ((data_bytes + page - 1) / page) * page;
                if (sp.mapped_bytes != 0 && sp.mapped_bytes != map_bytes)
                    throw std::runtime_error(
                        "segmented load: 分区 " + std::to_string(p) +
                        " mapped_bytes=" + std::to_string(sp.mapped_bytes) +
                        " 与账本 " + std::to_string(map_bytes) + " 不符");
                sp.mapped_bytes = map_bytes;

                void *base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (base == MAP_FAILED)
                    throw std::runtime_error("segmented load: 分区 " +
                                             std::to_string(p) + " mmap 失败, errno=" +
                                             std::to_string(errno));
                if (reinterpret_cast<uintptr_t>(base) % page != 0) {
                    munmap(base, map_bytes);
                    throw std::runtime_error("segmented load: 分区 " +
                                             std::to_string(p) + " 起点非页对齐");
                }
                unsigned long mask = 1UL << sp.node;
                int bind_mode = MPOL_BIND;
                // maxnode 必须覆盖整条 unsigned long：实测 maxnode=4 时内核
                // 只看到 node 0-2（numa_maps 显示 interleave:0-2，node 3
                // 一页都没有），掩码 0xF 必须配 maxnode=64 才得到 0-3。
                unsigned long maxnode = sizeof(mask) * 8;
                if (interleave_pages) {
                    // 归因对照：虚拟布局仍按 seglayout 分段，但每段页在
                    // node 0..3 间轮转交织（与 B/E 的四路交错同策略）。
                    mask = 0xFUL;
                    bind_mode = MPOL_INTERLEAVE;
                }
                long rc = syscall(SYS_mbind, base, map_bytes, bind_mode,
                                  &mask, maxnode, 0);
                sp.mbind_rc = static_cast<int>(rc);
                if (rc != 0) {
                    const int e = errno;
                    munmap(base, map_bytes);
                    throw std::runtime_error(
                        "segmented load: 分区 " + std::to_string(p) +
                        " mbind(" +
                        (interleave_pages ? std::string("interleave:0-3")
                                          : "node=" + std::to_string(sp.node)) +
                        ") 失败, errno=" + std::to_string(e));
                }
                input.clear();
                input.seekg(level0_pos +
                            static_cast<std::streamoff>(sp.new_start * stride));
                input.read(static_cast<char *>(base),
                           static_cast<std::streamsize>(data_bytes));
                if (!input)
                    throw std::runtime_error(
                        "segmented load: 分区 " + std::to_string(p) +
                        " level-0 读取失败（文件被截断或 I/O 错误）");
                sp.base = static_cast<char *>(base);
                total_map += map_bytes;
            }

            // 从这里开始 level0RecordPtr 走分段分支；label 表读取依赖它。
            segments_ = segs;
            seg_enabled_ = true;
            seg_bind_interleaved_ = interleave_pages;
            data_level0_memory_ = nullptr;
            for (const Level0SegmentSpec &sp : segments_) {
                if (sp.base != nullptr) { data_level0_memory_ = sp.base; break; }
            }
            data_level0_mapped_bytes_ = total_map;
            data_level0_mbind_rc_ = 0;
            data_level0_policy_desc_ =
                interleave_pages ? "segments-interleave" : "segments-bind";

            size_links_per_element_ = maxM_ * sizeof(tableint) +
                                      sizeof(linklistsizeint);
            size_links_level0_ = maxM0_ * sizeof(tableint) +
                                 sizeof(linklistsizeint);
            std::vector<std::mutex>(max_elements_).swap(link_list_locks_);
            std::vector<std::mutex>(MAX_LABEL_OPERATION_LOCKS).swap(label_op_locks_);
            visited_list_pool_.reset(new VisitedListPool(1, max_elements_));

            linkLists_ = (char **) malloc(sizeof(void *) * max_elements_);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklists");
            element_levels_ = std::vector<int>(max_elements_);
            revSize_ = 1.0 / mult_;
            ef_ = 10;

            // 上层区紧接在 level-0 之后，仍按新 ID 连续存放。
            input.clear();
            input.seekg(level0_pos + static_cast<std::streamoff>(n * stride));
            for (size_t i = 0; i < n; i++) {
                label_lookup_[getExternalLabel(i)] = i;
                unsigned int linkListSize;
                readBinaryPOD(input, linkListSize);
                if (linkListSize == 0) {
                    element_levels_[i] = 0;
                    linkLists_[i] = nullptr;
                } else {
                    element_levels_[i] = linkListSize / size_links_per_element_;
                    linkLists_[i] = (char *) malloc(linkListSize);
                    if (linkLists_[i] == nullptr)
                        throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklist");
                    input.read(linkLists_[i], linkListSize);
                }
            }
            for (size_t i = 0; i < n; i++) {
                if (isMarkedDeleted(i)) {
                    num_deleted_ += 1;
                    if (allow_replace_deleted_) deleted_elements.insert(i);
                }
            }
            input.close();
        } catch (...) {
            release_level0_storage();
            throw;
        }
        seg_load_seconds_ =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
    }

    // 只读 /proc：返回覆盖 addr 的 VMA 起址对应的 numa_maps 行。策略名之外的
    // 独立页归属证据（N0..N3 页数）。hnswlib 不依赖 bench 层，故自带解析。
    static std::string vmaNumaMapsLine(const void *addr) {
        if (addr == nullptr) return std::string();
        const unsigned long long a =
            reinterpret_cast<unsigned long long>(addr);
        unsigned long long vstart = 0, vend = 0;
        {
            std::ifstream maps("/proc/self/maps");
            std::string line;
            while (std::getline(maps, line)) {
                unsigned long long s = 0, e = 0;
                if (std::sscanf(line.c_str(), "%llx-%llx", &s, &e) != 2)
                    continue;
                if (a >= s && a < e) { vstart = s; vend = e; break; }
            }
        }
        if (vend == 0) return std::string();
        std::ifstream nm("/proc/self/numa_maps");
        std::string line;
        while (std::getline(nm, line)) {
            unsigned long long s = 0;
            if (std::sscanf(line.c_str(), "%llx", &s) == 1 && s == vstart)
                return line;
        }
        return std::string();
    }

    // 页归属的独立证据：只用 move_pages(nodes=nullptr) 的返回值，不迁移页。
    //  - node 模式（C/D）：每段全部页，要求全在目标 node；
    //  - interleave 模式（Bseg/Eseg）：每 101 页取 1 页（≈1%，与四路周期互质），
    //    记录四路直方图。mbind 策略名不作证据。
    bool dumpSegmentedEvidence(const std::string &path, std::string &err) const {
        std::ofstream out(path);
        if (!out) { err = "无法写入 " + path; return false; }
        const long page_l = sysconf(_SC_PAGESIZE);
        const size_t page = page_l > 0 ? static_cast<size_t>(page_l) : 4096;
        const bool interleaved = seg_bind_interleaved_;
        const size_t step = interleaved ? 101 : 1;
        size_t rss_kb = 0;
        {
            std::ifstream statm("/proc/self/statm");
            size_t total = 0, resident = 0;
            if (statm >> total >> resident)
                rss_kb = resident * page / 1024;
        }
        long sample_hist[8] = {0};
        long sample_failed = 0;
        size_t sampled_total = 0;
        std::string seg_json;
        seg_json.reserve(4096);
        for (size_t p = 0; p < segments_.size(); ++p) {
            const Level0SegmentSpec &sp = segments_[p];
            const size_t npages = sp.mapped_bytes / page;
            const size_t nsample =
                interleaved ? ((npages + step - 1) / step) : npages;
            long hist[8] = {0};
            long probed = 0, failed = 0;
            if (sp.base != nullptr && nsample != 0) {
                const size_t chunk = 262144;
                std::vector<void *> addrs;
                std::vector<int> status;
                for (size_t off = 0; off < nsample; off += chunk) {
                    const size_t m = std::min(chunk, nsample - off);
                    addrs.resize(m);
                    for (size_t k = 0; k < m; ++k)
                        addrs[k] = sp.base + (off + k) * step * page;
                    status.assign(m, -9999);
                    const long rc = syscall(SYS_move_pages, 0,
                                            static_cast<unsigned long>(m),
                                            addrs.data(), nullptr,
                                            status.data(), 0);
                    if (rc < 0) {
                        failed += static_cast<long>(m);
                        continue;
                    }
                    for (size_t k = 0; k < m; ++k) {
                        const int nd = status[k];
                        if (nd >= 0 && nd < 8) { ++hist[nd]; ++probed; }
                        else ++failed;
                    }
                }
            }
            for (int k = 0; k < 8; ++k) sample_hist[k] += hist[k];
            sample_failed += failed;
            sampled_total += static_cast<size_t>(probed);
            long lo = -1, hi = -1;
            for (int k = 0; k < 4; ++k) {
                if (hist[k] <= 0) continue;
                if (lo < 0 || hist[k] < lo) lo = hist[k];
                if (hi < 0 || hist[k] > hi) hi = hist[k];
            }
            bool four_way = false;
            if (interleaved && lo > 0) {
                const double mean = (hist[0] + hist[1] + hist[2] + hist[3]) / 4.0;
                four_way = (static_cast<double>(hi - lo) <= 0.10 * mean);
            }
            char buf[1024];
            std::snprintf(
                buf, sizeof(buf),
                "    {\"p\": %zu, \"new_start\": %zu, \"count\": %zu"
                ", \"node\": %d, \"base\": %llu, \"data_bytes\": %zu"
                ", \"segment_map_bytes\": %zu, \"pages\": %zu"
                ", \"base_page_aligned\": %s, \"map_page_aligned\": %s"
                ", \"mbind_rc\": %d, \"pages_probed\": %ld"
                ", \"probe_failed\": %ld, \"page_node_hist\": [%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld]"
                ", \"four_way_sample\": %s",
                p, sp.new_start, sp.count, sp.node,
                static_cast<unsigned long long>(
                    reinterpret_cast<uintptr_t>(sp.base)),
                sp.count * size_data_per_element_, sp.mapped_bytes, npages,
                (reinterpret_cast<uintptr_t>(sp.base) % page == 0) ? "true" : "false",
                (sp.mapped_bytes % page == 0) ? "true" : "false", sp.mbind_rc,
                probed, failed,
                hist[0], hist[1], hist[2], hist[3],
                hist[4], hist[5], hist[6], hist[7],
                four_way ? "true" : "false");
            seg_json += buf;
            std::string nm_esc;
            for (char c : vmaNumaMapsLine(sp.base)) {
                if (c == '"' || c == '\\') nm_esc += '\\';
                nm_esc += c;
            }
            seg_json += ", \"numa_maps\": \"" + nm_esc + "\"";
            const bool on_target =
                (failed == 0 && probed == static_cast<long>(npages) &&
                 hist[sp.node] == static_cast<long>(npages));
            // interleave 模式只抽样，不宣称“全部页在目标 node”，字段写 null，
            // 以免把抽样证据误读成全量普查。
            seg_json += ", \"all_pages_on_target\": ";
            seg_json += interleaved ? "null" : (on_target ? "true" : "false");
            seg_json += "}";
            if (p + 1 < segments_.size()) seg_json += ",";
            seg_json += "\n";
        }
        out << "{\n";
        out << "  \"seg_enabled\": " << (seg_enabled_ ? "true" : "false") << ",\n";
        out << "  \"bind_mode\": \"" << (interleaved ? "interleave" : "node")
            << "\",\n";
        out << "  \"n\": " << cur_element_count.load() << ",\n";
        out << "  \"stride\": " << size_data_per_element_ << ",\n";
        out << "  \"page_bytes\": " << page << ",\n";
        out << "  \"sample_stride_pages\": " << (interleaved ? step : 0) << ",\n";
        out << "  \"sampled_pages\": " << sampled_total << ",\n";
        out << "  \"sample_per_node\": [" << sample_hist[0] << ", "
            << sample_hist[1] << ", " << sample_hist[2] << ", "
            << sample_hist[3] << "],\n";
        out << "  \"sample_failed\": " << sample_failed << ",\n";
        if (interleaved) {
            long lo = -1, hi = -1;
            for (int k = 0; k < 4; ++k) {
                if (sample_hist[k] <= 0) continue;
                if (lo < 0 || sample_hist[k] < lo) lo = sample_hist[k];
                if (hi < 0 || sample_hist[k] > hi) hi = sample_hist[k];
            }
            const double mean = (sample_hist[0] + sample_hist[1] +
                                 sample_hist[2] + sample_hist[3]) / 4.0;
            const bool four_way = (lo > 0 && mean > 0 &&
                                   static_cast<double>(hi - lo) <= 0.10 * mean);
            out << "  \"four_way_sample\": " << (four_way ? "true" : "false")
                << ",\n";
        }
        out << "  \"load_seconds\": " << seg_load_seconds_ << ",\n";
        out << "  \"rss_kb_at_evidence\": " << rss_kb << ",\n";
        out << "  \"segments\": [\n" << seg_json << "  ]\n}\n";
        return static_cast<bool>(out);
    }
#endif

    void loadIndexImpl(const std::string &location, SpaceInterface<dist_t> *s,
                       size_t max_elements_i, const Level0PersistentPolicy &level0_policy) {
        std::ifstream input(location, std::ios::binary);

        if (!input.is_open())
            throw std::runtime_error("Cannot open file");

        clear();
        // get file size:
        input.seekg(0, input.end);
        std::streampos total_filesize = input.tellg();
        input.seekg(0, input.beg);

        readBinaryPOD(input, offsetLevel0_);
        readBinaryPOD(input, max_elements_);
        readBinaryPOD(input, cur_element_count);

        size_t max_elements = max_elements_i;
        if (max_elements < cur_element_count)
            max_elements = max_elements_;
        max_elements_ = max_elements;
        readBinaryPOD(input, size_data_per_element_);
        readBinaryPOD(input, label_offset_);
        readBinaryPOD(input, offsetData_);
        readBinaryPOD(input, maxlevel_);
        readBinaryPOD(input, enterpoint_node_);

        readBinaryPOD(input, maxM_);
        readBinaryPOD(input, maxM0_);
        readBinaryPOD(input, M_);
        readBinaryPOD(input, mult_);
        readBinaryPOD(input, ef_construction_);

        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();

        auto pos = input.tellg();

        /// Optional - check if index is ok:
        input.seekg(cur_element_count * size_data_per_element_, input.cur);
        for (size_t i = 0; i < cur_element_count; i++) {
            if (input.tellg() < 0 || input.tellg() >= total_filesize) {
                throw std::runtime_error("Index seems to be corrupted or unsupported");
            }

            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize != 0) {
                input.seekg(linkListSize, input.cur);
            }
        }

        // throw exception if it either corrupted or old index
        if (input.tellg() != total_filesize)
            throw std::runtime_error("Index seems to be corrupted or unsupported");

        input.clear();
        /// Optional check end

        input.seekg(pos, input.beg);

        data_level0_memory_ = alloc_level0(max_elements * size_data_per_element_,
                                           level0_policy,
                                           data_level0_mapped_bytes_,
                                           data_level0_mbind_rc_);
        data_level0_policy_desc_ = level0_policy.desc;

        // 异常路径：构造未完成时析构函数不会运行，这里显式归还 level-0 映射。
        // 其余小对象沿用原实现的清理范围，不扩大改动。
        try {
            input.read(data_level0_memory_, cur_element_count * size_data_per_element_);
            if (!input)
                throw std::runtime_error("level-0 读取失败（文件被截断或 I/O 错误）");

            size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);

            size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
            std::vector<std::mutex>(max_elements).swap(link_list_locks_);
            std::vector<std::mutex>(MAX_LABEL_OPERATION_LOCKS).swap(label_op_locks_);

            visited_list_pool_.reset(new VisitedListPool(1, max_elements));

            linkLists_ = (char **) malloc(sizeof(void *) * max_elements);
            if (linkLists_ == nullptr)
                throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklists");
            element_levels_ = std::vector<int>(max_elements);
            revSize_ = 1.0 / mult_;
            ef_ = 10;
            for (size_t i = 0; i < cur_element_count; i++) {
                label_lookup_[getExternalLabel(i)] = i;
                unsigned int linkListSize;
                readBinaryPOD(input, linkListSize);
                if (linkListSize == 0) {
                    element_levels_[i] = 0;
                    linkLists_[i] = nullptr;
                } else {
                    element_levels_[i] = linkListSize / size_links_per_element_;
                    linkLists_[i] = (char *) malloc(linkListSize);
                    if (linkLists_[i] == nullptr)
                        throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklist");
                    input.read(linkLists_[i], linkListSize);
                }
            }

            for (size_t i = 0; i < cur_element_count; i++) {
                if (isMarkedDeleted(i)) {
                    num_deleted_ += 1;
                    if (allow_replace_deleted_) deleted_elements.insert(i);
                }
            }

            input.close();
        } catch (...) {
            release_level0_storage();
            throw;
        }

        return;
    }


    template<typename data_t>
    std::vector<data_t> getDataByLabel(labeltype label) const {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));
        
        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        char* data_ptrv = getDataByInternalId(internalId);
        size_t dim = *((size_t *) dist_func_param_);
        std::vector<data_t> data;
        data_t* data_ptr = (data_t*) data_ptrv;
        for (size_t i = 0; i < dim; i++) {
            data.push_back(*data_ptr);
            data_ptr += 1;
        }
        return data;
    }


    /*
    * Marks an element with the given label deleted, does NOT really change the current graph.
    */
    void markDelete(labeltype label) {
        requireNoHotCopies("markDelete");
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        markDeletedInternal(internalId);
    }


    /*
    * Uses the last 16 bits of the memory for the linked list size to store the mark,
    * whereas maxM0_ has to be limited to the lower 16 bits, however, still large enough in almost all cases.
    */
    void markDeletedInternal(tableint internalId) {
        requireNoHotCopies("markDeletedInternal");
        assert(internalId < cur_element_count);
        if (!isMarkedDeleted(internalId)) {
            unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId))+2;
            *ll_cur |= DELETE_MARK;
            num_deleted_ += 1;
            if (allow_replace_deleted_) {
                std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
                deleted_elements.insert(internalId);
            }
        } else {
            throw std::runtime_error("The requested to delete element is already deleted");
        }
    }


    /*
    * Removes the deleted mark of the node, does NOT really change the current graph.
    * 
    * Note: the method is not safe to use when replacement of deleted elements is enabled,
    *  because elements marked as deleted can be completely removed by addPoint
    */
    void unmarkDelete(labeltype label) {
        requireNoHotCopies("unmarkDelete");
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        unmarkDeletedInternal(internalId);
    }



    /*
    * Remove the deleted mark of the node.
    */
    void unmarkDeletedInternal(tableint internalId) {
        requireNoHotCopies("unmarkDeletedInternal");
        assert(internalId < cur_element_count);
        if (isMarkedDeleted(internalId)) {
            unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
            *ll_cur &= ~DELETE_MARK;
            num_deleted_ -= 1;
            if (allow_replace_deleted_) {
                std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
                deleted_elements.erase(internalId);
            }
        } else {
            throw std::runtime_error("The requested to undelete element is not deleted");
        }
    }


    /*
    * Checks the first 16 bits of the memory to see if the element is marked deleted.
    */
    bool isMarkedDeleted(tableint internalId) const {
        unsigned char *ll_cur = ((unsigned char*)get_linklist0(internalId)) + 2;
        return *ll_cur & DELETE_MARK;
    }


    unsigned short int getListCount(linklistsizeint * ptr) const {
        return *((unsigned short int *)ptr);
    }


    void setListCount(linklistsizeint * ptr, unsigned short int size) const {
        *((unsigned short int*)(ptr))=*((unsigned short int *)&size);
    }


    /*
    * Adds point. Updates the point if it is already in the index.
    * If replacement of deleted elements is enabled: replaces previously deleted point if any, updating it with new point
    */
    void addPoint(const void *data_point, labeltype label, bool replace_deleted = false) {
        requireNoHotCopies("addPoint");
        if ((allow_replace_deleted_ == false) && (replace_deleted == true)) {
            throw std::runtime_error("Replacement of deleted elements is disabled in constructor");
        }

        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));
        if (!replace_deleted) {
            addPoint(data_point, label, -1);
            return;
        }
        // check if there is vacant place
        tableint internal_id_replaced;
        std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
        bool is_vacant_place = !deleted_elements.empty();
        if (is_vacant_place) {
            internal_id_replaced = *deleted_elements.begin();
            deleted_elements.erase(internal_id_replaced);
        }
        lock_deleted_elements.unlock();

        // if there is no vacant place then add or update point
        // else add point to vacant place
        if (!is_vacant_place) {
            addPoint(data_point, label, -1);
        } else {
            // we assume that there are no concurrent operations on deleted element
            labeltype label_replaced = getExternalLabel(internal_id_replaced);
            setExternalLabel(internal_id_replaced, label);

            std::unique_lock <std::mutex> lock_table(label_lookup_lock);
            label_lookup_.erase(label_replaced);
            label_lookup_[label] = internal_id_replaced;
            lock_table.unlock();

            unmarkDeletedInternal(internal_id_replaced);
            updatePoint(data_point, internal_id_replaced, 1.0);
        }
    }


    void updatePoint(const void *dataPoint, tableint internalId, float updateNeighborProbability) {
        requireNoHotCopies("updatePoint");
        // update the feature vector associated with existing point with new vector
        memcpy(getDataByInternalId(internalId), dataPoint, data_size_);

        int maxLevelCopy = maxlevel_;
        tableint entryPointCopy = enterpoint_node_;
        // If point to be updated is entry point and graph just contains single element then just return.
        if (entryPointCopy == internalId && cur_element_count == 1)
            return;

        int elemLevel = element_levels_[internalId];
        std::uniform_real_distribution<float> distribution(0.0, 1.0);
        for (int layer = 0; layer <= elemLevel; layer++) {
            std::unordered_set<tableint> sCand;
            std::unordered_set<tableint> sNeigh;
            std::vector<tableint> listOneHop = getConnectionsWithLock(internalId, layer);
            if (listOneHop.size() == 0)
                continue;

            sCand.insert(internalId);

            for (auto&& elOneHop : listOneHop) {
                sCand.insert(elOneHop);

                if (distribution(update_probability_generator_) > updateNeighborProbability)
                    continue;

                sNeigh.insert(elOneHop);

                std::vector<tableint> listTwoHop = getConnectionsWithLock(elOneHop, layer);
                for (auto&& elTwoHop : listTwoHop) {
                    sCand.insert(elTwoHop);
                }
            }

            for (auto&& neigh : sNeigh) {
                // if (neigh == internalId)
                //     continue;

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                size_t size = sCand.find(neigh) == sCand.end() ? sCand.size() : sCand.size() - 1;  // sCand guaranteed to have size >= 1
                size_t elementsToKeep = std::min(ef_construction_, size);
                for (auto&& cand : sCand) {
                    if (cand == neigh)
                        continue;

                    dist_t distance = fstdistfunc_(getDataByInternalId(neigh), getDataByInternalId(cand), dist_func_param_);
                    if (candidates.size() < elementsToKeep) {
                        candidates.emplace(distance, cand);
                    } else {
                        if (distance < candidates.top().first) {
                            candidates.pop();
                            candidates.emplace(distance, cand);
                        }
                    }
                }

                // Retrieve neighbours using heuristic and set connections.
                getNeighborsByHeuristic2(candidates, layer == 0 ? maxM0_ : maxM_);

                {
                    std::unique_lock <std::mutex> lock(link_list_locks_[neigh]);
                    linklistsizeint *ll_cur;
                    ll_cur = get_linklist_at_level(neigh, layer);
                    size_t candSize = candidates.size();
                    setListCount(ll_cur, candSize);
                    tableint *data = (tableint *) (ll_cur + 1);
                    for (size_t idx = 0; idx < candSize; idx++) {
                        data[idx] = candidates.top().second;
                        candidates.pop();
                    }
                }
            }
        }

        repairConnectionsForUpdate(dataPoint, entryPointCopy, internalId, elemLevel, maxLevelCopy);
    }


    void repairConnectionsForUpdate(
        const void *dataPoint,
        tableint entryPointInternalId,
        tableint dataPointInternalId,
        int dataPointLevel,
        int maxLevel) {
        tableint currObj = entryPointInternalId;
        if (dataPointLevel < maxLevel) {
            dist_t curdist = fstdistfunc_(dataPoint, getDataByInternalId(currObj), dist_func_param_);
            for (int level = maxLevel; level > dataPointLevel; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    unsigned int *data;
                    std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                    data = get_linklist_at_level(currObj, level);
                    int size = getListCount(data);
                    tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
                    _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
#endif
                    for (int i = 0; i < size; i++) {
#ifdef USE_SSE
                        _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
#endif
                        tableint cand = datal[i];
                        dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand), dist_func_param_);
                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        if (dataPointLevel > maxLevel)
            throw std::runtime_error("Level of item to be updated cannot be bigger than max level");

        for (int level = dataPointLevel; level >= 0; level--) {
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> topCandidates = searchBaseLayer(
                    currObj, dataPoint, level);

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> filteredTopCandidates;
            while (topCandidates.size() > 0) {
                if (topCandidates.top().second != dataPointInternalId)
                    filteredTopCandidates.push(topCandidates.top());

                topCandidates.pop();
            }

            // Since element_levels_ is being used to get `dataPointLevel`, there could be cases where `topCandidates` could just contains entry point itself.
            // To prevent self loops, the `topCandidates` is filtered and thus can be empty.
            if (filteredTopCandidates.size() > 0) {
                bool epDeleted = isMarkedDeleted(entryPointInternalId);
                if (epDeleted) {
                    filteredTopCandidates.emplace(fstdistfunc_(dataPoint, getDataByInternalId(entryPointInternalId), dist_func_param_), entryPointInternalId);
                    if (filteredTopCandidates.size() > ef_construction_)
                        filteredTopCandidates.pop();
                }

                currObj = mutuallyConnectNewElement(dataPoint, dataPointInternalId, filteredTopCandidates, level, true);
            }
        }
    }


    std::vector<tableint> getConnectionsWithLock(tableint internalId, int level) {
        std::unique_lock <std::mutex> lock(link_list_locks_[internalId]);
        unsigned int *data = get_linklist_at_level(internalId, level);
        int size = getListCount(data);
        std::vector<tableint> result(size);
        tableint *ll = (tableint *) (data + 1);
        memcpy(result.data(), ll, size * sizeof(tableint));
        return result;
    }


    tableint addPoint(const void *data_point, labeltype label, int level) {
        tableint cur_c = 0;
        {
            // Checking if the element with the same label already exists
            // if so, updating it *instead* of creating a new element.
            std::unique_lock <std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search != label_lookup_.end()) {
                tableint existingInternalId = search->second;
                if (allow_replace_deleted_) {
                    if (isMarkedDeleted(existingInternalId)) {
                        throw std::runtime_error("Can't use addPoint to update deleted elements if replacement of deleted elements is enabled.");
                    }
                }
                lock_table.unlock();

                if (isMarkedDeleted(existingInternalId)) {
                    unmarkDeletedInternal(existingInternalId);
                }
                updatePoint(data_point, existingInternalId, 1.0);

                return existingInternalId;
            }

            if (cur_element_count >= max_elements_) {
                throw std::runtime_error("The number of elements exceeds the specified limit");
            }

            cur_c = cur_element_count;
            cur_element_count++;
            label_lookup_[label] = cur_c;
        }

        std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
        int curlevel = getRandomLevel(mult_);
        if (level > 0)
            curlevel = level;

        element_levels_[cur_c] = curlevel;

        std::unique_lock <std::mutex> templock(global);
        int maxlevelcopy = maxlevel_;
        if (curlevel <= maxlevelcopy)
            templock.unlock();
        tableint currObj = enterpoint_node_;
        tableint enterpoint_copy = enterpoint_node_;

        memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

        // Initialisation of the data and label
        memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
        memcpy(getDataByInternalId(cur_c), data_point, data_size_);

        if (curlevel) {
            linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[cur_c] == nullptr)
                throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
            memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
        }

        if ((signed)currObj != -1) {
            if (curlevel < maxlevelcopy) {
                dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxlevelcopy; level > curlevel; level--) {
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        unsigned int *data;
                        std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                        data = get_linklist(currObj, level);
                        int size = getListCount(data);

                        tableint *datal = (tableint *) (data + 1);
                        for (int i = 0; i < size; i++) {
                            tableint cand = datal[i];
                            if (cand < 0 || cand > max_elements_)
                                throw std::runtime_error("cand error");
                            dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            bool epDeleted = isMarkedDeleted(enterpoint_copy);
            for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                if (level > maxlevelcopy || level < 0)  // possible?
                    throw std::runtime_error("Level error");

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                        currObj, data_point, level);
                if (epDeleted) {
                    top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();
                }
                currObj = mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
            }
        } else {
            // Do nothing for the first element
            enterpoint_node_ = 0;
            maxlevel_ = curlevel;
        }

        // Releasing lock for the maximum level
        if (curlevel > maxlevelcopy) {
            enterpoint_node_ = cur_c;
            maxlevel_ = curlevel;
        }
        return cur_c;
    }


    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnn(const void *query_data, size_t k, BaseFilterFunctor* isIdAllowed = nullptr) const {
        return searchKnnImpl(query_data, k, isIdAllowed, nullptr);
    }

    // Phase 2A：与 searchKnn 完全相同的搜索路径（上层贪心 + 底层展开、预取、
    // ef、metrics 开关），唯一区别是底层 visited 数组由调用方提供，
    // **不经过** visited_list_pool_ 的借还锁。vl 必须归当前线程独占。
    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnnWithVisited(const void *query_data, size_t k, VisitedList* vl,
                         BaseFilterFunctor* isIdAllowed = nullptr) const {
        return searchKnnImpl(query_data, k, isIdAllowed, vl);
    }

    // ================================================================
    // 5B：把 searchKnnImpl 精确拆成「上层贪心下降」与「第 0 层从入口遍历 +
    // 结果转换」两段。两段各自与 searchKnnImpl 原来的前后半段逐字相同；
    // searchKnnImpl 改为依次调用它们，因此原整条路径的行为不变。
    //
    // 切点：上层贪心已经结束（入口 v 与 curdist 已确定），第 0 层工作区
    // （visited、top_candidates、candidate_set）尚未开始使用。原路径在
    // searchBaseLayerST 内部对 v **重新计算**一次距离作为 lowerBound，
    // 上层得到的 curdist 并未被复用；因此续搜只需要 (query 指针, v)。
    // ================================================================

    // 上层贪心下降。out_dist 可为空；值只用于诊断，不参与第 0 层。
    tableint searchUpperGreedy(const void *query_data, dist_t *out_dist) const {
        tableint currObj = enterpoint_node_;
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

        for (int level = maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                data = (unsigned int *) get_linklist(currObj, level);
                int size = getListCount(data);
                if (metrics_enabled_) {
                    metric_hops++;
                    metric_distance_computations+=size;
                }
                HNSW_TRACE_VISIT(currObj);   // 补丁：上层贪心游走访问的节点
                HNSW_TRACE_UPPER(currObj, size);   // 采集实验：上层贪心的访问顺序

                tableint *datal = (tableint *) (data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand < 0 || cand > max_elements_)
                        throw std::runtime_error("cand error");
                    HNSW_TRACE_UPPER_NB(cand);   // 采集实验：上层要读的邻居向量
                    dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }
        if (out_dist != nullptr) *out_dist = curdist;
        return currObj;
    }

    // 从第 0 层入口开始遍历并转换结果。external_vl 归调用线程独占。
    std::priority_queue<std::pair<dist_t, labeltype >>
    searchLevel0FromEntry(tableint entry, const void *query_data, size_t k,
                          BaseFilterFunctor* isIdAllowed,
                          VisitedList* external_vl) const {
        std::priority_queue<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        bool bare_bone_search = !num_deleted_ && !isIdAllowed;
        if (bare_bone_search) {
            top_candidates = searchBaseLayerST<true>(
                    entry, query_data, std::max(ef_, k), isIdAllowed, nullptr, external_vl);
        } else {
            top_candidates = searchBaseLayerST<false>(
                    entry, query_data, std::max(ef_, k), isIdAllowed, nullptr, external_vl);
        }

        while (top_candidates.size() > k) {
            top_candidates.pop();
        }
        while (top_candidates.size() > 0) {
            std::pair<dist_t, tableint> rez = top_candidates.top();
            result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
            top_candidates.pop();
        }
        return result;
    }

    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnnImpl(const void *query_data, size_t k, BaseFilterFunctor* isIdAllowed,
                  VisitedList* external_vl) const {
        if (cur_element_count == 0)
            return std::priority_queue<std::pair<dist_t, labeltype >>();
        const tableint entry = searchUpperGreedy(query_data, nullptr);
        return searchLevel0FromEntry(entry, query_data, k, isIdAllowed, external_vl);
    }

    // G0：同一线程内显式执行两段（与 searchKnnImpl 等价，便于 G1/G2 共享）。
    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnnSplit(const void *query_data, size_t k, VisitedList* external_vl,
                   tableint *entry_out = nullptr,
                   dist_t *entry_dist_out = nullptr) const {
        if (cur_element_count == 0)
            return std::priority_queue<std::pair<dist_t, labeltype >>();
        dist_t d = 0;
        const tableint entry = searchUpperGreedy(query_data, &d);
        if (entry_out != nullptr) *entry_out = entry;
        if (entry_dist_out != nullptr) *entry_dist_out = d;
        return searchLevel0FromEntry(entry, query_data, k, nullptr, external_vl);
    }


    std::vector<std::pair<dist_t, labeltype >>
    searchStopConditionClosest(
        const void *query_data,
        BaseSearchStopCondition<dist_t>& stop_condition,
        BaseFilterFunctor* isIdAllowed = nullptr) const {
        std::vector<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        tableint currObj = enterpoint_node_;
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

        for (int level = maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                data = (unsigned int *) get_linklist(currObj, level);
                int size = getListCount(data);
                if (metrics_enabled_) {
                    metric_hops++;
                    metric_distance_computations+=size;
                }
                HNSW_TRACE_VISIT(currObj);   // 补丁：上层贪心游走访问的节点
                HNSW_TRACE_UPPER(currObj, size);   // 采集实验：上层贪心的访问顺序

                tableint *datal = (tableint *) (data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand < 0 || cand > max_elements_)
                        throw std::runtime_error("cand error");
                    HNSW_TRACE_UPPER_NB(cand);   // 采集实验：上层要读的邻居向量
                    dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        top_candidates = searchBaseLayerST<false>(currObj, query_data, 0, isIdAllowed, &stop_condition);

        size_t sz = top_candidates.size();
        result.resize(sz);
        while (!top_candidates.empty()) {
            result[--sz] = top_candidates.top();
            top_candidates.pop();
        }

        stop_condition.filter_results(result);

        return result;
    }


    void checkIntegrity() {
        int connections_checked = 0;
        std::vector <int > inbound_connections_num(cur_element_count, 0);
        for (int i = 0; i < cur_element_count; i++) {
            for (int l = 0; l <= element_levels_[i]; l++) {
                linklistsizeint *ll_cur = get_linklist_at_level(i, l);
                int size = getListCount(ll_cur);
                tableint *data = (tableint *) (ll_cur + 1);
                std::unordered_set<tableint> s;
                for (int j = 0; j < size; j++) {
                    assert(data[j] < cur_element_count);
                    assert(data[j] != i);
                    inbound_connections_num[data[j]]++;
                    s.insert(data[j]);
                    connections_checked++;
                }
                assert(s.size() == size);
            }
        }
        if (cur_element_count > 1) {
            int min1 = inbound_connections_num[0], max1 = inbound_connections_num[0];
            for (int i=0; i < cur_element_count; i++) {
                assert(inbound_connections_num[i] > 0);
                min1 = std::min(inbound_connections_num[i], min1);
                max1 = std::max(inbound_connections_num[i], max1);
            }
            std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1 << "\n";
        }
        std::cout << "integrity ok, checked " << connections_checked << " connections\n";
    }
};
}  // namespace hnswlib
