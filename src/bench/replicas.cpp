#include "bench/replicas.h"
#include "bench/numa.h"
#include "bench/platform.h"

#include <cerrno>
#include <chrono>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <sstream>

// ============================================================ 多副本加载
//
// 【为什么在同一个进程里加载多份】
//   单副本臂用一个进程、复制臂用两个进程，会同时改变进程模型、队列和查询
//   划分，复制效应和进程效应混在一起。这里用同一份 harness、同一套线程池、
//   同一套查询划分，只切换"每个 worker 用哪份索引"。
//
// 【每份副本怎么确保物理独立】
//   Phase 2B v1.2：level-0 主数据块由 hnswlib 用 mmap 单独分配，分配后立即
//   对该 VMA 做 mbind（S0/R4 是 MPOL_BIND，I4 是 MPOL_INTERLEAVE），随后
//   ifstream::read 首次触页。持久 VMA 策略让 AutoNUMA 在运行期也尊重掩码。
//   上层链接、label 表等仍按加载线程的 set_mempolicy 初始放置。
//   每份的 level-0 是独立匿名映射，互不共享边界页；基址/长度/策略逐对象记录。

// Phase 2B v1.2：把 --index-policy / 副本 node 转成 level-0 的持久 VMA 策略。
// 只解析，不施加；实际 mbind 在 loadIndex 分配 level-0 时完成。
static hnswlib::Level0PersistentPolicy make_level0_policy(const std::string& policy,
                                                          int fallback_node) {
    hnswlib::Level0PersistentPolicy p;
    p.desc = policy;
    if (policy == "default" || policy.empty()) {
        p.mode = -1;
        p.desc = "default";
        return p;
    }
    if (policy == "replica-bind") {
        if (fallback_node < 0)
            throw std::runtime_error("REPLICATED: 副本 node 未指定，无法生成 level-0 策略");
        p.mode = MPOL_BIND;
        p.nodemask = 1UL << fallback_node;
        p.desc = "bind:" + std::to_string(fallback_node);
        return p;
    }
    if (policy.rfind("bind:", 0) == 0) {
        int node = -1;
        try {
            node = std::stoi(policy.substr(5));
        } catch (...) {
            throw std::runtime_error("--index-policy bind:N 的 N 不是整数: " + policy);
        }
        if (node < 0 || node >= 64)
            throw std::runtime_error("--index-policy bind:N 的 N 越界: " + policy);
        p.mode = MPOL_BIND;
        p.nodemask = 1UL << node;
        return p;
    }
    if (policy.rfind("interleave:", 0) == 0) {
        const std::string list = policy.substr(11);
        if (list.empty())
            throw std::runtime_error("--index-policy interleave: 节点列表为空");
        unsigned long mask = 0;
        size_t pos = 0;
        while (true) {
            const size_t comma = list.find(',', pos);
            const std::string tok = list.substr(
                pos, comma == std::string::npos ? std::string::npos : comma - pos);
            int node = -1;
            try {
                node = std::stoi(tok);
            } catch (...) {
                throw std::runtime_error("--index-policy interleave 的节点不是整数: " +
                                         policy);
            }
            if (node < 0 || node >= 64)
                throw std::runtime_error("--index-policy interleave 的节点越界: " + policy);
            mask |= (1UL << node);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        if (mask == 0)
            throw std::runtime_error("--index-policy interleave 的节点掩码为空");
        p.mode = MPOL_INTERLEAVE;
        p.nodemask = mask;
        return p;
    }
    throw std::runtime_error("未知 --index-policy: " + policy);
}

#ifdef HNSW_SEG_LEVEL0
// 4B C 臂账本：每行 "p new_start count segment_map_bytes node"。
// 数值来源是 data/4b_index/*.manifest.json（由 12_make_seglayout.py 转换
// 并逐项核对 layout.tsv）。C 臂把分区 p 绑到 node p。
static std::vector<hnswlib::Level0SegmentSpec>
parse_seg_layout(const std::string &path) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("打不开 --seg-layout: " + path);
    std::vector<hnswlib::Level0SegmentSpec> segs;
    std::string line;
    size_t lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        size_t p = 0, new_start = 0, count = 0;
        unsigned long long map_bytes = 0;
        int node = -1;
        if (!(ss >> p >> new_start >> count >> map_bytes >> node))
            throw std::runtime_error("--seg-layout 第 " + std::to_string(lineno) +
                                     " 行格式错误: " + line);
        if (p != segs.size())
            throw std::runtime_error("--seg-layout 分区号不连续: 期望 " +
                                     std::to_string(segs.size()) + " 得到 " +
                                     std::to_string(p));
        hnswlib::Level0SegmentSpec s;
        s.new_start = new_start;
        s.count = count;
        s.mapped_bytes = static_cast<size_t>(map_bytes);
        s.node = node;
        segs.push_back(s);
    }
    if (segs.empty())
        throw std::runtime_error("--seg-layout 为空: " + path);
    return segs;
}
#endif

std::vector<LoadedReplica> load_replicas(hnswlib::L2Space& space,
                                                const std::string& path,
                                                size_t nreplicas,
                                                const std::vector<int>& nodes,
                                                const std::string& index_policy,
                                                const std::string& seg_layout,
                                                const std::string& seg_bind) {
    if (nreplicas > 1 && !index_policy_is_default(index_policy)) {
        throw std::runtime_error("--index-policy 只能用于单副本；多副本由每份副本的"
                                 "--replica-nodes 分别绑定");
    }
    std::vector<LoadedReplica> out;
    out.reserve(nreplicas);
    for (size_t r = 0; r < nreplicas; ++r) {
        LoadedReplica lr;
        const bool single_policy = (nreplicas == 1) && !index_policy_is_default(index_policy);
        lr.policy = (nreplicas > 1) ? "replica-bind" : index_policy;
        if (nreplicas > 1) {
            lr.node = (r < nodes.size()) ? nodes[r] : -1;
            if (lr.node < 0) throw std::runtime_error("REPLICATED: 副本 node 未指定");
            lr.bind_rc = bind_allocations_to_node(lr.node);
        } else if (single_policy && index_policy.rfind("bind:", 0) == 0) {
            try {
                lr.node = std::stoi(index_policy.substr(5));
            } catch (...) {
                throw std::runtime_error("--index-policy bind:N 的 N 不是整数: " + index_policy);
            }
            lr.bind_rc = apply_index_policy(index_policy);
        } else if (single_policy) {
            lr.bind_rc = apply_index_policy(index_policy);
        }
        if (lr.bind_rc != 0) {
            throw std::runtime_error("索引加载 set_mempolicy 失败, policy=" + index_policy +
                                     ", errno=" + std::to_string(errno));
        }
#ifndef HNSW_SEG_LEVEL0
        if (!seg_layout.empty())
            throw std::runtime_error(
                "该二进制未编译 HNSW_SEG_LEVEL0，不能使用 --seg-layout");
#endif
        // level-0 的持久策略：单副本用 --index-policy，多副本用副本 node。
        // replica-bind 在 helper 内转成 bind:N 记录。
#ifdef HNSW_SEG_LEVEL0
        if (!seg_layout.empty()) {
            if (nreplicas != 1)
                throw std::runtime_error("--seg-layout 只支持单副本");
            if (!seg_bind.empty() && seg_bind != "node" &&
                seg_bind != "interleave")
                throw std::runtime_error(
                    "--seg-bind 只接受 node|interleave: " + seg_bind);
            const bool interleave = (seg_bind == "interleave");
            const auto t0 = std::chrono::steady_clock::now();
            lr.index = new hnswlib::HierarchicalNSW<float>(&space);
            lr.index->loadIndexSegmented(path, &space,
                                         parse_seg_layout(seg_layout),
                                         interleave);
            const double secs =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0).count();
            std::cerr << "[seg-load] seconds=" << secs
                      << " rss=" << rss_mb() << "MB layout=" << seg_layout
                      << "\n";
        } else
#endif
        {
            const hnswlib::Level0PersistentPolicy level0 =
                make_level0_policy(lr.policy, lr.node);
            lr.index = new hnswlib::HierarchicalNSW<float>(&space, path, level0);
        }
        if (nreplicas > 1 || single_policy) {
            lr.reset_rc = reset_allocation_policy();
            if (lr.reset_rc != 0) {
                throw std::runtime_error("恢复 MPOL_DEFAULT 失败, errno=" +
                                         std::to_string(errno));
            }
        }
        if (nreplicas > 1) {
            // 把上一份加载留下的空闲堆页还给内核，下一份的小对象
            // （label 查找表、上层 linkLists）才会在目标 node 上新缺页，
            // 而不是复用已经落在上一个 node 的空闲 chunk。
            // 大块 data_level0_memory_ 本来就是独立 mmap，不受影响。
            malloc_trim(0);
        }
        out.push_back(lr);
        std::cerr << "[replica] #" << r << " node=" << lr.node
                  << " policy=" << lr.policy
                  << " elements=" << lr.index->getCurrentElementCount()
                  << " rss=" << rss_mb() << "MB\n";
    }
    return out;
}

void free_replicas(std::vector<LoadedReplica>& reps) {
    for (auto& r : reps) { delete r.index; r.index = nullptr; }
    reps.clear();
}
