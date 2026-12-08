#pragma once
// NUMA 底层操作：页所在 node、分配策略、CPU->node 映射。

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

int page_node_of(const void* addr);
int bind_allocations_to_node(int node);
// 把一个已建立映射、尚未触页的区间绑定到指定 node（mbind MPOL_BIND）。
// 5C：环境在 2026-11-25 的首触页出现整机回退到 node1 的现象（用未改动的
// 5B 二进制复现），因此把每 worker 的 visited 区间显式绑到本 node 后再触页，
// 恢复 5B 文档与实际测量所要求的「工作区在本 node」策略。
int bind_range_to_node(void* addr, size_t bytes, int node);
int interleave_allocations_over_nodes(const std::vector<int>& nodes);
int reset_allocation_policy();
// "default" -> 0（不改变策略）；"bind:N"；"interleave:N,N,..."。
// 只影响调用线程后续分配；失败返回 -1 并置 errno。
int apply_index_policy(const std::string& policy);
bool index_policy_is_default(const std::string& policy);
std::vector<int> page_nodes_via_move_pages(const std::vector<void*>& pages);

struct AnonMap {
    uintptr_t start = 0, end = 0;
};

std::vector<AnonMap> large_anon_maps(size_t min_bytes);
std::vector<int> build_cpu_to_node(int ncpu);
std::vector<long> numa_page_distribution();

// 4B 40 线程：启动前的 CPU 拓扑硬断言（sysfs）。
// 要求：cpus.size() == 期望 CPU 数；每个 node 恰好 expected/4 个；所选 CPU 的
// (physical_package_id, core_id) 两两不同；任一所选 CPU 的 thread_siblings_list
// 与另一所选 CPU 相交即失败。违反时抛出 runtime_error。
struct CpuTopologyReport {
    std::vector<int> per_node_counts;
    std::vector<long> package_id;
    std::vector<long> core_id;
    std::vector<std::string> thread_siblings;
};
CpuTopologyReport assert_cpu_topology(const std::vector<int>& cpus,
                                      const std::vector<int>& cpu_to_node,
                                      size_t expected_cpus);
