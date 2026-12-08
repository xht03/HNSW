#pragma once
// 同一进程内加载多份完整索引，每份绑定到一个 NUMA node。

#include "hnswlib/hnswlib.h"

#include <string>
#include <vector>

struct LoadedReplica {
    hnswlib::HierarchicalNSW<float>* index = nullptr;
    int node = -1;
    int bind_rc = 0;
    int reset_rc = 0;
    std::string policy = "default";   // 单副本时实际施加的索引加载策略
};

std::vector<LoadedReplica> load_replicas(hnswlib::L2Space& space,
                                         const std::string& path,
                                         size_t nreplicas,
                                         const std::vector<int>& nodes,
                                         const std::string& index_policy = "default",
                                         const std::string& seg_layout = "",
                                         const std::string& seg_bind = "");
void free_replicas(std::vector<LoadedReplica>& reps);
