#include "bench/numa.h"
#include "bench/platform.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>

// get_mempolicy 的 syscall 封装：不需要 libnuma 开发包。
#ifndef MPOL_F_NODE
#define MPOL_F_NODE (1 << 0)
#endif
#ifndef MPOL_F_ADDR
#define MPOL_F_ADDR (1 << 1)
#endif
#ifndef MPOL_DEFAULT
#define MPOL_DEFAULT 0
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_INTERLEAVE
#define MPOL_INTERLEAVE 3
#endif

int page_node_of(const void* addr) {
    int mode = -1;
    long rc = syscall(SYS_get_mempolicy, &mode, nullptr, 0, addr,
                      (unsigned long)(MPOL_F_NODE | MPOL_F_ADDR));
    return (rc == 0) ? mode : -1;
}

// set_mempolicy 是**每线程**策略：只影响调用线程之后发生的分配。
// 加载第 r 份副本前把主线程绑到 node r，加载完立即恢复默认。
// 这不是"事后迁移"，而是让第 r 份索引从第一页起就分配在 node r 上。
int bind_allocations_to_node(int node) {
    unsigned long mask = 1UL << node;
    return static_cast<int>(syscall(SYS_set_mempolicy, MPOL_BIND, &mask,
                                    sizeof(mask) * 8));
}

int bind_range_to_node(void* addr, size_t bytes, int node) {
    if (addr == nullptr || bytes == 0 || node < 0 || node >= 64) {
        errno = EINVAL;
        return -1;
    }
    unsigned long mask = 1UL << node;
    return static_cast<int>(
        syscall(SYS_mbind, addr, bytes, MPOL_BIND, &mask, sizeof(mask) * 8, 0));
}

int interleave_allocations_over_nodes(const std::vector<int>& nodes) {
    if (nodes.empty()) {
        errno = EINVAL;
        return -1;
    }
    unsigned long mask = 0;
    for (int node : nodes) {
        if (node < 0 || node >= 64) {
            errno = EINVAL;
            return -1;
        }
        mask |= 1UL << node;
    }
    return static_cast<int>(syscall(SYS_set_mempolicy, MPOL_INTERLEAVE, &mask,
                                    sizeof(mask) * 8));
}

int reset_allocation_policy() {
    return static_cast<int>(syscall(SYS_set_mempolicy, MPOL_DEFAULT, nullptr, 0));
}

bool index_policy_is_default(const std::string& policy) {
    return policy.empty() || policy == "default";
}

int apply_index_policy(const std::string& policy) {
    if (index_policy_is_default(policy)) return 0;
    if (policy.rfind("bind:", 0) == 0) {
        try {
            return bind_allocations_to_node(std::stoi(policy.substr(5)));
        } catch (...) {
            errno = EINVAL;
            return -1;
        }
    }
    if (policy.rfind("interleave:", 0) == 0) {
        std::vector<int> nodes;
        std::stringstream ss(policy.substr(11));
        std::string tok;
        try {
            while (std::getline(ss, tok, ',')) {
                tok = trim(tok);
                if (!tok.empty()) nodes.push_back(std::stoi(tok));
            }
        } catch (...) {
            errno = EINVAL;
            return -1;
        }
        return interleave_allocations_over_nodes(nodes);
    }
    errno = EINVAL;
    return -1;
}

// 用 move_pages(pid=0, nodes=nullptr) 查询一批页当前所在的 node。
// nodes=nullptr 时内核把每页的 node 写进 status，不迁移任何页（Linux >= 4.17）。
std::vector<int> page_nodes_via_move_pages(const std::vector<void*>& pages) {
    std::vector<int> status(pages.size(), -9999);
    if (pages.empty()) return status;
    long rc = syscall(SYS_move_pages, 0,
                      static_cast<unsigned long>(pages.size()),
                      const_cast<void**>(pages.data()),
                      nullptr, status.data(), 0);
    if (rc < 0) {
        std::fill(status.begin(), status.end(), -errno);
    }
    return status;
}

// /proc/self/maps 里的大块匿名映射（每份索引的 data_level0_memory_ 是一个
// 数百 MB 的匿名 mmap）。用来在**不依赖 hnswlib 访问器**的情况下，
// 分别验证每份副本的物理落点。

std::vector<AnonMap> large_anon_maps(size_t min_bytes) {
    std::vector<AnonMap> out;
    std::ifstream f("/proc/self/maps");
    std::string line;
    while (std::getline(f, line)) {
        unsigned long a = 0, b = 0;
        char perms[8] = {0};
        if (std::sscanf(line.c_str(), "%lx-%lx %7s", &a, &b, perms) != 3) continue;
        // 匿名映射：路径名为空。带路径的是文件映射（不能拿来做副本独立性证据）。
        const size_t sp = line.find(' ');
        bool anon = true;
        if (sp != std::string::npos) {
            // 跳过 5 个字段（perms offset dev inode），看剩下是否有路径
            std::string rest = line;
            size_t pos = 0;
            int fields = 0;
            while (pos < rest.size() && fields < 5) {
                pos = rest.find(' ', pos);
                if (pos == std::string::npos) break;
                ++pos;
                ++fields;
            }
            if (pos < rest.size()) {
                std::string path = trim(rest.substr(pos));
                anon = path.empty() || path[0] == '[';
            }
        }
        if (!anon) continue;
        if (b > a && (b - a) >= min_bytes) out.push_back({a, b});
    }
    return out;
}

// CPU -> NUMA node：读 /sys/devices/system/node/node*/cpulist。
std::vector<int> build_cpu_to_node(int ncpu) {
    std::vector<int> map(static_cast<size_t>(ncpu), -1);
    for (int n = 0; n < 64; ++n) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        if (!f) break;
        std::string spec;
        std::getline(f, spec);
        std::stringstream ss(spec);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            tok = trim(tok);
            if (tok.empty()) continue;
            size_t dash = tok.find('-');
            int a = (dash == std::string::npos) ? std::stoi(tok) : std::stoi(tok.substr(0, dash));
            int b = (dash == std::string::npos) ? a : std::stoi(tok.substr(dash + 1));
            for (int c = a; c <= b && c < ncpu; ++c) map[static_cast<size_t>(c)] = n;
        }
    }
    return map;
}

std::vector<long> numa_page_distribution() {
    std::vector<long> per_node;
    std::ifstream f("/proc/self/numa_maps");
    std::string line;
    while (std::getline(f, line)) {
        size_t pos = 0;
        while ((pos = line.find('N', pos)) != std::string::npos) {
            // 只认行首或空格后的 "N<数字>="
            if (pos != 0 && line[pos - 1] != ' ') { ++pos; continue; }
            size_t eq = line.find('=', pos);
            if (eq == std::string::npos) break;
            std::string node_str = line.substr(pos + 1, eq - pos - 1);
            if (node_str.empty() ||
                !std::all_of(node_str.begin(), node_str.end(),
                             [](unsigned char c) { return std::isdigit(c); })) {
                ++pos;
                continue;
            }
            size_t end = line.find(' ', eq);
            std::string val = line.substr(eq + 1, (end == std::string::npos ? line.size() : end) - eq - 1);
            if (val.empty() ||
                !std::all_of(val.begin(), val.end(),
                             [](unsigned char c) { return std::isdigit(c); })) {
                ++pos;
                continue;
            }
            int node = std::stoi(node_str);
            if (node >= 0) {
                if (static_cast<int>(per_node.size()) <= node) per_node.resize(node + 1, 0);
                per_node[node] += std::stol(val);
            }
            pos = eq + 1;
        }
    }
    return per_node;
}

// ---- 4B 40 线程：启动 CPU 拓扑断言 ----
CpuTopologyReport assert_cpu_topology(const std::vector<int>& cpus,
                                      const std::vector<int>& cpu_to_node,
                                      size_t expected_cpus) {
    CpuTopologyReport rep;
    rep.per_node_counts.assign(4, 0);
    if (cpus.size() != expected_cpus) {
        throw std::runtime_error(
            "CPU 拓扑断言失败：--cpus 解析出 " + std::to_string(cpus.size()) +
            " 个 CPU，要求恰好 " + std::to_string(expected_cpus) + " 个");
    }
    if (expected_cpus % 4 != 0)
        throw std::runtime_error("CPU 拓扑断言失败：CPU 数必须是 4 的倍数");
    const size_t per_node = expected_cpus / 4;

    auto read_sys = [](int cpu, const char* leaf) -> std::string {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                        "/topology/" + leaf);
        std::string s;
        if (!f) return std::string();
        std::getline(f, s);
        return trim(s);
    };

    std::vector<std::pair<long, long>> pairs;
    std::vector<std::vector<int>> sibling_sets;
    for (int c : cpus) {
        if (c < 0 || static_cast<size_t>(c) >= cpu_to_node.size())
            throw std::runtime_error("CPU 拓扑断言失败：CPU " +
                                     std::to_string(c) + " 越界");
        const int nd = cpu_to_node[static_cast<size_t>(c)];
        if (nd < 0 || nd >= 4)
            throw std::runtime_error("CPU 拓扑断言失败：CPU " +
                                     std::to_string(c) + " 没有 NUMA node");
        ++rep.per_node_counts[static_cast<size_t>(nd)];
        const std::string pkg = read_sys(c, "physical_package_id");
        const std::string core = read_sys(c, "core_id");
        const std::string sib = read_sys(c, "thread_siblings_list");
        if (pkg.empty() || core.empty() || sib.empty())
            throw std::runtime_error(
                "CPU 拓扑断言失败：读不到 cpu" + std::to_string(c) +
                " 的 topology/{physical_package_id,core_id,thread_siblings_list}");
        rep.package_id.push_back(std::stol(pkg));
        rep.core_id.push_back(std::stol(core));
        rep.thread_siblings.push_back(sib);
        pairs.emplace_back(std::stol(pkg), std::stol(core));
        sibling_sets.push_back(parse_cpu_list(sib));
    }
    for (size_t n = 0; n < 4; ++n) {
        if (rep.per_node_counts[n] != static_cast<int>(per_node))
            throw std::runtime_error(
                "CPU 拓扑断言失败：node " + std::to_string(n) + " 有 " +
                std::to_string(rep.per_node_counts[n]) + " 个 CPU，要求 " +
                std::to_string(per_node));
    }
    std::sort(pairs.begin(), pairs.end());
    for (size_t i = 1; i < pairs.size(); ++i) {
        if (pairs[i] == pairs[i - 1])
            throw std::runtime_error(
                "CPU 拓扑断言失败：(package,core)=(" +
                std::to_string(pairs[i].first) + "," +
                std::to_string(pairs[i].second) + ") 被选了不止一次");
    }
    // thread_siblings 两两不相交（同一物理核的 SMT 兄弟只能选一个）。
    for (size_t i = 0; i < cpus.size(); ++i) {
        for (size_t j = i + 1; j < cpus.size(); ++j) {
            for (int a : sibling_sets[i]) {
                if (std::find(sibling_sets[j].begin(), sibling_sets[j].end(),
                              a) != sibling_sets[j].end()) {
                    throw std::runtime_error(
                        "CPU 拓扑断言失败：CPU " + std::to_string(cpus[i]) +
                        " 与 " + std::to_string(cpus[j]) +
                        " 共享 SMT 兄弟（thread_siblings 相交于 " +
                        std::to_string(a) + "）");
                }
            }
        }
    }
    return rep;
}
