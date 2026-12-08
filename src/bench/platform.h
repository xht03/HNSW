#pragma once
// 平台相关的小工具：时间、字符串、CPU 列表、机器环境快照。

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

// x86 的自旋提示；非 x86 就是空操作
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() ((void)0)
#endif

using Clock = std::chrono::steady_clock;

inline uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

std::string trim(std::string s);
std::string read_first_line(const std::string& path);
std::string cpu_model();
long rss_mb();

// "0-15,32-47" -> {0,...,15,32,...,47}
std::vector<int> parse_cpu_list(const std::string& spec);

// ---- 环境快照 ----
// 每个测量点都把它写进 jsonl：单独拎出来也说得清是在什么机器上测的。
struct EnvInfo {
    std::string hostname, kernel, cpu_model_name, thp, governor, numa_balancing, loadavg;
    int ncpu = 0;
    int nnuma = 0;
};

EnvInfo probe_env();
