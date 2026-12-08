#include "bench/platform.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/utsname.h>
#include <unistd.h>

std::string trim(std::string s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

std::string read_first_line(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line)) return "";
    return trim(line);
}

// 从 /proc/cpuinfo 里抠 "model name"
std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            size_t c = line.find(':');
            if (c != std::string::npos) return trim(line.substr(c + 1));
        }
    }
    return "";
}

long rss_mb() {
    std::ifstream f("/proc/self/statm");
    long size = 0, resident = 0;
    if (!(f >> size >> resident)) return -1;
    long page_kb = sysconf(_SC_PAGESIZE) / 1024;
    return resident * page_kb / 1024;
}

std::vector<int> parse_cpu_list(const std::string& spec) {
    std::vector<int> cpus;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (tok.empty()) continue;
        size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            cpus.push_back(std::stoi(tok));
        } else {
            int a = std::stoi(tok.substr(0, dash));
            int b = std::stoi(tok.substr(dash + 1));
            if (b < a) throw std::runtime_error("CPU 区间写反了: " + tok);
            for (int i = a; i <= b; ++i) cpus.push_back(i);
        }
    }
    return cpus;
}

EnvInfo probe_env() {
    EnvInfo e;
    char host[256] = {0};
    if (gethostname(host, sizeof(host) - 1) == 0) e.hostname = host;

    struct utsname u;
    if (uname(&u) == 0) e.kernel = std::string(u.release);

    e.cpu_model_name = cpu_model();
    e.thp = read_first_line("/sys/kernel/mm/transparent_hugepage/enabled");
    e.governor = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    e.numa_balancing = read_first_line("/proc/sys/kernel/numa_balancing");
    e.loadavg = read_first_line("/proc/loadavg");
    e.ncpu = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));

    e.nnuma = 0;
    for (int n = 0; n < 64; ++n) {
        std::string p = "/sys/devices/system/node/node" + std::to_string(n);
        if (access(p.c_str(), F_OK) == 0) ++e.nnuma;
    }
    return e;
}
