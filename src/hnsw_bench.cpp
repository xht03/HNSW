#include "bench/args.h"
#include "bench/modes.h"
#include "bench/platform.h"

#include <ctime>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

// ============================================================ 主流程

int main(int argc, char** argv) {
    Args a;
    try {
        a = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "参数错误: " << e.what() << "\n";
        usage();
        return 2;
    }

    const EnvInfo env = probe_env();
    const auto run_ts = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    char tsbuf[64];
    std::strftime(tsbuf, sizeof(tsbuf), "%Y-%m-%dT%H:%M:%S", std::localtime(&run_ts));

    std::vector<int> cpus;
    try {
        cpus = parse_cpu_list(a.cpus);
    } catch (const std::exception& e) {
        std::cerr << "解析 --cpus 失败: " << e.what() << "\n";
        return 2;
    }
    if (cpus.empty()) { std::cerr << "--cpus 解析后为空\n"; return 2; }

    Emitter emit(a.out);
    if (!emit.ok()) { std::cerr << "打不开 --out: " << a.out << "\n"; return 2; }

    try {
        if (a.mode != "handoff") throw std::runtime_error("expected --mode handoff");
        return run_handoff_mode(a, env, tsbuf, emit, cpus);
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << "\n";
        return 1;
    }
}
