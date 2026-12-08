#pragma once
// 各种运行模式。每个函数返回进程退出码。

#include "bench/args.h"
#include "bench/json.h"
#include "bench/platform.h"

#include <fstream>
#include <iostream>
#include <string>

// 每条记录同时写 stdout 和可选的 JSONL 文件。
class Emitter {
  public:
    explicit Emitter(const std::string& path);
    bool ok() const { return ok_; }
    void operator()(const JsonObj& j);

  private:
    std::ofstream out_;
    bool ok_ = true;
};

int run_handoff_mode(const Args& a, const EnvInfo& env, const char* tsbuf,
                     Emitter& emit, const std::vector<int>& cpus);
