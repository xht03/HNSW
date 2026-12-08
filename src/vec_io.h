// src/vec_io.h —— .fvecs / .ivecs 读取（TEXMEX/SIFT 格式）
//
// 【格式】每条记录 = [int32 dim][dim 个元素]，元素类型：
//   .fvecs -> float32      .ivecs -> int32
//   记录之间没有文件头、没有分隔符，靠每条自带的 dim 递推。
//   SIFT1M 的 base/query 是 fvecs，groundtruth 是 ivecs。
//
// 【为什么不用 HDF5 / faiss】
//   机器上没有 h5py、没有 faiss，ann-benchmarks 的 .hdf5 要额外装依赖；
//   而 IRISA 那份 sift.tar.gz 是纯 .fvecs，用标准库几十行就能读。
//
// 【内存】按需逐条读入，不做"整个文件再拷一份"的双份驻留 ——
//   SIFT1M base 是 1e6 x 128 x 4B = 512 MB，双份就是 1 GB，
//   而本机 node1 空闲内存本来就紧（见 machine.md）。
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace vecio {

struct VecSet {
    std::vector<float> data;  // n * dim，行优先
    size_t n = 0;
    size_t dim = 0;

    const float* operator[](size_t i) const { return data.data() + i * dim; }
    float* operator[](size_t i) { return data.data() + i * dim; }
    size_t bytes() const { return data.size() * sizeof(float); }
};

struct IntSet {
    std::vector<int32_t> data;  // n * dim，行优先
    size_t n = 0;
    size_t dim = 0;

    const int32_t* operator[](size_t i) const { return data.data() + i * dim; }
    size_t bytes() const { return data.size() * sizeof(int32_t); }
};

namespace detail {

inline void fail(const std::string& path, const std::string& why) {
    throw std::runtime_error("读取 " + path + " 失败：" + why);
}

// 打开文件并校验存在性；返回 FILE*（调用方负责 fclose）
inline FILE* open_or_die(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) fail(path, "打不开（路径对吗？确认已解压出 *.fvecs/*.ivecs）");
    return f;
}

}  // namespace detail

// limit_n > 0 时只读前 limit_n 条（用于烟囱测试 / 小规模试跑）
inline VecSet read_fvecs(const std::string& path, size_t limit_n = 0) {
    FILE* f = detail::open_or_die(path);

    VecSet out;
    int32_t dim = 0;
    std::vector<float> buf;

    while (true) {
        if (std::fread(&dim, sizeof(int32_t), 1, f) != 1) break;  // 正常 EOF
        if (dim <= 0) { std::fclose(f); detail::fail(path, "记录头里的 dim <= 0，文件可能损坏"); }
        if (out.dim == 0) out.dim = static_cast<size_t>(dim);
        else if (static_cast<size_t>(dim) != out.dim) {
            std::fclose(f);
            detail::fail(path, "记录之间 dim 不一致（" + std::to_string(out.dim) + " vs " +
                                   std::to_string(dim) + "）");
        }
        buf.resize(static_cast<size_t>(dim));
        if (std::fread(buf.data(), sizeof(float), buf.size(), f) != buf.size()) {
            std::fclose(f);
            detail::fail(path, "第 " + std::to_string(out.n + 1) + " 条记录被截断");
        }
        out.data.insert(out.data.end(), buf.begin(), buf.end());
        ++out.n;
        if (limit_n && out.n >= limit_n) break;
    }
    std::fclose(f);
    if (out.n == 0) detail::fail(path, "文件里一条记录都没有");
    out.data.shrink_to_fit();
    return out;
}

inline IntSet read_ivecs(const std::string& path, size_t limit_n = 0) {
    FILE* f = detail::open_or_die(path);

    IntSet out;
    int32_t dim = 0;
    std::vector<int32_t> buf;

    while (true) {
        if (std::fread(&dim, sizeof(int32_t), 1, f) != 1) break;
        if (dim <= 0) { std::fclose(f); detail::fail(path, "记录头里的 dim <= 0，文件可能损坏"); }
        if (out.dim == 0) out.dim = static_cast<size_t>(dim);
        else if (static_cast<size_t>(dim) != out.dim) {
            std::fclose(f);
            detail::fail(path, "记录之间 dim 不一致（" + std::to_string(out.dim) + " vs " +
                                   std::to_string(dim) + "）");
        }
        buf.resize(static_cast<size_t>(dim));
        if (std::fread(buf.data(), sizeof(int32_t), buf.size(), f) != buf.size()) {
            std::fclose(f);
            detail::fail(path, "第 " + std::to_string(out.n + 1) + " 条记录被截断");
        }
        out.data.insert(out.data.end(), buf.begin(), buf.end());
        ++out.n;
        if (limit_n && out.n >= limit_n) break;
    }
    std::fclose(f);
    if (out.n == 0) detail::fail(path, "文件里一条记录都没有");
    out.data.shrink_to_fit();
    return out;
}

}  // namespace vecio
