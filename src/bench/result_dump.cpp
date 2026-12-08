#include "bench/result_dump.h"
#include <cstring>
#include <fstream>
#include <stdexcept>

void write_check_dump_v1(const std::string& path,
                      const std::vector<NeighborResult>& slots,
                      const std::vector<uint32_t>& counts, size_t nq, size_t k) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("P3-05: 打不开 check dump: " + path);
    f.write("HNSWCHK1", 8);
    const uint32_t nq32 = static_cast<uint32_t>(nq);
    const uint32_t k32 = static_cast<uint32_t>(k);
    const uint32_t ver = 1, reserved = 0;
    f.write(reinterpret_cast<const char*>(&nq32), sizeof(nq32));
    f.write(reinterpret_cast<const char*>(&k32), sizeof(k32));
    f.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    f.write(reinterpret_cast<const char*>(&reserved), sizeof(reserved));
    for (size_t q = 0; q < nq; ++q) {
        const uint32_t qid = static_cast<uint32_t>(q);   // 子集 local index
        const uint32_t n = counts[q];
        f.write(reinterpret_cast<const char*>(&qid), sizeof(qid));
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (uint32_t i = 0; i < n; ++i) {
            const NeighborResult& s = slots[q * k + i];
            uint32_t bits = 0;
            std::memcpy(&bits, &s.dist, sizeof(bits));
            f.write(reinterpret_cast<const char*>(&s.label), sizeof(s.label));
            f.write(reinterpret_cast<const char*>(&bits), sizeof(bits));
        }
    }
}

