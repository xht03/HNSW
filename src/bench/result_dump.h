#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct NeighborResult {
    float dist = 0;
    uint32_t label = 0;
};

void write_check_dump_v1(const std::string& path,
                      const std::vector<NeighborResult>& slots,
                      const std::vector<uint32_t>& counts, size_t nq, size_t k);
