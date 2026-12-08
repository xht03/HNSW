#pragma once

#include <mutex>
#include <new>
#include <string.h>
#include <sys/mman.h>
#include <deque>

namespace hnswlib {
typedef unsigned short int vl_type;

class VisitedList {
 public:
    vl_type curV;
    vl_type *mass;
    unsigned int numelements;

    VisitedList(int numelements1) {
        curV = -1;
        numelements = numelements1;
        // P3-05 修复：visited 的 mass 用独立匿名 mmap，页边界且首触前未被
        // 任何旧分配触碰，避免 glibc 复用已在别的 node 上落地的空闲 chunk。
        // 与 bench/page_alloc.h 同一放置规则；分配失败抛 bad_alloc。
        const size_t bytes = sizeof(vl_type) * static_cast<size_t>(numelements);
        alloc_bytes = bytes == 0 ? 1 : bytes;
        void* p = ::mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        mass = static_cast<vl_type*>(p);
    }

    void reset() {
        curV++;
        if (curV == 0) {
            memset(mass, 0, sizeof(vl_type) * numelements);
            curV++;
        }
    }

    size_t memoryBytes() const { return sizeof(vl_type) * static_cast<size_t>(numelements); }

    // 首次触页（Phase 2A）：让每一页在**调用线程当前的 NUMA 策略**下真实
    // 缺页落地。只做 memset，不改 curV/tag 语义 —— 之后 reset() 照常推进 tag。
    void touchPages() { memset(mass, 0, memoryBytes()); }

    ~VisitedList() {
        if (mass != nullptr) ::munmap(mass, alloc_bytes);
    }

 private:
    size_t alloc_bytes = 0;
};
///////////////////////////////////////////////////////////
//
// Class for multi-threaded pool-management of VisitedLists
//
/////////////////////////////////////////////////////////

class VisitedListPool {
    std::deque<VisitedList *> pool;
    std::mutex poolguard;
    int numelements;

 public:
    VisitedListPool(int initmaxpools, int numelements1) {
        numelements = numelements1;
        for (int i = 0; i < initmaxpools; i++)
            pool.push_front(new VisitedList(numelements));
    }

    VisitedList *getFreeVisitedList() {
        VisitedList *rez;
        {
            std::unique_lock <std::mutex> lock(poolguard);
            if (pool.size() > 0) {
                rez = pool.front();
                pool.pop_front();
            } else {
                rez = new VisitedList(numelements);
            }
        }
        rez->reset();
        return rez;
    }

    void releaseVisitedList(VisitedList *vl) {
        std::unique_lock <std::mutex> lock(poolguard);
        pool.push_front(vl);
    }

    ~VisitedListPool() {
        while (pool.size()) {
            VisitedList *rez = pool.front();
            pool.pop_front();
            delete rez;
        }
    }
};
}  // namespace hnswlib
