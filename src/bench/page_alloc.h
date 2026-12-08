#pragma once
// P3-05 修复（一次显式 bug 修复）：工作区大缓冲区必须页对齐。
//
// 背景：worker 线程在 set_mempolicy(MPOL_BIND) 之后用 std::vector 分配
// 20 MB visited / 2 MB query / 1.6 MB GT 时，glibc 可能从本线程 arena 的
// 空闲 top chunk 里切出内存；该 chunk 起始页在更早的线程启动分配中已经
// 落地，MPOL_BIND 只约束"新缺页"，不会迁移已存在的页。于是缓冲区首尾
// 所在的那一页可能仍在别的 node 上，pre-ws 落点核验失败。
//
// 这里不做任何迁移、不依赖 malloc_trim 的实现细节：直接用
// posix_memalign(4096) 分配，使 std::vector 的用户区间从页边界开始，
// 缓冲区的每一页都只属于本次分配；随后在 worker 的 MPOL_BIND 下首次
// 写入即可整段落在本 node。分配失败抛 bad_alloc，沿用原语义。
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#include <sys/mman.h>
#include <vector>

namespace bench {

constexpr std::size_t kWorkspacePageBytes = 4096;

// 每次分配一个独立的匿名 mmap：内核保证返回页边界、且这些页在首次写入
// 前没有被任何更早的分配触碰过。这样 MPOL_BIND 下第一次缺页必然落在本
// node；不会像 malloc 复用空闲 chunk 那样把"之前已经在别的 node 上落地"
// 的首字/首页带进来。
inline void* page_aligned_alloc(std::size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return p;
}

inline void page_aligned_free(void* p, std::size_t bytes) noexcept {
    if (p != nullptr && bytes != 0) ::munmap(p, bytes);
}

template <class T>
struct PageAlignedAllocator {
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;

    PageAlignedAllocator() noexcept = default;
    template <class U>
    PageAlignedAllocator(const PageAlignedAllocator<U>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_array_new_length();
        return static_cast<T*>(page_aligned_alloc(n * sizeof(T)));
    }
    void deallocate(T* p, std::size_t n) noexcept {
        page_aligned_free(p, n * sizeof(T));
    }

    template <class U>
    bool operator==(const PageAlignedAllocator<U>&) const noexcept {
        return true;
    }
    template <class U>
    bool operator!=(const PageAlignedAllocator<U>&) const noexcept {
        return false;
    }
};

template <class T>
using PageAlignedVector = std::vector<T, PageAlignedAllocator<T>>;

}  // namespace bench
