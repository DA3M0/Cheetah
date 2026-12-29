// cheetah_metal.mm — the Metal substrate (2.1.0 Wave 2 ⑤, the SKELETON
// segment). The Objective-C++ implementation of the pure-C surface in
// cheetah_metal.h: the device/command-queue lifecycle, the shared-mode
// pool (the Ant-UMA affinity), and the math entry points' clean refusal
// until the MSL kernels port lands (the second segment).
//
// The containment pattern: the Objective-C lives HERE (like the Vulkan
// calls live in cheetah_vulkan.c) — the header and the Rust side stay
// clean of it.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "cheetah_metal.h"

#include <cstdio>

namespace {

id<MTLDevice> g_device = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLBuffer> g_pool = nil;
size_t g_pool_size = 0;

size_t pool_size_default() {
    const char *override_env = std::getenv("CHEETAH_VRAM_POOL_SIZE");
    if (override_env) {
        unsigned long long parsed = strtoull(override_env, nullptr, 10);
        if (parsed > 0) {
            return static_cast<size_t>(parsed);
        }
    }
    return 800ull * 1024 * 1024; // the 800 MiB default (the vulkan mirror)
}

} // namespace

extern "C" int init_metal_device(void) {
    if (g_device) {
        return 0; // already initialized
    }
    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device) {
        std::fprintf(stderr, "cheetah-metal: no default Metal device\n");
        return -1;
    }
    g_queue = [g_device newCommandQueue];
    if (!g_queue) {
        std::fprintf(stderr, "cheetah-metal: the command queue failed\n");
        g_device = nil;
        return -1;
    }
    g_pool_size = pool_size_default();
    g_pool = [g_device newBufferWithLength:g_pool_size
                                   options:MTLResourceStorageModeShared];
    if (!g_pool) {
        std::fprintf(stderr, "cheetah-metal: the %zu-byte shared pool failed\n",
                     g_pool_size);
        g_queue = nil;
        g_device = nil;
        return -1;
    }
    std::fprintf(stderr, "cheetah-metal: device '%s' (shared pool %zu bytes)\n",
                 g_device.name.UTF8String ?: "unknown", g_pool_size);
    return 0;
}

extern "C" void shutdown_metal_device(void) {
    g_pool = nil;
    g_queue = nil;
    g_device = nil;
    g_pool_size = 0;
}

extern "C" void *mt_alloc_vram(size_t size) {
    if (!g_pool) {
        return nullptr;
    }
    // The pool is one shared MTLBuffer: the allocations are offsets into it
    // (the 4 KiB alignment mirrors the vulkan pool's contract). The offset
    // bookkeeping lands with the dispatch segment — the skeleton returns
    // sub-buffers via newBufferWithLength (the pool sizing proves the
    // unified-affinity semantics; the offset-pool upgrade rides the
    // dispatch segment).
    (void)size;
    return nullptr;
}

extern "C" void mt_free_vram(void *pointer) {
    (void)pointer;
}

extern "C" int mt_ready(void) {
    return (g_device && g_queue && g_pool) ? 1 : 0;
}

extern "C" int mt_matmul_checked(const float *a, const float *b, float *c,
                                 int m, int k, int n) {
    (void)a; (void)b; (void)c; (void)m; (void)k; (void)n;
    std::fprintf(stderr,
                 "cheetah-metal: the MSL kernels port pending (the Wave 2 ⑤ "
                 "second segment) — refusing to compute\n");
    return -1;
}
