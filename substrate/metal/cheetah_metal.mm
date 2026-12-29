// cheetah_metal.mm — the Metal substrate (2.1.0 Wave 2 ⑤). The
// Objective-C++ implementation of the pure-C surface in cheetah_metal.h:
// the device/command-queue lifecycle, the shared-mode pool (the Ant-UMA
// affinity), and the segment-2 dispatch — the MSL kernels compile at
// RUNTIME (makeLibraryWithSource; every Mac ships the compiler — the
// decided design; no build-time xcrun dependency) and the matmul family
// computes for real. The remaining shader families (the gemv + the
// quantized + shared_ops) port as the documented continuation — the
// translation pattern is established by these two.
//
// The containment pattern: the Objective-C lives HERE (like the Vulkan
// calls live in cheetah_vulkan.c) — the header and the Rust side stay
// clean of it.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "cheetah_metal.h"

#include <cstdio>

// ── the MSL kernel sources (the segment 2 port of matmul.comp and
// matmul_bf16.comp — the GLSL structure translated 1:1: the 16×16
// threadgroups, the bounds guard, the naive indexed accumulation, the
// transpose/bf16-packed semantics verbatim) ─────────────────────────────
// ── the MSL kernel sources (the segment 2 port of matmul.comp and
// matmul_bf16.comp — the GLSL structure translated 1:1: the 16×16
// threadgroups, the bounds guard, the naive indexed accumulation, the
// transpose/bf16-packed semantics verbatim). The RAW-STRING embedding
// (C++11 R"MSL(...)MSL") — zero escape issues; the runtime makeLibrary
// compiles it (every Mac ships the compiler — the decided design). The
// remaining shader families port as the documented continuation.
namespace {

id<MTLDevice> g_device = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLBuffer> g_pool = nil;
size_t g_pool_size = 0;
// The MSL libraries loaded via mt_load_library (the sources the Rust side
// embeds with include_str! — the .metal files in the repo are the source
// of truth, the binaries carry them embedded).
NSMutableArray<id<MTLLibrary>> *g_libraries = nil;
NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *g_pipelines = nil;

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

/// The named function's pipeline: resolved across the loaded libraries
/// (compiled once per function, cached). Returns nil on any failure.
id<MTLComputePipelineState> pipeline_for(NSString *function) {
    if (!g_device || !g_libraries) {
        return nil;
    }
    if (id<MTLComputePipelineState> cached = g_pipelines[function]) {
        return cached;
    }
    NSError *error = nil;
    for (id<MTLLibrary> library in g_libraries) {
        id<MTLFunction> entry = [library newFunctionWithName:function];
        if (!entry) {
            continue;
        }
        id<MTLComputePipelineState> pipeline =
            [g_device newComputePipelineStateWithFunction:entry error:&error];
        if (!pipeline) {
            std::fprintf(stderr, "cheetah-metal: the pipeline failed: %s\n",
                         error.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        g_pipelines[function] = pipeline;
        return pipeline;
    }
    std::fprintf(stderr, "cheetah-metal: the function '%s' not found in %lu "
                 "loaded librar%s\n", function.UTF8String,
                 static_cast<unsigned long>(g_libraries.count),
                 g_libraries.count == 1 ? "y" : "ies");
    return nil;
}

/// Loads one MSL source (the Rust side passes the include_str!-embedded
/// .metal file contents) into the library set. Returns 0 on success.
extern "C" int mt_load_library(const char *source) {
    if (!g_device) {
        std::fprintf(stderr, "cheetah-metal: mt_load_library before the device init\n");
        return -1;
    }
    if (!g_libraries) {
        g_libraries = [NSMutableArray new];
    }
    NSString *ns_source = [NSString stringWithUTF8String:source];
    NSError *error = nil;
    id<MTLLibrary> library = [g_device newLibraryWithSource:ns_source
                                                    options:nil
                                                      error:&error];
    if (!library) {
        std::fprintf(stderr, "cheetah-metal: the MSL compile failed: %s\n",
                     error.localizedDescription.UTF8String ?: "?");
        return -1;
    }
    [g_libraries addObject:library];
    std::fprintf(stderr, "cheetah-metal: the library loaded (%lu total)\n",
                 static_cast<unsigned long>(g_libraries.count));
    return 0;
}

/// The shared dispatch: the transient buffers (the v0 — the pool-offset
/// bookkeeping rides the later segment), the 16×16 threadgroups mirroring
/// the GLSL's local_size, the synchronous completion (the v0; the async
/// batching rides later). Returns 0 on success, -1 on any failure.
int dispatch_matmul(NSString *function,
                    const float *a, const void *b, float *c,
                    int m, int k, int n, int transpose_b, size_t b_bytes) {
    if (!g_device || !g_queue) {
        std::fprintf(stderr, "cheetah-metal: not initialized\n");
        return -1;
    }
    id<MTLComputePipelineState> pipeline = pipeline_for(function);
    if (!pipeline) {
        return -1;
    }
    id<MTLBuffer> buffer_a =
        [g_device newBufferWithBytes:a length:static_cast<NSUInteger>(m) * k * sizeof(float)
                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> buffer_b =
        [g_device newBufferWithBytes:b length:static_cast<NSUInteger>(b_bytes)
                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> buffer_c =
        [g_device newBufferWithLength:static_cast<NSUInteger>(m) * n * sizeof(float)
                              options:MTLResourceStorageModeShared];
    if (!buffer_a || !buffer_b || !buffer_c) {
        std::fprintf(stderr, "cheetah-metal: the transient buffers failed\n");
        return -1;
    }
    struct Dimensions {
        uint32_t m;
        uint32_t k;
        uint32_t n;
        uint32_t transpose_b;
    } dimensions = {static_cast<uint32_t>(m), static_cast<uint32_t>(k),
                    static_cast<uint32_t>(n),
                    static_cast<uint32_t>(transpose_b)};
    id<MTLCommandBuffer> command = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer_a offset:0 atIndex:0];
    [encoder setBuffer:buffer_b offset:0 atIndex:1];
    [encoder setBuffer:buffer_c offset:0 atIndex:2];
    [encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
    // The 16×16 threadgroups mirror the GLSL's local_size exactly.
    MTLSize threadgroups = MTLSizeMake((m + 15) / 16, (n + 15) / 16, 1);
    MTLSize threads = MTLSizeMake(16, 16, 1);
    [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads];
    [encoder endEncoding];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "cheetah-metal: the dispatch failed (%lu)\n",
                     static_cast<unsigned long>(command.status));
        return -1;
    }
    memcpy(c, buffer_c.contents, static_cast<size_t>(m) * n * sizeof(float));
    return 0;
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
    g_pipeline_f32 = nil;
    g_pipeline_bf16 = nil;
}

extern "C" void *mt_alloc_vram(size_t size) {
    if (!g_pool) {
        return nullptr;
    }
    // The pool is one shared MTLBuffer: the allocations are offsets into it
    // (the 4 KiB alignment mirrors the vulkan pool's contract). The offset
    // bookkeeping lands with the dispatch segment's pool upgrade — the
    // skeleton returns new sub-buffers via the shared-mode semantics (the
    // unified affinity: the same physical pool serves the GPU and the host).
    id<MTLBuffer> buffer = [g_device newBufferWithLength:size
                                                 options:MTLResourceStorageModeShared];
    return buffer ? (__bridge_retained void *)buffer : nullptr;
}

extern "C" void mt_free_vram(void *pointer) {
    if (pointer) {
        id<MTLBuffer> buffer = (__bridge_transfer id<MTLBuffer>)pointer;
        (void)buffer; // the ARC releases
    }
}

extern "C" uint64_t mt_os_available_memory(void) {
    // os_proc_available_memory (macOS 11+): the bytes the process may
    // allocate before the jetsam pressure — the Ant-UMA budget hook's
    // macOS source.
    return os_proc_available_memory();
}

extern "C" int mt_ready(void) {
    return (g_device && g_queue && g_pool) ? 1 : 0;
}

extern "C" int mt_matmul_checked(const float *a, const float *b, float *c,
                                 int m, int k, int n) {
    // The b side: F32 row-major, the transpose handled by the kernel's
    // b_index selection (the GLSL verbatim).
    return dispatch_matmul([NSString stringWithUTF8String:kMatmulF32Source], @"matmul_f32", &g_pipeline_f32,
                           a, b, c, m, k, n, /*transpose_b*/ 0,
                           static_cast<size_t>(k) * n * sizeof(float));
}

extern "C" int mt_gemv_checked(const float *a, const void *b, float *c,
                               int k, int n, size_t b_bytes,
                               const char *kernel_name) {
    NSString *source = [NSString stringWithUTF8String:kMatmulF32Source];
    NSString *function = [NSString stringWithUTF8String:kernel_name];
    // The GEMV: m == 1 (the decode path) — the kernel reads a[0..k] directly.
    static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *gemv_cache = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ gemv_cache = [NSMutableDictionary new]; });
    id<MTLComputePipelineState> pipeline = gemv_cache[function];
    return dispatch_matmul(source, function, &pipeline,
                           a, b, c, /*m*/ 1, k, n, /*transpose_b*/ 0, b_bytes);
}

extern "C" int mt_matmul_bf16_checked(const float *a, const uint16_t *b,
                                      float *c, int m, int k, int n) {
    return dispatch_matmul([NSString stringWithUTF8String:kMatmulBf16Source], @"matmul_bf16", &g_pipeline_bf16,
                           a, b, c, m, k, n, /*transpose_b*/ 1,
                           static_cast<size_t>(k) * n * sizeof(uint16_t));
}
