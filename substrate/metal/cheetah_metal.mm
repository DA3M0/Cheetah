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
static NSString *const kMatmulF32Source = @"\
#include <metal_stdlib>\n\
using namespace metal;\n\
\n\
struct Dimensions {\n\
    uint m;\n\
    uint k;\n\
    uint n;\n\
    uint transpose_b;\n\
};\n\
\n\
kernel void matmul_f32(device const float* a [[buffer(0)]],\n\
                       device const float* b [[buffer(1)]],\n\
                       device float* c [[buffer(2)]],\n\
                       constant Dimensions& dimensions [[buffer(3)]],\n\
                       uint2 gid [[thread_position_in_grid]]) {\n\
    uint row = gid.y;\n\
    uint column = gid.x;\n\
    if (row >= dimensions.m || column >= dimensions.n) {\n\
        return;\n\
    }\n\
    float sum = 0.0;\n\
    for (uint index = 0; index < dimensions.k; ++index) {\n\
        uint b_index = dimensions.transpose_b == 0u\n\
                           ? index * dimensions.n + column\n\
                           : column * dimensions.k + index;\n\
        sum += a[row * dimensions.k + index] * b[b_index];\n\
    }\n\
    c[row * dimensions.n + column] = sum;\n\
}\n";

static NSString *const kMatmulBf16Source = @"\
#include <metal_stdlib>\n\
using namespace metal;\n\
\n\
struct Dimensions {\n\
    uint m;\n\
    uint k;\n\
    uint n;\n\
    uint transpose_b;\n\
};\n\
\n\
// The GLSL load_bf16 translated: the packed uint read, the component
// select, the bf16<<16 bit-cast (and the FP16-packed variant for the
// transpose_b bit 2 — as_type<half2> mirrors unpackHalf2x16 exactly).\n\
static inline float load_bf16(device const uint* b, uint index,\n\
                              constant Dimensions& dimensions) {\n\
    uint packed = b[index >> 1];\n\
    uint component = index & 1u;\n\
    if ((dimensions.transpose_b & 2u) != 0u) {\n\
        half2 half_values = as_type<half2>(packed);\n\
        return component == 0u ? float(half_values.x) : float(half_values.y);\n\
    }\n\
    uint value = component == 0u ? (packed & 0xffffu) : (packed >> 16u);\n\
    return as_type<float>(value << 16u);\n\
}\n\
\n\
kernel void matmul_bf16(device const float* a [[buffer(0)]],\n\
                        device const uint* b [[buffer(1)]],\n\
                        device float* c [[buffer(2)]],\n\
                        constant Dimensions& dimensions [[buffer(3)]],\n\
                        uint2 gid [[thread_position_in_grid]]) {\n\
    uint row = gid.y;\n\
    uint column = gid.x;\n\
    if (row >= dimensions.m || column >= dimensions.n) {\n\
        return;\n\
    }\n\
    float sum = 0.0;\n\
    for (uint index = 0; index < dimensions.k; ++index) {\n\
        uint b_index = (dimensions.transpose_b & 1u) == 0u\n\
                           ? index * dimensions.n + column\n\
                           : column * dimensions.k + index;\n\
        sum += a[row * dimensions.k + index] * load_bf16(b, b_index, dimensions);\n\
    }\n\
    c[row * dimensions.n + column] = sum;\n\
}\n";

namespace {

id<MTLDevice> g_device = nil;
id<MTLCommandQueue> g_queue = nil;
id<MTLBuffer> g_pool = nil;
size_t g_pool_size = 0;
id<MTLComputePipelineState> g_pipeline_f32 = nil;
id<MTLComputePipelineState> g_pipeline_bf16 = nil;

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

/// Compiles the MSL source into the named function's pipeline (once —
/// the caller caches). Returns nil on any compile failure (the error
 /// prints to stderr).
id<MTLComputePipelineState> pipeline_for(NSString *source, NSString *function) {
    if (!g_device) {
        return nil;
    }
    NSError *error = nil;
    id<MTLLibrary> library = [g_device newLibraryWithSource:source
                                                    options:nil
                                                      error:&error];
    if (!library) {
        std::fprintf(stderr, "cheetah-metal: the MSL compile failed: %s\n",
                     error.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    id<MTLFunction> function_entry = [library newFunctionWithName:function];
    if (!function_entry) {
        std::fprintf(stderr, "cheetah-metal: the function '%s' not found\n",
                     function.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pipeline =
        [g_device newComputePipelineStateWithFunction:function_entry
                                                error:&error];
    if (!pipeline) {
        std::fprintf(stderr, "cheetah-metal: the pipeline failed: %s\n",
                     error.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    return pipeline;
}

/// The shared dispatch: the transient buffers (the v0 — the pool-offset
/// bookkeeping rides the later segment), the 16×16 threadgroups mirroring
/// the GLSL's local_size, the synchronous completion (the v0; the async
/// batching rides later). Returns 0 on success, -1 on any failure.
int dispatch_matmul(NSString *source, NSString *function,
                    id<MTLComputePipelineState> *pipeline_cache,
                    const float *a, const void *b, float *c,
                    int m, int k, int n, int transpose_b, size_t b_bytes) {
    if (!g_device || !g_queue) {
        std::fprintf(stderr, "cheetah-metal: not initialized\n");
        return -1;
    }
    if (!*pipeline_cache) {
        *pipeline_cache = pipeline_for(source, function);
        if (!*pipeline_cache) {
            return -1;
        }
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
    [encoder setComputePipelineState:*pipeline_cache];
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

extern "C" int mt_ready(void) {
    return (g_device && g_queue && g_pool) ? 1 : 0;
}

extern "C" int mt_matmul_checked(const float *a, const float *b, float *c,
                                 int m, int k, int n) {
    // The b side: F32 row-major, the transpose handled by the kernel's
    // b_index selection (the GLSL verbatim).
    return dispatch_matmul(kMatmulF32Source, @"matmul_f32", &g_pipeline_f32,
                           a, b, c, m, k, n, /*transpose_b*/ 0,
                           static_cast<size_t>(k) * n * sizeof(float));
}

extern "C" int mt_matmul_bf16_checked(const float *a, const uint16_t *b,
                                      float *c, int m, int k, int n) {
    return dispatch_matmul(kMatmulBf16Source, @"matmul_bf16", &g_pipeline_bf16,
                           a, b, c, m, k, n, /*transpose_b*/ 1,
                           static_cast<size_t>(k) * n * sizeof(uint16_t));
}
