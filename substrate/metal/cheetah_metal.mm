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
static const char *const kMatmulF32Source = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Dimensions {
    uint m;
    uint k;
    uint n;
    uint transpose_b;
};

kernel void matmul_f32(device const float* a [[buffer(0)]],
                       device const float* b [[buffer(1)]],
                       device float* c [[buffer(2)]],
                       constant Dimensions& dimensions [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint column = gid.x;
    if (row >= dimensions.m || column >= dimensions.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < dimensions.k; ++index) {
        uint b_index = dimensions.transpose_b == 0u
                           ? index * dimensions.n + column
                           : column * dimensions.k + index;
        sum += a[row * dimensions.k + index] * b[b_index];
    }
    c[row * dimensions.n + column] = sum;
}

// ── gemv_f32_msl (from matmul_gemv_f32.comp) ──
kernel void gemv_f32_msl(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    uint column = [thread_position_in_grid].x;
    if (column >= d.n) {
        return;
    }

    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        uint b_index = d.transpose_b == 0u
                           ? index * d.n + column
                           : column * d.k + index;
        sum += a[index] * b[b_index];
    }
    c[column] = sum;
}


// ── gemv_bf16_msl (from matmul_gemv_bf16.comp) ──
kernel void gemv_bf16_msl(device const float* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
float load_bf16(uint index) {
    uint packed = b[index >> 1];
    uint component = index & 1u;
    if ((d.transpose_b & 2u) != 0u) {
        half2 half_values = as_type<half2>(packed);
        return component == 0u ? float(half_values.x) : float(half_values.y);
    }
    uint value = component == 0u ? (packed & 0xffffu) : (packed >> 16u);
    return as_type<float>(value << 16u);
}
    uint column = [thread_position_in_grid].x;
    if (column >= d.n) {
        return;
    }

    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        uint b_index = (d.transpose_b & 1u) == 0u
                           ? index * d.n + column
                           : column * d.k + index;
        sum += a[index] * load_bf16(b_index);
    }
    c[column] = sum;
}


// ── gemv_q8_msl (from matmul_gemv_q8.comp) ──
kernel void gemv_q8_msl(device const float* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
float load_q8_code(uint row, uint column) {
    uint head = d.n;
    uint packed = q[head + row * (d.row_bytes / 4u) + column / 4u];
    uint shift = (column % 4u) * 8u;
    return float(int(packed << (24u - shift)) >> 24u); // sign-extend the i8 lane
}
    uint column = [thread_position_in_grid].x;
    if (column >= d.n) {
        return;
    }
    // Hoisted: the row scale is one buffer read, not k reads.
    float scale = as_type<float>(q[column]);
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[index] * load_q8_code(column, index);
    }
    c[column] = sum * scale;
}


// ── gemv_q4_msl (from matmul_gemv_q4.comp) ──
kernel void gemv_q4_msl(device const float* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
float load_q4(uint row, uint column) {
    float scale = as_type<float>(q[row]);
    uint head = d.n;
    uint packed = q[head + row * (d.row_bytes / 4u) + column / 8u];
    uint shift = (column % 8u) * 4u;
    uint nibble = (packed >> shift) & 0xFu;
    int quantized = int(nibble >= 8u ? nibble - 16u : nibble); // sign-extend the i4 lane
    return scale * float(quantized);
}
    uint column = [thread_position_in_grid].x;
    if (column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[index] * load_q4(column, index);
    }
    c[column] = sum;
}


// ── gemv_q6_msl (from matmul_gemv_q6.comp) ──
kernel void gemv_q6_msl(device const float* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
float load_q6(uint row, uint column) {
    float scale = as_type<float>(q[row]);
    uint bit_offset = (column / 8u) * 48u + (column % 8u) * 6u;
    uint word_base = d.n + row * (d.row_bytes / 4u);
    uint lo = q[word_base + bit_offset / 32u];
    uint hi = q[word_base + bit_offset / 32u + 1u];
    uint shift = bit_offset % 32u;
    uint window = shift <= 26u ? (lo >> shift)
                               : ((lo >> shift) | (hi << (32u - shift)));
    uint code = window & 0x3Fu;
    int quantized = int(code >= 32u ? code - 64u : code); // sign-extend the i6 lane
    return scale * float(quantized);
}
    uint column = [thread_position_in_grid].x;
    if (column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[index] * load_q6(column, index);
    }
    c[column] = sum;
}


// ── matmul_q8_msl (from matmul_q8.comp) ──
kernel void matmul_q8_msl(device const float* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
float load_q8_code(uint row, uint column) {
    uint head = d.n;
    uint packed = q[head + row * (d.row_bytes / 4u) + column / 4u];
    uint shift = (column % 4u) * 8u;
    return float(int(packed << (24u - shift)) >> 24u); // sign-extend the i8 lane
}
    uint row = [thread_position_in_grid].y;
    uint column = [thread_position_in_grid].x;
    if (row >= d.m || column >= d.n) {
        return;
    }
    // Hoisted: the row scale is one buffer read, not k reads.
    float scale = as_type<float>(q[column]);
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[row * d.k + index] * load_q8_code(column, index);
    }
    c[row * d.n + column] = sum * scale;
}


// ── matmul_q4_msl (from matmul_q4.comp) ──
kernel void matmul_q4_msl(device const float* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
float load_q4(uint row, uint column) {
    float scale = as_type<float>(q[row]);
    uint head = d.n;
    uint packed = q[head + row * (d.row_bytes / 4u) + column / 8u];
    uint shift = (column % 8u) * 4u;
    uint nibble = (packed >> shift) & 0xFu;
    int quantized = int(nibble >= 8u ? nibble - 16u : nibble); // sign-extend the i4 lane
    return scale * float(quantized);
}
    uint row = [thread_position_in_grid].y;
    uint column = [thread_position_in_grid].x;
    if (row >= d.m || column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[row * d.k + index] * load_q4(column, index);
    }
    c[row * d.n + column] = sum;
}


// ── matmul_q6_msl (from matmul_q6.comp) ──
kernel void matmul_q6_msl(device const float* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
float load_q6(uint row, uint column) {
    float scale = as_type<float>(q[row]);
    // The code's absolute bit offset inside the row's payload: 8 codes per
    // 6-byte group, 6 bits per lane.
    uint bit_offset = (column / 8u) * 48u + (column % 8u) * 6u;
    uint word_base = d.n + row * (d.row_bytes / 4u);
    uint lo = q[word_base + bit_offset / 32u];
    // A 6-bit code spans into the next word only above shift 26 (26 + 6 >
    // 32); the row's 4-byte padding guarantees that word exists and the
    // spanning read never crosses into the next row.
    uint hi = q[word_base + bit_offset / 32u + 1u];
    uint shift = bit_offset % 32u;
    uint window = shift <= 26u ? (lo >> shift)
                               : ((lo >> shift) | (hi << (32u - shift)));
    uint code = window & 0x3Fu;
    int quantized = int(code >= 32u ? code - 64u : code); // sign-extend the i6 lane
    return scale * float(quantized);
}
    uint row = [thread_position_in_grid].y;
    uint column = [thread_position_in_grid].x;
    if (row >= d.m || column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[row * d.k + index] * load_q6(column, index);
    }
    c[row * d.n + column] = sum;
}


)MSL";

static const char *const kMatmulBf16Source = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Dimensions {
    uint m;
    uint k;
    uint n;
    uint transpose_b;
};

static inline float load_bf16(device const uint* b, uint index,
                              constant Dimensions& dimensions) {
    uint packed = b[index >> 1];
    uint component = index & 1u;
    if ((dimensions.transpose_b & 2u) != 0u) {
        half2 half_values = as_type<half2>(packed);
        return component == 0u ? float(half_values.x) : float(half_values.y);
    }
    uint value = component == 0u ? (packed & 0xffffu) : (packed >> 16u);
    return as_type<float>(value << 16u);
}

kernel void matmul_bf16(device const float* a [[buffer(0)]],
                        device const uint* b [[buffer(1)]],
                        device float* c [[buffer(2)]],
                        constant Dimensions& dimensions [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint column = gid.x;
    if (row >= dimensions.m || column >= dimensions.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < dimensions.k; ++index) {
        uint b_index = (dimensions.transpose_b & 1u) == 0u
                           ? index * dimensions.n + column
                           : column * dimensions.k + index;
        sum += a[row * dimensions.k + index] * load_bf16(b, b_index, dimensions);
    }
    c[row * dimensions.n + column] = sum;
}
)MSL";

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
