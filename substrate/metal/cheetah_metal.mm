// cheetah_metal.mm — the Metal substrate (2.1.0 Wave 2 ⑤/⑥). The
// Objective-C++ implementation of the pure-C surface in cheetah_metal.h:
// the device/command-queue lifecycle, the shared-mode pool (the Ant-UMA
// affinity), and the dispatch — the MSL kernels compile at RUNTIME
// (makeLibraryWithSource; every Mac ships the compiler — the decided
// design; no build-time xcrun dependency). Segment 3 wired the shared-ops
// catalog (shared_op) and the quantized matmul family alongside the
// matmul/gemv entries; segment 4 completed the shared catalog's
// attention/KV family (ops 4/20/21/22 ride the same `shared_op` entry) and
// added the custom-shader entry (mt_custom_op_checked — the custom MSL
// loads through the same library path and dispatches through the same
// marshalling, resolved by kernel name); the sources live in the .metal
// files (the Rust side embeds them with include_str! and passes them to
// mt_load_library).
//
// The containment pattern: the Objective-C lives HERE (like the Vulkan
// calls live in cheetah_vulkan.c) — the header and the Rust side stay
// clean of it.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <mach/mach.h>

#include "cheetah_metal.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <thread>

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
// The compiled-source cache: the redundant load-per-test pattern dedupes
// by content (the MSL compiles cost seconds each on the paravirtual
// device — the 25-minute timeout was pure recompilation).
NSMutableDictionary<NSString *, id<MTLLibrary>> *g_loaded_sources = nil;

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
/// .metal file contents, NOT NUL-terminated — `length` is the exact byte
/// count) into the library set. The length-based NSString construction is
/// the contract: a C-string read would run past the Rust &str's bytes into
/// the adjacent .rodata and compile whichever shaders (and Rust literals)
/// happen to live there — the first macOS leg's heap-bleed compile, where
/// one load silently swallowed all four shader sources plus the test
/// strings.
///
/// The redundant loads dedupe by source content: the established
/// load-per-test pattern re-compiles the same four sources dozens of
/// times, and each newLibraryWithSource costs seconds on the CI's
/// paravirtual device — the 25-minute timeout was pure recompilation.
/// Returns 0 on success (including the cached hit).
extern "C" int mt_load_library(const char *source, size_t length) {
    if (!g_device) {
        std::fprintf(stderr, "cheetah-metal: mt_load_library before the device init\n");
        return -1;
    }
    if (!g_libraries) {
        g_libraries = [NSMutableArray new];
    }
    if (!g_loaded_sources) {
        g_loaded_sources = [NSMutableDictionary new];
    }
    NSString *ns_source = [[NSString alloc]
        initWithBytes:source
               length:static_cast<NSUInteger>(length)
             encoding:NSUTF8StringEncoding];
    if (!ns_source) {
        std::fprintf(stderr, "cheetah-metal: the MSL source is not valid UTF-8\n");
        return -1;
    }
    if (g_loaded_sources[ns_source]) {
        return 0; // the same source compiled earlier in this process — cached
    }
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
    g_loaded_sources[ns_source] = library;
    std::fprintf(stderr, "cheetah-metal: the library loaded (%lu total)\n",
                 static_cast<unsigned long>(g_libraries.count));
    return 0;
}

/// The plain-matmul dispatch (matmul_f32 / matmul_bf16 and, with the
/// quantized kernel names, matmul_q8/q4/q6_msl — the same 4-word push
/// block: slot 4 is transpose_b for the plain kernels, row_bytes for the
/// quantized ones, exactly the push-constant slots the GLSL shaders
/// receive). The transient buffers ride the shared pool's semantics, the
/// 16×16 threadgroups mirror the GLSL's local_size (gid.x = column,
/// gid.y = row — the dispatch order the .comp's vkCmdDispatch uses), the
/// completion is synchronous (the v0; the async batching rides later).
/// Returns 0 on success, -1 on any failure.
int dispatch_matmul(NSString *function,
                    const float *a, const void *b, float *c,
                    int m, int k, int n, uint32_t word4, size_t b_bytes,
                    id<MTLBuffer> resident_b) {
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
    // The resident weight (mt_alloc_vram's shared-mode buffer) binds WITHOUT
    // a copy — the Ant residency's whole point; nil falls back to the
    // per-call host upload the checked entries use.
    id<MTLBuffer> buffer_b = resident_b;
    if (!buffer_b) {
        buffer_b = [g_device newBufferWithBytes:b length:static_cast<NSUInteger>(b_bytes)
                                       options:MTLResourceStorageModeShared];
    }
    id<MTLBuffer> buffer_c =
        [g_device newBufferWithLength:static_cast<NSUInteger>(m) * n * sizeof(float)
                              options:MTLResourceStorageModeShared];
    if (!buffer_a || !buffer_b || !buffer_c) {
        std::fprintf(stderr, "cheetah-metal: the transient buffers failed\n");
        return -1;
    }
    uint32_t dimensions[4] = {static_cast<uint32_t>(m), static_cast<uint32_t>(k),
                              static_cast<uint32_t>(n), word4};
    id<MTLCommandBuffer> command = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer_a offset:0 atIndex:0];
    [encoder setBuffer:buffer_b offset:0 atIndex:1];
    [encoder setBuffer:buffer_c offset:0 atIndex:2];
    [encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
    // The 16×16 threadgroups mirror the GLSL's local_size exactly: the
    // kernel maps gid.x → column and gid.y → row, so x spans n and y spans m.
    MTLSize threadgroups = MTLSizeMake((n + 15) / 16, (m + 15) / 16, 1);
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

/// The GEMV dispatch (m == 1, one thread per output column): the 5-word
/// Dimensions block (transpose_b + row_bytes — see gemv.metal) and the
/// 64-thread 1-D threadgroups mirroring the gemv .comp's local_size_x.
int dispatch_gemv(NSString *function,
                  const float *a, const void *b, float *c,
                  int k, int n, uint32_t transpose_b, uint32_t row_bytes,
                  size_t b_bytes, id<MTLBuffer> resident_b) {
    if (!g_device || !g_queue) {
        std::fprintf(stderr, "cheetah-metal: not initialized\n");
        return -1;
    }
    id<MTLComputePipelineState> pipeline = pipeline_for(function);
    if (!pipeline) {
        return -1;
    }
    id<MTLBuffer> buffer_a =
        [g_device newBufferWithBytes:a length:static_cast<NSUInteger>(k) * sizeof(float)
                             options:MTLResourceStorageModeShared];
    // The resident weight binds without a copy (see dispatch_matmul).
    id<MTLBuffer> buffer_b = resident_b;
    if (!buffer_b) {
        buffer_b = [g_device newBufferWithBytes:b length:static_cast<NSUInteger>(b_bytes)
                                       options:MTLResourceStorageModeShared];
    }
    id<MTLBuffer> buffer_c =
        [g_device newBufferWithLength:static_cast<NSUInteger>(n) * sizeof(float)
                              options:MTLResourceStorageModeShared];
    if (!buffer_a || !buffer_b || !buffer_c) {
        std::fprintf(stderr, "cheetah-metal: the transient buffers failed\n");
        return -1;
    }
    uint32_t dimensions[5] = {/*m*/ 1u, static_cast<uint32_t>(k),
                              static_cast<uint32_t>(n), transpose_b, row_bytes};
    id<MTLCommandBuffer> command = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:buffer_a offset:0 atIndex:0];
    [encoder setBuffer:buffer_b offset:0 atIndex:1];
    [encoder setBuffer:buffer_c offset:0 atIndex:2];
    [encoder setBytes:&dimensions length:sizeof(dimensions) atIndex:3];
    MTLSize threadgroups = MTLSizeMake((n + 63) / 64, 1, 1);
    MTLSize threads = MTLSizeMake(64, 1, 1);
    [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads];
    [encoder endEncoding];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "cheetah-metal: the dispatch failed (%lu)\n",
                     static_cast<unsigned long>(command.status));
        return -1;
    }
    memcpy(c, buffer_c.contents, static_cast<size_t>(n) * sizeof(float));
    return 0;
}

/// The shared-ops catalog dispatch body (shared_ops.metal and the custom-op
/// MSLs — both follow the same 5-buffer / 8-push-word ABI): resolved by the
/// kernel NAME across the loaded libraries, so the built-in `shared_op`
/// entry and the custom-shader entries (mt_custom_op_checked) share one
/// marshalling. A slot may be bound as both a source and a destination (the
/// recurrent state in conv1d_step / gated_delta_step): the upload carries
/// the host contents in and the post-wait copy preserves them out. A slot
/// with a zero byte size stays unbound (the kernel never touches it for
/// that op). The 64-thread 1-D threadgroups mirror the .comp's
/// local_size_x. Returns 0 on success, -1 on any failure.
int dispatch_shared_op_pipeline(NSString *function,
                                const uint32_t *params,
                                const void *const *sources,
                                void *const *destinations,
                                const size_t *byte_sizes,
                                size_t threads,
                                id<MTLBuffer> const *resident) {
    if (!g_device || !g_queue) {
        std::fprintf(stderr, "cheetah-metal: not initialized\n");
        return -1;
    }
    if (threads == 0) {
        return 0; // no invocations: nothing to compute, nothing to copy back
    }
    id<MTLComputePipelineState> pipeline = pipeline_for(function);
    if (!pipeline) {
        return -1;
    }
    id<MTLBuffer> buffers[5] = {nil, nil, nil, nil, nil};
    for (int slot = 0; slot < 5; ++slot) {
        if (byte_sizes[slot] == 0) {
            continue; // unbound slot (the engine leaves it null/empty)
        }
        if (resident && resident[slot]) {
            // The resident binding (the Ant residency): the weight/table
            // buffer binds in place — no per-call copy (the embedding
            // table's 519 MiB per-token upload was the jetsam kill).
            buffers[slot] = resident[slot];
            continue;
        }
        if (sources[slot]) {
            buffers[slot] =
                [g_device newBufferWithBytes:sources[slot]
                                      length:static_cast<NSUInteger>(byte_sizes[slot])
                                     options:MTLResourceStorageModeShared];
        } else if (destinations[slot]) {
            buffers[slot] =
                [g_device newBufferWithLength:static_cast<NSUInteger>(byte_sizes[slot])
                                      options:MTLResourceStorageModeShared];
            if (buffers[slot]) {
                // Shared-mode buffers arrive uninitialized; the zero fill
                // mirrors the vulkan dispatcher's memset so an op that never
                // writes a tail slot still reads back deterministic bytes.
                memset(buffers[slot].contents, 0, byte_sizes[slot]);
            }
        }
        if (!buffers[slot]) {
            std::fprintf(stderr, "cheetah-metal: the slot %d buffer failed\n", slot);
            return -1;
        }
    }
    id<MTLCommandBuffer> command = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    for (int slot = 0; slot < 5; ++slot) {
        [encoder setBuffer:buffers[slot] offset:0 atIndex:slot];
    }
    [encoder setBytes:params length:8 * sizeof(uint32_t) atIndex:5];
    MTLSize threadgroups = MTLSizeMake((threads + 63) / 64, 1, 1);
    MTLSize threads_per_group = MTLSizeMake(64, 1, 1);
    [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads_per_group];
    [encoder endEncoding];
    // The hang detection (the paravirtual device's first-dispatch hang):
    // the completion flag + the 10-second poll — a hung execution errors
    // with the shape instead of waiting forever.
    static std::atomic<bool> done_flag;
    done_flag.store(false);
    __block id<MTLCommandBuffer> cb = command;
    [command addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        done_flag.store(true);
        (void)finished;
        (void)cb;
    }];
    std::fprintf(stderr, "cheetah-metal: the dispatch submitted (%lu groups x 64 threads, %zu invocations, the pipeline '%s')\n",
                 static_cast<unsigned long>(threadgroups.width), threads,
                 function.UTF8String ?: "?");
    int waited_ms = 0;
    while (!done_flag.load() && waited_ms < 10000) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        waited_ms += 50;
    }
    if (!done_flag.load()) {
        std::fprintf(stderr, "cheetah-metal: the dispatch HUNG (no completion in 10s) — the paravirtual compute or the kernel\n");
        return -2;
    }
    if (command.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "cheetah-metal: the dispatch failed (%lu)\n",
                     static_cast<unsigned long>(command.status));
        return -1;
    }
    for (int slot = 0; slot < 5; ++slot) {
        if (destinations[slot] && byte_sizes[slot] != 0) {
            memcpy(destinations[slot], buffers[slot].contents, byte_sizes[slot]);
        }
    }
    return 0;
}

/// The quantized weight's padded per-row payload stride, derived from the
/// buffer size the caller passes: the layout is a head of `n` f32 row
/// scales (4n bytes) followed by `n` payload rows of `row_bytes` bytes, so
/// row_bytes = (b_bytes - 4n) / n. Deriving it here (instead of
/// recomputing the per-format formulas) keeps the dispatch in sync with
/// whatever packer produced the buffer — the same layout contract
/// PrecisionBuffer::row_bytes serves on the Rust side. Returns 0 and
/// reports when the size does not decompose that way.
int quant_row_bytes(int n, size_t b_bytes, uint32_t *row_bytes_out) {
    size_t head = static_cast<size_t>(n) * 4;
    if (n <= 0 || b_bytes < head || (b_bytes - head) % static_cast<size_t>(n) != 0) {
        std::fprintf(stderr, "cheetah-metal: the quantized buffer size %zu does not "
                     "decompose into a %d-row scale head plus padded rows\n",
                     b_bytes, n);
        return -1;
    }
    *row_bytes_out = static_cast<uint32_t>((b_bytes - head) / static_cast<size_t>(n));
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
    g_libraries = nil;
    g_pipelines = nil;
    g_loaded_sources = nil;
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

extern "C" void mt_vram_write(void *pointer, const void *bytes, size_t length) {
    if (!pointer || !bytes) {
        return;
    }
    // The handle is the MTLBuffer OBJECT — the contents pointer lives one
    // bridge away. Writing through the object pointer directly corrupts the
    // ObjC header (the first e2e's segfault: the executor's weight upload).
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)pointer;
    if (length > static_cast<size_t>(buffer.length)) {
        std::fprintf(stderr, "cheetah-metal: the vram write of %zu bytes exceeds the buffer's %lu\n",
                     length, static_cast<unsigned long>(buffer.length));
        return;
    }
    memcpy(buffer.contents, bytes, length);
}

extern "C" void mt_free_vram(void *pointer) {
    if (pointer) {
        id<MTLBuffer> buffer = (__bridge_transfer id<MTLBuffer>)pointer;
        (void)buffer; // the ARC releases
    }
}

extern "C" uint64_t mt_os_available_memory(void) {
    // The Ant-UMA budget hook's macOS source. os_proc_available_memory is
    // marked UNAVAILABLE on macOS in the current SDKs (the jetsam model is
    // iOS's — the first macOS leg caught it) — the Mach equivalent computes
    // the same quantity: the free + inactive + purgeable pages the kernel
    // reclaims before the process feels pressure.
    mach_port_t host = mach_host_self();
    vm_statistics64_data_t vmstat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vmstat),
                          &count) != KERN_SUCCESS) {
        return 0;
    }
    vm_size_t page = 0;
    host_page_size(host, &page);
    return (static_cast<uint64_t>(vmstat.free_count)
            + static_cast<uint64_t>(vmstat.inactive_count)
            + static_cast<uint64_t>(vmstat.purgeable_count))
           * static_cast<uint64_t>(page);
}

extern "C" int mt_ready(void) {
    return (g_device && g_queue && g_pool) ? 1 : 0;
}

extern "C" int mt_matmul_checked(const float *a, const float *b, float *c,
                                 int m, int k, int n) {
    // The b side: F32 row-major, the transpose handled by the kernel's
    // b_index selection (the GLSL verbatim).
    return dispatch_matmul(@"matmul_f32", a, b, c, m, k, n,
                           /*transpose_b*/ 0,
                           static_cast<size_t>(k) * n * sizeof(float), nil);
}

extern "C" int mt_matmul_bf16_checked(const float *a, const uint16_t *b,
                                      float *c, int m, int k, int n) {
    // The packed-lanes B side: transpose_b bit 1 selects the bf16 decode,
    // bit 0 the transposed layout (the kernel reads the 16-bit lanes).
    return dispatch_matmul(@"matmul_bf16", a, b, c, m, k, n,
                           /*transpose_b*/ 1,
                           static_cast<size_t>(k) * n * sizeof(uint16_t), nil);
}

extern "C" int mt_gemv_checked(const float *a, const void *b, float *c,
                               int k, int n, size_t b_bytes,
                               const char *kernel_name) {
    NSString *function = [NSString stringWithUTF8String:kernel_name];
    // The quantized gemv variants (gemv_q8/q4/q6_msl) read the padded
    // per-row payload stride from the Dimensions block; the plain f32/bf16
    // kernels ignore it. Derived from the buffer size (see quant_row_bytes).
    uint32_t row_bytes = 0;
    if ([function containsString:@"_q"] &&
        quant_row_bytes(n, b_bytes, &row_bytes) != 0) {
        return -1;
    }
    return dispatch_gemv(function, a, b, c, k, n, /*transpose_b*/ 0,
                         row_bytes, b_bytes, nil);
}

extern "C" int mt_gemv_resident_checked(const void *weight, const float *a,
                                        float *c, int k, int n,
                                        uint32_t row_bytes,
                                        const char *kernel_name) {
    if (!weight) {
        std::fprintf(stderr, "cheetah-metal: the resident gemv needs a weight "
                             "buffer (mt_alloc_vram)\n");
        return -1;
    }
    NSString *function = [NSString stringWithUTF8String:kernel_name];
    // The resident path: the weight buffer binds in place (no per-call
    // copy); the caller owns its lifetime (mt_free_vram on eviction) and
    // derives row_bytes from the format (0 for the plain precisions).
    return dispatch_gemv(function, a, nullptr, c, k, n, /*transpose_b*/ 0,
                         row_bytes, 0, (__bridge id<MTLBuffer>)weight);
}

extern "C" int mt_matmul_quant_checked(const float *a, const void *b, float *c,
                                       int m, int k, int n, size_t b_bytes,
                                       const char *kernel_name) {
    // The quantized matmul family (matmul_q8/q4/q6_msl), kernel-name-routed
    // like the gemv entry. The 4-word push block carries row_bytes in the
    // slot the plain kernels use for transpose_b.
    uint32_t row_bytes = 0;
    if (quant_row_bytes(n, b_bytes, &row_bytes) != 0) {
        return -1;
    }
    return dispatch_matmul([NSString stringWithUTF8String:kernel_name],
                           a, b, c, m, k, n, row_bytes, b_bytes, nil);
}

extern "C" int mt_matmul_resident_checked(const void *weight, const float *a,
                                          float *c, int m, int k, int n,
                                          uint32_t word4,
                                          const char *kernel_name) {
    if (!weight) {
        std::fprintf(stderr, "cheetah-metal: the resident matmul needs a "
                             "weight buffer (mt_alloc_vram)\n");
        return -1;
    }
    // The resident path (see mt_gemv_resident_checked): word4 carries what
    // the kernel's 4th dimension slot reads (row_bytes for the quantized
    // family, transpose_b for the plain ones).
    return dispatch_matmul([NSString stringWithUTF8String:kernel_name], a,
                           nullptr, c, m, k, n, word4, 0,
                           (__bridge id<MTLBuffer>)weight);
}

extern "C" int mt_shared_op_checked(const uint32_t *params,
                                    const void *const *sources,
                                    void *const *destinations,
                                    const size_t *byte_sizes,
                                    size_t threads) {
    return dispatch_shared_op_pipeline(@"shared_op", params, sources,
                                       destinations, byte_sizes, threads,
                                       nullptr);
}

/// The resident-binding variant: `resident[5]` carries the nullable
/// mt_alloc_vram handles bound IN PLACE of the per-slot transient uploads —
/// the embedding table / the KV cache class of buffers (the megabyte-scale
/// per-call uploads were the jetsam kill on the VM). The null slots fall
/// back to the per-call uploads.
extern "C" int mt_shared_op_resident_checked(
    const void *const *resident,
    const uint32_t *params,
    const void *const *sources,
    void *const *destinations,
    const size_t *byte_sizes,
    size_t threads) {
    id<MTLBuffer> bound[5];
    for (int slot = 0; slot < 5; ++slot) {
        bound[slot] = resident[slot]
            ? (__bridge id<MTLBuffer>)resident[slot]
            : nil;
    }
    return dispatch_shared_op_pipeline(@"shared_op", params, sources,
                                       destinations, byte_sizes, threads,
                                       bound);
}

extern "C" int mt_custom_op_checked(const char *source, size_t source_length,
                                    const char *kernel_name,
                                    const uint32_t *params,
                                    const void *const *sources,
                                    void *const *destinations,
                                    const size_t *byte_sizes,
                                    size_t threads) {
    if (!source || !source_length || !kernel_name) {
        std::fprintf(stderr, "cheetah-metal: the custom op needs a source, "
                             "its length and a kernel name\n");
        return -1;
    }
    // The custom MSL rides the same library path as the built-in sources
    // (newLibraryWithSource into the shared set) — the pipeline resolution
    // then finds the entry by name across libraries. The dispatch itself is
    // the shared-ops body verbatim (the custom shaders follow its ABI).
    if (mt_load_library(source, source_length) != 0) {
        return -1;
    }
    return dispatch_shared_op_pipeline([NSString stringWithUTF8String:kernel_name],
                                       params, sources, destinations,
                                       byte_sizes, threads, nullptr);
}
