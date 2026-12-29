#ifndef CHEETAH_METAL_H
#define CHEETAH_METAL_H

/* The Metal substrate (2.1.0 Wave 2 ⑤ — the SKELETON segment): the pure-C
 * surface mirroring cheetah_vulkan.h's contract, with Metal handles as
 * void* (the ABI stays C; the Objective-C++ implementation lives in
 * cheetah_metal.mm — the same containment pattern as the Vulkan calls in
 * cheetah_vulkan.c). The unified-memory semantics: MTLStorageModeShared is
 * the Ant-UMA affinity — one physical pool serving the GPU and the host.
 *
 * The math entry points in this SKELETON segment return -1 with a clean
 * stderr message (the MSL kernels port is the second segment) — a clean
 * error, never a silent wrong result. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 0 on success and -1 on failure. The pool defaults to 800 MiB;
 * CHEETAH_VRAM_POOL_SIZE may override it with a positive byte count.
 * The buffers are MTLStorageModeShared — the unified-affinity semantics. */
int init_metal_device(void);
void shutdown_metal_device(void);

/* Allocations are shared-mode MTLBuffer storage. A null return indicates
 * failure. Free only after submitted GPU work has finished. */
void *mt_alloc_vram(size_t size);
void mt_free_vram(void *pointer);

/* The readiness probe: 1 when the device and the pool are up, 0 otherwise.
 * The math entry points refuse (returning -1) until this reports 1 AND
 * the MSL kernels port lands. */
int mt_ready(void);

/* Computes row-major C[M,N] = A[M,K] * B[K,N]. REAL (the segment 2
 * dispatch): the MSL kernel compiles at runtime (makeLibrary), the
 * transient buffers ride the shared pool's semantics, the dispatch is
 * synchronous (waitUntilCompleted — the v0; the async batching rides
 * later). Returns 0 on success, -1 on any failure (c is unchanged). */
int mt_matmul_checked(const float *a, const float *b, float *c,
                      int m, int k, int n);
/* Same operation with a row-major BF16 matrix B (the uint16 lanes are the
 * bf16 payloads — the same contract as vk_matmul_bf16_checked). */
int mt_matmul_bf16_checked(const float *a, const uint16_t *b, float *c,
                           int m, int k, int n);
/* The GEMV (m == 1, the decode path): one entry covering the 5 kernel
 * variants via the kernel name (gemv_f32_msl / gemv_bf16_msl / gemv_q8_msl
 * / gemv_q4_msl / gemv_q6_msl). b_bytes = the B buffer's byte size (the
 * dtype-dependent: 4×k·n for F32, 2×k·n for the packed lanes). */
int mt_gemv_checked(const float *a, const void *b, float *c,
                    int k, int n, size_t b_bytes, const char *kernel_name);

#ifdef __cplusplus
}
#endif

#endif /* CHEETAH_METAL_H */
