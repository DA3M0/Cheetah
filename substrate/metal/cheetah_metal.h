#ifndef CHEETAH_METAL_H
#define CHEETAH_METAL_H

/* The Metal substrate (2.1.0 Wave 2 ⑤ — the SKELETON segment): the pure-C
 * surface mirroring cheetah_vulkan.h's contract, with Metal handles as
 * void* (the ABI stays C; the Objective-C++ implementation lives in
 * cheetah_metal.mm — the same containment pattern as the Vulkan calls in
 * cheetah_vulkan.c). The unified-memory semantics: MTLStorageModeShared is
 * the Ant-UMA affinity — one physical pool serving the GPU and the host.
 *
 * The math entry points dispatch for real: the MSL kernels compile at
 * runtime from the .metal sources (the segment 2/3 ports — the matmul
 * family, the GEMV family, the quantized matmuls and the shared-ops
 * catalog), and a failure is a clean -1 with a stderr message, never a
 * silent wrong result. */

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
/* Writes the weight bytes THROUGH the mt_alloc_vram handle: the handle is
 * an MTLBuffer OBJECT pointer (not contents) — the Rust side must never
 * dereference it (the ObjC header lives there; the first macOS e2e's
 * segfault was exactly this write). The bridge + memcpy into contents is
 * the substrate's job. */
void mt_vram_write(void *pointer, const void *bytes, size_t length);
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
 * dtype-dependent: 4×k·n for F32, 2×k·n for the packed lanes; the
 * quantized variants derive the padded per-row payload stride from it). */
int mt_gemv_checked(const float *a, const void *b, float *c,
                    int k, int n, size_t b_bytes, const char *kernel_name);
/* The quantized matmul family (the M>1 prefill path), kernel-name-routed
 * like the GEMV entry (matmul_q8_msl / matmul_q4_msl / matmul_q6_msl).
 * B = the quantized buffer (a head of n f32 row scales followed by n
 * padded payload rows — the PrecisionBuffer layout); b_bytes = its byte
 * size, from which the padded per-row stride is derived. */
int mt_matmul_quant_checked(const float *a, const void *b, float *c,
                            int m, int k, int n, size_t b_bytes,
                            const char *kernel_name);
/* The shared-ops catalog dispatch (the segment 3 port of shared_ops.comp —
 * the mirror of the Vulkan run_op_raw): 8 push words (params[0] = op,
 * params[1..7] = p1..p7) over the 5 storage slots b0..b4. sources[i] /
 * destinations[i] may both be non-null (the recurrent state slots in
 * conv1d_step / gated_delta_step) — the host contents are preserved across
 * the round trip. A slot with a zero byte size stays unbound. threads =
 * the total invocation count (the per-op math lives in the engine's
 * dispatcher — the same numbers the Vulkan run_op_raw receives). */
int mt_shared_op_checked(const uint32_t *params,
                         const void *const *sources,
                         void *const *destinations,
                         const size_t *byte_sizes,
                         size_t threads);

/* The custom-op dispatch (op codes >= CUSTOM_OP_BASE — the Metal lane of the
 * registration-supplied custom shaders, the mirror of the Vulkan custom
 * pipeline): loads ONE MSL source into the library set (the same
 * mt_load_library path the built-in sources ride), resolves the kernel by
 * name (the custom MSL's entry carries the shader's stem — MSL rejects the
 * GLSL entry name `main`, the same C++ rule that makes SPIRV-Cross rename
 * SPIR-V entries to main0), then dispatches exactly like
 * mt_shared_op_checked: the 8 push words, the 5 storage slots b0..b4, the
 * 64-thread groups, the zero-init and the copy-back. Returns 0 on success,
 * -1 on any failure. */
/* The custom-op dispatch (op codes >= CUSTOM_OP_BASE — the Metal lane of the
 * registration-supplied custom shaders, the mirror of the Vulkan custom
 * pipeline): loads ONE MSL source into the library set (the same
 * mt_load_library path the built-in sources ride), resolves the kernel by
 * name (the custom MSL's entry carries the shader's stem — MSL rejects the
 * GLSL entry name `main`, the same C++ rule that makes SPIRV-Cross rename
 * SPIR-V entries to main0), then dispatches exactly like
 * mt_shared_op_checked: the 8 push words, the 5 storage slots b0..b4, the
 * 64-thread groups, the zero-init and the copy-back. source_length = the
 * MSL text's exact byte length — the source is NOT NUL-terminated (a Rust
 * &str's bytes), and the length is the contract that keeps NSString from
 * reading past it into the neighboring .rodata (the first macOS leg's
 * heap-bleed compile). Returns 0 on success, -1 on any failure. */
int mt_custom_op_checked(const char *source, size_t source_length,
                         const char *kernel_name,
                         const uint32_t *params,
                         const void *const *sources,
                         void *const *destinations,
                         const size_t *byte_sizes,
                         size_t threads);

/* The resident-weight entries (the Ant residency's Metal lane, the mirror
 * of the Vulkan upload + matmul_resident pair): the weight binds in place
 * from a buffer allocated by mt_alloc_vram (the caller owns the handle and
 * releases it through mt_free_vram when Ant evicts the unit) — no per-call
 * host copy rides the dispatch. row_bytes = the padded per-row payload
 * stride (0 for the plain precisions); word4 = whatever the kernel's 4th
 * dimension slot reads (row_bytes for the quantized family, transpose_b for
 * the plain ones). Only the activations and the output pass through the
 * per-call transient buffers. Returns 0 on success, -1 on any failure. */
int mt_gemv_resident_checked(const void *weight, const float *a, float *c,
                             int k, int n, uint32_t row_bytes,
                             const char *kernel_name);
int mt_matmul_resident_checked(const void *weight, const float *a, float *c,
                               int m, int k, int n, uint32_t word4,
                               const char *kernel_name);

#ifdef __cplusplus
}
#endif

#endif /* CHEETAH_METAL_H */
