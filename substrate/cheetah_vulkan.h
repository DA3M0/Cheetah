#ifndef CHEETAH_VULKAN_H
#define CHEETAH_VULKAN_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 0 on success and -1 on failure. The pool defaults to 800 MiB;
 * CHEETAH_VRAM_POOL_SIZE may override it with a positive byte count.
 * Initialization and shutdown must not run concurrently with pool operations. */
int init_vulkan_device(void);
void shutdown_vulkan_device(void);

/* Allocations are uninitialized, host-mapped storage-buffer ranges. A null
 * return indicates failure. Pool offsets are aligned to 4 KiB and the device's
 * storage-buffer offset limit. Free only after submitted GPU work has finished. */
void *vk_alloc_vram(size_t size);
void vk_free_vram(void *pointer);

/* Returns 0 on success. The buffer is the shared pool buffer; offset and size
 * describe this allocation and can be used in VkDescriptorBufferInfo. */
int vk_get_vram_allocation(void *pointer, VkBuffer *buffer,
                           VkDeviceSize *offset, VkDeviceSize *size);

/* Shader modules and pipelines are owned by the caller and must be destroyed
 * before shutdown_vulkan_device(). A null handle indicates failure. */
VkShaderModule vk_load_spirv_shader(const char *path);
VkPipeline vk_create_compute_pipeline(VkShaderModule shader,
                                      VkPipelineLayout layout,
                                      const char *entry_point);

/* Computes row-major C[M,N] = A[M,K] * B[K,N]. Requires successful device
 * initialization and matmul.spv in the current directory unless
 * CHEETAH_MATMUL_SPV names another compiled SPIR-V module. Compile the source
 * with: glslc -fshader-stage=compute matmul.comp -o matmul.spv
 * Errors are printed to stderr; c is unchanged on failure. */
void vk_matmul(float *a, float *b, float *c, int m, int k, int n);
/* Status-returning counterpart for language bindings. */
int vk_matmul_checked(const float *a, const float *b, float *c,
                      int m, int k, int n);
/* Multiplies A[M,K] by the transpose of row-major FP32 B[N,K]. */
int vk_matmul_transposed_checked(const float *a, const float *b, float *c,
                                 int m, int k, int n);
/* Same operation with a row-major BF16 matrix B. */
int vk_matmul_bf16_checked(const float *a, const uint16_t *b, float *c,
                           int m, int k, int n);
/* Multiplies A[M,K] by the transpose of row-major BF16 B[N,K]. */
int vk_matmul_bf16_transposed_checked(const float *a, const uint16_t *b,
                                      float *c, int m, int k, int n);
/* Multiplies A[M,K] by the transpose of row-major FP16 B[N,K]. */
int vk_matmul_fp16_transposed_checked(const float *a, const uint16_t *b,
                                      float *c, int m, int k, int n);

/* Qwen2 compute helpers. Weight format: 0=F32, 1=BF16, 2=FP16. */
int vk_qwen_prepare(void);
int vk_qwen_rms_norm(const float *input, const void *weight,
                     uint32_t weight_format, float *output, uint32_t rows,
                     uint32_t width, float epsilon);
int vk_qwen_layer_norm(const float *input, const void *weight,
                       const void *bias, uint32_t weight_format,
                       float *output, uint32_t rows, uint32_t width,
                       float epsilon);
int vk_qwen_elementwise(const float *a, const float *b, float *output,
                        size_t count, uint32_t operation);
int vk_qwen_rotary(const float *query, const float *keys,
                   float *query_output, float *key_output,
                   const float *freqs, uint32_t freq_count,
                   uint32_t sequence, uint32_t offset,
                   uint32_t query_heads, uint32_t kv_heads,
                   uint32_t head_dim, uint32_t rotary_dim);
int vk_qwen_attention(const float *query, const float *keys,
                      const float *values, float *output,
                      uint32_t sequence, uint32_t offset,
                      uint32_t cache_len, uint32_t query_heads,
                      uint32_t kv_heads, uint32_t head_dim,
                      uint32_t sliding_window);

/* Generic catalog dispatch (xxx_ops). parameters[0] = op code, parameters[1..7]
 * = push constants. Each of the 5 slots may be a source, a destination, or
 * both (read-modify-write state); null entries become zero-sized/zero-filled
 * bindings. invocation_count = number of shader threads (rounded up to the
 * 64-wide workgroup). Returns 0 on success, -1 on failure. */
int vk_run_op(const uint32_t parameters[8],
              const void *const sources[5],
              void *const destinations[5],
              const size_t byte_sizes[5],
              uint32_t invocation_count);

/* Like vk_run_op but dispatches a custom-shader catalog op (op code >= 100).
 * The SPIR-V is taken from the shader_env environment variable when set, else
 * default_spv. The shader must use the shared_ops layout: 5 storage buffers,
 * 8 uint push constants, local_size_x = 64, entry point "main". */
int vk_run_custom_op(const char *shader_env,
                     const char *default_spv,
                     const uint32_t parameters[8],
                     const void *const sources[5],
                     void *const destinations[5],
                     const size_t byte_sizes[5],
                     uint32_t invocation_count);

/* Handles returned here are borrowed and remain valid until shutdown. */
VkDevice vk_get_device(void);
VkPhysicalDevice vk_get_physical_device(void);
VkQueue vk_get_compute_queue(void);
uint32_t vk_get_compute_queue_family_index(void);
VkCommandPool vk_get_compute_command_pool(void);

/* ---- Batched submission ----
 *
 * Records many operator dispatches into one primary command buffer and pays
 * a single submit + fence wait at vk_batch_end. See the batch section of
 * cheetah_vulkan.c for the full soundness contract: source host pointers are
 * read at record time, destination host pointers are written after the
 * fence, and vk_batch_alloc memory is freed at batch end. */

#define VKB_SLOT_COUNT 5
#define VKB_PIPELINE_QWEN 0u          /* 5 slots, 8 u32 push constants */
#define VKB_PIPELINE_MATMUL_F32 1u    /* 3 slots, 4 u32 push constants */
#define VKB_PIPELINE_MATMUL_BF16 2u   /* 3 slots, 4 u32 push constants */
#define VKB_PIPELINE_SHARED 3u        /* shared_ops catalog, 5 slots */
#define VKB_PIPELINE_MATMUL_QUANT_BASE 4u /* + weight-format code (4=q8, 5=q4, 6=q6) */

typedef struct VkBatchSpan {
    void *device;    /* pool pointer for this slot; NULL only for empty slots
                        or when `handle` names a resident weight */
    uint64_t handle; /* nonzero: bind the resident weight's buffer for this
                        slot (matmul slot 1) instead of a pool pointer */
    void *host;      /* sources: copied in at record time; destinations:
                        copied out after the fence; NULL = neither */
    size_t bytes;
} VkBatchSpan;

/* Starts recording a batch of at most max_ops dispatches. Returns 0 on
 * success; -1 when the device is down or another batch is recording. */
int vk_batch_begin(uint32_t max_ops);
/* Allocates a transient pool range freed automatically at batch end. */
void *vk_batch_alloc(size_t bytes);
/* Records one dispatch. `sources`/`destinations` are VKB_SLOT_COUNT spans;
 * slots beyond the pipeline's width (5 for qwen/shared, 3 for matmul) are
 * ignored. group_count_* are workgroup counts, not invocations. */
int vk_batch_dispatch(uint32_t pipeline,
                      const uint32_t *parameters, uint32_t parameter_count,
                      const VkBatchSpan *sources,
                      const VkBatchSpan *destinations,
                      uint32_t group_count_x, uint32_t group_count_y);
/* Records a device-to-device copy inside the pool (both operands must be
 * vk_alloc_vram / vk_batch_alloc pointers). */
int vk_batch_copy(void *destination, const void *source, size_t bytes);
/* Submits the batch, waits, performs the recorded host copy-backs, frees the
 * transient allocations. Returns 0 on success. */
int vk_batch_end(void);
/* Discards a recording batch without submitting (failure paths). */
void vk_batch_abort(void);
/* Registers a device -> host copy performed after the batch fence (reading a
 * batch-produced span on the host without binding it as an op destination). */
int vk_batch_readback(const void *device, void *host, size_t bytes);

/* Device-resident KV append (1.4): records a transfer copy of one step's
 * keys/values rows from a batch-produced span into the layer's persistent
 * KV buffer at `destination_offset` bytes, never touching host memory.
 * `destination` is the layer buffer's pool pointer; both operands must be
 * pool allocations. */
int vk_batch_kv_append(void *destination, size_t destination_offset,
                       const void *source, size_t bytes);

/* Attention over the device-resident KV cache (eager path): `keys`/`values`
 * are pool pointers to the layer's persistent KV buffers, bound in place
 * with no upload; the query still comes from host. Byte sizes describe the
 * visible cache (`cache_len` rows). Returns 0 on success, -1 on failure. */
int vk_qwen_attention_device(const float *query, void *keys, void *values,
                             float *output, uint32_t sequence, uint32_t offset,
                             uint32_t cache_len, uint32_t query_heads,
                             uint32_t kv_heads, uint32_t head_dim,
                             uint32_t sliding_window);

/* Attention over the Q8 device-resident KV cache (shared op 20): the cache
 * stores symmetric int8 codes per direction —
 * `[position * kv_heads * head_dim + head * head_dim + dim]` byte layout —
 * plus one interleaved scale buffer holding a f32 scale per
 * (position, kv_head, direction): `scale[position * 2 * kv_heads + kv_head]`
 * for keys, `+ kv_heads` for values. All three pool pointers bind in place;
 * the query still comes from host. Returns 0 on success, -1 on failure. */
int vk_qwen_attention_device_q8(const float *query, void *key_codes,
                                void *value_codes, void *kv_scales,
                                float *output, uint32_t sequence,
                                uint32_t offset, uint32_t cache_len,
                                uint32_t query_heads, uint32_t kv_heads,
                                uint32_t head_dim, uint32_t sliding_window);

#ifdef __cplusplus
}
#endif

#endif
