#define _POSIX_C_SOURCE 200809L
#include "cheetah_vulkan.h"
#include "cheetah_platform.h"
#include "cheetah_color.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHEETAH_DEFAULT_POOL_SIZE ((VkDeviceSize)800 * 1024 * 1024)
#define CHEETAH_POOL_ENV "CHEETAH_VRAM_POOL_SIZE"
#define CHEETAH_POOL_ALIGNMENT ((VkDeviceSize)4096)
#define CHEETAH_SPIRV_MAGIC UINT32_C(0x07230203)
#ifndef CHEETAH_DEFAULT_MATMUL_SPV
#define CHEETAH_DEFAULT_MATMUL_SPV "matmul.spv"
#endif
#ifndef CHEETAH_DEFAULT_MATMUL_BF16_SPV
#define CHEETAH_DEFAULT_MATMUL_BF16_SPV "matmul_bf16.spv"
#endif
#ifndef CHEETAH_DEFAULT_MATMUL_Q8_SPV
#define CHEETAH_DEFAULT_MATMUL_Q8_SPV "matmul_q8.spv"
#endif
#ifndef CHEETAH_DEFAULT_MATMUL_Q4_SPV
#define CHEETAH_DEFAULT_MATMUL_Q4_SPV "matmul_q4.spv"
#define CHEETAH_DEFAULT_MATMUL_Q6_SPV "matmul_q6.spv"
#endif
#ifndef CHEETAH_DEFAULT_MATMUL_GEMV_F32_SPV
#define CHEETAH_DEFAULT_MATMUL_GEMV_F32_SPV "matmul_gemv_f32.spv"
#endif
#ifndef CHEETAH_DEFAULT_MATMUL_GEMV_BF16_SPV
#define CHEETAH_DEFAULT_MATMUL_GEMV_BF16_SPV "matmul_gemv_bf16.spv"
#endif
#ifndef CHEETAH_DEFAULT_MATMUL_GEMV_Q8_SPV
#define CHEETAH_DEFAULT_MATMUL_GEMV_Q8_SPV "matmul_gemv_q8.spv"
#endif
#ifndef CHEETAH_DEFAULT_MATMUL_GEMV_Q4_SPV
#define CHEETAH_DEFAULT_MATMUL_GEMV_Q4_SPV "matmul_gemv_q4.spv"
#define CHEETAH_DEFAULT_MATMUL_GEMV_Q6_SPV "matmul_gemv_q6.spv"
#endif
#ifndef CHEETAH_DEFAULT_SHARED_OPS_SPV
#define CHEETAH_DEFAULT_SHARED_OPS_SPV "shared_ops.spv"
#endif

typedef struct FreeBlock {
    VkDeviceSize offset;
    VkDeviceSize size;
    struct FreeBlock *next;
} FreeBlock;

typedef struct Allocation {
    void *pointer;
    VkDeviceSize offset;
    VkDeviceSize size;
    FreeBlock *free_reserve;
    struct Allocation *next;
} Allocation;

typedef struct VulkanState {
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkPhysicalDeviceProperties properties;
    VkPhysicalDeviceMemoryProperties memory_properties;
    VkDevice device;
    VkQueue compute_queue;
    uint32_t queue_family_index;
    VkCommandPool command_pool;
    VkBuffer pool_buffer;
    VkDeviceMemory pool_memory;
    void *mapped_memory;
    VkDeviceSize pool_size;
    VkDeviceSize memory_size;
    VkDeviceSize allocation_alignment;
    uint32_t memory_type_index;
    FreeBlock *free_blocks;
    Allocation *allocations;
    int initialized;
} VulkanState;

static VulkanState g_vulkan;
static atomic_flag g_allocator_lock = ATOMIC_FLAG_INIT;
static atomic_flag g_matmul_lock = ATOMIC_FLAG_INIT;
static VkDescriptorSetLayout g_matmul_descriptor_layout = VK_NULL_HANDLE;
static VkPipelineLayout g_matmul_pipeline_layout = VK_NULL_HANDLE;
static VkPipeline g_matmul_pipeline = VK_NULL_HANDLE;
static VkPipeline g_matmul_bf16_pipeline = VK_NULL_HANDLE;
/* M=1 GEMV specializations of the matmul pipelines (1.4.1): one thread per
 * output element instead of the 16x16 GEMM tile whose 15/16 rows are masked
 * away at M=1. Same descriptor layout and push constants — dispatch swaps
 * the pipeline and group counts only. */
static VkPipeline g_matmul_gemv_pipeline = VK_NULL_HANDLE;
static VkPipeline g_matmul_gemv_bf16_pipeline = VK_NULL_HANDLE;
/* Quantized-format matmul pipelines, indexed by the registered weight-format
 * code (q8 = 4, q4 = 5, q6 = 6; codes match the Rust precision registry). */
#define CHEETAH_QUANT_PIPELINE_BASE 4U
#define CHEETAH_QUANT_PIPELINE_SLOTS 8U
static VkPipeline g_matmul_quant_pipelines[CHEETAH_QUANT_PIPELINE_SLOTS];
static VkPipeline g_matmul_gemv_quant_pipelines[CHEETAH_QUANT_PIPELINE_SLOTS];

/* One row per registered quantization format: the weight-format code the
 * resident records carry plus the shader override pair (env + build-time
 * default define) of the format's matmul pipeline. Adding a quantization
 * format is adding a row here plus its .comp shader. */
static const struct QuantFormatInfo {
    uint32_t weight_format;
    const char *shader_env;
    const char *default_shader;
    /* The M=1 GEMV specialization of the format's matmul pipeline. */
    const char *gemv_shader_env;
    const char *gemv_default_shader;
} g_quant_formats[] = {
    {4U, "CHEETAH_MATMUL_Q8_SPV", CHEETAH_DEFAULT_MATMUL_Q8_SPV,
     "CHEETAH_MATMUL_GEMV_Q8_SPV", CHEETAH_DEFAULT_MATMUL_GEMV_Q8_SPV},
    {5U, "CHEETAH_MATMUL_Q4_SPV", CHEETAH_DEFAULT_MATMUL_Q4_SPV,
     "CHEETAH_MATMUL_GEMV_Q4_SPV", CHEETAH_DEFAULT_MATMUL_GEMV_Q4_SPV},
    {6U, "CHEETAH_MATMUL_Q6_SPV", CHEETAH_DEFAULT_MATMUL_Q6_SPV,
     "CHEETAH_MATMUL_GEMV_Q6_SPV", CHEETAH_DEFAULT_MATMUL_GEMV_Q6_SPV},
};

/* ---- CHEETAH_VK_PROFILE: per-substrate dispatch statistics ----
 *
 * The counters are always maintained (a handful of adds per dispatch, all on
 * paths already serialized by the dispatch lock); CHEETAH_VK_PROFILE=1 only
 * gates the shutdown report. They exist to measure the dispatch-limited
 * decode floor reported in issue #3: op_calls vs submits is the batching
 * factor, upload/copyback bytes are the host round-trip traffic. */
static struct VkProfileCounters {
    unsigned long long op_calls;       /* operator dispatches (eager + recorded) */
    unsigned long long submits;        /* vkQueueSubmit calls */
    unsigned long long upload_bytes;   /* host -> device memcpy bytes */
    unsigned long long copyback_bytes; /* device -> host memcpy bytes */
    unsigned long long wait_ns;        /* time spent inside vkWaitForFences */
} g_vk_profile;

static int vk_profile_enabled(void) {
    const char *value = getenv("CHEETAH_VK_PROFILE");
    return value != NULL && value[0] != '\0' && value[0] != '0';
}

static void platform_monotonic_into(struct timespec *ts) {
    platform_monotonic(ts);
}

static void profile_wait_begin(struct timespec *start) {
    platform_monotonic_into(start);
}

static void profile_wait_end(const struct timespec *start) {
    struct timespec end;
    platform_monotonic_into(&end);
    g_vk_profile.wait_ns +=
        (unsigned long long)(end.tv_sec - start->tv_sec) * 1000000000ULL +
        (unsigned long long)(end.tv_nsec - start->tv_nsec);
}

/* Instrumented memcpy wrappers: every host<->device data movement in the
 * dispatch paths funnels through these two so the counters stay honest. */
static void profile_upload(void *device, const void *host, size_t bytes) {
    memcpy(device, host, bytes);
    g_vk_profile.upload_bytes += (unsigned long long)bytes;
}

static void profile_copyback(void *host, const void *device, size_t bytes) {
    memcpy(host, device, bytes);
    g_vk_profile.copyback_bytes += (unsigned long long)bytes;
}

/* Waits for one fence and counts the submission it retires. Every wait site
 * in this file immediately follows a successful vkQueueSubmit, so counting
 * here keeps op_calls/submits honest without touching six call sites. */
static VkResult profile_wait_fences(VkDevice device, VkFence fence) {
    struct timespec start;
    VkResult result;
    profile_wait_begin(&start);
    result = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
    profile_wait_end(&start);
    g_vk_profile.submits += 1;
    return result;
}

static void profile_submit_report(void) {
    double wait_seconds;
    if (!vk_profile_enabled() || g_vk_profile.op_calls == 0) {
        return;
    }
    wait_seconds = (double)g_vk_profile.wait_ns / 1e9;
    CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_CYAN,
                    "cheetah-vulkan profile: %llu ops / %llu submits "
                    "(%.2fx batching), %.1f MiB up / %.1f MiB down, "
                    "%.3f s in fence waits\n",
                    g_vk_profile.op_calls, g_vk_profile.submits,
                    g_vk_profile.submits != 0
                        ? (double)g_vk_profile.op_calls /
                              (double)g_vk_profile.submits
                        : 0.0,
                    (double)g_vk_profile.upload_bytes / (1024.0 * 1024.0),
                    (double)g_vk_profile.copyback_bytes / (1024.0 * 1024.0),
                    wait_seconds);
}

static const struct QuantFormatInfo *quant_format_info(uint32_t weight_format) {
    size_t index;
    for (index = 0;
         index < sizeof(g_quant_formats) / sizeof(g_quant_formats[0]);
         ++index) {
        if (g_quant_formats[index].weight_format == weight_format) {
            return &g_quant_formats[index];
        }
    }
    return NULL;
}

static VkPipeline *quant_pipeline_slot(uint32_t weight_format) {
    if (weight_format < CHEETAH_QUANT_PIPELINE_BASE ||
        weight_format - CHEETAH_QUANT_PIPELINE_BASE >=
            CHEETAH_QUANT_PIPELINE_SLOTS) {
        return NULL;
    }
    return &g_matmul_quant_pipelines[weight_format - CHEETAH_QUANT_PIPELINE_BASE];
}

/* Format-generic operator bodies (defined below); the per-format entry
 * points — vk_matmul_q8/q4/q6_transposed_checked, cheetah_vulkan_weight_upload_q8/q4/q6
 * and vk_matmul_q8/q4/q6_transposed_resident_checked — are thin wrappers that
 * pass the format's weight-format code and row stride. */
static int vk_matmul_quant_transposed_checked(const float *a,
                                              const uint8_t *quantized,
                                              float *c, int m, int k, int n,
                                              uint32_t weight_format,
                                              uint32_t row_bytes);
static uint64_t cheetah_vulkan_weight_upload_quant(const uint8_t *bytes,
                                                   uint64_t byte_size,
                                                   uint32_t row_bytes,
                                                   uint32_t weight_format);
static int vk_matmul_quant_transposed_resident_checked(uint64_t weight_handle,
                                                       const float *a,
                                                       float *c, int m, int k,
                                                       int n);
static VkDescriptorSetLayout g_qwen_descriptor_layout = VK_NULL_HANDLE;
static VkPipelineLayout g_qwen_pipeline_layout = VK_NULL_HANDLE;
static VkPipeline g_qwen_pipeline = VK_NULL_HANDLE;

/* Lazily-built per-shader pipelines for custom catalog ops (op codes >= 100).
 * Each entry caches one compiled SPIR-V path; custom shaders reuse the
 * shared_ops 5-buffer / 8-push-constant descriptor layout. */
#define CHEETAH_CUSTOM_PIPELINE_SLOTS 8
static struct {
    char path[256];
    VkPipeline pipeline;
} g_custom_pipelines[CHEETAH_CUSTOM_PIPELINE_SLOTS];

static void destroy_matmul_pipeline(void);
static int matrix_byte_size(int rows, int columns, size_t *bytes_out);
static int ensure_matmul_quant_pipeline(const struct QuantFormatInfo *format);

static const char *vk_result_name(VkResult result) {
    switch (result) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_EVENT_SET: return "VK_EVENT_SET";
    case VK_EVENT_RESET: return "VK_EVENT_RESET";
    case VK_INCOMPLETE: return "VK_INCOMPLETE";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
#ifdef VK_ERROR_OUT_OF_POOL_MEMORY
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
#endif
#ifdef VK_ERROR_INVALID_EXTERNAL_HANDLE
    case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
#endif
#ifdef VK_ERROR_FRAGMENTATION
    case VK_ERROR_FRAGMENTATION: return "VK_ERROR_FRAGMENTATION";
#endif
#ifdef VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS
    case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: return "VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS";
#endif
    default: return "VK_RESULT_UNKNOWN";
    }
}

static int check_vk_result(VkResult result, const char *operation) {
    if (result == VK_SUCCESS) {
        return 0;
    }
    CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                    "cheetah-vulkan: %s failed: %s (%d)\n",
                    operation, vk_result_name(result), (int)result);
    return -1;
}

static void report_error(const char *message) {
    CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                    "cheetah-vulkan: %s\n", message);
}

static void allocator_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_allocator_lock,
                                             memory_order_acquire)) {
    }
}

static void allocator_unlock(void) {
    atomic_flag_clear_explicit(&g_allocator_lock, memory_order_release);
}

static void matmul_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_matmul_lock,
                                             memory_order_acquire)) {
    }
}

static void matmul_unlock(void) {
    atomic_flag_clear_explicit(&g_matmul_lock, memory_order_release);
}

static int parse_pool_size(VkDeviceSize *size_out) {
    const char *value = getenv(CHEETAH_POOL_ENV);
    char *end = NULL;
    unsigned long long parsed;

    if (value == NULL || value[0] == '\0') {
        *size_out = CHEETAH_DEFAULT_POOL_SIZE;
        return 0;
    }
    if (value[0] == '-') {
        report_error(CHEETAH_POOL_ENV " must be a positive byte count");
        return -1;
    }
    errno = 0;
    parsed = strtoull(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed == 0) {
        report_error(CHEETAH_POOL_ENV " must be a positive byte count");
        return -1;
    }
    if ((uintmax_t)parsed > (uintmax_t)SIZE_MAX) {
        report_error(CHEETAH_POOL_ENV " exceeds the addressable host size");
        return -1;
    }
    *size_out = (VkDeviceSize)parsed;
    return 0;
}

static int has_required_memory_type(VkPhysicalDevice physical_device,
                                    VkDeviceSize required_size) {
    VkPhysicalDeviceMemoryProperties memory_properties;
    uint32_t i;

    vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
    for (i = 0; i < memory_properties.memoryTypeCount; ++i) {
        const VkMemoryType *type = &memory_properties.memoryTypes[i];
        const VkMemoryHeap *heap = &memory_properties.memoryHeaps[type->heapIndex];
        const VkMemoryPropertyFlags required =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((type->propertyFlags & required) == required &&
            heap->size >= required_size) {
            return 1;
        }
    }
    return 0;
}

static int select_physical_device(VkDeviceSize pool_size) {
    VkPhysicalDevice *devices = NULL;
    uint32_t device_count = 0;
    uint32_t i;
    VkResult result = vkEnumeratePhysicalDevices(g_vulkan.instance,
                                                  &device_count, NULL);
    if (check_vk_result(result, "vkEnumeratePhysicalDevices(count)") != 0) {
        return -1;
    }
    if (device_count == 0) {
        report_error("no Vulkan physical devices were found");
        return -1;
    }
    devices = (VkPhysicalDevice *)calloc(device_count, sizeof(*devices));
    if (devices == NULL) {
        report_error("unable to allocate physical-device list");
        return -1;
    }
    result = vkEnumeratePhysicalDevices(g_vulkan.instance, &device_count,
                                        devices);
    if (check_vk_result(result, "vkEnumeratePhysicalDevices(list)") != 0) {
        free(devices);
        return -1;
    }

    /* CHEETAH_VK_DEVICE: substring filter on the device name, for hosts with
     * several Vulkan devices (iGPU + dGPU): "Intel", "NVIDIA", "Radeon"...
     * Unset or empty selects the first eligible device as before. */
    const char *wanted = getenv("CHEETAH_VK_DEVICE");
    if (wanted != NULL && wanted[0] == '\0') {
        wanted = NULL;
    }

    for (i = 0; i < device_count; ++i) {
        uint32_t family_count = 0;
        VkQueueFamilyProperties *families;
        uint32_t family;

        if (!has_required_memory_type(devices[i], pool_size)) {
            continue;
        }
        {
            VkPhysicalDeviceProperties properties;
            vkGetPhysicalDeviceProperties(devices[i], &properties);
            /* Known driver incompatibility (issue #6): legacy NVIDIA
             * drivers (the 470 Keplar line) crash INSIDE
             * vkCreateComputePipelines for the quantized GEMV variants —
             * Q8 + Vulkan segfaults at the resident lm_head. Warn loudly;
             * the non-quantized path is unaffected. */
            if (properties.vendorID == 0x10DEU &&
                getenv("CHEETAH_QUANT_Q8") != NULL) {
                fprintf(stderr,
                        "cheetah-vulkan: WARNING - legacy NVIDIA drivers "
                        "(470 Keplar class) crash on Q8 + Vulkan GEMV "
                        "pipeline creation (issue #6); set "
                        "CHEETAH_QUANT_Q8=0 on this driver.\n");
            }
            if (wanted != NULL &&
                strstr(properties.deviceName, wanted) == NULL) {
                continue;
            }
        }
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &family_count,
                                                  NULL);
        if (family_count == 0) {
            continue;
        }
        families = (VkQueueFamilyProperties *)calloc(family_count,
                                                      sizeof(*families));
        if (families == NULL) {
            free(devices);
            report_error("unable to allocate queue-family list");
            return -1;
        }
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &family_count,
                                                  families);
        for (family = 0; family < family_count; ++family) {
            if (families[family].queueCount > 0 &&
                (families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                g_vulkan.physical_device = devices[i];
                g_vulkan.queue_family_index = family;
                vkGetPhysicalDeviceProperties(devices[i],
                                               &g_vulkan.properties);
                vkGetPhysicalDeviceMemoryProperties(
                    devices[i], &g_vulkan.memory_properties);
                fprintf(stderr,
                        "cheetah-vulkan: device '%s' (API %u.%u.%u, "
                        "discrete=%d)\n",
                        g_vulkan.properties.deviceName,
                        VK_API_VERSION_MAJOR(g_vulkan.properties.apiVersion),
                        VK_API_VERSION_MINOR(g_vulkan.properties.apiVersion),
                        VK_API_VERSION_PATCH(g_vulkan.properties.apiVersion),
                        g_vulkan.properties.deviceType ==
                                VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                            ? 1
                            : 0);
                free(families);
                free(devices);
                return 0;
            }
        }
        free(families);
    }

    free(devices);
    report_error("no Vulkan device has a compute queue and a sufficiently "
                 "large HOST_VISIBLE | HOST_COHERENT memory heap");
    return -1;
}

static int select_pool_memory_type(uint32_t type_bits,
                                   VkDeviceSize required_size,
                                   uint32_t *type_index_out) {
    VkPhysicalDeviceMemoryProperties memory_properties;
    uint32_t i;
    const VkMemoryPropertyFlags required =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    vkGetPhysicalDeviceMemoryProperties(g_vulkan.physical_device,
                                        &memory_properties);
    for (i = 0; i < memory_properties.memoryTypeCount; ++i) {
        const VkMemoryType *type = &memory_properties.memoryTypes[i];
        const VkMemoryHeap *heap = &memory_properties.memoryHeaps[type->heapIndex];
        if ((type_bits & (UINT32_C(1) << i)) != 0 &&
            (type->propertyFlags & required) == required &&
            heap->size >= required_size) {
            *type_index_out = i;
            return 0;
        }
    }
    report_error("the storage buffer requires no compatible memory type with "
                 "HOST_VISIBLE | HOST_COHERENT properties and sufficient heap");
    return -1;
}

static void free_allocator_metadata(void) {
    FreeBlock *block = g_vulkan.free_blocks;
    Allocation *allocation = g_vulkan.allocations;

    while (block != NULL) {
        FreeBlock *next = block->next;
        free(block);
        block = next;
    }
    while (allocation != NULL) {
        Allocation *next = allocation->next;
        free(allocation->free_reserve);
        free(allocation);
        allocation = next;
    }
    g_vulkan.free_blocks = NULL;
    g_vulkan.allocations = NULL;
}

static void destroy_vulkan_state(int wait_for_device) {
    /* A batch still recording holds transient pool allocations and a live
     * command buffer; discard it before the pool goes away. */
    vk_batch_abort();
    if (g_vulkan.device != VK_NULL_HANDLE) {
        if (wait_for_device) {
            VkResult result = vkDeviceWaitIdle(g_vulkan.device);
            (void)check_vk_result(result, "vkDeviceWaitIdle");
        }
        destroy_matmul_pipeline();
        if (g_vulkan.mapped_memory != NULL) {
            vkUnmapMemory(g_vulkan.device, g_vulkan.pool_memory);
            g_vulkan.mapped_memory = NULL;
        }
        if (g_vulkan.command_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(g_vulkan.device, g_vulkan.command_pool, NULL);
            g_vulkan.command_pool = VK_NULL_HANDLE;
        }
        if (g_vulkan.pool_buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(g_vulkan.device, g_vulkan.pool_buffer, NULL);
            g_vulkan.pool_buffer = VK_NULL_HANDLE;
        }
        if (g_vulkan.pool_memory != VK_NULL_HANDLE) {
            vkFreeMemory(g_vulkan.device, g_vulkan.pool_memory, NULL);
            g_vulkan.pool_memory = VK_NULL_HANDLE;
        }
        vkDestroyDevice(g_vulkan.device, NULL);
        g_vulkan.device = VK_NULL_HANDLE;
    }
    free_allocator_metadata();
    if (g_vulkan.instance != VK_NULL_HANDLE) {
        vkDestroyInstance(g_vulkan.instance, NULL);
        g_vulkan.instance = VK_NULL_HANDLE;
    }
    memset(&g_vulkan, 0, sizeof(g_vulkan));
    atomic_flag_clear_explicit(&g_allocator_lock, memory_order_release);
    atomic_flag_clear_explicit(&g_matmul_lock, memory_order_release);
}

static VkDeviceSize gcd_device_size(VkDeviceSize a, VkDeviceSize b) {
    while (b != 0) {
        VkDeviceSize remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}

int init_vulkan_device(void) {
    VkApplicationInfo application_info;
    VkInstanceCreateInfo instance_info;
    VkDeviceQueueCreateInfo queue_info;
    VkDeviceCreateInfo device_info;
    VkCommandPoolCreateInfo command_pool_info;
    VkBufferCreateInfo buffer_info;
    VkMemoryRequirements memory_requirements;
    VkMemoryAllocateInfo memory_info;
    VkResult result;
    float queue_priority = 1.0f;
    FreeBlock *initial_block;
    VkDeviceSize pool_size;

    if (g_vulkan.initialized) {
        return 0;
    }
    if (g_vulkan.instance != VK_NULL_HANDLE ||
        g_vulkan.device != VK_NULL_HANDLE) {
        destroy_vulkan_state(0);
    }
    if (parse_pool_size(&pool_size) != 0) {
        return -1;
    }
    if (pool_size > (VkDeviceSize)SIZE_MAX) {
        report_error("configured pool size exceeds the addressable host size");
        return -1;
    }
    g_vulkan.pool_size = pool_size;

    memset(&application_info, 0, sizeof(application_info));
    application_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application_info.pApplicationName = "Cheetah";
    application_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    application_info.pEngineName = "Cheetah";
    application_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    application_info.apiVersion = VK_API_VERSION_1_0;

    memset(&instance_info, 0, sizeof(instance_info));
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &application_info;
    result = vkCreateInstance(&instance_info, NULL, &g_vulkan.instance);
    if (check_vk_result(result, "vkCreateInstance") != 0) {
        destroy_vulkan_state(0);
        return -1;
    }
    if (select_physical_device(pool_size) != 0) {
        destroy_vulkan_state(0);
        return -1;
    }

    memset(&queue_info, 0, sizeof(queue_info));
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = g_vulkan.queue_family_index;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &queue_priority;

    memset(&device_info, 0, sizeof(device_info));
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    result = vkCreateDevice(g_vulkan.physical_device, &device_info, NULL,
                            &g_vulkan.device);
    if (check_vk_result(result, "vkCreateDevice") != 0) {
        destroy_vulkan_state(0);
        return -1;
    }
    vkGetDeviceQueue(g_vulkan.device, g_vulkan.queue_family_index, 0,
                     &g_vulkan.compute_queue);

    memset(&command_pool_info, 0, sizeof(command_pool_info));
    command_pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    command_pool_info.queueFamilyIndex = g_vulkan.queue_family_index;
    result = vkCreateCommandPool(g_vulkan.device, &command_pool_info, NULL,
                                 &g_vulkan.command_pool);
    if (check_vk_result(result, "vkCreateCommandPool") != 0) {
        destroy_vulkan_state(1);
        return -1;
    }

    memset(&buffer_info, 0, sizeof(buffer_info));
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = pool_size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    result = vkCreateBuffer(g_vulkan.device, &buffer_info, NULL,
                            &g_vulkan.pool_buffer);
    if (check_vk_result(result, "vkCreateBuffer(pool)") != 0) {
        destroy_vulkan_state(1);
        return -1;
    }
    vkGetBufferMemoryRequirements(g_vulkan.device, g_vulkan.pool_buffer,
                                  &memory_requirements);
    if (select_pool_memory_type(memory_requirements.memoryTypeBits,
                                memory_requirements.size,
                                &g_vulkan.memory_type_index) != 0) {
        destroy_vulkan_state(1);
        return -1;
    }
    g_vulkan.memory_size = memory_requirements.size;

    memset(&memory_info, 0, sizeof(memory_info));
    memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory_info.allocationSize = memory_requirements.size;
    memory_info.memoryTypeIndex = g_vulkan.memory_type_index;
    result = vkAllocateMemory(g_vulkan.device, &memory_info, NULL,
                              &g_vulkan.pool_memory);
    if (check_vk_result(result, "vkAllocateMemory(pool)") != 0) {
        destroy_vulkan_state(1);
        return -1;
    }
    result = vkBindBufferMemory(g_vulkan.device, g_vulkan.pool_buffer,
                                g_vulkan.pool_memory, 0);
    if (check_vk_result(result, "vkBindBufferMemory(pool)") != 0) {
        destroy_vulkan_state(1);
        return -1;
    }
    result = vkMapMemory(g_vulkan.device, g_vulkan.pool_memory, 0,
                         VK_WHOLE_SIZE, 0, &g_vulkan.mapped_memory);
    if (check_vk_result(result, "vkMapMemory(pool)") != 0) {
        destroy_vulkan_state(1);
        return -1;
    }

    {
        VkDeviceSize storage_alignment =
            g_vulkan.properties.limits.minStorageBufferOffsetAlignment;
        VkDeviceSize divisor;
        VkDeviceSize factor;
        if (storage_alignment == 0) {
            storage_alignment = 1;
        }
        divisor = gcd_device_size(CHEETAH_POOL_ALIGNMENT, storage_alignment);
        factor = storage_alignment / divisor;
        if (factor > UINT64_MAX / CHEETAH_POOL_ALIGNMENT) {
            report_error("required pool allocation alignment overflows");
            destroy_vulkan_state(1);
            return -1;
        }
        g_vulkan.allocation_alignment = factor * CHEETAH_POOL_ALIGNMENT;
    }
    initial_block = (FreeBlock *)malloc(sizeof(*initial_block));
    if (initial_block == NULL) {
        report_error("unable to allocate initial memory-pool metadata");
        destroy_vulkan_state(1);
        return -1;
    }
    initial_block->offset = 0;
    initial_block->size = pool_size;
    initial_block->next = NULL;
    g_vulkan.free_blocks = initial_block;
    g_vulkan.initialized = 1;

    CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_GREEN,
                    "cheetah-vulkan: initialized %s (pool=%" PRIu64
                    " bytes, compute queue family=%u)\n",
                    g_vulkan.properties.deviceName, (uint64_t)pool_size,
                    g_vulkan.queue_family_index);
    return 0;
}

void shutdown_vulkan_device(void) {
    profile_submit_report();
    destroy_vulkan_state(1);
}

static int align_up(VkDeviceSize value, VkDeviceSize alignment,
                    VkDeviceSize *aligned_out) {
    VkDeviceSize remainder;
    VkDeviceSize padding;

    if (alignment == 0) {
        return -1;
    }
    remainder = value % alignment;
    padding = remainder == 0 ? 0 : alignment - remainder;
    if (value > UINT64_MAX - padding) {
        return -1;
    }
    *aligned_out = value + padding;
    return 0;
}

void *vk_alloc_vram(size_t size) {
    Allocation *allocation;
    FreeBlock *free_reserve;
    FreeBlock **link;
    VkDeviceSize requested_size = (VkDeviceSize)size;

    if (!g_vulkan.initialized) {
        report_error("vk_alloc_vram called before successful initialization");
        return NULL;
    }
    if (size == 0 || (size_t)requested_size != size) {
        report_error("allocation size must be positive and representable");
        return NULL;
    }
    if (requested_size > g_vulkan.properties.limits.maxStorageBufferRange) {
        report_error("allocation exceeds maxStorageBufferRange");
        return NULL;
    }
    allocation = (Allocation *)malloc(sizeof(*allocation));
    free_reserve = (FreeBlock *)malloc(sizeof(*free_reserve));
    if (allocation == NULL || free_reserve == NULL) {
        free(allocation);
        free(free_reserve);
        report_error("unable to allocate memory-pool bookkeeping");
        return NULL;
    }

    allocator_lock();
    link = &g_vulkan.free_blocks;
    while (*link != NULL) {
        FreeBlock *block = *link;
        VkDeviceSize aligned_offset;
        VkDeviceSize prefix;
        VkDeviceSize suffix;

        if (align_up(block->offset, g_vulkan.allocation_alignment,
                     &aligned_offset) != 0 ||
            aligned_offset < block->offset) {
            link = &block->next;
            continue;
        }
        prefix = aligned_offset - block->offset;
        if (prefix > block->size ||
            requested_size > block->size - prefix) {
            link = &block->next;
            continue;
        }
        suffix = block->size - prefix - requested_size;
        if (prefix != 0 && suffix != 0) {
            FreeBlock *tail = (FreeBlock *)malloc(sizeof(*tail));
            if (tail == NULL) {
                allocator_unlock();
                free(allocation);
                free(free_reserve);
                report_error("unable to split free memory-pool block");
                return NULL;
            }
            tail->offset = aligned_offset + requested_size;
            tail->size = suffix;
            tail->next = block->next;
            block->size = prefix;
            block->next = tail;
        } else if (prefix != 0) {
            block->size = prefix;
        } else if (suffix != 0) {
            block->offset = aligned_offset + requested_size;
            block->size = suffix;
        } else {
            *link = block->next;
            free(block);
        }

        allocation->offset = aligned_offset;
        allocation->size = requested_size;
        allocation->free_reserve = free_reserve;
        allocation->pointer =
            (unsigned char *)g_vulkan.mapped_memory + (size_t)aligned_offset;
        allocation->next = g_vulkan.allocations;
        g_vulkan.allocations = allocation;
        /* Zero every allocation: the shaders' workgroups cover 64-lane
         * groups regardless of the logical tensor width, so idle lanes of
         * one operator can read past the live range into adjacent pool
         * memory (the rms-norm/elementwise/attention lanes past a short
         * tensor do). A deterministic zero invariant here makes dispatch
         * results independent of where the free-list placed the range —
         * without it, results depend on allocation history. Uploads
         * overwrite the zeroed prefix; performance-relocated memset cost
         * measured acceptable against the dispatch floor. */
        memset(allocation->pointer, 0, (size_t)requested_size);
        allocator_unlock();
        return allocation->pointer;
    }
    allocator_unlock();
    free(allocation);
    free(free_reserve);
    report_error("Vulkan memory pool is exhausted or fragmented");
    return NULL;
}

static void insert_free_block(FreeBlock *block, VkDeviceSize offset,
                              VkDeviceSize size) {
    FreeBlock **link = &g_vulkan.free_blocks;

    while (*link != NULL && (*link)->offset < offset) {
        link = &(*link)->next;
    }
    block->offset = offset;
    block->size = size;
    block->next = *link;
    *link = block;

    if (block->next != NULL &&
        block->offset + block->size == block->next->offset) {
        FreeBlock *next = block->next;
        block->size += next->size;
        block->next = next->next;
        free(next);
    }
    if (link != &g_vulkan.free_blocks) {
        FreeBlock *previous = g_vulkan.free_blocks;
        while (previous->next != block) {
            previous = previous->next;
        }
        if (previous->offset + previous->size == block->offset) {
            previous->size += block->size;
            previous->next = block->next;
            free(block);
        }
    }
}

void vk_free_vram(void *pointer) {
    Allocation **link;
    Allocation *allocation;

    if (pointer == NULL) {
        return;
    }
    if (!g_vulkan.initialized) {
        report_error("vk_free_vram called before successful initialization");
        return;
    }
    allocator_lock();
    link = &g_vulkan.allocations;
    while (*link != NULL && (*link)->pointer != pointer) {
        link = &(*link)->next;
    }
    if (*link == NULL) {
        allocator_unlock();
        report_error("vk_free_vram received an unknown or already-freed pointer");
        return;
    }
    allocation = *link;
    *link = allocation->next;
    insert_free_block(allocation->free_reserve, allocation->offset,
                      allocation->size);
    allocator_unlock();
    free(allocation);
}

int vk_get_vram_allocation(void *pointer, VkBuffer *buffer,
                           VkDeviceSize *offset, VkDeviceSize *size) {
    Allocation *allocation;

    if (pointer == NULL || buffer == NULL || offset == NULL || size == NULL) {
        report_error("vk_get_vram_allocation requires non-null arguments");
        return -1;
    }
    if (!g_vulkan.initialized) {
        report_error("vk_get_vram_allocation called before initialization");
        return -1;
    }
    allocator_lock();
    for (allocation = g_vulkan.allocations; allocation != NULL;
         allocation = allocation->next) {
        if (allocation->pointer == pointer) {
            *buffer = g_vulkan.pool_buffer;
            *offset = allocation->offset;
            *size = allocation->size;
            allocator_unlock();
            return 0;
        }
    }
    allocator_unlock();
    report_error("allocation pointer is unknown or has already been freed");
    return -1;
}

static uint32_t byte_swap_u32(uint32_t value) {
    return ((value & UINT32_C(0x000000ff)) << 24) |
           ((value & UINT32_C(0x0000ff00)) << 8) |
           ((value & UINT32_C(0x00ff0000)) >> 8) |
           ((value & UINT32_C(0xff000000)) >> 24);
}

VkShaderModule vk_load_spirv_shader(const char *path) {
    FILE *file;
    long file_size;
    size_t byte_count;
    uint32_t *code;
    uint32_t magic;
    size_t i;
    VkShaderModuleCreateInfo shader_info;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkResult result;

    if (!g_vulkan.initialized || path == NULL || path[0] == '\0') {
        report_error("shader loading requires an initialized device and path");
        return VK_NULL_HANDLE;
    }
    file = fopen(path, "rb");
    if (file == NULL) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: cannot open SPIR-V file '%s': %s\n",
                        path, strerror(errno));
        return VK_NULL_HANDLE;
    }
    if (fseek(file, 0, SEEK_END) != 0 || (file_size = ftell(file)) < 0 ||
        fseek(file, 0, SEEK_SET) != 0) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: cannot determine SPIR-V file size '%s'\n",
                        path);
        fclose(file);
        return VK_NULL_HANDLE;
    }
    if (file_size < 4 || (file_size % 4) != 0 ||
        (uintmax_t)file_size > (uintmax_t)SIZE_MAX) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: invalid SPIR-V file size in '%s'\n",
                        path);
        fclose(file);
        return VK_NULL_HANDLE;
    }
    byte_count = (size_t)file_size;
    code = (uint32_t *)malloc(byte_count);
    if (code == NULL) {
        report_error("unable to allocate SPIR-V file buffer");
        fclose(file);
        return VK_NULL_HANDLE;
    }
    if (fread(code, 1, byte_count, file) != byte_count) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: failed to read SPIR-V file '%s'\n",
                        path);
        free(code);
        fclose(file);
        return VK_NULL_HANDLE;
    }
    fclose(file);

    magic = code[0];
    if (magic == byte_swap_u32(CHEETAH_SPIRV_MAGIC)) {
        for (i = 0; i < byte_count / sizeof(*code); ++i) {
            code[i] = byte_swap_u32(code[i]);
        }
        magic = code[0];
    }
    if (magic != CHEETAH_SPIRV_MAGIC) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: invalid SPIR-V magic in '%s'\n", path);
        free(code);
        return VK_NULL_HANDLE;
    }

    memset(&shader_info, 0, sizeof(shader_info));
    shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader_info.codeSize = byte_count;
    shader_info.pCode = code;
    result = vkCreateShaderModule(g_vulkan.device, &shader_info, NULL, &shader);
    free(code);
    if (check_vk_result(result, "vkCreateShaderModule") != 0) {
        return VK_NULL_HANDLE;
    }
    return shader;
}

VkPipeline vk_create_compute_pipeline(VkShaderModule shader,
                                      VkPipelineLayout layout,
                                      const char *entry_point) {
    VkComputePipelineCreateInfo pipeline_info;
    VkPipelineShaderStageCreateInfo stage_info;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult result;

    if (!g_vulkan.initialized || shader == VK_NULL_HANDLE ||
        layout == VK_NULL_HANDLE || entry_point == NULL ||
        entry_point[0] == '\0') {
        report_error("compute pipeline requires initialized device, shader, "
                     "layout, and entry point");
        return VK_NULL_HANDLE;
    }
    memset(&stage_info, 0, sizeof(stage_info));
    stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_info.module = shader;
    stage_info.pName = entry_point;

    memset(&pipeline_info, 0, sizeof(pipeline_info));
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = stage_info;
    pipeline_info.layout = layout;
    pipeline_info.basePipelineIndex = -1;
    result = vkCreateComputePipelines(g_vulkan.device, VK_NULL_HANDLE, 1,
                                      &pipeline_info, NULL, &pipeline);
    if (check_vk_result(result, "vkCreateComputePipelines") != 0) {
        return VK_NULL_HANDLE;
    }
    return pipeline;
}

static void destroy_matmul_pipeline(void) {
    if (g_vulkan.device != VK_NULL_HANDLE) {
        if (g_matmul_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(g_vulkan.device, g_matmul_pipeline, NULL);
        }
        if (g_matmul_bf16_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(g_vulkan.device, g_matmul_bf16_pipeline, NULL);
        }
        if (g_matmul_gemv_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(g_vulkan.device, g_matmul_gemv_pipeline, NULL);
        }
        if (g_matmul_gemv_bf16_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(g_vulkan.device, g_matmul_gemv_bf16_pipeline,
                              NULL);
        }
        {
            size_t slot;
            for (slot = 0; slot < CHEETAH_QUANT_PIPELINE_SLOTS; ++slot) {
                if (g_matmul_gemv_quant_pipelines[slot] != VK_NULL_HANDLE) {
                    vkDestroyPipeline(g_vulkan.device,
                                      g_matmul_gemv_quant_pipelines[slot],
                                      NULL);
                }
                if (g_matmul_quant_pipelines[slot] != VK_NULL_HANDLE) {
                    vkDestroyPipeline(g_vulkan.device,
                                      g_matmul_quant_pipelines[slot], NULL);
                }
            }
        }
        if (g_qwen_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(g_vulkan.device, g_qwen_pipeline, NULL);
        }
        for (int i = 0; i < CHEETAH_CUSTOM_PIPELINE_SLOTS; ++i) {
            if (g_custom_pipelines[i].pipeline != VK_NULL_HANDLE) {
                vkDestroyPipeline(g_vulkan.device,
                                  g_custom_pipelines[i].pipeline, NULL);
                g_custom_pipelines[i].pipeline = VK_NULL_HANDLE;
                g_custom_pipelines[i].path[0] = '\0';
            }
        }
        if (g_matmul_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(g_vulkan.device,
                                    g_matmul_pipeline_layout, NULL);
        }
        if (g_matmul_descriptor_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(g_vulkan.device,
                                         g_matmul_descriptor_layout, NULL);
        }
        if (g_qwen_pipeline_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(g_vulkan.device, g_qwen_pipeline_layout,
                                    NULL);
        }
        if (g_qwen_descriptor_layout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(g_vulkan.device,
                                         g_qwen_descriptor_layout, NULL);
        }
    }
    g_matmul_pipeline = VK_NULL_HANDLE;
    g_matmul_bf16_pipeline = VK_NULL_HANDLE;
    memset(g_matmul_quant_pipelines, 0, sizeof(g_matmul_quant_pipelines));
    g_matmul_pipeline_layout = VK_NULL_HANDLE;
    g_matmul_descriptor_layout = VK_NULL_HANDLE;
    g_qwen_pipeline = VK_NULL_HANDLE;
    g_qwen_pipeline_layout = VK_NULL_HANDLE;
    g_qwen_descriptor_layout = VK_NULL_HANDLE;
}

static int ensure_matmul_pipeline(int bfloat16_weights) {
    VkDescriptorSetLayoutBinding bindings[3];
    VkDescriptorSetLayoutCreateInfo descriptor_layout_info;
    VkPushConstantRange push_constant;
    VkPipelineLayoutCreateInfo pipeline_layout_info;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkResult result;
    VkPipeline *pipeline = bfloat16_weights ? &g_matmul_bf16_pipeline
                                            : &g_matmul_pipeline;
    const char *shader_path = getenv(bfloat16_weights
                                         ? "CHEETAH_MATMUL_BF16_SPV"
                                         : "CHEETAH_MATMUL_SPV");

    if (*pipeline != VK_NULL_HANDLE) {
        return 0;
    }
    if (shader_path == NULL || shader_path[0] == '\0') {
        shader_path = bfloat16_weights ? CHEETAH_DEFAULT_MATMUL_BF16_SPV
                                       : CHEETAH_DEFAULT_MATMUL_SPV;
    }
    if (g_matmul_descriptor_layout == VK_NULL_HANDLE) {
        memset(bindings, 0, sizeof(bindings));
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        memset(&descriptor_layout_info, 0, sizeof(descriptor_layout_info));
        descriptor_layout_info.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptor_layout_info.bindingCount = 3;
        descriptor_layout_info.pBindings = bindings;
        result = vkCreateDescriptorSetLayout(g_vulkan.device,
                                              &descriptor_layout_info, NULL,
                                              &g_matmul_descriptor_layout);
        if (check_vk_result(result, "vkCreateDescriptorSetLayout(matmul)") != 0) {
            return -1;
        }
    }
    if (g_matmul_pipeline_layout == VK_NULL_HANDLE) {
        memset(&push_constant, 0, sizeof(push_constant));
        push_constant.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_constant.offset = 0;
            push_constant.size = 4 * sizeof(uint32_t);
        memset(&pipeline_layout_info, 0, sizeof(pipeline_layout_info));
        pipeline_layout_info.sType =
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &g_matmul_descriptor_layout;
        pipeline_layout_info.pushConstantRangeCount = 1;
        pipeline_layout_info.pPushConstantRanges = &push_constant;
        result = vkCreatePipelineLayout(g_vulkan.device, &pipeline_layout_info,
                                        NULL, &g_matmul_pipeline_layout);
        if (check_vk_result(result, "vkCreatePipelineLayout(matmul)") != 0) {
            return -1;
        }
    }
    shader = vk_load_spirv_shader(shader_path);
    if (shader == VK_NULL_HANDLE) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: unable to load matmul shader '%s'\n",
                        shader_path);
        return -1;
    }
    *pipeline = vk_create_compute_pipeline(shader, g_matmul_pipeline_layout,
                                          "main");
    vkDestroyShaderModule(g_vulkan.device, shader, NULL);
    if (*pipeline == VK_NULL_HANDLE) {
        return -1;
    }
    return 0;
}

/* The M=1 GEMV specialization of ensure_matmul_pipeline: same descriptor
 * layout and push-constant range, GEMV shader, one thread per output. */
static int ensure_matmul_gemv_pipeline(int bfloat16_weights) {
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline *pipeline = bfloat16_weights ? &g_matmul_gemv_bf16_pipeline
                                            : &g_matmul_gemv_pipeline;
    const char *shader_path = getenv(bfloat16_weights
                                         ? "CHEETAH_MATMUL_GEMV_BF16_SPV"
                                         : "CHEETAH_MATMUL_GEMV_F32_SPV");

    if (*pipeline != VK_NULL_HANDLE) {
        return 0;
    }
    if (shader_path == NULL || shader_path[0] == '\0') {
        shader_path = bfloat16_weights ? CHEETAH_DEFAULT_MATMUL_GEMV_BF16_SPV
                                       : CHEETAH_DEFAULT_MATMUL_GEMV_F32_SPV;
    }
    if (ensure_matmul_pipeline(bfloat16_weights) != 0) {
        return -1; /* owns the shared descriptor/pipeline layout setup */
    }
    shader = vk_load_spirv_shader(shader_path);
    if (shader == VK_NULL_HANDLE) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: unable to load GEMV matmul shader '%s'\n",
                        shader_path);
        return -1;
    }
    *pipeline = vk_create_compute_pipeline(shader, g_matmul_pipeline_layout,
                                          "main");
    vkDestroyShaderModule(g_vulkan.device, shader, NULL);
    if (*pipeline == VK_NULL_HANDLE) {
        return -1;
    }
    return 0;
}

/* The M=1 GEMV specialization of a quantized format's matmul pipeline. */
static int ensure_matmul_gemv_quant_pipeline(
    const struct QuantFormatInfo *format) {
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline *slot = quant_pipeline_slot(format->weight_format);
    VkPipeline *gemv_slot =
        &g_matmul_gemv_quant_pipelines[format->weight_format -
                                       CHEETAH_QUANT_PIPELINE_BASE];
    const char *env_value = getenv(format->gemv_shader_env);
    const char *shader_path =
        env_value != NULL && env_value[0] != '\0' ? env_value
                                                  : format->gemv_default_shader;

    if (*gemv_slot != VK_NULL_HANDLE) {
        return 0;
    }
    if (slot == NULL ||
        (*slot == VK_NULL_HANDLE &&
         ensure_matmul_quant_pipeline(format) != 0)) {
        return -1; /* owns the shared descriptor/pipeline layout setup */
    }
    shader = vk_load_spirv_shader(shader_path);
    if (shader == VK_NULL_HANDLE) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: unable to load the quantized GEMV shader '%s'\n",
                        shader_path);
        return -1;
    }
    *gemv_slot = vk_create_compute_pipeline(shader, g_matmul_pipeline_layout,
                                            "main");
    vkDestroyShaderModule(g_vulkan.device, shader, NULL);
    if (*gemv_slot == VK_NULL_HANDLE) {
        return -1;
    }
    return 0;
}

static int ensure_qwen_pipeline(void) {
    VkDescriptorSetLayoutBinding bindings[5];
    VkDescriptorSetLayoutCreateInfo descriptor_info;
    VkPushConstantRange push_constant;
    VkPipelineLayoutCreateInfo pipeline_info;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkResult result;
    const char *shader_path = getenv("CHEETAH_QWEN_OPS_SPV");

    if (g_qwen_pipeline != VK_NULL_HANDLE) return 0;
    if (shader_path == NULL || shader_path[0] == '\0') {
        shader_path = CHEETAH_DEFAULT_SHARED_OPS_SPV;
    }
    if (g_qwen_descriptor_layout == VK_NULL_HANDLE) {
        memset(bindings, 0, sizeof(bindings));
        for (uint32_t i = 0; i < 5; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        memset(&descriptor_info, 0, sizeof(descriptor_info));
        descriptor_info.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptor_info.bindingCount = 5;
        descriptor_info.pBindings = bindings;
        result = vkCreateDescriptorSetLayout(g_vulkan.device, &descriptor_info,
                                              NULL, &g_qwen_descriptor_layout);
        if (check_vk_result(result, "vkCreateDescriptorSetLayout(qwen)") != 0)
            return -1;
    }
    if (g_qwen_pipeline_layout == VK_NULL_HANDLE) {
        memset(&push_constant, 0, sizeof(push_constant));
        push_constant.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_constant.size = 8 * sizeof(uint32_t);
        memset(&pipeline_info, 0, sizeof(pipeline_info));
        pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_info.setLayoutCount = 1;
        pipeline_info.pSetLayouts = &g_qwen_descriptor_layout;
        pipeline_info.pushConstantRangeCount = 1;
        pipeline_info.pPushConstantRanges = &push_constant;
        result = vkCreatePipelineLayout(g_vulkan.device, &pipeline_info, NULL,
                                        &g_qwen_pipeline_layout);
        if (check_vk_result(result, "vkCreatePipelineLayout(qwen)") != 0)
            return -1;
    }
    shader = vk_load_spirv_shader(shader_path);
    if (shader == VK_NULL_HANDLE) {
        CHEETAH_FPRINTF(stderr, CHEETAH_COLOR_RED,
                        "cheetah-vulkan: unable to load Qwen ops shader '%s'\n",
                        shader_path);
        return -1;
    }
    g_qwen_pipeline =
        vk_create_compute_pipeline(shader, g_qwen_pipeline_layout, "main");
    vkDestroyShaderModule(g_vulkan.device, shader, NULL);
    return g_qwen_pipeline == VK_NULL_HANDLE ? -1 : 0;
}

int vk_qwen_prepare(void) {
    int status;
    if (!g_vulkan.initialized) {
        report_error("Vulkan device is not initialized");
        return -1;
    }
    matmul_lock();
    status = ensure_qwen_pipeline();
    matmul_unlock();
    return status;
}

static int run_qwen_compute_with_device(const void *const sources[5],
                                        void *const destinations[5],
                                        const size_t byte_sizes[5],
                                        const uint32_t parameters[8],
                                        void *const device_sources[5],
                                        uint32_t group_count_x) {
    void *device_buffers[5] = {NULL, NULL, NULL, NULL, NULL};
    int device_owned[5] = {0, 0, 0, 0, 0};
    VkBuffer buffers[5];
    VkDeviceSize offsets[5];
    VkDeviceSize ranges[5];
    VkDescriptorBufferInfo buffer_infos[5];
    VkWriteDescriptorSet writes[5];
    VkDescriptorPoolSize pool_size;
    VkDescriptorPoolCreateInfo pool_info;
    VkDescriptorSetAllocateInfo set_info;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo command_info;
    VkCommandBufferBeginInfo begin_info;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_info;
    VkFence fence = VK_NULL_HANDLE;
    VkSubmitInfo submit_info;
    VkResult result;
    int command_allocated = 0;
    int submitted = 0;
    int completed = 0;
    int status = -1;
    uint32_t i;

    if (!g_vulkan.initialized || parameters == NULL || group_count_x == 0) {
        report_error("invalid Qwen compute dispatch");
        return -1;
    }
    if (group_count_x > g_vulkan.properties.limits.maxComputeWorkGroupCount[0]) {
        report_error("Qwen dispatch exceeds maxComputeWorkGroupCount");
        return -1;
    }
    matmul_lock();
    g_vk_profile.op_calls += 1;
    if (ensure_qwen_pipeline() != 0) goto cleanup;
    for (i = 0; i < 5; ++i) {
        size_t allocation_size;
        if (byte_sizes[i] > SIZE_MAX - 3) {
            report_error("Qwen buffer size overflows size_t");
            goto cleanup;
        }
        allocation_size = (byte_sizes[i] + 3U) & ~(size_t)3U;
        if (allocation_size == 0) allocation_size = 4;
        if ((VkDeviceSize)allocation_size >
            g_vulkan.properties.limits.maxStorageBufferRange) {
            report_error("Qwen tensor exceeds maxStorageBufferRange");
            goto cleanup;
        }
        if (device_sources != NULL && device_sources[i] != NULL) {
            /* Caller-owned persistent device memory (the device-resident KV
             * cache): bound in place, never allocated, uploaded, or freed
             * through this dispatch. Source-only slots. */
            if (destinations[i] != NULL) {
                report_error("device-resident slots cannot be destinations");
                goto cleanup;
            }
            if (sources[i] != NULL) {
                report_error("a slot cannot be both device-resident and host-supplied");
                goto cleanup;
            }
            device_buffers[i] = device_sources[i];
            device_owned[i] = 1;
            if (vk_get_vram_allocation(device_buffers[i], &buffers[i],
                                       &offsets[i], &ranges[i]) != 0) {
                goto cleanup;
            }
            buffer_infos[i].buffer = buffers[i];
            buffer_infos[i].offset = offsets[i];
            buffer_infos[i].range = ranges[i];
            continue;
        }
        device_buffers[i] = vk_alloc_vram(allocation_size);
        if (device_buffers[i] == NULL) goto cleanup;
        if (sources[i] != NULL && byte_sizes[i] > 0) {
            profile_upload(device_buffers[i], sources[i], byte_sizes[i]);
        } else {
            memset(device_buffers[i], 0, allocation_size);
        }
        if (destinations[i] != NULL) {
            memset(device_buffers[i], 0, allocation_size);
        }
        if (vk_get_vram_allocation(device_buffers[i], &buffers[i],
                                   &offsets[i], &ranges[i]) != 0) {
            goto cleanup;
        }
        buffer_infos[i].buffer = buffers[i];
        buffer_infos[i].offset = offsets[i];
        buffer_infos[i].range = ranges[i];
    }
    memset(&pool_size, 0, sizeof(pool_size));
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 5;
    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    result = vkCreateDescriptorPool(g_vulkan.device, &pool_info, NULL,
                                    &descriptor_pool);
    if (check_vk_result(result, "vkCreateDescriptorPool(qwen)") != 0)
        goto cleanup;
    memset(&set_info, 0, sizeof(set_info));
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_info.descriptorPool = descriptor_pool;
    set_info.descriptorSetCount = 1;
    set_info.pSetLayouts = &g_qwen_descriptor_layout;
    result = vkAllocateDescriptorSets(g_vulkan.device, &set_info,
                                      &descriptor_set);
    if (check_vk_result(result, "vkAllocateDescriptorSets(qwen)") != 0)
        goto cleanup;
    memset(writes, 0, sizeof(writes));
    for (i = 0; i < 5; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptor_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffer_infos[i];
    }
    vkUpdateDescriptorSets(g_vulkan.device, 5, writes, 0, NULL);

    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_info.commandPool = g_vulkan.command_pool;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    result = vkAllocateCommandBuffers(g_vulkan.device, &command_info,
                                      &command_buffer);
    if (check_vk_result(result, "vkAllocateCommandBuffers(qwen)") != 0)
        goto cleanup;
    command_allocated = 1;
    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    result = vkBeginCommandBuffer(command_buffer, &begin_info);
    if (check_vk_result(result, "vkBeginCommandBuffer(qwen)") != 0)
        goto cleanup;
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      g_qwen_pipeline);
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_qwen_pipeline_layout, 0, 1, &descriptor_set,
                            0, NULL);
    vkCmdPushConstants(command_buffer, g_qwen_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       8 * sizeof(uint32_t), parameters);
    vkCmdDispatch(command_buffer, group_count_x, 1, 1);
    result = vkEndCommandBuffer(command_buffer);
    if (check_vk_result(result, "vkEndCommandBuffer(qwen)") != 0)
        goto cleanup;
    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    result = vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence);
    if (check_vk_result(result, "vkCreateFence(qwen)") != 0) goto cleanup;
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    result = vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence);
    if (check_vk_result(result, "vkQueueSubmit(qwen)") != 0) goto cleanup;
    submitted = 1;
    result = profile_wait_fences(g_vulkan.device, fence);
    if (check_vk_result(result, "vkWaitForFences(qwen)") != 0) goto cleanup;
    completed = 1;
    for (i = 0; i < 5; ++i) {
        if (destinations[i] != NULL && byte_sizes[i] > 0) {
            profile_copyback(destinations[i], device_buffers[i],
                             byte_sizes[i]);
        }
    }
    status = 0;

cleanup:
    if (fence != VK_NULL_HANDLE) vkDestroyFence(g_vulkan.device, fence, NULL);
    if (command_allocated) {
        if (submitted && !completed) {
            VkResult idle_result = vkDeviceWaitIdle(g_vulkan.device);
            (void)check_vk_result(idle_result, "vkDeviceWaitIdle(qwen cleanup)");
        }
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g_vulkan.device, descriptor_pool, NULL);
    }
    for (i = 0; i < 5; ++i) {
        if (device_buffers[i] != NULL && !device_owned[i]) vk_free_vram(device_buffers[i]);
    }
    matmul_unlock();
    return status;
}

/* Host-pointer dispatch for the qwen operator set: every slot allocates and
 * uploads through the pool. The `device_sources` variant above binds
 * caller-owned persistent device memory (the device-resident KV cache). */
static int run_qwen_compute(const void *const sources[5],
                            void *const destinations[5],
                            const size_t byte_sizes[5],
                            const uint32_t parameters[8],
                            uint32_t group_count_x) {
    return run_qwen_compute_with_device(sources, destinations, byte_sizes,
                                        parameters, NULL, group_count_x);
}

/* Resolve (env override or default) and lazily build a compute pipeline for a
 * custom catalog shader. Custom shaders reuse g_qwen_pipeline_layout, so they
 * must conform to the shared_ops layout: 5 storage buffers (b0/b1 read, b2/b3
 * write, b4 read), 8 uint push constants, local_size_x = 64, entry "main".
 * Caller must hold matmul_lock and must have ensured g_qwen_pipeline_layout. */
static int ensure_custom_pipeline(const char *shader_env,
                                  const char *default_shader,
                                  VkPipeline *out_pipeline) {
    const char *env_value = getenv(shader_env);
    const char *shader_path =
        env_value != NULL && env_value[0] != '\0' ? env_value : default_shader;
    if (shader_path == NULL || shader_path[0] == '\0') {
        report_error("custom op shader has no resolvable path");
        return -1;
    }
    for (int i = 0; i < CHEETAH_CUSTOM_PIPELINE_SLOTS; ++i) {
        if (g_custom_pipelines[i].pipeline != VK_NULL_HANDLE &&
            strcmp(g_custom_pipelines[i].path, shader_path) == 0) {
            *out_pipeline = g_custom_pipelines[i].pipeline;
            return 0;
        }
    }
    int slot = -1;
    for (int i = 0; i < CHEETAH_CUSTOM_PIPELINE_SLOTS; ++i) {
        if (g_custom_pipelines[i].pipeline == VK_NULL_HANDLE) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        report_error("too many distinct custom op shaders (cache full)");
        return -1;
    }
    VkShaderModule shader = vk_load_spirv_shader(shader_path);
    if (shader == VK_NULL_HANDLE) {
        report_error("unable to load custom op shader");
        return -1;
    }
    VkPipeline pipeline =
        vk_create_compute_pipeline(shader, g_qwen_pipeline_layout, "main");
    vkDestroyShaderModule(g_vulkan.device, shader, NULL);
    if (pipeline == VK_NULL_HANDLE) {
        report_error("unable to create custom op pipeline");
        return -1;
    }
    strncpy(g_custom_pipelines[slot].path, shader_path,
            sizeof(g_custom_pipelines[slot].path) - 1);
    g_custom_pipelines[slot].path[sizeof(g_custom_pipelines[slot].path) - 1] =
        '\0';
    g_custom_pipelines[slot].pipeline = pipeline;
    *out_pipeline = pipeline;
    return 0;
}

/* Generic operator dispatch (xxx_ops catalog, op codes >= 10). Identical to
 * run_qwen_compute except buffer initialization: when a slot is both a source
 * and a destination (recurrent state, read-modify-write), the host data is
 * copied in and preserved instead of being zeroed, so the shader can read the
 * previous state before overwriting it. Destination-only slots are still
 * zeroed; source-only slots are never copied back. When custom_shader_env is
 * non-NULL a custom-shader pipeline is bound instead of g_qwen_pipeline. */
static int run_op_compute_with_device(const char *custom_shader_env,
                                      const char *custom_default_spv,
                                      const void *const sources[5],
                                      void *const destinations[5],
                                      const size_t byte_sizes[5],
                                      const uint32_t parameters[8],
                                      void *const device_sources[5],
                                      uint32_t group_count_x) {
    void *device_buffers[5] = {NULL, NULL, NULL, NULL, NULL};
    int device_owned[5] = {0, 0, 0, 0, 0};
    VkBuffer buffers[5];
    VkDeviceSize offsets[5];
    VkDeviceSize ranges[5];
    VkDescriptorBufferInfo buffer_infos[5];
    VkWriteDescriptorSet writes[5];
    VkDescriptorPoolSize pool_size;
    VkDescriptorPoolCreateInfo pool_info;
    VkDescriptorSetAllocateInfo set_info;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo command_info;
    VkCommandBufferBeginInfo begin_info;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_info;
    VkFence fence = VK_NULL_HANDLE;
    VkSubmitInfo submit_info;
    VkResult result;
    int command_allocated = 0;
    int submitted = 0;
    int completed = 0;
    int status = -1;
    uint32_t i;
    VkPipeline pipeline = VK_NULL_HANDLE;

    if (!g_vulkan.initialized || parameters == NULL || group_count_x == 0) {
        report_error("invalid operator dispatch");
        return -1;
    }
    if (group_count_x > g_vulkan.properties.limits.maxComputeWorkGroupCount[0]) {
        report_error("operator dispatch exceeds maxComputeWorkGroupCount");
        return -1;
    }
    matmul_lock();
    g_vk_profile.op_calls += 1;
    if (ensure_qwen_pipeline() != 0) goto cleanup;
    pipeline = g_qwen_pipeline;
    if (custom_shader_env != NULL) {
        if (ensure_custom_pipeline(custom_shader_env, custom_default_spv,
                                   &pipeline) != 0) goto cleanup;
    }
    for (i = 0; i < 5; ++i) {
        size_t allocation_size;
        if (byte_sizes[i] > SIZE_MAX - 3) {
            report_error("operator buffer size overflows size_t");
            goto cleanup;
        }
        allocation_size = (byte_sizes[i] + 3U) & ~(size_t)3U;
        if (allocation_size == 0) allocation_size = 4;
        if ((VkDeviceSize)allocation_size >
            g_vulkan.properties.limits.maxStorageBufferRange) {
            report_error("operator tensor exceeds maxStorageBufferRange");
            goto cleanup;
        }
        if (device_sources != NULL && device_sources[i] != NULL) {
            /* Caller-owned persistent device memory (device-resident state):
             * bound in place, never allocated, uploaded, or freed here.
             * Source-only slots. */
            if (destinations[i] != NULL) {
                report_error("device-resident slots cannot be destinations");
                goto cleanup;
            }
            if (sources[i] != NULL) {
                report_error("a slot cannot be both device-resident and host-supplied");
                goto cleanup;
            }
            device_buffers[i] = device_sources[i];
            device_owned[i] = 1;
            if (vk_get_vram_allocation(device_buffers[i], &buffers[i],
                                       &offsets[i], &ranges[i]) != 0) {
                goto cleanup;
            }
            buffer_infos[i].buffer = buffers[i];
            buffer_infos[i].offset = offsets[i];
            buffer_infos[i].range = ranges[i];
            continue;
        }
        device_buffers[i] = vk_alloc_vram(allocation_size);
        if (device_buffers[i] == NULL) goto cleanup;
        if (sources[i] != NULL && byte_sizes[i] > 0) {
            profile_upload(device_buffers[i], sources[i], byte_sizes[i]);
        } else {
            memset(device_buffers[i], 0, allocation_size);
        }
        if (vk_get_vram_allocation(device_buffers[i], &buffers[i],
                                   &offsets[i], &ranges[i]) != 0) {
            goto cleanup;
        }
        buffer_infos[i].buffer = buffers[i];
        buffer_infos[i].offset = offsets[i];
        buffer_infos[i].range = ranges[i];
    }
    memset(&pool_size, 0, sizeof(pool_size));
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 5;
    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    result = vkCreateDescriptorPool(g_vulkan.device, &pool_info, NULL,
                                    &descriptor_pool);
    if (check_vk_result(result, "vkCreateDescriptorPool(op)") != 0)
        goto cleanup;
    memset(&set_info, 0, sizeof(set_info));
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_info.descriptorPool = descriptor_pool;
    set_info.descriptorSetCount = 1;
    set_info.pSetLayouts = &g_qwen_descriptor_layout;
    result = vkAllocateDescriptorSets(g_vulkan.device, &set_info,
                                      &descriptor_set);
    if (check_vk_result(result, "vkAllocateDescriptorSets(op)") != 0)
        goto cleanup;
    memset(writes, 0, sizeof(writes));
    for (i = 0; i < 5; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptor_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffer_infos[i];
    }
    vkUpdateDescriptorSets(g_vulkan.device, 5, writes, 0, NULL);

    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_info.commandPool = g_vulkan.command_pool;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    result = vkAllocateCommandBuffers(g_vulkan.device, &command_info,
                                      &command_buffer);
    if (check_vk_result(result, "vkAllocateCommandBuffers(op)") != 0)
        goto cleanup;
    command_allocated = 1;
    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    result = vkBeginCommandBuffer(command_buffer, &begin_info);
    if (check_vk_result(result, "vkBeginCommandBuffer(op)") != 0)
        goto cleanup;
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      pipeline);
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_qwen_pipeline_layout, 0, 1, &descriptor_set,
                            0, NULL);
    vkCmdPushConstants(command_buffer, g_qwen_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       8 * sizeof(uint32_t), parameters);
    vkCmdDispatch(command_buffer, group_count_x, 1, 1);
    result = vkEndCommandBuffer(command_buffer);
    if (check_vk_result(result, "vkEndCommandBuffer(op)") != 0)
        goto cleanup;
    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    result = vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence);
    if (check_vk_result(result, "vkCreateFence(op)") != 0) goto cleanup;
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    result = vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence);
    if (check_vk_result(result, "vkQueueSubmit(op)") != 0) goto cleanup;
    submitted = 1;
    result = profile_wait_fences(g_vulkan.device, fence);
    if (check_vk_result(result, "vkWaitForFences(op)") != 0) goto cleanup;
    completed = 1;
    for (i = 0; i < 5; ++i) {
        if (destinations[i] != NULL && byte_sizes[i] > 0) {
            profile_copyback(destinations[i], device_buffers[i],
                             byte_sizes[i]);
        }
    }
    status = 0;

cleanup:
    if (fence != VK_NULL_HANDLE) vkDestroyFence(g_vulkan.device, fence, NULL);
    if (command_allocated) {
        if (submitted && !completed) {
            VkResult idle_result = vkDeviceWaitIdle(g_vulkan.device);
            (void)check_vk_result(idle_result, "vkDeviceWaitIdle(op cleanup)");
        }
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g_vulkan.device, descriptor_pool, NULL);
    }
    for (i = 0; i < 5; ++i) {
        if (device_buffers[i] != NULL && !device_owned[i]) vk_free_vram(device_buffers[i]);
    }
    matmul_unlock();
    return status;
}

/* Host-pointer dispatch for the shared_ops catalog: every slot allocates and
 * uploads through the pool. The `device_sources` variant above binds
 * caller-owned persistent device memory. */
static int run_op_compute(const char *custom_shader_env,
                          const char *custom_default_spv,
                          const void *const sources[5],
                          void *const destinations[5],
                          const size_t byte_sizes[5],
                          const uint32_t parameters[8],
                          uint32_t group_count_x) {
    return run_op_compute_with_device(custom_shader_env, custom_default_spv,
                                      sources, destinations, byte_sizes,
                                      parameters, NULL, group_count_x);
}

static uint32_t ceil_div_u32(uint32_t numerator, uint32_t denominator) {
    return numerator / denominator + (numerator % denominator != 0);
}

static int tensor_element_count(uint32_t a, uint32_t b, uint32_t c,
                               uint64_t *count_out) {
    uint64_t count = a;
    if (b != 0 && count > UINT64_MAX / b) return -1;
    count *= b;
    if (c != 0 && count > UINT64_MAX / c) return -1;
    *count_out = count * c;
    return 0;
}

int vk_qwen_rms_norm(const float *input, const void *weight,
                     uint32_t weight_format, float *output, uint32_t rows,
                     uint32_t width, float epsilon) {
    const void *sources[5] = {input, weight, NULL, NULL, NULL};
    void *destinations[5] = {NULL, NULL, output, NULL, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    size_t input_bytes;
    size_t weight_element_size;
    size_t weight_bytes;
    if (input == NULL || weight == NULL || output == NULL ||
        rows == 0 || width == 0 || rows > INT_MAX || width > INT_MAX ||
        weight_format > 2 || !isfinite(epsilon) || epsilon < 0.0f ||
        matrix_byte_size((int)rows, (int)width, &input_bytes) != 0) {
        report_error("invalid arguments to vk_qwen_rms_norm");
        return -1;
    }
    weight_element_size = weight_format == 0 ? sizeof(float) : sizeof(uint16_t);
    if ((size_t)width > SIZE_MAX / weight_element_size) {
        report_error("Qwen normalization weight size overflows size_t");
        return -1;
    }
    weight_bytes = (size_t)width * weight_element_size;
    sizes[0] = input_bytes;
    sizes[1] = weight_bytes;
    sizes[2] = input_bytes;
    sizes[3] = 0;
    sizes[4] = 0;
    parameters[0] = 0;
    parameters[1] = rows;
    parameters[2] = width;
    memcpy(&parameters[3], &epsilon, sizeof(epsilon));
    parameters[4] = weight_format;
    return run_qwen_compute(sources, destinations, sizes, parameters,
                            ceil_div_u32(rows, 64));
}

int vk_qwen_layer_norm(const float *input, const void *weight,
                       const void *bias, uint32_t weight_format,
                       float *output, uint32_t rows, uint32_t width,
                       float epsilon) {
    const void *sources[5] = {input, weight, NULL, NULL, bias};
    void *destinations[5] = {NULL, NULL, output, NULL, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    size_t input_bytes;
    size_t weight_element_size;
    size_t weight_bytes;
    if (input == NULL || weight == NULL || bias == NULL || output == NULL ||
        rows == 0 || width == 0 || rows > INT_MAX || width > INT_MAX ||
        weight_format > 2 || !isfinite(epsilon) || epsilon < 0.0f ||
        matrix_byte_size((int)rows, (int)width, &input_bytes) != 0) {
        report_error("invalid arguments to vk_qwen_layer_norm");
        return -1;
    }
    weight_element_size = weight_format == 0 ? sizeof(float) : sizeof(uint16_t);
    if ((size_t)width > SIZE_MAX / weight_element_size) {
        report_error("layer normalization weight size overflows size_t");
        return -1;
    }
    weight_bytes = (size_t)width * weight_element_size;
    sizes[0] = input_bytes;
    sizes[1] = weight_bytes;
    sizes[2] = input_bytes;
    sizes[3] = 0;
    sizes[4] = weight_bytes;
    parameters[0] = 7;
    parameters[1] = rows;
    parameters[2] = width;
    memcpy(&parameters[3], &epsilon, sizeof(epsilon));
    parameters[4] = weight_format;
    return run_qwen_compute(sources, destinations, sizes, parameters,
                            ceil_div_u32(rows, 64));
}

int vk_qwen_elementwise(const float *a, const float *b, float *output,
                        size_t count, uint32_t operation) {
    const void *sources[5] = {a, b, NULL, NULL, NULL};
    void *destinations[5] = {NULL, NULL, output, NULL, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    size_t bytes;
    if (a == NULL || b == NULL || output == NULL || count == 0 ||
        (operation != 1 && operation != 2 &&
         operation != 5 && operation != 6) ||
        count > SIZE_MAX / sizeof(float)) {
        report_error("invalid arguments to vk_qwen_elementwise");
        return -1;
    }
    bytes = count * sizeof(float);
    sizes[0] = sizes[1] = sizes[2] = bytes;
    sizes[3] = sizes[4] = 0;
    parameters[0] = operation;
    if (count > UINT32_MAX) {
        report_error("Qwen elementwise count exceeds 32-bit shader indexing");
        return -1;
    }
    parameters[1] = (uint32_t)count;
    return run_qwen_compute(sources, destinations, sizes, parameters,
                            ceil_div_u32((uint32_t)count, 64));
}

int vk_qwen_rotary(const float *query, const float *keys,
                   float *query_output, float *key_output,
                   const float *freqs, uint32_t freq_count,
                   uint32_t sequence, uint32_t offset,
                   uint32_t query_heads, uint32_t kv_heads,
                   uint32_t head_dim, uint32_t rotary_dim) {
    const void *sources[5] = {query, keys, NULL, NULL, freqs};
    void *destinations[5] = {NULL, NULL, query_output, key_output, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    uint64_t query_count;
    uint64_t key_count;
    if (query == NULL || keys == NULL || query_output == NULL ||
        key_output == NULL || freqs == NULL || freq_count == 0 ||
        freq_count != rotary_dim / 2U ||
        sequence == 0 || query_heads == 0 ||
        kv_heads == 0 || head_dim == 0 || rotary_dim == 0 ||
        rotary_dim > head_dim ||
        query_heads % kv_heads != 0 || (head_dim & 1U) != 0 ||
        (rotary_dim & 1U) != 0) {
        report_error("invalid arguments to vk_qwen_rotary");
        return -1;
    }
    if (tensor_element_count(sequence, query_heads, head_dim, &query_count) != 0 ||
        tensor_element_count(sequence, kv_heads, head_dim, &key_count) != 0 ||
        query_count > SIZE_MAX / sizeof(float) ||
        key_count > SIZE_MAX / sizeof(float) ||
        query_count > UINT32_MAX ||
        key_count > UINT32_MAX - query_count) {
        report_error("Qwen rotary tensor exceeds supported shader indexing");
        return -1;
    }
    sizes[0] = sizes[2] = (size_t)query_count * sizeof(float);
    sizes[1] = sizes[3] = (size_t)key_count * sizeof(float);
    sizes[4] = (size_t)freq_count * sizeof(float);
    parameters[0] = 3;
    parameters[1] = sequence;
    parameters[2] = offset;
    parameters[3] = query_heads;
    parameters[4] = kv_heads;
    parameters[5] = head_dim;
    parameters[7] = rotary_dim;
    return run_qwen_compute(sources, destinations, sizes, parameters,
                            ceil_div_u32((uint32_t)(query_count + key_count), 64));
}

int vk_qwen_attention(const float *query, const float *keys,
                      const float *values, float *output,
                      uint32_t sequence, uint32_t offset,
                      uint32_t cache_len, uint32_t query_heads,
                      uint32_t kv_heads, uint32_t head_dim,
                      uint32_t sliding_window) {
    const void *sources[5] = {query, keys, NULL, NULL, values};
    void *destinations[5] = {NULL, NULL, NULL, output, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    uint64_t query_count;
    uint64_t kv_count;
    if (query == NULL || keys == NULL || values == NULL || output == NULL ||
        sequence == 0 || query_heads == 0 || kv_heads == 0 || head_dim == 0 ||
        query_heads % kv_heads != 0 || offset > UINT32_MAX - sequence ||
        cache_len < offset + sequence) {
        report_error("invalid arguments to vk_qwen_attention");
        return -1;
    }
    if (tensor_element_count(sequence, query_heads, head_dim, &query_count) != 0 ||
        tensor_element_count(cache_len, kv_heads, head_dim, &kv_count) != 0 ||
        query_count > UINT32_MAX || kv_count > UINT32_MAX ||
        query_count > SIZE_MAX / sizeof(float) ||
        kv_count > SIZE_MAX / sizeof(float) ||
        (uint64_t)sequence * query_heads > UINT32_MAX) {
        report_error("Qwen attention tensor exceeds supported shader indexing");
        return -1;
    }
    sizes[0] = sizes[3] = (size_t)query_count * sizeof(float);
    sizes[1] = sizes[4] = (size_t)kv_count * sizeof(float);
    sizes[2] = 0;
    parameters[0] = 4;
    parameters[1] = sequence;
    parameters[2] = offset;
    parameters[3] = cache_len;
    parameters[4] = query_heads;
    parameters[5] = kv_heads;
    parameters[6] = head_dim;
    parameters[7] = sliding_window;
    return run_qwen_compute(sources, destinations, sizes, parameters,
                            ceil_div_u32(sequence * query_heads, 64));
}

/* Attention over the device-resident KV cache: `keys`/`values` are pool
 * pointers to the layer's persistent KV buffers (bound in place, never
 * uploaded); the query still comes from host. Byte sizes describe the
 * visible cache (`cache_len` rows) — the bound range may be the whole
 * grown buffer, the shader reads only what `cache_len` indexes. */
int vk_qwen_attention_device(const float *query, void *keys, void *values,
                             float *output, uint32_t sequence, uint32_t offset,
                             uint32_t cache_len, uint32_t query_heads,
                             uint32_t kv_heads, uint32_t head_dim,
                             uint32_t sliding_window) {
    const void *sources[5] = {query, NULL, NULL, NULL, NULL};
    void *const device_sources[5] = {NULL, keys, NULL, NULL, values};
    void *destinations[5] = {NULL, NULL, NULL, output, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    uint64_t query_count;
    uint64_t kv_count;
    if (query == NULL || keys == NULL || values == NULL || output == NULL ||
        sequence == 0 || query_heads == 0 || kv_heads == 0 || head_dim == 0 ||
        query_heads % kv_heads != 0 || offset > UINT32_MAX - sequence ||
        cache_len < offset + sequence) {
        report_error("invalid arguments to vk_qwen_attention_device");
        return -1;
    }
    if (tensor_element_count(sequence, query_heads, head_dim, &query_count) != 0 ||
        tensor_element_count(cache_len, kv_heads, head_dim, &kv_count) != 0 ||
        query_count > UINT32_MAX || kv_count > UINT32_MAX ||
        query_count > SIZE_MAX / sizeof(float) ||
        kv_count > SIZE_MAX / sizeof(float) ||
        (uint64_t)sequence * query_heads > UINT32_MAX) {
        report_error("device attention tensor exceeds supported shader indexing");
        return -1;
    }
    sizes[0] = sizes[3] = (size_t)query_count * sizeof(float);
    sizes[1] = sizes[4] = (size_t)kv_count * sizeof(float);
    sizes[2] = 0;
    parameters[0] = 4;
    parameters[1] = sequence;
    parameters[2] = offset;
    parameters[3] = cache_len;
    parameters[4] = query_heads;
    parameters[5] = kv_heads;
    parameters[6] = head_dim;
    parameters[7] = sliding_window;
    return run_qwen_compute_with_device(sources, destinations, sizes, parameters,
                                        device_sources,
                                        ceil_div_u32(sequence * query_heads, 64));
}

/* Attention over the Q8 device-resident KV cache (shared op 20): the same
 * dispatch as vk_qwen_attention_device with the persistent buffers swapped
 * for int8 codes (keys/values) plus the interleaved scale buffer, and the
 * op code routed to the Q8 read path. Buffer byte sizes describe the visible
 * cache (`cache_len` rows) exactly as the f32 entry does. */
int vk_qwen_attention_device_q8(const float *query, void *key_codes,
                                void *value_codes, void *kv_scales,
                                float *output, uint32_t sequence,
                                uint32_t offset, uint32_t cache_len,
                                uint32_t query_heads, uint32_t kv_heads,
                                uint32_t head_dim, uint32_t sliding_window) {
    const void *sources[5] = {query, NULL, NULL, NULL, NULL};
    void *const device_sources[5] = {NULL, key_codes, kv_scales, NULL,
                                     value_codes};
    void *destinations[5] = {NULL, NULL, NULL, output, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    uint64_t query_count;
    uint64_t kv_count;
    if (query == NULL || key_codes == NULL || value_codes == NULL ||
        kv_scales == NULL || output == NULL || sequence == 0 ||
        query_heads == 0 || kv_heads == 0 || head_dim == 0 ||
        query_heads % kv_heads != 0 || offset > UINT32_MAX - sequence ||
        cache_len < offset + sequence) {
        report_error("invalid arguments to vk_qwen_attention_device_q8");
        return -1;
    }
    if (tensor_element_count(sequence, query_heads, head_dim, &query_count) != 0 ||
        tensor_element_count(cache_len, kv_heads, head_dim, &kv_count) != 0 ||
        query_count > UINT32_MAX || kv_count > UINT32_MAX ||
        query_count > SIZE_MAX / sizeof(float) ||
        kv_count > SIZE_MAX / sizeof(float) ||
        (uint64_t)sequence * query_heads > UINT32_MAX) {
        report_error("Q8 device attention tensor exceeds supported shader indexing");
        return -1;
    }
    sizes[0] = sizes[3] = (size_t)query_count * sizeof(float);
    sizes[1] = sizes[4] = (size_t)kv_count;
    sizes[2] = (size_t)cache_len * kv_heads * 2U * sizeof(float);
    parameters[0] = 20;
    parameters[1] = sequence;
    parameters[2] = offset;
    parameters[3] = cache_len;
    parameters[4] = query_heads;
    parameters[5] = kv_heads;
    parameters[6] = head_dim;
    parameters[7] = sliding_window;
    return run_qwen_compute_with_device(sources, destinations, sizes, parameters,
                                        device_sources,
                                        ceil_div_u32(sequence * query_heads, 64));
}

static int matrix_byte_size(int rows, int columns, size_t *bytes_out) {
    size_t row_count = (size_t)rows;
    size_t column_count = (size_t)columns;

    if (row_count > SIZE_MAX / column_count) {
        report_error("matrix element count overflows size_t");
        return -1;
    }
    row_count *= column_count;
    if (row_count > SIZE_MAX / sizeof(float)) {
        report_error("matrix byte size overflows size_t");
        return -1;
    }
    *bytes_out = row_count * sizeof(float);
    return 0;
}

static int vk_matmul_impl(const float *a, const void *b, float *c,
                          int m, int k, int n, int weight_format,
                          int transpose_b) {
    void *device_a = NULL;
    void *device_b = NULL;
    void *device_c = NULL;
    VkBuffer buffer_a = VK_NULL_HANDLE;
    VkBuffer buffer_b = VK_NULL_HANDLE;
    VkBuffer buffer_c = VK_NULL_HANDLE;
    VkDeviceSize offset_a = 0;
    VkDeviceSize offset_b = 0;
    VkDeviceSize offset_c = 0;
    VkDeviceSize size_a = 0;
    VkDeviceSize size_b = 0;
    VkDeviceSize size_c = 0;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorPoolSize descriptor_pool_size;
    VkDescriptorPoolCreateInfo descriptor_pool_info;
    VkDescriptorSetAllocateInfo descriptor_allocate_info;
    VkDescriptorBufferInfo buffer_infos[3];
    VkWriteDescriptorSet descriptor_writes[3];
    VkCommandBufferAllocateInfo command_allocate_info;
    VkCommandBufferBeginInfo command_begin_info;
    VkFenceCreateInfo fence_info;
    VkSubmitInfo submit_info;
    uint32_t dimensions[4];
    uint32_t groups_x;
    uint32_t groups_y;
    size_t bytes_a;
    size_t bytes_b;
    size_t bytes_c;
    int command_allocated = 0;
    int submitted = 0;
    int wait_succeeded = 0;
    int status = -1;
    VkResult result;

    if (a == NULL || b == NULL || c == NULL || m <= 0 || k <= 0 || n <= 0) {
        report_error("vk_matmul requires non-null matrices and positive dimensions");
        return -1;
    }
    if (!g_vulkan.initialized) {
        report_error("vk_matmul called before successful initialization");
        return -1;
    }
    if (matrix_byte_size(m, k, &bytes_a) != 0 ||
        matrix_byte_size(k, n, &bytes_b) != 0 ||
        matrix_byte_size(m, n, &bytes_c) != 0) {
        return -1;
    }
    if (weight_format != 0) {
        bytes_b /= 2;
        if ((bytes_b & 3U) != 0) {
            if (bytes_b > SIZE_MAX - 2) {
                report_error("BF16 weight buffer size overflows size_t");
                return -1;
            }
            bytes_b += 2;
        }
    }
    if (bytes_a / sizeof(float) > UINT32_MAX ||
        (weight_format != 0 ? bytes_b / sizeof(uint16_t)
                            : bytes_b / sizeof(float)) > UINT32_MAX ||
        bytes_c / sizeof(float) > UINT32_MAX) {
        report_error("matrix element count exceeds shader 32-bit indexing");
        return -1;
    }
    if (g_vulkan.properties.limits.maxComputeWorkGroupInvocations < 256 ||
        g_vulkan.properties.limits.maxComputeWorkGroupSize[0] < 16 ||
        g_vulkan.properties.limits.maxComputeWorkGroupSize[1] < 16) {
        report_error("device does not support the matmul shader's 16x16 workgroup");
        return -1;
    }
    groups_x = ((uint32_t)n + 15U) / 16U;
    groups_y = ((uint32_t)m + 15U) / 16U;
    if (groups_x > g_vulkan.properties.limits.maxComputeWorkGroupCount[0] ||
        groups_y > g_vulkan.properties.limits.maxComputeWorkGroupCount[1]) {
        report_error("matrix dimensions exceed device compute dispatch limits");
        return -1;
    }
    int use_gemv = m == 1;
    if (use_gemv) {
        /* M=1: the GEMV specialization computes each output element in one
         * thread — the 16x16 GEMM tile would mask 15/16 of its lanes. */
        groups_x = ((uint32_t)n + 63U) / 64U;
        groups_y = 1U;
    }
    if ((VkDeviceSize)bytes_a >
            g_vulkan.properties.limits.maxStorageBufferRange ||
        (VkDeviceSize)bytes_b >
            g_vulkan.properties.limits.maxStorageBufferRange ||
        (VkDeviceSize)bytes_c >
            g_vulkan.properties.limits.maxStorageBufferRange) {
        report_error("matrix allocation exceeds maxStorageBufferRange");
        return -1;
    }

    matmul_lock();
    g_vk_profile.op_calls += 1;
    if (ensure_matmul_pipeline(weight_format != 0) != 0) {
        goto cleanup;
    }
    if (use_gemv && ensure_matmul_gemv_pipeline(weight_format != 0) != 0) {
        goto cleanup;
    }
    device_a = vk_alloc_vram(bytes_a);
    device_b = vk_alloc_vram(bytes_b);
    device_c = vk_alloc_vram(bytes_c);
    if (device_a == NULL || device_b == NULL || device_c == NULL) {
        goto cleanup;
    }
    profile_upload(device_a, a, bytes_a);
    memset(device_b, 0, bytes_b);
    profile_upload(device_b, b, weight_format != 0
                            ? (size_t)k * (size_t)n * sizeof(uint16_t)
                            : bytes_b);
    memset(device_c, 0, bytes_c);
    if (vk_get_vram_allocation(device_a, &buffer_a, &offset_a, &size_a) != 0 ||
        vk_get_vram_allocation(device_b, &buffer_b, &offset_b, &size_b) != 0 ||
        vk_get_vram_allocation(device_c, &buffer_c, &offset_c, &size_c) != 0) {
        goto cleanup;
    }
    if (buffer_a != buffer_b || buffer_a != buffer_c) {
        report_error("matmul matrices do not share the expected Vulkan pool buffer");
        goto cleanup;
    }

    memset(&descriptor_pool_size, 0, sizeof(descriptor_pool_size));
    descriptor_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptor_pool_size.descriptorCount = 3;
    memset(&descriptor_pool_info, 0, sizeof(descriptor_pool_info));
    descriptor_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_info.maxSets = 1;
    descriptor_pool_info.poolSizeCount = 1;
    descriptor_pool_info.pPoolSizes = &descriptor_pool_size;
    result = vkCreateDescriptorPool(g_vulkan.device, &descriptor_pool_info,
                                    NULL, &descriptor_pool);
    if (check_vk_result(result, "vkCreateDescriptorPool(matmul)") != 0) {
        goto cleanup;
    }
    memset(&descriptor_allocate_info, 0, sizeof(descriptor_allocate_info));
    descriptor_allocate_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    descriptor_allocate_info.descriptorPool = descriptor_pool;
    descriptor_allocate_info.descriptorSetCount = 1;
    descriptor_allocate_info.pSetLayouts = &g_matmul_descriptor_layout;
    result = vkAllocateDescriptorSets(g_vulkan.device, &descriptor_allocate_info,
                                      &descriptor_set);
    if (check_vk_result(result, "vkAllocateDescriptorSets(matmul)") != 0) {
        goto cleanup;
    }

    buffer_infos[0].buffer = buffer_a;
    buffer_infos[0].offset = offset_a;
    buffer_infos[0].range = size_a;
    buffer_infos[1].buffer = buffer_b;
    buffer_infos[1].offset = offset_b;
    buffer_infos[1].range = size_b;
    buffer_infos[2].buffer = buffer_c;
    buffer_infos[2].offset = offset_c;
    buffer_infos[2].range = size_c;
    memset(descriptor_writes, 0, sizeof(descriptor_writes));
    for (uint32_t i = 0; i < 3; ++i) {
        descriptor_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptor_writes[i].dstSet = descriptor_set;
        descriptor_writes[i].dstBinding = i;
        descriptor_writes[i].descriptorCount = 1;
        descriptor_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptor_writes[i].pBufferInfo = &buffer_infos[i];
    }
    vkUpdateDescriptorSets(g_vulkan.device, 3, descriptor_writes, 0, NULL);

    memset(&command_allocate_info, 0, sizeof(command_allocate_info));
    command_allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_allocate_info.commandPool = g_vulkan.command_pool;
    command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate_info.commandBufferCount = 1;
    result = vkAllocateCommandBuffers(g_vulkan.device, &command_allocate_info,
                                      &command_buffer);
    if (check_vk_result(result, "vkAllocateCommandBuffers(matmul)") != 0) {
        goto cleanup;
    }
    command_allocated = 1;
    memset(&command_begin_info, 0, sizeof(command_begin_info));
    command_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    command_begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    result = vkBeginCommandBuffer(command_buffer, &command_begin_info);
    if (check_vk_result(result, "vkBeginCommandBuffer(matmul)") != 0) {
        goto cleanup;
    }
    dimensions[0] = (uint32_t)m;
    dimensions[1] = (uint32_t)k;
    dimensions[2] = (uint32_t)n;
    dimensions[3] = (uint32_t)transpose_b |
                    (weight_format == 2 ? UINT32_C(2) : UINT32_C(0));
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      use_gemv ? (weight_format != 0
                                      ? g_matmul_gemv_bf16_pipeline
                                      : g_matmul_gemv_pipeline)
                               : (weight_format != 0
                                      ? g_matmul_bf16_pipeline
                                      : g_matmul_pipeline));
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_matmul_pipeline_layout, 0, 1, &descriptor_set,
                            0, NULL);
    vkCmdPushConstants(command_buffer, g_matmul_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dimensions),
                       dimensions);
    vkCmdDispatch(command_buffer, groups_x, groups_y, 1);
    result = vkEndCommandBuffer(command_buffer);
    if (check_vk_result(result, "vkEndCommandBuffer(matmul)") != 0) {
        goto cleanup;
    }

    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    result = vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence);
    if (check_vk_result(result, "vkCreateFence(matmul)") != 0) {
        goto cleanup;
    }
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    result = vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence);
    if (check_vk_result(result, "vkQueueSubmit(matmul)") != 0) {
        goto cleanup;
    }
    submitted = 1;
    result = profile_wait_fences(g_vulkan.device, fence);
    if (check_vk_result(result, "vkWaitForFences(matmul)") != 0) {
        goto cleanup;
    }
    wait_succeeded = 1;
    profile_copyback(c, device_c, bytes_c);
    status = 0;

cleanup:
    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(g_vulkan.device, fence, NULL);
    }
    if (command_allocated) {
        if (submitted && !wait_succeeded) {
            VkResult idle_result = vkDeviceWaitIdle(g_vulkan.device);
            (void)check_vk_result(idle_result, "vkDeviceWaitIdle(matmul cleanup)");
        }
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g_vulkan.device, descriptor_pool, NULL);
    }
    if (device_c != NULL) vk_free_vram(device_c);
    if (device_b != NULL) vk_free_vram(device_b);
    if (device_a != NULL) vk_free_vram(device_a);
    matmul_unlock();
    return status;
}

int vk_matmul_checked(const float *a, const float *b, float *c,
                      int m, int k, int n) {
    return vk_matmul_impl(a, b, c, m, k, n, 0, 0);
}

int vk_matmul_transposed_checked(const float *a, const float *b, float *c,
                                 int m, int k, int n) {
    return vk_matmul_impl(a, b, c, m, k, n, 0, 1);
}

int vk_matmul_bf16_checked(const float *a, const uint16_t *b, float *c,
                           int m, int k, int n) {
    return vk_matmul_impl(a, b, c, m, k, n, 1, 0);
}

int vk_matmul_bf16_transposed_checked(const float *a, const uint16_t *b,
                                      float *c, int m, int k, int n) {
    return vk_matmul_impl(a, b, c, m, k, n, 1, 1);
}

int vk_matmul_fp16_transposed_checked(const float *a, const uint16_t *b,
                                      float *c, int m, int k, int n) {
    return vk_matmul_impl(a, b, c, m, k, n, 2, 1);
}

void vk_matmul(float *a, float *b, float *c, int m, int k, int n) {
    (void)vk_matmul_checked(a, b, c, m, k, n);
}

VkDevice vk_get_device(void) {
    return g_vulkan.initialized ? g_vulkan.device : VK_NULL_HANDLE;
}

VkPhysicalDevice vk_get_physical_device(void) {
    return g_vulkan.initialized ? g_vulkan.physical_device : VK_NULL_HANDLE;
}

VkQueue vk_get_compute_queue(void) {
    return g_vulkan.initialized ? g_vulkan.compute_queue : VK_NULL_HANDLE;
}

uint32_t vk_get_compute_queue_family_index(void) {
    return g_vulkan.initialized ? g_vulkan.queue_family_index : UINT32_MAX;
}

VkCommandPool vk_get_compute_command_pool(void) {
    return g_vulkan.initialized ? g_vulkan.command_pool : VK_NULL_HANDLE;
}


/* ---- Ant resident bucket: persistent weight buffers ----
 *
 * Weights uploaded here live in device-local memory (real VRAM) when the
 * device offers it, and fall back to a persistent host-coherent allocation
 * otherwise. Uploads are immutable: the executor keeps the authoritative host
 * copy, so an eviction only releases the device allocation and a page-in
 * re-uploads from it. Matmul over a resident weight binds its buffer
 * directly — no per-step weight copy through the pool. */

typedef struct {
    uint64_t handle;
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize size;
    uint32_t weight_format;   /* 0 = f32, 2 = bf16, 3 = f16, 4 = q8 */
    uint64_t element_count;
    uint32_t row_bytes;       /* q8: padded per-row int8 stride */
    int device_local;
} ResidentWeight;

static ResidentWeight *g_resident_weights = NULL;
static size_t g_resident_weight_count = 0;
static size_t g_resident_weight_capacity = 0;
static uint64_t g_resident_weight_next_handle = 1;

static int select_device_local_memory_type(uint32_t type_bits,
                                           VkDeviceSize required_size,
                                           uint32_t *index_out) {
    for (uint32_t bit = 0; bit < 32; ++bit) {
        if ((type_bits & (1U << bit)) == 0) {
            continue;
        }
        if ((g_vulkan.memory_properties.memoryTypes[bit].propertyFlags &
             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) {
            continue;
        }
        uint32_t heap_index =
            g_vulkan.memory_properties.memoryTypes[bit].heapIndex;
        if (heap_index >= VK_MAX_MEMORY_HEAPS) {
            continue;
        }
        if (g_vulkan.memory_properties.memoryHeaps[heap_index].size >=
            required_size) {
            *index_out = bit;
            return 0;
        }
    }
    return -1;
}

static ResidentWeight *find_resident_weight(uint64_t handle) {
    for (size_t i = 0; i < g_resident_weight_count; ++i) {
        if (g_resident_weights[i].handle == handle) {
            return &g_resident_weights[i];
        }
    }
    return NULL;
}

/* Upload one BF16 weight tensor. Returns a nonzero handle, or 0 when the
 * upload cannot be served (callers keep the host-side streaming path). */
uint64_t cheetah_vulkan_weight_upload_bf16(const uint16_t *weights,
                                           uint64_t element_count) {
    VkMemoryRequirements memory_requirements;
    VkMemoryAllocateInfo memory_info;
    VkBufferCreateInfo buffer_info;
    ResidentWeight *record = NULL;
    ResidentWeight *grown = NULL;
    void *staging = NULL;
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo command_allocate_info;
    VkCommandBufferBeginInfo command_begin_info;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkBufferCopy copy_region;
    VkSubmitInfo submit_info;
    VkFenceCreateInfo fence_info;
    VkFence fence = VK_NULL_HANDLE;
    VkBool32 submitted = VK_FALSE;
    uint64_t handle = 0;
    VkDeviceSize byte_size;
    uint32_t memory_type = 0;
    int device_local = 0;
    int command_allocated = 0;
    int registered = 0;

    if (!g_vulkan.initialized) {
        report_error("weight upload called before Vulkan initialization");
        return 0;
    }
    if (element_count == 0 ||
        element_count > (uint64_t)g_vulkan.properties.limits.
                            maxStorageBufferRange / sizeof(uint16_t) ||
        element_count > (uint64_t)SIZE_MAX / sizeof(uint16_t)) {
        return 0;
    }
    byte_size = element_count * (VkDeviceSize)sizeof(uint16_t);
    if (byte_size > g_vulkan.properties.limits.maxStorageBufferRange) {
        return 0; /* larger than a storage binding; keep the streaming path */
    }

    memset(&buffer_info, 0, sizeof(buffer_info));
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = byte_size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(g_vulkan.device, &buffer_info, NULL,
                       &staging_buffer) != VK_SUCCESS) {
        return 0;
    }
    vkGetBufferMemoryRequirements(g_vulkan.device, staging_buffer,
                                  &memory_requirements);
    if (memory_requirements.size < byte_size) {
        memory_requirements.size = byte_size;
    }
    /* Prefer real VRAM; fall back to a persistent host-coherent allocation. */
    if (select_device_local_memory_type(memory_requirements.memoryTypeBits,
                                        memory_requirements.size,
                                        &memory_type) == 0) {
        device_local = 1;
    } else if (select_pool_memory_type(memory_requirements.memoryTypeBits,
                                       memory_requirements.size,
                                       &memory_type) != 0) {
        vkDestroyBuffer(g_vulkan.device, staging_buffer, NULL);
        return 0;
    }

    memset(&memory_info, 0, sizeof(memory_info));
    memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory_info.allocationSize = memory_requirements.size;
    memory_info.memoryTypeIndex = memory_type;
    if (vkAllocateMemory(g_vulkan.device, &memory_info, NULL,
                         &staging_memory) != VK_SUCCESS) {
        vkDestroyBuffer(g_vulkan.device, staging_buffer, NULL);
        return 0;
    }
    if (vkBindBufferMemory(g_vulkan.device, staging_buffer, staging_memory,
                           0) != VK_SUCCESS) {
        goto cleanup;
    }

    if (device_local) {
        /* Stage through the host pool, copy on the transfer queue. */
        staging = vk_alloc_vram((size_t)byte_size);
        if (staging == NULL) {
            goto cleanup;
        }
        memcpy(staging, weights, (size_t)byte_size);
        memset(&command_allocate_info, 0, sizeof(command_allocate_info));
        command_allocate_info.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        command_allocate_info.commandPool = g_vulkan.command_pool;
        command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command_allocate_info.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(g_vulkan.device, &command_allocate_info,
                                     &command_buffer) != VK_SUCCESS) {
            goto cleanup;
        }
        command_allocated = 1;
        memset(&command_begin_info, 0, sizeof(command_begin_info));
        command_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        command_begin_info.flags =
            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(command_buffer, &command_begin_info) !=
            VK_SUCCESS) {
            goto cleanup;
        }
        {
            /* The staging range lives inside the pool buffer at whatever
             * offset the free-list handed out — never assume 0. */
            VkBuffer staging_pool_buffer = VK_NULL_HANDLE;
            VkDeviceSize staging_offset = 0;
            VkDeviceSize staging_range = 0;
            if (vk_get_vram_allocation(staging, &staging_pool_buffer,
                                       &staging_offset,
                                       &staging_range) != 0) {
                goto cleanup;
            }
            copy_region.srcOffset = staging_offset;
        }
        copy_region.dstOffset = 0;
        copy_region.size = byte_size;
        vkCmdCopyBuffer(command_buffer, g_vulkan.pool_buffer, staging_buffer,
                        1, &copy_region);
        if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
            goto cleanup;
        }
        memset(&submit_info, 0, sizeof(submit_info));
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &command_buffer;
        memset(&fence_info, 0, sizeof(fence_info));
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence) !=
            VK_SUCCESS) {
            goto cleanup;
        }
        if (vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence) !=
            VK_SUCCESS) {
            goto cleanup;
        }
        submitted = VK_TRUE;
        if (vkWaitForFences(g_vulkan.device, 1, &fence, VK_TRUE,
                            UINT64_MAX) != VK_SUCCESS) {
            goto cleanup;
        }
        vk_free_vram(staging);
        staging = NULL;
    } else {
        /* Persistent host-coherent allocation: write through the mapping. */
        void *mapped = NULL;
        if (vkMapMemory(g_vulkan.device, staging_memory, 0, byte_size, 0,
                        &mapped) != VK_SUCCESS) {
            goto cleanup;
        }
        memcpy(mapped, weights, (size_t)byte_size);
        vkUnmapMemory(g_vulkan.device, staging_memory);
    }

    handle = g_resident_weight_next_handle++;
    grown = (ResidentWeight *)realloc(
        g_resident_weights,
        (g_resident_weight_count + 1) * sizeof(*g_resident_weights));
    if (grown == NULL) {
        handle = 0;
        goto cleanup;
    }
    g_resident_weights = grown;
    g_resident_weight_capacity = g_resident_weight_count + 1;
    record = &g_resident_weights[g_resident_weight_count];
    record->handle = handle;
    record->buffer = staging_buffer;
    record->memory = staging_memory;
    record->size = byte_size;
    record->weight_format = 2; /* bf16 */
    record->element_count = element_count;
    record->device_local = device_local;
    g_resident_weight_count += 1;
    registered = 1;
    staging_buffer = VK_NULL_HANDLE;
    staging_memory = VK_NULL_HANDLE;

cleanup:
    if (!registered) {
        if (staging != NULL) {
            vk_free_vram(staging);
        }
        if (staging_buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(g_vulkan.device, staging_buffer, NULL);
        }
        if (staging_memory != VK_NULL_HANDLE) {
            vkFreeMemory(g_vulkan.device, staging_memory, NULL);
        }
        handle = 0;
    }
    if (command_allocated && command_buffer != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(g_vulkan.device, fence, NULL);
    }
    (void)submitted;
    return handle;
}

int cheetah_vulkan_weight_release(uint64_t handle) {
    ResidentWeight *record = NULL;
    size_t index = 0;

    for (size_t i = 0; i < g_resident_weight_count; ++i) {
        if (g_resident_weights[i].handle == handle) {
            record = &g_resident_weights[i];
            index = i;
            break;
        }
    }
    if (record == NULL) {
        return -1;
    }
    if (record->device_local) {
        vkDestroyBuffer(g_vulkan.device, record->buffer, NULL);
        vkFreeMemory(g_vulkan.device, record->memory, NULL);
    } else {
        vk_free_vram(record->buffer);
    }
    memmove(&g_resident_weights[index], &g_resident_weights[index + 1],
            (g_resident_weight_count - index - 1) * sizeof(*g_resident_weights));
    g_resident_weight_count -= 1;
    return 0;
}

/* C[M,N] = A[M,K] * weight^T over a resident weight buffer. The weight stays
 * bound in place — only A and C pass through the host pool. */
int vk_matmul_bf16_transposed_resident_checked(uint64_t weight_handle,
                                               const float *a, float *c,
                                               int m, int k, int n) {
    VkDescriptorPoolSize descriptor_pool_size;
    VkDescriptorPoolCreateInfo descriptor_pool_info;
    VkDescriptorSetAllocateInfo descriptor_allocate_info;
    VkDescriptorBufferInfo buffer_infos[3];
    VkWriteDescriptorSet descriptor_writes[3];
    VkCommandBufferAllocateInfo command_allocate_info;
    VkCommandBufferBeginInfo command_begin_info;
    VkSubmitInfo submit_info;
    VkFenceCreateInfo fence_info;
    uint32_t dimensions[4];
    VkBuffer pool_buffer = VK_NULL_HANDLE;
    VkDeviceSize offset_a = 0;
    VkDeviceSize offset_c = 0;
    VkDeviceSize size_a = 0;
    VkDeviceSize size_c = 0;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    void *device_a = NULL;
    void *device_c = NULL;
    ResidentWeight *weight = NULL;
    int status = -1;
    int command_allocated = 0;
    int descriptor_allocated = 0;
    int descriptor_pool_created = 0;
    int submitted = 0;
    VkBool32 wait_succeeded = 0;
    VkDeviceSize bytes_a;
    VkDeviceSize bytes_c;
    uint32_t groups_x;
    uint32_t groups_y;

    if (!g_vulkan.initialized) {
        report_error("resident matmul called before Vulkan initialization");
        return -1;
    }
    if (m <= 0 || k <= 0 || n <= 0) {
        report_error("resident matmul dimensions must be positive");
        return -1;
    }
    weight = find_resident_weight(weight_handle);
    if (weight == NULL) {
        report_error("resident matmul called with an unknown weight handle");
        return -1;
    }
    bytes_a = (VkDeviceSize)m * (VkDeviceSize)k * sizeof(float);
    bytes_c = (VkDeviceSize)m * (VkDeviceSize)n * sizeof(float);
    if (bytes_a > g_vulkan.properties.limits.maxStorageBufferRange ||
        bytes_c > g_vulkan.properties.limits.maxStorageBufferRange) {
        report_error("resident matmul allocation exceeds maxStorageBufferRange");
        return -1;
    }
    if ((VkDeviceSize)weight->element_count * sizeof(uint16_t) >
        g_vulkan.properties.limits.maxStorageBufferRange) {
        report_error("resident weight exceeds maxStorageBufferRange");
        return -1;
    }
    groups_x = ((uint32_t)n + 15U) / 16U;
    groups_y = ((uint32_t)m + 15U) / 16U;
    if (groups_x > g_vulkan.properties.limits.maxComputeWorkGroupCount[0] ||
        groups_y > g_vulkan.properties.limits.maxComputeWorkGroupCount[1]) {
        report_error("matrix dimensions exceed device compute dispatch limits");
        return -1;
    }

    matmul_lock();
    g_vk_profile.op_calls += 1;
    if (ensure_matmul_pipeline(1) != 0 ||
        (m == 1 && ensure_matmul_gemv_pipeline(1) != 0)) {
        matmul_unlock();
        return -1;
    }
    matmul_unlock();

    device_a = vk_alloc_vram((size_t)bytes_a);
    device_c = vk_alloc_vram((size_t)bytes_c);
    if (device_a == NULL || device_c == NULL) {
        goto cleanup;
    }
    profile_upload(device_a, a, (size_t)bytes_a);
    memset(device_c, 0, (size_t)bytes_c);
    if (vk_get_vram_allocation(device_a, &pool_buffer, &offset_a, &size_a) !=
            0 ||
        vk_get_vram_allocation(device_c, &pool_buffer, &offset_c, &size_c) !=
            0) {
        goto cleanup;
    }
    if (pool_buffer == VK_NULL_HANDLE) {
        goto cleanup;
    }

    memset(&descriptor_pool_size, 0, sizeof(descriptor_pool_size));
    descriptor_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptor_pool_size.descriptorCount = 3;
    memset(&descriptor_pool_info, 0, sizeof(descriptor_pool_info));
    descriptor_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_info.maxSets = 1;
    descriptor_pool_info.poolSizeCount = 1;
    descriptor_pool_info.pPoolSizes = &descriptor_pool_size;
    if (vkCreateDescriptorPool(g_vulkan.device, &descriptor_pool_info, NULL,
                               &descriptor_pool) != VK_SUCCESS) {
        goto cleanup;
    }
    descriptor_pool_created = 1;
    memset(&descriptor_allocate_info, 0,
           sizeof(descriptor_allocate_info));
    descriptor_allocate_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    descriptor_allocate_info.descriptorPool = descriptor_pool;
    descriptor_allocate_info.descriptorSetCount = 1;
    descriptor_allocate_info.pSetLayouts = &g_matmul_descriptor_layout;
    if (vkAllocateDescriptorSets(g_vulkan.device, &descriptor_allocate_info,
                                 &descriptor_set) != VK_SUCCESS) {
        goto cleanup;
    }
    descriptor_allocated = 1;

    buffer_infos[0].buffer = pool_buffer;
    buffer_infos[0].offset = offset_a;
    buffer_infos[0].range = size_a;
    buffer_infos[1].buffer = weight->buffer;
    buffer_infos[1].offset = 0;
    buffer_infos[1].range = weight->size;
    buffer_infos[2].buffer = pool_buffer;
    buffer_infos[2].offset = offset_c;
    buffer_infos[2].range = size_c;
    memset(descriptor_writes, 0, sizeof(descriptor_writes));
    for (uint32_t i = 0; i < 3; ++i) {
        descriptor_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptor_writes[i].dstSet = descriptor_set;
        descriptor_writes[i].dstBinding = i;
        descriptor_writes[i].descriptorCount = 1;
        descriptor_writes[i].descriptorType =
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptor_writes[i].pBufferInfo = &buffer_infos[i];
    }
    vkUpdateDescriptorSets(g_vulkan.device, 3, descriptor_writes, 0, NULL);

    memset(&command_allocate_info, 0, sizeof(command_allocate_info));
    command_allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_allocate_info.commandPool = g_vulkan.command_pool;
    command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate_info.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(g_vulkan.device, &command_allocate_info,
                                 &command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    command_allocated = 1;
    memset(&command_begin_info, 0, sizeof(command_begin_info));
    command_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    command_begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(command_buffer, &command_begin_info) !=
        VK_SUCCESS) {
        goto cleanup;
    }
    dimensions[0] = (uint32_t)m;
    dimensions[1] = (uint32_t)k;
    dimensions[2] = (uint32_t)n;
    dimensions[3] = 1U; /* transpose_b */
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m == 1 ? g_matmul_gemv_bf16_pipeline
                             : g_matmul_bf16_pipeline);
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_matmul_pipeline_layout, 0, 1, &descriptor_set,
                            0, NULL);
    vkCmdPushConstants(command_buffer, g_matmul_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dimensions),
                       dimensions);
    vkCmdDispatch(command_buffer, groups_x, groups_y, 1);
    if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence) !=
        VK_SUCCESS) {
        goto cleanup;
    }
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    if (vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence) !=
        VK_SUCCESS) {
        goto cleanup;
    }
    submitted = 1;
    if (profile_wait_fences(g_vulkan.device, fence) != VK_SUCCESS) {
        goto cleanup;
    }
    wait_succeeded = 1;
    profile_copyback(c, device_c, (size_t)bytes_c);
    status = 0;

cleanup:
    if (wait_succeeded && device_c != NULL) {
        /* result already copied back */
    }
    if (device_a != NULL) {
        vk_free_vram(device_a);
    }
    if (device_c != NULL) {
        vk_free_vram(device_c);
    }
    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(g_vulkan.device, fence, NULL);
    }
    if (command_allocated && command_buffer != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (descriptor_allocated && descriptor_set != VK_NULL_HANDLE) {
        vkFreeDescriptorSets(g_vulkan.device, descriptor_pool, 1,
                             &descriptor_set);
    }
    if (descriptor_pool_created && descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g_vulkan.device, descriptor_pool, NULL);
    }
    if (status != 0 && submitted != 0 && !wait_succeeded) {
        report_error("resident matmul submission failed");
    }
    return status;
}

/* Ant op 8: embedding gather. b0 = token ids (u32 words), b1 = embedding
 * table in `weight_format`, b2 = gathered rows. p3 = scale flag. */
int vk_qwen_gather(const uint32_t *token_ids, const void *table,
                   uint32_t weight_format, uint64_t table_element_count,
                   float *output, size_t token_count, size_t hidden_size,
                   uint32_t scale) {
    const void *sources[5] = {token_ids, table, NULL, NULL, NULL};
    void *destinations[5] = {NULL, NULL, output, NULL, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    size_t total;
    if (token_ids == NULL || table == NULL || output == NULL ||
        token_count == 0 || hidden_size == 0 ||
        token_count > SIZE_MAX / hidden_size ||
        table_element_count < (uint64_t)hidden_size) {
        report_error("invalid arguments to vk_qwen_gather");
        return -1;
    }
    if (weight_format != 0 && weight_format != 2 && weight_format != 3) {
        report_error("vk_qwen_gather weight format must be f32, bf16, or f16");
        return -1;
    }
    total = token_count * hidden_size;
    if (total > UINT32_MAX) {
        report_error("Qwen gather count exceeds 32-bit shader indexing");
        return -1;
    }
    sizes[0] = token_count * sizeof(uint32_t);
    sizes[1] = (size_t)table_element_count * (weight_format == 0   ? sizeof(float)
                                              : weight_format == 3 ? 2
                                                                   : 2);
    sizes[2] = total * sizeof(float);
    sizes[3] = 0;
    sizes[4] = 0;
    parameters[0] = 8;
    parameters[1] = (uint32_t)hidden_size;
    parameters[2] = (uint32_t)token_count;
    parameters[3] = weight_format;
    parameters[4] = scale;
    return run_qwen_compute(sources, destinations, sizes, parameters,
                            ceil_div_u32((uint32_t)total, 64));
}

/* Ant op 9: broadcast bias add over a matmul output. b0 = values (read),
 * b1 = bias vector in `bias_format` with `period` elements, b2 = result. */
int vk_qwen_bias_add(const float *values, const void *bias,
                     uint32_t bias_format, size_t total_count,
                     uint32_t period, float *output) {
    const void *sources[5] = {values, bias, NULL, NULL, NULL};
    void *destinations[5] = {NULL, NULL, output, NULL, NULL};
    size_t sizes[5];
    uint32_t parameters[8] = {0};
    if (values == NULL || bias == NULL || output == NULL || total_count == 0 ||
        period == 0 || total_count > SIZE_MAX / sizeof(float)) {
        report_error("invalid arguments to vk_qwen_bias_add");
        return -1;
    }
    if (bias_format != 0 && bias_format != 2 && bias_format != 3) {
        report_error("vk_qwen_bias_add bias format must be f32, bf16, or f16");
        return -1;
    }
    sizes[0] = total_count * sizeof(float);
    sizes[1] = (size_t)period * (bias_format == 0 ? sizeof(float) : sizeof(uint16_t));
    sizes[2] = total_count * sizeof(float);
    sizes[3] = 0;
    sizes[4] = 0;
    parameters[0] = 9;
    parameters[1] = (uint32_t)total_count;
    parameters[2] = period;
    parameters[3] = bias_format;
    return run_qwen_compute(sources, destinations, sizes, parameters,
                            ceil_div_u32((uint32_t)total_count, 64));
}

/* Generic catalog dispatch (xxx_ops, op codes >= 10) on the shared_ops
 * pipeline. parameters[0] is the op code, parameters[1..7] the op-specific
 * push constants. sources[i] / destinations[i] may both be non-null for
 * read-modify-write state buffers; the host contents are preserved across the
 * round trip. invocation_count is the number of shader invocations (threads);
 * it is rounded up to the 64-wide local workgroup. Returns 0 on success. */
int vk_run_op(const uint32_t parameters[8],
              const void *const sources[5],
              void *const destinations[5],
              const size_t byte_sizes[5],
              uint32_t invocation_count) {
    if (parameters == NULL || sources == NULL || destinations == NULL ||
        byte_sizes == NULL || invocation_count == 0) {
        report_error("invalid arguments to vk_run_op");
        return -1;
    }
    return run_op_compute(NULL, NULL, sources, destinations, byte_sizes,
                          parameters, ceil_div_u32(invocation_count, 64));
}

/* Generic catalog dispatch for a custom-shader op (op code >= 100). The
 * pipeline is built from the SPIR-V at the shader_env override or default_spv;
 * it must conform to the shared_ops buffer/push-constant layout. Buffer
 * semantics are identical to vk_run_op (in-out slots preserve host contents). */
int vk_run_custom_op(const char *shader_env,
                     const char *default_spv,
                     const uint32_t parameters[8],
                     const void *const sources[5],
                     void *const destinations[5],
                     const size_t byte_sizes[5],
                     uint32_t invocation_count) {
    if (shader_env == NULL || default_spv == NULL || parameters == NULL ||
        sources == NULL || destinations == NULL || byte_sizes == NULL ||
        invocation_count == 0) {
        report_error("invalid arguments to vk_run_custom_op");
        return -1;
    }
    return run_op_compute(shader_env, default_spv, sources, destinations,
                          byte_sizes, parameters,
                          ceil_div_u32(invocation_count, 64));
}

/* ---- Ant quantized matmul operators (format-generic) ----
 *
 * Each registered quantization format (see the Rust precision registry,
 * src/chat/precision) contributes one g_quant_formats row and one .comp
 * shader unpacking its packed payloads:
 *   q8 - a head of `n` f32 row scales then row-major int8 payloads, each row
 *        padded to a multiple of four bytes; four int8 lanes per u32 word.
 *   q4 - the same layout with int4 payloads, two codes per byte (low nibble
 *        = even column); eight int4 lanes per u32 word.
 * The streaming matmul, resident upload and resident matmul bodies below are
 * format-generic: only the weight-format code and the pipeline differ. */

static int ensure_matmul_quant_pipeline(
    const struct QuantFormatInfo *format) {
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline *slot = quant_pipeline_slot(format->weight_format);
    const char *env_value = getenv(format->shader_env);
    const char *shader_path =
        env_value != NULL && env_value[0] != '\0' ? env_value
                                                  : format->default_shader;
    VkPipelineShaderStageCreateInfo stage_info;
    VkComputePipelineCreateInfo pipeline_info;
    VkDescriptorSetLayoutBinding bindings[3];
    VkDescriptorSetLayoutCreateInfo descriptor_layout_info;
    VkPushConstantRange push_constant;
    VkPipelineLayoutCreateInfo pipeline_layout_info;
    if (slot == NULL) {
        report_error("unknown quantized weight format");
        return -1;
    }
    if (g_matmul_descriptor_layout == VK_NULL_HANDLE) {
        memset(bindings, 0, sizeof(bindings));
        for (uint32_t i = 0; i < 3; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        memset(&descriptor_layout_info, 0,
               sizeof(descriptor_layout_info));
        descriptor_layout_info.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptor_layout_info.bindingCount = 3;
        descriptor_layout_info.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(g_vulkan.device,
                                        &descriptor_layout_info, NULL,
                                        &g_matmul_descriptor_layout) != VK_SUCCESS) {
            report_error("unable to create the quantized matmul descriptor layout");
            return -1;
        }
    }
    if (g_matmul_pipeline_layout == VK_NULL_HANDLE) {
        memset(&push_constant, 0, sizeof(push_constant));
        push_constant.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_constant.offset = 0;
        push_constant.size = 4 * sizeof(uint32_t);
        memset(&pipeline_layout_info, 0, sizeof(pipeline_layout_info));
        pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &g_matmul_descriptor_layout;
        pipeline_layout_info.pushConstantRangeCount = 1;
        pipeline_layout_info.pPushConstantRanges = &push_constant;
        if (vkCreatePipelineLayout(g_vulkan.device, &pipeline_layout_info, NULL,
                                   &g_matmul_pipeline_layout) != VK_SUCCESS) {
            report_error("unable to create the quantized matmul pipeline layout");
            return -1;
        }
    }
    shader = vk_load_spirv_shader(shader_path);
    if (shader == VK_NULL_HANDLE) {
        report_error("unable to load the quantized matmul shader");
        return -1;
    }
    memset(&stage_info, 0, sizeof(stage_info));
    stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_info.module = shader;
    stage_info.pName = "main";
    memset(&pipeline_info, 0, sizeof(pipeline_info));
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = stage_info;
    pipeline_info.layout = g_matmul_pipeline_layout;
    pipeline_info.basePipelineIndex = -1;
    if (vkCreateComputePipelines(g_vulkan.device, VK_NULL_HANDLE, 1,
                                 &pipeline_info, NULL, &pipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(g_vulkan.device, shader, NULL);
        report_error("unable to create the quantized matmul pipeline");
        return -1;
    }
    vkDestroyShaderModule(g_vulkan.device, shader, NULL);
    *slot = pipeline;
    return 0;
}

int vk_matmul_q8_transposed_checked(const float *a, const uint8_t *q8,
                                    float *c, int m, int k, int n) {
    return vk_matmul_quant_transposed_checked(a, q8, c, m, k, n, 4U,
                                              ((uint32_t)k + 3U) / 4U * 4U);
}

/* Row-major int4 payloads, two codes per byte (low nibble = even column),
 * rows padded to a multiple of four bytes (see src/chat/precision/q4.rs --
 * the Rust and C layouts must match). */
int vk_matmul_q4_transposed_checked(const float *a, const uint8_t *q4,
                                    float *c, int m, int k, int n) {
    return vk_matmul_quant_transposed_checked(
        a, q4, c, m, k, n, 5U,
        (((uint32_t)k + 1U) / 2U + 3U) / 4U * 4U);
}

/* Row-major int6 payloads, eight 6-bit codes per 6-byte group
 * (little-endian bit order), rows padded to a multiple of four bytes so the
 * shader's u32 word reads stay inside one row (see src/chat/precision/q6.rs
 * -- the Rust and C layouts must match). */
int vk_matmul_q6_transposed_checked(const float *a, const uint8_t *q6,
                                    float *c, int m, int k, int n) {
    return vk_matmul_quant_transposed_checked(
        a, q6, c, m, k, n, 6U,
        (((uint32_t)k + 7U) / 8U * 6U + 3U) / 4U * 4U);
}

static int vk_matmul_quant_transposed_checked(const float *a,
                                              const uint8_t *quantized,
                                              float *c, int m, int k, int n,
                                              uint32_t weight_format,
                                              uint32_t row_bytes) {
    const struct QuantFormatInfo *format = quant_format_info(weight_format);
    VkPipeline *pipeline_slot = quant_pipeline_slot(weight_format);
    VkDescriptorPoolSize descriptor_pool_size;
    VkDescriptorPoolCreateInfo descriptor_pool_info;
    VkDescriptorSetAllocateInfo descriptor_allocate_info;
    VkDescriptorBufferInfo buffer_infos[3];
    VkWriteDescriptorSet descriptor_writes[3];
    VkCommandBufferAllocateInfo command_allocate_info;
    VkCommandBufferBeginInfo command_begin_info;
    VkSubmitInfo submit_info;
    VkFenceCreateInfo fence_info;
    uint32_t dimensions[4];
    uint32_t groups_x;
    uint32_t groups_y;
    VkBuffer pool_buffer = VK_NULL_HANDLE;
    VkDeviceSize offset_a = 0;
    VkDeviceSize offset_c = 0;
    VkDeviceSize size_a = 0;
    VkDeviceSize size_c = 0;
    VkBuffer buffer_a = VK_NULL_HANDLE;
    VkBuffer buffer_b = VK_NULL_HANDLE;
    VkBuffer buffer_c = VK_NULL_HANDLE;
    VkDeviceSize offset_b = 0;
    VkDeviceSize size_b = 0;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    void *device_a = NULL;
    void *device_b = NULL;
    void *device_c = NULL;
    int status = -1;
    int command_allocated = 0;
    int descriptor_allocated = 0;
    int descriptor_pool_created = 0;
    int submitted = 0;
    VkBool32 wait_succeeded = 0;
    VkDeviceSize bytes_a = (VkDeviceSize)m * (VkDeviceSize)k * sizeof(float);
    VkDeviceSize bytes_b = (VkDeviceSize)n * sizeof(float) +
                           (VkDeviceSize)n * (VkDeviceSize)row_bytes;
    VkDeviceSize bytes_c = (VkDeviceSize)m * (VkDeviceSize)n * sizeof(float);

    if (!g_vulkan.initialized) {
        report_error("quantized matmul called before Vulkan initialization");
        return -1;
    }
    if (m <= 0 || k <= 0 || n <= 0 || row_bytes == 0U || format == NULL ||
        pipeline_slot == NULL) {
        report_error("invalid quantized matmul dimensions or format");
        return -1;
    }
    if (bytes_a > g_vulkan.properties.limits.maxStorageBufferRange ||
        bytes_b > g_vulkan.properties.limits.maxStorageBufferRange ||
        bytes_c > g_vulkan.properties.limits.maxStorageBufferRange) {
        report_error("quantized matmul allocation exceeds maxStorageBufferRange");
        return -1;
    }
    groups_x = ((uint32_t)n + 15U) / 16U;
    groups_y = ((uint32_t)m + 15U) / 16U;
    if (m == 1) {
        groups_x = ((uint32_t)n + 63U) / 64U;
        groups_y = 1U;
    }

    matmul_lock();
    g_vk_profile.op_calls += 1;
    if (*pipeline_slot == VK_NULL_HANDLE &&
        ensure_matmul_quant_pipeline(format) != 0) {
        matmul_unlock();
        return -1;
    }
    if (m == 1 &&
        g_matmul_gemv_quant_pipelines[weight_format -
                                      CHEETAH_QUANT_PIPELINE_BASE] ==
            VK_NULL_HANDLE &&
        ensure_matmul_gemv_quant_pipeline(format) != 0) {
        matmul_unlock();
        return -1;
    }
    matmul_unlock();

    device_a = vk_alloc_vram((size_t)bytes_a);
    device_b = vk_alloc_vram((size_t)bytes_b);
    device_c = vk_alloc_vram((size_t)bytes_c);
    if (device_a == NULL || device_b == NULL || device_c == NULL) {
        goto cleanup;
    }
    profile_upload(device_a, a, (size_t)bytes_a);
    profile_upload(device_b, quantized, (size_t)bytes_b);
    memset(device_c, 0, (size_t)bytes_c);
    if (vk_get_vram_allocation(device_a, &pool_buffer, &offset_a, &size_a) != 0 ||
        vk_get_vram_allocation(device_b, &pool_buffer, &offset_b, &size_b) != 0 ||
        vk_get_vram_allocation(device_c, &pool_buffer, &offset_c, &size_c) != 0) {
        goto cleanup;
    }
    if (buffer_a != buffer_b || buffer_a != buffer_c) {
        report_error("quantized matmul matrices do not share the pool buffer");
        goto cleanup;
    }

    memset(&descriptor_pool_size, 0, sizeof(descriptor_pool_size));
    descriptor_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptor_pool_size.descriptorCount = 3;
    memset(&descriptor_pool_info, 0, sizeof(descriptor_pool_info));
    descriptor_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_info.maxSets = 1;
    descriptor_pool_info.poolSizeCount = 1;
    descriptor_pool_info.pPoolSizes = &descriptor_pool_size;
    if (vkCreateDescriptorPool(g_vulkan.device, &descriptor_pool_info, NULL,
                               &descriptor_pool) != VK_SUCCESS) {
        goto cleanup;
    }
    descriptor_pool_created = 1;
    memset(&descriptor_allocate_info, 0, sizeof(descriptor_allocate_info));
    descriptor_allocate_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    descriptor_allocate_info.descriptorPool = descriptor_pool;
    descriptor_allocate_info.descriptorSetCount = 1;
    descriptor_allocate_info.pSetLayouts = &g_matmul_descriptor_layout;
    if (vkAllocateDescriptorSets(g_vulkan.device, &descriptor_allocate_info,
                                 &descriptor_set) != VK_SUCCESS) {
        goto cleanup;
    }
    descriptor_allocated = 1;
    buffer_infos[0].buffer = pool_buffer;
    buffer_infos[0].offset = offset_a;
    buffer_infos[0].range = size_a;
    buffer_infos[1].buffer = pool_buffer;
    buffer_infos[1].offset = offset_b;
    buffer_infos[1].range = size_b;
    buffer_infos[2].buffer = pool_buffer;
    buffer_infos[2].offset = offset_c;
    buffer_infos[2].range = size_c;
    memset(descriptor_writes, 0, sizeof(descriptor_writes));
    for (uint32_t i = 0; i < 3; ++i) {
        descriptor_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptor_writes[i].dstSet = descriptor_set;
        descriptor_writes[i].dstBinding = i;
        descriptor_writes[i].descriptorCount = 1;
        descriptor_writes[i].descriptorType =
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptor_writes[i].pBufferInfo = &buffer_infos[i];
    }
    vkUpdateDescriptorSets(g_vulkan.device, 3, descriptor_writes, 0, NULL);

    memset(&command_allocate_info, 0, sizeof(command_allocate_info));
    command_allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_allocate_info.commandPool = g_vulkan.command_pool;
    command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate_info.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(g_vulkan.device, &command_allocate_info,
                                 &command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    command_allocated = 1;
    memset(&command_begin_info, 0, sizeof(command_begin_info));
    command_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    command_begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(command_buffer, &command_begin_info) != VK_SUCCESS) {
        goto cleanup;
    }
    dimensions[0] = (uint32_t)m;
    dimensions[1] = (uint32_t)k;
    dimensions[2] = (uint32_t)n;
    dimensions[3] = row_bytes;
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m == 1
                          ? g_matmul_gemv_quant_pipelines[weight_format -
                                                          CHEETAH_QUANT_PIPELINE_BASE]
                          : *pipeline_slot);
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_matmul_pipeline_layout, 0, 1, &descriptor_set,
                            0, NULL);
    vkCmdPushConstants(command_buffer, g_matmul_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dimensions),
                       dimensions);
    vkCmdDispatch(command_buffer, groups_x, groups_y, 1);
    if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence) != VK_SUCCESS) {
        goto cleanup;
    }
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    if (vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence) !=
        VK_SUCCESS) {
        goto cleanup;
    }
    submitted = 1;
    if (profile_wait_fences(g_vulkan.device, fence) != VK_SUCCESS) {
        goto cleanup;
    }
    wait_succeeded = 1;
    profile_copyback(c, device_c, (size_t)bytes_c);
    status = 0;

cleanup:
    if (device_a != NULL) {
        vk_free_vram(device_a);
    }
    if (device_b != NULL) {
        vk_free_vram(device_b);
    }
    if (device_c != NULL) {
        vk_free_vram(device_c);
    }
    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(g_vulkan.device, fence, NULL);
    }
    if (command_allocated && command_buffer != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (descriptor_allocated && descriptor_set != VK_NULL_HANDLE) {
        vkFreeDescriptorSets(g_vulkan.device, descriptor_pool, 1,
                             &descriptor_set);
    }
    if (descriptor_pool_created && descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g_vulkan.device, descriptor_pool, NULL);
    }
    (void)submitted;
    (void)wait_succeeded;
    return status;
}

/* Upload one quantized weight buffer into the resident bucket. byte_size
 * covers the f32 scale head plus the packed payloads; weight_format is the
 * registered format code the resident record carries (q8 = 4, q4 = 5). */
uint64_t cheetah_vulkan_weight_upload_q8(const uint8_t *bytes,
                                         uint64_t byte_size,
                                         uint32_t row_bytes) {
    return cheetah_vulkan_weight_upload_quant(bytes, byte_size, row_bytes, 4U);
}

uint64_t cheetah_vulkan_weight_upload_q4(const uint8_t *bytes,
                                         uint64_t byte_size,
                                         uint32_t row_bytes) {
    return cheetah_vulkan_weight_upload_quant(bytes, byte_size, row_bytes, 5U);
}

uint64_t cheetah_vulkan_weight_upload_q6(const uint8_t *bytes,
                                         uint64_t byte_size,
                                         uint32_t row_bytes) {
    return cheetah_vulkan_weight_upload_quant(bytes, byte_size, row_bytes, 6U);
}

static uint64_t cheetah_vulkan_weight_upload_quant(const uint8_t *bytes,
                                                   uint64_t byte_size,
                                                   uint32_t row_bytes,
                                                   uint32_t weight_format) {
    VkMemoryRequirements memory_requirements;
    VkMemoryAllocateInfo memory_info;
    VkBufferCreateInfo buffer_info;
    ResidentWeight *record = NULL;
    ResidentWeight *grown = NULL;
    void *staging = NULL;
    VkBuffer weight_buffer = VK_NULL_HANDLE;
    VkDeviceMemory weight_memory = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo command_allocate_info;
    VkCommandBufferBeginInfo command_begin_info;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkBufferCopy copy_region;
    VkSubmitInfo submit_info;
    VkFenceCreateInfo fence_info;
    VkFence fence = VK_NULL_HANDLE;
    VkBool32 submitted = VK_FALSE;
    uint64_t handle = 0;
    uint32_t memory_type = 0;
    int device_local = 0;
    int command_allocated = 0;
    int registered = 0;

    if (!g_vulkan.initialized || byte_size == 0 ||
        byte_size > g_vulkan.properties.limits.maxStorageBufferRange ||
        quant_format_info(weight_format) == NULL) {
        return 0;
    }
    memset(&buffer_info, 0, sizeof(buffer_info));
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = byte_size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(g_vulkan.device, &buffer_info, NULL,
                       &weight_buffer) != VK_SUCCESS) {
        return 0;
    }
    vkGetBufferMemoryRequirements(g_vulkan.device, weight_buffer,
                                  &memory_requirements);
    if (memory_requirements.size < byte_size) {
        memory_requirements.size = byte_size;
    }
    if (select_device_local_memory_type(memory_requirements.memoryTypeBits,
                                        memory_requirements.size,
                                        &memory_type) == 0) {
        device_local = 1;
    } else if (select_pool_memory_type(memory_requirements.memoryTypeBits,
                                       memory_requirements.size,
                                       &memory_type) != 0) {
        vkDestroyBuffer(g_vulkan.device, weight_buffer, NULL);
        return 0;
    }
    memset(&memory_info, 0, sizeof(memory_info));
    memory_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory_info.allocationSize = memory_requirements.size;
    memory_info.memoryTypeIndex = memory_type;
    if (vkAllocateMemory(g_vulkan.device, &memory_info, NULL,
                         &weight_memory) != VK_SUCCESS) {
        vkDestroyBuffer(g_vulkan.device, weight_buffer, NULL);
        return 0;
    }
    if (vkBindBufferMemory(g_vulkan.device, weight_buffer, weight_memory,
                           0) != VK_SUCCESS) {
        goto cleanup;
    }
    if (device_local) {
        staging = vk_alloc_vram((size_t)byte_size);
        if (staging == NULL) {
            goto cleanup;
        }
        memcpy(staging, bytes, (size_t)byte_size);
        memset(&command_allocate_info, 0, sizeof(command_allocate_info));
        command_allocate_info.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        command_allocate_info.commandPool = g_vulkan.command_pool;
        command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command_allocate_info.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(g_vulkan.device, &command_allocate_info,
                                     &command_buffer) != VK_SUCCESS) {
            goto cleanup;
        }
        command_allocated = 1;
        memset(&command_begin_info, 0, sizeof(command_begin_info));
        command_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        command_begin_info.flags =
            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(command_buffer, &command_begin_info) !=
            VK_SUCCESS) {
            goto cleanup;
        }
        {
            VkBuffer quant_pool_buffer = VK_NULL_HANDLE;
            VkDeviceSize quant_offset = 0;
            VkDeviceSize quant_range = 0;
            if (vk_get_vram_allocation(staging, &quant_pool_buffer,
                                       &quant_offset, &quant_range) != 0) {
                goto cleanup;
            }
            copy_region.srcOffset = quant_offset;
        }
        copy_region.dstOffset = 0;
        copy_region.size = byte_size;
        vkCmdCopyBuffer(command_buffer, g_vulkan.pool_buffer, weight_buffer,
                        1, &copy_region);
        if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
            goto cleanup;
        }
        memset(&submit_info, 0, sizeof(submit_info));
        submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &command_buffer;
        memset(&fence_info, 0, sizeof(fence_info));
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence) !=
            VK_SUCCESS) {
            goto cleanup;
        }
        if (vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence) !=
            VK_SUCCESS) {
            goto cleanup;
        }
        submitted = VK_TRUE;
        if (vkWaitForFences(g_vulkan.device, 1, &fence, VK_TRUE,
                            UINT64_MAX) != VK_SUCCESS) {
            goto cleanup;
        }
        vk_free_vram(staging);
        staging = NULL;
    } else {
        void *mapped = NULL;
        if (vkMapMemory(g_vulkan.device, weight_memory, 0, byte_size, 0,
                        &mapped) != VK_SUCCESS) {
            goto cleanup;
        }
        memcpy(mapped, bytes, (size_t)byte_size);
        vkUnmapMemory(g_vulkan.device, weight_memory);
    }

    handle = g_resident_weight_next_handle++;
    grown = (ResidentWeight *)realloc(
        g_resident_weights,
        (g_resident_weight_count + 1) * sizeof(*g_resident_weights));
    if (grown == NULL) {
        handle = 0;
        goto cleanup;
    }
    g_resident_weights = grown;
    g_resident_weight_capacity = g_resident_weight_count + 1;
    record = &g_resident_weights[g_resident_weight_count];
    record->handle = handle;
    record->buffer = weight_buffer;
    record->memory = weight_memory;
    record->size = byte_size;
    record->weight_format = weight_format;
    record->element_count = 0;
    record->row_bytes = row_bytes;
    record->device_local = device_local;
    g_resident_weight_count += 1;
    registered = 1;
    weight_buffer = VK_NULL_HANDLE;
    weight_memory = VK_NULL_HANDLE;

cleanup:
    if (!registered) {
        if (staging != NULL) {
            vk_free_vram(staging);
        }
        if (weight_buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(g_vulkan.device, weight_buffer, NULL);
        }
        if (weight_memory != VK_NULL_HANDLE) {
            vkFreeMemory(g_vulkan.device, weight_memory, NULL);
        }
        handle = 0;
    }
    if (command_allocated && command_buffer != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(g_vulkan.device, fence, NULL);
    }
    (void)submitted;
    return handle;
}

int vk_matmul_q8_transposed_resident_checked(uint64_t weight_handle,
                                             const float *a, float *c, int m,
                                             int k, int n) {
    return vk_matmul_quant_transposed_resident_checked(weight_handle, a, c, m,
                                                       k, n);
}

int vk_matmul_q4_transposed_resident_checked(uint64_t weight_handle,
                                             const float *a, float *c, int m,
                                             int k, int n) {
    return vk_matmul_quant_transposed_resident_checked(weight_handle, a, c, m,
                                                       k, n);
}

int vk_matmul_q6_transposed_resident_checked(uint64_t weight_handle,
                                             const float *a, float *c, int m,
                                             int k, int n) {
    return vk_matmul_quant_transposed_resident_checked(weight_handle, a, c, m,
                                                       k, n);
}

static int vk_matmul_quant_transposed_resident_checked(uint64_t weight_handle,
                                                       const float *a,
                                                       float *c, int m, int k,
                                                       int n) {
    const struct QuantFormatInfo *format = NULL;
    VkPipeline *pipeline_slot = NULL;
    VkDescriptorPoolSize descriptor_pool_size;
    VkDescriptorPoolCreateInfo descriptor_pool_info;
    VkDescriptorSetAllocateInfo descriptor_allocate_info;
    VkDescriptorBufferInfo buffer_infos[3];
    VkWriteDescriptorSet descriptor_writes[3];
    VkCommandBufferAllocateInfo command_allocate_info;
    VkCommandBufferBeginInfo command_begin_info;
    VkSubmitInfo submit_info;
    VkFenceCreateInfo fence_info;
    uint32_t dimensions[4];
    uint32_t groups_x;
    uint32_t groups_y;
    VkBuffer pool_buffer = VK_NULL_HANDLE;
    VkBuffer weight_buffer = VK_NULL_HANDLE;
    VkDeviceSize offset_a = 0;
    VkDeviceSize offset_c = 0;
    VkDeviceSize size_a = 0;
    VkDeviceSize size_c = 0;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    void *device_a = NULL;
    void *device_c = NULL;
    ResidentWeight *weight = NULL;
    int status = -1;
    int command_allocated = 0;
    int descriptor_allocated = 0;
    int descriptor_pool_created = 0;
    int submitted = 0;
    VkBool32 wait_succeeded = 0;
    VkDeviceSize bytes_a = (VkDeviceSize)m * (VkDeviceSize)k * sizeof(float);
    VkDeviceSize bytes_c = (VkDeviceSize)m * (VkDeviceSize)n * sizeof(float);

    if (!g_vulkan.initialized) {
        report_error("resident quantized matmul called before initialization");
        return -1;
    }
    weight = find_resident_weight(weight_handle);
    if (weight == NULL || quant_format_info(weight->weight_format) == NULL) {
        report_error("resident quantized matmul called with an invalid handle");
        return -1;
    }
    weight_buffer = weight->buffer;
    if (m <= 0 || k <= 0 || n <= 0 || weight->row_bytes == 0U) {
        report_error("invalid resident quantized matmul dimensions");
        return -1;
    }
    bytes_a = (VkDeviceSize)m * (VkDeviceSize)k * sizeof(float);
    bytes_c = (VkDeviceSize)m * (VkDeviceSize)n * sizeof(float);
    if (bytes_a > g_vulkan.properties.limits.maxStorageBufferRange ||
        bytes_c > g_vulkan.properties.limits.maxStorageBufferRange ||
        (VkDeviceSize)weight->size >
            g_vulkan.properties.limits.maxStorageBufferRange) {
        report_error("resident quantized matmul allocation exceeds limits");
        return -1;
    }
    groups_x = ((uint32_t)n + 15U) / 16U;
    groups_y = ((uint32_t)m + 15U) / 16U;
    if (m == 1) {
        groups_x = ((uint32_t)n + 63U) / 64U;
        groups_y = 1U;
    }

    format = quant_format_info(weight->weight_format);
    pipeline_slot =
        format != NULL ? quant_pipeline_slot(weight->weight_format) : NULL;
    matmul_lock();
    g_vk_profile.op_calls += 1;
    if (pipeline_slot == NULL ||
        (*pipeline_slot == VK_NULL_HANDLE &&
         ensure_matmul_quant_pipeline(format) != 0)) {
        matmul_unlock();
        return -1;
    }
    /* The M=1 decode GEMV binds the format's GEMV pipeline slot - ensure it
     * exactly like the streaming path does. The resident path originally
     * skipped this ensure, so a slot that was never created (a driver whose
     * GEMV pipeline creation failed, or a format whose first use went
     * straight to the resident path) bound a NULL pipeline handle and
     * segfaulted the host (issue #6). */
    if (m == 1 &&
        ensure_matmul_gemv_quant_pipeline(format) != 0) {
        matmul_unlock();
        return -1;
    }
    matmul_unlock();

    device_a = vk_alloc_vram((size_t)bytes_a);
    device_c = vk_alloc_vram((size_t)bytes_c);
    if (device_a == NULL || device_c == NULL) {
        goto cleanup;
    }
    profile_upload(device_a, a, (size_t)bytes_a);
    memset(device_c, 0, (size_t)bytes_c);
    if (vk_get_vram_allocation(device_a, &pool_buffer, &offset_a, &size_a) !=
            0 ||
        vk_get_vram_allocation(device_c, &pool_buffer, &offset_c, &size_c) !=
            0) {
        goto cleanup;
    }

    memset(&descriptor_pool_size, 0, sizeof(descriptor_pool_size));
    descriptor_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptor_pool_size.descriptorCount = 3;
    memset(&descriptor_pool_info, 0, sizeof(descriptor_pool_info));
    descriptor_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_info.maxSets = 1;
    descriptor_pool_info.poolSizeCount = 1;
    descriptor_pool_info.pPoolSizes = &descriptor_pool_size;
    if (vkCreateDescriptorPool(g_vulkan.device, &descriptor_pool_info, NULL,
                               &descriptor_pool) != VK_SUCCESS) {
        goto cleanup;
    }
    descriptor_pool_created = 1;
    memset(&descriptor_allocate_info, 0, sizeof(descriptor_allocate_info));
    descriptor_allocate_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    descriptor_allocate_info.descriptorPool = descriptor_pool;
    descriptor_allocate_info.descriptorSetCount = 1;
    descriptor_allocate_info.pSetLayouts = &g_matmul_descriptor_layout;
    if (vkAllocateDescriptorSets(g_vulkan.device, &descriptor_allocate_info,
                                 &descriptor_set) != VK_SUCCESS) {
        goto cleanup;
    }
    descriptor_allocated = 1;
    buffer_infos[0].buffer = pool_buffer;
    buffer_infos[0].offset = offset_a;
    buffer_infos[0].range = size_a;
    buffer_infos[1].buffer = weight_buffer;
    buffer_infos[1].offset = 0;
    buffer_infos[1].range = weight->size;
    buffer_infos[2].buffer = pool_buffer;
    buffer_infos[2].offset = offset_c;
    buffer_infos[2].range = size_c;
    memset(descriptor_writes, 0, sizeof(descriptor_writes));
    for (uint32_t i = 0; i < 3; ++i) {
        descriptor_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptor_writes[i].dstSet = descriptor_set;
        descriptor_writes[i].dstBinding = i;
        descriptor_writes[i].descriptorCount = 1;
        descriptor_writes[i].descriptorType =
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptor_writes[i].pBufferInfo = &buffer_infos[i];
    }
    vkUpdateDescriptorSets(g_vulkan.device, 3, descriptor_writes, 0, NULL);

    memset(&command_allocate_info, 0, sizeof(command_allocate_info));
    command_allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_allocate_info.commandPool = g_vulkan.command_pool;
    command_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocate_info.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(g_vulkan.device, &command_allocate_info,
                                 &command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    command_allocated = 1;
    memset(&command_begin_info, 0, sizeof(command_begin_info));
    command_begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    command_begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(command_buffer, &command_begin_info) != VK_SUCCESS) {
        goto cleanup;
    }
    dimensions[0] = (uint32_t)m;
    dimensions[1] = (uint32_t)k;
    dimensions[2] = (uint32_t)n;
    dimensions[3] = weight->row_bytes;
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m == 1
                          ? g_matmul_gemv_quant_pipelines[weight->weight_format -
                                                          CHEETAH_QUANT_PIPELINE_BASE]
                          : *pipeline_slot);
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_matmul_pipeline_layout, 0, 1, &descriptor_set,
                            0, NULL);
    vkCmdPushConstants(command_buffer, g_matmul_pipeline_layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dimensions),
                       dimensions);
    vkCmdDispatch(command_buffer, groups_x, groups_y, 1);
    if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
        goto cleanup;
    }
    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence) != VK_SUCCESS) {
        goto cleanup;
    }
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &command_buffer;
    if (vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence) !=
        VK_SUCCESS) {
        goto cleanup;
    }
    submitted = 1;
    if (profile_wait_fences(g_vulkan.device, fence) != VK_SUCCESS) {
        goto cleanup;
    }
    wait_succeeded = 1;
    profile_copyback(c, device_c, (size_t)bytes_c);
    status = 0;

cleanup:
    if (device_a != NULL) {
        vk_free_vram(device_a);
    }
    if (device_c != NULL) {
        vk_free_vram(device_c);
    }
    if (fence != VK_NULL_HANDLE) {
        vkDestroyFence(g_vulkan.device, fence, NULL);
    }
    if (command_allocated && command_buffer != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &command_buffer);
    }
    if (descriptor_allocated && descriptor_set != VK_NULL_HANDLE) {
        vkFreeDescriptorSets(g_vulkan.device, descriptor_pool, 1,
                             &descriptor_set);
    }
    if (descriptor_pool_created && descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g_vulkan.device, descriptor_pool, NULL);
    }
    (void)submitted;
    (void)wait_succeeded;
    return status;
}

/* ---- Batched submission ----
 *
 * A batch records many operator dispatches into one primary command buffer
 * and pays a single submit + fence wait for all of them. Two submission
 * rounds per decoder layer instead of one per operator removes the
 * launch-overhead floor that made Vulkan decode dispatch-limited
 * (issue #3: ~200-400 submits per token at ~0.1-0.3 ms each).
 *
 * Soundness contract (the Rust executor upholds it):
 *  - A source span's host pointer is read once, at record time, unless the
 *    span carries no host pointer (device-produced intermediate whose device
 *    content an earlier op in this batch wrote).
 *  - A destination span's host pointer is written once, after the batch
 *    fence; until then the host mirror is stale and must not be read.
 *  - Pool allocations made through vk_batch_alloc are freed at batch end.
 *  - Host-side mutations of spans between record calls are invisible to the
 *    GPU; the caller therefore keeps every intermediate device-side.
 *
 * Barriers: dispatches inside one command buffer have no implicit ordering,
 * so a compute->compute SSBO barrier follows every dispatch and a transfer
 * barrier brackets every copy. */

/* VKB_* pipeline codes, the VkBatchSpan layout and the public entry points
 * come from cheetah_vulkan.h — the batch section below implements them. */

static struct VkBatchState {
    int recording;
    int failed;
    VkCommandBuffer command_buffer;
    VkDescriptorPool descriptor_pool;
    uint32_t descriptor_capacity;
    uint32_t descriptors_used;
    void **transients;
    size_t transient_count;
    size_t transient_capacity;
    struct VkBatchCopyback {
        void *host;
        const void *device;
        size_t bytes;
    } *copybacks;
    size_t copyback_count;
    size_t copyback_capacity;
} g_batch;

static void record_compute_barrier(VkCommandBuffer command_buffer) {
    VkMemoryBarrier barrier;
    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                            VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command_buffer,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                         0, NULL, 0, NULL);
}

static int record_pool_span(const VkBatchSpan *span, VkBuffer *buffer,
                            VkDeviceSize *offset, VkDeviceSize *range) {
    if (span->handle != 0) {
        ResidentWeight *weight = find_resident_weight(span->handle);
        if (weight == NULL) {
            report_error("batch dispatch references an unknown weight handle");
            return -1;
        }
        *buffer = weight->buffer;
        *offset = 0;
        *range = weight->size;
        return 0;
    }
    if (span->device == NULL) {
        report_error("batch dispatch span has neither device nor handle");
        return -1;
    }
    return vk_get_vram_allocation(span->device, buffer, offset, range);
}

int vk_batch_begin(uint32_t max_ops) {
    VkCommandBufferAllocateInfo command_info;
    VkDescriptorPoolSize pool_size;
    VkDescriptorPoolCreateInfo pool_info;
    VkCommandBufferBeginInfo begin_info;
    VkResult result;

    if (!g_vulkan.initialized) {
        report_error("vk_batch_begin called before initialization");
        return -1;
    }
    if (g_batch.recording) {
        report_error("a Vulkan batch is already being recorded");
        return -1;
    }
    if (max_ops == 0) {
        report_error("a Vulkan batch must reserve at least one dispatch");
        return -1;
    }
    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    command_info.commandPool = g_vulkan.command_pool;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    result = vkAllocateCommandBuffers(g_vulkan.device, &command_info,
                                      &g_batch.command_buffer);
    if (check_vk_result(result, "vkAllocateCommandBuffers(batch)") != 0) {
        return -1;
    }
    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    result = vkBeginCommandBuffer(g_batch.command_buffer, &begin_info);
    if (check_vk_result(result, "vkBeginCommandBuffer(batch)") != 0) {
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &g_batch.command_buffer);
        g_batch.command_buffer = VK_NULL_HANDLE;
        return -1;
    }
    memset(&pool_size, 0, sizeof(pool_size));
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = max_ops * VKB_SLOT_COUNT;
    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = max_ops;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    result = vkCreateDescriptorPool(g_vulkan.device, &pool_info, NULL,
                                    &g_batch.descriptor_pool);
    if (check_vk_result(result, "vkCreateDescriptorPool(batch)") != 0) {
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &g_batch.command_buffer);
        g_batch.command_buffer = VK_NULL_HANDLE;
        return -1;
    }
    g_batch.recording = 1;
    g_batch.failed = 0;
    g_batch.descriptor_capacity = max_ops;
    g_batch.descriptors_used = 0;
    g_batch.transient_count = 0;
    g_batch.copyback_count = 0;
    return 0;
}

void *vk_batch_alloc(size_t bytes) {
    void *pointer;
    void **grown;
    struct VkBatchCopyback *unused;
    (void)unused;

    if (!g_batch.recording) {
        report_error("vk_batch_alloc outside a recording batch");
        return NULL;
    }
    pointer = vk_alloc_vram(bytes);
    if (pointer == NULL) {
        g_batch.failed = 1;
        return NULL;
    }
    if (g_batch.transient_count == g_batch.transient_capacity) {
        size_t capacity = g_batch.transient_capacity == 0
                              ? 64
                              : g_batch.transient_capacity * 2;
        grown = (void **)realloc(g_batch.transients,
                                 capacity * sizeof(*grown));
        if (grown == NULL) {
            vk_free_vram(pointer);
            g_batch.failed = 1;
            return NULL;
        }
        g_batch.transients = grown;
        g_batch.transient_capacity = capacity;
    }
    g_batch.transients[g_batch.transient_count++] = pointer;
    return pointer;
}

int vk_batch_dispatch(uint32_t pipeline,
                      const uint32_t *parameters, uint32_t parameter_count,
                      const VkBatchSpan *sources,
                      const VkBatchSpan *destinations,
                      uint32_t group_count_x, uint32_t group_count_y) {
    VkBuffer buffers[VKB_SLOT_COUNT];
    VkDeviceSize offsets[VKB_SLOT_COUNT];
    VkDeviceSize ranges[VKB_SLOT_COUNT];
    VkDescriptorBufferInfo buffer_infos[VKB_SLOT_COUNT];
    VkWriteDescriptorSet writes[VKB_SLOT_COUNT];
    VkDescriptorSetAllocateInfo set_info;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkPipeline pipeline_handle = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t slot_count;
    uint32_t push_constants;
    uint32_t i;
    VkResult result;

    if (!g_batch.recording) {
        report_error("vk_batch_dispatch outside a recording batch");
        return -1;
    }
    if (g_batch.failed) {
        return -1;
    }
    if (parameters == NULL || sources == NULL || destinations == NULL) {
        report_error("invalid batch dispatch arguments");
        g_batch.failed = 1;
        return -1;
    }
    if (pipeline == VKB_PIPELINE_QWEN || pipeline == VKB_PIPELINE_SHARED) {
        slot_count = VKB_SLOT_COUNT;
        push_constants = 8;
        layout = g_qwen_pipeline_layout;
        if (ensure_qwen_pipeline() != 0) {
            g_batch.failed = 1;
            return -1;
        }
        pipeline_handle = g_qwen_pipeline;
    } else if (pipeline == VKB_PIPELINE_MATMUL_F32 ||
               pipeline == VKB_PIPELINE_MATMUL_BF16) {
        int bfloat16 = pipeline == VKB_PIPELINE_MATMUL_BF16;
        slot_count = 3;
        push_constants = 4;
        if (ensure_matmul_pipeline(bfloat16) != 0) {
            g_batch.failed = 1;
            return -1;
        }
        /* M=1 dispatches the GEMV specialization (parameters[0] = m); the
         * group counts are the GEMV geometry, not the caller's GEMM tile. */
        int gemv = parameters[0] == 1u;
        if (gemv && ensure_matmul_gemv_pipeline(bfloat16) != 0) {
            g_batch.failed = 1;
            return -1;
        }
        pipeline_handle = gemv
                              ? (bfloat16 ? g_matmul_gemv_bf16_pipeline
                                          : g_matmul_gemv_pipeline)
                              : (bfloat16 ? g_matmul_bf16_pipeline
                                          : g_matmul_pipeline);
        layout = g_matmul_pipeline_layout;
        if (gemv) {
            group_count_x = (parameters[2] + 63U) / 64U;
            group_count_y = 1U;
        }
    } else if (pipeline >= VKB_PIPELINE_MATMUL_QUANT_BASE) {
        const struct QuantFormatInfo *format = quant_format_info(
            pipeline - VKB_PIPELINE_MATMUL_QUANT_BASE);
        VkPipeline *slot = format != NULL
                               ? quant_pipeline_slot(format->weight_format)
                               : NULL;
        slot_count = 3;
        push_constants = 4;
        if (format == NULL || slot == NULL ||
            (*slot == VK_NULL_HANDLE &&
             ensure_matmul_quant_pipeline(format) != 0)) {
            report_error("batch dispatch references an unknown quant format");
            g_batch.failed = 1;
            return -1;
        }
        int gemv = parameters[0] == 1u;
        if (gemv &&
            g_matmul_gemv_quant_pipelines[format->weight_format -
                                          CHEETAH_QUANT_PIPELINE_BASE] ==
                VK_NULL_HANDLE &&
            ensure_matmul_gemv_quant_pipeline(format) != 0) {
            report_error("batch dispatch could not build the quant GEMV pipeline");
            g_batch.failed = 1;
            return -1;
        }
        pipeline_handle = gemv
                              ? g_matmul_gemv_quant_pipelines
                                    [format->weight_format -
                                     CHEETAH_QUANT_PIPELINE_BASE]
                              : *slot;
        layout = g_matmul_pipeline_layout;
        if (gemv) {
            group_count_x = (parameters[2] + 63U) / 64U;
            group_count_y = 1U;
        }
    } else {
        report_error("unknown batch pipeline code");
        g_batch.failed = 1;
        return -1;
    }
    if (parameter_count != push_constants) {
        report_error("batch dispatch push-constant count mismatch");
        g_batch.failed = 1;
        return -1;
    }
    if (group_count_x == 0 || group_count_y == 0 ||
        group_count_x > g_vulkan.properties.limits.maxComputeWorkGroupCount[0] ||
        group_count_y > g_vulkan.properties.limits.maxComputeWorkGroupCount[1]) {
        report_error("batch dispatch exceeds compute dispatch limits");
        g_batch.failed = 1;
        return -1;
    }
    /* Eager-slot semantics: a slot bound as a destination starts zeroed (the
     * eager paths memset destination buffers after allocating them, and a
     * same-slot upload is ignored); a source-only slot uploads its host mirror
     * at record time. Resident weights bind their own device-local buffer. */
    for (i = 0; i < slot_count; ++i) {
        const VkBatchSpan *source = &sources[i];
        const VkBatchSpan *destination = &destinations[i];
        if (destination->device != NULL) {
            if (record_pool_span(destination, &buffers[i], &offsets[i],
                                 &ranges[i]) != 0) {
                g_batch.failed = 1;
                return -1;
            }
            memset(destination->device, 0, destination->bytes);
        } else if (source->device != NULL || source->handle != 0) {
            if (record_pool_span(source, &buffers[i], &offsets[i],
                                 &ranges[i]) != 0) {
                g_batch.failed = 1;
                return -1;
            }
            if (source->host != NULL && source->bytes > 0 &&
                source->handle == 0) {
                profile_upload(source->device, source->host, source->bytes);
            }
        } else if (source->host != NULL && source->bytes > 0) {
            /* Host-upload source without caller-provided device memory
             * (norm weights, bias vectors, freq tables, the KV cache): the
             * batch allocates the transient and uploads at record time. */
            size_t allocation_size = (source->bytes + 3U) & ~(size_t)3U;
            if (allocation_size == 0) allocation_size = 4;
            void *device = vk_batch_alloc(allocation_size);
            if (device == NULL) {
                g_batch.failed = 1;
                return -1;
            }
            profile_upload(device, source->host, source->bytes);
            if (vk_get_vram_allocation(device, &buffers[i], &offsets[i],
                                       &ranges[i]) != 0) {
                g_batch.failed = 1;
                return -1;
            }
        } else {
            buffers[i] = g_vulkan.pool_buffer;
            offsets[i] = 0;
            ranges[i] = 0;
        }
        if (destination->handle != 0) {
            report_error("resident weights cannot be batch destinations");
            g_batch.failed = 1;
            return -1;
        }
        if (destination->host != NULL && destination->bytes > 0) {
            struct VkBatchCopyback *grown;
            if (g_batch.copyback_count == g_batch.copyback_capacity) {
                size_t capacity = g_batch.copyback_capacity == 0
                                      ? 64
                                      : g_batch.copyback_capacity * 2;
                grown = (struct VkBatchCopyback *)realloc(
                    g_batch.copybacks,
                    capacity * sizeof(*g_batch.copybacks));
                if (grown == NULL) {
                    g_batch.failed = 1;
                    return -1;
                }
                g_batch.copybacks = grown;
                g_batch.copyback_capacity = capacity;
            }
            g_batch.copybacks[g_batch.copyback_count].host =
                destination->host;
            g_batch.copybacks[g_batch.copyback_count].device =
                destination->device;
            g_batch.copybacks[g_batch.copyback_count].bytes =
                destination->bytes;
            g_batch.copyback_count += 1;
        }
        buffer_infos[i].buffer = buffers[i];
        buffer_infos[i].offset = offsets[i];
        buffer_infos[i].range = ranges[i];
    }
    if (g_batch.descriptors_used == g_batch.descriptor_capacity) {
        report_error("batch descriptor capacity exhausted");
        g_batch.failed = 1;
        return -1;
    }
    memset(&set_info, 0, sizeof(set_info));
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_info.descriptorPool = g_batch.descriptor_pool;
    set_info.descriptorSetCount = 1;
    set_info.pSetLayouts = slot_count == 3 ? &g_matmul_descriptor_layout
                                           : &g_qwen_descriptor_layout;
    result = vkAllocateDescriptorSets(g_vulkan.device, &set_info,
                                      &descriptor_set);
    if (check_vk_result(result, "vkAllocateDescriptorSets(batch)") != 0) {
        g_batch.failed = 1;
        return -1;
    }
    g_batch.descriptors_used += 1;
    memset(writes, 0, sizeof(writes));
    for (i = 0; i < slot_count; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptor_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffer_infos[i];
    }
    vkUpdateDescriptorSets(g_vulkan.device, slot_count, writes, 0, NULL);
    vkCmdBindPipeline(g_batch.command_buffer,
                      VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_handle);
    vkCmdBindDescriptorSets(g_batch.command_buffer,
                            VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &descriptor_set, 0, NULL);
    vkCmdPushConstants(g_batch.command_buffer, layout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       parameter_count * sizeof(uint32_t), parameters);
    vkCmdDispatch(g_batch.command_buffer, group_count_x, group_count_y, 1);
    record_compute_barrier(g_batch.command_buffer);
    g_vk_profile.op_calls += 1;
    return 0;
}


int vk_batch_copy(void *destination, const void *source, size_t bytes) {
    VkBuffer source_buffer;
    VkBuffer destination_buffer;
    VkDeviceSize source_offset;
    VkDeviceSize destination_offset;
    VkDeviceSize source_range;
    VkDeviceSize destination_range;
    VkBufferCopy copy_region;
    VkMemoryBarrier pre_barrier;
    VkMemoryBarrier post_barrier;

    if (!g_batch.recording) {
        report_error("vk_batch_copy outside a recording batch");
        return -1;
    }
    if (g_batch.failed) {
        return -1;
    }
    if (destination == NULL || source == NULL || bytes == 0 ||
        vk_get_vram_allocation((void *)source, &source_buffer,
                               &source_offset, &source_range) != 0 ||
        vk_get_vram_allocation(destination, &destination_buffer,
                               &destination_offset, &destination_range) != 0) {
        report_error("invalid batch copy arguments");
        g_batch.failed = 1;
        return -1;
    }
    if (source_buffer != g_vulkan.pool_buffer ||
        destination_buffer != g_vulkan.pool_buffer) {
        report_error("batch copies must stay inside the memory pool");
        g_batch.failed = 1;
        return -1;
    }
    copy_region.srcOffset = source_offset;
    copy_region.dstOffset = destination_offset;
    copy_region.size = (VkDeviceSize)bytes;
    /* The copy is a transfer-stage write bracketed by transfer barriers:
     * prior compute writes must land before the copy reads, and the copied
     * bytes must be visible to the following compute dispatches. */
    memset(&pre_barrier, 0, sizeof(pre_barrier));
    pre_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    pre_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    pre_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(g_batch.command_buffer,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre_barrier,
                         0, NULL, 0, NULL);
    vkCmdCopyBuffer(g_batch.command_buffer, source_buffer,
                    destination_buffer, 1, &copy_region);
    memset(&post_barrier, 0, sizeof(post_barrier));
    post_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    post_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                 VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(g_batch.command_buffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &post_barrier, 0, NULL, 0, NULL);
    return 0;
}

/* Tear the batch down without submitting: frees every transient allocation,
 * the descriptor pool and the command buffer. Safe on failure paths. */
static void batch_discard(void) {
    if (g_batch.command_buffer != VK_NULL_HANDLE) {
        vkEndCommandBuffer(g_batch.command_buffer);
        vkFreeCommandBuffers(g_vulkan.device, g_vulkan.command_pool, 1,
                             &g_batch.command_buffer);
        g_batch.command_buffer = VK_NULL_HANDLE;
    }
    if (g_batch.descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g_vulkan.device, g_batch.descriptor_pool,
                                NULL);
        g_batch.descriptor_pool = VK_NULL_HANDLE;
    }
    for (size_t i = 0; i < g_batch.transient_count; ++i) {
        vk_free_vram(g_batch.transients[i]);
    }
    g_batch.transient_count = 0;
    g_batch.copyback_count = 0;
    g_batch.recording = 0;
}

int vk_batch_end(void) {
    VkSubmitInfo submit_info;
    VkFenceCreateInfo fence_info;
    VkFence fence = VK_NULL_HANDLE;
    VkResult result;

    if (!g_batch.recording) {
        report_error("vk_batch_end outside a recording batch");
        return -1;
    }
    if (g_batch.failed) {
        batch_discard();
        return -1;
    }
    result = vkEndCommandBuffer(g_batch.command_buffer);
    if (check_vk_result(result, "vkEndCommandBuffer(batch)") != 0) {
        batch_discard();
        return -1;
    }
    memset(&fence_info, 0, sizeof(fence_info));
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_vulkan.device, &fence_info, NULL, &fence) !=
        VK_SUCCESS) {
        batch_discard();
        return -1;
    }
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &g_batch.command_buffer;
    result = vkQueueSubmit(g_vulkan.compute_queue, 1, &submit_info, fence);
    if (check_vk_result(result, "vkQueueSubmit(batch)") != 0) {
        vkDestroyFence(g_vulkan.device, fence, NULL);
        batch_discard();
        return -1;
    }
    result = profile_wait_fences(g_vulkan.device, fence);
    vkDestroyFence(g_vulkan.device, fence, NULL);
    if (check_vk_result(result, "vkWaitForFences(batch)") != 0) {
        batch_discard();
        return -1;
    }
    for (size_t i = 0; i < g_batch.copyback_count; ++i) {
        profile_copyback(g_batch.copybacks[i].host, g_batch.copybacks[i].device,
                         g_batch.copybacks[i].bytes);
    }
    batch_discard();
    return 0;
}

void vk_batch_abort(void) {
    if (g_batch.recording) {
        batch_discard();
    }
}

int vk_batch_readback(const void *device, void *host, size_t bytes) {
    struct VkBatchCopyback *grown;
    if (!g_batch.recording) {
        report_error("vk_batch_readback outside a recording batch");
        return -1;
    }
    if (g_batch.failed) {
        return -1;
    }
    if (device == NULL || host == NULL || bytes == 0) {
        report_error("invalid batch readback arguments");
        g_batch.failed = 1;
        return -1;
    }
    if (g_batch.copyback_count == g_batch.copyback_capacity) {
        size_t capacity = g_batch.copyback_capacity == 0
                              ? 64
                              : g_batch.copyback_capacity * 2;
        grown = (struct VkBatchCopyback *)realloc(
            g_batch.copybacks, capacity * sizeof(*g_batch.copybacks));
        if (grown == NULL) {
            g_batch.failed = 1;
            return -1;
        }
        g_batch.copybacks = grown;
        g_batch.copyback_capacity = capacity;
    }
    g_batch.copybacks[g_batch.copyback_count].host = host;
    g_batch.copybacks[g_batch.copyback_count].device = device;
    g_batch.copybacks[g_batch.copyback_count].bytes = bytes;
    g_batch.copyback_count += 1;
    return 0;
}

/* Device-resident KV append (1.4): records a transfer-stage copy of one
 * step's freshly computed keys/values rows from a batch-produced span into
 * the layer's persistent KV buffer at `destination_offset` bytes — without
 * the rows ever touching host memory. The whole-cache per-token upload this
 * replaces is what made long-context Vulkan decode bandwidth-bound.
 * Transfer barriers bracket the copy (compute write -> transfer read ->
 * compute read), the same discipline as vk_batch_copy. */
int vk_batch_kv_append(void *destination, size_t destination_offset,
                       const void *source, size_t bytes) {
    VkBuffer source_buffer;
    VkBuffer destination_buffer;
    VkDeviceSize source_offset;
    VkDeviceSize destination_offset_aligned;
    VkDeviceSize source_range;
    VkDeviceSize destination_range;
    VkBufferCopy copy_region;
    VkMemoryBarrier pre_barrier;
    VkMemoryBarrier post_barrier;

    if (!g_batch.recording) {
        report_error("vk_batch_kv_append outside a recording batch");
        return -1;
    }
    if (g_batch.failed) {
        return -1;
    }
    if (destination == NULL || source == NULL || bytes == 0 ||
        vk_get_vram_allocation((void *)source, &source_buffer,
                               &source_offset, &source_range) != 0 ||
        vk_get_vram_allocation(destination, &destination_buffer,
                               &destination_offset_aligned,
                               &destination_range) != 0) {
        report_error("invalid kv append arguments");
        g_batch.failed = 1;
        return -1;
    }
    if (source_buffer != g_vulkan.pool_buffer ||
        destination_buffer != g_vulkan.pool_buffer) {
        report_error("kv appends must stay inside the memory pool");
        g_batch.failed = 1;
        return -1;
    }
    if (destination_offset > SIZE_MAX - bytes ||
        destination_offset_aligned > (VkDeviceSize)SIZE_MAX - bytes) {
        report_error("kv append offset overflows");
        g_batch.failed = 1;
        return -1;
    }
    copy_region.srcOffset = source_offset;
    copy_region.dstOffset = destination_offset_aligned + (VkDeviceSize)destination_offset;
    copy_region.size = (VkDeviceSize)bytes;
    memset(&pre_barrier, 0, sizeof(pre_barrier));
    pre_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    pre_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    pre_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(g_batch.command_buffer,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre_barrier,
                         0, NULL, 0, NULL);
    vkCmdCopyBuffer(g_batch.command_buffer, source_buffer,
                    destination_buffer, 1, &copy_region);
    memset(&post_barrier, 0, sizeof(post_barrier));
    post_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    post_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                 VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(g_batch.command_buffer,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &post_barrier, 0, NULL, 0, NULL);
    return 0;
}
