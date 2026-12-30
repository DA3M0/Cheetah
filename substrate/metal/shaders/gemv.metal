#include <metal_stdlib>
using namespace metal;

// The gemv push constants: {m, k, n, transpose_b} serve the f32/bf16
// kernels, row_bytes (the padded per-row payload stride of the quantized
// weight buffer) the quantized ones — one 5-word block, the same slots the
// Vulkan gemv shaders receive (the quantized shaders name slot 4
// `row_bytes`, the f32/bf16 ones `transpose_b`).
struct Dimensions {
    uint m;
    uint k;
    uint n;
    uint transpose_b;
    uint row_bytes;
};

// The per-format weight decodes — file-scope statics (MSL forbids nested
// function definitions; the .comp originals were file-scope too). Each
// takes the buffer and the dimensions the kernel body held implicitly.
static inline float load_bf16(device const uint* b, constant Dimensions& d,
                              uint index) {
    uint packed = b[index >> 1];
    uint component = index & 1u;
    if ((d.transpose_b & 2u) != 0u) {
        half2 half_values = as_type<half2>(packed);
        return component == 0u ? float(half_values.x) : float(half_values.y);
    }
    uint value = component == 0u ? (packed & 0xffffu) : (packed >> 16u);
    return as_type<float>(value << 16u);
}

static inline float load_q8_code(device const uint* b, constant Dimensions& d,
                                 uint row, uint column) {
    uint head = d.n;
    uint packed = b[head + row * (d.row_bytes / 4u) + column / 4u];
    uint shift = (column % 4u) * 8u;
    return float(int(packed << (24u - shift)) >> 24u); // sign-extend the i8 lane
}

static inline float load_q4(device const uint* b, constant Dimensions& d,
                            uint row, uint column) {
    float scale = as_type<float>(b[row]);
    uint head = d.n;
    uint packed = b[head + row * (d.row_bytes / 4u) + column / 8u];
    uint shift = (column % 8u) * 4u;
    uint nibble = (packed >> shift) & 0xFu;
    int quantized = int(nibble >= 8u ? nibble - 16u : nibble); // sign-extend the i4 lane
    return scale * float(quantized);
}

static inline float load_q6(device const uint* b, constant Dimensions& d,
                            uint row, uint column) {
    float scale = as_type<float>(b[row]);
    uint head = d.n;
    uint packed = b[head + row * (d.row_bytes / 4u) + column / 8u];
    uint bit_offset = (column / 8u) * 48u + (column % 8u) * 6u;
    uint word_base = d.n + row * (d.row_bytes / 4u);
    uint lo = b[word_base + bit_offset / 32u];
    uint hi = b[word_base + bit_offset / 32u + 1u];
    uint shift = bit_offset % 32u;
    uint six = shift <= 26u ? ((lo >> shift) | (hi << (32u - shift))) & 0x3Fu
                            : (lo >> shift) & 0x3Fu; // the 6-bit lane spans at most two words
    int quantized = int(six >= 32u ? six - 64u : six); // sign-extend the i6 lane
    return scale * float(quantized);
}

// ── gemv_f32_msl (from matmul_gemv_f32.comp) ──
kernel void gemv_f32_msl(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* c [[buffer(2)]],
                         constant Dimensions& d [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    uint column = gid;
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
    uint column = gid;
    if (column >= d.n) {
        return;
    }

    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        uint b_index = (d.transpose_b & 1u) == 0u
                           ? index * d.n + column
                           : column * d.k + index;
        sum += a[index] * load_bf16(b, d, b_index);
    }
    c[column] = sum;
}


// ── gemv_q8_msl (from matmul_gemv_q8.comp) ──
kernel void gemv_q8_msl(device const float* a [[buffer(0)]],
                        device const uint* b [[buffer(1)]],
                        device float* c [[buffer(2)]],
                        constant Dimensions& d [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    uint column = gid;
    if (column >= d.n) {
        return;
    }
    // Hoisted: the row scale is one buffer read, not k reads.
    float scale = as_type<float>(b[column]);
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[index] * load_q8_code(b, d, column, index);
    }
    c[column] = sum * scale;
}


// ── gemv_q4_msl (from matmul_gemv_q4.comp) ──
kernel void gemv_q4_msl(device const float* a [[buffer(0)]],
                        device const uint* b [[buffer(1)]],
                        device float* c [[buffer(2)]],
                        constant Dimensions& d [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    uint column = gid;
    if (column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[index] * load_q4(b, d, column, index);
    }
    c[column] = sum;
}


// ── gemv_q6_msl (from matmul_gemv_q6.comp) ──
kernel void gemv_q6_msl(device const float* a [[buffer(0)]],
                        device const uint* b [[buffer(1)]],
                        device float* c [[buffer(2)]],
                        constant Dimensions& d [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    uint column = gid;
    if (column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[index] * load_q6(b, d, column, index);
    }
    c[column] = sum;
}
