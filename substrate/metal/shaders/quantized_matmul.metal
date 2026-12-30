#include <metal_stdlib>
using namespace metal;

// The quantized-matmul push constants: {m, k, n, row_bytes} — slot 4 carries
// the padded per-row payload stride of the quantized weight buffer (the
// plain-matmul shaders name the same slot `transpose_b`).
struct Dimensions {
    uint m;
    uint k;
    uint n;
    uint row_bytes;
};

// The per-format decodes — file-scope statics (MSL forbids nested function
// definitions; the .comp originals were file-scope too). Each takes the
// buffer and the dimensions the kernel body held implicitly.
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
    // The code's absolute bit offset inside the row's payload: 8 codes per
    // 6-byte group, 6 bits per lane.
    uint bit_offset = (column / 8u) * 48u + (column % 8u) * 6u;
    uint word_base = d.n + row * (d.row_bytes / 4u);
    uint lo = b[word_base + bit_offset / 32u];
    // A 6-bit code spans into the next word only above shift 26 (26 + 6 >
    // 32); the row's 4-byte padding guarantees that word exists and the
    // spanning read never crosses into the next row.
    uint hi = b[word_base + bit_offset / 32u + 1u];
    uint shift = bit_offset % 32u;
    uint window = shift <= 26u ? (lo >> shift)
                               : ((lo >> shift) | (hi << (32u - shift)));
    uint code = window & 0x3Fu;
    int quantized = int(code >= 32u ? code - 64u : code); // sign-extend the i6 lane
    return scale * float(quantized);
}

// ── matmul_q8_msl (from matmul_q8.comp) ──
kernel void matmul_q8_msl(device const float* a [[buffer(0)]],
                          device const uint* b [[buffer(1)]],
                          device float* c [[buffer(2)]],
                          constant Dimensions& d [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint column = gid.x;
    if (row >= d.m || column >= d.n) {
        return;
    }
    // Hoisted: the row scale is one buffer read, not k reads.
    float scale = as_type<float>(b[column]);
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[row * d.k + index] * load_q8_code(b, d, column, index);
    }
    c[row * d.n + column] = sum * scale;
}


// ── matmul_q4_msl (from matmul_q4.comp) ──
kernel void matmul_q4_msl(device const float* a [[buffer(0)]],
                          device const uint* b [[buffer(1)]],
                          device float* c [[buffer(2)]],
                          constant Dimensions& d [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint column = gid.x;
    if (row >= d.m || column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[row * d.k + index] * load_q4(b, d, column, index);
    }
    c[row * d.n + column] = sum;
}


// ── matmul_q6_msl (from matmul_q6.comp) ──
kernel void matmul_q6_msl(device const float* a [[buffer(0)]],
                          device const uint* b [[buffer(1)]],
                          device float* c [[buffer(2)]],
                          constant Dimensions& d [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint column = gid.x;
    if (row >= d.m || column >= d.n) {
        return;
    }
    float sum = 0.0;
    for (uint index = 0; index < d.k; ++index) {
        sum += a[row * d.k + index] * load_q6(b, d, column, index);
    }
    c[row * d.n + column] = sum;
}
