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
