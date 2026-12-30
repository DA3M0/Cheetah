// Custom operator shader: Mish activation (act.mish, op code 100) — the MSL
// mirror of mish.comp, following the shared_ops ABI exactly so the generic
// catalog dispatcher can bind it without a dedicated C entry point:
//   b0 = input (f32), b2 = output (f32)
//   params.p1 = element count, params.p2 = sub-op (unused here)
//   5 storage buffers, 8 uint push constants, 64-wide 1-D dispatch.
// The formula is the .comp's verbatim: `x · tanh(softplus(x))` with the
// numerically stable softplus (linear branch above 20 — log(1+exp(x))
// overflows past x ≈ 88, and tanh saturates far earlier, so the branch is
// invisible in the output).
//
// The entry point is named `mish`, not `main`: the MSL front-end is a C++
// clang derivative and rejects `void main(...)` at global scope ("'main'
// must return 'int'") — the same constraint that makes SPIRV-Cross rename
// SPIR-V entries to main0 when it emits MSL. mt_custom_op_checked resolves
// this kernel BY NAME (the caller passes "mish", the shader's stem — the
// same string the registration's MetalCustomShader.name carries), so the
// GLSL-side `main` contract is unchanged.

#include <metal_stdlib>
using namespace metal;

struct CustomOpParams {
    uint op;
    uint p1;
    uint p2;
    uint p3;
    uint p4;
    uint p5;
    uint p6;
    uint p7;
};

// The .comp's softplus, verbatim.
static inline float softplus(float value) {
    return value > 20.0 ? value : log(1.0 + exp(value));
}

kernel void mish(device const uint* b0 [[buffer(0)]],
                 device const uint* b1 [[buffer(1)]],
                 device uint* b2 [[buffer(2)]],
                 device uint* b3 [[buffer(3)]],
                 device const uint* b4 [[buffer(4)]],
                 constant CustomOpParams& params [[buffer(5)]],
                 uint gid [[thread_position_in_grid]]) {
    if (gid >= params.p1) {
        return;
    }
    float value = as_type<float>(b0[gid]);
    b2[gid] = as_type<uint>(value * tanh(softplus(value)));
}
