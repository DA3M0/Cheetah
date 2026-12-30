// ── shared_op (from shared_ops.comp) ──
// The shared-ops catalog port (2.1.0 Wave 2 ⑥ — the Metal segment 3): the
// 5-storage-buffer / 8-push-constant dispatch translated 1:1 from the GLSL.
// One public kernel entry covers the op codes the engine dispatches through
// the shared pipeline; every op branch keeps the .comp's per-invocation
// bounds guard and its per-thread reduction loops (the .comp has no barriers
// — each invocation recomputes its row/group/head reduction redundantly, so
// the MSL mirrors that and no threadgroup or simd op appears here).
//
// Op 4 (attention), 19 (dense attention) and the device-KV / pool family
// (20..22) stay on the Vulkan side for this segment — the unknown op codes
// fall through with no writes, exactly like the .comp's main().
//
// Translation conventions (established by gemv.metal / matmul.metal): raw
// buffers ride `device const uint*` / `device uint*`, bit casts ride
// `as_type<float>` / `as_type<uint>`, `unpackHalf2x16` becomes
// `as_type<half2>`. Intrinsic renames for MSL 2.x: `inversesqrt` → `rsqrt`,
// float `max`/`min` → `fmax`/`fmin`, float `abs` → `fabs`. The erf/gelu/tanh
// helper math is the .comp's verbatim — same constants, same order of
// operations — so the device parity against the portable CPU references
// stays tight.

#include <metal_stdlib>
using namespace metal;

struct SharedOpParams {
    uint op;
    uint p1;
    uint p2;
    uint p3;
    uint p4;
    uint p5;
    uint p6;
    uint p7;
};

// The weight/bias decode: format 0 = f32, 2 = f16 (the unpackHalf2x16
// equivalent as_type<half2>), else bf16 (the low/high 16 bits widened) —
// the same decode gemv_bf16_msl performs.
static inline float load_weight(device const uint* table, uint index, uint format) {
    if (format == 0u) {
        return as_type<float>(table[index]);
    }
    uint packed = table[index >> 1u];
    uint component = index & 1u;
    if (format == 2u) {
        half2 half_values = as_type<half2>(packed);
        return component == 0u ? float(half_values.x) : float(half_values.y);
    }
    uint value = component == 0u ? (packed & 0xffffu) : (packed >> 16u);
    return as_type<float>(value << 16u);
}

static inline float load_bias(device const uint* table, uint index, uint format) {
    if (format == 0u) {
        return as_type<float>(table[index]);
    }
    uint packed = table[index >> 1u];
    uint component = index & 1u;
    if (format == 2u) {
        half2 half_values = as_type<half2>(packed);
        return component == 0u ? float(half_values.x) : float(half_values.y);
    }
    uint value = component == 0u ? (packed & 0xffffu) : (packed >> 16u);
    return as_type<float>(value << 16u);
}

// op 0: rms_norm. p1 = rows, p2 = width, p3 = f32 eps bits, p4 = weight
// format (0 = f32). b0 = x, b1 = weight, b2 = out. One thread per row.
static inline void run_rms_norm(device const uint* b0, device const uint* b1,
                                device uint* b2, constant SharedOpParams& params,
                                uint index) {
    uint rows = params.p1;
    uint width = params.p2;
    if (index >= rows) {
        return;
    }
    uint start = index * width;
    float sum = 0.0;
    for (uint i = 0u; i < width; ++i) {
        float value = as_type<float>(b0[start + i]);
        sum += value * value;
    }
    float inverse = rsqrt(sum / float(width) + as_type<float>(params.p3));
    for (uint i = 0u; i < width; ++i) {
        float value = as_type<float>(b0[start + i]);
        b2[start + i] =
            as_type<uint>(value * inverse * load_weight(b1, i, params.p4));
    }
}

// op 7: layer_norm. p1 = rows, p2 = width, p3 = f32 eps bits, p4 = format
// (0 = f32). b0 = x, b1 = weight, b4 = bias, b2 = out. One thread per row.
static inline void run_layer_norm(device const uint* b0, device const uint* b1,
                                  device const uint* b4, device uint* b2,
                                  constant SharedOpParams& params, uint index) {
    uint rows = params.p1;
    uint width = params.p2;
    if (index >= rows) {
        return;
    }
    uint start = index * width;
    float mean = 0.0;
    for (uint i = 0u; i < width; ++i) {
        mean += as_type<float>(b0[start + i]);
    }
    mean /= float(width);
    float variance = 0.0;
    for (uint i = 0u; i < width; ++i) {
        float delta = as_type<float>(b0[start + i]) - mean;
        variance += delta * delta;
    }
    float inverse = rsqrt(variance / float(width) +
                          as_type<float>(params.p3));
    for (uint i = 0u; i < width; ++i) {
        float normalized = (as_type<float>(b0[start + i]) - mean) * inverse;
        b2[start + i] =
            as_type<uint>(normalized * load_weight(b1, i, params.p4) +
                          load_bias(b4, i, params.p4));
    }
}

static inline float gelu_erf(float value) {
    float sign_value = value < 0.0 ? -1.0 : 1.0;
    float x = fabs(value) / sqrt(2.0);
    float t = 1.0 / (1.0 + 0.3275911 * x);
    float erf_value = 1.0 - (((((1.061405429 * t - 1.453152027) * t) +
                                1.421413741) * t - 0.284496736) * t +
                              0.254829592) * t * exp(-x * x);
    return 0.5 * value * (1.0 + sign_value * erf_value);
}

// ops 1/2/5/6: elementwise over two f32 buffers. p1 = count; the op code
// picks the gate (1 = add, 2 = silu ⊙ rhs, 3 = gelu_erf ⊙ rhs,
// 4 = gelu_tanh ⊙ rhs). b0 = lhs, b1 = rhs, b2 = out.
static inline void run_elementwise(device const uint* b0, device const uint* b1,
                                   device uint* b2, constant SharedOpParams& params,
                                   uint index, uint operation) {
    uint count = params.p1;
    if (index >= count) {
        return;
    }
    float lhs = as_type<float>(b0[index]);
    float rhs = as_type<float>(b1[index]);
    if (operation == 2u) {
        lhs = lhs / (1.0 + exp(-lhs)) * rhs;
    } else if (operation == 3u) {
        lhs = gelu_erf(lhs) * rhs;
    } else if (operation == 4u) {
        float inner = 0.7978845608 * (lhs + 0.044715 * lhs * lhs * lhs);
        lhs = (0.5 * lhs * (1.0 + tanh(inner))) * rhs;
    } else {
        lhs += rhs;
    }
    b2[index] = as_type<uint>(lhs);
}

// op 3: rotary embedding. p1 = sequence, p2 = offset, p3 = query_heads,
// p4 = kv_heads, p5 = head_dim, p7 = rotary_dim. b0 = query, b1 = key,
// b2 = q-out, b3 = k-out, b4 = the per-index frequency table.
static inline void run_rotary(device const uint* b0, device const uint* b1,
                              device uint* b2, device uint* b3,
                              device const uint* b4,
                              constant SharedOpParams& params, uint index) {
    uint sequence = params.p1;
    uint offset = params.p2;
    uint query_heads = params.p3;
    uint kv_heads = params.p4;
    uint head_dim = params.p5;
    uint rotary_dim = params.p7;
    uint query_count = sequence * query_heads * head_dim;
    uint key_count = sequence * kv_heads * head_dim;
    uint max_count = query_count + key_count;
    if (index >= max_count) {
        return;
    }
    bool is_query = index < query_count;
    uint heads = is_query ? query_heads : kv_heads;
    uint local_index = is_query ? index : index - query_count;
    uint dimension = local_index % head_dim;
    uint half_dim = rotary_dim / 2u;
    if (dimension >= half_dim) {
        if (dimension >= rotary_dim) {
            if (is_query) {
                b2[index] = b0[index];
            } else {
                b3[local_index] = b1[local_index];
            }
        }
        return;
    }
    uint pair_dimension = dimension;
    uint sequence_index = local_index / (heads * head_dim);
    uint row_start = local_index - dimension;
    uint first_index = row_start + pair_dimension;
    uint second_index = row_start + pair_dimension + half_dim;
    float first = is_query ? as_type<float>(b0[first_index])
                           : as_type<float>(b1[first_index]);
    float second = is_query ? as_type<float>(b0[second_index])
                            : as_type<float>(b1[second_index]);
    // The host resolves the per-index frequency table (base theta + any
    // rope scaling) and binds it through b4 — one implementation of the
    // scaling math serves both backends. Table length = rotary_dim / 2.
    float frequency = as_type<float>(b4[pair_dimension]);
    float angle = float(offset + sequence_index) * frequency;
    float cosine = cos(angle);
    float sine = sin(angle);
    float first_rotated = first * cosine - second * sine;
    float second_rotated = second * cosine + first * sine;
    uint output_first = first_index;
    uint output_second = second_index;
    if (is_query) {
        b2[output_first] = as_type<uint>(first_rotated);
        b2[output_second] = as_type<uint>(second_rotated);
    } else {
        b3[output_first] = as_type<uint>(first_rotated);
        b3[output_second] = as_type<uint>(second_rotated);
    }
}

// op 8: embedding gather. p1 = hidden, p2 = token_count, p3 = the table
// format (0 = f32), p4 = the gemma-style sqrt(hidden) scale flag.
// b0 carries the token ids (as raw u32 words), b1 is the embedding table,
// b2 receives the gathered rows — one thread per output element.
static inline void run_embedding_gather(device const uint* b0,
                                        device const uint* b1, device uint* b2,
                                        constant SharedOpParams& params,
                                        uint index) {
    uint hidden = params.p1;
    uint token_count = params.p2;
    uint row = index / hidden;
    uint col = index % hidden;
    if (row >= token_count) {
        return;
    }
    uint token = b0[row];
    float value = load_weight(b1, token * hidden + col, params.p3);
    if (params.p4 == 1u) {
        value *= sqrt(float(hidden));
    }
    b2[index] = as_type<uint>(value);
}

// op 9: broadcast bias add over a matmul output. p1 = total elements,
// p2 = the bias period, p3 = the bias format (0 = f32). b0 carries the
// projection output, b1 the bias vector. Result lands in b2.
static inline void run_bias_add(device const uint* b0, device const uint* b1,
                                device uint* b2, constant SharedOpParams& params,
                                uint index) {
    uint total = params.p1;
    uint period = params.p2;
    if (index >= total) {
        return;
    }
    float value = as_type<float>(b0[index]);
    value += load_weight(b1, index % period, params.p3);
    b2[index] = as_type<uint>(value);
}

static inline float gelu_tanh(float value) {
    float inner = 0.7978845608 * (value + 0.044715 * value * value * value);
    return 0.5 * value * (1.0 + tanh(inner));
}

// op 10: unary activation. p1 = count, p2 = sub-op, p3 = f32 param bits
// (leaky_relu alpha; ignored otherwise). b0 = in, b2 = out.
static inline void run_activation(device const uint* b0, device uint* b2,
                                  constant SharedOpParams& params, uint index) {
    uint count = params.p1;
    if (index >= count) {
        return;
    }
    float value = as_type<float>(b0[index]);
    uint sub = params.p2;
    if (sub == 0u) {
        value = fmax(value, 0.0);
    } else if (sub == 1u) {
        float alpha = as_type<float>(params.p3);
        value = value >= 0.0 ? value : value * alpha;
    } else if (sub == 2u) {
        value = tanh(value);
    } else if (sub == 3u) {
        value = 1.0 / (1.0 + exp(-value));
    } else if (sub == 4u) {
        value = value / (1.0 + exp(-value));
    } else if (sub == 5u) {
        value = gelu_tanh(value);
    } else if (sub == 6u) {
        value = gelu_erf(value);
    } else if (sub == 7u) {
        value = value > 20.0 ? value : log(1.0 + exp(value));
    }
    b2[index] = as_type<uint>(value);
}

// op 11: binary elementwise with rhs broadcast. p1 = count, p2 = period,
// p3 = sub-op. b0 = lhs, b1 = rhs, b2 = out.
static inline void run_binary(device const uint* b0, device const uint* b1,
                              device uint* b2, constant SharedOpParams& params,
                              uint index) {
    uint count = params.p1;
    uint period = params.p2;
    if (index >= count) {
        return;
    }
    float lhs = as_type<float>(b0[index]);
    float rhs = as_type<float>(b1[index % period]);
    uint sub = params.p3;
    float result;
    if (sub == 0u) {
        result = lhs + rhs;
    } else if (sub == 1u) {
        result = lhs - rhs;
    } else if (sub == 2u) {
        result = lhs * rhs;
    } else if (sub == 3u) {
        result = lhs / rhs;
    } else if (sub == 4u) {
        result = fmax(lhs, rhs);
    } else {
        result = fmin(lhs, rhs);
    }
    b2[index] = as_type<uint>(result);
}

// op 12: rms_norm with gemma-style (1 + weight) offset. p1 = rows,
// p2 = width, p3 = f32 eps bits, p4 = weight format (0 = f32). b0 = x,
// b1 = weight, b2 = out. One thread per element.
static inline void run_rms_norm_offset(device const uint* b0,
                                       device const uint* b1, device uint* b2,
                                       constant SharedOpParams& params,
                                       uint index) {
    uint rows = params.p1;
    uint width = params.p2;
    uint total = rows * width;
    if (index >= total) {
        return;
    }
    uint row = index / width;
    uint start = row * width;
    float sum = 0.0;
    for (uint i = 0u; i < width; ++i) {
        float value = as_type<float>(b0[start + i]);
        sum += value * value;
    }
    float inverse = rsqrt(sum / float(width) + as_type<float>(params.p3));
    uint channel = index - start;
    float value = as_type<float>(b0[index]);
    float weight = load_weight(b1, channel, params.p4);
    b2[index] = as_type<uint>(value * inverse * (1.0 + weight));
}

// op 13: group_norm over each row's `width` channels split into `p5` groups.
// p1 = rows, p2 = width, p3 = f32 eps bits, p4 = format (0 = f32),
// p5 = groups. b0 = x, b1 = weight, b4 = bias (bind zeros if unused),
// b2 = out. One thread per element.
static inline void run_group_norm(device const uint* b0, device const uint* b1,
                                  device const uint* b4, device uint* b2,
                                  constant SharedOpParams& params, uint index) {
    uint rows = params.p1;
    uint width = params.p2;
    uint groups = params.p5;
    uint total = rows * width;
    if (index >= total) {
        return;
    }
    uint row = index / width;
    uint row_start = row * width;
    uint channel = index - row_start;
    uint group_size = width / groups;
    uint group = channel / group_size;
    uint group_start = row_start + group * group_size;
    float mean = 0.0;
    for (uint i = 0u; i < group_size; ++i) {
        mean += as_type<float>(b0[group_start + i]);
    }
    mean /= float(group_size);
    float variance = 0.0;
    for (uint i = 0u; i < group_size; ++i) {
        float delta = as_type<float>(b0[group_start + i]) - mean;
        variance += delta * delta;
    }
    float inverse = rsqrt(variance / float(group_size) +
                          as_type<float>(params.p3));
    float normalized = (as_type<float>(b0[index]) - mean) * inverse;
    b2[index] = as_type<uint>(normalized * load_weight(b1, channel, params.p4) +
                              load_bias(b4, channel, params.p4));
}

// op 14: per-head L2 norm. p1 = heads, p2 = head_dim. b0 = x, b2 = out.
static inline void run_l2_norm(device const uint* b0, device uint* b2,
                               constant SharedOpParams& params, uint index) {
    uint heads = params.p1;
    uint head_dim = params.p2;
    uint total = heads * head_dim;
    if (index >= total) {
        return;
    }
    uint head = index / head_dim;
    uint head_start = head * head_dim;
    float sum = 0.0;
    for (uint i = 0u; i < head_dim; ++i) {
        float value = as_type<float>(b0[head_start + i]);
        sum += value * value;
    }
    float inverse = rsqrt(sum + 1e-6);
    b2[index] = as_type<uint>(as_type<float>(b0[index]) * inverse);
}

// op 15: row-wise softmax. p1 = rows, p2 = width. b0 = x, b2 = out.
static inline void run_softmax(device const uint* b0, device uint* b2,
                               constant SharedOpParams& params, uint index) {
    uint rows = params.p1;
    uint width = params.p2;
    uint total = rows * width;
    if (index >= total) {
        return;
    }
    uint row = index / width;
    uint row_start = row * width;
    float max_value = -3.402823466e+38;
    for (uint i = 0u; i < width; ++i) {
        max_value = fmax(max_value, as_type<float>(b0[row_start + i]));
    }
    float denominator = 0.0;
    for (uint i = 0u; i < width; ++i) {
        denominator += exp(as_type<float>(b0[row_start + i]) - max_value);
    }
    float value = as_type<float>(b0[index]);
    b2[index] = as_type<uint>(exp(value - max_value) / denominator);
}

// op 16: one causal depthwise-conv1d step. p1 = channels, p2 = kernel.
// b0 = input, b1 = weight [channels*kernel], b2 = output, b3 = state
// [channels*(kernel-1)] shifted in place. One thread per channel.
static inline void run_conv1d_step(device const uint* b0, device const uint* b1,
                                   device uint* b2, device uint* b3,
                                   constant SharedOpParams& params, uint index) {
    uint channels = params.p1;
    uint kernel = params.p2;
    if (index >= channels) {
        return;
    }
    uint history = kernel - 1u;
    uint weight_base = index * kernel;
    float value = as_type<float>(b1[weight_base + history]) *
                  as_type<float>(b0[index]);
    for (uint i = 0u; i < history; ++i) {
        value += as_type<float>(b1[weight_base + i]) *
                 as_type<float>(b3[index * history + i]);
    }
    b2[index] = as_type<uint>(value);
    if (history > 0u) {
        for (uint i = 0u; i + 1u < history; ++i) {
            b3[index * history + i] = b3[index * history + i + 1u];
        }
        b3[index * history + history - 1u] = b0[index];
    }
}

// op 17: one gated-delta-rule (linear attention) step. One thread per value
// head (p2). p1 = num_k_heads, p2 = num_v_heads, p3 = head_k_dim,
// p4 = head_v_dim. Buffers: b0 = query, b1 = key, b2 = output, b3 = state
// (read+write), b4 = packed [value | gate | beta] (value first, then
// num_v_heads gate scalars, then num_v_heads beta scalars).
static inline void run_gated_delta_step(device const uint* b0,
                                        device const uint* b1, device uint* b2,
                                        device uint* b3, device const uint* b4,
                                        constant SharedOpParams& params,
                                        uint index) {
    uint num_k_heads = params.p1;
    uint num_v_heads = params.p2;
    uint head_k_dim = params.p3;
    uint head_v_dim = params.p4;
    if (index >= num_v_heads) {
        return;
    }
    uint v_head = index;
    uint group = num_v_heads / max(num_k_heads, 1u);
    uint k_head = v_head / max(group, 1u);
    uint k_base = min(k_head, max(num_k_heads, 1u) - 1u) * head_k_dim;
    uint v_base = v_head * head_v_dim;
    uint state_base = v_head * head_k_dim * head_v_dim;
    uint value_size = num_v_heads * head_v_dim;
    float decay = exp(as_type<float>(b4[value_size + v_head]));
    float beta = as_type<float>(b4[value_size + num_v_heads + v_head]);

    float b = 0.0;
    for (uint k = 0u; k < head_k_dim; ++k) {
        b += as_type<float>(b1[k_base + k]) * as_type<float>(b0[k_base + k]);
    }
    for (uint v_index = 0u; v_index < head_v_dim; ++v_index) {
        float value = as_type<float>(b4[v_base + v_index]);
        float a = 0.0;
        float c = 0.0;
        for (uint k = 0u; k < head_k_dim; ++k) {
            uint addr = state_base + k * head_v_dim + v_index;
            float s0 = as_type<float>(b3[addr]);
            float sd = s0 * decay;
            float kk = as_type<float>(b1[k_base + k]);
            float qq = as_type<float>(b0[k_base + k]);
            a += sd * kk;
            c += sd * qq;
            b3[addr] = as_type<uint>(sd);
        }
        float delta = (value - a) * beta;
        b2[v_base + v_index] = as_type<uint>(c + delta * b);
        for (uint k = 0u; k < head_k_dim; ++k) {
            uint addr = state_base + k * head_v_dim + v_index;
            float sd = as_type<float>(b3[addr]);
            float kk = as_type<float>(b1[k_base + k]);
            b3[addr] = as_type<uint>(sd + kk * delta);
        }
    }
}

// op 18: reduction over one axis of a row-major [rows, width] f32 buffer.
// p1 = rows, p2 = width, p3 = sub-op (0 sum, 1 mean, 2 max, 3 argmax),
// p4 = axis (0 = over width, one output per row; 1 = over rows, one output
// per column). b0 = x, b2 = out. One thread per output element.
static inline void run_reduce(device const uint* b0, device uint* b2,
                              constant SharedOpParams& params, uint index) {
    uint rows = params.p1;
    uint width = params.p2;
    uint sub = params.p3;
    uint axis = params.p4;
    uint count = (axis == 0u) ? rows : width;
    if (index >= count) {
        return;
    }
    uint inner = (axis == 0u) ? width : rows;
    uint stride = (axis == 0u) ? 1u : width;
    uint base = (axis == 0u) ? index * width : index;
    float acc = 0.0;
    float best = as_type<float>(0xFF800000u); // -inf
    uint best_index = 0u;
    bool saw_nan = false;
    for (uint i = 0u; i < inner; ++i) {
        float value = as_type<float>(b0[base + i * stride]);
        if (isnan(value)) {
            // NaN dominates max/argmax and propagates through sum/mean.
            saw_nan = true;
            best_index = i;
            break;
        }
        acc += value;
        if (value > best) {
            best = value;
            best_index = i;
        } else if (sub == 3u && value == best) {
            // argmax keeps the later index on ties, matching the native scan.
            best_index = i;
        }
    }
    float result;
    if (sub == 0u) {
        result = acc;
    } else if (sub == 1u) {
        result = acc / float(inner);
    } else if (sub == 2u) {
        result = saw_nan ? as_type<float>(0x7FC00000u) : best;
    } else {
        result = float(best_index);
    }
    b2[index] = as_type<uint>(result);
}

kernel void shared_op(device const uint* b0 [[buffer(0)]],
                      device const uint* b1 [[buffer(1)]],
                      device uint* b2 [[buffer(2)]],
                      device uint* b3 [[buffer(3)]],
                      device const uint* b4 [[buffer(4)]],
                      constant SharedOpParams& params [[buffer(5)]],
                      uint gid [[thread_position_in_grid]]) {
    if (params.op == 0u) {
        run_rms_norm(b0, b1, b2, params, gid);
    } else if (params.op == 7u) {
        run_layer_norm(b0, b1, b4, b2, params, gid);
    } else if (params.op == 1u) {
        run_elementwise(b0, b1, b2, params, gid, 1u);
    } else if (params.op == 2u) {
        run_elementwise(b0, b1, b2, params, gid, 2u);
    } else if (params.op == 3u) {
        run_rotary(b0, b1, b2, b3, b4, params, gid);
    } else if (params.op == 4u) {
        // attention stays on the Vulkan side for this segment (op 4, 19 and
        // the 20..22 family) — no writes, the .comp's fall-through.
    } else if (params.op == 5u) {
        run_elementwise(b0, b1, b2, params, gid, 3u);
    } else if (params.op == 6u) {
        run_elementwise(b0, b1, b2, params, gid, 4u);
    } else if (params.op == 8u) {
        run_embedding_gather(b0, b1, b2, params, gid);
    } else if (params.op == 9u) {
        run_bias_add(b0, b1, b2, params, gid);
    } else if (params.op == 10u) {
        run_activation(b0, b2, params, gid);
    } else if (params.op == 11u) {
        run_binary(b0, b1, b2, params, gid);
    } else if (params.op == 12u) {
        run_rms_norm_offset(b0, b1, b2, params, gid);
    } else if (params.op == 13u) {
        run_group_norm(b0, b1, b4, b2, params, gid);
    } else if (params.op == 14u) {
        run_l2_norm(b0, b2, params, gid);
    } else if (params.op == 15u) {
        run_softmax(b0, b2, params, gid);
    } else if (params.op == 16u) {
        run_conv1d_step(b0, b1, b2, b3, params, gid);
    } else if (params.op == 17u) {
        run_gated_delta_step(b0, b1, b2, b3, b4, params, gid);
    } else if (params.op == 18u) {
        run_reduce(b0, b2, params, gid);
    }
}
