// ── shared_op (from shared_ops.comp) ──
// The shared-ops catalog port (2.1.0 Wave 2 ⑥ — the Metal segment 3, the
// attention/KV family completed in segment 4): the 5-storage-buffer /
// 8-push-constant dispatch translated 1:1 from the GLSL. One public kernel
// entry covers the op codes the engine dispatches through the shared
// pipeline; every op branch keeps the .comp's per-invocation bounds guard
// and its per-thread reduction loops (the .comp has no barriers — each
// invocation recomputes its row/group/head reduction redundantly, so the
// MSL mirrors that and no threadgroup or simd op appears here).
//
// Op 19 (dense attention) is not part of the shared catalog at all — the
// .comp's main() has no arm for it either — so it falls through with no
// writes, exactly like the .comp's main(). Ops 4 (KV attention) and the
// device-KV / pool family (20..22) dispatch here since segment 4.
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
    // `kernel` is an MSL keyword (the kernel qualifier) — the .comp's
    // identifier renames to kernel_size here.
    uint kernel_size = params.p2;
    if (index >= channels) {
        return;
    }
    uint history = kernel_size - 1u;
    uint weight_base = index * kernel_size;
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

// op 4: GQA attention over the f32 device-resident KV cache. One thread per
// (sequence position × query head). p1 = sequence, p2 = offset, p3 =
// cache_len, p4 = query_heads, p5 = kv_heads, p6 = head_dim, p7 = window
// (0 = the whole cache). b0 = query, b1 = keys, b4 = values, b3 = output.
static inline float attention_score(device const uint* b0, device const uint* b1,
                                    uint query_start, uint key_start,
                                    uint head_dim) {
    float sum = 0.0;
    for (uint dim = 0u; dim < head_dim; ++dim) {
        sum += as_type<float>(b0[query_start + dim]) *
               as_type<float>(b1[key_start + dim]);
    }
    return sum * rsqrt(float(head_dim));
}

static inline void run_attention(device const uint* b0, device const uint* b1,
                                 device uint* b3, device const uint* b4,
                                 constant SharedOpParams& params, uint index) {
    uint sequence = params.p1;
    uint offset = params.p2;
    uint cache_len = params.p3;
    uint query_heads = params.p4;
    uint kv_heads = params.p5;
    uint head_dim = params.p6;
    uint window = params.p7;
    uint query_count = sequence * query_heads;
    if (index >= query_count) {
        return;
    }
    uint sequence_index = index / query_heads;
    uint query_head = index % query_heads;
    uint absolute_position = offset + sequence_index;
    uint end = absolute_position + 1u;
    if (end > cache_len) {
        return;
    }
    uint start = window == 0u || end <= window ? 0u : end - window;
    uint kv_head = query_head / (query_heads / kv_heads);
    uint query_start = index * head_dim;
    if (head_dim <= 256u) {
        // Single-pass online attention: the head_dim-wide output accumulator
        // lives in private memory (a 1 KB working set per thread, L1-hot),
        // each position's QK dot runs ONCE, and the softmax statistics
        // rescale the accumulator in the same step — the old structure
        // recomputed the dot for every output dim (head_dim-fold redundant).
        float acc[256];
        float max_score = -3.402823466e+38;
        float denominator = 0.0;
        for (uint dim = 0u; dim < head_dim; ++dim) {
            acc[dim] = 0.0;
        }
        for (uint position = start; position < end; ++position) {
            uint key_start = (position * kv_heads + kv_head) * head_dim;
            float score = attention_score(b0, b1, query_start, key_start, head_dim);
            float new_max = fmax(max_score, score);
            float rescale = exp(max_score - new_max);
            float weight = exp(score - new_max);
            denominator = denominator * rescale + weight;
            max_score = new_max;
            uint value_start = (position * kv_heads + kv_head) * head_dim;
            for (uint dim = 0u; dim < head_dim; ++dim) {
                acc[dim] = acc[dim] * rescale +
                           weight * as_type<float>(b4[value_start + dim]);
            }
        }
        for (uint dim = 0u; dim < head_dim; ++dim) {
            b3[query_start + dim] = as_type<uint>(acc[dim] / denominator);
        }
        return;
    }
    // head_dim beyond the accumulator bound: the legacy two-pass path
    // (correct at any width, head_dim-fold more dot work).
    float max_score = -3.402823466e+38;
    float denominator = 0.0;
    for (uint position = start; position < end; ++position) {
        uint key_start = (position * kv_heads + kv_head) * head_dim;
        float score = attention_score(b0, b1, query_start, key_start, head_dim);
        float new_max = fmax(max_score, score);
        denominator = denominator * exp(max_score - new_max) + exp(score - new_max);
        max_score = new_max;
    }
    for (uint dim = 0u; dim < head_dim; ++dim) {
        float result = 0.0;
        for (uint position = start; position < end; ++position) {
            uint key_start = (position * kv_heads + kv_head) * head_dim;
            uint value_start = (position * kv_heads + kv_head) * head_dim;
            float probability =
                exp(attention_score(b0, b1, query_start, key_start, head_dim) - max_score) /
                denominator;
            result += probability * as_type<float>(b4[value_start + dim]);
        }
        b3[query_start + dim] = as_type<uint>(result);
    }
}

// ── Device KV Q8 (ops 20/21) ────────────────────────────────────────────────
// The device-resident KV cache stores symmetric int8 codes with one f32 scale
// per (position, kv_head). Codes live in per-direction buffers laid out
// `[position * kv_heads * head_dim + head * head_dim + dim]` in bytes; the
// scales share one interleaved buffer —
// `scale[position * 2 * kv_heads + kv_head]` for keys and
// `scale[position * 2 * kv_heads + kv_heads + kv_head]` for values — so
// appending never moves an existing row and both arrays index from their
// binding bases with no extra push constants.

static inline int load_q8_code_b1(device const uint* b1, uint byte_index) {
    uint byte_value = (b1[byte_index >> 2u] >> ((byte_index & 3u) * 8u)) & 0xffu;
    return byte_value < 128u ? int(byte_value) : int(byte_value) - 256;
}

static inline int load_q8_code_b4(device const uint* b4, uint byte_index) {
    uint byte_value = (b4[byte_index >> 2u] >> ((byte_index & 3u) * 8u)) & 0xffu;
    return byte_value < 128u ? int(byte_value) : int(byte_value) - 256;
}

// op 20: GQA attention over the Q8 device-resident KV cache — op 4's online
// pipeline with the f32 K/V reads replaced by int8 code loads scaled outside
// the dot products, the same single-pass accumulator restructure (each QK
// dot runs once; the old value pass recomputed it per output dim). One
// thread per (sequence position × query head). b0 = query, b1 = key codes,
// b2 = the interleaved scales, b4 = value codes, b3 = output.
static inline void run_attention_q8(device const uint* b0, device const uint* b1,
                                    device const uint* b2, device uint* b3,
                                    device const uint* b4,
                                    constant SharedOpParams& params, uint index) {
    uint sequence = params.p1;
    uint offset = params.p2;
    uint cache_len = params.p3;
    uint query_heads = params.p4;
    uint kv_heads = params.p5;
    uint head_dim = params.p6;
    uint window = params.p7;
    uint query_count = sequence * query_heads;
    if (index >= query_count) {
        return;
    }
    uint sequence_index = index / query_heads;
    uint query_head = index % query_heads;
    uint absolute_position = offset + sequence_index;
    uint end = absolute_position + 1u;
    if (end > cache_len) {
        return;
    }
    uint start = window == 0u || end <= window ? 0u : end - window;
    uint kv_head = query_head / (query_heads / kv_heads);
    uint query_start = index * head_dim;
    if (head_dim <= 256u) {
        float acc[256];
        float max_score = -3.402823466e+38;
        float denominator = 0.0;
        for (uint dim = 0u; dim < head_dim; ++dim) {
            acc[dim] = 0.0;
        }
        for (uint position = start; position < end; ++position) {
            uint code_start = (position * kv_heads + kv_head) * head_dim;
            uint scale_base = position * 2u * kv_heads;
            float key_scale = as_type<float>(b2[scale_base + kv_head]);
            float sum = 0.0;
            for (uint dim = 0u; dim < head_dim; ++dim) {
                sum += float(load_q8_code_b1(b1, code_start + dim)) *
                       as_type<float>(b0[query_start + dim]);
            }
            float score = sum * key_scale * rsqrt(float(head_dim));
            float new_max = fmax(max_score, score);
            float rescale = exp(max_score - new_max);
            float weight = exp(score - new_max);
            denominator = denominator * rescale + weight;
            max_score = new_max;
            float value_scale =
                as_type<float>(b2[scale_base + kv_heads + kv_head]);
            for (uint dim = 0u; dim < head_dim; ++dim) {
                acc[dim] = acc[dim] * rescale +
                           weight * float(load_q8_code_b4(b4, code_start + dim)) *
                               value_scale;
            }
        }
        for (uint dim = 0u; dim < head_dim; ++dim) {
            b3[query_start + dim] = as_type<uint>(acc[dim] / denominator);
        }
        return;
    }
    // head_dim beyond the accumulator bound: the legacy two-pass path.
    float max_score = -3.402823466e+38;
    float denominator = 0.0;
    for (uint position = start; position < end; ++position) {
        uint code_start = (position * kv_heads + kv_head) * head_dim;
        uint scale_base = position * 2u * kv_heads;
        float key_scale = as_type<float>(b2[scale_base + kv_head]);
        float sum = 0.0;
        for (uint dim = 0u; dim < head_dim; ++dim) {
            sum += float(load_q8_code_b1(b1, code_start + dim)) *
                   as_type<float>(b0[query_start + dim]);
        }
        float score = sum * key_scale * rsqrt(float(head_dim));
        float new_max = fmax(max_score, score);
        denominator = denominator * exp(max_score - new_max) + exp(score - new_max);
        max_score = new_max;
    }
    for (uint dim = 0u; dim < head_dim; ++dim) {
        float result = 0.0;
        for (uint position = start; position < end; ++position) {
            uint code_start = (position * kv_heads + kv_head) * head_dim;
            uint scale_base = position * 2u * kv_heads;
            float key_scale = as_type<float>(b2[scale_base + kv_head]);
            float value_scale =
                as_type<float>(b2[scale_base + kv_heads + kv_head]);
            float sum = 0.0;
            for (uint d = 0u; d < head_dim; ++d) {
                sum += float(load_q8_code_b1(b1, code_start + d)) *
                       as_type<float>(b0[query_start + d]);
            }
            float score = sum * key_scale * rsqrt(float(head_dim));
            float probability = exp(score - max_score) / denominator;
            result += probability * float(load_q8_code_b4(b4, code_start + dim)) *
                      value_scale;
        }
        b3[query_start + dim] = as_type<uint>(result);
    }
}

// op 21: quantize-append. Reads `rows` fresh f32 K/V rows from b0, quantizes
// per (row, kv_head) — symmetric int8, scale = max|value| / 127, zero rows
// use scale 1.0 — and writes the codes to b2 and the scales to b3; the batch
// path copies both into the layer's persistent buffers. The keys and values
// dispatches share ONE scale transient and write DISJOINT words of it —
// `scale[row * 2 * kv_heads + direction * kv_heads + head]` — so one transfer
// lands the whole interleaved block. One thread per (row, kv_head); head_dim
// must be a multiple of 4 (each code run writes whole words). p1 = rows,
// p2 = kv_heads, p3 = head_dim, p4 = direction (0 = keys, 1 = values).
static inline void run_quantize_append(device const uint* b0, device uint* b2,
                                       device uint* b3,
                                       constant SharedOpParams& params,
                                       uint index) {
    uint rows = params.p1;
    uint kv_heads = params.p2;
    uint head_dim = params.p3;
    uint direction = params.p4;
    if (index >= rows * kv_heads) {
        return;
    }
    uint row = index / kv_heads;
    uint head = index % kv_heads;
    uint input_start = (row * kv_heads + head) * head_dim;
    float max_abs = 0.0;
    for (uint dim = 0u; dim < head_dim; ++dim) {
        max_abs = fmax(max_abs, fabs(as_type<float>(b0[input_start + dim])));
    }
    float scale = max_abs > 0.0 ? max_abs / 127.0 : 1.0;
    uint code_word_start = input_start >> 2u;
    for (uint word = 0u; word < head_dim >> 2u; ++word) {
        uint packed = 0u;
        for (uint lane = 0u; lane < 4u; ++lane) {
            float value =
                as_type<float>(b0[input_start + word * 4u + lane]);
            int code = int(round(clamp(value / scale, -127.0, 127.0)));
            packed |= uint(code & 0xff) << (lane * 8u);
        }
        b2[code_word_start + word] = packed;
    }
    b3[row * 2u * kv_heads + direction * kv_heads + head] =
        as_type<uint>(scale);
}

// op 22: pool.last — the sequence last-position gather. b0 carries the
// row-major [rows, width] buffer; p1 = rows, p2 = width. b2 receives the
// FINAL row (width floats) — one thread per output element. The pooling
// op behind the embedding/rerank tails.
static inline void run_pool_last(device const uint* b0, device uint* b2,
                                 constant SharedOpParams& params, uint index) {
    uint rows = params.p1;
    uint width = params.p2;
    if (index >= width || rows == 0u) {
        return;
    }
    b2[index] = b0[(rows - 1u) * width + index];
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
        run_attention(b0, b1, b3, b4, params, gid);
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
    } else if (params.op == 20u) {
        run_attention_q8(b0, b1, b2, b3, b4, params, gid);
    } else if (params.op == 21u) {
        run_quantize_append(b0, b2, b3, params, gid);
    } else if (params.op == 22u) {
        run_pool_last(b0, b2, params, gid);
    }
}
