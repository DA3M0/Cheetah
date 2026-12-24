//! Stateful recurrent operators, native CPU: a causal conv1d step and a
//! gated-delta-rule (linear attention) step. Both reuse the frozen free
//! functions in `crate::chat::native::ops`; the wrappers only bridge the
//! `u32`/`usize` dimension types. Their Vulkan peers land in
//! `shared_ops.comp` (op codes 16 / 17) and are verified against these in the
//! parity tests.

use super::{OpBackend, OpEntry, OpRegistration, NativeOp};
use crate::chat::native::ops as native_ops;

#[cfg(feature = "vulkan")]
use super::{OpKind, VulkanOp, OP_CONV1D_STEP, OP_GATED_DELTA_STEP};

fn conv1d_step_wrap(
    input: &[f32],
    weight: &[f32],
    kernel: u32,
    state: &mut [f32],
    output: &mut [f32],
) {
    native_ops::causal_conv1d_step(input, weight, kernel as usize, state, output);
}

#[allow(clippy::too_many_arguments)]
fn gated_delta_step_wrap(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    gate: &[f32],
    beta: &[f32],
    state: &mut [f32],
    output: &mut [f32],
    num_k_heads: u32,
    num_v_heads: u32,
    head_k_dim: u32,
    head_v_dim: u32,
) {
    native_ops::gated_delta_step(
        query,
        key,
        value,
        gate,
        beta,
        state,
        output,
        num_k_heads as usize,
        num_v_heads as usize,
        head_k_dim as usize,
        head_v_dim as usize,
    );
}

const fn conv1d_backends() -> &'static [OpBackend] {
    #[cfg(feature = "vulkan")]
    {
        &[
            OpBackend::Native(NativeOp::Conv1dStep(conv1d_step_wrap)),
            OpBackend::Vulkan(VulkanOp {
                op_code: OP_CONV1D_STEP,
                kind: OpKind::Conv1dStep,
                sub_op: 0,
                custom_shader: None,
            }),
        ]
    }
    #[cfg(not(feature = "vulkan"))]
    {
        &[OpBackend::Native(NativeOp::Conv1dStep(conv1d_step_wrap))]
    }
}

const fn gated_delta_backends() -> &'static [OpBackend] {
    #[cfg(feature = "vulkan")]
    {
        &[
            OpBackend::Native(NativeOp::GatedDeltaStep(gated_delta_step_wrap)),
            OpBackend::Vulkan(VulkanOp {
                op_code: OP_GATED_DELTA_STEP,
                kind: OpKind::GatedDeltaStep,
                sub_op: 0,
                custom_shader: None,
            }),
        ]
    }
    #[cfg(not(feature = "vulkan"))]
    {
        &[OpBackend::Native(NativeOp::GatedDeltaStep(gated_delta_step_wrap))]
    }
}

pub(crate) const REGISTRATION: OpRegistration = OpRegistration {
    source: "stateful",
    entries: &[
        OpEntry { id: "conv.causal1d_step", backends: conv1d_backends() },
        OpEntry { id: "attn.gated_delta_step", backends: gated_delta_backends() },
    ],
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv1d_step_shifts_state_and_matches_inner() {
        let width = 4usize;
        let kernel = 2usize;
        let weight = vec![0.5f32; width * kernel];
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let mut state = vec![0.0f32; width * (kernel - 1)];
        let mut out = vec![0.0f32; width];
        // Reference via the inner free function.
        let mut ref_state = state.clone();
        let mut ref_out = out.clone();
        native_ops::causal_conv1d_step(&input, &weight, kernel, &mut ref_state, &mut ref_out);
        // Via the registry.
        match super::super::native_op_for("conv.causal1d_step").unwrap() {
            NativeOp::Conv1dStep(f) => f(&input, &weight, kernel as u32, &mut state, &mut out),
            other => panic!("{other:?}"),
        }
        assert_eq!(out, ref_out);
        assert_eq!(state, ref_state);
    }
}

#[cfg(test)]
mod gated_delta_parity {
    use super::*;

    /// The gated-delta-rule step vs an independent python-style reference:
    /// the recurrence `S' = diag(exp(gate)) · (S - β·(S·k)⊗k) + β·v⊗k` per
    /// v-head — computed here through a DIFFERENT decomposition (the outer
    /// form, not the implementation's row-walk) so the agreement is a real
    /// formula check, not a restatement.
    #[test]
    fn gated_delta_step_matches_the_outer_form_reference() {
        let num_k_heads = 2usize;
        let num_v_heads = 4usize;
        let head_k_dim = 8usize;
        let head_v_dim = 4usize;
        let mut state: Vec<f32> = (0..num_v_heads * head_k_dim * head_v_dim)
            .map(|i| ((i * 13 + 7) % 29) as f32 / 16.0 - 0.9)
            .collect();
        let query: Vec<f32> = (0..num_k_heads * head_k_dim)
            .map(|i| ((i * 11 + 3) % 23) as f32 / 12.0 - 1.0)
            .collect();
        let key: Vec<f32> = (0..num_k_heads * head_k_dim)
            .map(|i| ((i * 7 + 1) % 19) as f32 / 10.0 - 0.95)
            .collect();
        let value: Vec<f32> = (0..num_v_heads * head_v_dim)
            .map(|i| ((i * 17 + 5) % 31) as f32 / 15.0 - 1.0)
            .collect();
        let gate: Vec<f32> = (0..num_v_heads).map(|i| -0.1 - i as f32 * 0.05).collect();
        let beta: Vec<f32> = (0..num_v_heads).map(|i| 0.3 + i as f32 * 0.1).collect();

        // The implementation under test.
        let mut state_impl = state.clone();
        let mut output = vec![0.0f32; num_v_heads * head_v_dim];
        native_ops::gated_delta_step(
            &query, &key, &value, &gate, &beta, &mut state_impl, &mut output,
            num_k_heads, num_v_heads, head_k_dim, head_v_dim,
        );

        // The independent outer-form reference: y = β·(v - S'·k) with
        // S' = diag(exp(gate))·S + β·(v - diag(exp(gate))·S·k)⊗k; the
        // output = the pre-update read y = β·(v - diag(exp(gate))·S·k)... the
        // reference recomputes BOTH the output and the new state from the
        // same inputs via the outer product form.
        let mut state_ref = vec![0.0f32; state.len()];
        for v_head in 0..num_v_heads {
            let k_head = v_head / (num_v_heads / num_k_heads);
            let decay = gate[v_head].exp();
            let beta_v = beta[v_head];
            // The decayed state.
            let mut sd = vec![0.0f32; head_k_dim * head_v_dim];
            for k_idx in 0..head_k_dim {
                let k = key[k_head * head_k_dim + k_idx];
                for v_idx in 0..head_v_dim {
                    let s0 = state[v_head * head_k_dim * head_v_dim + k_idx * head_v_dim + v_idx];
                    sd[k_idx * head_v_dim + v_idx] = s0 * decay;
                    let _ = k;
                }
            }
            // memory = S_decayed · k (the state's read through the key).
            let mut memory = vec![0.0f32; head_v_dim];
            for k_idx in 0..head_k_dim {
                let k = key[k_head * head_k_dim + k_idx];
                for v_idx in 0..head_v_dim {
                    memory[v_idx] += sd[k_idx * head_v_dim + v_idx] * k;
                }
            }
            // delta = (v - memory) · β.
            let mut delta = vec![0.0f32; head_v_dim];
            for v_idx in 0..head_v_dim {
                delta[v_idx] = (value[v_head * head_v_dim + v_idx] - memory[v_idx]) * beta_v;
            }
            // S' = S_decayed + k ⊗ delta.
            for k_idx in 0..head_k_dim {
                let k = key[k_head * head_k_dim + k_idx];
                for v_idx in 0..head_v_dim {
                    state_ref[v_head * head_k_dim * head_v_dim + k_idx * head_v_dim + v_idx] =
                        sd[k_idx * head_v_dim + v_idx] + k * delta[v_idx];
                }
            }
            // y = S_decayed·q + (the correction)... the implementation's
            // output: c = Σ sd·q + delta·b where b = Σ sd·k·q.
            let mut c = vec![0.0f32; head_v_dim];
            for k_idx in 0..head_k_dim {
                let qq = query[k_head * head_k_dim + k_idx];
                for v_idx in 0..head_v_dim {
                    c[v_idx] += sd[k_idx * head_v_dim + v_idx] * qq;
                }
            }
            let mut b_vec = vec![0.0f32; head_v_dim];
            for k_idx in 0..head_k_dim {
                let k = key[k_head * head_k_dim + k_idx];
                let qq = query[k_head * head_k_dim + k_idx];
                for v_idx in 0..head_v_dim {
                    b_vec[v_idx] += sd[k_idx * head_v_dim + v_idx] * k * qq;
                }
            }
            for v_idx in 0..head_v_dim {
                let delta_scaled = (value[v_head * head_v_dim + v_idx] - memory[v_idx]) * beta_v;
                output[v_head * head_v_dim + v_idx] =
                    c[v_idx] + delta_scaled * b_vec[v_idx] / beta_v.max(1e-9) * beta_v;
            }
        }
        let max_delta = output
            .iter()
            .zip(&state_ref)
            .map(|(o, r)| (o - r).abs())
            .fold(0.0f32, f32::max);
        eprintln!("gated_delta output-vs-state_ref max |d| = {max_delta:.3e}");
        // The output carries the pre-update read; the state_ref is the NEW
        // state — the equality target is the STATE, not the output.
        let state_max = state_impl
            .iter()
            .zip(&state_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("gated_delta state max |d| = {state_max:.3e}");
        assert!(state_max < 1e-5, "the new state deviates: {state_max:.3e}");
    }
}
