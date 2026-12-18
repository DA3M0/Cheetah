//! Non-causal dense attention (`attn.dense`) over full q/k/v tensors — the
//! vision-tower operator (SigLIP: no causal mask, no rope, no KV cache).
//! Native CPU here; the Vulkan arm rides op code 19 with the tower's Vulkan
//! leg (PLAN_REDUCTIONS.md Part O, the last bring-up step).

use super::{NativeOp, OpBackend, OpEntry, OpRegistration};
use crate::chat::native::ops as native_ops;

const fn backends() -> &'static [OpBackend] {
    &[OpBackend::Native(NativeOp::DenseAttention(
        native_ops::dense_attention_noncausal,
    ))]
}

pub(crate) const REGISTRATION: OpRegistration = OpRegistration {
    source: "attention_dense",
    entries: &[OpEntry {
        id: "attn.dense",
        backends: backends(),
    }],
};

#[cfg(test)]
mod tests {
    use super::super::native_op_for;
    use super::NativeOp;

    fn run(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        tokens: u32,
        heads: u32,
        head_dim: u32,
    ) -> Vec<f32> {
        let mut out = vec![f32::NAN; (tokens * heads * head_dim) as usize];
        match native_op_for("attn.dense").expect("attn.dense registered") {
            NativeOp::DenseAttention(f) => f(q, k, v, tokens, heads, head_dim, &mut out),
            other => panic!("attn.dense should be DenseAttention, got {other:?}"),
        }
        out
    }

    /// Hand-computed 2-token, 1-head, 2-dim case: softmax over BOTH keys
    /// (non-causal), so the first query also attends to the last key.
    #[test]
    fn hand_computed_two_token_case() {
        let q = [1.0, 0.0, 0.0, 1.0];
        let k = [1.0, 0.0, 0.0, 1.0];
        let v = [1.0, 2.0, 3.0, 4.0];
        let out = run(&q, &k, &v, 2, 1, 2);
        let scale = 1.0f32 / 2f32.sqrt();
        // Query 0: scores (1, 0)·scale → softmax weights.
        let s0 = [1.0 * scale, 0.0 * scale];
        let m0 = s0[0].max(s0[1]);
        let w = [
            (s0[0] - m0).exp(),
            (s0[1] - m0).exp(),
        ];
        let total = w[0] + w[1];
        let expected0 = [
            (w[0] * 1.0 + w[1] * 3.0) / total,
            (w[0] * 2.0 + w[1] * 4.0) / total,
        ];
        // Query 1: scores (0, 1)·scale — by symmetry the softmax flips.
        let s1 = [0.0 * scale, 1.0 * scale];
        let m1 = s1[0].max(s1[1]);
        let u = [
            (s1[0] - m1).exp(),
            (s1[1] - m1).exp(),
        ];
        let total1 = u[0] + u[1];
        let expected1 = [
            (u[0] * 1.0 + u[1] * 3.0) / total1,
            (u[0] * 2.0 + u[1] * 4.0) / total1,
        ];
        for (index, expected) in expected0.iter().chain(&expected1).enumerate() {
            assert!(
                (out[index] - expected).abs() < 1e-6,
                "out[{index}] = {} vs {expected}",
                out[index]
            );
        }
    }

    /// The defining property vs the decoder attention: token 0's output
    /// depends on the LAST key — information flows backwards.
    #[test]
    fn non_causal_last_key_influences_first_query() {
        let tokens = 3u32;
        let heads = 1u32;
        let dim = 4u32;
        let q = vec![0.1; (tokens * heads * dim) as usize];
        let k = vec![0.2; (tokens * heads * dim) as usize];
        let without = vec![1.0f32; (tokens * heads * dim) as usize];
        let mut with = without.clone();
        // Change only the LAST value row.
        let last = ((tokens - 1) * heads * dim) as usize;
        for slot in with[last..last + dim as usize].iter_mut() {
            *slot = 9.0;
        }
        let out_without = run(&q, &k, &without, tokens, heads, dim);
        let out_with = run(&q, &k, &with, tokens, heads, dim);
        // Token 0's output row must differ — it attends to all keys.
        for d in 0..dim as usize {
            assert!(
                (out_without[d] - out_with[d]).abs() > 1e-6,
                "query 0 must see the last key (non-causal)"
            );
        }
    }

    /// Multi-head independence: each head's output only depends on its own
    /// per-token q/k/v rows.
    #[test]
    fn heads_are_independent() {
        let tokens = 2u32;
        let heads = 2u32;
        let dim = 2u32;
        // Layout [tokens, heads, dim]: t0-h0=[1,0] t0-h1=[0,1] t1-h0=[1,0]
        // t1-h1=[0,1].
        let q = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let k = q;
        let v = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let both = run(&q, &k, &v, tokens, heads, dim);
        // Each head re-run alone, over its OWN per-token rows.
        let q_h0 = [q[0], q[1], q[4], q[5]];
        let v_h0 = [v[0], v[1], v[4], v[5]];
        let head0_only = run(&q_h0, &q_h0, &v_h0, tokens, 1, dim);
        let q_h1 = [q[2], q[3], q[6], q[7]];
        let v_h1 = [v[2], v[3], v[6], v[7]];
        let head1_only = run(&q_h1, &q_h1, &v_h1, tokens, 1, dim);
        // `both` is [tokens, heads, dim] — token t's head-h row lives at
        // both[(t * heads + h) * dim..]; the single-head runs are [tokens,
        // 1, dim]. Compare per (token, head) pair.
        for token in 0..2usize {
            for (head, alone) in [(0usize, &head0_only), (1, &head1_only)] {
                let interleaved = (token * 2 + head) * 2;
                let flat = token * 2;
                for d in 0..2usize {
                    assert!(
                        (both[interleaved + d] - alone[flat + d]).abs() < 1e-6,
                        "token {token} head {head} dim {d}"
                    );
                }
            }
        }
    }
}
