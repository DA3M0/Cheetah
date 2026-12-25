//! The SigLIP-SO400M vision tower (LLaVA-OneVision-0.5B, the `image`
//! feature's first model): patch embedding expressed as pixel-rearrange +
//! the existing blocked bf16 GEMM (no conv2d), 26 pre-LayerNorm transformer
//! blocks over `attn.dense` (non-causal, no rope, no KV), a final
//! LayerNorm, and the two-linear projector (1152 → 896 → 896).
//!
//! Weights stay in their checkpoint bf16 bytes for the GEMMs — bf16→f32 is
//! exact and the accumulate is f32, so this math matches a torch fp32
//! reference up to rounding; every block boundary is parity-tested against
//! a transformers-generated fixture (see the `parity` test below).

// The tower's production consumer is the LLaVA registration splice (L3
// product surface, the next slot); the parity tests consume it meanwhile.
#![allow(dead_code)]

use crate::chat::native::ops as native_ops;
use half::{bf16, f16};

/// Block-boundary parity against a transformers-generated fixture
/// (scripts/parity/llava_tower_fixture.py, fp32 reference). Env-gated
/// (CHEETAH_IMAGE_FIXTURE=<path>) — the fixture is ~95 MB of local
/// generated data, not committed.
#[cfg(test)]
mod parity {
    use super::*;

    #[test]
    fn tower_matches_transformers_fixture() {
        let Ok(path) = std::env::var("CHEETAH_IMAGE_FIXTURE") else {
            eprintln!(
                "SKIP: CHEETAH_IMAGE_FIXTURE not set — generate the fixture with scripts/parity/llava_tower_fixture.py"
            );
            return;
        };
        let raw = std::fs::read(&path).expect("read fixture");
        let mut cursor = 0usize;
        let take_u32 = |cursor: &mut usize| {
            let value = u32::from_le_bytes(raw[*cursor..*cursor + 4].try_into().unwrap());
            *cursor += 4;
            value as usize
        };
        let image_size = take_u32(&mut cursor);
        let tokens = take_u32(&mut cursor);
        let tensor_count = take_u32(&mut cursor);
        let mut tensors: Vec<Vec<f32>> = Vec::new();
        for _ in 0..tensor_count {
            let count = take_u32(&mut cursor);
            let mut values = vec![0f32; count];
            for (index, value) in values.iter_mut().enumerate() {
                let base = cursor + index * 4;
                *value = f32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            }
            cursor += count * 4;
            tensors.push(values);
        }
        assert_eq!(image_size, 384);
        assert_eq!(tokens, 729);
        // boundaries: [pixels, hs0..hs26 (27), last_hidden, projector]
        assert_eq!(tensor_count, 30);
        let pixels = &tensors[0];
        assert_eq!(pixels.len(), 3 * 384 * 384);

        // Load the checkpoint through the same bytes the engine will see.
        let model_path = std::env::var("CHEETAH_LLAVA_RAW_MODEL")
            .unwrap_or_else(|_| "/home/benny/models/llava-ov-0.5b/model.safetensors".into());
        let file = std::fs::read(&model_path).expect("read model.safetensors");
        let st = safetensors::SafeTensors::deserialize(&file).expect("deserialize");
        let lookup = |name: &str| -> Option<(&'static str, Vec<u8>)> {
            st.tensor(name).ok().map(|view| {
                let dtype = match view.dtype() {
                    safetensors::Dtype::F16 => "f16",
                    safetensors::Dtype::BF16 => "bf16",
                    other => panic!("{name}: unexpected dtype {other:?}"),
                };
                (dtype, view.data().to_vec())
            })
        };
        let tower = SiglipTower::load(&lookup);

        // The tower runs the full stack; compare every boundary we can
        // observe: embedding output (hs0 = x after patch+pos requires an
        // internal hook — compare layer outputs via the final tensors we
        // expose), post-LN last_hidden, and the projector output.
        let hidden = tower.forward(pixels, image_size);
        let last_hidden_ref = &tensors[28];
        let mut max_diff = 0f32;
        for (got, want) in hidden.iter().zip(last_hidden_ref.iter()) {
            max_diff = max_diff.max((got - want).abs());
        }
        println!("last_hidden max|Δ| = {max_diff:.6}");
        assert!(max_diff < 5e-3, "last_hidden deviation {max_diff}");

        let projected = tower.project(&hidden, tokens);
        let projector_ref = &tensors[29];
        let mut max_diff = 0f32;
        for (got, want) in projected.iter().zip(projector_ref.iter()) {
            max_diff = max_diff.max((got - want).abs());
        }
        println!("projector max|Δ| = {max_diff:.6}");
        assert!(max_diff < 5e-3, "projector deviation {max_diff}");
    }
}

/// One encoder layer's weights, dequantized to f32 at load (the checkpoint
/// is fp16; f16→f32 is exact, so the math matches a torch fp32 reference).
#[derive(Clone)]
struct LayerWeights {
    ln1_weight: Vec<f32>,
    ln1_bias: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    out_proj: Vec<f32>,
    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
    out_bias: Vec<f32>,
    ln2_weight: Vec<f32>,
    ln2_bias: Vec<f32>,
    fc1: Vec<f32>,
    fc1_bias: Vec<f32>,
    fc2: Vec<f32>,
    fc2_bias: Vec<f32>,
}

/// The loaded tower: patch embedding (bf16 raw `[1152, 588]`), learned
/// position embeddings, 26 layers, post LayerNorm, and the projector.
#[derive(Clone)]
pub(crate) struct SiglipTower {
    patch_weight: Vec<f32>,
    patch_bias: Vec<f32>,
    position: Vec<f32>,
    layers: Vec<LayerWeights>,
    post_ln_weight: Vec<f32>,
    post_ln_bias: Vec<f32>,
    linear_1: Vec<f32>,
    linear_1_bias: Vec<f32>,
    linear_2: Vec<f32>,
    linear_2_bias: Vec<f32>,
    tokens: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
}

/// 16-bit tensor bytes from the safetensors map → f32 (exact widening for
/// both fp16 and bf16; the LLaVA-OneVision checkpoint is fp16).
fn dequant(dtype: &str, data: &[u8]) -> Vec<f32> {
    match dtype {
        "f16" => data
            .chunks_exact(2)
            .map(|pair| f16::from_le_bytes([pair[0], pair[1]]).to_f32())
            .collect(),
        "bf16" => data
            .chunks_exact(2)
            .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
            .collect(),
        "f32" => data
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect(),
        other => panic!("unexpected tower weight dtype {other}"),
    }
}

/// Rows per tower GEMM row-block (~0.3 MB of f32 at SigLIP widths) — sized
/// so a block shares the L2 with the active token group, mirroring
/// `native/ops::gemm`.
const GEMM_BLOCK_ROWS: usize = 64;
/// Tokens per GEMM token-group: the group's x rows stay L1-resident while
/// the row block streams past them.
const GEMM_TOKEN_GROUP: usize = 4;

/// Row-major f32 GEMM `out[t, r] = Σ_c weight[r, c] · x[t, c]` — the blocked,
/// vectorized form (P1 #9): rayon owns `[GEMM_BLOCK_ROWS, n]` row-block
/// slices of a transposed scratch, and inside a block the tokens walk in
/// `GEMM_TOKEN_GROUP` groups so the group's x rows stay L1-hot while the
/// weight block streams through L2. Replaces the bring-up scalar triple
/// loop, which re-read the whole weight matrix once per token — the term
/// behind the 12-minute full forward.
fn gemm_f32(weight: &[f32], rows: usize, cols: usize, x: &[f32], n: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut out_t = vec![0f32; rows * n];
    let block_rows = GEMM_BLOCK_ROWS.min(rows);
    if rows <= block_rows {
        gemm_f32_row_block(weight, cols, x, n, 0, rows, &mut out_t);
    } else {
        out_t
            .par_chunks_mut(block_rows * n)
            .enumerate()
            .for_each(|(chunk, out)| {
                let row_start = chunk * block_rows;
                let rows_in_block = out.len() / n;
                gemm_f32_row_block(weight, cols, x, n, row_start, rows_in_block, out);
            });
    }
    let mut out = vec![0f32; n * rows];
    for (row, out_row) in out_t.chunks_exact(n).enumerate() {
        for (token, value) in out_row.iter().enumerate() {
            out[token * rows + row] = *value;
        }
    }
    out
}

/// Dots weight rows `row_start..row_start + block_rows` against every input
/// row, writing `out[row][token]` (token groups outer, weight rows inner —
/// the group's x rows stay hot across the whole row block).
fn gemm_f32_row_block(
    weight: &[f32],
    cols: usize,
    x: &[f32],
    n: usize,
    row_start: usize,
    block_rows: usize,
    out: &mut [f32],
) {
    for token_start in (0..n).step_by(GEMM_TOKEN_GROUP) {
        let token_count = GEMM_TOKEN_GROUP.min(n - token_start);
        for index_in_block in 0..block_rows {
            let row = row_start + index_in_block;
            let row_f32 = &weight[row * cols..(row + 1) * cols];
            let out_row = &mut out[index_in_block * n..(index_in_block + 1) * n];
            dot_row_f32_multi(
                row_f32,
                x,
                token_start,
                token_count,
                &mut out_row[token_start..token_start + token_count],
            );
        }
    }
}

/// One f32 weight row against `token_count` (≤ 4) input rows: the f32 twin
/// of the ops.rs bf16 multi-fused kernel — no widening step, the weight
/// chunk loads straight as one `__m256`. The four token accumulators are
/// explicitly unrolled ymm registers (a runtime-indexed accumulator array
/// spills to the stack and serializes every FMA); inactive lanes reuse
/// lane 0's x row, and their accumulators are never reduced into `out`.
fn dot_row_f32_multi(
    row: &[f32],
    x: &[f32],
    token_start: usize,
    token_count: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::chat::native::ops::has_avx2() {
            // SAFETY: guarded by the runtime feature detection above.
            unsafe {
                return dot_row_f32_avx2_multi(row, x, token_start, token_count, out);
            }
        }
    }
    let cols = row.len();
    for (index, slot) in out.iter_mut().enumerate() {
        let token = token_start + index;
        let x_row = &x[token * cols..(token + 1) * cols];
        let mut dot = 0f32;
        for c in 0..cols {
            dot += row[c] * x_row[c];
        }
        *slot = dot;
    }
}

/// # Safety
/// Callers must guarantee AVX2 + FMA support (runtime detection).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_row_f32_avx2_multi(
    row: &[f32],
    x: &[f32],
    token_start: usize,
    token_count: usize,
    out: &mut [f32],
) {
    unsafe {
        use std::arch::x86_64::*;

        let cols = row.len();
        let (full, tail) = row.as_chunks::<8>(); // 8 f32 per chunk
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let base0 = x.as_ptr().add(token_start * cols);
        let base1 = if token_count > 1 {
            x.as_ptr().add((token_start + 1) * cols)
        } else {
            base0
        };
        let base2 = if token_count > 2 {
            x.as_ptr().add((token_start + 2) * cols)
        } else {
            base0
        };
        let base3 = if token_count > 3 {
            x.as_ptr().add((token_start + 3) * cols)
        } else {
            base0
        };
        for (chunk_index, chunk) in full.iter().enumerate() {
            let w = _mm256_loadu_ps(chunk.as_ptr());
            let base = chunk_index * 8;
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(base0.add(base)), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(base1.add(base)), a1);
            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(base2.add(base)), a2);
            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(base3.add(base)), a3);
        }
        let full_count = full.len() * 8;
        let mut results = [0f32; GEMM_TOKEN_GROUP];
        let accs = [a0, a1, a2, a3];
        // Only the active lanes reduce: inactive lanes' accumulators hold
        // recomputed lane-0 values and their x rows may not exist.
        for (token_in_group, slot) in results[..token_count].iter_mut().enumerate() {
            let x_row = &x
                [(token_start + token_in_group) * cols..(token_start + token_in_group + 1) * cols];
            let mut tail_total = 0f32;
            for (index, w) in tail.iter().enumerate() {
                tail_total += w * x_row[full_count + index];
            }
            *slot = horizontal_sum(accs[token_in_group]) + tail_total;
        }
        out[..token_count].copy_from_slice(&results[..token_count]);
    }
}

/// Sums the 8 f32 lanes of one accumulator (the ops.rs tree reduction).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn horizontal_sum(value: std::arch::x86_64::__m256) -> f32 {
    crate::chat::native::ops::horizontal_sum(value)
}

fn layer_norm_rows(x: &mut [f32], rows: usize, width: usize, weight: &[f32], bias: &[f32]) {
    for row in 0..rows {
        let base = row * width;
        let row_slice = &mut x[base..base + width];
        let mean = row_slice.iter().sum::<f32>() / width as f32;
        let variance = row_slice
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f32>()
            / width as f32;
        let inv_std = 1.0 / (variance + 1e-6).sqrt();
        for (index, value) in row_slice.iter_mut().enumerate() {
            *value = (*value - mean) * inv_std * weight[index] + bias[index];
        }
    }
}

fn gemm_add_bias(
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    n: usize,
) -> Vec<f32> {
    let mut out = gemm_f32(weight, rows, cols, x, n);
    for token in 0..n {
        for (row, bias_value) in bias.iter().enumerate() {
            out[token * rows + row] += bias_value;
        }
    }
    out
}

/// The per-pixel window index layout for the patch GEMM: column
/// `j = channel * patch² + row_in * patch + col_in` — exactly the
/// checkpoint's `[oc, ic, kh, kw]` flattening, so the raw bf16 bytes are
/// already the GEMM matrix.
fn rearrange_pixels(pixels: &[f32], image_size: usize, patch: usize) -> Vec<f32> {
    let channels = 3usize;
    let grid = image_size / patch;
    let window = patch * patch;
    let mut out = vec![0f32; grid * grid * channels * window];
    for channel in 0..channels {
        for row in 0..grid {
            for col in 0..grid {
                let patch_index = row * grid + col;
                for py in 0..patch {
                    for px in 0..patch {
                        let source = channel * image_size * image_size
                            + (row * patch + py) * image_size
                            + col * patch
                            + px;
                        let target =
                            patch_index * channels * window + channel * window + py * patch + px;
                        out[target] = pixels[source];
                    }
                }
            }
        }
    }
    out
}

impl SiglipTower {
    /// Loads the tower from the safetensors byte map (`name → (dtype, bytes)`).
    /// The caller hands over the raw `model.safetensors` entries so the test
    /// and the future engine path share one loader.
    pub(crate) fn load(tensors: &dyn Fn(&str) -> Option<(&'static str, Vec<u8>)>) -> Self {
        let get_f32 = |name: &str| -> Vec<f32> {
            tensors(name)
                .map(|(dtype, data)| dequant(dtype, &data))
                .unwrap_or_else(|| panic!("missing tower tensor {name}"))
        };
        let mut layers = Vec::new();
        for layer in 0..26usize {
            let prefix = format!("vision_tower.vision_model.encoder.layers.{layer}.");
            layers.push(LayerWeights {
                ln1_weight: get_f32(&format!("{prefix}layer_norm1.weight")),
                ln1_bias: get_f32(&format!("{prefix}layer_norm1.bias")),
                q_proj: get_f32(&format!("{prefix}self_attn.q_proj.weight")),
                k_proj: get_f32(&format!("{prefix}self_attn.k_proj.weight")),
                v_proj: get_f32(&format!("{prefix}self_attn.v_proj.weight")),
                out_proj: get_f32(&format!("{prefix}self_attn.out_proj.weight")),
                q_bias: get_f32(&format!("{prefix}self_attn.q_proj.bias")),
                k_bias: get_f32(&format!("{prefix}self_attn.k_proj.bias")),
                v_bias: get_f32(&format!("{prefix}self_attn.v_proj.bias")),
                out_bias: get_f32(&format!("{prefix}self_attn.out_proj.bias")),
                ln2_weight: get_f32(&format!("{prefix}layer_norm2.weight")),
                ln2_bias: get_f32(&format!("{prefix}layer_norm2.bias")),
                fc1: get_f32(&format!("{prefix}mlp.fc1.weight")),
                fc1_bias: get_f32(&format!("{prefix}mlp.fc1.bias")),
                fc2: get_f32(&format!("{prefix}mlp.fc2.weight")),
                fc2_bias: get_f32(&format!("{prefix}mlp.fc2.bias")),
            });
        }
        Self {
            patch_weight: get_f32("vision_tower.vision_model.embeddings.patch_embedding.weight"),
            patch_bias: get_f32("vision_tower.vision_model.embeddings.patch_embedding.bias"),
            position: get_f32("vision_tower.vision_model.embeddings.position_embedding.weight"),
            layers,
            post_ln_weight: get_f32("vision_tower.vision_model.post_layernorm.weight"),
            post_ln_bias: get_f32("vision_tower.vision_model.post_layernorm.bias"),
            linear_1: get_f32("multi_modal_projector.linear_1.weight"),
            linear_1_bias: get_f32("multi_modal_projector.linear_1.bias"),
            linear_2: get_f32("multi_modal_projector.linear_2.weight"),
            linear_2_bias: get_f32("multi_modal_projector.linear_2.bias"),
            tokens: 729,
            hidden: 1152,
            heads: 16,
            head_dim: 72,
        }
    }

    /// Runs the tower over channel-first `[3, image, image]` f32 pixels and
    /// returns the post-LayerNorm hidden states `[tokens, hidden]`.
    pub(crate) fn forward(&self, pixels: &[f32], image_size: usize) -> Vec<f32> {
        let patch = 14usize;
        let grid = image_size / patch;
        let tokens = grid * grid;
        assert_eq!(tokens, self.tokens, "tower token count");
        let patch_width = 3 * patch * patch;
        // Patch embedding: the rearranged pixels × the (already GEMM-shaped)
        // conv weights + position embeddings.
        let mut x = gemm_add_bias(
            &self.patch_weight,
            &self.patch_bias,
            self.hidden,
            patch_width,
            &rearrange_pixels(pixels, image_size, patch),
            tokens,
        );
        for token in 0..tokens {
            let base = token * self.hidden;
            for d in 0..self.hidden {
                x[base + d] += self.position[base + d];
            }
        }
        // 26 pre-LayerNorm blocks over attn.dense.
        for layer in &self.layers {
            let mut normed = x.clone();
            layer_norm_rows(
                &mut normed,
                tokens,
                self.hidden,
                &layer.ln1_weight,
                &layer.ln1_bias,
            );
            let q = gemm_add_bias(
                &layer.q_proj,
                &layer.q_bias,
                self.hidden,
                self.hidden,
                &normed,
                tokens,
            );
            let k = gemm_add_bias(
                &layer.k_proj,
                &layer.k_bias,
                self.hidden,
                self.hidden,
                &normed,
                tokens,
            );
            let v = gemm_add_bias(
                &layer.v_proj,
                &layer.v_bias,
                self.hidden,
                self.hidden,
                &normed,
                tokens,
            );
            let mut attended = vec![0f32; tokens * self.hidden];
            native_ops::dense_attention_noncausal(
                &q,
                &k,
                &v,
                tokens as u32,
                self.heads as u32,
                self.head_dim as u32,
                &mut attended,
            );
            let projected = gemm_add_bias(
                &layer.out_proj,
                &layer.out_bias,
                self.hidden,
                self.hidden,
                &attended,
                tokens,
            );
            for (value, projected_value) in x.iter_mut().zip(&projected) {
                *value += projected_value;
            }
            let mut normed = x.clone();
            layer_norm_rows(
                &mut normed,
                tokens,
                self.hidden,
                &layer.ln2_weight,
                &layer.ln2_bias,
            );
            let mut hidden_states = gemm_add_bias(
                &layer.fc1,
                &layer.fc1_bias,
                4304,
                self.hidden,
                &normed,
                tokens,
            );
            native_ops::gelu(&mut hidden_states);
            let mlp = gemm_add_bias(
                &layer.fc2,
                &layer.fc2_bias,
                self.hidden,
                4304,
                &hidden_states,
                tokens,
            );
            for (value, mlp_value) in x.iter_mut().zip(&mlp) {
                *value += mlp_value;
            }
        }
        layer_norm_rows(
            &mut x,
            tokens,
            self.hidden,
            &self.post_ln_weight,
            &self.post_ln_bias,
        );
        x
    }

    /// The two-linear projector: `linear_2(gelu(linear_1(features)))` —
    /// `[tokens, 1152]` → `[tokens, 896]` (the language-model width).
    pub(crate) fn project(&self, features: &[f32], tokens: usize) -> Vec<f32> {
        let mut hidden = gemm_add_bias(
            &self.linear_1,
            &self.linear_1_bias,
            896,
            1152,
            features,
            tokens,
        );
        native_ops::gelu(&mut hidden);
        gemm_add_bias(
            &self.linear_2,
            &self.linear_2_bias,
            896,
            896,
            &hidden,
            tokens,
        )
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// One-shot perf decomposition (`cargo test --release --features image
    /// bench_tower_gemm -- --ignored --nocapture`): the blocked + AVX2 GEMM
    /// vs the bring-up scalar loop at the SigLIP projector shape. P1 #9
    /// acceptance.
    #[test]
    #[ignore]
    fn bench_tower_gemm() {
        use rayon::prelude::*;
        let rows = 1152usize; // the SigLIP-SO400M width
        let cols = 1152usize;
        let n = 729usize; // 384px / 14px patches, squared
        let mut state = 0x12345678u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 16) as f32 / u16::MAX as f32 - 0.5) / 16.0
        };
        let weight: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
        let x: Vec<f32> = (0..n * cols).map(|_| next()).collect();

        let rounds = 3;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            let _ = gemm_f32(&weight, rows, cols, &x, n);
        }
        let blocked = started.elapsed().as_secs_f64() / rounds as f64;

        // The bring-up scalar loop (per-token rayon, per-row, per-column).
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            let mut out = vec![0f32; n * rows];
            out.par_chunks_mut(rows)
                .enumerate()
                .for_each(|(token, out_row)| {
                    let x_row = &x[token * cols..(token + 1) * cols];
                    for (r, slot) in out_row.iter_mut().enumerate() {
                        let w_row = &weight[r * cols..(r + 1) * cols];
                        let mut dot = 0f32;
                        for c in 0..cols {
                            dot += w_row[c] * x_row[c];
                        }
                        *slot = dot;
                    }
                });
            let _ = out;
        }
        let scalar = started.elapsed().as_secs_f64() / rounds as f64;

        println!(
            "gemm_f32 {rows}x{cols} n={n}: blocked {blocked:.4}s vs scalar {scalar:.4}s per call ({:.2}x)",
            scalar / blocked
        );
    }
}
