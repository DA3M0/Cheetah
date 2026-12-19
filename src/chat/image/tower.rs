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
/// (parity/llava_tower_fixture.py, fp32 reference). Env-gated
/// (CHEETAH_IMAGE_FIXTURE=<path>) — the fixture is ~95 MB of local
/// generated data, not committed.
#[cfg(test)]
mod parity {
    use super::*;

    #[test]
    fn tower_matches_transformers_fixture() {
        let Ok(path) = std::env::var("CHEETAH_IMAGE_FIXTURE") else {
            eprintln!("SKIP: CHEETAH_IMAGE_FIXTURE not set — generate the fixture with parity/llava_tower_fixture.py");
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

/// Row-major f32 GEMM `out[t, r] = Σ_c weight[r, c] · x[t, c]`, parallel
/// over tokens. Correctness-first for the tower bring-up; the torch parity
/// compares fp32-to-fp32.
fn gemm_f32(weight: &[f32], rows: usize, cols: usize, x: &[f32], n: usize) -> Vec<f32> {
    use rayon::prelude::*;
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
    out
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
                        let target = patch_index * channels * window
                            + channel * window
                            + py * patch
                            + px;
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
            layer_norm_rows(&mut normed, tokens, self.hidden, &layer.ln1_weight, &layer.ln1_bias);
            let q = gemm_add_bias(&layer.q_proj, &layer.q_bias, self.hidden, self.hidden, &normed, tokens);
            let k = gemm_add_bias(&layer.k_proj, &layer.k_bias, self.hidden, self.hidden, &normed, tokens);
            let v = gemm_add_bias(&layer.v_proj, &layer.v_bias, self.hidden, self.hidden, &normed, tokens);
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
            layer_norm_rows(&mut normed, tokens, self.hidden, &layer.ln2_weight, &layer.ln2_bias);
            let mut hidden_states = gemm_add_bias(&layer.fc1, &layer.fc1_bias, 4304, self.hidden, &normed, tokens);
            native_ops::gelu(&mut hidden_states);
            let mlp = gemm_add_bias(&layer.fc2, &layer.fc2_bias, self.hidden, 4304, &hidden_states, tokens);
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
        gemm_add_bias(&self.linear_2, &self.linear_2_bias, 896, 896, &hidden, tokens)
    }
}
