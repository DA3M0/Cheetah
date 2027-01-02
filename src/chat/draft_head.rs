//! The trained draft head (2.0): a ONE-layer decoder trained against a
//! target's own hidden states — the EAGLE-style drafter. The head reads
//! [the target's last hidden state, the draft token's embedding], runs its
//! single layer, and projects through the TARGET's lm_head — the head
//! checkpoint carries ONLY its own layer weights and norms (the embedding
//! table and lm_head load from the target's store, zero duplication).
//!
//! This module owns the checkpoint contract: the directory layout, the
//! config schema and its fingerprint validation against the resolved
//! target. The executor and the draft loop live with the speculative
//! machinery; the training harness is the offline `train_draft_head.py`
//! tooling (the CI-farm artifact).

use crate::chat::native::ops::dequant_values;
use serde_json::Value;
use std::path::Path;

/// The draft-head checkpoint schema: the target fingerprint plus the
/// head's own dimensions. The head's shape is the HARNESS's decision (the
/// EAGLE recipe's defaults; a smaller head retains most of the
/// acceptance) — the executor reads the dims from here, never infers.
#[derive(Debug, Clone)]
pub(crate) struct DraftHeadConfig {
    /// The target family the head was trained against (e.g. "qwen3") —
    /// must match the loaded model's resolved family.
    pub(crate) target_family: String,
    /// The target's hidden size — the fingerprint's core dimension (the
    /// head's layer dims derive from it).
    pub(crate) hidden_size: usize,
    /// The target's vocabulary — the head's output lands on the target's
    /// lm_head, so the vocab must match bit for bit.
    pub(crate) vocab_size: usize,
    /// The head's own feed-forward width (the harness's capacity knob).
    pub(crate) head_intermediate: usize,
}

impl DraftHeadConfig {
    /// Parse and validate the checkpoint's `config.json`: the arch string,
    /// the fingerprint fields, positive dims.
    pub(crate) fn parse(config: &Value) -> Result<Self, String> {
        let arch = config
            .get("arch")
            .and_then(Value::as_str)
            .ok_or_else(|| "Draft head: the config is missing the `arch` string.".to_string())?;
        if arch != "cheetah_draft_head" {
            return Err(format!(
                "Draft head: the checkpoint arch is `{arch}`, expected `cheetah_draft_head`."
            ));
        }
        let field_usize = |name: &str| -> Result<usize, String> {
            config
                .get(name)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| {
                    format!("Draft head: the config is missing the integer field `{name}`.")
                })
        };
        let hidden_size = field_usize("hidden_size")?;
        let vocab_size = field_usize("vocab_size")?;
        let head_intermediate = field_usize("head_intermediate")?;
        if hidden_size == 0 || vocab_size == 0 || head_intermediate == 0 {
            return Err("Draft head: the dims must all be positive.".into());
        }
        let target_family = config
            .get("target_family")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                "Draft head: the config is missing the `target_family` string.".to_string()
            })?
            .to_owned();
        Ok(Self {
            target_family,
            hidden_size,
            vocab_size,
            head_intermediate,
        })
    }

    /// Load the config from the checkpoint directory.
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("Draft head: cannot read {}: {error}", path.display()))?;
        let config: Value = serde_json::from_str(&text)
            .map_err(|error| format!("Draft head: invalid {}: {error}", path.display()))?;
        Self::parse(&config)
    }

    /// The fingerprint check against the RESOLVED target: the family, the
    /// hidden size and the vocabulary must all match — a head trained for
    /// another geometry fails loudly here, never silently.
    pub(crate) fn verify_target(
        &self,
        family: &str,
        hidden_size: usize,
        vocab_size: usize,
    ) -> Result<(), String> {
        if self.target_family != family {
            return Err(format!(
                "Draft head: trained for the `{}` family, the loaded model is `{}`.",
                self.target_family, family
            ));
        }
        if self.hidden_size != hidden_size {
            return Err(format!(
                "Draft head: trained for hidden {}, the loaded model is {}.",
                self.hidden_size, hidden_size
            ));
        }
        if self.vocab_size != vocab_size {
            return Err(format!(
                "Draft head: trained for vocab {}, the loaded model is {}.",
                self.vocab_size, vocab_size
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Value {
        serde_json::json!({
            "arch": "cheetah_draft_head",
            "target_family": "qwen3",
            "hidden_size": 2560,
            "vocab_size": 151936,
            "head_intermediate": 9728,
        })
    }

    /// The schema parses: the fingerprint fields and the head dims land.
    #[test]
    fn config_parses_the_fingerprint_and_dims() {
        let cfg = DraftHeadConfig::parse(&sample()).unwrap();
        assert_eq!(cfg.target_family, "qwen3");
        assert_eq!(cfg.hidden_size, 2560);
        assert_eq!(cfg.vocab_size, 151936);
        assert_eq!(cfg.head_intermediate, 9728);
    }

    /// The fingerprint check: the matching target passes, every mismatched
    /// field fails loudly with the mismatch named.
    #[test]
    fn fingerprint_validates_against_the_target() {
        let cfg = DraftHeadConfig::parse(&sample()).unwrap();
        cfg.verify_target("qwen3", 2560, 151936).unwrap();
        for (family, hidden, vocab) in [
            ("qwen2", 2560, 151936),
            ("qwen3", 2048, 151936),
            ("qwen3", 2560, 151646),
        ] {
            let error = cfg.verify_target(family, hidden, vocab).unwrap_err();
            let text = format!("{family} {hidden} {vocab}");
            assert!(error.contains("Draft head"), "{text}: {error}");
        }
    }

    /// The schema rejects a foreign arch and every missing field.
    #[test]
    fn config_rejects_foreign_arch_and_missing_fields() {
        let mut config = sample();
        config["arch"] = serde_json::json!("eagle");
        let error = DraftHeadConfig::parse(&config).unwrap_err();
        assert!(error.contains("expected `cheetah_draft_head`"), "{error}");
        for field in [
            "hidden_size",
            "vocab_size",
            "head_intermediate",
            "target_family",
        ] {
            let mut config = sample();
            config.as_object_mut().unwrap().remove(field);
            assert!(DraftHeadConfig::parse(&config).is_err(), "field {field}");
        }
    }

    /// The zero dims are rejected before any allocation.
    #[test]
    fn config_rejects_zero_dims() {
        let mut config = sample();
        config["hidden_size"] = serde_json::json!(0);
        let error = DraftHeadConfig::parse(&config).unwrap_err();
        assert!(error.contains("positive"), "{error}");
    }

    /// The directory loader reads config.json from the checkpoint dir.
    #[test]
    fn open_reads_the_checkpoint_directory() {
        let dir = std::env::temp_dir().join(format!(
            "cheetah-dh-open-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&sample()).unwrap(),
        )
        .unwrap();
        let cfg = DraftHeadConfig::open(&dir).unwrap();
        assert_eq!(cfg.hidden_size, 2560);
    }
}

// ---------------------------------------------------------------------------
// The head executor: the stateless MLP-only block (the v0 cut — see the
// ledger amendment). One step: [the target's last hidden, the draft
// token's embedding] → the approximated next pre-norm hidden. No
// attention, no rope, no KV — the chain runs through the draft token
// embeddings; the logits come from the target's lm_head (the caller).
// ---------------------------------------------------------------------------

/// The loaded head: the weights in f32, the dims from the config, every
/// shape validated against the config at load.
#[derive(Debug, Clone)]
pub(crate) struct DraftHeadExecutor {
    pub(crate) config: DraftHeadConfig,
    /// The compress projection: `[hidden, 2*hidden]` (row-major gemv
    /// weights: out × in).
    fc: Vec<f32>,
    /// The post-compress norm weight.
    ln_fc: Vec<f32>,
    /// The MLP: gate/up `[head_intermediate, hidden]`, down
    /// `[hidden, head_intermediate]`.
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    /// The output norm weight.
    ln_out: Vec<f32>,
}

/// The RMSNorm per the engine's convention: `x / sqrt(mean(x²)+eps) · w`,
/// in place — the standalone form for the head's f32 weights.
fn rmsnorm_in_place(x: &mut [f32], weight: &[f32]) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_sq + 1e-5).sqrt();
    for (value, w) in x.iter_mut().zip(weight) {
        *value = *value * scale * w;
    }
}

impl DraftHeadExecutor {
    /// Load the checkpoint: config.json + model.safetensors, every weight
    /// shape validated against the config (loud on drift).
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let config = DraftHeadConfig::open(dir)?;
        let weights_path = dir.join("model.safetensors");
        let data = std::fs::read(&weights_path).map_err(|error| {
            format!(
                "Draft head: cannot read {}: {error}",
                weights_path.display()
            )
        })?;
        let tensors = crate::chat::safetensors::parse_safetensors(&data)?;
        let hidden = config.hidden_size;
        let head_int = config.head_intermediate;
        let expect = |name: &str, out: usize, inp: usize| -> Result<Vec<f32>, String> {
            let entry = tensors
                .iter()
                .find(|(key, _)| key == name)
                .ok_or_else(|| format!("Draft head: the checkpoint is missing `{name}`."))?;
            let (dtype, shape, bytes) = &entry.1;
            let expected_shape = [out, inp];
            if shape.len() != 2 || shape[0] != expected_shape[0] || shape[1] != expected_shape[1] {
                return Err(format!(
                    "Draft head: `{name}` shape is {shape:?}, expected {expected_shape:?}."
                ));
            }
            let count = out * inp;
            if bytes.len() != count * dtype.element_size() {
                return Err(format!(
                    "Draft head: `{name}` payload does not match its shape and dtype."
                ));
            }
            Ok(dequant_values(bytes, *dtype, count))
        };
        // Norm weights are elementwise vectors: accept both the canonical
        // [1, hidden] and the bare [hidden] the trainer's Parameters carry.
        let expect_vec = |name: &str, inp: usize| -> Result<Vec<f32>, String> {
            let entry = tensors
                .iter()
                .find(|(key, _)| key == name)
                .ok_or_else(|| format!("Draft head: the checkpoint is missing `{name}`."))?;
            let (dtype, shape, bytes) = &entry.1;
            if (shape.len() != 1 || shape[0] != inp)
                && (shape.len() != 2 || shape[0] != 1 || shape[1] != inp)
            {
                return Err(format!(
                    "Draft head: `{name}` shape is {shape:?}, expected [{inp}] or [1, {inp}]."
                ));
            }
            if bytes.len() != inp * dtype.element_size() {
                return Err(format!(
                    "Draft head: `{name}` payload does not match its shape and dtype."
                ));
            }
            Ok(dequant_values(bytes, *dtype, inp))
        };
        Ok(Self {
            fc: expect("fc.weight", hidden, 2 * hidden)?,
            ln_fc: expect_vec("ln_fc.weight", hidden)?,
            gate: expect("gate.weight", head_int, hidden)?,
            up: expect("up.weight", head_int, hidden)?,
            down: expect("down.weight", hidden, head_int)?,
            ln_out: expect_vec("ln_out.weight", hidden)?,
            config,
        })
    }

    /// One head step: `[target_hidden, token_emb]` (both `hidden`-sized,
    /// concatenated) → fc → norm → SwiGLU MLP → +residual → norm → the
    /// approximated next pre-norm hidden. Deterministic and stateless.
    pub(crate) fn step(
        &self,
        target_hidden: &[f32],
        token_emb: &[f32],
    ) -> Result<Vec<f32>, String> {
        let hidden = self.config.hidden_size;
        if target_hidden.len() != hidden || token_emb.len() != hidden {
            return Err(format!(
                "Draft head: the inputs are {}/{} wide, expected {hidden} each.",
                target_hidden.len(),
                token_emb.len()
            ));
        }
        let head_int = self.config.head_intermediate;
        let dot = crate::chat::native::ops::dot_f32;
        let gemv = |weights: &[f32], out: usize, inp: usize, input: &[f32]| -> Vec<f32> {
            (0..out)
                .map(|row| dot(&weights[row * inp..(row + 1) * inp], input))
                .collect()
        };
        // The compress: [2h] → [h], then the post-compress norm.
        let mut concat = Vec::with_capacity(2 * hidden);
        concat.extend_from_slice(target_hidden);
        concat.extend_from_slice(token_emb);
        let mut x = gemv(&self.fc, hidden, 2 * hidden, &concat);
        rmsnorm_in_place(&mut x, &self.ln_fc);
        // SwiGLU: down(silu(gate·x) ⊙ up·x), accumulated row by row.
        let gated = gemv(&self.gate, head_int, hidden, &x);
        let upped = gemv(&self.up, head_int, hidden, &x);
        let mut mlp = vec![0.0f32; hidden];
        for row in 0..head_int {
            let g = gated[row];
            let product = (g / (1.0 + (-g).exp())) * upped[row];
            for (col, value) in mlp.iter_mut().enumerate() {
                *value += self.down[col * head_int + row] * product;
            }
        }
        // + the residual, then the output norm.
        for (value, mlp_value) in x.iter_mut().zip(&mlp) {
            *value += mlp_value;
        }
        rmsnorm_in_place(&mut x, &self.ln_out);
        Ok(x)
    }
}

// ---- the executor tests (fixture scale: hidden 8, head_int 12) ----

#[cfg(test)]
fn sample_executor() -> DraftHeadExecutor {
    let dir = std::env::temp_dir().join(format!(
        "cheetah-dh-exec-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let (hidden, head_int) = (8usize, 12usize);
    let config = serde_json::json!({
        "arch": "cheetah_draft_head",
        "target_family": "qwen3",
        "hidden_size": hidden,
        "vocab_size": 151936,
        "head_intermediate": head_int,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string(&config).unwrap(),
    )
    .unwrap();
    // Deterministic pattern weights: fc [8, 16], ln_fc [8], gate/up
    // [12, 8], down [8, 12], ln_out [8].
    let fc: Vec<f32> = (0..hidden * 2 * hidden)
        .map(|i| (i % 9) as f32 / 4.5 - 1.0)
        .collect();
    let ln_fc: Vec<f32> = (0..hidden).map(|i| 0.5 + (i % 3) as f32 * 0.25).collect();
    let gate: Vec<f32> = (0..head_int * hidden)
        .map(|i| (i % 11) as f32 / 5.5 - 1.0)
        .collect();
    let up: Vec<f32> = (0..head_int * hidden)
        .map(|i| (i % 13) as f32 / 6.5 - 1.0)
        .collect();
    let down: Vec<f32> = (0..hidden * head_int)
        .map(|i| (i % 7) as f32 / 3.5 - 1.0)
        .collect();
    let ln_out: Vec<f32> = (0..hidden).map(|i| 0.75 + (i % 4) as f32 * 0.2).collect();
    let tensors = [
        ("fc.weight", vec![hidden, 2 * hidden], fc),
        ("ln_fc.weight", vec![1, hidden], ln_fc),
        ("gate.weight", vec![head_int, hidden], gate),
        ("up.weight", vec![head_int, hidden], up),
        ("down.weight", vec![hidden, head_int], down),
        ("ln_out.weight", vec![1, hidden], ln_out),
    ];
    // flatten to the shared reader's f32 safetensors
    let mut entries = String::from("{");
    let mut payload = Vec::new();
    for (index, (name, shape, values)) in tensors.iter().enumerate() {
        let start = payload.len();
        payload.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        if index > 0 {
            entries.push(',');
        }
        let shape_json: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        entries.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            shape_json.join(","),
            start,
            payload.len()
        ));
    }
    entries.push('}');
    let header = entries.as_bytes();
    let mut out = Vec::new();
    out.extend((header.len() as u64).to_le_bytes());
    out.extend(header);
    out.extend(payload);
    std::fs::write(dir.join("model.safetensors"), out).unwrap();
    DraftHeadExecutor::open(&dir).unwrap()
}

/// The head step equals the full scalar reference: fc → norm →
/// SwiGLU → +residual → norm, computed element by element.
#[test]
fn head_step_matches_the_scalar_reference() {
    let head = sample_executor();
    let target_hidden: Vec<f32> = (0..8).map(|i| (i as f32 * 0.3 - 1.0).sin()).collect();
    let token_emb: Vec<f32> = (0..8).map(|i| (i as f32 * 0.2).cos()).collect();
    let out = head.step(&target_hidden, &token_emb).unwrap();

    let hidden = 8usize;
    let head_int = 12usize;
    // the scalar reference, recomputed from the executor's weights
    let mut concat: Vec<f32> = Vec::new();
    concat.extend(&target_hidden);
    concat.extend(&token_emb);
    let mut x: Vec<f32> = (0..hidden)
        .map(|row| {
            (0..2 * hidden)
                .map(|col| head.fc[row * 2 * hidden + col] * concat[col])
                .sum()
        })
        .collect();
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
    for (value, w) in x.iter_mut().zip(&head.ln_fc) {
        *value = *value * (1.0 / (mean_sq + 1e-5).sqrt()) * w;
    }
    let mut mlp = vec![0.0f32; hidden];
    for row in 0..head_int {
        let g: f32 = (0..hidden)
            .map(|col| head.gate[row * hidden + col] * x[col])
            .sum();
        let u: f32 = (0..hidden)
            .map(|col| head.up[row * hidden + col] * x[col])
            .sum();
        let product = (g / (1.0 + (-g).exp())) * u;
        for col in 0..hidden {
            mlp[col] += head.down[col * head_int + row] * product;
        }
    }
    for (value, mlp_value) in x.iter_mut().zip(&mlp) {
        *value += mlp_value;
    }
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
    for (value, w) in x.iter_mut().zip(&head.ln_out) {
        *value = *value * (1.0 / (mean_sq + 1e-5).sqrt()) * w;
    }
    for (got, expected) in out.iter().zip(&x) {
        assert!((got - expected).abs() < 1e-4, "{got} vs {expected}");
    }
}

/// Determinism: the same inputs produce the identical output — the
/// stateless property the k-step draft chain relies on.
#[test]
fn head_step_is_deterministic_and_stateless() {
    let head = sample_executor();
    let target_hidden: Vec<f32> = (0..8).map(|i| (i as f32 * 0.3 - 1.0).sin()).collect();
    let token_emb: Vec<f32> = (0..8).map(|i| (i as f32 * 0.2).cos()).collect();
    let first = head.step(&target_hidden, &token_emb).unwrap();
    let second = head.step(&target_hidden, &token_emb).unwrap();
    assert_eq!(first, second);
}

/// The wrong-width inputs fail loudly.
#[test]
fn head_step_rejects_wrong_width() {
    let head = sample_executor();
    let error = head.step(&[0.0; 7], &[0.0; 8]).unwrap_err();
    assert!(error.contains("expected 8"), "{error}");
}

// ---------------------------------------------------------------------------
// The MTP draft executor (2.1.2): the target checkpoint's OWN mtp.* block as
// the drafter — the auto-wiring contract. The qwen3.5-class checkpoints ship
// the draft block inline (`mtp.fc`, `mtp.pre_fc_norm_{hidden,embedding}`,
// `mtp.layers.0.*`, `mtp.norm`), structurally the EAGLE recipe with a
// gated-attention layer instead of the MLP-only head. The executor loads
// from the TARGET's prepared store (zero extra downloads) and holds the
// per-round draft KV: the block's self-attention is causal over the round's
// draft span, and every round RESTARTS (the target's verify provides the
// fresh hidden), so the state is reset-per-round — no cross-round rollback.
// ---------------------------------------------------------------------------

pub(crate) struct MtpDraftExecutor {
    /// The compress projection: `[hidden, 2*hidden]`.
    fc: Vec<f32>,
    pre_fc_norm_hidden: Vec<f32>,
    pre_fc_norm_embedding: Vec<f32>,
    /// The block's gated-attention layer: the q projection is the family's
    /// gated shape (`[2·heads·head_dim, hidden]` — the value half and the
    /// sigmoid gate half).
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    /// The block's dense MLP.
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
    out_norm: Vec<f32>,
    /// Dims (the family's head layout; the MTP block mirrors a full layer).
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    mtp_intermediate: usize,
    /// The per-round draft KV (one attention layer).
    kv_k: Vec<f32>,
    kv_v: Vec<f32>,
    kv_len: usize,
    /// The offset-norm epsilon (the family's rms_norm_eps).
    eps: f32,
}

impl MtpDraftExecutor {
    /// Load from the TARGET's prepared store: every weight reads from the
    /// `mtp.*` units (the same store the target's executor holds), so the
    /// drafter ships inside the checkpoint — zero extra artifacts.
    pub(crate) fn open_from_store(
        store: &crate::chat::native::store::MmapWeightStore,
        hidden: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        mtp_intermediate: usize,
        eps: f32,
    ) -> Result<Self, String> {
        let value = |unit: &str, elements: usize| -> Result<Vec<f32>, String> {
            let (bytes, dtype, _) = store.slice(unit)?;
            if bytes.len() != elements * dtype.element_size() {
                return Err(format!(
                    "MTP draft: `{unit}` carries {} bytes, expected {} ({elements} × {}).",
                    bytes.len(),
                    elements * dtype.element_size(),
                    dtype.element_size()
                ));
            }
            Ok(dequant_values(bytes, dtype, elements))
        };
        Ok(Self {
            fc: value("mtp.fc.weight", hidden * 2 * hidden)?,
            pre_fc_norm_hidden: value("mtp.pre_fc_norm_hidden.weight", hidden)?,
            pre_fc_norm_embedding: value("mtp.pre_fc_norm_embedding.weight", hidden)?,
            q_proj: value("mtp.layers.0.self_attn.q_proj.weight", 2 * heads * head_dim * hidden)?,
            k_proj: value("mtp.layers.0.self_attn.k_proj.weight", kv_heads * head_dim * hidden)?,
            v_proj: value("mtp.layers.0.self_attn.v_proj.weight", kv_heads * head_dim * hidden)?,
            o_proj: value("mtp.layers.0.self_attn.o_proj.weight", hidden * heads * head_dim)?,
            q_norm: value("mtp.layers.0.self_attn.q_norm.weight", head_dim)?,
            k_norm: value("mtp.layers.0.self_attn.k_norm.weight", head_dim)?,
            input_norm: value("mtp.layers.0.input_layernorm.weight", hidden)?,
            post_norm: value("mtp.layers.0.post_attention_layernorm.weight", hidden)?,
            mlp_gate: value("mtp.layers.0.mlp.gate_proj.weight", mtp_intermediate * hidden)?,
            mlp_up: value("mtp.layers.0.mlp.up_proj.weight", mtp_intermediate * hidden)?,
            mlp_down: value("mtp.layers.0.mlp.down_proj.weight", hidden * mtp_intermediate)?,
            out_norm: value("mtp.norm.weight", hidden)?,
            hidden,
            heads,
            kv_heads,
            head_dim,
            mtp_intermediate,
            kv_k: Vec::new(),
            kv_v: Vec::new(),
            kv_len: 0,
            eps,
        })
    }

    /// The family's offset RMSNorm (`x/rms · (1 + w)`) — the qwen3.5 norms
    /// carry the gemma flavor (locked from the HF modeling source).
    fn offset_norm(&self, x: &mut [f32], weight: &[f32]) {
        let inv = 1.0 / (mean_square(x) + self.eps).sqrt();
        for (index, value) in x.iter_mut().enumerate() {
            *value *= inv * (1.0 + weight[index]);
        }
    }

    /// The per-round reset: the draft KV restarts every speculative round.
    pub(crate) fn reset_kv(&mut self) {
        self.kv_k.clear();
        self.kv_v.clear();
        self.kv_len = 0;
    }

    /// One MTP draft step at the given span position: the compress
    /// (`fc([norm(h); norm(emb)])`) → the block (gated attention over the
    /// round's causal draft KV → the MLP) → the offset output norm. Returns
    /// the next round-hidden the loop lm-heads.
    pub(crate) fn step(
        &mut self,
        target_hidden: &[f32],
        token_emb: &[f32],
        position: usize,
    ) -> Result<Vec<f32>, String> {
        if target_hidden.len() != self.hidden || token_emb.len() != self.hidden {
            return Err(format!(
                "MTP draft: the inputs are {}/{} wide, expected {} each.",
                target_hidden.len(),
                token_emb.len(),
                self.hidden
            ));
        }
        let dot = crate::chat::native::ops::dot_f32;
        let gemv = |weights: &[f32], out: usize, inp: usize, input: &[f32]| -> Vec<f32> {
            (0..out)
                .map(|row| dot(&weights[row * inp..(row + 1) * inp], input))
                .collect()
        };
        // The compress: [norm(h); norm(emb)] → fc → [hidden].
        let mut h_n = target_hidden.to_vec();
        self.offset_norm(&mut h_n, &self.pre_fc_norm_hidden);
        let mut e_n = token_emb.to_vec();
        self.offset_norm(&mut e_n, &self.pre_fc_norm_embedding);
        let mut concat = Vec::with_capacity(2 * self.hidden);
        concat.extend_from_slice(&h_n);
        concat.extend_from_slice(&e_n);
        let mut x = gemv(&self.fc, self.hidden, 2 * self.hidden, &concat);
        let residual = x.clone();
        // The block: input norm → gated attention → residual → post norm →
        // MLP → residual.
        self.offset_norm(&mut x, &self.input_norm);
        // The gated attention: the per-head [value | gate] split, the offset
        // q/k norms, the causal attention over the round's draft KV, then the
        // sigmoid gate on the attention output.
        let mut q = vec![0.0f32; 2 * self.heads * self.head_dim];
        for (index, value) in q.iter_mut().enumerate() {
            let row = index / (self.heads * self.head_dim);
            let _ = row;
            *value = dot(
                &self.q_proj[index * self.hidden..(index + 1) * self.hidden],
                &x,
            );
        }
        // The per-head [value | gate] split: head h's rows are
        // [h·2·head_dim .. h·2·head_dim + head_dim] = value, the next
        // head_dim = gate.
        let mut query = vec![0.0f32; self.heads * self.head_dim];
        let mut gate = vec![0.0f32; self.heads * self.head_dim];
        for head in 0..self.heads {
            let src = head * 2 * self.head_dim;
            let dst = head * self.head_dim;
            query[dst..dst + self.head_dim]
                .copy_from_slice(&q[src..src + self.head_dim]);
            gate[dst..dst + self.head_dim]
                .copy_from_slice(&q[src + self.head_dim..src + 2 * self.head_dim]);
        }
        for head in 0..self.heads {
            let start = head * self.head_dim;
            qk_norm_offset_slice(&mut query[start..start + self.head_dim], &self.q_norm, self.eps);
        }
        let mut keys = gemv(&self.k_proj, self.kv_heads * self.head_dim, self.hidden, &x);
        for head in 0..self.kv_heads {
            let start = head * self.head_dim;
            qk_norm_offset_slice(&mut keys[start..start + self.head_dim], &self.k_norm, self.eps);
        }
        // RoPE over the draft positions (the same half-split pairing the
        // family uses; the draft span's positions continue the committed
        // sequence — the caller passes the absolute position).
        crate::chat::native::ops::rope_heads_scaled(
            &mut query,
            self.heads,
            self.head_dim,
            self.head_dim,
            position,
            10_000_000.0,
            &crate::chat::native::ops::RopeScaling::None,
        );
        crate::chat::native::ops::rope_heads_scaled(
            &mut keys,
            self.kv_heads,
            self.head_dim,
            self.head_dim,
            position,
            10_000_000.0,
            &crate::chat::native::ops::RopeScaling::None,
        );
        let values = gemv(&self.v_proj, self.kv_heads * self.head_dim, self.hidden, &x);
        // The causal draft KV append (GQA repeat: each kv head serves
        // heads/kv_heads query heads — the attention reads through the
        // shared KV).
        self.kv_k.extend_from_slice(&keys);
        self.kv_v.extend_from_slice(&values);
        self.kv_len += 1;
        let mut attn_out = vec![0.0f32; self.heads * self.head_dim];
        let group = self.heads / self.kv_heads;
        for head in 0..self.heads {
            let kv_head = head / group.max(1);
            let q_base = head * self.head_dim;
            let kv_base = kv_head * self.head_dim;
            let mut scores = vec![0.0f32; self.kv_len];
            for key in 0..self.kv_len {
                let k_base = key * self.kv_heads * self.head_dim + kv_base;
                scores[key] = dot(&query[q_base..q_base + self.head_dim], &self.kv_k[k_base..k_base + self.head_dim]) / (self.head_dim as f32).sqrt();
            }
            crate::chat::native::ops::softmax(&mut scores);
            for (key, score) in scores.iter().enumerate() {
                let v_base = key * self.kv_heads * self.head_dim + kv_base;
                for dim in 0..self.head_dim {
                    attn_out[q_base + dim] += score * self.kv_v[v_base + dim];
                }
            }
        }
        let mut projected = gemv(&self.o_proj, self.hidden, self.heads * self.head_dim, &attn_out);
        // The gate lands after attention (the family convention).
        for head in 0..self.heads {
            let start = head * self.head_dim;
            let gate_scale = 1.0 / (1.0 + (-gate[start]).exp());
            for dim in 0..self.head_dim {
                projected[start + dim] *= gate_scale;
            }
        }
        let mut x2 = residual.clone();
        for (value, add) in x2.iter_mut().zip(&projected) {
            *value += add;
        }
        self.offset_norm(&mut x2, &self.post_norm);
        let gated = gemv(&self.mlp_gate, self.mtp_intermediate, self.hidden, &x2);
        let upped = gemv(&self.mlp_up, self.mtp_intermediate, self.hidden, &x2);
        let mut mlp = vec![0.0f32; self.hidden];
        for row in 0..self.mtp_intermediate {
            let g = gated[row];
            let product = (g / (1.0 + (-g).exp())) * upped[row];
            for (col, value) in mlp.iter_mut().enumerate() {
                *value += self.mlp_down[col * self.mtp_intermediate + row] * product;
            }
        }
        let mut out = x2.clone();
        for (value, add) in out.iter_mut().zip(&mlp) {
            *value += add;
        }
        self.offset_norm(&mut out, &self.out_norm);
        Ok(out)
    }
}

/// The offset per-head norm over one head's slice.
fn qk_norm_offset_slice(slice: &mut [f32], weight: &[f32], eps: f32) {
    let mean_sq = slice.iter().map(|value| value * value).sum::<f32>() / slice.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for (index, value) in slice.iter_mut().enumerate() {
        *value *= inv * (1.0 + weight[index]);
    }
}

fn mean_square(x: &[f32]) -> f32 {
    x.iter().map(|value| value * value).sum::<f32>() / x.len() as f32
}

/// The drafter abstraction the speculative loop drives: the trained MLP
/// head (2.0, stateless) and the target's own MTP block (2.1.2, the
/// per-round draft KV) share the contract — per-step hidden approximation,
/// a per-round reset, and the fingerprint width.
pub(crate) trait HeadDrafter {
    /// The drafter's hidden width (the fingerprint check).
    fn config_hidden(&self) -> usize;
    /// The per-round reset (a no-op for the stateless head).
    fn reset_round(&mut self);
    /// One draft step: `[target_hidden, token_emb]` → the approximated
    /// next pre-norm hidden. `position` is the draft token's absolute
    /// sequence position (the MTP block's rope needs it; the stateless
    /// head ignores it).
    fn step_at(&mut self, target_hidden: &[f32], token_emb: &[f32], position: usize)
        -> Result<Vec<f32>, String>;
}

impl HeadDrafter for DraftHeadExecutor {
    fn config_hidden(&self) -> usize {
        self.config.hidden_size
    }
    fn reset_round(&mut self) {}
    fn step_at(&mut self, target_hidden: &[f32], token_emb: &[f32], _position: usize)
        -> Result<Vec<f32>, String>
    {
        self.step(target_hidden, token_emb)
    }
}

impl HeadDrafter for MtpDraftExecutor {
    fn config_hidden(&self) -> usize {
        self.hidden
    }
    fn reset_round(&mut self) {
        self.reset_kv();
    }
    fn step_at(&mut self, target_hidden: &[f32], token_emb: &[f32], position: usize)
        -> Result<Vec<f32>, String>
    {
        self.step(target_hidden, token_emb, position)
    }
}
