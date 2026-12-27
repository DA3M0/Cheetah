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
