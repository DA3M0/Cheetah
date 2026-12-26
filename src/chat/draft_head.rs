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
