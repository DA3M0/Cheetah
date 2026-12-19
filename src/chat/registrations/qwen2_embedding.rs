//! The Qwen2 text-embedding registration (L4 scope 2, issue #7): a standard
//! qwen2 decoder whose forward returns the MEAN-POOLED final hidden
//! states — the sentence vector. The checkpoint is an ordinary qwen2 one:
//! set its config's `architectures` to `["Qwen2TextEmbedding"]` to serve
//! it as an embedder (the pooling is a runtime behavior, not a checkpoint
//! format).
//!
//! Chat requests on an embedding model are rejected cleanly: the token ids
//! exceed the hidden width, so the vocab-bound validation fires before any
//! sampling could touch the pooled vector.

use super::qwen2_registration::{qwen2_family, Qwen2Native};
use super::templates::qwen;
use super::{AntTierControl, BackendLoader, ChatTemplate, ModelForward, ModelRegistration, Modality};
use crate::chat::registry::{KvSnapshot, ModelFamily};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

pub(crate) const ARCHITECTURES: &[&str] = &["Qwen2TextEmbedding"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "qwen",
        render: qwen,
        header_renderer: None,
    },
    stop_markers: &[],
    backends: &[("native", BackendLoader::Native(qwen2_embedding_native_loader))],
    family: Some(qwen2_family()),
    modality: Modality::TextOnly,
};

/// The embedding runtime: the qwen2 decoder in mean-pooling mode.
#[derive(Clone)]
struct Qwen2EmbeddingNative {
    qwen: Qwen2Native,
}

impl ModelForward for Qwen2EmbeddingNative {
    /// The EMBEDDING contract override: the returned vector is the
    /// mean-pooled final hidden state (the sentence vector), NOT logits —
    /// the /v1/embeddings surface is the caller; nothing samples it.
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.qwen.forward_mean_pooled(tokens, offset)
    }

    fn clear_cache(&mut self) {
        self.qwen.clear_cache();
    }

    fn kv_snapshot(&self) -> Option<KvSnapshot> {
        self.qwen.kv_snapshot()
    }

    fn restore_kv_prefix(&mut self, snapshot: &KvSnapshot, positions: usize) -> bool {
        self.qwen.restore_kv_prefix(snapshot, positions)
    }

    fn device_name(&self) -> &'static str {
        self.qwen.device_name()
    }

    fn as_ant_tier_control(&mut self) -> Option<&mut dyn AntTierControl> {
        self.qwen.as_ant_tier_control()
    }
}

/// Native backend loader: the qwen2 decoder runtime (store + config + Ant
/// plan through the shared toolbox path) in mean-pooling mode.
fn qwen2_embedding_native_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    let ctx = crate::chat::native::ops::OpsToolbox::open(model_dir, raw_config, plan, family)?;
    Ok(Box::new(Qwen2EmbeddingNative {
        qwen: Qwen2Native::new(ctx, family.unit_prefix),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The registration resolves through the generated REGISTRY (the
    /// architecture name reaches the embedder without colliding with the
    /// chat registrations).
    #[test]
    fn architecture_resolves_through_the_registry() {
        let registration = crate::chat::REGISTRY
            .iter()
            .find(|registration| registration.serves("Qwen2TextEmbedding"))
            .expect("the embedding registration is registered");
        assert_eq!(registration.architectures, ARCHITECTURES);
    }
}
