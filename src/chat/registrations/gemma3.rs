//! Registration for `gemma3` — the gemma2/3 block topology over the gemma
//! offset-norm machinery. Deltas against the gemma-1 registration, all
//! resolved from the checkpoint config (the runtime half is the gemma
//! family's own executors; the feature flags drive every delta):
//!
//! - the sandwich residual flow: the attention residual adds the NORMED
//!   projection, and the MLP block is wrapped in
//!   `pre_feedforward_layernorm` / `post_feedforward_layernorm`
//!   (`DenseFeatures::sandwich_norms`);
//! - per-head q/k RMSNorms (the offset flavor) between the projections and
//!   rope (`DenseFeatures::qk_norm`);
//! - the 6:1 sliding-window pattern (`sliding_window_pattern: 6`, window
//!   1024) — the generic pattern resolution covers it;
//! - the local/global rope split: sliding layers rotate at
//!   `rope_local_base_freq` (10K, unscaled) while the global layers rotate
//!   at `rope_theta` (1M) with the linear ×8 scaling — the decoder's
//!   `sliding_rope_theta` + `rope_params_for_layer` cover it;
//! - the HF wrapper tensor prefix `language_model.model` (the multimodal
//!   release nests the text stack under it; the vision tower rides the
//!   multimodal v2 capability, not this registration).

use super::native::decoder::GEMMA3_FEATURES;
use super::templates::gemma;
use super::{
    BackendLoader, ChatTemplate, Modality, ModelFamily, ModelRegistration,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use super::gemma_registration::gemma_native_loader;
#[cfg(feature = "vulkan")]
use super::gemma_registration::gemma_vulkan_loader;

/// Architecture names served by this registration; the generated
/// `ALL_ARCHITECTURES` index collects them at build time. The HF local
/// artifact is the multimodal wrapper — the text-only `Gemma3ForCausalLM`
/// naming joins when a text-only checkpoint is validated.
pub(crate) const ARCHITECTURES: &[&str] = &["Gemma3ForConditionalGeneration"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "gemma",
        render: gemma,
        header_renderer: None,
    },
    stop_markers: &["<end_of_turn>"],
    backends: model_backends(),
    family: Some(gemma3_family()),
    modality: Modality::TextOnly,
};

/// Backends registered for this architecture: the native mmap backend (real
/// Ant tiering) always, and Vulkan when compiled in. The Metal executor port
/// follows the mistral/qwen metal template when a macOS host is available.
const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    #[cfg(feature = "vulkan")]
    {
        &[
            ("native", BackendLoader::Native(gemma3_native)),
            ("vulkan", BackendLoader::Vulkan(gemma3_vulkan)),
        ]
    }
    #[cfg(not(feature = "vulkan"))]
    {
        &[("native", BackendLoader::Native(gemma3_native))]
    }
}

/// Native loader adapter: same machinery as the gemma family, this family's
/// constants (the registry hands the family in).
fn gemma3_native(
    model_dir: &Path,
    config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn super::ModelForward>, String> {
    gemma_native_loader(model_dir, config_bytes, raw_config, plan, family)
}

/// Vulkan loader adapter (the gemma executor; the gemma3 feature detection
/// keys off the config's `text_config.model_type`).
#[cfg(feature = "vulkan")]
fn gemma3_vulkan(
    weight_paths: &[std::path::PathBuf],
    config_bytes: &[u8],
    raw_config: Value,
    plan: &BTreeMap<String, String>,
) -> Result<Box<dyn super::ModelForward>, String> {
    gemma_vulkan_loader(weight_paths, config_bytes, raw_config, plan)
}

/// Family constants for the gemma3 text stack: offset RMSNorms, the
/// sqrt(hidden)-scaled embedding, GeGLU, tied embeddings, and the wrapper
/// tensor prefix.
const fn gemma3_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: true,
        profiles: &[(2560, 262208, 8, 4, 256)], // gemma-3-4b (head_dim 256)
        extra_config_json: "{\"hidden_act\":\"gelu_pytorch_tanh\"}",
        max_position_embeddings: Some(131072),
        unit_prefix: "language_model.model",
        moe_layout: super::native::decoder::MoEExpertLayout::MIXTRAL,
        features: GEMMA3_FEATURES,
    }
}
