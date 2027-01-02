//! Registration for `gemma4` — the gemma2/3 block topology with the MoE
//! delta arm (the 26B-A4B cup), the effective-MoE per-layer input arm (the
//! E4B/E2B cups), and the proportional rope (the rope resolver's
//! `Proportional` arm — the zero tail handles the non-rotary dims inside
//! the same rotate-half pass). The executor delegates to the gemma family's
//! loader (the feature flags drive every delta from the config).

use super::templates::gemma;
use super::{BackendLoader, ChatTemplate, Modality, ModelFamily, ModelRegistration};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use super::gemma_registration::gemma_native_loader;
#[cfg(feature = "vulkan")]
use super::gemma_registration::gemma_vulkan_loader;

/// Architecture names served by this registration; the generated
/// `ALL_ARCHITECTURES` index collects them at build time. The 12B-unified
/// omni arm (its own `gemma4_unified` model_type + the audio config) joins
/// when the audio domain fires — its text stack shares this registration's
/// family after the prefix probe confirms the tensor names.
pub(crate) const ARCHITECTURES: &[&str] = &["Gemma4ForConditionalGeneration"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "gemma",
        render: gemma,
        header_renderer: None,
    },
    stop_markers: &["<end_of_turn>"],
    backends: model_backends(),
    family: Some(gemma4_family()),
    modality: Modality::TextOnly,
};

/// The native backend (the MoE fused-expert matvecs are host-resident; the
/// GPU rows land with the catalog-dispatch port).
const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    &[("native", BackendLoader::Native(gemma4_native))]
}

/// Native loader adapter: the gemma family's machinery — the gemma4 deltas
/// key off the config's `enable_moe_block` / `hidden_size_per_layer_input` /
/// `v_norm_no_scale` / the proportional rope type.
fn gemma4_native(
    model_dir: &Path,
    config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn super::ModelForward>, String> {
    gemma_native_loader(model_dir, config_bytes, raw_config, plan, family)
}

/// Family constants for the gemma4 text stack: the offset norms, the
/// sqrt(hidden)-scaled embedding, GeGLU, untied embeddings, and the
/// wrapper tensor prefix `language_model.model` (the multimodal release,
/// same as gemma3). The 26B-A4B MoE cup's expert count resolves from the
/// config (`num_experts: 128`, `top_k_experts: 8`); the E-cups' per-layer
/// input width resolves from `hidden_size_per_layer_input`.
const fn gemma4_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: true,
        profiles: &[
            (2816, 262144, 16, 8, 256), // 26B-A4B (the MoE cup)
            (2560, 262144, 8, 2, 256),  // E4B (the effective-MoE cup)
        ],
        extra_config_json: "{\"hidden_act\":\"gelu_pytorch_tanh\"}",
        max_position_embeddings: Some(262144),
        unit_prefix: "language_model.model",
        moe_layout: super::native::decoder::MoEExpertLayout::QWEN3_MOE,
        features: super::native::decoder::GEMMA4_FEATURES,
    }
}
