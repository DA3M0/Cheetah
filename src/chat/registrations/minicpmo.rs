//! Registration for `minicpmo` — the MiniCPM-o 5.5 omni wrapper over the
//! `qwen3_5_moe_text` core (the sweep's T0 rider): the hybrid KDA/full
//! hybrid + the 256×8 MoE, byte-identical to the `qwen3_5_moe`
//! registration. The deltas are all wrapper-level:
//!
//! - the tensor prefix `llm.model` (the omni stack nests the language
//!   model under `llm.`, with the audio encoder `apm` and the TTS head as
//!   sibling towers — the omni arms ride the audio domain, not this
//!   registration);
//! - untied embeddings (the `llm.lm_head.weight` unit is present);
//! - the vocab cut 248168 (vs the Qwen3.6's 248320);
//! - no MTP units in the released checkpoint (the config declares
//!   `mtp_num_hidden_layers: 1` but the weights omit them — the MTP
//!   auto-wiring probe returns none, the plain loop runs).
//!
//! The MoE/KDA machinery reuses the qwen3_5_moe registration's executor
//! (the loader delegates; the config drives every delta). Validation:
//! Tier 2 by scale (the ~28GB bf16 checkpoint shard-loads) once a local
//! copy exists; the conventions are locked by the shared modeling source.

use super::templates::qwen;
use super::{BackendLoader, ChatTemplate, Modality, ModelFamily, ModelRegistration};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use super::qwen3_5_moe_registration::qwen3_5_moe_native;

/// Architecture names served by this registration.
pub(crate) const ARCHITECTURES: &[&str] = &["MiniCPMO"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "minicpmo",
        render: qwen,
        header_renderer: None,
    },
    stop_markers: &["<|im_end|>"],
    backends: model_backends(),
    family: Some(minicpmo_family()),
    modality: Modality::TextOnly,
};

/// The native backend (the fused-expert matvecs are host-resident; the GPU
/// rows land with the catalog-dispatch port, mirroring the qwen3_5 note).
const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    &[("native", BackendLoader::Native(minicpmo_native))]
}

/// Native loader adapter: the qwen3_5_moe hybrid executor — the family
/// constants (the wrapper prefix, untied embeddings, the vocab cut) drive
/// every delta.
fn minicpmo_native(
    model_dir: &Path,
    config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn super::ModelForward>, String> {
    qwen3_5_moe_native(model_dir, config_bytes, raw_config, plan, family)
}

/// Family constants for the MiniCPM-o 5.5 text stack.
const fn minicpmo_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: false,
        profiles: &[(2048, 248168, 16, 2, 256)], // MiniCPM-o 5.5
        extra_config_json: "",
        max_position_embeddings: Some(262144),
        unit_prefix: "llm.model",
        moe_layout: super::native::decoder::MoEExpertLayout::QWEN3_MOE,
        features: super::native::decoder::LLAMA_BASELINE,
    }
}
