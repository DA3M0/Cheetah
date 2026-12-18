//! The LLaVA-OneVision registration — the `image` capability feature's first
//! model (Part E): SigLIP tower + two-linear projector over the EXISTING
//! Qwen2-0.5B decoder. The language side IS the qwen2 family verbatim (zero
//! decoder work); the vision side splices projected features into the
//! embedding stream wherever the tokens carry the image token id.
//!
//! Text-only builds keep the registration INERT per the L0 posture: the
//! declaration stays (plain data), the backends table empties, and lookups
//! get a clean "backend not compiled in" — never a silent fallback.

use super::qwen2_registration::qwen2_family;
#[cfg(feature = "image")]
use super::qwen2_registration::Qwen2Native;

/// The architecture names this registration serves (the generated
/// ALL_ARCHITECTURES index reads this per registration).
pub(crate) const ARCHITECTURES: &[&str] = REGISTRATION.architectures;
use super::templates::qwen;
use super::{BackendLoader, ChatTemplate, ModelRegistration, Modality};
#[cfg(feature = "image")]
use super::{AntTierControl, ImagePlacement, ModelForward};
use crate::chat::registry::ImageTextSpec;
#[cfg(feature = "image")]
use crate::chat::registry::{KvSnapshot, ModelFamily};
#[cfg(feature = "image")]
use serde_json::Value;
#[cfg(feature = "image")]
use std::collections::BTreeMap;
#[cfg(feature = "image")]
use std::path::Path;

/// The declared vision wiring, read from the downloaded checkpoint's config
/// (2026-12-18): vision_feature_layer = -1 with select strategy 'full' (no
/// CLS in this checkpoint → 729 projector tokens), image_token_index
/// 151646, SigLIP-SO400M @384 (patch 14, hidden 1152), Qwen2-0.5B backbone
/// (896 hidden). Normalization per the SigLIP convention.
const SPEC: ImageTextSpec = ImageTextSpec {
    patch_size: 14,
    image_size: 384,
    vision_hidden_size: 1152,
    vision_feature_layer: -1,
    image_token_id: 151646,
    projector_output: 896,
    norm_mean: [0.5, 0.5, 0.5],
    norm_std: [0.5, 0.5, 0.5],
};

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: &["LlavaOnevisionForConditionalGeneration", "llava-onevision"],
    chat_template: ChatTemplate {
        id: "qwen",
        render: qwen,
        header_renderer: None,
    },
    stop_markers: &["<|im_end|>"],
    backends: llava_backends(),
    family: Some(qwen2_family()),
    modality: Modality::ImageText(SPEC),
};

const fn llava_backends() -> &'static [(&'static str, BackendLoader)] {
    #[cfg(feature = "image")]
    {
        &[("native", BackendLoader::Native(llava_native_loader))]
    }
    #[cfg(not(feature = "image"))]
    {
        &[]
    }
}

/// The image-text runtime: the qwen2 decoder runtime (owning KV + Ant) plus
/// the tower. Text forwards delegate untouched; image forwards splice.
#[cfg(feature = "image")]
#[derive(Clone)]
struct LlavaNative {
    qwen: Qwen2Native,
    tower: crate::chat::image::tower::SiglipTower,
    spec: ImageTextSpec,
}

#[cfg(feature = "image")]
impl LlavaNative {
    /// Projects one image span's pixels through tower + projector —
    /// `[grid², projector_output]`, the rows that replace the image-token
    /// embedding lookups.
    fn project_image(&mut self, pixels: &[f32], count: usize) -> Result<Vec<f32>, String> {
        let hidden_states = self.tower.forward(pixels, self.spec.image_size);
        let projected = self.tower.project(&hidden_states, count);
        Ok(projected)
    }
}

#[cfg(feature = "image")]
impl ModelForward for LlavaNative {
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.qwen.forward(tokens, offset)
    }

    /// The splice (Part E1.2): tower → projector → masked-scatter into the
    /// embedding stream, then the qwen2 decoder over the embedded stream.
    /// Image-token spans take their stream positions (no rope, no KV
    /// special-casing — LLaVA semantics).
    fn forward_with_images(
        &mut self,
        tokens: &[u32],
        images: &[ImagePlacement],
    ) -> Result<Vec<f32>, String> {
        let hidden = self.qwen.cfg.hidden_size;
        let mut stream: Vec<f32> = Vec::with_capacity(tokens.len() * hidden);
        let mut row = vec![0f32; hidden];
        let mut placement_index = 0usize;
        let mut token_index = 0usize;
        while token_index < tokens.len() {
            if placement_index < images.len() && images[placement_index].start_idx == token_index
            {
                let placement = &images[placement_index];
                let count = placement.grid_h * placement.grid_w;
                if tokens[token_index] != self.spec.image_token_id {
                    return Err(format!(
                        "image span at {} does not start at the image token {}",
                        token_index, self.spec.image_token_id
                    ));
                }
                if token_index + count > tokens.len() {
                    return Err("image span overruns the token stream".to_string());
                }
                let features = self.project_image(&placement.pixels, count)?;
                stream.extend_from_slice(&features);
                token_index += count;
                placement_index += 1;
            } else {
                self.qwen
                    .ctx
                    .embedding_row_into(tokens[token_index] as usize, &mut row)?;
                stream.extend_from_slice(&row);
                token_index += 1;
            }
        }
        if placement_index != images.len() {
            return Err("an image placement did not land in the token stream".to_string());
        }
        self.qwen
            .forward_embedded(&stream, 0, crate::chat::native::ops::prefill_chunk_size())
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

/// Native backend loader: the qwen2 decoder runtime (store + config +
/// Ant plan through the shared toolbox path) plus the tower, whose weights
/// ride the same prepared store as ordinary units (Ant tiers them).
#[cfg(feature = "image")]
fn llava_native_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    let ctx = crate::chat::native::ops::OpsToolbox::open(model_dir, raw_config, plan, family)?;
    let tower = crate::chat::image::tower::SiglipTower::load(&|name| {
        ctx.store().slice(name).ok().map(|(bytes, dtype, _)| {
            let label = match dtype {
                crate::chat::native::store::WeightDType::F16 => "f16",
                crate::chat::native::store::WeightDType::Bf16 => "bf16",
                crate::chat::native::store::WeightDType::F32 => "f32",
            };
            (label, bytes.to_vec())
        })
    });
    Ok(Box::new(LlavaNative {
        qwen: Qwen2Native::new(ctx),
        tower,
        spec: SPEC,
    }))
}
