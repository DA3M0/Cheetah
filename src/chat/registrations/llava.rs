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
use super::qwen2_registration::Qwen2Native;

/// The architecture names this registration serves (the generated
/// ALL_ARCHITECTURES index reads this per registration).
pub(crate) const ARCHITECTURES: &[&str] = REGISTRATION.architectures;
use super::templates::qwen;
use super::{BackendLoader, ChatTemplate, ModelRegistration, Modality};
use super::ModelForward;
#[cfg(feature = "image")]
use super::{AntTierControl, ImagePlacement};
use crate::chat::registry::{ImageTextSpec, ModelFamily};
#[cfg(feature = "image")]
use crate::chat::registry::KvSnapshot;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

/// The qwen2 family with the fused-checkpoint unit namespace: the language
/// side's units live under `language_model.model.` in the LLaVA
/// checkpoint — one prefix rewrite, everything else verbatim.
pub(crate) const fn llava_family() -> ModelFamily {
    let mut family = qwen2_family();
    family.unit_prefix = "language_model.model";
    family
}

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
    family: Some(llava_family()),
    modality: Modality::ImageText(SPEC),
};

const fn llava_backends() -> &'static [(&'static str, BackendLoader)] {
    #[cfg(feature = "image")]
    {
        &[("native", BackendLoader::Native(llava_native_loader))]
    }
    #[cfg(not(feature = "image"))]
    {
        // The feature OFF = the ENGINE is blind, not the model broken: the
        // declared model still loads as its TEXT self (the flattened
        // backbone config + the qwen2 runtime; the vision weights ride the
        // store unmapped-cost-free) and image requests get the clean
        // "capability not compiled in" error.
        &[("native", BackendLoader::Native(llava_text_loader))]
    }
}

/// The text-only loader for the declared model without the `image`
/// feature — the same flattened backbone config, no tower.
#[cfg(not(feature = "image"))]
fn llava_text_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    let flattened = flatten_text_config(raw_config);
    let ctx = crate::chat::native::ops::OpsToolbox::open(
        model_dir,
        &flattened,
        plan,
        family,
    )?;
    Ok(Box::new(Qwen2Native::new(ctx, family.unit_prefix)))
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

    fn image_spec(&self) -> Option<ImageTextSpec> {
        Some(self.spec)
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
                    .embedding_row_into_unit(
                        self.qwen.embed_unit,
                        tokens[token_index] as usize,
                        &mut row,
                    )?;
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
/// Flattens the fused llava config: `text_config` (the Qwen2 backbone's own
/// values) takes precedence over the wrapper's top-level defaults; the
/// wrapper-only keys (vision config, image token metadata) stay untouched.
fn flatten_text_config(raw: &Value) -> Value {
    let mut flat = raw.clone();
    if let (Some(top), Some(text)) = (flat.as_object_mut(), raw.get("text_config").and_then(|v| v.as_object())) {
        for (key, value) in text {
            top.insert(key.clone(), value.clone());
        }
    }
    flat
}

#[cfg(feature = "image")]
fn llava_native_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    // The fused llava config nests the backbone's parameters under
    // `text_config`, and the wrapper's own defaults at the top level
    // (tie_word_embeddings: false) would shadow the backbone's real values —
    // flatten with text_config taking precedence, so the toolbox/decoder
    // read a standard qwen2-shaped config.
    let flattened = flatten_text_config(raw_config);
    let ctx = crate::chat::native::ops::OpsToolbox::open(
        model_dir,
        &flattened,
        plan,
        family,
    )?;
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
        qwen: Qwen2Native::new(ctx, family.unit_prefix),
        tower,
        spec: SPEC,
    }))
}

/// The ultimate cross-check (Part E6): the COMPLETE llava forward — tower →
/// projector → scatter → qwen2 decoder — against the transformers fp32
/// reference over the same token stream and image
/// (parity/llava_full_logits_fixture.py). Env-gated: CHEETAH_TEST_LLAVA=1
/// with the fixture prefix (default /tmp/llava_full) and the prepared model
/// directory.
#[cfg(all(test, feature = "image"))]
mod full_model_parity {
    use super::*;

    #[test]
    fn image_forward_matches_transformers_logits() {
        if std::env::var("CHEETAH_TEST_LLAVA").is_err() {
            eprintln!("SKIP: CHEETAH_TEST_LLAVA not set — generate the fixture with parity/llava_full_logits_fixture.py and prepare the model first");
            return;
        }
        // The reference runs f32 KV; the engine's Q8-KV default is a
        // deliberate precision/memory trade — disable it here so the gate
        // measures fp32 accumulation-order noise, not the documented trade.
        // SAFETY: test-scoped process env mutation before any runtime loads
        // (same pattern as the native q8 forward test).
        unsafe { std::env::set_var("CHEETAH_KV_Q8", "0") };
        let prefix =
            std::env::var("CHEETAH_LLAVA_FIXTURE").unwrap_or_else(|_| "/tmp/llava_full".into());
        let dir = std::env::var("CHEETAH_LLAVA_MODEL")
            .unwrap_or_else(|_| "/home/benny/models/llava-ov-0.5b-prepared".into());

        // The fixture: pixels, token stream, reference logits.
        let read_f32 = |path: String| -> Vec<f32> {
            let raw = std::fs::read(&path).expect("read fixture file");
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let pixels = read_f32(format!("{prefix}.pixels"));
        let reference = read_f32(format!("{prefix}.logits"));
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{prefix}.meta.json")).unwrap())
                .unwrap();
        let tokens: Vec<u32> = meta["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let image_token = meta["image_token"].as_u64().unwrap() as u32;
        let span_start = tokens.iter().position(|t| *t == image_token).unwrap();

        // The runtime through the real loader path (prepared store + config
        // + family fallback; an empty plan = pure Ant defaults).
        let model_dir = std::path::Path::new(&dir);
        let config_bytes = std::fs::read(model_dir.join("config.json")).unwrap();
        let raw_config: Value = serde_json::from_slice(&config_bytes).unwrap();
        let plan = BTreeMap::new();
        let mut runtime = llava_native_loader(
            model_dir,
            &config_bytes,
            &raw_config,
            &plan,
            llava_family(),
        )
        .expect("load the prepared llava runtime");

        let logits = runtime
            .forward_with_images(
                &tokens,
                &[ImagePlacement {
                    start_idx: span_start,
                    grid_h: 27,
                    grid_w: 27,
                    pixels,
                }],
            )
            .expect("image forward");

        assert_eq!(logits.len(), reference.len(), "vocab width");
        let max_diff = logits
            .iter()
            .zip(&reference)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let argmax_rust = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let argmax_torch = reference
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        println!("full-model logits max|Δ| = {max_diff:.5} | argmax rust={argmax_rust} torch={argmax_torch}");
        assert_eq!(argmax_rust, argmax_torch, "greedy continuation must match");
        // f32-KV measured: 0.0017 — fp32 accumulation-order noise through 50
        // layers, the same magnitude as the tower-only parity. With the Q8-KV
        // default the deviation is 2.75 with the argmax still identical: the
        // documented 4× memory trade, tracked by the ppl quality column.
        assert!(
            max_diff < 1e-2,
            "logits deviation {max_diff} exceeds the fp32-order gate"
        );
    }
}

/// The end-to-end functional gate (feature-gated: it drives the image crate
/// and the engine entry, which only exist under the feature). The prepared
/// llava model through the ENGINE entry — preprocess → expand → splice →
/// generate — produces a finite, non-empty greedy description of a synthetic
/// image. The logits-level parity is the phase-4 test above; this one proves
/// the product pipeline.
#[cfg(all(test, feature = "image"))]
mod image_chat_e2e {
    #[test]
    fn image_chat_end_to_end() {
        if std::env::var("CHEETAH_TEST_LLAVA").is_err() {
            eprintln!("SKIP: CHEETAH_TEST_LLAVA not set");
            return;
        }
        use crate::chat::engine::{load_engine_with_progress, ChatMessage, TextSink};

        struct Collect(String);
        impl TextSink for Collect {
            fn push(&mut self, text: &str) -> Result<(), String> {
                self.0.push_str(text);
                Ok(())
            }
            fn capture_text(&self) -> bool {
                true
            }
        }

        let dir = std::env::var("CHEETAH_LLAVA_MODEL")
            .unwrap_or_else(|_| "/home/benny/models/llava-ov-0.5b-prepared".into());
        let engine = load_engine_with_progress(std::path::Path::new(&dir), None, 4096, None)
            .expect("load the prepared llava engine");

        // A synthetic image through the real encoding path.
        let buffer = image::Rgb32FImage::from_pixel(64, 64, image::Rgb([0.9, 0.3, 0.1]));
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb32F(buffer)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();

        let message = ChatMessage {
            role: "user".to_string(),
            content: "<image>Describe this picture.".to_string(),
        };
        let (tokens, _) = engine
            .prepare(&mut vec![message], None, 64)
            .expect("prepare the image turn");

        let options = crate::options::DEFAULT_CHAT_OPTIONS;
        let mut sink = Collect(String::new());
        let generation = engine
            .generate_image(
                &tokens,
                png.get_ref(),
                &options,
                &[],
                &mut sink,
                &std::collections::HashSet::new(),
            )
            .expect("image generation");
        assert!(generation.generated_tokens > 0, "tokens were generated");
        assert!(
            sink.0.chars().all(|c| c.is_whitespace() || !c.is_control()),
            "the emitted text is clean: {:?}",
            sink.0
        );
        println!("generated: {:?}", sink.0);
    }
}

#[cfg(not(feature = "image"))]
mod text_degradation {
    use super::{Modality, REGISTRATION};

    /// "不开就是纯文本": without the `image` feature the declared model
    /// still carries a native backend — it loads as its text self and image
    /// requests get the clean not-compiled-in error.
    #[test]
    fn feature_off_still_serves_text() {
        assert!(REGISTRATION.loader_for("native").is_some());
        assert!(matches!(
            REGISTRATION.modality,
            Modality::ImageText(_)
        ));
    }
}
