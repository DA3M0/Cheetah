//! The model registry: the backend-agnostic runtime boundary, the
//! declarative registration types, and the derived lookups.
//!
//! Every file in `src/chat/registrations/` declares one family's capability
//! (architectures, chat template, stop markers, backends, family constants)
//! AND the family's forward assemblies: the registration implements
//! `ModelForward` by composing the backend toolboxes (native:
//! `chat::native::ops::OpsToolbox`; vulkan: `chat::vulkan` executors) in the
//! order its architecture prescribes. build.rs collects the declarative
//! entries into the generated `REGISTRY` (included in `chat/mod.rs`, so the
//! `<family>_registration` modules are children of `chat`) and every runtime
//! lookup derives from that table — adding a family is adding a registration
//! file, no table edits and no core-code branches.

use crate::color::{self, Color};
use serde_json::Value;
use std::path::PathBuf;

/// Backend device descriptor for engine bookkeeping and backend dispatch.
/// Host-resident backends (the native mmap backend, the Vulkan
/// executor) run against the CPU device; real accelerator handles live inside
/// backend executors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Device {
    Cpu,
}

#[derive(Clone, Copy)]
pub(crate) struct ChatTemplate {
    pub(super) id: &'static str,
    pub(super) render: PromptRenderer,
    pub(super) header_renderer: Option<PromptRenderer>,
}

pub(crate) type PromptRenderer = fn(&[super::ChatMessage], Option<&str>) -> String;

/// The backend-agnostic inference boundary: every model family's forward
/// assembly implements this trait, and the engine (plus the registry's
/// `BackendLoader` table) only ever sees `Box<dyn ModelForward>`. The trait
/// carries no backend types and no family types — control flow vs. operators
/// split — so a model's layer stacking lives in its registration file and
/// the main program stays family-free.
/// A captured KV cache state: per-layer key/value rows in the backend's own
/// cache layout, covering `positions` absolute positions. Produced by
/// [`ModelForward::kv_snapshot`] right after a prefill; consumed by
/// [`ModelForward::restore_kv_prefix`] so a later prompt sharing that token
/// prefix skips its re-prefill.
///
/// The snapshot keeps the backend's storage precision: f32 backends fill
/// `kv_k`/`kv_v`, while a Q8 KV cache fills `q8` (int8 codes plus per-head
/// scales) and leaves the f32 vectors empty. Keeping the quantized form in
/// the snapshot makes prefix-cache memory track the live cache instead of
/// silently inflating back to f32.
pub(crate) struct KvSnapshot {
    /// Number of absolute positions the captured rows cover.
    pub(crate) positions: usize,
    /// Per-layer absolute position of the oldest captured row. Full-attention
    /// layers (and unpruned window layers) capture 0; a pruned sliding-window
    /// layer captures its live floor — the rows below it are dead (never read
    /// again) and are not carried.
    pub(crate) starts: Vec<usize>,
    /// The smallest `positions` any valid restore may request: below it, a
    /// pruned window layer's continuation would read rows the snapshot does
    /// not carry. 0 when every layer captured from position 0 (f32-only
    /// models, short prefills). The prefix cache filters its hits with this.
    pub(crate) min_restore_keep: usize,
    /// Per-layer key rows, backend-native layout (f32 storage) — the LIVE
    /// span `[starts[layer], positions)` per layer.
    pub(crate) kv_k: Vec<Vec<f32>>,
    /// Per-layer value rows, backend-native layout (f32 storage).
    pub(crate) kv_v: Vec<Vec<f32>>,
    /// Quantized KV storage when the backend cache ran in Q8 mode.
    pub(crate) q8: Option<QuantizedKvSnapshot>,
}

/// Q8 KV storage captured for every layer: one int8 code per element plus
/// one f32 scale per `(position, kv_head)`. Rows are the LIVE span
/// `[starts[layer], positions)` per layer, mirroring the f32 snapshot.
pub(crate) struct QuantizedKvSnapshot {
    /// Per-layer absolute position of the oldest captured row.
    pub(crate) starts: Vec<usize>,
    /// Per-layer key rows.
    pub(crate) kv_k: Vec<QuantizedKvLayer>,
    /// Per-layer value rows.
    pub(crate) kv_v: Vec<QuantizedKvLayer>,
}

/// One layer's quantized KV rows, in the native cache layout:
/// `codes[position * kv_heads * head_dim + head * head_dim + dim]` and
/// `scales[position * kv_heads + head]`.
pub(crate) struct QuantizedKvLayer {
    /// Signed int8 codes, one per element.
    pub(crate) codes: Vec<i8>,
    /// One f32 scale per `(position, head)`.
    pub(crate) scales: Vec<f32>,
}

impl KvSnapshot {
    /// Bytes the snapshot actually holds, used by the engine's prefix-cache
    /// budget. Quantized snapshots count the int8 payload plus the scale head
    /// rather than a dequantized f32 copy.
    pub(crate) fn storage_bytes(&self) -> usize {
        if let Some(q8) = &self.q8 {
            return q8
                .kv_k
                .iter()
                .chain(q8.kv_v.iter())
                .map(|layer| layer.codes.len() + layer.scales.len() * std::mem::size_of::<f32>())
                .sum();
        }
        self.kv_k
            .iter()
            .chain(self.kv_v.iter())
            .map(|layer| layer.len() * std::mem::size_of::<f32>())
            .sum()
    }
}

pub(crate) trait ModelForward: ModelForwardClone + Send {
    /// Run the model over `tokens` starting at absolute position `offset` and
    /// return the logits of the final position. Backend-agnostic inference boundary.
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String>;

    /// The declared vision wiring, when this model declares the image
    /// capability — the engine reads it to drive preprocessing (Part E1.3:
    /// parameters are data) and token-span expansion.
    #[allow(dead_code)] // consumed by the engine image entry (L3 product surface)
    fn image_spec(&self) -> Option<ImageTextSpec> {
        None
    }

    /// The image-text forward (Part E1.2): `tokens` marks image spans with
    /// the model's image token id; each placement carries the span's
    /// engine-preprocessed pixels. Default: a clean error — only declared
    /// image-text families implement it ("capability not declared" vs "not
    /// compiled in" is the engine's distinction, per CAPABILITIES.md §2).
    #[allow(dead_code)] // consumed by the serve image-part gating (L3 product surface)
    fn forward_with_images(
        &mut self,
        tokens: &[u32],
        images: &[ImagePlacement],
    ) -> Result<Vec<f32>, String> {
        let _ = (tokens, images);
        Err("this model does not declare the image capability".to_string())
    }
    /// The target's own MTP draft block (2.1.2): the auto-wiring probe —
    /// `Some` when the checkpoint ships the `mtp.*` units and the family
    /// implemented the draft executor. Default: none (the plain families).
    /// Gated behind the speculative capability (the draft executor lives in
    /// the same module as the trained head).
    #[cfg(feature = "speculative")]
    fn mtp_draft(
        &self,
    ) -> Option<std::sync::Arc<std::sync::Mutex<crate::chat::draft_head::MtpDraftExecutor>>>
    {
        None
    }

    /// Drops the runtime's KV state between generations.
    fn clear_cache(&mut self);
    /// Backend label for the startup banner and log lines.
    fn device_name(&self) -> &'static str;
    /// Captures the runtime's KV state for cross-generation prefix reuse.
    /// `None` on backends without a reusable snapshot — the engine's prefix
    /// cache stays disabled for them and every prompt prefills in full.
    fn kv_snapshot(&self) -> Option<KvSnapshot> {
        None
    }
    /// Restores the first `positions` positions of `snapshot` into this
    /// runtime's empty KV cache. `false` when the backend cannot restore, in
    /// which case the caller falls back to a full prefill. Restoring must
    /// leave the runtime bit-exact-equivalent to having prefilled those
    /// tokens itself (see the decoder KV-continuation tests).
    fn restore_kv_prefix(&mut self, snapshot: &KvSnapshot, positions: usize) -> bool {
        let _ = (snapshot, positions);
        false
    }
    /// Drops this runtime's KV rows beyond `positions` (the
    /// speculative-decoding rollback: the verify round appended the whole
    /// drafted span; only the accepted prefix survives). `false` when the
    /// backend cannot truncate — the speculative path is unavailable and
    /// the engine stays on the plain decode loop.
    #[allow(dead_code)] // speculative capability (beta)
    fn kv_truncate(&mut self, positions: usize) -> bool {
        let _ = positions;
        false
    }
    /// The speculative-verification forward (L6): run `tokens` (the drafted
    /// span) at `offset` and return the FLATTENED per-position logits
    /// `[tokens.len(), vocab]` — row j is the distribution for the position
    /// AFTER input j, which is what verifies drafted token j+1. The span's
    /// KV rows all append (the caller truncates to the accepted prefix).
    /// Default: a clean error — the speculative path gates on this.
    #[allow(dead_code)] // speculative capability (beta)
    fn forward_verify(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        let _ = (tokens, offset);
        Err("this backend does not support the speculative verification forward".to_string())
    }
    /// The verify with the hidden-state exposure (2.0, the draft head's
    /// loop): the flattened per-position logits AND the flattened
    /// per-position PRE-final-norm hiddens in one pass — the acceptance
    /// scoring and the next draft round's input from a single forward.
    /// The default: unsupported.
    #[allow(dead_code)] // speculative capability (beta)
    fn forward_verify_with_hidden(
        &mut self,
        tokens: &[u32],
        offset: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let _ = (tokens, offset);
        Err(
            "this backend does not support the verify-with-hidden forward (the draft head needs a native executor that implements it)"
                .to_string(),
        )
    }
    /// One embedding row from the target's table (the draft head's chain
    /// input: each drafted token's embedding pairs with the state's
    /// hidden). The default: unsupported.
    #[allow(dead_code)] // speculative capability (beta)
    fn embedding_row(&mut self, token: usize) -> Result<Vec<f32>, String> {
        let _ = token;
        Err(
            "this backend does not expose embedding rows (the draft head needs a native executor that implements it)"
                .to_string(),
        )
    }
    /// The lm head over a GIVEN pre-norm hidden: the draft head's output
    /// scoring (the head approximates the next pre-norm hidden; the
    /// target's norm + lm head produce the draft distribution). The
    /// default: unsupported.
    #[allow(dead_code)] // speculative capability (beta)
    fn lm_head_score(&mut self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        let _ = hidden;
        Err(
            "this backend does not expose the lm-head scoring (the draft head needs a native executor that implements it)"
                .to_string(),
        )
    }
    /// The pre-final-norm hidden state of the LAST position — the draft
    /// head's input (2.0). The default: unsupported (the draft head needs
    /// a native executor that implements it).
    #[allow(dead_code)] // speculative capability (beta)
    fn forward_last_hidden(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        let _ = (tokens, offset);
        Err(
            "this backend does not expose the last hidden state (the draft head needs a native executor that implements it)"
                .to_string(),
        )
    }
    /// Ant: real tier transitions on backends that own mmap-backed weights
    /// (the native CPU backend); host-resident backends report None.
    fn as_ant_tier_control(&mut self) -> Option<&mut dyn AntTierControl> {
        None
    }
}

/// Ant: tier mutations that act on real memory pages, not just bookkeeping.
pub(crate) trait AntTierControl {
    /// Faults one unit's pages back into the resident set; the bool reports whether the units manifest knows the unit.
    fn page_in_unit(&mut self, unit_id: &str, tier: i32) -> bool;
    /// Drops one unit's pages to the disk tier; the bool reports whether the units manifest knows the unit.
    fn evict_unit(&mut self, unit_id: &str) -> bool;
}

pub(crate) trait ModelForwardClone {
    /// Blanket impl: any `ModelForward + Clone + 'static` type can be duplicated
    /// through the trait object, which is what makes `Box<dyn ModelForward>`
    /// clonable for the engine's per-generation clone.
    fn clone_box(&self) -> Box<dyn ModelForward>;
}

impl<T> ModelForwardClone for T
where
    T: ModelForward + Clone + 'static,
{
    /// The dyn-side entry the `Clone for Box<dyn ModelForward>` impl forwards to.
    fn clone_box(&self) -> Box<dyn ModelForward> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn ModelForward> {
    /// Clones the boxed runtime via [`ModelForwardClone::clone_box`].
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// One inference backend implementation per architecture. Backend capability
/// is resolved by architecture name through the derived lookups below;
/// selection happens by backend name.
#[derive(Clone, Copy)]
pub(crate) enum BackendLoader {
    /// Vulkan compute path: receives the aligned shard paths. Only built when
    /// the `vulkan` feature is compiled in (`vulkan_loader_for_architecture`).
    #[allow(dead_code)]
    Vulkan(
        fn(
            &[PathBuf],
            &[u8],
            Value,
            &std::collections::BTreeMap<String, String>,
        ) -> Result<Box<dyn ModelForward>, String>,
    ),
    /// Metal compute path (2.1.0 Wave 2): the same shard-aligned contract as
    /// the Vulkan loader, macOS + the `metal` feature only
    /// (`metal_loader_for_architecture`).
    #[allow(dead_code)]
    Metal(
        fn(
            &[PathBuf],
            &[u8],
            Value,
            &std::collections::BTreeMap<String, String>,
        ) -> Result<Box<dyn ModelForward>, String>,
    ),
    /// Native mmap + Ant tiering: receives the prepared model directory, the
    /// resolved residency plan, and the family constants for parameter
    /// fallbacks.
    Native(
        fn(
            &std::path::Path,
            &[u8],
            &Value,
            &std::collections::BTreeMap<String, String>,
            ModelFamily,
        ) -> Result<Box<dyn ModelForward>, String>,
    ),
}

/// Family-level inference constants for a model family: used as fallbacks when
/// the model directory does not carry them (missing or incomplete
/// config.json), keeping the native backend independent of directory
/// completeness.
#[derive(Clone, Copy)]
pub(crate) struct ModelFamily {
    /// Unit-name prefix for the decoder stack: `"model"` for every
    /// single-model checkpoint, `"model.language_model"` for VL wrappers
    /// whose language backbone is nested (Qwen3.5).
    pub(super) unit_prefix: &'static str,
    pub(super) rope_theta: f64,
    pub(super) rms_norm_eps: f64,
    pub(super) tie_word_embeddings: bool,
    /// Known size profiles for this family, keyed by `(hidden_size, vocab_size)`:
    /// `(q_heads, kv_heads, head_dim)`. The q/kv/head-dim split cannot be
    /// derived from tensor shapes alone (and hidden size alone can be ambiguous
    /// within a family), so it is declared here.
    pub(super) profiles: &'static [(usize, usize, usize, usize, usize)],
    /// Family-specific config.json fields
    /// require (e.g. hidden_act / sliding_window), merged into a synthesized
    /// config when the model directory has none. Empty JSON object or "" = none.
    pub(super) extra_config_json: &'static str,
    /// Family-level default context length (`max_position_embeddings`). `None`
    /// means the family declares no default; config.json / the units manifest
    /// then govern (with a generic fallback in the engine).
    pub(super) max_position_embeddings: Option<usize>,
    /// Sparse-MoE expert naming layout for this family (Mixtral-compatible
    /// defaults). Drives router + expert weight slicing so the native forward
    /// never hardcodes one architecture's naming.
    pub(super) moe_layout: crate::chat::native::decoder::MoEExpertLayout,
    /// Dense-architecture deltas over the llama-shaped baseline (norm kind,
    /// activation, projection naming, residual topology, partial rope) for the
    /// native config resolution.
    pub(super) features: crate::chat::native::decoder::DenseFeatures,
}

impl ModelFamily {
    /// Looks up the family's `(q_heads, kv_heads, head_dim)` profile for a known
    /// `(hidden_size, vocab_size)` pair; the vocab key disambiguates families
    /// that share one hidden size (llama2-7B MHA vs llama3-8B GQA).
    pub(super) fn profile_for(
        &self,
        hidden_size: usize,
        vocab_size: usize,
    ) -> Option<(usize, usize, usize)> {
        self.profiles
            .iter()
            .find(|(hidden, vocab, _, _, _)| *hidden == hidden_size && *vocab == vocab_size)
            .map(|(_, _, q_heads, kv_heads, head_dim)| (*q_heads, *kv_heads, *head_dim))
    }
}

/// One declarative model registration: what a family serves (architecture
/// names, chat template, stop markers), which backends back it, and the
/// family constants for native parameter fallbacks. Entries live in
/// `src/chat/registrations/<family>.rs` — each file also hosts that family's
/// runtime forward assemblies (the `ModelForward` implementations the
/// backend loader functions construct); build.rs assembles the declarative
/// constants into `REGISTRY` (generated in `chat/mod.rs`).
#[derive(Clone, Copy)]
pub(crate) struct ModelRegistration {
    /// Architecture names this registration serves (`Qwen2ForCausalLM` and
    /// `qwen2` style names alike; lookups normalize case + suffix).
    pub(super) architectures: &'static [&'static str],
    pub(super) chat_template: ChatTemplate,
    /// Generation stop markers for this family.
    pub(super) stop_markers: &'static [&'static str],
    /// Backend loaders keyed by backend name (`native`, `vulkan`), in
    /// declared order — the order `registered_backend_names` reports.
    pub(super) backends: &'static [(&'static str, BackendLoader)],
    /// Family constants for the native backend's parameter fallback chain;
    /// `None` for families the native backend does not serve.
    pub(super) family: Option<ModelFamily>,
    /// The declared modality (Part E1): text-only is the default posture; an
    /// image-text model declares the vision capability here. Read by the
    /// serve image-part gating (L3 product surface); declaration-first until
    /// then.
    #[allow(dead_code)]
    pub(super) modality: Modality,
}

/// The modality declaration (Part E1 / CAPABILITIES.md §2): text-only is the
/// default posture; declared capabilities opt in per model. This enum is
/// plain data — the capability CODE (tower, preprocessing, serve parts)
/// lives behind the `image` cargo feature, so a declaration without the
/// feature still gets clean "capability not compiled in" errors.
#[allow(dead_code)] // ImageTextSpec data is consumed by the image-feature code
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Modality {
    /// Pure text in, text out (every built-in registration today).
    TextOnly,
    /// Image-text: the tower + projector ride the `image` feature.
    ImageText(ImageTextSpec),
}

/// The vision wiring an image-text declaration carries: engine-side
/// preprocessing parameters and family-side tower routing (Part E1.3).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ImageTextSpec {
    /// SigLIP patch size in pixels (14 for SO400M).
    pub(crate) patch_size: usize,
    /// Base-resolution side in pixels (384 → 27×27 grid → 729 image tokens).
    pub(crate) image_size: usize,
    /// SigLIP hidden width (1152 for SO400M).
    pub(crate) vision_hidden_size: usize,
    /// Which tower hidden state feeds the projector (LLaVA-OneVision:
    /// -1, the last layer; select strategy 'full' keeps the CLS token, so
    /// the projector sees `grid² + 1` tokens).
    pub(crate) vision_feature_layer: i32,
    /// Token id marking image-token positions in the input stream (the
    /// config's `image_token_index`; 151646 for LLaVA-OneVision).
    pub(crate) image_token_id: u32,
    /// Language-model hidden width the projector outputs (896 for the
    /// Qwen2-0.5B backbone).
    pub(crate) projector_output: usize,
    /// Channel mean for preprocessing (SigLIP convention).
    pub(crate) norm_mean: [f32; 3],
    /// Channel std for preprocessing (SigLIP convention).
    pub(crate) norm_std: [f32; 3],
}

/// One image span inside a `forward_with_images` call: where its image
/// tokens sit in the token stream, the patch grid, and the standardized
/// pixel tensor the engine's preprocessing produced (Part E1.3 — the family
/// receives tensors, preprocessing code is platform).
/// Declaration-first: the fields are read by the llava splice (under the
/// `image` feature) and the engine's image-part gating (L3 product surface).
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct ImagePlacement {
    /// Index in `tokens` where this image's image-tokens begin; the span
    /// runs `grid_h * grid_w` tokens from there.
    pub(crate) start_idx: usize,
    pub(crate) grid_h: usize,
    pub(crate) grid_w: usize,
    /// Channel-first `[3, image_size, image_size]` f32 pixels.
    pub(crate) pixels: Vec<f32>,
}

/// Whether a modality declares the vision capability.
#[allow(dead_code)]
pub(crate) fn declares_vision(modality: &Modality) -> bool {
    matches!(modality, Modality::ImageText(_))
}

#[cfg(test)]
mod modality_invariants {
    use super::*;

    /// Text-only is the DEFAULT posture for the built-in text families; the
    /// ONLY declared image-text registration is LLaVA (the `image`
    /// feature's first model). The exception list is itself the assertion:
    /// an accidental modality change on any family trips this test.
    #[test]
    fn builtin_registrations_declare_the_expected_modality() {
        const IMAGE_TEXT: &[&str] = &["LlavaOnevisionForConditionalGeneration"];
        for registration in crate::chat::REGISTRY {
            let declared = matches!(registration.modality, Modality::ImageText(_));
            let expected = IMAGE_TEXT.contains(&registration.architectures[0]);
            assert_eq!(
                declared, expected,
                "{} modality deviates from the declaration table",
                registration.architectures[0]
            );
        }
    }

    /// The vision flag follows the declaration, not the feature.
    #[test]
    fn vision_flag_follows_the_modality() {
        assert!(!declares_vision(&Modality::TextOnly));
        let spec = ImageTextSpec {
            patch_size: 14,
            image_size: 384,
            vision_hidden_size: 1152,
            vision_feature_layer: -1,
            image_token_id: 151646,
            projector_output: 896,
            norm_mean: [0.5, 0.5, 0.5],
            norm_std: [0.5, 0.5, 0.5],
        };
        assert!(declares_vision(&Modality::ImageText(spec)));
    }
}

impl ModelRegistration {
    /// Whether this registration serves the architecture name (normalized:
    /// case-insensitive, `ForCausalLM` suffix stripped on both sides).
    pub(super) fn serves(&self, architecture: &str) -> bool {
        let normalized = normalize_architecture(architecture);
        self.architectures
            .iter()
            .any(|name| normalize_architecture(name) == normalized)
    }

    /// Backend loader by name, case-insensitive.
    pub(super) fn loader_for(&self, backend: &str) -> Option<BackendLoader> {
        self.backends
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(backend))
            .map(|(_, loader)| *loader)
    }

    /// Registered backend names, in declared order.
    pub(super) fn backend_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.backends.iter().map(|(name, _)| *name)
    }
}

// ---------------------------------------------------------------------------
// Derived lookups — all of these derive from the generated REGISTRY; none of
// them hardcode family data.
// ---------------------------------------------------------------------------

/// The declarative registration serving an architecture name (normalized:
/// case-insensitive, `ForCausalLM` suffix stripped), or a listing error.
pub(crate) fn registration_for_architecture(
    architecture: &str,
) -> Result<&'static ModelRegistration, String> {
    super::REGISTRY
        .iter()
        .find(|registration| registration.serves(architecture))
        .copied()
        .ok_or_else(|| {
            let registered: Vec<&str> = super::ALL_ARCHITECTURES
                .iter()
                .flat_map(|names| names.iter().copied())
                .collect();
            format!(
                "Architecture '{architecture}' is not registered; registered families: {registered:?}."
            )
        })
}

/// Architectures served by the Vulkan compute path, derived from the
/// declarative registrations — every registration that carries a Vulkan
/// loader. Test-support view for the vulkan-gated capability tests; the
/// native side asserts capability through `backend_loader_for_architecture`
/// directly.
#[cfg(all(test, feature = "vulkan"))]
pub(super) fn vulkan_backends() -> Vec<&'static str> {
    architectures_serving("vulkan")
}

/// Shared derivation behind the test-support listing view.
#[cfg(all(test, feature = "vulkan"))]
fn architectures_serving(backend: &str) -> Vec<&'static str> {
    super::REGISTRY
        .iter()
        .filter(|registration| registration.loader_for(backend).is_some())
        .flat_map(|registration| registration.architectures.iter().copied())
        .collect()
}

/// Bool probe used by the Vulkan capability tests and the fallback check in
/// `load_vulkan_or_fallback`.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
fn architecture_has_backend(architecture: &str, backend: &str) -> bool {
    registration_for_architecture(architecture)
        .map(|registration| registration.loader_for(backend).is_some())
        .unwrap_or(false)
}

/// Lowercase and strip the `ForCausalLM` suffix so `Qwen2ForCausalLM` and
/// `qwen2` resolve to the same architecture identity.
pub(super) fn normalize_architecture(architecture: &str) -> String {
    let mut normalized = architecture.to_lowercase();
    if let Some(stripped) = normalized.strip_suffix("forcausallm") {
        normalized = stripped.to_string();
    }
    normalized
}

/// Backend names registered for an architecture, in the registration's
/// declared order (e.g. `["native", "vulkan"]`).
pub(crate) fn registered_backends(architecture: &str) -> Vec<&'static str> {
    registration_for_architecture(architecture)
        .map(|registration| registration.backend_names().collect())
        .unwrap_or_default()
}

/// Loader-table probe: returns one backend's loader function for an
/// architecture, straight from the generated REGISTRY.
pub(crate) fn backend_loader_for_architecture(
    architecture: &str,
    backend: &str,
) -> Option<BackendLoader> {
    registration_for_architecture(architecture)
        .ok()
        .and_then(|registration| registration.loader_for(backend))
}

/// Family constants for a native backend family, from the registration file.
pub(crate) fn family_for_architecture(architecture: &str) -> Option<ModelFamily> {
    registration_for_architecture(architecture)
        .ok()
        .and_then(|registration| registration.family)
}

/// Chat prompt renderer resolved from the architecture name through the
/// declarative registrations (init-time metadata keys prompt families by
/// architecture).
pub(crate) fn chat_template_for_architecture(architecture: &str) -> Option<ChatTemplate> {
    registration_for_architecture(architecture)
        .ok()
        .map(|registration| registration.chat_template)
}

/// Stop marker token names resolved from the architecture name through the
/// declarative registrations; an unknown architecture stops on nothing.
pub(crate) fn stop_markers_for_architecture(architecture: &str) -> &'static [&'static str] {
    registration_for_architecture(architecture)
        .map(|registration| registration.stop_markers)
        .unwrap_or(&[])
}

/// The `CHEETAH_DEVICE` dispatch entry: `cpu` surfaces the native-backend
/// guidance error (no other CPU backend exists), `vulkan` delegates to
/// `load_vulkan_or_fallback`.
pub(crate) fn load_model(
    weight_paths: &[PathBuf],
    config_bytes: &[u8],
    raw_config: Value,
    architecture: &str,
    plan: &std::collections::BTreeMap<String, String>,
) -> Result<(Device, Box<dyn ModelForward>), String> {
    let selected = std::env::var("CHEETAH_DEVICE").unwrap_or_else(|_| "cpu".into());
    let selected_lower = selected.to_lowercase();
    let registration = BACKENDS
        .iter()
        .find(|registration| registration.name == selected_lower)
        .ok_or_else(|| format!("Unsupported CHEETAH_DEVICE '{selected}'; choose cpu or vulkan."))?;

    match registration.backend {
        Backend::Native => Err(no_native_backend_message(architecture)),
        Backend::Vulkan => {
            load_vulkan_or_fallback(weight_paths, config_bytes, raw_config, architecture, plan)
        }
        Backend::Metal => {
            load_metal_or_fallback(weight_paths, config_bytes, raw_config, architecture, plan)
        }
    }
}

/// The Metal chain, shaped like `load_vulkan_or_fallback`: the per-family
/// capability gate first (the registration must declare `("metal", _)`),
/// then the family's Metal executor loader. macOS + the `metal` feature
/// only — every other target refuses with the capability named.
fn load_metal_or_fallback(
    weight_paths: &[PathBuf],
    config_bytes: &[u8],
    raw_config: Value,
    architecture: &str,
    plan: &std::collections::BTreeMap<String, String>,
) -> Result<(Device, Box<dyn ModelForward>), String> {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        if !architecture_has_backend(architecture, "metal") {
            eprintln!(
                "{}",
                crate::color::stderr(
                    &format!(
                        "cheetah: Metal inference is not registered for architecture '{architecture}'; falling back to CPU."
                    ),
                    crate::color::Color::Yellow
                )
            );
            return Err(no_native_backend_message(architecture));
        }
        return match metal_loader_for_architecture(architecture) {
            Some(BackendLoader::Metal(load)) => {
                load(weight_paths, config_bytes, raw_config.clone(), plan)
                    .map(|executor| (Device::Cpu, executor))
            }
            // The capability table and the loader table disagree, or the
            // architecture carries no Metal executor at all.
            Some(BackendLoader::Native(_)) | Some(BackendLoader::Vulkan(_)) | None => {
                Err(format!("Unsupported Metal architecture '{architecture}'."))
            }
        };
    }
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    {
        let _ = (weight_paths, config_bytes, raw_config, plan);
        Err(format!(
            "The Metal capability is not compiled in — rebuild with --features metal on macOS (architecture '{architecture}')."
        ))
    }
}

/// Guidance error: the architecture has no native backend available in this
/// build, and no CPU backend is registered for it.
fn no_native_backend_message(architecture: &str) -> String {
    format!(
        "Architecture '{architecture}' has no native CPU backend available. Use CHEETAH_DEVICE=vulkan, or run a model family with a registered native backend."
    )
}

/// Maps a device name to the [`Device`] descriptor; both registered backends
/// are host-resident today, so both report [`Device::Cpu`].
pub(crate) fn backend_device(selected: &str) -> Result<Device, String> {
    let registration = BACKENDS
        .iter()
        .find(|registration| registration.name == selected.to_lowercase().as_str())
        .ok_or_else(|| format!("Unsupported CHEETAH_DEVICE '{selected}'; choose cpu or vulkan."))?;
    match &registration.backend {
        Backend::Native => Ok(Device::Cpu),
        Backend::Vulkan => Ok(Device::Cpu),
        Backend::Metal => Ok(Device::Cpu),
    }
}

/// Device-parameterized load used by the engine; the `CHEETAH_DEVICE`
/// environment override still wins for Vulkan selection.
pub(crate) fn load_model_for_device(
    weight_paths: &[PathBuf],
    config_bytes: &[u8],
    raw_config: Value,
    architecture: &str,
    device: Device,
    plan: &std::collections::BTreeMap<String, String>,
) -> Result<(Device, Box<dyn ModelForward>), String> {
    let selected = std::env::var("CHEETAH_DEVICE")
        .unwrap_or_else(|_| "cpu".into())
        .to_lowercase();
    if selected == "vulkan" {
        return load_vulkan_or_fallback(weight_paths, config_bytes, raw_config, architecture, plan);
    }
    // The Metal branch (2.1.0): the engine's load path routes CHEETAH_DEVICE
    // =metal to the family's Metal executor — the load_metal_or_fallback
    // chain handles the per-family gate, the non-macOS targets and the
    // capability-named errors (the e2e lane caught this branch's absence:
    // the engine's path never saw the load_model wiring).
    if selected == "metal" {
        return load_metal_or_fallback(weight_paths, config_bytes, raw_config, architecture, plan);
    }
    let _ = device;
    Err(no_native_backend_message(architecture))
}

/// Loader for one architecture's Vulkan executor, resolved from the
/// registration's backend table. Every architecture a registration claims
/// for Vulkan must resolve here — the loader lives in the same table, so a
/// miss is a registration-file bug, not a dispatch gap.
#[cfg(feature = "vulkan")]
pub(super) fn vulkan_loader_for_architecture(architecture: &str) -> Option<BackendLoader> {
    backend_loader_for_architecture(architecture, "vulkan")
}

/// The Metal loader lookup — the vulkan mirror (macOS + the `metal` feature
/// only; every registration claiming `("metal", _)` must resolve here).
#[cfg(all(target_os = "macos", feature = "metal"))]
pub(super) fn metal_loader_for_architecture(architecture: &str) -> Option<BackendLoader> {
    backend_loader_for_architecture(architecture, "metal")
}

/// Loads the Vulkan executor for one architecture: capability check against
/// the registration table, loader invocation, failure diagnostics — and the
/// CPU-guidance error as the fallback outcome when the Vulkan load fails.
#[cfg_attr(not(feature = "vulkan"), allow(unused_variables, unused_mut))]
fn load_vulkan_or_fallback(
    weight_paths: &[PathBuf],
    config_bytes: &[u8],
    raw_config: Value,
    architecture: &str,
    plan: &std::collections::BTreeMap<String, String>,
) -> Result<(Device, Box<dyn ModelForward>), String> {
    #[cfg(feature = "vulkan")]
    {
        if !architecture_has_backend(architecture, "vulkan") {
            eprintln!(
                "{}",
                color::stderr(
                    &format!(
                        "cheetah: Vulkan inference is not registered for architecture '{architecture}'; falling back to CPU."
                    ),
                    Color::Yellow
                )
            );
            return Err(no_native_backend_message(architecture));
        }
        let vulkan_model = match vulkan_loader_for_architecture(architecture) {
            Some(BackendLoader::Vulkan(load)) => {
                load(weight_paths, config_bytes, raw_config.clone(), plan)
            }
            // The capability table and the loader table disagree, or the
            // architecture carries no Vulkan executor at all.
            Some(BackendLoader::Native(_)) | Some(BackendLoader::Metal(_)) | None => {
                Err(format!("Unsupported Vulkan architecture '{architecture}'."))
            }
        };
        match vulkan_model {
            Ok(executor) => Ok((Device::Cpu, executor)),
            Err(error) => {
                eprintln!(
                    "{}",
                    color::stderr(
                        &format!("cheetah: Vulkan model unavailable ({error})."),
                        Color::Yellow
                    )
                );
                Err(no_native_backend_message(architecture))
            }
        }
    }
    #[cfg(not(feature = "vulkan"))]
    {
        eprintln!(
            "{}",
            color::stderr(
                &format!(
                    "cheetah: Vulkan support was not compiled. Rebuild with --features vulkan, or use CHEETAH_DEVICE=cpu."
                ),
                Color::Yellow
            )
        );
        Err(no_native_backend_message(architecture))
    }
}

enum Backend {
    /// Native mmap + Ant tiering backend (host-resident weights, page tiers).
    Native,
    /// Vulkan compute path.
    Vulkan,
    /// Metal compute path (2.1.0 Wave 2 — the macOS substrate).
    Metal,
}

struct BackendRegistration {
    name: &'static str,
    backend: Backend,
}

const BACKENDS: &[BackendRegistration] = &[
    BackendRegistration {
        name: "cpu",
        backend: Backend::Native,
    },
    BackendRegistration {
        name: "vulkan",
        backend: Backend::Vulkan,
    },
    BackendRegistration {
        name: "metal",
        backend: Backend::Metal,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_cpu_vulkan_and_metal_backends() {
        let names: Vec<_> = BACKENDS.iter().map(|backend| backend.name).collect();
        assert_eq!(names, ["cpu", "vulkan", "metal"]);
    }

    #[test]
    fn backend_device_rejects_unknown_backend() {
        assert!(backend_device("does_not_exist").is_err());
        assert!(backend_device("cpu").is_ok());
        assert!(backend_device("vulkan").is_ok());
        assert!(backend_device("metal").is_ok());
    }

    /// Registration identity: the short name and the `ForCausalLM` suffix
    /// form resolve to the same registration on every lookup surface.
    #[test]
    fn registration_lookup_normalizes_architecture_names() {
        for (short, full) in [
            ("llama", "LlamaForCausalLM"),
            ("qwen2", "Qwen2ForCausalLM"),
            ("qwen3", "Qwen3ForCausalLM"),
            ("mixtral", "MixtralForCausalLM"),
            ("mistral", "MistralForCausalLM"),
            ("gemma", "GemmaForCausalLM"),
            ("phi", "PhiForCausalLM"),
        ] {
            let short_registration = registration_for_architecture(short).unwrap();
            let full_registration = registration_for_architecture(full).unwrap();
            assert!(
                std::ptr::eq(short_registration, full_registration),
                "{short} and {full} must resolve to the same registration"
            );
            assert!(family_for_architecture(short).is_some());
            assert!(family_for_architecture(full).is_some());
        }
        assert!(registration_for_architecture("unknown").is_err());
        assert!(family_for_architecture("unknown").is_none());
    }

    #[test]
    fn supported_generation_profiles_share_their_family_registration() {
        let llama = registration_for_architecture("llama").unwrap();
        assert!(std::ptr::eq(
            llama,
            registration_for_architecture("LlamaForCausalLM").unwrap()
        ));
        let llama_family = llama.family.unwrap();
        assert_eq!(llama_family.profile_for(4096, 32_000), Some((32, 32, 128))); // Llama 2 7B
        assert_eq!(llama_family.profile_for(4096, 128_256), Some((32, 8, 128))); // Llama 3 / 3.1 8B

        let phi = registration_for_architecture("phi").unwrap();
        assert!(std::ptr::eq(
            phi,
            registration_for_architecture("PhiForCausalLM").unwrap()
        ));
        let phi_family = phi.family.unwrap();
        assert_eq!(phi_family.profile_for(2048, 50_257), Some((32, 32, 64))); // Phi-1.5
        assert_eq!(phi_family.profile_for(2560, 51_200), Some((32, 32, 80))); // Phi-2
    }

    #[test]
    fn native_backend_serves_llama_and_qwen_families() {
        assert!(backend_loader_for_architecture("llama", "native").is_some());
        assert!(backend_loader_for_architecture("Qwen2ForCausalLM", "native").is_some());
        assert!(backend_loader_for_architecture("qwen3", "native").is_some());
    }

    #[test]
    fn native_backend_serves_mixtral_moe_family() {
        assert!(backend_loader_for_architecture("mixtral", "native").is_some());
        assert!(backend_loader_for_architecture("MixtralForCausalLM", "native").is_some());
    }

    /// Dense coverage: the mistral / gemma / phi delta families resolve the
    /// native backend and carry their family constants.
    #[test]
    fn native_backend_serves_dense_delta_families() {
        for architecture in [
            "mistral",
            "MistralForCausalLM",
            "gemma",
            "GemmaForCausalLM",
            "phi",
            "PhiForCausalLM",
        ] {
            assert!(
                backend_loader_for_architecture(architecture, "native").is_some(),
                "{architecture} must resolve the native backend"
            );
            assert!(family_for_architecture(architecture).is_some());
        }
        assert!(backend_loader_for_architecture("llama", "native").is_some());
    }

    /// A native registration must carry family constants — the native loader's
    /// parameter fallback chain reads them. A declarative file that flips on
    /// the native backend without a family would resolve to a broken load.
    #[test]
    fn every_native_registration_carries_a_family() {
        for registration in super::super::REGISTRY {
            if registration.loader_for("native").is_some() {
                assert!(
                    registration.family.is_some(),
                    "registration for {:?} serves native but declares no family",
                    registration.architectures
                );
            }
        }
    }

    /// Architecture names must be globally unique across the registration
    /// files — a duplicated name would silently shadow one family's
    /// template/backends with whichever registration sorts first.
    #[test]
    fn registrations_cover_disjoint_architectures() {
        let mut seen = std::collections::HashSet::new();
        for names in super::super::ALL_ARCHITECTURES {
            for name in names.iter() {
                assert!(
                    seen.insert(*name),
                    "architecture '{name}' is claimed by more than one registration"
                );
            }
        }
    }

    /// Every registration that claims Vulkan must actually expose a Vulkan
    /// loader (the same table is consulted at load time), and the derived
    /// capability list must cover the published family set.
    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_capability_table_and_loader_table_agree() {
        for registration in super::super::REGISTRY {
            let claims_vulkan = registration.loader_for("vulkan").is_some();
            for name in registration.architectures {
                assert_eq!(
                    architecture_has_backend(name, "vulkan"),
                    claims_vulkan,
                    "{name}: capability and loader table disagree"
                );
            }
        }
        let serving = vulkan_backends();
        for architecture in [
            "llama", "qwen2", "qwen3", "gemma", "mistral", "mixtral", "phi",
        ] {
            assert!(
                serving.iter().any(
                    |name| normalize_architecture(name) == normalize_architecture(architecture)
                ),
                "{architecture} must be reachable on the Vulkan load path"
            );
        }
        assert!(vulkan_backends().iter().all(|name| {
            super::super::ALL_ARCHITECTURES
                .iter()
                .any(|names| names.contains(name))
        }));
        assert!(!architecture_has_backend("unknown", "vulkan"));
    }

    /// Every registration's Vulkan loader must reach its own family feature
    /// selection (there is no central `model_type` dispatch anymore): the
    /// load fails on the empty weight paths, never on "no executor
    /// features".
    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_loaders_reach_family_feature_selection() {
        for registration in super::super::REGISTRY {
            let Some(BackendLoader::Vulkan(load)) = registration.loader_for("vulkan") else {
                continue;
            };
            let raw = serde_json::json!({ "model_type": registration.architectures[0] });
            let error = match load(&[], &[], raw, &Default::default()) {
                Err(error) => error,
                Ok(_) => panic!("empty weight paths cannot load a model"),
            };
            assert!(
                !error.contains("no executor features"),
                "{:?} must dispatch to its family features ({error})",
                registration.architectures
            );
        }
    }
}
