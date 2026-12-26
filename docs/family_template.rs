// The family registration template — the shape every registration file
// shares (llama/qwen/mistral/gemma/phi/mixtral are the references; this
// file is NOT compiled — it lives in docs/ to make the skeleton visible).
// The walkthrough: docs/MODEL_REGISTRATION.md. The ops menu:
// docs/TOOLBOX.md.

// ==== STEP 1 — the declarative constants ====
// The architecture names (normalized: case-insensitive, ForCausalLM
// stripped), the chat template, the stop markers, the backend table, the
// family constants (theta/eps/tie/profiles — the size profile table is
// required: hidden alone is ambiguous inside a family).

pub(crate) const ARCHITECTURES: &[&str] = &["XForCausalLM", "x"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate { id: "x", render: x_template, header_renderer: None },
    stop_markers: &["</s>"],
    backends: model_backends(),
    family: Some(x_family()),
    modality: super::Modality::TextOnly,
};

const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    // The native loader always; the vulkan loader behind the feature.
    #[cfg(feature = "vulkan")]
    { &[("native", BackendLoader::Native(x_native_loader)),
       ("vulkan", BackendLoader::Vulkan(x_vulkan_loader))] }
    #[cfg(not(feature = "vulkan"))]
    { &[("native", BackendLoader::Native(x_native_loader))] }
}

const fn x_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: false,
        // (hidden, vocab, q_heads, kv_heads, head_dim) for EVERY published
        // size — hidden alone is ambiguous inside a family.
        profiles: &[(2048, 32000, 16, 4, 128)],
        extra_config_json: "{\"hidden_act\":\"silu\"}",
        max_position_embeddings: None,
        unit_prefix: "model",
        moe_layout: super::native::decoder::MoEExpertLayout::MIXTRAL,
        features: super::native::decoder::LLAMA_BASELINE,
    }
}

// ==== STEP 2 — the native runtime struct + constructors ====
// The cfg, the toolbox, the scratch buffers (preallocated once — zero
// per-token allocation on the hot path), the chunk buffers.

pub(crate) struct XNative {
    pub(crate) cfg: DecoderConfig,
    pub(crate) ctx: OpsToolbox,
    pub(crate) scratch: Scratch,
    pub(crate) chunk: ChunkScratch,
}

impl XNative {
    #[cfg(test)]
    pub(crate) fn with_store(cfg: DecoderConfig, store: Arc<MmapWeightStore>) -> Self { /* … */ }
    fn new(ctx: OpsToolbox) -> Self { /* … */ }

// ==== STEP 3 — the forward assembly ====
// run_forward → forward_with_chunk (validate → reserve_kv → the position/
// chunk arms → the final norm → the lm head) → forward_position (no-norm
// arm + the norm) / forward_chunked → forward_chunk → forward_layer_chunk
// → forward_layer / forward_attention / forward_mlp. The residuals, the
// activation and the projection naming are THIS FILE's decisions; the
// operators are the toolbox's (see docs/TOOLBOX.md).

    fn forward_attention(&mut self, prefix: &str, layer: usize, position: usize) { /* … */ }
    fn forward_mlp(&mut self, prefix: &str) -> Result<(), String> { /* … */ }

// ==== STEP 4 — the trait impls ====
// forward / clear_cache / (the speculative primitives when the chunk path
// exists) / device_name / as_ant_tier_control. The unit-optional ops make
// optional weights branch-free — call them unconditionally.

// ==== STEP 5 — the native loader ====
// OpsToolbox::open(model_dir, raw, plan, family) → the family struct →
// Box<dyn ModelForward>.

// ==== STEP 6 — the vulkan executor (behind the feature) ====
// The config fn (the feature set per generation), the loader, the decode
// graph (one layer struct per GPU layer; the shared machinery in
// src/chat/vulkan/).

// ==== STEP 7 — the tests ====
// The reference-math suite (the whole forward vs plain tensor math),
// the residency parity, the chunked/verify bit-exactness, the HF-reference
// parity via the fixture harness (scripts/parity/ — see docs/PARITY.md).
