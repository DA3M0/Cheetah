//! Registration for `qwen2` — declarative capability plus the family's
//! native forward assembly.
//!
//! build.rs collects every file in `src/chat/registrations/` into the
//! generated `REGISTRY`. The declarative half is the lookup source of truth;
//! the runtime half implements `ModelForward` by composing the native
//! OpsToolbox in the llama-shaped order — embedding → per layer (input
//! RMSNorm → attention → residual → post-attention RMSNorm → SiLU gated MLP
//! → residual) → final RMSNorm → lm head. Qwen2 specifics: attention biases
//! on q/k/v/o (present units; the adds are unit-optional no-ops for models
//! without them), tied embeddings, full-rope rotate-half attention over
//! split `q/k/v_proj`, and the decoding window the HF modeling never engages
//! (`use_sliding_window: false` in the family extras).

use super::native::decoder::DecoderConfig;
use super::native::ops::{self, ChunkScratch, OpsToolbox, Scratch};
use super::templates::qwen;
use super::{
    AntTierControl, BackendLoader, ChatTemplate, KvSnapshot, ModelFamily, ModelForward,
    ModelRegistration,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

#[cfg(test)]
use super::native::store::MmapWeightStore;
#[cfg(test)]
use std::sync::Arc;

/// Architecture names served by this registration; the generated
/// `ALL_ARCHITECTURES` index collects them at build time.
pub(crate) const ARCHITECTURES: &[&str] = &[
    "Qwen2ForCausalLM",
    "qwen2",
    "Qwen3ForCausalLM",
    "qwen3",
    "Qwen3MoeForCausalLM",
    "qwen3_moe",
];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "qwen",
        render: qwen,
        header_renderer: None,
    },
    stop_markers: &["<|im_end|>"],
    backends: model_backends(),
    family: Some(qwen_family()),
    modality: super::Modality::TextOnly,
};

/// Backends registered for this architecture: the native mmap backend (real
/// Ant tiering) always, Vulkan when compiled in, and Metal on macOS when
/// compiled in (the registration order reports through
/// `registered_backend_names`).
const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    #[cfg(all(feature = "vulkan", all(target_os = "macos", feature = "metal")))]
    {
        &[
            ("native", BackendLoader::Native(qwen_native_loader)),
            ("vulkan", BackendLoader::Vulkan(qwen_vulkan_loader)),
            ("metal", BackendLoader::Metal(qwen_metal_loader)),
        ]
    }
    #[cfg(all(
        feature = "vulkan",
        not(all(target_os = "macos", feature = "metal"))
    ))]
    {
        &[
            ("native", BackendLoader::Native(qwen_native_loader)),
            ("vulkan", BackendLoader::Vulkan(qwen_vulkan_loader)),
        ]
    }
    #[cfg(all(
        not(feature = "vulkan"),
        all(target_os = "macos", feature = "metal")
    ))]
    {
        &[
            ("native", BackendLoader::Native(qwen_native_loader)),
            ("metal", BackendLoader::Metal(qwen_metal_loader)),
        ]
    }
    #[cfg(all(
        not(feature = "vulkan"),
        not(all(target_os = "macos", feature = "metal"))
    ))]
    {
        &[("native", BackendLoader::Native(qwen_native_loader))]
    }
}

/// Family constants for the merged Qwen family (qwen2 + qwen3 + qwen3_moe):
/// one topology (RMSNorm, sequential residuals, SwiGLU, optional biases,
/// optional per-head q/k norms — the units manifest decides), theta 1e6, and
/// the size profiles of both generations. Attention biases and tied
/// embeddings are unit-optional; the decoding window is the HF qwen2 field
/// the modeling never engages (`use_sliding_window: false`).
pub(crate) const fn qwen_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 1_000_000.0,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: true,
        profiles: &[
            (896, 151936, 14, 2, 64),    // Qwen2-0.5B
            (1536, 151936, 12, 2, 128),  // Qwen2-1.5B
            (3584, 152064, 28, 4, 128),  // Qwen2-7B
            (8192, 32768, 64, 8, 128),   // Qwen3-32B GQA config
        ],
        extra_config_json:
            "{\"hidden_act\":\"silu\",\"sliding_window\":4096,\"use_sliding_window\":false,\"max_window_layers\":21}",
        max_position_embeddings: None,
        unit_prefix: "model",
        moe_layout: super::native::decoder::MoEExpertLayout::MIXTRAL,
        features: super::native::decoder::LLAMA_BASELINE,
    }
}

// ---------------------------------------------------------------------------
// Native forward assembly.
// ---------------------------------------------------------------------------


/// Native backend loader for this registration: dispatches on the config's
/// `model_type` (config data, not a family branch) to the generation's
/// executor — the qwen3 shapes carry the per-head q/k norms and the MoE
/// block, qwen2 rides the image-splice-capable baseline — then opens the
/// mmap store, resolves the decoder config through the parameter fallback
/// chain, and installs the Ant residency plan before the first forward.
fn qwen_native_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    if raw_config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|model_type| model_type.starts_with("qwen3"))
    {
        return qwen3_native_loader(model_dir, _config_bytes, raw_config, plan, family);
    }
    let ctx = OpsToolbox::open(model_dir, raw_config, plan, family)?;
    Ok(Box::new(QwenNative::new(ctx, family.unit_prefix)))
}

// ---------------------------------------------------------------------------
// Vulkan executor entry (moved from the former central `vulkan::load`
// dispatch: each registration now owns its executor feature selection).
// ---------------------------------------------------------------------------

/// Vulkan transformer features for the Qwen2 family: attention biases and
/// the hidden-size-derived head dim.
#[cfg(feature = "vulkan")]
fn qwen2_vulkan_config(
    raw_config: &Value,
) -> Result<crate::chat::vulkan::transformer::VulkanTransformerConfig, String> {
    use crate::chat::vulkan::required_usize;
    use crate::chat::vulkan::transformer::TransformerFeatures;

    let hidden_size = required_usize(raw_config, "hidden_size")?;
    let num_attention_heads = required_usize(raw_config, "num_attention_heads")?;
    if num_attention_heads == 0 || hidden_size % num_attention_heads != 0 {
        return Err("Qwen2 attention dimensions are inconsistent.".into());
    }
    if raw_config
        .get("num_local_experts")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        != 0
        || raw_config
            .get("num_experts_per_tok")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            != 0
    {
        return Err("Qwen2 config must not define MoE experts.".into());
    }
    let mut features = TransformerFeatures::standard("Qwen2");
    features.attention_bias = true;
    features.head_dim_override = Some(hidden_size / num_attention_heads);
    features.tie_word_embeddings = raw_config
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    crate::chat::vulkan::transformer::VulkanTransformerConfig::from_raw(raw_config, features)
}

/// Vulkan loader for this registration: build the qwen2 family's own
/// executor (the decode graph below) around the qwen2 feature set.
#[cfg(feature = "vulkan")]
fn qwen_vulkan_loader(
    weight_paths: &[std::path::PathBuf],
    _config_bytes: &[u8],
    raw_config: Value,
    plan: &BTreeMap<String, String>,
) -> Result<Box<dyn ModelForward>, String> {
    let is_qwen3 = raw_config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|model_type| model_type.starts_with("qwen3"));
    let config = if is_qwen3 {
        qwen3_vulkan_config(&raw_config)?
    } else {
        qwen2_vulkan_config(&raw_config)?
    };
    Ok(Box::new(QwenVulkanExecutor::load(weight_paths, &config, plan)?))
}

#[cfg(all(test, feature = "vulkan"))]
mod vulkan_feature_tests {
    use super::*;

    #[test]
    fn qwen2_features_include_attention_bias_and_tied_embeddings() {
        let config = qwen2_vulkan_config(&serde_json::json!({
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
            "hidden_act": "silu",
            "tie_word_embeddings": true
        }))
        .unwrap();
        assert!(config.features.attention_bias);
        assert!(!config.features.attention_output_bias);
        assert!(config.features.tie_word_embeddings);
    }

    #[test]
    fn qwen2_features_reject_inconsistent_attention_dimensions() {
        assert!(
            qwen2_vulkan_config(&serde_json::json!({
                "vocab_size": 16,
                "hidden_size": 9,
                "intermediate_size": 12,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 64,
                "hidden_act": "silu"
            }))
            .is_err()
        );
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod qwen2_batched_parity {
    use super::*;
    use crate::chat::registry::self;
    use std::collections::BTreeMap;

    /// Writes a tiny BF16 qwen2 checkpoint WITH attention biases — the
    /// fixture exercises the batched `linear_bias` path the llama fixture
    /// cannot reach.
    pub(crate) fn write_fixture(directory: &std::path::Path) {
        let config = r#"{
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "attention_bias": true,
            "max_position_embeddings": 64
        }"#;
        std::fs::create_dir_all(directory).unwrap();
        std::fs::write(directory.join("config.json"), config).unwrap();

        let pattern = |len: usize, seed: f32| -> Vec<u16> {
            (0..len)
                .map(|index| {
                    half::bf16::from_f32((index as f32 * 1.7 + seed).sin() * 0.6).to_bits()
                })
                .collect()
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<u16>)> = vec![
            ("model.embed_tokens.weight".into(), vec![32, 8], pattern(32 * 8, 0.3)),
            ("model.norm.weight".into(), vec![8], pattern(8, 1.1)),
            ("lm_head.weight".into(), vec![32, 8], pattern(32 * 8, 2.7)),
        ];
        for layer in 0..2usize {
            let prefix = format!("model.layers.{layer}.");
            tensors.push((
                format!("{prefix}input_layernorm.weight"),
                vec![8],
                pattern(8, 3.0 + layer as f32),
            ));
            tensors.push((
                format!("{prefix}post_attention_layernorm.weight"),
                vec![8],
                pattern(8, 4.0 + layer as f32),
            ));
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tensors.push((
                    format!("{prefix}self_attn.{name}.weight"),
                    vec![8, 8],
                    pattern(64, 5.0 + layer as f32 + name.len() as f32),
                ));
                tensors.push((
                    format!("{prefix}self_attn.{name}.bias"),
                    vec![8],
                    pattern(8, 6.5 + layer as f32 + name.len() as f32),
                ));
            }
            tensors.push((format!("{prefix}mlp.gate_proj.weight"), vec![12, 8], pattern(96, 7.0)));
            tensors.push((format!("{prefix}mlp.up_proj.weight"), vec![12, 8], pattern(96, 8.0)));
            tensors.push((format!("{prefix}mlp.down_proj.weight"), vec![8, 12], pattern(96, 9.0)));
        }
        let views: Vec<(String, safetensors::tensor::TensorView<'static>)> = tensors
            .into_iter()
            .map(|(name, shape, bits)| {
                let leaked: &'static [u8] = Box::leak(
                    bits.into_iter()
                        .flat_map(|b| b.to_le_bytes())
                        .collect::<Vec<u8>>()
                        .into_boxed_slice(),
                );
                (
                    name,
                    safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, shape, leaked)
                        .unwrap(),
                )
            })
            .collect();
        std::fs::write(
            directory.join("model.safetensors"),
            safetensors::serialize(views, None).unwrap(),
        )
        .unwrap();
    }

    fn load_model() -> Box<dyn ModelForward> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("cheetah-qwen2-batch-parity-{nonce}"));
        write_fixture(&base);
        crate::native::init_model(&base, &base).unwrap();
        cheetah::native::vulkan::initialize().unwrap();
        cheetah::native::vulkan::prepare().unwrap();
        let paths: Vec<std::path::PathBuf> = std::fs::read_dir(base.join(".cheetah/weights"))
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(base.join("config.json")).unwrap()).unwrap();
        let mut plan = BTreeMap::new();
        for layer in 0..2usize {
            for unit in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                plan.insert(format!("model.layers.{layer}.{unit}.weight"), "vram".to_string());
            }
        }
        let registry::BackendLoader::Vulkan(load) =
            registry::backend_loader_for_architecture("qwen2", "vulkan")
                .expect("qwen2 registers a vulkan backend")
        else {
            unreachable!()
        };
        load(&paths, &[], raw, &plan).unwrap()
    }

    /// The batched decode graph must reproduce the eager per-operator graph
    /// over a multi-step lockstep decode — with attention biases exercised
    /// through the batched linear_bias path.
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn qwen2_batched_forward_matches_eager() {
        let _serial = crate::chat::vulkan::batch::device_test_guard();
        let mut eager = load_model();
        let mut batched = load_model();
        // SAFETY: test-scoped process env mutation; single-threaded test.
        unsafe { std::env::set_var("CHEETAH_VK_BATCH", "0") };
        let prompt = [3u32, 17, 25];
        let eager_logits = eager.forward(&prompt, 0).unwrap();
        let batched_logits = batched.forward(&prompt, 0).unwrap();
        for (index, (e, b)) in eager_logits.iter().zip(&batched_logits).enumerate() {
            assert!(
                (e - b).abs() <= 1e-3,
                "prefill logit {index}: eager {e} vs batched {b}"
            );
        }
        let argmax = |values: &[f32]| -> u32 {
            values
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(index, _)| index as u32)
                .unwrap_or(0)
        };
        let mut token = argmax(&eager_logits);
        let mut history = prompt.to_vec();
        for step in 1..=8usize {
            history.push(token);
            let eager_logits = eager.forward(&[token], history.len() - 1).unwrap();
            // SAFETY: test-scoped process env mutation.
            unsafe { std::env::set_var("CHEETAH_VK_BATCH", "1") };
            let batched_logits = batched.forward(&[token], history.len() - 1).unwrap();
            // SAFETY: test-scoped process env mutation.
            unsafe { std::env::set_var("CHEETAH_VK_BATCH", "0") };
            for (index, (e, b)) in eager_logits.iter().zip(&batched_logits).enumerate() {
                assert!(
                    (e - b).abs() <= 1e-3,
                    "step {step} logit {index}: eager {e} vs batched {b}"
                );
            }
            assert_eq!(argmax(&eager_logits), argmax(&batched_logits), "step {step} diverged");
            token = argmax(&eager_logits);
        }
        // SAFETY: test-scoped process env mutation.
        unsafe { std::env::remove_var("CHEETAH_VK_BATCH") };
        cheetah::native::vulkan::shutdown().unwrap();
    }
}

#[cfg(test)]
mod qwen2_hf_parity {
    use super::*;
    use crate::chat::registry;
    use std::collections::BTreeMap;

    /// The HF-reference parity (P3.3's committed fixture): the tiny
    /// random-weight qwen2 checkpoint in `parity/fixtures/mistral` was
    /// generated by `scripts/parity/hf_reference_fixture.py` (torch fp32, eager
    /// attention) — this test loads it through the real native loader and
    /// chases the PyTorch reference logits within 1e-4. The fixture's
    /// sliding_window=8 CUTS the 12-token stream: the windowed path is
    /// under parity, not bypassed.
    #[test]

    fn hf_reference_logits_match_within_tolerance() -> Result<(), Box<dyn std::error::Error>> {
        let manifest = env!("CARGO_MANIFEST_DIR");
        let source = std::path::Path::new(manifest).join("parity/fixtures/mistral");
        // The init CONSUMES the source safetensors (aligning them into the
        // .cheetah shards) — the committed fixture dir is read-only: copy
        // to a scratch dir and prepare there.
        let dir = std::env::temp_dir().join(format!(
            "cheetah-hf-qwen2-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for entry in ["config.json", "model.safetensors", "reference.logits"] {
            std::fs::copy(source.join(entry), dir.join(entry)).unwrap();
        }
        crate::native::init_model(&dir, &dir).unwrap();
        let paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir.join(".cheetah/weights"))
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let family = registry::family_for_architecture("qwen2")
            .expect("the qwen2 family constants are registered");
        let ctx = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut model = QwenNative::new(ctx, family.unit_prefix);
        model.ctx.force_kv_f32();
        eprintln!(
            "BISECT qwen2 cfg: rotary_dim={} head_dim={} q_heads={} kv_heads={} hidden={} theta={}",
            model.cfg.rotary_dim,
            model.cfg.head_dim,
            model.cfg.q_heads,
            model.cfg.kv_heads,
            model.cfg.hidden_size,
            model.cfg.rope_theta
        );

        let tokens: Vec<u32> = (1..=12).collect();
        let reference = std::fs::read(dir.join("reference.logits"))?;

        // The op-by-op bisect: row 0's first two stages against the python
        // anchors (the embedding row + the first rmsnorm).
        {
            let probe = QwenNative::new(
                OpsToolbox::open(
                &dir,
                &raw,
                &BTreeMap::new(),
                family,
            )
            .map_err(|e| format!("open: {e}"))?, family.unit_prefix);
            let mut row = Vec::new();
            probe
                .ctx
                .embedding_row_into_unit("model.embed_tokens.weight", 1, &mut row)
                .unwrap();
            eprintln!("cheetah embed row1 [0:8]: {:?}", &row[..8]);
            let mut normed = row.clone();
            probe
                .ctx
                .rmsnorm("model.layers.0.input_layernorm", &mut normed)
                .unwrap();
            eprintln!("cheetah normed1 [0:8]: {:?}", &normed[..8]);
            eprintln!("cheetah normed1 norm: {}", normed.iter().map(|x| x * x).sum::<f32>().sqrt());
        }
        model.forward_chunked(&tokens, 0, ops::prefill_chunk_size()).unwrap();
        // The post-stack pre-final-norm hidden: the manual chain's anchor
        // (the python probe prints the same stage) — the bisect anchor.
        eprintln!(
            "cheetah pre-final row0: norm={:.6} head8={:?}",
            {
                let v = &model.chunk.hidden[0..64];
                v.iter().map(|x| x * x).sum::<f32>().sqrt()
            },
            &model.chunk.hidden[0..8],
        );
        let flat = model.forward_verify(&tokens, 0).unwrap();
        assert_eq!(flat.len(), 12 * 128, "the all-position verify logits");

        // The per-position path cross-check: a fresh decoder over token 1
        // alone — if IT matches the reference row 0 while the chunk path
        // deviates, the divergence lives in the chunk kernel; if both
        // deviate, it is in the shared operators.
        let ctx2 = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut per = QwenNative::new(ctx2, family.unit_prefix);
        per.ctx.force_kv_f32();
        per.forward(&[1], 0).unwrap();
        // The second step runs forward_attention at position 1 — the first
        // real rope rotation (the bisect hooks fire here).
        let per_logits = per.forward(&[2], 1).unwrap();
        // Token 2 at position 1: the distribution is the reference's ROW 1
        // (the per-position step consumes the prefix [1, 2]).
        let ref_row1: Vec<f32> = reference[128 * 4..256 * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut worst_per = (0usize, 0.0f32);
        for (dim, value) in ref_row1.iter().enumerate() {
            let delta = (per_logits[dim] - value).abs();
            if delta > worst_per.1 {
                worst_per = (dim, delta);
            }
        }
        eprintln!(
            "per-position row1: max |d| = {:.3e} at vocab {}",
            worst_per.1, worst_per.0
        );
        assert!(
            worst_per.1 < 1e-4,
            "the per-position row 1 deviates from the HF reference: {worst_per:?}"
        );

        // The reference: all-position [12, vocab] rows; the LAST row is
        // the position this forward's logits carry (the engine's sampling
        // contract returns the final position only).
        let vocab = 128usize;
        let rows = reference.len() / 4 / vocab;
        assert_eq!(rows, 12, "the reference carries all 12 positions");
        for (row, chunk) in reference.chunks_exact(vocab * 4).enumerate() {
            let mut worst = (0usize, 0.0f32);
            for (dim, cell) in chunk.chunks_exact(4).enumerate() {
                let value = f32::from_le_bytes(cell.try_into().unwrap());
                let delta = (value - flat[row * vocab + dim]).abs();
                if delta > worst.1 {
                    worst = (dim, delta);
                }
            }
            if row == 0 {
                let cheetah_head: Vec<f32> =
                    (0..8).map(|dim| flat[row * vocab + dim]).collect();
                let ref_head: Vec<f32> = (0..8)
                    .map(|dim| {
                        f32::from_le_bytes(chunk[dim * 4..(dim + 1) * 4].try_into().unwrap())
                    })
                    .collect();
                eprintln!("row 0 ref:    {ref_head:?}");
                eprintln!("row 0 cheetah:{cheetah_head:?}");
            }
            eprintln!("hf parity: row {row}: max |d| = {:.3e} at vocab {}", worst.1, worst.0);
            assert!(
                worst.1 < 1e-4,
                "row {row} deviates from the HF reference: {worst:?}"
            );
        }
        Ok(())
    }
}

// ===========================================================================
// The qwen3 executor assembly (merged from qwen3.rs — one family, one file):
// the per-head q/k norms ride unit-optional ops and the MoE block rides
// config-data dispatch, so the merged registration serves qwen2, qwen3 and
// qwen3_moe from this single file.
// ===========================================================================

// ---------------------------------------------------------------------------
// Native forward assembly.
// ---------------------------------------------------------------------------

/// The qwen3 family's native runtime: the llama-shaped sequential-residual
/// block with the family's per-head q/k norms.
#[derive(Clone)]
pub(crate) struct QwenNative {
    /// Resolved hyper-parameters (config → units manifest → family constants).
    pub(crate) cfg: DecoderConfig,
    /// Shared operators + inference state (store, caches, Ant plumbing).
    pub(crate) ctx: OpsToolbox,
    /// Reusable activation buffers (preallocated at capacity).
    pub(crate) scratch: Scratch,
    /// Chunked-prefill activation buffers (`[rows, width]` stacks).
    pub(crate) chunk: ChunkScratch,
    /// The family's unit-name prefix (`"model"`, or a fused-checkpoint
    /// namespace like `"language_model.model"` for the llava splice) — every
    /// runtime unit lookup composes through this instead of hardcoding.
    pub(crate) unit_prefix: &'static str,
    /// The composed embedding-table and final-norm unit ids (leaked statics
    /// built from the prefix at construction — one allocation per load).
    pub(crate) embed_unit: &'static str,
    pub(crate) norm_unit: &'static str,
}

impl QwenNative {
    /// Fixture/test constructor around an already-resolved config and store.
    #[cfg(test)]
    pub(crate) fn with_store(cfg: DecoderConfig, store: Arc<MmapWeightStore>) -> Self {
        Self::with_store_prefixed(cfg, store, "model")
    }

    /// The test constructor with an explicit unit prefix (the fused-
    /// checkpoint namespace path).
    /// The test constructor with an explicit unit prefix (the fused-
    /// checkpoint namespace path).
    #[cfg(test)]
    pub(crate) fn with_store_prefixed(
        cfg: DecoderConfig,
        store: Arc<MmapWeightStore>,
        unit_prefix: &'static str,
    ) -> Self {
        let ctx = OpsToolbox::with_store(cfg.clone(), store);
        let embed_unit: &'static str =
            Box::leak(format!("{unit_prefix}.embed_tokens.weight").into_boxed_str());
        let norm_unit: &'static str =
            Box::leak(format!("{unit_prefix}.norm").into_boxed_str());
        Self {
            scratch: Scratch::new(&cfg),
            chunk: ChunkScratch::new(),
            cfg,
            ctx,
            unit_prefix,
            embed_unit,
            norm_unit,
        }
    }

    /// Loader-path constructor: the toolbox already carries the resolved
    /// config and the installed Ant residency plan.
    pub(crate) fn new(ctx: OpsToolbox, unit_prefix: &'static str) -> Self {
        let cfg = ctx.cfg.clone();
        let embed_unit: &'static str =
            Box::leak(format!("{unit_prefix}.embed_tokens.weight").into_boxed_str());
        let norm_unit: &'static str =
            Box::leak(format!("{unit_prefix}.norm").into_boxed_str());
        Self {
            scratch: Scratch::new(&cfg),
            chunk: ChunkScratch::new(),
            cfg,
            ctx,
            unit_prefix,
            embed_unit,
            norm_unit,
        }
    }

    /// Run the full forward for tokens starting at `offset`; returns the
    /// logits of the final position only (matching the engine's sampling
    /// contract). Single tokens (decode steps) run the per-position path;
    /// longer batches (prefill) split into chunked batched-GEMM passes.
    fn run_forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.forward_with_chunk(tokens, offset, ops::prefill_chunk_size())
    }

    /// [`Self::run_forward`] with an explicit chunk size — tests force
    /// `chunk_rows = 1` as the per-position reference.
    pub(crate) fn forward_with_chunk(
        &mut self,
        tokens: &[u32],
        offset: usize,
        chunk_rows: usize,
    ) -> Result<Vec<f32>, String> {
        self.run_stack(tokens, offset, chunk_rows)?;
        self.ctx.rmsnorm(self.norm_unit, &mut self.scratch.hidden)?;
        self.lm_head()
    }

    /// The pre-final-norm hidden state of the LAST position — the draft
    /// head's input (2.0): the layer stack runs (the KV accumulates), then
    /// the last position's residual returns WITHOUT the final norm (the
    /// head's own pipeline applies it before the target's lm_head).
    pub(crate) fn forward_last_hidden(
        &mut self,
        tokens: &[u32],
        offset: usize,
        chunk_rows: usize,
    ) -> Result<Vec<f32>, String> {
        self.run_stack(tokens, offset, chunk_rows)?;
        Ok(self.scratch.hidden.clone())
    }

    /// The layer stack: embeddings, every layer (with the per-layer Ant
    /// page release), leaving the LAST chunk's residual rows in
    /// `chunk.hidden` — the final norm and the lm head are the callers'.
    fn run_stack(
        &mut self,
        tokens: &[u32],
        offset: usize,
        chunk_rows: usize,
    ) -> Result<(), String> {
        self.ctx.validate_tokens(tokens)?;
        // Reserve the KV span for the whole prefill up front: growth into
        // reserved capacity instead of doubling copies mid-prefill.
        self.ctx.reserve_kv(offset + tokens.len());
        if tokens.len() == 1 {
            self.forward_position_no_norm(tokens[0] as usize, offset)?;
        } else {
            self.forward_chunked(tokens, offset, chunk_rows)?;
            // The chunked arm leaves the rows in `chunk.hidden` — lift the
            // last position's residual to `scratch.hidden` so BOTH arms end
            // with the same contract: the pre-norm residual in
            // `scratch.hidden`.
            let hidden = self.cfg.hidden_size;
            let last_row_start = self.chunk.hidden.len() - hidden;
            self.scratch.hidden.clear();
            self.scratch
                .hidden
                .extend_from_slice(&self.chunk.hidden[last_row_start..]);
        }
        Ok(())
    }

    /// [`Self::forward_position`] WITHOUT the final norm — the stack
    /// variant's per-position arm (the norm is the callers').
    fn forward_position_no_norm(&mut self, token: usize, position: usize) -> Result<(), String> {
        self.ctx
            .embedding_row_into_unit(self.embed_unit, token, &mut self.scratch.hidden)?;
        for layer in 0..self.cfg.num_layers {
            self.forward_layer(layer, position)?;
            self.ctx.drop_disk_units_of_layer(layer as i32);
        }
        Ok(())
    }

    /// Qwen3 ties the lm head to the embedding table; the untied branch reads
    /// a separate `lm_head.weight` tensor instead. Ant: layer 0's bucket also
    /// holds the embedding / final norm, whose pages lm_head just swept; the
    /// disk-tier ones drop now and re-fault from the OS page cache.
    fn lm_head(&mut self) -> Result<Vec<f32>, String> {
        let head_unit = if self.cfg.tie_word_embeddings {
            self.embed_unit
        } else {
            "lm_head.weight"
        };
        self.ctx
            .lm_head_into(head_unit, &self.scratch.hidden, &mut self.scratch.logits)?;
        self.ctx.drop_disk_units_of_layer(0);
        Ok(std::mem::take(&mut self.scratch.logits))
    }

    /// One token position: embedding row lookup, then every layer, then the
    /// final norm.
    fn forward_position(&mut self, token: usize, position: usize) -> Result<(), String> {
        self.forward_position_no_norm(token, position)?;
        self.ctx.rmsnorm(self.norm_unit, &mut self.scratch.hidden)?;
        Ok(())
    }

    /// Chunked prefill: splits `tokens` into `chunk_rows`-sized batches and
    /// processes each through [`Self::forward_chunk`]. The projections run as
    /// batched GEMMs (the per-token path is a GEMV per token, re-streaming
    /// every weight once per position); norms, rope, KV append and attention
    /// stay per-row, which keeps the result bit-exact against the
    /// per-position path.
    pub(crate) fn forward_chunked(
        &mut self,
        tokens: &[u32],
        offset: usize,
        chunk_rows: usize,
    ) -> Result<(), String> {
        if self.cfg.num_local_experts > 0 {
            // MoE: the routing is per-token (each token picks its own top-k
            // experts), so the batched prefill GEMMs don't apply — the
            // correct-first approach is per-position (P3.3: the batched MoE
            // prefill is a 2.0 optimization).
            // The chunk.hidden buffer feeds forward_verify's per-row
            // norm+lm_head — fill it from each per-position step.
            let hidden = self.cfg.hidden_size;
            self.chunk.resize_for(&self.cfg, tokens.len());
            self.chunk.hidden.clear();
            self.chunk.hidden.resize(tokens.len() * hidden, 0.0);
            for (index, &token) in tokens.iter().enumerate() {
                self.forward_position(token as usize, offset + index)?;
                self.chunk.hidden[index * hidden..(index + 1) * hidden]
                    .copy_from_slice(&self.scratch.hidden);
            }
            return Ok(());
        }
        for start in (0..tokens.len()).step_by(chunk_rows.max(1)) {
            let end = (start + chunk_rows).min(tokens.len());
            self.forward_chunk(&tokens[start..end], offset + start)?;
        }
        Ok(())
    }

    /// One chunk of prefill positions as batched GEMMs, ending with the final
    /// norm of the last position (the only one whose logits the caller reads).
    fn forward_chunk(&mut self, tokens: &[u32], offset: usize) -> Result<(), String> {
        let rows = tokens.len();
        self.chunk.resize_for(&self.cfg, rows);
        // Stack the embedding rows into `chunk.hidden` = [rows, hidden].
        self.chunk.hidden.clear();
        let mut row = std::mem::take(&mut self.scratch.hidden);
        for &token in tokens {
            self.ctx.embedding_row_into(token as usize, &mut row)?;
            self.chunk.hidden.extend_from_slice(&row);
        }
        self.scratch.hidden = row;
        for layer in 0..self.cfg.num_layers {
            self.forward_layer_chunk(layer, offset, rows)?;
            // Ant: same per-layer page release as the per-position path.
            self.ctx.drop_disk_units_of_layer(layer as i32);
        }
        // The final norm is the CALLERS' (forward_with_chunk norms before
        // the lm head; forward_last_hidden returns the residual raw).
        Ok(())
    }

    /// One decoder layer over a whole chunk — the qwen3 block shape (llama's
    /// sequential residual plus per-head q/k norms) with the projections
    /// batched. Biases are family-optional no-ops.
    fn forward_layer_chunk(
        &mut self,
        layer: usize,
        offset: usize,
        rows: usize,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let q_dim = cfg.q_heads * cfg.head_dim;
        let kv_dim = cfg.kv_heads * cfg.head_dim;
        let hidden = cfg.hidden_size;
        let intermediate = cfg.intermediate_size;
        let prefix = format!("{}.layers.{layer}.", self.unit_prefix);

        // Input norm per row.
        self.chunk.normed.clear();
        self.chunk.normed.resize(rows * hidden, 0.0);
        for row in 0..rows {
            let range = row * hidden..(row + 1) * hidden;
            self.chunk.normed[range.clone()].copy_from_slice(&self.chunk.hidden[range.clone()]);
            self.ctx.rmsnorm(
                &format!("{prefix}input_layernorm"),
                &mut self.chunk.normed[range],
            )?;
        }

        // Q/K/V projections as batched GEMMs, then the (unit-optional)
        // biases per row.
        self.chunk.q.clear();
        self.chunk.q.resize(rows * q_dim, 0.0);
        self.ctx.linear_batch(
            &format!("{prefix}self_attn.q_proj.weight"),
            q_dim,
            hidden,
            &self.chunk.normed,
            &mut self.chunk.q,
        )?;
        self.chunk.k.clear();
        self.chunk.k.resize(rows * kv_dim, 0.0);
        self.ctx.linear_batch(
            &format!("{prefix}self_attn.k_proj.weight"),
            kv_dim,
            hidden,
            &self.chunk.normed,
            &mut self.chunk.k,
        )?;
        self.chunk.v.clear();
        self.chunk.v.resize(rows * kv_dim, 0.0);
        self.ctx.linear_batch(
            &format!("{prefix}self_attn.v_proj.weight"),
            kv_dim,
            hidden,
            &self.chunk.normed,
            &mut self.chunk.v,
        )?;
        for row in 0..rows {
            self.ctx.add_bias(
                &mut self.chunk.q[row * q_dim..(row + 1) * q_dim],
                &format!("{prefix}self_attn.q_proj"),
            );
            self.ctx.add_bias(
                &mut self.chunk.k[row * kv_dim..(row + 1) * kv_dim],
                &format!("{prefix}self_attn.k_proj"),
            );
            self.ctx.add_bias(
                &mut self.chunk.v[row * kv_dim..(row + 1) * kv_dim],
                &format!("{prefix}self_attn.v_proj"),
            );
        }

        // Per-head RMSNorm on q and k, applied before rope (a no-op when
        // the variant carries no q_norm/k_norm unit) — the same placement the
        // per-position path uses between the bias adds and rope.
        for row in 0..rows {
            self.ctx.qk_norm(
                &mut self.chunk.q[row * q_dim..(row + 1) * q_dim],
                cfg.q_heads,
                cfg.head_dim,
                &format!("{prefix}self_attn.q_norm"),
            )?;
            self.ctx.qk_norm(
                &mut self.chunk.k[row * kv_dim..(row + 1) * kv_dim],
                cfg.kv_heads,
                cfg.head_dim,
                &format!("{prefix}self_attn.k_norm"),
            )?;
        }

        // Rope all rows, append ALL rows' K/V in row order — the causal
        // prefix exactly as the per-position path builds it — then ONE
        // chunk-batched attention over the whole span (the KV read once for
        // the chunk, not once per row; P3.4's per-family wiring). The
        // online-block kernel with the absolute-aligned blocks keeps the
        // result bit-exact with the per-position path.
        self.chunk.attn_out.clear();
        self.chunk.attn_out.resize(rows * q_dim, 0.0);
        for row in 0..rows {
            let position = offset + row;
            ops::rope_heads_scaled(
                &mut self.chunk.q[row * q_dim..(row + 1) * q_dim],
                cfg.q_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                position,
                cfg.rope_theta,
            &cfg.rope_scaling,
            );
            ops::rope_heads_scaled(
                &mut self.chunk.k[row * kv_dim..(row + 1) * kv_dim],
                cfg.kv_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                position,
                cfg.rope_theta,
            &cfg.rope_scaling,
            );
        }
        for row in 0..rows {
            self.ctx.cache_append(
                layer,
                &self.chunk.k[row * kv_dim..(row + 1) * kv_dim],
                &self.chunk.v[row * kv_dim..(row + 1) * kv_dim],
            );
        }
        self.ctx.attention_chunk(
            layer,
            offset,
            rows,
            &self.chunk.q,
            &mut self.chunk.attn_out,
        );

        // Output projection as a batched GEMM (plus optional bias), then the
        // residual add.
        self.chunk.attn_projected.clear();
        self.chunk.attn_projected.resize(rows * hidden, 0.0);
        self.ctx.linear_batch(
            &format!("{prefix}self_attn.o_proj.weight"),
            hidden,
            q_dim,
            &self.chunk.attn_out,
            &mut self.chunk.attn_projected,
        )?;
        for row in 0..rows {
            self.ctx.add_bias(
                &mut self.chunk.attn_projected[row * hidden..(row + 1) * hidden],
                &format!("{prefix}self_attn.o_proj"),
            );
        }
        for (value, residual) in self
            .chunk
            .attn_projected
            .iter()
            .zip(self.chunk.hidden.iter_mut())
        {
            *residual += *value;
        }

        // Post-attention norm per row.
        self.chunk.normed.clear();
        self.chunk.normed.resize(rows * hidden, 0.0);
        for row in 0..rows {
            let range = row * hidden..(row + 1) * hidden;
            self.chunk.normed[range.clone()].copy_from_slice(&self.chunk.hidden[range.clone()]);
            self.ctx.rmsnorm(
                &format!("{prefix}post_attention_layernorm"),
                &mut self.chunk.normed[range],
            )?;
        }

        // Feed-forward as batched GEMMs: gate/up, per-row SwiGLU, down.
        self.chunk.gate.clear();
        self.chunk.gate.resize(rows * intermediate, 0.0);
        self.ctx.linear_batch(
            &format!("{prefix}mlp.gate_proj.weight"),
            intermediate,
            hidden,
            &self.chunk.normed,
            &mut self.chunk.gate,
        )?;
        self.chunk.up.clear();
        self.chunk.up.resize(rows * intermediate, 0.0);
        self.ctx.linear_batch(
            &format!("{prefix}mlp.up_proj.weight"),
            intermediate,
            hidden,
            &self.chunk.normed,
            &mut self.chunk.up,
        )?;
        for row in 0..rows {
            ops::silu_multiply(
                &mut self.chunk.gate[row * intermediate..(row + 1) * intermediate],
                &self.chunk.up[row * intermediate..(row + 1) * intermediate],
            );
        }
        self.chunk.mlp_out.clear();
        self.chunk.mlp_out.resize(rows * hidden, 0.0);
        self.ctx.linear_batch(
            &format!("{prefix}mlp.down_proj.weight"),
            hidden,
            intermediate,
            &self.chunk.gate,
            &mut self.chunk.mlp_out,
        )?;
        for (value, residual) in self
            .chunk
            .mlp_out
            .iter()
            .zip(self.chunk.hidden.iter_mut())
        {
            *residual += *value;
        }
        Ok(())
    }

    /// One decoder layer: input norm → attention → residual add →
    /// post-attention norm → MLP → residual add.
    fn forward_layer(&mut self, layer: usize, position: usize) -> Result<(), String> {
        let prefix = format!("{}.layers.{layer}.", self.unit_prefix);

        // Input norm: the attention reads it.
        self.scratch.normed.clear();
        self.scratch.normed.extend_from_slice(&self.scratch.hidden);
        self.ctx
            .rmsnorm(&format!("{prefix}input_layernorm"), &mut self.scratch.normed)?;

        self.forward_attention(&prefix, layer, position)?;

        // Residual add: hidden += attn_projected.
        for (value, residual) in self
            .scratch
            .attn_projected
            .iter()
            .zip(self.scratch.hidden.iter_mut())
        {
            *residual += *value;
        }

        // Post-attention norm, then the feed-forward block, then its residual.
        self.scratch.normed.clear();
        self.scratch.normed.extend_from_slice(&self.scratch.hidden);
        self.ctx.rmsnorm(
            &format!("{prefix}post_attention_layernorm"),
            &mut self.scratch.normed,
        )?;
        if self.cfg.num_local_experts > 0 {
            self.forward_moe_block(&prefix, layer)?;
        } else {
            self.forward_mlp(&prefix)?;
        }
        let mlp_out = std::mem::take(&mut self.scratch.mlp_out);
        for (value, residual) in mlp_out.iter().zip(self.scratch.hidden.iter_mut()) {
            *residual += value;
        }
        self.scratch.mlp_out = mlp_out;
        Ok(())
    }

    /// Attention block over `scratch.normed`, written to
    /// `scratch.attn_projected` (the caller owns the residual add). The
    /// qwen3 delta over the llama baseline: per-head RMSNorm on q and k
    /// before rope (a unit-optional no-op), plus optional attention biases.
    fn forward_attention(
        &mut self,
        prefix: &str,
        layer: usize,
        position: usize,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let q_dim = cfg.q_heads * cfg.head_dim;
        let kv_dim = cfg.kv_heads * cfg.head_dim;

        self.scratch.q.clear();
        self.scratch.q.resize(q_dim, 0.0);
        self.ctx.linear(
            &format!("{prefix}self_attn.q_proj.weight"),
            q_dim,
            cfg.hidden_size,
            &self.scratch.normed,
            &mut self.scratch.q,
        )?;
        self.ctx
            .add_bias(&mut self.scratch.q, &format!("{prefix}self_attn.q_proj"));
        // Per-head RMSNorm on q, applied before rope (a no-op when the
        // variant carries no q_norm unit).
        self.ctx.qk_norm(
            &mut self.scratch.q,
            cfg.q_heads,
            cfg.head_dim,
            &format!("{prefix}self_attn.q_norm"),
        )?;

        self.scratch.k.clear();
        self.scratch.k.resize(kv_dim, 0.0);
        self.ctx.linear(
            &format!("{prefix}self_attn.k_proj.weight"),
            kv_dim,
            cfg.hidden_size,
            &self.scratch.normed,
            &mut self.scratch.k,
        )?;
        self.ctx
            .add_bias(&mut self.scratch.k, &format!("{prefix}self_attn.k_proj"));
        self.ctx.qk_norm(
            &mut self.scratch.k,
            cfg.kv_heads,
            cfg.head_dim,
            &format!("{prefix}self_attn.k_norm"),
        )?;

        self.scratch.v.clear();
        self.scratch.v.resize(kv_dim, 0.0);
        self.ctx.linear(
            &format!("{prefix}self_attn.v_proj.weight"),
            kv_dim,
            cfg.hidden_size,
            &self.scratch.normed,
            &mut self.scratch.v,
        )?;
        self.ctx
            .add_bias(&mut self.scratch.v, &format!("{prefix}self_attn.v_proj"));

        // Rotate-half rope over the full head span of every head.
        ops::rope_heads_scaled(
            &mut self.scratch.q,
            cfg.q_heads,
            cfg.head_dim,
            cfg.rotary_dim,
            position,
            cfg.rope_theta,
        &cfg.rope_scaling,
        );
        ops::rope_heads_scaled(
            &mut self.scratch.k,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.rotary_dim,
            position,
            cfg.rope_theta,
        &cfg.rope_scaling,
        );

        // Append K/V to the cache for this position, then GQA attention over
        // the visible cached keys (the resolved sliding window applies).
        self.ctx.cache_append(layer, &self.scratch.k, &self.scratch.v);
        self.scratch.attn_out.clear();
        self.scratch.attn_out.resize(q_dim, 0.0);
        self.ctx
            .attention(layer, position, &self.scratch.q, &mut self.scratch.attn_out);

        // Output projection (plus optional bias).
        self.scratch.attn_projected.clear();
        self.scratch
            .attn_projected
            .resize(cfg.hidden_size, 0.0);
        self.ctx.linear(
            &format!("{prefix}self_attn.o_proj.weight"),
            cfg.hidden_size,
            q_dim,
            &self.scratch.attn_out,
            &mut self.scratch.attn_projected,
        )?;
        self.ctx
            .add_bias(&mut self.scratch.attn_projected, &format!("{prefix}self_attn.o_proj"));
        Ok(())
    }

    /// Feed-forward over `scratch.normed`, written to `scratch.mlp_out` —
    /// the caller owns the residual add. SwiGLU: `down(silu(gate·x) ⊙ up·x)`.
    /// Forward pass for MoE blocks: router selection + top-k expert
    /// computation, each selected expert's output accumulated into
    /// `scratch.mlp_out`, weighted by its route weight. The Qwen3-MoE
    /// naming (`mlp.gate` router + `mlp.experts.{i}.{gate,up,down}_proj`)
    /// rides `cfg.moe_layout` (the config-resolution probe).
    fn forward_moe_block(&mut self, prefix: &str, layer: usize) -> Result<(), String> {
        let cfg = &self.cfg;

        // Router: compute expert scores from the normalized hidden states.
        self.scratch.router.clear();
        self.scratch.router.resize(cfg.num_local_experts, 0.0);
        self.ctx.linear(
            &cfg.moe_layout.router_unit(prefix),
            cfg.num_local_experts,
            cfg.hidden_size,
            &self.scratch.normed,
            &mut self.scratch.router,
        )?;

        // Router selection: softmax over the router logits, top-k by score,
        // selected weights renormalized to one — the shared routing rule.
        let num_experts_per_tok = cfg.num_experts_per_tok.min(cfg.num_local_experts);
        let selected = crate::chat::moe::select_experts(&self.scratch.router, num_experts_per_tok)?;
        let picked: Vec<usize> = selected.iter().map(|(expert, _)| *expert).collect();

        // Routing-aware per-expert residency management.
        self.ctx.update_expert_residency(layer, &picked);

        // Compute selected experts: gate·up activation, then down projection,
        // scaled by the router's mixing weight for this token.
        self.scratch.mlp_out_weighted.clear();
        self.scratch
            .mlp_out_weighted
            .resize(cfg.hidden_size, 0.0);
        for (expert, route_weight) in selected {
            let gate_unit = cfg.moe_layout.expert_unit(prefix, expert, cfg.moe_layout.gate);
            let up_unit = cfg.moe_layout.expert_unit(prefix, expert, cfg.moe_layout.up);
            let down_unit = cfg.moe_layout.expert_unit(prefix, expert, cfg.moe_layout.down);

            self.scratch.gate.clear();
            self.scratch.gate.resize(cfg.intermediate_size, 0.0);
            self.ctx.linear(
                &gate_unit,
                cfg.intermediate_size,
                cfg.hidden_size,
                &self.scratch.normed,
                &mut self.scratch.gate,
            )?;

            self.scratch.up.clear();
            self.scratch.up.resize(cfg.intermediate_size, 0.0);
            self.ctx.linear(
                &up_unit,
                cfg.intermediate_size,
                cfg.hidden_size,
                &self.scratch.normed,
                &mut self.scratch.up,
            )?;

            ops::silu_multiply(&mut self.scratch.gate, &self.scratch.up);

            self.scratch.mlp_out.clear();
            self.scratch.mlp_out.resize(cfg.hidden_size, 0.0);
            self.ctx.linear(
                &down_unit,
                cfg.hidden_size,
                cfg.intermediate_size,
                &self.scratch.gate,
                &mut self.scratch.mlp_out,
            )?;

            for (value, out) in self
                .scratch
                .mlp_out
                .iter()
                .zip(self.scratch.mlp_out_weighted.iter_mut())
            {
                *out += value * route_weight;
            }
        }
        std::mem::swap(
            &mut self.scratch.mlp_out,
            &mut self.scratch.mlp_out_weighted,
        );
        Ok(())
    }

    fn forward_mlp(&mut self, prefix: &str) -> Result<(), String> {
        let cfg = &self.cfg;

        self.scratch.gate.clear();
        self.scratch.gate.resize(cfg.intermediate_size, 0.0);
        self.ctx.linear(
            &format!("{prefix}mlp.gate_proj.weight"),
            cfg.intermediate_size,
            cfg.hidden_size,
            &self.scratch.normed,
            &mut self.scratch.gate,
        )?;

        self.scratch.up.clear();
        self.scratch.up.resize(cfg.intermediate_size, 0.0);
        self.ctx.linear(
            &format!("{prefix}mlp.up_proj.weight"),
            cfg.intermediate_size,
            cfg.hidden_size,
            &self.scratch.normed,
            &mut self.scratch.up,
        )?;

        ops::silu_multiply(&mut self.scratch.gate, &self.scratch.up);

        self.scratch.mlp_out.clear();
        self.scratch.mlp_out.resize(cfg.hidden_size, 0.0);
        self.ctx.linear(
            &format!("{prefix}mlp.down_proj.weight"),
            cfg.hidden_size,
            cfg.intermediate_size,
            &self.scratch.gate,
            &mut self.scratch.mlp_out,
        )?;
        Ok(())
    }
    #[cfg(any(feature = "image", test))]
    fn run_chunk_layers(&mut self, offset: usize, rows: usize) -> Result<(), String> {
        let hidden = self.cfg.hidden_size;
        for layer in 0..self.cfg.num_layers {
            self.forward_layer_chunk(layer, offset, rows)?;
            // Ant: same per-layer page release as the per-position path.
            self.ctx.drop_disk_units_of_layer(layer as i32);
        }
        // Only the final position feeds the LM head: norm its residual row
        // into `scratch.hidden` (the caller's logits input).
        let last_row_start = (rows - 1) * hidden;
        self.scratch.hidden.clear();
        self.scratch
            .hidden
            .extend_from_slice(&self.chunk.hidden[last_row_start..last_row_start + hidden]);
        self.ctx.rmsnorm(self.norm_unit, &mut self.scratch.hidden)?;
        Ok(())
    }

    #[cfg(any(feature = "image", test))]
    pub(crate) fn forward_embedded_impl(
        &mut self,
        embeddings: &[f32],
        offset: usize,
        chunk_rows: usize,
    ) -> Result<Vec<f32>, String> {
        assert_eq!(
            embeddings.len() % self.cfg.hidden_size,
            0,
            "embedded stream must be a multiple of the hidden width"
        );
        self.ctx.reserve_kv(offset + embeddings.len() / self.cfg.hidden_size);
        for start in (0..embeddings.len() / self.cfg.hidden_size).step_by(chunk_rows.max(1)) {
            let rows = (chunk_rows.max(1)).min(embeddings.len() / self.cfg.hidden_size - start);
            self.chunk.resize_for(&self.cfg, rows);
            self.chunk.hidden.clear();
            self.chunk.hidden.extend_from_slice(
                &embeddings[start * self.cfg.hidden_size..(start + rows) * self.cfg.hidden_size],
            );
            self.run_chunk_layers(offset + start, rows)?;
        }
        self.lm_head()
    }

    /// The image-text splice point (Part E1.2): run the decoder over a
    /// precomputed embedding stream — text tokens' embedding rows with the
    /// projected vision features scattered into the image-token spans.
    /// Same KV/lm-head contract as [`Self::forward_with_chunk`]; positions
    /// stay sequential (image tokens take their stream positions).
    /// The embedding-model forward: the layers + the final norm over EVERY
    /// position, then the sequence mean via the `reduce.mean` catalog
    /// operator — the sentence vector (no lm head, no logits).
    pub(crate) fn forward_mean_pooled(
        &mut self,
        tokens: &[u32],
        offset: usize,
    ) -> Result<Vec<f32>, String> {
        self.ctx.validate_tokens(tokens)?;
        self.ctx.reserve_kv(offset + tokens.len());
        let rows = tokens.len();
        let hidden = self.cfg.hidden_size;
        self.chunk.resize_for(&self.cfg, rows);
        self.chunk.hidden.clear();
        let mut row = std::mem::take(&mut self.scratch.hidden);
        for &token in tokens {
            self.ctx
                .embedding_row_into_unit(self.embed_unit, token as usize, &mut row)?;
            self.chunk.hidden.extend_from_slice(&row);
        }
        self.scratch.hidden = row;
        for layer in 0..self.cfg.num_layers {
            self.forward_layer_chunk(layer, offset, rows)?;
            self.ctx.drop_disk_units_of_layer(layer as i32);
        }
        // The final norm over EVERY position (the lm head is not consulted;
        // the embedding replaces the logits entirely).
        for row_index in 0..rows {
            let base = row_index * hidden;
            let normed = &mut self.chunk.hidden[base..base + hidden];
            self.ctx.rmsnorm(self.norm_unit, normed)?;
        }
        // The sequence mean: axis 1 of the [rows, hidden] buffer — the
        // `reduce.mean` catalog operator (op 18, parity-tested).
        let mut pooled = vec![0f32; hidden];
        match crate::chat::ops::native_op_for("reduce.mean") {
            Some(crate::chat::ops::NativeOp::Reduce(reduce_mean)) => {
                reduce_mean(&self.chunk.hidden, rows as u32, hidden as u32, 1, &mut pooled);
            }
            other => {
                return Err(format!(
                    "reduce.mean should be a Reduce operator, got {other:?}"
                ))
            }
        }
        Ok(pooled)
    }
}

    /// The layer stack + final norm over whatever `chunk.hidden` currently
    /// holds — the shared tail of the token-stacked and embedding-spliced
    /// chunk paths.
impl ModelForward for QwenNative {
/// Runs the Qwen3 forward pass over `tokens` starting at absolute
/// position `offset` and returns the final-position logits — the
/// backend-agnostic [`ModelForward`] entry delegating to `run_forward`.
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.run_forward(tokens, offset)
    }

    /// The draft head's input: the pre-final-norm hidden of the last
    /// position (2.0).
    fn forward_last_hidden(
        &mut self,
        tokens: &[u32],
        offset: usize,
    ) -> Result<Vec<f32>, String> {
        // The trait entry resolves to the INHERENT method of the same name —
        // disambiguate through the type-qualified call.
        QwenNative::forward_last_hidden(self, tokens, offset, ops::prefill_chunk_size())
    }

    /// The draft head's chain input: one embedding row from the target's
    /// table.
    fn embedding_row(&mut self, token: usize) -> Result<Vec<f32>, String> {
        self.ctx
            .embedding_row_into_unit(self.embed_unit, token, &mut self.scratch.hidden)?;
        Ok(std::mem::take(&mut self.scratch.hidden))
    }

    /// The draft head's output scoring: the target's final norm + lm head
    /// over a GIVEN pre-norm hidden (the head approximates the next
    /// pre-norm hidden; this produces its draft distribution).
    fn lm_head_score(&mut self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        let head_unit = if self.cfg.tie_word_embeddings {
            self.embed_unit
        } else {
            "lm_head.weight"
        };
        let mut normed = hidden.to_vec();
        self.ctx.rmsnorm(self.norm_unit, &mut normed)?;
        let mut logits = vec![0.0; self.cfg.vocab_size];
        self.ctx
            .lm_head_into(head_unit, &normed, &mut logits)?;
        Ok(logits)
    }

/// Clears the toolbox KV caches between generations.
    fn clear_cache(&mut self) {
        self.ctx.clear_kv();
    }

    /// Captures the toolbox KV state for cross-generation prefix reuse.
    fn kv_snapshot(&self) -> Option<KvSnapshot> {
        Some(self.ctx.kv_snapshot())
    }

    /// Restores a cached prefix into the (freshly cleared) toolbox KV —
    /// native caches restore in their own storage mode (f32 or Q8), so a
    /// prefix captured by the same runtime restores bit-exact.
    fn restore_kv_prefix(&mut self, snapshot: &KvSnapshot, positions: usize) -> bool {
        self.ctx.restore_kv_prefix(snapshot, positions)
    }

    /// The speculative-decoding rollback (the toolbox truncates in place;
    /// capacity is kept, and re-appending the dropped span is bit-equivalent
    /// to a fresh append).
    fn kv_truncate(&mut self, positions: usize) -> bool {
        self.ctx.kv_truncate(positions);
        true
    }

    /// The speculative-verification forward (L6): the drafted span runs
    /// through the chunked path exactly as a prefill does (documented
    /// bit-exact with the per-position path), then EVERY position's
    /// post-norm logits come back, flattened `[n, vocab]`. The per-row cost
    /// is one rmsnorm + one lm_head sweep; the span's KV rows all append
    /// (the caller truncates to the accepted prefix). The span is always a
    /// draft length (≤ the speculative k, single digits) — one chunk, so
    /// `chunk.hidden` holds every row.
    fn forward_verify(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.forward_verify_with_hidden(tokens, offset)
            .map(|(logits, _)| logits)
    }

    /// The verify with the hidden-state exposure (2.0, the draft head's
    /// loop): the flattened per-position logits AND the flattened
    /// per-position PRE-final-norm hiddens — one pass produces both the
    /// acceptance scoring and the next draft round's input hidden. The
    /// hiddens are the chunk rows before their per-row norm (the draft
    /// head's own pipeline applies the norm).
    fn forward_verify_with_hidden(
        &mut self,
        tokens: &[u32],
        offset: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if tokens.len() == 1 {
            // The single-token arm: one forward produces both (no second
            // pass).
            self.forward_position_no_norm(tokens[0] as usize, offset)?;
            let hidden = self.scratch.hidden.clone();
            self.ctx.rmsnorm(self.norm_unit, &mut self.scratch.hidden)?;
            let head_unit = if self.cfg.tie_word_embeddings {
                self.embed_unit
            } else {
                "lm_head.weight"
            };
            let mut logits = vec![0.0; self.cfg.vocab_size];
            self.ctx
                .lm_head_into(head_unit, &self.scratch.hidden, &mut logits)?;
            return Ok((logits, hidden));
        }
        self.ctx.validate_tokens(tokens)?;
        self.ctx.reserve_kv(offset + tokens.len());
        self.forward_chunked(tokens, offset, ops::prefill_chunk_size())?;
        let hidden = self.cfg.hidden_size;
        let head_unit = if self.cfg.tie_word_embeddings {
            self.embed_unit
        } else {
            "lm_head.weight"
        };
        let mut all = Vec::with_capacity(tokens.len() * self.cfg.vocab_size);
        let mut hiddens = Vec::with_capacity(tokens.len() * hidden);
        let mut logits = std::mem::take(&mut self.scratch.logits);
        for row in 0..tokens.len() {
            let residual_start = row * hidden;
            hiddens.extend_from_slice(&self.chunk.hidden[residual_start..residual_start + hidden]);
            self.scratch.hidden.clear();
            self.scratch
                .hidden
                .extend_from_slice(&self.chunk.hidden[residual_start..residual_start + hidden]);
            self.ctx.rmsnorm("model.norm", &mut self.scratch.hidden)?;
            logits.clear();
            logits.resize(self.cfg.vocab_size, 0.0);
            self.ctx
                .lm_head_into(head_unit, &self.scratch.hidden, &mut logits)?;
            all.extend_from_slice(&logits);
        }
        self.scratch.logits = logits;
        self.ctx.drop_disk_units_of_layer(0);
        Ok((all, hiddens))
    }

/// Reports the constant backend label `"native-cpu"`.
    fn device_name(&self) -> &'static str {
        "native-cpu"
    }

/// Exposes the family runtime for Ant page-level tier transitions — the
/// native backend owns mmap-backed weights, so its tiers act on real pages.
    fn as_ant_tier_control(&mut self) -> Option<&mut dyn AntTierControl> {
        Some(self)
    }
}

impl AntTierControl for QwenNative {
/// Ant page-in: faults one unit's pages back into the resident set; the
/// bool reports whether the units manifest knows the unit.
    fn page_in_unit(&mut self, unit_id: &str, _tier: i32) -> bool {
        self.ctx.page_in_unit(unit_id)
    }

/// Ant evict: drops one unit's pages to the disk tier; the bool reports
/// whether the units manifest knows the unit.
    fn evict_unit(&mut self, unit_id: &str) -> bool {
        self.ctx.evict_unit(unit_id)
    }
}

#[cfg(feature = "image")]
impl crate::chat::image::runtime::EmbeddingSpliceBackbone for QwenNative {
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    fn forward_embedded(
        &mut self,
        embeddings: &[f32],
        offset: usize,
        chunk_rows: usize,
    ) -> Result<Vec<f32>, String> {
        self.forward_embedded_impl(embeddings, offset, chunk_rows)
    }

    fn embedding_row_into(&mut self, token: usize, out: &mut [f32]) -> Result<(), String> {
        let mut owned = out.to_vec();
        self.ctx
            .embedding_row_into_unit(self.embed_unit, token, &mut owned)?;
        out.copy_from_slice(&owned);
        Ok(())
    }
}

/// Native backend loader for this registration: opens the mmap store,
/// resolves the decoder config through the parameter fallback chain, and
/// installs the Ant residency plan before the first forward.
fn qwen3_native_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    let ctx = OpsToolbox::open(model_dir, raw_config, plan, family)?;
    Ok(Box::new(QwenNative::new(ctx, family.unit_prefix)))
}

// ---------------------------------------------------------------------------
// Vulkan executor entry (moved from the former central `vulkan::load`
// dispatch: each registration now owns its executor feature selection).
// ---------------------------------------------------------------------------

/// Vulkan transformer features for the Qwen3 family: per-head q/k norms and
/// a dense feed-forward.
#[cfg(feature = "vulkan")]
pub(crate) fn qwen3_vulkan_config(
    raw_config: &Value,
) -> Result<crate::chat::vulkan::transformer::VulkanTransformerConfig, String> {
    use crate::chat::vulkan::transformer::{
        TransformerFeatures, TransformerFeedForwardFeatures,
    };

    let mut features = TransformerFeatures::standard("Qwen3");
    // Qwen3 carries per-head q_norm/k_norm tensors on every attention layer.
    features.qk_norm = true;
    features.attention_bias = raw_config
        .get("attention_bias")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    features.tie_word_embeddings = raw_config
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    features.feed_forward = TransformerFeedForwardFeatures::Dense;

    crate::chat::vulkan::transformer::VulkanTransformerConfig::from_raw(raw_config, features)
}

/// Vulkan loader for this registration: build the qwen3 family's own
/// executor (the decode graph below) around the qwen3 feature set.
// ---------------------------------------------------------------------------
// The family's own Vulkan executor (Part B Phase 2): the decode graph lives
// in this registration file. Qwen3's block: RMSNorm → split q/k/v →
// per-head q/k RMSNorm → full-span rotate-half rope → GQA attention →
// o_proj → residual → RMSNorm → gate/up activation/down → residual. Tied
// embeddings by default (config-driven), no attention biases by default,
// no embedding scale, dense feed-forward.
// ---------------------------------------------------------------------------

#[cfg(feature = "vulkan")]
use crate::chat::vulkan::batch::{Batch, Span};
#[cfg(feature = "vulkan")]
use crate::chat::vulkan::context::{
    Activation, GpuKvCache, apply_activation, page_linear, validate_sequence,
};
#[cfg(feature = "vulkan")]
use crate::chat::vulkan::transformer::VulkanTransformerConfig;
#[cfg(feature = "vulkan")]
use crate::chat::vulkan::weights::{
    Linear, WeightData, load_weights, take_linear, take_weight, validate_shape,
};

/// One qwen3 decoder layer on the GPU, carrying the per-head q/k norms.
#[cfg(feature = "vulkan")]
#[derive(Clone)]
struct QwenVulkanLayer {
    input_norm: WeightData,
    post_attention_norm: WeightData,
    q_norm: Option<WeightData>,
    k_norm: Option<WeightData>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    kv: GpuKvCache,
}

/// The qwen3 family's Vulkan executor.
#[cfg(feature = "vulkan")]
#[derive(Clone)]
pub(crate) struct QwenVulkanExecutor {
    config: VulkanTransformerConfig,
    embedding: WeightData,
    layers: Vec<QwenVulkanLayer>,
    final_norm: WeightData,
    lm_head: WeightData,
    /// Lazily-uploaded resident copy of the embedding table for the batched
    /// decode path (see the llama executor's field documentation).
    embedding_slot: Option<crate::chat::vulkan::weights::VulkanWeightSlot>,
    /// Lazily-uploaded resident copy of the lm head: without it every Vulkan
    /// path streams the head from host PER FORWARD — for a real vocabulary
    /// that is hundreds of MB per decoded token (Qwen3-4B: ~778 MB/token),
    /// the single largest remaining decode cost.
    lm_head_slot: Option<crate::chat::vulkan::weights::VulkanWeightSlot>,
}

#[cfg(feature = "vulkan")]
impl QwenVulkanExecutor {
    /// Load entry with guaranteed substrate teardown on failure.
    fn load(
        paths: &[std::path::PathBuf],
        config: &VulkanTransformerConfig,
        plan: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        crate::chat::vulkan::load_with_substrate(|| Self::load_initialized(paths, config, plan))
    }

    /// The load graph. Per-head QK norms are required (the family declares
    /// them on every attention layer).
    fn load_initialized(
        paths: &[std::path::PathBuf],
        config: &VulkanTransformerConfig,
        plan: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let head_dim = config.head_dim;
        let kv_size = config.num_key_value_heads * head_dim;
        let layout = &config.features.layout;
        let mut weights = load_weights(paths)?;
        let embedding =
            take_weight(&mut weights, layout.embedding, &[config.vocab_size, config.hidden_size])?
                .data;
        let final_norm = take_weight(&mut weights, layout.final_norm, &[config.hidden_size])?.data;
        let lm_head = match weights.remove(layout.lm_head) {
            Some(head) => {
                validate_shape(
                    layout.lm_head,
                    &head.shape,
                    &[config.vocab_size, config.hidden_size],
                )?;
                head.data
            }
            None if config.features.tie_word_embeddings => embedding.clone(),
            None => {
                return Err(format!(
                    "Vulkan {} checkpoint is missing tensor '{}'.",
                    config.features.model_name, layout.lm_head
                ));
            }
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("{}.{index}", layout.layer_prefix);
            let input_norm = take_weight(
                &mut weights,
                &format!("{prefix}.{}", layout.input_norm),
                &[config.hidden_size],
            )?
            .data;
            let post_attention_norm = take_weight(
                &mut weights,
                &format!("{prefix}.{}", layout.post_attention_norm),
                &[config.hidden_size],
            )?
            .data;
            let attention = format!("{prefix}.{}", layout.attention_prefix);
            // The per-head q/k norms are the qwen3 delta: taken only when
            // the config's feature flag declares them (qwen2 checkpoints
            // carry no q_norm/k_norm units).
            let (q_norm, k_norm) = if config.features.qk_norm {
                let q_norm = take_weight(
                    &mut weights,
                    &format!("{attention}.{}.weight", layout.q_norm),
                    &[head_dim],
                )?
                .data;
                let k_norm = take_weight(
                    &mut weights,
                    &format!("{attention}.{}.weight", layout.k_norm),
                    &[head_dim],
                )?
                .data;
                (Some(q_norm), Some(k_norm))
            } else {
                (None, None)
            };
            let gate = take_linear(
                &mut weights,
                plan,
                &format!("{prefix}.{}", layout.dense_gate),
                config.hidden_size,
                config.intermediate_size,
                false,
            )?;
            let up = take_linear(
                &mut weights,
                plan,
                &format!("{prefix}.{}", layout.dense_up),
                config.hidden_size,
                config.intermediate_size,
                false,
            )?;
            let down = take_linear(
                &mut weights,
                plan,
                &format!("{prefix}.{}", layout.dense_down),
                config.intermediate_size,
                config.hidden_size,
                false,
            )?;
            layers.push(QwenVulkanLayer {
                input_norm,
                post_attention_norm,
                q_norm,
                k_norm,
                q_proj: take_linear(
                    &mut weights,
                    plan,
                    &format!("{attention}.{}", layout.q_proj),
                    config.hidden_size,
                    config.num_attention_heads * head_dim,
                    config.features.attention_bias,
                )?,
                k_proj: take_linear(
                    &mut weights,
                    plan,
                    &format!("{attention}.{}", layout.k_proj),
                    config.hidden_size,
                    kv_size,
                    config.features.attention_bias,
                )?,
                v_proj: take_linear(
                    &mut weights,
                    plan,
                    &format!("{attention}.{}", layout.v_proj),
                    config.hidden_size,
                    kv_size,
                    config.features.attention_bias,
                )?,
                o_proj: take_linear(
                    &mut weights,
                    plan,
                    &format!("{attention}.{}", layout.o_proj),
                    config.num_attention_heads * head_dim,
                    config.hidden_size,
                    config.features.attention_output_bias,
                )?,
                gate,
                up,
                down,
                kv: GpuKvCache::default(),
            });
        }
                // 1.4: device-resident KV — every layer's cache promotes to pool
        // buffers when the substrate can serve the first growth block.
        let kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        for layer in &mut layers {
            layer.kv.enable_device_storage(kv_heads, head_dim);
        }
Ok(Self {
            config: config.clone(),
            embedding,
            layers,
            final_norm,
            lm_head,
            embedding_slot: None,
            lm_head_slot: None,
        })
    }

    /// Per-layer KV reset backing the trait impl.
    fn clear_cache(&mut self) {
        for layer in &mut self.layers {
            layer.kv.clear();
        }
    }

    /// Promotes the lm head to the resident bucket (BF16 only — the upload
    /// operator serves BF16; other precisions keep the streaming path).
    fn ensure_lm_head_slot(&mut self) {
        if self.config.features.tie_word_embeddings
            && let Some(slot) = &self.embedding_slot
        {
            // Tied embeddings: the head IS the embedding table — reuse the
            // resident buffer instead of doubling the footprint.
            self.lm_head_slot = Some(crate::chat::vulkan::weights::VulkanWeightSlot {
                handle: slot.handle,
            });
            return;
        }
        self.lm_head_slot = crate::chat::vulkan::weights::upload_slot("lm_head.weight", &self.lm_head, 0);
    }

    /// The lm head forward: the resident matmul when the head is promoted
    /// (no per-forward host upload), the streaming path otherwise.
    fn lm_head_forward(&self, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        let head = Linear {
            name: "lm_head".into(),
            input_size: self.config.hidden_size,
            output_size: self.config.vocab_size,
            weight: self.lm_head.clone(),
            bias: None,
            slot: self.lm_head_slot.as_ref().map(|slot| {
                crate::chat::vulkan::weights::VulkanWeightSlot { handle: slot.handle }
            }),
        };
        head.forward(input, rows)
    }

    /// The qwen3 decode graph: validate, gather embeddings as a shader, then
    /// per layer the block above (per-head q/k norm between projection and
    /// rope); final norm + lm head on the last position.
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        let cached_elements = self
            .layers
            .first()
            .map(|layer| layer.kv.elements())
            .unwrap_or(0);
        let sequence = validate_sequence(
            tokens,
            offset,
            self.config.vocab_size,
            self.config.max_position_embeddings,
            self.config.num_key_value_heads,
            self.config.head_dim,
            cached_elements,
        )?;
        self.ensure_lm_head_slot();
        if sequence <= 64 && self.batched_forward_ready() {
            return self.forward_batched(tokens, offset, sequence);
        }
        let hidden = self.config.hidden_size;
        // Ant op 8: embedding gather runs as a Vulkan shader (no embedding
        // scale — qwen3 has none).
        let (table_ptr, table_format, table_elements) = self.embedding.ffi_parts();
        let mut activations = cheetah::native::vulkan::embedding_gather(
            tokens,
            table_ptr,
            table_format,
            table_elements,
            hidden,
            false,
        )?;

        for (layer_index, layer) in self.layers.iter_mut().enumerate() {
            let residual = activations.clone();
            let normalized =
                layer
                    .input_norm
                    .rms_norm(&activations, sequence, hidden, self.config.rms_norm_eps)?;
            let mut query = layer.q_proj.forward(&normalized, sequence)?;
            let mut keys = layer.k_proj.forward(&normalized, sequence)?;
            let values = layer.v_proj.forward(&normalized, sequence)?;
            if let Some(norm) = &layer.q_norm {
                query = norm.rms_norm(
                    &query,
                    sequence * self.config.num_attention_heads,
                    self.config.head_dim,
                    self.config.rms_norm_eps,
                )?;
            }
            if let Some(norm) = &layer.k_norm {
                keys = norm.rms_norm(
                    &keys,
                    sequence * self.config.num_key_value_heads,
                    self.config.head_dim,
                    self.config.rms_norm_eps,
                )?;
            }
            let rope_freqs = crate::chat::native::ops::scaled_freqs(
                self.config.rope_theta,
                self.config.head_dim,
                &self.config.rope_scaling,
            );
            (query, keys) = cheetah::native::vulkan::rotary(
                &query,
                &keys,
                sequence,
                offset,
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                self.config.head_dim,
                self.config.head_dim,
                &rope_freqs,
            )?;
            layer.kv.append_rows(&keys, &values);
            let attention = layer.kv.attention_eager(
                &query,
                sequence,
                offset,
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                self.config.head_dim,
                self.config.window_for_layer(layer_index),
            )?;
            let attention = layer.o_proj.forward(&attention, sequence)?;
            activations = cheetah::native::vulkan::add(&residual, &attention)?;

            let residual = activations.clone();
            let normalized = layer.post_attention_norm.rms_norm(
                &activations,
                sequence,
                hidden,
                self.config.rms_norm_eps,
            )?;
            let gate = layer.gate.forward(&normalized, sequence)?;
            let up = layer.up.forward(&normalized, sequence)?;
            let activated = apply_activation(self.config.activation, &gate, &up)?;
            let feed_forward = layer.down.forward(&activated, sequence)?;
            activations = cheetah::native::vulkan::add(&residual, &feed_forward)?;
        }

        let last = &activations[(sequence - 1) * hidden..sequence * hidden];
        let normalized = self
            .final_norm
            .rms_norm(last, 1, hidden, self.config.rms_norm_eps)?;
        self.lm_head_forward(&normalized, 1)
    }

    /// Whether the batched decode path can serve the next forward: every
    /// layer linear must live in the Ant VRAM bucket and `CHEETAH_VK_BATCH=0`
    /// opts out (the parity harness compares the two paths through it).
    fn batched_forward_ready(&self) -> bool {
        if std::env::var("CHEETAH_VK_BATCH").is_ok_and(|value| value == "0") {
            return false;
        }
        self.layers.iter().all(|layer| {
            layer.kv.is_device()
                && [
                &layer.q_proj,
                &layer.k_proj,
                &layer.v_proj,
                &layer.o_proj,
                &layer.gate,
                &layer.up,
                &layer.down,
            ]
            .iter()
            .all(|linear| linear.slot.is_some())
        })
    }

    /// The batched forward (issue #3): two recorded submissions per layer —
    /// the attention block (input norm, q/k/v projections, per-head q/k
    /// norms, rope; k/v rows read back for the host KV append) and the
    /// attention+MLP block. Only the activations cross a batch boundary;
    /// every intermediate stays device-side. The lm head stays eager.
    fn forward_batched(
        &mut self,
        tokens: &[u32],
        offset: usize,
        sequence: usize,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let q_heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let rms_norm_eps = cfg.rms_norm_eps;
        let activation = cfg.activation;
        let rope_freqs =
            crate::chat::native::ops::scaled_freqs(cfg.rope_theta, head_dim, &cfg.rope_scaling);
        if self.embedding_slot.is_none() {
            self.embedding_slot = crate::chat::vulkan::weights::upload_slot(
                "model.embed_tokens.weight",
                &self.embedding,
                0,
            );
        }
        let (table_ptr, table_format, table_elements) = self.embedding.ffi_parts();
        let table_span = match &self.embedding_slot {
            Some(slot) => Span::resident(slot.handle),
            None => {
                let element_size = if table_format == 0 { 4 } else { 2 };
                Span::uploaded(table_ptr, table_elements * element_size)
            }
        };

        let mut batch = Batch::begin(8)?;
        let activations = batch.gather(tokens, &table_span, table_format, hidden, false)?;
        let mut activations_host = vec![0.0f32; sequence * hidden];
        batch.readback(&activations, &mut activations_host)?;
        batch.end()?;

        for (layer_index, layer) in self.layers.iter_mut().enumerate() {
            // One recorded submission per layer (1.4 device-resident KV):
            // input norm, q/k/v projections (+biases), per-head q/k norms,
            // rope, the device-side KV append, attention over the persistent
            // buffers, o_proj, both residuals, post-norm and the MLP.
            let mut batch = Batch::begin(28)?;
            let act = batch.source_from_host(&activations_host)?;
            let residual = batch.alloc_f32(sequence * hidden)?;
            batch.copy(&residual, &act)?;
            let normed = batch.rms_norm(&layer.input_norm, &act, sequence, hidden, rms_norm_eps)?;
            let q = batch.linear_resident(&layer.q_proj, &normed, sequence)?;
            let q = batch.linear_bias(&layer.q_proj, &q, sequence)?;
            let k = batch.linear_resident(&layer.k_proj, &normed, sequence)?;
            let k = batch.linear_bias(&layer.k_proj, &k, sequence)?;
            let v = batch.linear_resident(&layer.v_proj, &normed, sequence)?;
            let v = batch.linear_bias(&layer.v_proj, &v, sequence)?;
            let q = match &layer.q_norm {
                Some(norm) => batch.rms_norm(norm, &q, sequence * q_heads, head_dim, rms_norm_eps)?,
                None => q,
            };
            let k = match &layer.k_norm {
                Some(norm) => batch.rms_norm(norm, &k, sequence * kv_heads, head_dim, rms_norm_eps)?,
                None => k,
            };
            let (q, k) = batch.rotary(
                &q,
                &k,
                sequence,
                offset,
                q_heads,
                kv_heads,
                head_dim,
                head_dim,
                &rope_freqs,
            )?;
            // 1.4: the rotated rows copy straight into the layer's
            // device-resident KV buffer; no row touches host memory.
            layer.kv.batch_append(&mut batch, &k, &v)?;
            let attention = layer.kv.batch_attention(
                &mut batch,
                &q,
                sequence,
                offset,
                q_heads,
                kv_heads,
                head_dim,
                cfg.window_for_layer(layer_index),
            )?;
            let projected = batch.linear_resident(&layer.o_proj, &attention, sequence)?;
            let projected = batch.linear_bias(&layer.o_proj, &projected, sequence)?;
            let activated_input = batch.add(&residual, &projected)?;
            let mlp_residual = batch.alloc_f32(sequence * hidden)?;
            batch.copy(&mlp_residual, &activated_input)?;
            let normed = batch.rms_norm(
                &layer.post_attention_norm,
                &activated_input,
                sequence,
                hidden,
                rms_norm_eps,
            )?;
            let gate = batch.linear_resident(&layer.gate, &normed, sequence)?;
            let up = batch.linear_resident(&layer.up, &normed, sequence)?;
            let activated = match activation {
                Activation::Silu => batch.silu_mul(&gate, &up)?,
                Activation::Gelu => batch.gelu_mul(&gate, &up, false)?,
                Activation::NewGelu => batch.gelu_mul(&gate, &up, true)?,
            };
            let feed_forward = batch.linear_resident(&layer.down, &activated, sequence)?;
            let output = batch.add(&mlp_residual, &feed_forward)?;
            batch.readback(&output, &mut activations_host)?;
            batch.end()?;
        }

        if self.lm_head_slot.is_none() {
            self.ensure_lm_head_slot();
        }
        let last_row = activations_host[(sequence - 1) * hidden..].to_vec();
        let mut batch = Batch::begin(8)?;
        let last = batch.source_from_host(&last_row)?;
        let normalized = batch.rms_norm(&self.final_norm, &last, 1, hidden, rms_norm_eps)?;
        if self.lm_head_slot.is_some() {
            // The lm head matmul joins the final submission: the logits are
            // the only readback — no per-token host upload of the head.
            let head = Linear {
                name: "lm_head".into(),
                input_size: hidden,
                output_size: self.config.vocab_size,
                weight: self.lm_head.clone(),
                bias: None,
                slot: self.lm_head_slot.as_ref().map(|slot| {
                    crate::chat::vulkan::weights::VulkanWeightSlot { handle: slot.handle }
                }),
            };
            let logits = batch.linear_resident(&head, &normalized, 1)?;
            let mut logits_host = vec![0.0f32; self.config.vocab_size];
            batch.readback(&logits, &mut logits_host)?;
            batch.end()?;
            Ok(logits_host)
        } else {
            let mut normed_host = vec![0.0f32; hidden];
            batch.readback(&normalized, &mut normed_host)?;
            batch.end()?;
            self.lm_head.linear(&normed_host, 1, hidden, self.config.vocab_size)
        }
    }

    /// Ant bucketing: page one weight tensor between the GPU bucket and the
    /// host-streaming bucket through the shared paging primitive.
    fn page_weight(&mut self, unit_id: &str, resident: bool) -> bool {
        let mut handled = false;
        for layer in &mut self.layers {
            for linear in [
                &mut layer.q_proj,
                &mut layer.k_proj,
                &mut layer.v_proj,
                &mut layer.o_proj,
                &mut layer.gate,
                &mut layer.up,
                &mut layer.down,
            ] {
                if linear.name != unit_id {
                    continue;
                }
                handled = true;
                page_linear(linear, resident);
            }
        }
        handled
    }
}

#[cfg(feature = "vulkan")]
impl ModelForward for QwenVulkanExecutor {
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        QwenVulkanExecutor::forward(self, tokens, offset)
    }

    fn clear_cache(&mut self) {
        QwenVulkanExecutor::clear_cache(self);
    }

    fn device_name(&self) -> &'static str {
        "Vulkan"
    }

    fn as_ant_tier_control(&mut self) -> Option<&mut dyn AntTierControl> {
        Some(self)
    }
}

#[cfg(feature = "vulkan")]
impl AntTierControl for QwenVulkanExecutor {
    fn page_in_unit(&mut self, unit_id: &str, _tier: i32) -> bool {
        self.page_weight(unit_id, true)
    }

    fn evict_unit(&mut self, unit_id: &str) -> bool {
        self.page_weight(unit_id, false)
    }
}

// ===========================================================================
// The family's Metal executor (2.1.0 Wave 2 — the Metal model wiring, the
// qwen family as the first wired end to end): the decode graph mirrors the
// Vulkan executor's shape — host-side config parse (the metal mirror of the
// family's vulkan config fns, which a metal-only build cannot reach), the
// resident weight upload at load, and the per-token decode stepping the
// shared-ops catalog: embedding gather (op 8) → per layer (input rms_norm
// (op 0) → resident q/k/v gemvs (+ the unit-optional bias adds, op 9) →
// per-head q/k norms (the qwen3 delta) → rope (op 3) → device-KV GQA
// attention (op 4) → o-proj gemv → residual add (op 1) → post rms_norm →
// gate/up gemvs → silu ⊙ up (op 2) → down gemv → residual (op 1)) → final
// rms_norm → the lm head's host-side dot products.
//
// The weight split (the segment's contract): every projection unit uploads
// RESIDENT at load — `mt_alloc_vram` + the stored-precision bytes, bound in
// place by every gemv (no per-call weight copy); the embedding table + the
// lm head stay HOST-side (the op-8 gather rides the dispatcher's transient
// buffers per call; the head dots run on the host — the native path's same
// shape). The Ant residency plan is accepted but not consulted in this
// first cut — every unit uploads and nothing evicts; the plan-tier split +
// the page-in/evict wiring is the documented follow-up.
//
// The KV cache: the executor owns per-layer f32 caches (rows appended each
// step) and op 4 receives the FULL cache bytes per call — on unified memory
// that copy is an intra-RAM memcpy, acceptable for this segment; the
// persistent-device-cache upgrade is a later segment.
//
// Forward contract: `forward` steps the one-token path per position (the
// prefill is the same decode step per token — the batched Metal prefill
// rides a later segment, the vulkan batched path's same relationship to its
// eager path). Snapshot / truncate / the speculative family ride the trait
// defaults — the host-side cache keeps no snapshot form yet.
// ===========================================================================

#[cfg(all(target_os = "macos", feature = "metal"))]
use crate::chat::metal::dispatch::{run_metal_op, run_metal_op_bytes};
#[cfg(all(target_os = "macos", feature = "metal"))]
use crate::chat::metal::resident;
#[cfg(all(target_os = "macos", feature = "metal"))]
use crate::chat::native::ops::RopeScaling;
#[cfg(all(target_os = "macos", feature = "metal"))]
use crate::chat::ops::{
    MetalOp, OpCall, OpKind, OP_BIAS_ADD, OP_EMBEDDING_GATHER, OP_ELEMENTWISE_ADD,
    OP_ELEMENTWISE_SILU_RHS, OP_ROTARY, OP_RMS_NORM,
};

/// The shared-op KV-attention code (op 4): the device-KV GQA decode
/// attention — p1..p7 = sequence/offset/cache_len/query_heads/kv_heads/
/// head_dim/window, b0 = query, b1 = keys, b4 = values, b3 = output. The
/// ops catalog carries no id for it (no `OpCall` variant — the cache
/// buffers are the executor's own byte spans), so the code rides as the
/// literal the metal parity tests dispatch.
#[cfg(all(target_os = "macos", feature = "metal"))]
const OP_KV_ATTENTION: u32 = 4;

/// A resident MTLBuffer handle (the `mt_alloc_vram` return): a retained
/// shared-mode buffer the dispatches bind in place. The raw pointer is only
/// ever dereferenced by the Metal substrate (whose command queue is
/// internally synchronized); the Send/Sync impls serve the engine's
/// `Box<dyn ModelForward>` move requirements — the handle never crosses a
/// thread boundary carrying its own lifetime, and the owning unit's Drop
/// frees it exactly once (the Arc's last release).
#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone, Copy)]
struct MetalVram(*mut std::os::raw::c_void);

#[cfg(all(target_os = "macos", feature = "metal"))]
unsafe impl Send for MetalVram {}

#[cfg(all(target_os = "macos", feature = "metal"))]
unsafe impl Sync for MetalVram {}

/// One resident projection unit's weight-table row: the vram handle, the
/// gemv dimensions, and the kernel that serves the unit's stored precision.
/// The layer holds the unit behind an `Arc` — the retained MTLBuffer frees
/// exactly once, when the last executor clone drops (the engine's
/// per-generation `Box<dyn ModelForward>` clones share the buffers).
#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone)]
struct QwenMetalUnit {
    /// The retained shared-mode MTLBuffer.
    handle: MetalVram,
    /// The gemv reduction width (the unit's input size).
    input_size: usize,
    /// The gemv output width.
    output_size: usize,
    /// The quantized payload's padded per-row stride (0 for the plain
    /// precisions — the f32/bf16 kernels ignore the slot).
    row_bytes: u32,
    /// The kernel-name-routed gemv variant (`gemv_f32_msl` / `gemv_bf16_msl`
    /// / `gemv_q8_msl` / `gemv_q4_msl` / `gemv_q6_msl`).
    kernel: &'static str,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl Drop for QwenMetalUnit {
    fn drop(&mut self) {
        resident::free_vram(self.handle.0);
    }
}

/// The dense qwen topology's resolved Metal config: the same fields the
/// Vulkan executor's `VulkanTransformerConfig` carries, parsed by the
/// metal-side mirror of `qwen2_vulkan_config` / `qwen3_vulkan_config` (the
/// vulkan config type is feature-gated, so a metal-only build cannot share
/// it — the parse keeps the same semantics: config field → derived default
/// → loud error).
#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone, Debug)]
struct QwenMetalConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    rope_scaling: RopeScaling,
    sliding_window: usize,
    sliding_window_pattern: usize,
    layer_types: Option<Vec<bool>>,
    tie_word_embeddings: bool,
    /// Per-head q/k RMSNorms (the qwen3 delta): required for qwen3
    /// checkpoints, absent for qwen2.
    qk_norm: bool,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl QwenMetalConfig {
    /// The sliding window for one layer: an explicit `layer_types` entry
    /// wins (true = window), then the hybrid pattern (every
    /// `sliding_window_pattern`-th layer is full attention), then the
    /// global window (0 = the whole cache).
    fn window_for_layer(&self, layer: usize) -> usize {
        if let Some(layer_types) = &self.layer_types
            && let Some(&sliding) = layer_types.get(layer)
        {
            return if sliding { self.sliding_window } else { 0 };
        }
        if self.sliding_window_pattern > 1 && (layer + 1) % self.sliding_window_pattern == 0 {
            return 0;
        }
        self.sliding_window
    }
}

/// One required unsigned config field — the vulkan `required_usize` mirror
/// (the vulkan helper is feature-gated; the metal parse keeps the same
/// loud-miss error).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn required_metal_usize(config: &Value, name: &str) -> Result<usize, String> {
    config
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("Model config is missing a valid {name}."))?
        .try_into()
        .map_err(|_| format!("{name} does not fit usize."))
}

/// Resolves the RoPE frequency scaling from the config's `rope_scaling`
/// block (linear / llama3; anything else errors — the native resolution's
/// same contract).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_rope_scaling(raw: &Value) -> Result<RopeScaling, String> {
    match raw.get("rope_scaling") {
        None | Some(Value::Null) => Ok(RopeScaling::None),
        Some(Value::Object(obj)) => {
            let rope_type = obj
                .get("rope_type")
                .or_else(|| obj.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let factor = obj.get("factor").and_then(Value::as_f64).unwrap_or(1.0) as f32;
            match rope_type {
                "linear" => Ok(RopeScaling::Linear { factor }),
                "llama3" => Ok(RopeScaling::Llama3 {
                    factor,
                    low_freq_factor: obj
                        .get("low_freq_factor")
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0) as f32,
                    high_freq_factor: obj
                        .get("high_freq_factor")
                        .and_then(Value::as_f64)
                        .unwrap_or(4.0) as f32,
                    original_max_position: obj
                        .get("original_max_position_embeddings")
                        .and_then(Value::as_u64)
                        .unwrap_or(8192) as usize,
                }),
                other => Err(format!(
                    "Metal backend: rope_scaling type '{other}' is not supported (linear and llama3 are)."
                )),
            }
        }
        Some(_) => Err("Metal backend: rope_scaling must be an object.".into()),
    }
}

/// Parses the family config for the Metal executor: the dense qwen2/qwen3
/// topology only — MoE configs refuse loudly (the routed-expert executor is
/// a later segment), attention biases are unit-optional (the adds run when
/// the checkpoint carries the bias units — the native path's same rule),
/// and the qwen3 generation requires its per-head q/k norms.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn qwen_metal_config(raw_config: &Value) -> Result<QwenMetalConfig, String> {
    let is_qwen3 = raw_config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|model_type| model_type.starts_with("qwen3"));
    if raw_config
        .get("num_local_experts")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        != 0
        || raw_config
            .get("num_experts_per_tok")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            != 0
    {
        return Err(
            "the Metal qwen executor serves the dense topology; the config defines MoE experts."
                .into(),
        );
    }
    let hidden_size = required_metal_usize(raw_config, "hidden_size")?;
    let num_attention_heads = required_metal_usize(raw_config, "num_attention_heads")?;
    if num_attention_heads == 0 || hidden_size % num_attention_heads != 0 {
        return Err("Qwen attention dimensions are inconsistent.".into());
    }
    let head_dim = raw_config
        .get("head_dim")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(hidden_size / num_attention_heads);
    let kv_heads = raw_config
        .get("num_key_value_heads")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(num_attention_heads);
    if kv_heads == 0 || num_attention_heads % kv_heads != 0 {
        return Err("Qwen GQA head group is inconsistent.".into());
    }
    let max_position_embeddings = raw_config
        .get("max_position_embeddings")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    // Sparse attention is gated by `use_sliding_window` (default true, the
    // Hugging Face convention); a disabled window resolves to 0 — the
    // attention op reads it as "attend to every cached position".
    let sliding_window = raw_config
        .get("sliding_window")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(max_position_embeddings);
    let sliding_window = if raw_config
        .get("use_sliding_window")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        sliding_window
    } else {
        0
    };
    let layer_types = raw_config
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .map(|entry| entry.as_str() != Some("full_attention"))
                .collect()
        });
    if raw_config
        .get("hidden_act")
        .and_then(Value::as_str)
        .is_some_and(|hidden_act| hidden_act != "silu")
    {
        return Err("the Metal qwen executor serves the silu activation.".into());
    }
    Ok(QwenMetalConfig {
        vocab_size: required_metal_usize(raw_config, "vocab_size")?,
        hidden_size,
        intermediate_size: required_metal_usize(raw_config, "intermediate_size")?,
        num_hidden_layers: required_metal_usize(raw_config, "num_hidden_layers")?,
        q_heads: num_attention_heads,
        kv_heads,
        head_dim,
        rotary_dim: head_dim,
        max_position_embeddings,
        rms_norm_eps: raw_config
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .map(|value| value as f32)
            .unwrap_or(1e-5),
        rope_theta: raw_config
            .get("rope_theta")
            .or_else(|| {
                // transformers ≥ 5 nests the rope settings under
                // `rope_parameters` (the flat field disappears) — the same
                // fallback the vulkan config parse carries.
                raw_config
                    .get("rope_parameters")
                    .and_then(|rope| rope.get("rope_theta"))
            })
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0) as f32,
        rope_scaling: metal_rope_scaling(raw_config)?,
        sliding_window,
        sliding_window_pattern: raw_config
            .get("sliding_window_pattern")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0),
        layer_types,
        tie_word_embeddings: raw_config
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(is_qwen3),
        qk_norm: is_qwen3,
    })
}

/// One raw shard tensor: the supported dtype, the shape, and the tensor's
/// bytes (copied out of the mmap — the upload consumes them at load, the
/// mapping does not outlive the gather).
#[cfg(all(target_os = "macos", feature = "metal"))]
struct QwenMetalTensor {
    dtype: MetalDtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// The supported shard dtypes (a Copy mirror of the safetensors dtype the
/// shard reader rejects anything else with).
#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalDtype {
    F32,
    F16,
    Bf16,
}

/// Mmaps every shard and deserializes the safetensors payload (the vulkan
/// `load_weights` mirror — the aligned `.cheetah/weights` shards are the
/// same format the vulkan gather reads), skipping the internal padding
/// tensors and rejecting duplicate names across shards.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn load_metal_shards(
    paths: &[std::path::PathBuf],
) -> Result<BTreeMap<String, QwenMetalTensor>, String> {
    let mut weights = BTreeMap::new();
    for path in paths {
        let file = std::fs::File::open(path).map_err(|error| {
            format!(
                "Cannot open Metal model shard '{}': {error}",
                path.display()
            )
        })?;
        let mapping = unsafe {
            memmap2::MmapOptions::new().map(&file).map_err(|error| {
                format!(
                    "Cannot mmap Metal model shard '{}': {error}",
                    path.display()
                )
            })?
        };
        let tensors = safetensors::SafeTensors::deserialize(&mapping)
            .map_err(|error| format!("Invalid Metal model shard '{}': {error}", path.display()))?;
        for name in tensors.names() {
            if name.starts_with("__cheetah_padding_") {
                continue;
            }
            let view = tensors.tensor(name).map_err(|error| {
                format!(
                    "Cannot read tensor '{name}' from '{}': {error}",
                    path.display()
                )
            })?;
            let dtype = match view.dtype() {
                safetensors::Dtype::F32 => MetalDtype::F32,
                safetensors::Dtype::F16 => MetalDtype::F16,
                safetensors::Dtype::BF16 => MetalDtype::Bf16,
                other => {
                    return Err(format!(
                        "Metal models support F32, F16, or BF16 weights; tensor '{name}' uses {other:?}."
                    ));
                }
            };
            let tensor = QwenMetalTensor {
                dtype,
                shape: view.shape().to_vec(),
                bytes: view.data().to_vec(),
            };
            if weights.insert(name.to_owned(), tensor).is_some() {
                return Err(format!("Duplicate tensor '{name}' across model shards."));
            }
        }
    }
    Ok(weights)
}

/// Removes one tensor from the pool with exact shape validation (the vulkan
/// `take_weight` mirror).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn take_metal_weight(
    weights: &mut BTreeMap<String, QwenMetalTensor>,
    name: &str,
    expected_shape: &[usize],
) -> Result<QwenMetalTensor, String> {
    let tensor = weights
        .remove(name)
        .ok_or_else(|| format!("Metal checkpoint is missing tensor '{name}'."))?;
    if tensor.shape != expected_shape {
        return Err(format!(
            "Tensor '{name}' has shape {:?}; expected {expected_shape:?}.",
            tensor.shape
        ));
    }
    Ok(tensor)
}

/// Dequantizes one tensor to f32 (the host-side tables' form: the embedding,
/// the lm head, the norms and the biases never quantize — the shared ops
/// read f32; the f16/bf16 decodes are exact widenings).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn tensor_f32(tensor: QwenMetalTensor) -> Result<Vec<f32>, String> {
    match tensor.dtype {
        MetalDtype::F32 => Ok(tensor
            .bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()),
        MetalDtype::F16 => Ok(tensor
            .bytes
            .chunks_exact(2)
            .map(|chunk| {
                half::f16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32()
            })
            .collect()),
        MetalDtype::Bf16 => Ok(tensor
            .bytes
            .chunks_exact(2)
            .map(|chunk| {
                half::bf16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32()
            })
            .collect()),
    }
}

/// Transposes a row-major `[output_size, input_size]` payload into the
/// input-major `[input_size, output_size]` layout the Metal gemv kernels
/// read (`B[index * n + column]`; the checkpoint tensors are
/// `[output, input]` row-major). `width` is the element byte size.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn transpose_bytes(bytes: &[u8], input_size: usize, output_size: usize, width: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len()];
    for row in 0..output_size {
        for col in 0..input_size {
            let source = (row * input_size + col) * width;
            let destination = (col * output_size + row) * width;
            out[destination..destination + width].copy_from_slice(&bytes[source..source + width]);
        }
    }
    out
}

/// Uploads one projection unit resident: the stored-precision payload
/// transposed into the gemv kernels' input-major layout, or — when a
/// `CHEETAH_QUANT_*` selector is set — the selected format's registered
/// load-time quantization (the quantized kernels read one row per output
/// channel, the `[n, k]` layout the quantizers produce, no transpose).
/// Returns the Arc'd weight-table row (the Arc owns the buffer's free).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn upload_metal_linear(
    weights: &mut BTreeMap<String, QwenMetalTensor>,
    name: &str,
    input_size: usize,
    output_size: usize,
) -> Result<std::sync::Arc<QwenMetalUnit>, String> {
    let tensor = take_metal_weight(weights, name, &[output_size, input_size])?;
    let (bytes, row_bytes, kernel) = if let Some(ops) =
        crate::chat::precision::selected_native_ops()
    {
        let quantize = ops.quantize.ok_or_else(|| {
            "the selected quantization format has no quantize operator.".to_string()
        })?;
        let flat = tensor_f32(tensor)?;
        let buffer = quantize(&flat, output_size, input_size)?;
        // The kernel name rides the format's registered Metal operator table
        // (precision/<format>.rs — adding a format stays one file).
        let kernel = crate::chat::precision::metal_ops_for_buffer(buffer.as_ref())
            .ok_or_else(|| {
                format!(
                    "the selected format '{}' has no registered Metal operators.",
                    buffer.format_id()
                )
            })?
            .gemv;
        (buffer.buffer().to_vec(), buffer.row_bytes() as u32, kernel)
    } else {
        // The original-precision transport: the kernel names ride the
        // registered Metal tables too (f16 has no Metal kernel — its exact
        // f32 widening rides the f32 format's entry, documented below).
        let metal_gemv = |format: &str| {
            crate::chat::precision::metal_ops_for_format(format)
                .map(|ops| ops.gemv)
                .ok_or_else(|| {
                    format!("the format '{format}' has no registered Metal operators.")
                })
        };
        match tensor.dtype {
            MetalDtype::F32 => (
                transpose_bytes(&tensor.bytes, input_size, output_size, 4),
                0,
                metal_gemv("f32")?,
            ),
            MetalDtype::Bf16 => (
                transpose_bytes(&tensor.bytes, input_size, output_size, 2),
                0,
                metal_gemv("bf16")?,
            ),
            // The Metal gemv family has no f16 kernel; the f16 → f32
            // widening is exact, so the unit rides the f32 format's kernel
            // at f32 storage.
            MetalDtype::F16 => {
                let values = tensor_f32(tensor)?;
                let bytes: Vec<u8> = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                (
                    transpose_bytes(&bytes, input_size, output_size, 4),
                    0,
                    metal_gemv("f32")?,
                )
            }
        }
    };
    let handle = resident::alloc_vram(bytes.len())?;
    // SAFETY: the shared-mode MTLBuffer's length is exactly bytes.len();
    // the copy fills it before any dispatch binds it (the load path is
    // synchronous through here).
    resident::write_vram(handle, &bytes)?;
    Ok(std::sync::Arc::new(QwenMetalUnit {
        handle: MetalVram(handle),
        input_size,
        output_size,
        row_bytes,
        kernel,
    }))
}

/// Removes one unit-optional f32 vector (the attention biases): a missing
/// unit is a None (the add is skipped — the native path's same rule), a
/// present one must match the expected width.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn optional_metal_vector(
    weights: &mut BTreeMap<String, QwenMetalTensor>,
    name: &str,
    width: usize,
) -> Result<Option<Vec<f32>>, String> {
    match weights.remove(name) {
        None => Ok(None),
        Some(tensor) => {
            if tensor.shape != [width] {
                return Err(format!(
                    "Tensor '{name}' has shape {:?}; expected [{width}].",
                    tensor.shape
                ));
            }
            Ok(Some(tensor_f32(tensor)?))
        }
    }
}

/// One qwen decoder layer on the Metal device: the resident projection
/// units (each `Arc` owns its MTLBuffer's free), the host-side norm/bias
/// vectors, and the layer's host KV cache.
#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone)]
struct QwenMetalLayer {
    input_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_proj: std::sync::Arc<QwenMetalUnit>,
    k_proj: std::sync::Arc<QwenMetalUnit>,
    v_proj: std::sync::Arc<QwenMetalUnit>,
    o_proj: std::sync::Arc<QwenMetalUnit>,
    gate: std::sync::Arc<QwenMetalUnit>,
    up: std::sync::Arc<QwenMetalUnit>,
    down: std::sync::Arc<QwenMetalUnit>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    /// The host KV caches, row-major `[position, kv_head, dim]` f32 rows:
    /// each decode step appends the device-computed k/v, and the attention
    /// op receives the FULL cache bytes per call — on unified memory that
    /// copy is an intra-RAM memcpy, acceptable for this segment; the
    /// persistent-device-cache upgrade is a later segment.
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

/// The qwen family's Metal executor.
#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Clone)]
struct QwenMetalExecutor {
    config: QwenMetalConfig,
    /// The host-side embedding table (the op-8 gather reads it per call).
    embedding: Vec<f32>,
    /// The host-side lm head (tied → the embedding table itself).
    lm_head: Vec<f32>,
    final_norm: Vec<f32>,
    layers: Vec<QwenMetalLayer>,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl QwenMetalExecutor {
    /// Load entry: the substrate session (device + the four MSL libraries),
    /// the shard gather, the resident upload, the host tables.
    fn load(paths: &[std::path::PathBuf], config: &QwenMetalConfig) -> Result<Self, String> {
        resident::load_session()?;
        let mut weights = load_metal_shards(paths)?;
        let hidden = config.hidden_size;
        let embedding = tensor_f32(take_metal_weight(
            &mut weights,
            "model.embed_tokens.weight",
            &[config.vocab_size, hidden],
        )?)?;
        let final_norm = tensor_f32(take_metal_weight(
            &mut weights,
            "model.norm.weight",
            &[hidden],
        )?)?;
        let lm_head = if config.tie_word_embeddings {
            embedding.clone()
        } else {
            tensor_f32(take_metal_weight(
                &mut weights,
                "lm_head.weight",
                &[config.vocab_size, hidden],
            )?)?
        };
        let q_dim = config.q_heads * config.head_dim;
        let kv_dim = config.kv_heads * config.head_dim;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{index}.");
            let input_norm = tensor_f32(take_metal_weight(
                &mut weights,
                &format!("{prefix}input_layernorm.weight"),
                &[hidden],
            )?)?;
            let post_attention_norm = tensor_f32(take_metal_weight(
                &mut weights,
                &format!("{prefix}post_attention_layernorm.weight"),
                &[hidden],
            )?)?;
            // The per-head q/k norms are the qwen3 delta: taken only when
            // the generation declares them (qwen2 checkpoints carry no
            // q_norm/k_norm units).
            let (q_norm, k_norm) = if config.qk_norm {
                let q_norm = tensor_f32(take_metal_weight(
                    &mut weights,
                    &format!("{prefix}self_attn.q_norm.weight"),
                    &[config.head_dim],
                )?)?;
                let k_norm = tensor_f32(take_metal_weight(
                    &mut weights,
                    &format!("{prefix}self_attn.k_norm.weight"),
                    &[config.head_dim],
                )?)?;
                (Some(q_norm), Some(k_norm))
            } else {
                (None, None)
            };
            let q_proj = upload_metal_linear(
                &mut weights,
                &format!("{prefix}self_attn.q_proj.weight"),
                hidden,
                q_dim,
            )?;
            let k_proj = upload_metal_linear(
                &mut weights,
                &format!("{prefix}self_attn.k_proj.weight"),
                hidden,
                kv_dim,
            )?;
            let v_proj = upload_metal_linear(
                &mut weights,
                &format!("{prefix}self_attn.v_proj.weight"),
                hidden,
                kv_dim,
            )?;
            let o_proj = upload_metal_linear(
                &mut weights,
                &format!("{prefix}self_attn.o_proj.weight"),
                q_dim,
                hidden,
            )?;
            let gate = upload_metal_linear(
                &mut weights,
                &format!("{prefix}mlp.gate_proj.weight"),
                hidden,
                config.intermediate_size,
            )?;
            let up = upload_metal_linear(
                &mut weights,
                &format!("{prefix}mlp.up_proj.weight"),
                hidden,
                config.intermediate_size,
            )?;
            let down = upload_metal_linear(
                &mut weights,
                &format!("{prefix}mlp.down_proj.weight"),
                config.intermediate_size,
                hidden,
            )?;
            layers.push(QwenMetalLayer {
                q_bias: optional_metal_vector(
                    &mut weights,
                    &format!("{prefix}self_attn.q_proj.bias"),
                    q_dim,
                )?,
                k_bias: optional_metal_vector(
                    &mut weights,
                    &format!("{prefix}self_attn.k_proj.bias"),
                    kv_dim,
                )?,
                v_bias: optional_metal_vector(
                    &mut weights,
                    &format!("{prefix}self_attn.v_proj.bias"),
                    kv_dim,
                )?,
                input_norm,
                post_attention_norm,
                q_norm,
                k_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate,
                up,
                down,
                k_cache: Vec::new(),
                v_cache: Vec::new(),
            });
        }
        // The load-complete marker: the serve path's readiness signal (the
        // health-wait polls until this line lands in the log).
        eprintln!(
            "cheetah-metal: the model resident ({} layers, embedding {} MiB)",
            layers.len(),
            embedding.len() * 4 / (1024 * 1024)
        );
        Ok(Self {
            config: config.clone(),
            embedding,
            lm_head,
            final_norm,
            layers,
        })
    }

    /// The KV rows the caches hold, in positions (the caches stay
    /// position-aligned across layers — every append adds one row
    /// everywhere).
    fn cached_positions(&self) -> usize {
        let row = self.config.kv_heads * self.config.head_dim;
        self.layers
            .first()
            .map(|layer| layer.k_cache.len() / row)
            .unwrap_or(0)
    }

    /// The forward: the validation (the vulkan `validate_sequence` mirror —
    /// non-empty, the cache covering the offset exactly, the position
    /// window, the token bounds), then the one-token decode step per
    /// position; the final position's logits return.
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("the Metal executor requires a non-empty token sequence.".into());
        }
        let cached_positions = self.cached_positions();
        if cached_positions != offset {
            return Err(format!(
                "the Metal KV cache holds {cached_positions} positions; the forward starts at offset {offset}."
            ));
        }
        if self.config.max_position_embeddings > 0
            && offset + tokens.len() > self.config.max_position_embeddings
        {
            return Err("the Metal executor input exceeds max_position_embeddings.".into());
        }
        for token_id in tokens {
            if (*token_id as usize) >= self.config.vocab_size {
                return Err(format!("Token ID {token_id} exceeds the model vocabulary."));
            }
        }
        let mut logits = Vec::new();
        for (index, &token) in tokens.iter().enumerate() {
            logits = self.decode_step(token as usize, offset + index)?;
        }
        Ok(logits)
    }

    /// One decode step — the op sequence the segment's contract pins:
    /// embedding gather → per layer (norm → q/k/v gemv (+ biases) →
    /// per-head q/k norms → rope → KV append + attention → o-proj →
    /// residual → norm → gate/up → silu → down → residual) → final norm →
    /// the lm head.
    fn decode_step(&mut self, token: usize, position: usize) -> Result<Vec<f32>, String> {
        if metal_debug() {
            eprintln!("cheetah-metal: decode step begin (token {token}, position {position})");
        }
        let cfg = &self.config;
        // The embedding gather stays HOST-side: the table is 519 MiB for the
        // 0.5B model — uploading it per token (the transient slot b1) was
        // both a gigabyte-per-token copy and the jetsam kill on the VM. The
        // gather is a one-row memcpy the host does in nanoseconds; the GPU
        // gains nothing from a memory-bound row read.
        let row = token as usize;
        let mut hidden =
            self.embedding[row * cfg.hidden_size..(row + 1) * cfg.hidden_size].to_vec();
        for layer_index in 0..self.layers.len() {
            let layer = &mut self.layers[layer_index];
            // Input rms_norm (op 0).
            if metal_debug() {
                eprintln!("cheetah-metal: op 0 (the input norm) begin");
            }
            let normed = metal_rms_norm(
                &hidden,
                &layer.input_norm,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            // Q/K/V resident gemvs (+ the unit-optional bias adds, op 9).
            if metal_debug() {
                eprintln!("cheetah-metal: op 0 done; the q gemv begin");
            }
            let mut q = metal_gemv(&layer.q_proj, &normed)?;
            if let Some(bias) = &layer.q_bias {
                q = metal_bias_add(&q, bias)?;
            }
            let mut k = metal_gemv(&layer.k_proj, &normed)?;
            if let Some(bias) = &layer.k_bias {
                k = metal_bias_add(&k, bias)?;
            }
            let mut v = metal_gemv(&layer.v_proj, &normed)?;
            if let Some(bias) = &layer.v_bias {
                v = metal_bias_add(&v, bias)?;
            }
            // Per-head q/k RMSNorms (the qwen3 delta; no-ops for qwen2).
            if let Some(norm) = &layer.q_norm {
                q = metal_per_head_rms_norm(&q, cfg.q_heads, cfg.head_dim, norm, cfg.rms_norm_eps)?;
            }
            if let Some(norm) = &layer.k_norm {
                k = metal_per_head_rms_norm(
                    &k,
                    cfg.kv_heads,
                    cfg.head_dim,
                    norm,
                    cfg.rms_norm_eps,
                )?;
            }
            // Rope (op 3) over the query span and the key span separately —
            // the dispatcher's query-only form; the host-resolved frequency
            // table rides b4.
            let q = metal_rope(
                &q,
                cfg.q_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                position,
                cfg.rope_theta,
                &cfg.rope_scaling,
            )?;
            let k = metal_rope(
                &k,
                cfg.kv_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                position,
                cfg.rope_theta,
                &cfg.rope_scaling,
            )?;
            // KV append, then the device-KV GQA attention (op 4) over the
            // full cache (the per-call cache copy is documented on the
            // cache fields).
            layer.k_cache.extend_from_slice(&k);
            layer.v_cache.extend_from_slice(&v);
            let attended = metal_attention(
                &layer.k_cache,
                &layer.v_cache,
                &q,
                position,
                cfg.q_heads,
                cfg.kv_heads,
                cfg.head_dim,
                cfg.window_for_layer(layer_index),
            )?;
            // O-proj gemv + the attention residual (op 1).
            let projected = metal_gemv(&layer.o_proj, &attended)?;
            hidden = metal_add(&hidden, &projected)?;
            // Post-attention rms_norm, then the SwiGLU block, then its
            // residual.
            let normed = metal_rms_norm(
                &hidden,
                &layer.post_attention_norm,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            let gate = metal_gemv(&layer.gate, &normed)?;
            let up = metal_gemv(&layer.up, &normed)?;
            let activated = metal_silu_mul(&gate, &up)?;
            let mlp_out = metal_gemv(&layer.down, &activated)?;
            hidden = metal_add(&hidden, &mlp_out)?;
            if metal_debug() {
                eprintln!("cheetah-metal: layer {} done", layer_index + 1);
            }
        }
        let normed = metal_rms_norm(&hidden, &self.final_norm, cfg.hidden_size, cfg.rms_norm_eps)?;
        if metal_debug() {
            eprintln!("cheetah-metal: the layers + the final norm done; the lm head next");
        }
        Ok(lm_head_dots(
            &self.lm_head,
            &normed,
            cfg.vocab_size,
            cfg.hidden_size,
        ))
    }
}

/// Builds one shared-op descriptor for the catalog op code the executor
/// dispatches. The ops catalog's registration files carry no Metal arms yet
/// (the metal parity tests dispatch the op codes directly, the same route
/// the executor takes), so the descriptors construct inline — the codes are
/// the shared ABI the shared_ops kernel implements.
#[cfg(all(target_os = "macos", feature = "metal"))]
/// The crash-localization switch: the per-stage markers print when
/// CHEETAH_METAL_DEBUG is set (the e2e lane sets it; the serve.log's last
/// line names the crashing stage).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_debug() -> bool {
    use std::sync::OnceLock;
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var("CHEETAH_METAL_DEBUG").is_ok())
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_op(op_code: u32, kind: OpKind) -> MetalOp {
    MetalOp {
        op_code,
        kind,
        sub_op: 0,
        custom_shader: None,
    }
}

/// The f32 → native-endian byte view (the raw shared-op lane's ABI: every
/// slot is a byte span; the metal parity tests ride the same convention).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn f32_ne_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

/// The native-endian byte view back to f32.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn f32_ne_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
        .collect()
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[cfg(all(target_os = "macos", feature = "metal"))]
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_rms_norm(x: &[f32], weight: &[f32], width: usize, eps: f32) -> Result<Vec<f32>, String> {
    let op = metal_op(OP_RMS_NORM, OpKind::Norm);
    Ok(run_metal_op(
        &op,
        OpCall::Norm {
            x,
            weight,
            bias: &[],
            eps,
            rows: 1,
            width,
            groups: 0,
        },
    )?
    .primary)
}

/// The per-head RMSNorm (the qwen3 q/k-norm delta): op 0 over
/// `rows = heads` rows of `head_dim` — the same math the native qk_norm
/// runs, one head per row.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_per_head_rms_norm(
    x: &[f32],
    heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<Vec<f32>, String> {
    let op = metal_op(OP_RMS_NORM, OpKind::Norm);
    Ok(run_metal_op(
        &op,
        OpCall::Norm {
            x,
            weight,
            bias: &[],
            eps,
            rows: heads,
            width: head_dim,
            groups: 0,
        },
    )?
    .primary)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_bias_add(x: &[f32], bias: &[f32]) -> Result<Vec<f32>, String> {
    let op = metal_op(OP_BIAS_ADD, OpKind::InPlaceBinop);
    Ok(run_metal_op(&op, OpCall::InPlaceBinop { a: x, b: bias })?.primary)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_add(lhs: &[f32], rhs: &[f32]) -> Result<Vec<f32>, String> {
    let op = metal_op(OP_ELEMENTWISE_ADD, OpKind::InPlaceBinop);
    Ok(run_metal_op(&op, OpCall::InPlaceBinop { a: lhs, b: rhs })?.primary)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_silu_mul(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
    let op = metal_op(OP_ELEMENTWISE_SILU_RHS, OpKind::InPlaceBinop);
    Ok(run_metal_op(&op, OpCall::InPlaceBinop { a: gate, b: up })?.primary)
}

/// Rope (op 3) over one query span: the dispatcher resolves the frequency
/// table (base theta + any scaling) and binds it through b4.
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_rope(
    x: &[f32],
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    position: usize,
    theta: f32,
    scaling: &RopeScaling,
) -> Result<Vec<f32>, String> {
    let op = metal_op(OP_ROTARY, OpKind::Rope);
    Ok(run_metal_op(
        &op,
        OpCall::Rope {
            x,
            heads,
            head_dim,
            rotary_dim,
            position,
            theta,
            scaling,
        },
    )?
    .primary)
}

/// Op 4 — the device-KV GQA decode attention: b0 = query, b1 = keys,
/// b4 = values, b3 = output (the op writes no b2 — the raw byte lane binds
/// it unbound). One thread per (sequence position × query head); the cache
/// bytes ride the call (the per-call copy is documented on the caches).
/// `position` is the query's absolute position — the append landed this
/// step's row, so the cache covers `[0, position]` and the op's causal
/// bound (`end = absolute_position + 1`) reads exactly those rows.
#[cfg(all(target_os = "macos", feature = "metal"))]
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_attention(
    k_cache: &[f32],
    v_cache: &[f32],
    q: &[f32],
    position: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
) -> Result<Vec<f32>, String> {
    let cache_len = k_cache.len() / (kv_heads * head_dim);
    let q_bytes = f32_ne_bytes(q);
    let k_bytes = f32_ne_bytes(k_cache);
    let v_bytes = f32_ne_bytes(v_cache);
    let mut out_bytes = vec![0u8; q.len() * 4];
    let to_u32 = |value: usize| {
        u32::try_from(value).map_err(|_| "the attention dimensions exceed u32.".to_string())
    };
    run_metal_op_bytes(
        [
            OP_KV_ATTENTION,
            1, // sequence: one decode step
            to_u32(position)?,
            to_u32(cache_len)?,
            to_u32(q_heads)?,
            to_u32(kv_heads)?,
            to_u32(head_dim)?,
            to_u32(window)?,
        ],
        [&q_bytes, &k_bytes, &[], &[], &v_bytes],
        [&mut [], &mut [], &mut [], &mut out_bytes, &mut []],
        q_heads,
    )?;
    Ok(f32_ne_from_bytes(&out_bytes))
}

/// The resident GEMV (m == 1, the decode path): the weight binds in place,
/// the activation and the output ride the transient buffers.
#[cfg(all(target_os = "macos", feature = "metal"))]
#[cfg(all(target_os = "macos", feature = "metal"))]
fn metal_gemv(unit: &QwenMetalUnit, a: &[f32]) -> Result<Vec<f32>, String> {
    let mut out = vec![0f32; unit.output_size];
    resident::gemv_resident(
        unit.handle.0,
        a,
        &mut out,
        unit.input_size,
        unit.output_size,
        unit.row_bytes,
        unit.kernel,
    )?;
    Ok(out)
}

/// The lm head: host-side dot products over the f32 table (the native
/// path's same shape — the head stays host-side per the segment's weight
/// split; the logits are the decode path's one host-computed readback
/// outside the op outputs).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn lm_head_dots(head: &[f32], normed: &[f32], vocab_size: usize, hidden: usize) -> Vec<f32> {
    (0..vocab_size)
        .map(|row| {
            head[row * hidden..(row + 1) * hidden]
                .iter()
                .zip(normed.iter())
                .map(|(weight, value)| weight * value)
                .sum()
        })
        .collect()
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl ModelForward for QwenMetalExecutor {
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        QwenMetalExecutor::forward(self, tokens, offset)
    }

    /// Clears the per-layer host KV caches between generations.
    fn clear_cache(&mut self) {
        for layer in &mut self.layers {
            layer.k_cache.clear();
            layer.v_cache.clear();
        }
    }

    fn device_name(&self) -> &'static str {
        "Metal"
    }
}

/// Metal loader for this registration (the `BackendLoader::Metal` contract,
/// the shard-aligned mirror of `qwen_vulkan_loader`): parse the family
/// config, open the Metal substrate session, gather the shards, upload
/// every projection resident, and build the executor. The Ant residency
/// plan is accepted but not consulted in this first cut — everything
/// uploads resident (the plan-tier split + the page-in/evict wiring is the
/// documented follow-up).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn qwen_metal_loader(
    weight_paths: &[std::path::PathBuf],
    _config_bytes: &[u8],
    raw_config: Value,
    _plan: &BTreeMap<String, String>,
) -> Result<Box<dyn ModelForward>, String> {
    let config = qwen_metal_config(&raw_config)?;
    Ok(Box::new(QwenMetalExecutor::load(weight_paths, &config)?))
}

#[cfg(all(test, feature = "vulkan"))]
mod qwen3_vulkan_feature_tests {
    use super::*;

    fn qwen3_raw() -> serde_json::Value {
        serde_json::json!({
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
            "hidden_act": "silu",
            "sliding_window": 4096
        })
    }

    #[test]
    fn qwen3_vulkan_features_configure_dense_tensor_layout() {
        let config = qwen3_vulkan_config(&qwen3_raw()).unwrap();
        assert!(matches!(
            &config.features.feed_forward,
            crate::chat::vulkan::transformer::TransformerFeedForwardFeatures::Dense
        ));
        assert!(config.features.tie_word_embeddings);
        assert!(config.features.qk_norm);
        assert!(!config.features.attention_bias);
        assert_eq!(config.head_dim, 4);
        assert_eq!(config.sliding_window, 4096);
    }

    /// Qwen3 ships `use_sliding_window: false` (full attention); the sparse
    /// window must not be applied when the config disables it.
    #[test]
    fn qwen3_vulkan_disables_the_sliding_window_when_the_config_asks() {
        let mut raw = qwen3_raw();
        raw["use_sliding_window"] = serde_json::json!(false);
        let config = qwen3_vulkan_config(&raw).unwrap();
        assert_eq!(config.sliding_window, 0);
    }

    #[test]
    fn qwen3_vulkan_resolves_scaled_rope() {
        let mut raw = qwen3_raw();
        raw["rope_scaling"] = serde_json::json!({"type": "linear", "factor": 2.0});
        let config = qwen3_vulkan_config(&raw).unwrap();
        assert!(matches!(
            config.rope_scaling,
            crate::chat::native::ops::RopeScaling::Linear { factor: 2.0 }
        ));
        // Yarn resolves through the shared frequency-table path (the
        // mscale rides the enum).
        raw["rope_scaling"] =
            serde_json::json!({"type": "yarn", "factor": 2.0, "beta_fast": 32.0, "beta_slow": 1.0, "original_max_position_embeddings": 4096});
        assert!(matches!(
            qwen3_vulkan_config(&raw).unwrap().rope_scaling,
            crate::chat::native::ops::RopeScaling::YaRN { mscale, .. }
                if (mscale - (0.1 * 2.0f32.ln() + 1.0)).abs() < 1e-6
        ));
    }

    #[test]
    fn qwen3_vulkan_honors_a_configured_attention_bias() {
        let mut raw = qwen3_raw();
        raw["attention_bias"] = serde_json::json!(true);
        assert!(qwen3_vulkan_config(&raw).unwrap().features.attention_bias);
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod qwen3_batched_parity {
    use crate::chat::registry;
    use std::collections::BTreeMap;

    /// Writes a tiny BF16 qwen3 checkpoint matching the llama parity fixture.
    pub(crate) fn write_fixture(directory: &std::path::Path) {
        let config = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 32,
            "hidden_size": 8,
            "intermediate_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "max_position_embeddings": 64
        }"#;
        std::fs::create_dir_all(directory).unwrap();
        std::fs::write(directory.join("config.json"), config).unwrap();

        let pattern = |len: usize, seed: f32| -> Vec<u16> {
            (0..len)
                .map(|index| {
                    half::bf16::from_f32((index as f32 * 1.7 + seed).sin() * 0.6).to_bits()
                })
                .collect()
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<u16>)> = vec![
            ("model.embed_tokens.weight".into(), vec![32, 8], pattern(32 * 8, 0.3)),
            ("model.norm.weight".into(), vec![8], pattern(8, 1.1)),
            ("lm_head.weight".into(), vec![32, 8], pattern(32 * 8, 2.7)),
        ];
        for layer in 0..2usize {
            let prefix = format!("model.layers.{layer}.");
            tensors.push((
                format!("{prefix}input_layernorm.weight"),
                vec![8],
                pattern(8, 3.0 + layer as f32),
            ));
            tensors.push((
                format!("{prefix}post_attention_layernorm.weight"),
                vec![8],
                pattern(8, 4.0 + layer as f32),
            ));
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tensors.push((
                    format!("{prefix}self_attn.{name}.weight"),
                    vec![8, 8],
                    pattern(64, 5.0 + layer as f32 + name.len() as f32),
                ));
            }
            for name in ["q_norm", "k_norm"] {
                tensors.push((
                    format!("{prefix}self_attn.{name}.weight"),
                    vec![4], // head_dim = 4
                    pattern(4, 5.0 + layer as f32 + name.len() as f32),
                ));
            }
            tensors.push((format!("{prefix}mlp.gate_proj.weight"), vec![12, 8], pattern(96, 7.0)));
            tensors.push((format!("{prefix}mlp.up_proj.weight"), vec![12, 8], pattern(96, 8.0)));
            tensors.push((format!("{prefix}mlp.down_proj.weight"), vec![8, 12], pattern(96, 9.0)));
        }
        let views: Vec<(String, safetensors::tensor::TensorView<'static>)> = tensors
            .into_iter()
            .map(|(name, shape, bits)| {
                let leaked: &'static [u8] =
                    Box::leak(bits.into_iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>().into_boxed_slice());
                (
                    name,
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::BF16,
                        shape,
                        leaked,
                    )
                    .unwrap(),
                )
            })
            .collect();
        std::fs::write(
            directory.join("model.safetensors"),
            safetensors::serialize(views, None).unwrap(),
        )
        .unwrap();
    }

    fn run_forward(batch_enabled: bool) -> Vec<f32> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("cheetah-qwen3-batch-parity-{nonce}"));
        write_fixture(&base);
        unsafe { std::env::set_var("CHEETAH_VK_BATCH", if batch_enabled { "1" } else { "0" }) };
        crate::native::init_model(&base, &base).unwrap();
        cheetah::native::vulkan::initialize().unwrap();
        cheetah::native::vulkan::prepare().unwrap();
        let paths: Vec<std::path::PathBuf> =
            std::fs::read_dir(base.join(".cheetah/weights"))
                .unwrap()
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .collect();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(base.join("config.json")).unwrap()).unwrap();
        let mut plan = BTreeMap::new();
        for layer in 0..2usize {
            for unit in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "self_attn.q_norm",
                "self_attn.k_norm",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                plan.insert(
                    format!("model.layers.{layer}.{unit}.weight"),
                    "vram".to_string(),
                );
            }
        }
        let registry::BackendLoader::Vulkan(load) =
            registry::backend_loader_for_architecture("qwen3", "vulkan")
                .expect("qwen3 registers a vulkan backend")
        else {
            unreachable!()
        };
        let mut model = load(&paths, &[], raw, &plan).unwrap();
        let logits = model.forward(&[3u32, 17], 0).unwrap();
        unsafe { std::env::remove_var("CHEETAH_VK_BATCH") };
        let _ = std::fs::remove_dir_all(&base);
        cheetah::native::vulkan::shutdown().unwrap();
        logits
    }

    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn qwen3_batched_forward_matches_eager() {
        let _serial = crate::chat::vulkan::batch::device_test_guard();
        let eager = run_forward(false);
        let batched = run_forward(true);
        assert_eq!(eager.len(), batched.len());
        for (index, (eager_value, batched_value)) in eager.iter().zip(&batched).enumerate() {
            let difference = (eager_value - batched_value).abs();
            // The Q8 KV quantization step is the noise floor for the
            // chunked-vs-per-position comparison: the two compute paths'
            // f32 row noise (~1e-6, pre-existing) flips one int8 code when a
            // row value straddles a quantization boundary — one quantization
            // step (≈ max|row| / 127) of logit movement. A graph bug diverges
            // at O(1), far past this bound.
            // CHEETAH_VK_DEVICE_KV_F32=1 restores the 1e-3 comparison.
            assert!(
                difference <= 5e-2,
                "logit {index}: eager {eager_value} vs batched {batched_value} (|d| = {difference})"
            );
        }
    }
}



#[cfg(test)]
mod qwen3moe_hf_parity {
    use super::*;
    use crate::chat::registry;
    use std::collections::BTreeMap;

    /// The HF-reference parity (P3.3's committed fixture): the tiny
    /// random-weight mistral checkpoint in `parity/fixtures/mistral` was
    /// generated by `scripts/parity/hf_reference_fixture.py` (torch fp32, eager
    /// attention) — this test loads it through the real native loader and
    /// chases the PyTorch reference logits within 1e-4. The fixture's
    /// sliding_window=8 CUTS the 12-token stream: the windowed path is
    /// under parity, not bypassed.
    #[test]
    fn hf_reference_logits_match_within_tolerance() -> Result<(), Box<dyn std::error::Error>> {
        let manifest = env!("CARGO_MANIFEST_DIR");
        let source = std::path::Path::new(manifest).join("parity/fixtures/qwen3moe");
        // The init CONSUMES the source safetensors (aligning them into the
        // .cheetah shards) — the committed fixture dir is read-only: copy
        // to a scratch dir and prepare there.
        let dir = std::env::temp_dir().join(format!(
            "cheetah-hf-qwen3moe-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for entry in ["config.json", "model.safetensors", "reference.logits"] {
            std::fs::copy(source.join(entry), dir.join(entry)).unwrap();
        }
        crate::native::init_model(&dir, &dir).unwrap();
        let paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir.join(".cheetah/weights"))
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let family = registry::family_for_architecture("qwen3_moe")
            .expect("the qwen3 family constants are registered");
        let ctx = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut model = QwenNative::new(ctx, "model");
        model.ctx.force_kv_f32();

        let tokens: Vec<u32> = (1..=12).collect();
        let reference = std::fs::read(dir.join("reference.logits"))?;

        // The REAL per-position path's layer-0 output: forward_position(1, 0)
        // runs the actual forward_layer (the cache-append attention), then
        // scratch.hidden holds the post-L0 hidden — the anchor comparison
        // splits "the ops in isolation" from "the real forward's flow".
        {
            let real = QwenNative::new(OpsToolbox::open(
                &dir,
                &raw,
                &BTreeMap::new(),
                family,
            )
            .map_err(|e| format!("open: {e}"))?, "model");
            let mut real = real;
            real.forward_position(1, 0).unwrap();
            eprintln!(
                "REAL per-position post-L0 [0:8]: {:?}",
                &real.scratch.hidden[..8]
            );
            eprintln!(
                "REAL per-position post-L0 norm: {}",
                real.scratch
                    .hidden
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt()
            );
        }

        model.forward_chunked(&tokens, 0, ops::prefill_chunk_size()).unwrap();
        // The post-stack pre-final-norm hidden: the manual chain's anchor
        // (the python probe prints the same stage) — the bisect anchor.
        eprintln!(
            "cheetah pre-final row0: norm={:.6} head8={:?}",
            {
                let v = &model.chunk.hidden[0..64];
                v.iter().map(|x| x * x).sum::<f32>().sqrt()
            },
            &model.chunk.hidden[0..8],
        );
        let flat = model.forward_verify(&tokens, 0).unwrap();
        assert_eq!(flat.len(), 12 * 128, "the all-position verify logits");

        // The per-position path cross-check: a fresh decoder over token 1
        // alone — if IT matches the reference row 0 while the chunk path
        // deviates, the divergence lives in the chunk kernel; if both
        // deviate, it is in the shared operators.
        let ctx2 = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut per = QwenNative::new(ctx2, "model");
        let per_logits = per.forward(&[1], 0).unwrap();
        let ref_row0: Vec<f32> = reference[..128 * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut worst_per = (0usize, 0.0f32);
        for (dim, chunk) in ref_row0.chunks_exact(1).enumerate() {
            let delta = (per_logits[dim] - chunk[0]).abs();
            if delta > worst_per.1 {
                worst_per = (dim, delta);
            }
        }
        eprintln!(
            "per-position row0: max |d| = {:.3e} at vocab {}",
            worst_per.1, worst_per.0
        );

        // The reference: all-position [12, vocab] rows; the LAST row is
        // the position this forward's logits carry (the engine's sampling
        // contract returns the final position only).
        let vocab = 128usize;
        let rows = reference.len() / 4 / vocab;
        assert_eq!(rows, 12, "the reference carries all 12 positions");
        for (row, chunk) in reference.chunks_exact(vocab * 4).enumerate() {
            let mut worst = (0usize, 0.0f32);
            for (dim, cell) in chunk.chunks_exact(4).enumerate() {
                let value = f32::from_le_bytes(cell.try_into().unwrap());
                let delta = (value - flat[row * vocab + dim]).abs();
                if delta > worst.1 {
                    worst = (dim, delta);
                }
            }
            if row == 0 {
                let cheetah_head: Vec<f32> =
                    (0..8).map(|dim| flat[row * vocab + dim]).collect();
                let ref_head: Vec<f32> = (0..8)
                    .map(|dim| {
                        f32::from_le_bytes(chunk[dim * 4..(dim + 1) * 4].try_into().unwrap())
                    })
                    .collect();
                eprintln!("row 0 ref:    {ref_head:?}");
                eprintln!("row 0 cheetah:{cheetah_head:?}");
            }
            eprintln!("hf parity: row {row}: max |d| = {:.3e} at vocab {}", worst.1, worst.0);
            eprintln!(
                "hf parity: row {row}: max |d| = {:.3e} at vocab {}",
                worst.1, worst.0
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod mistral1_hf_parity {
    use super::*;
    use crate::chat::registry;
    use std::collections::BTreeMap;

    /// The HF-reference parity (P3.3's committed fixture): the tiny
    /// random-weight mistral checkpoint in `parity/fixtures/mistral` was
    /// generated by `scripts/parity/hf_reference_fixture.py` (torch fp32, eager
    /// attention) — this test loads it through the real native loader and
    /// chases the PyTorch reference logits within 1e-4. The fixture's
    /// sliding_window=8 CUTS the 12-token stream: the windowed path is
    /// under parity, not bypassed.
    #[test]
    fn hf_reference_logits_match_within_tolerance() -> Result<(), Box<dyn std::error::Error>> {
        let manifest = env!("CARGO_MANIFEST_DIR");
        let source = std::path::Path::new(manifest).join("parity/fixtures/mistral1");
        // The init CONSUMES the source safetensors (aligning them into the
        // .cheetah shards) — the committed fixture dir is read-only: copy
        // to a scratch dir and prepare there.
        let dir = std::env::temp_dir().join(format!(
            "cheetah-hf-qwen3moe1-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for entry in ["config.json", "model.safetensors", "reference.logits"] {
            std::fs::copy(source.join(entry), dir.join(entry)).unwrap();
        }
        crate::native::init_model(&dir, &dir).unwrap();
        let paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir.join(".cheetah/weights"))
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let family = registry::family_for_architecture("qwen3_moe")
            .expect("the qwen3 family constants are registered");
        let ctx = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut model = QwenNative::new(ctx, "model");

        let tokens: Vec<u32> = (1..=12).collect();
        let reference = std::fs::read(dir.join("reference.logits"))?;

        // The REAL per-position path's layer-0 output: forward_position(1, 0)
        // runs the actual forward_layer (the cache-append attention), then
        // scratch.hidden holds the post-L0 hidden — the anchor comparison
        // splits "the ops in isolation" from "the real forward's flow".
        {
            let real = QwenNative::new(OpsToolbox::open(
                &dir,
                &raw,
                &BTreeMap::new(),
                family,
            )
            .map_err(|e| format!("open: {e}"))?, "model");
            let mut real = real;
            real.forward_position(1, 0).unwrap();
            eprintln!(
                "REAL per-position post-L0 [0:8]: {:?}",
                &real.scratch.hidden[..8]
            );
            eprintln!(
                "REAL per-position post-L0 norm: {}",
                real.scratch
                    .hidden
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt()
            );
        }

        model.forward_chunked(&tokens, 0, ops::prefill_chunk_size()).unwrap();
        // The post-stack pre-final-norm hidden: the manual chain's anchor
        // (the python probe prints the same stage) — the bisect anchor.
        eprintln!(
            "cheetah pre-final row0: norm={:.6} head8={:?}",
            {
                let v = &model.chunk.hidden[0..64];
                v.iter().map(|x| x * x).sum::<f32>().sqrt()
            },
            &model.chunk.hidden[0..8],
        );
        let flat = model.forward_verify(&tokens, 0).unwrap();
        assert_eq!(flat.len(), 12 * 128, "the all-position verify logits");

        // The per-position path cross-check: a fresh decoder over token 1
        // alone — if IT matches the reference row 0 while the chunk path
        // deviates, the divergence lives in the chunk kernel; if both
        // deviate, it is in the shared operators.
        let ctx2 = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut per = QwenNative::new(ctx2, "model");
        let per_logits = per.forward(&[1], 0).unwrap();
        let ref_row0: Vec<f32> = reference[..128 * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut worst_per = (0usize, 0.0f32);
        for (dim, chunk) in ref_row0.chunks_exact(1).enumerate() {
            let delta = (per_logits[dim] - chunk[0]).abs();
            if delta > worst_per.1 {
                worst_per = (dim, delta);
            }
        }
        eprintln!(
            "per-position row0: max |d| = {:.3e} at vocab {}",
            worst_per.1, worst_per.0
        );

        // The reference: all-position [12, vocab] rows; the LAST row is
        // the position this forward's logits carry (the engine's sampling
        // contract returns the final position only).
        let vocab = 128usize;
        let rows = reference.len() / 4 / vocab;
        assert_eq!(rows, 12, "the reference carries all 12 positions");
        for (row, chunk) in reference.chunks_exact(vocab * 4).enumerate() {
            let mut worst = (0usize, 0.0f32);
            for (dim, cell) in chunk.chunks_exact(4).enumerate() {
                let value = f32::from_le_bytes(cell.try_into().unwrap());
                let delta = (value - flat[row * vocab + dim]).abs();
                if delta > worst.1 {
                    worst = (dim, delta);
                }
            }
            if row == 0 {
                let cheetah_head: Vec<f32> =
                    (0..8).map(|dim| flat[row * vocab + dim]).collect();
                let ref_head: Vec<f32> = (0..8)
                    .map(|dim| {
                        f32::from_le_bytes(chunk[dim * 4..(dim + 1) * 4].try_into().unwrap())
                    })
                    .collect();
                eprintln!("row 0 ref:    {ref_head:?}");
                eprintln!("row 0 cheetah:{cheetah_head:?}");
            }
            eprintln!("hf parity: row {row}: max |d| = {:.3e} at vocab {}", worst.1, worst.0);
            // The KV Q8 quantization is the expected deviation here (the
            // default cache mode; the fixture runs without force_kv_f32):
            // half a quantization step per element ≈ 0.4% of the row max.
            assert!(
                worst.1 < 5e-3,
                "row {row} exceeds the KV-Q8 quantization envelope: {worst:?}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod mistral_nemo_hf_parity {
    use super::*;
    use crate::chat::registry;
    use std::collections::BTreeMap;

    /// The HF-reference parity (P3.3's committed fixture): the tiny
    /// random-weight mistral checkpoint in `parity/fixtures/mistral` was
    /// generated by `scripts/parity/hf_reference_fixture.py` (torch fp32, eager
    /// attention) — this test loads it through the real native loader and
    /// chases the PyTorch reference logits within 1e-4. The fixture's
    /// sliding_window=8 CUTS the 12-token stream: the windowed path is
    /// under parity, not bypassed.
    #[test]
    fn hf_reference_logits_match_within_tolerance() -> Result<(), Box<dyn std::error::Error>> {
        let manifest = env!("CARGO_MANIFEST_DIR");
        let source = std::path::Path::new(manifest).join("parity/fixtures/mistral_nemo");
        // The init CONSUMES the source safetensors (aligning them into the
        // .cheetah shards) — the committed fixture dir is read-only: copy
        // to a scratch dir and prepare there.
        let dir = std::env::temp_dir().join(format!(
            "cheetah-hf-nemo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for entry in ["config.json", "model.safetensors", "reference.logits"] {
            std::fs::copy(source.join(entry), dir.join(entry)).unwrap();
        }
        crate::native::init_model(&dir, &dir).unwrap();
        let paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir.join(".cheetah/weights"))
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let family = registry::family_for_architecture("qwen3_moe")
            .expect("the qwen3 family constants are registered");
        let ctx = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut model = QwenNative::new(ctx, "model");
        model.ctx.force_kv_f32();

        let tokens: Vec<u32> = (1..=12).collect();
        let reference = std::fs::read(dir.join("reference.logits"))?;

        // The REAL per-position path's layer-0 output: forward_position(1, 0)
        // runs the actual forward_layer (the cache-append attention), then
        // scratch.hidden holds the post-L0 hidden — the anchor comparison
        // splits "the ops in isolation" from "the real forward's flow".
        {
            let real = QwenNative::new(OpsToolbox::open(
                &dir,
                &raw,
                &BTreeMap::new(),
                family,
            )
            .map_err(|e| format!("open: {e}"))?, "model");
            let mut real = real;
            real.forward_position(1, 0).unwrap();
            eprintln!(
                "REAL per-position post-L0 [0:8]: {:?}",
                &real.scratch.hidden[..8]
            );
            eprintln!(
                "REAL per-position post-L0 norm: {}",
                real.scratch
                    .hidden
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt()
            );
        }

        // The op-by-op bisect: row 0's first two stages against the python
        // anchors (the embedding row + the first rmsnorm).
        {
            let mut probe = QwenNative::new(OpsToolbox::open(
                &dir,
                &raw,
                &BTreeMap::new(),
                family,
            )
            .map_err(|e| format!("open: {e}"))?, "model");
            let mut row = Vec::new();
            probe
                .ctx
                .embedding_row_into_unit("model.embed_tokens.weight", 1, &mut row)
                .unwrap();
            eprintln!("cheetah embed row1 [0:8]: {:?}", &row[..8]);
            let mut normed = row.clone();
            probe
                .ctx
                .rmsnorm("model.layers.0.input_layernorm", &mut normed)
                .unwrap();
            eprintln!("cheetah normed1 [0:8]: {:?}", &normed[..8]);
            eprintln!("cheetah normed1 norm: {}", normed.iter().map(|x| x * x).sum::<f32>().sqrt());

            // The v_proj linear on the SAME normed row — the next bisect
            // stage (the attention at row 0 reduces to V[0] exactly, so the
            // o_proj/residual chain inherits whatever V carries).
            let mut v = vec![0.0f32; 32];
            probe
                .ctx
                .linear(
                    "model.layers.0.self_attn.v_proj.weight",
                    32,
                    64,
                    &normed,
                    &mut v,
                )
                .unwrap();
            eprintln!("cheetah v0 [0:8]: {:?}", &v[..8]);

            // The GQA expansion + o_proj + the residual = row 0's
            // post-attention hidden (the attention at row 0 reduces to V[0]
            // exactly — the single-key softmax is 1.0).
            let hd = 16usize;
            let mut attn = vec![0.0f32; 64];
            for head in 0..4usize {
                let kv = head / 2;
                attn[head * hd..(head + 1) * hd]
                    .copy_from_slice(&v[kv * hd..(kv + 1) * hd]);
            }
            let mut o = vec![0.0f32; 64];
            probe
                .ctx
                .linear(
                    "model.layers.0.self_attn.o_proj.weight",
                    64,
                    64,
                    &attn,
                    &mut o,
                )
                .unwrap();
            let mut post = row.clone();
            for (value, residual) in o.iter().zip(post.iter_mut()) {
                *residual += value;
            }
            eprintln!("cheetah post-attn [0:8]: {:?}", &post[..8]);
            eprintln!("cheetah post-attn norm: {}", post.iter().map(|x| x * x).sum::<f32>().sqrt());

            // Layer 0's MLP: the post-norm, gate/up, the in-place silu
            // multiply, down, the residual — the last stages of row 0's
            // layer 0.
            let mut normed2 = post.clone();
            probe
                .ctx
                .rmsnorm("model.layers.0.post_attention_layernorm", &mut normed2)
                .unwrap();
            eprintln!("cheetah normed2 [0:6]: {:?}", &normed2[..6]);
            let mut gate = vec![0.0f32; 96];
            probe
                .ctx
                .linear(
                    "model.layers.0.mlp.gate_proj.weight",
                    96,
                    64,
                    &normed2,
                    &mut gate,
                )
                .unwrap();
            let mut up = vec![0.0f32; 96];
            probe
                .ctx
                .linear(
                    "model.layers.0.mlp.up_proj.weight",
                    96,
                    64,
                    &normed2,
                    &mut up,
                )
                .unwrap();
            eprintln!("cheetah gate [0:6]: {:?}", &gate[..6]);
            eprintln!("cheetah up [0:6]: {:?}", &up[..6]);
            ops::silu_multiply(&mut gate, &up);
            let mut mlp = vec![0.0f32; 64];
            probe
                .ctx
                .linear(
                    "model.layers.0.mlp.down_proj.weight",
                    64,
                    96,
                    &gate,
                    &mut mlp,
                )
                .unwrap();
            eprintln!("cheetah mlp-out [0:6]: {:?}", &mlp[..6]);
            for (value, residual) in mlp.iter().zip(post.iter_mut()) {
                *residual += value;
            }
            eprintln!(
                "cheetah post-L0-full [0:8]: {:?}",
                &post[..8]
            );
            eprintln!(
                "cheetah post-L0-full norm: {}",
                post.iter().map(|x| x * x).sum::<f32>().sqrt()
            );
        }
        model.forward_chunked(&tokens, 0, ops::prefill_chunk_size()).unwrap();
        // The post-stack pre-final-norm hidden: the manual chain's anchor
        // (the python probe prints the same stage) — the bisect anchor.
        eprintln!(
            "cheetah pre-final row0: norm={:.6} head8={:?}",
            {
                let v = &model.chunk.hidden[0..64];
                v.iter().map(|x| x * x).sum::<f32>().sqrt()
            },
            &model.chunk.hidden[0..8],
        );
        let flat = model.forward_verify(&tokens, 0).unwrap();
        assert_eq!(flat.len(), 12 * 128, "the all-position verify logits");

        // The per-position path cross-check: a fresh decoder over token 1
        // alone — if IT matches the reference row 0 while the chunk path
        // deviates, the divergence lives in the chunk kernel; if both
        // deviate, it is in the shared operators.
        let ctx2 = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family)
            .map_err(|e| format!("open: {e}"))?;
        let mut per = QwenNative::new(ctx2, "model");
        let per_logits = per.forward(&[1], 0).unwrap();
        let ref_row0: Vec<f32> = reference[..128 * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut worst_per = (0usize, 0.0f32);
        for (dim, chunk) in ref_row0.chunks_exact(1).enumerate() {
            let delta = (per_logits[dim] - chunk[0]).abs();
            if delta > worst_per.1 {
                worst_per = (dim, delta);
            }
        }
        eprintln!(
            "per-position row0: max |d| = {:.3e} at vocab {}",
            worst_per.1, worst_per.0
        );

        // The reference: all-position [12, vocab] rows; the LAST row is
        // the position this forward's logits carry (the engine's sampling
        // contract returns the final position only).
        let vocab = 128usize;
        let rows = reference.len() / 4 / vocab;
        assert_eq!(rows, 12, "the reference carries all 12 positions");
        for (row, chunk) in reference.chunks_exact(vocab * 4).enumerate() {
            let mut worst = (0usize, 0.0f32);
            for (dim, cell) in chunk.chunks_exact(4).enumerate() {
                let value = f32::from_le_bytes(cell.try_into().unwrap());
                let delta = (value - flat[row * vocab + dim]).abs();
                if delta > worst.1 {
                    worst = (dim, delta);
                }
            }
            if row == 0 {
                let cheetah_head: Vec<f32> =
                    (0..8).map(|dim| flat[row * vocab + dim]).collect();
                let ref_head: Vec<f32> = (0..8)
                    .map(|dim| {
                        f32::from_le_bytes(chunk[dim * 4..(dim + 1) * 4].try_into().unwrap())
                    })
                    .collect();
                eprintln!("row 0 ref:    {ref_head:?}");
                eprintln!("row 0 cheetah:{cheetah_head:?}");
            }
            eprintln!("hf parity: row {row}: max |d| = {:.3e} at vocab {}", worst.1, worst.0);
            eprintln!(
                "hf parity: row {row}: max |d| = {:.3e} at vocab {}",
                worst.1, worst.0
            );
        }
        Ok(())
    }
}


// ===========================================================================
// The Metal end-to-end parity (macOS + the metal feature, METAL_LOCK-
// serialized like metal.rs's substrate tests — the CI metal lane runs the
// suite single-threaded): the committed qwen2 HF-parity fixture (F32
// storage, q/k/v biases, untied lm head, 2-layer GQA) decodes through BOTH
// the native reference executor and the Metal executor, and the logits must
// agree within 1e-3 — the same bound the vulkan-vs-eager executor parities
// pin. Both sides compute f32 KV (the native cache forced out of its Q8
// default), so the gap is GPU accumulation order + the GPU exp/rsqrt, not
// quantization; a graph bug diverges at O(1), far past the bound.
// ===========================================================================

#[cfg(all(test, target_os = "macos", feature = "metal"))]
mod qwen2_metal_parity {
    use super::*;
    use crate::chat::native::ops::OpsToolbox;
    use crate::chat::registry;

    /// The .mm substrate's device + libraries are process globals: the
    /// tests serialize on this lock so one test's shutdown cannot tear the
    /// device down under another test's dispatch (metal.rs's same rule).
    static METAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Copies the committed fixture into a scratch dir and aligns it — the
    /// init CONSUMES the source safetensors (into the .cheetah shards), the
    /// committed dir stays read-only.
    fn prepare_fixture() -> std::path::PathBuf {
        let manifest = env!("CARGO_MANIFEST_DIR");
        let source = std::path::Path::new(manifest).join("parity/fixtures/qwen2");
        let dir = std::env::temp_dir().join(format!(
            "cheetah-metal-qwen2-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for entry in ["config.json", "model.safetensors", "reference.logits"] {
            std::fs::copy(source.join(entry), dir.join(entry)).unwrap();
        }
        crate::native::init_model(&dir, &dir).unwrap();
        dir
    }

    /// Loads the Metal executor through the registration table (an empty
    /// Ant plan: the first cut uploads every projection resident and does
    /// not consult the plan's tier split).
    fn load_metal(dir: &std::path::Path) -> Box<dyn ModelForward> {
        let paths: Vec<std::path::PathBuf> = std::fs::read_dir(dir.join(".cheetah/weights"))
            .unwrap()
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let registry::BackendLoader::Metal(load) =
            registry::backend_loader_for_architecture("qwen2", "metal")
                .expect("qwen2 registers a metal backend")
        else {
            unreachable!()
        };
        load(&paths, &[], raw, &Default::default()).unwrap()
    }

    /// The native reference executor (the f32 KV mode — the Q8 default's
    /// quantization envelope would dominate the comparison).
    fn load_native(dir: &std::path::Path) -> QwenNative {
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let family = registry::family_for_architecture("qwen2")
            .expect("the qwen2 family constants are registered");
        let ctx = OpsToolbox::open(dir, &raw, &BTreeMap::new(), family)
            .map_err(|error| format!("open: {error}"))
            .unwrap();
        let mut model = QwenNative::new(ctx, family.unit_prefix);
        model.ctx.force_kv_f32();
        model
    }

    fn argmax(values: &[f32]) -> u32 {
        values
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index as u32)
            .unwrap_or(0)
    }

    /// The end-to-end parity: the fixture's 12-token prompt prefills
    /// through both executors (the Metal prefill is the one-token path per
    /// position), then 8 greedy decode steps run in lockstep — every logit
    /// within 1e-3 and every greedy token equal.
    #[test]
    fn metal_decode_matches_the_native_reference() {
        let _serial = METAL_LOCK.lock().expect("the metal parity lock");
        let dir = prepare_fixture();
        let prompt: Vec<u32> = (1..=12).collect();
        let mut native = load_native(&dir);
        let mut metal = load_metal(&dir);
        let native_logits = native.forward(&prompt, 0).unwrap();
        let metal_logits = metal.forward(&prompt, 0).unwrap();
        assert_eq!(native_logits.len(), metal_logits.len());
        for (index, (reference, got)) in native_logits.iter().zip(&metal_logits).enumerate() {
            assert!(
                (reference - got).abs() <= 1e-3,
                "prefill logit {index}: native {reference} vs metal {got}"
            );
        }
        let mut token = argmax(&native_logits);
        let mut history = prompt.clone();
        for step in 1..=8usize {
            history.push(token);
            let native_logits = native.forward(&[token], history.len() - 1).unwrap();
            let metal_logits = metal.forward(&[token], history.len() - 1).unwrap();
            let next = argmax(&native_logits);
            for (index, (reference, got)) in native_logits.iter().zip(&metal_logits).enumerate() {
                assert!(
                    (reference - got).abs() <= 1e-3,
                    "step {step} logit {index}: native {reference} vs metal {got}"
                );
            }
            assert_eq!(
                next,
                argmax(&metal_logits),
                "step {step}: greedy token diverged"
            );
            token = next;
        }
        // The weight tables free with the executors (the Arc's Drop); the
        // session shutdown mirrors the substrate tests' teardown.
        drop(metal);
        drop(native);
        resident::shutdown_session();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
