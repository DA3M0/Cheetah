//! Registration for `qwen3_5_moe` — the MoE cup of the hybrid
//! linear-attention family (Qwen3.6-35B-A3B and its riders, MiniCPM 5.5
//! included: the same `qwen3_5_moe_text` core). The attention/KDA half is
//! byte-identical to the `qwen3_5` registration (the executor branches on
//! `num_local_experts`); the delta is the MoE feed-forward block:
//!
//! - the softmax top-8 router with renormalized scores (the shared
//!   `chat::moe::select_experts` rule — bit-identical to HF's router);
//! - the FUSED per-expert `mlp.experts.gate_up_proj` (`[E, 2·I, H]` —
//!   gate = the first I rows, up = the second), addressed through the
//!   toolbox's row-ranged `linear_expert_row` (per-expert lazy
//!   quantization, the sibling experts' pages untouched);
//! - the GATED shared expert: `sigmoid(shared_expert_gate) × shared_out`.
//!
//! Validation: Tier 3 by scale (the 35B bf16 checkpoint exceeds the dev
//! box — the tiny-fixture machinery run + the static tensor map; the
//! conventions are locked from the HF modeling source, the same source
//! the qwen3_5 validation used).

use super::templates::qwen;
use super::{
    BackendLoader, ChatTemplate, Modality, ModelFamily, ModelRegistration,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use super::qwen3_5_registration::qwen3_5_native_loader;

/// Architecture names served by this registration; the generated
/// `ALL_ARCHITECTURES` index collects them at build time. The MiniCPM 5.5
/// wrapper (`MiniCPMO`, the same `qwen3_5_moe_text` core) joins through its
/// own registration when its checkpoint is local.
pub(crate) const ARCHITECTURES: &[&str] = &["Qwen3_5MoeForConditionalGeneration"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "qwen3_5_moe",
        render: qwen,
        header_renderer: None,
    },
    stop_markers: &["<|im_end|>"],
    backends: model_backends(),
    family: Some(qwen3_5_moe_family()),
    modality: Modality::TextOnly,
};

/// Backends registered for this architecture: the native mmap backend only
/// (the fused-expert matvecs are host-resident; the GPU rows land with the
/// catalog-dispatch port, mirroring the qwen3_5 note).
const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    &[("native", BackendLoader::Native(qwen3_5_moe_native))]
}

/// Native loader adapter: the qwen3_5 hybrid executor — the MoE branch
/// keys off the resolved `num_local_experts`.
pub(crate) fn qwen3_5_moe_native(
    model_dir: &Path,
    config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn super::ModelForward>, String> {
    qwen3_5_native_loader(model_dir, config_bytes, raw_config, plan, family)
}

/// Family constants for the MoE cup: the same wrapper prefix, norms, and
/// head layout as the qwen3_5 dense registration (the 35B profile; the
/// expert counts resolve from the config).
const fn qwen3_5_moe_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: true,
        profiles: &[(2048, 248320, 16, 2, 256)], // Qwen3.6-35B-A3B
        extra_config_json: "",
        max_position_embeddings: Some(262144),
        unit_prefix: "model.language_model",
        moe_layout: super::native::decoder::MoEExpertLayout::QWEN3_MOE,
        features: super::native::decoder::LLAMA_BASELINE,
    }
}

#[cfg(test)]
mod machinery_fixture {
    use super::*;
    use crate::chat::ModelForward;
    use crate::chat::native::decoder::DecoderConfig;
    use crate::chat::native::ops::OpsToolbox;
    use crate::chat::native::store::MmapWeightStore;

    /// The Tier-3 machinery run: a tiny random checkpoint with the hybrid +
    /// MoE topology (2 layers: linear + full; 4 experts, top-2, the fused
    /// gate_up + the gated shared expert) — init-free, the units manifest
    /// hand-written. The forward must RUN deterministically and route
    /// through the fused expert rows (the machinery the 35B checkpoint
    /// relies on; the numerics have no reference at this tier).
    #[test]
    fn moe_machinery_runs_end_to_end() {
        let dir = std::env::temp_dir().join(format!("cheetah-q35moe-fixture-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(".cheetah/weights")).unwrap();
        let hidden = 16usize;
        let vocab = 64usize;
        let experts = 4usize;
        let moe_inter = 8usize;
        let kv_heads = 2usize;
        let q_heads = 4usize;
        let head_dim = 8usize;
        let lin_heads = 2usize;
        let lin_dim = 8usize;
        let conv_k = 4usize;

        // bf16 pattern writer.
        let pattern = |seed: f32, count: usize| -> Vec<u16> {
            (0..count)
                .map(|i| {
                    let v = ((i as f32 + seed).sin() * 0.35) as f32;
                    half::bf16::from_f32(v).to_bits()
                })
                .collect()
        };
        let mut tensors: Vec<(String, Vec<u16>)> = Vec::new();
        let push = |tensors: &mut Vec<(String, Vec<u16>)>, name: &str, seed: f32, count: usize| {
            tensors.push((format!("{name}.weight"), pattern(seed, count)));
        };
        push(&mut tensors, "model.language_model.embed_tokens", 1.0, vocab * hidden);
        let linear_units = |prefix: &str, tensors: &mut Vec<(String, Vec<u16>)>, seed: f32, pattern: &dyn Fn(f32, usize) -> Vec<u16>| {
            push(tensors, &format!("{prefix}.input_layernorm"), seed + 0.1, hidden);
            push(tensors, &format!("{prefix}.linear_attn.A_log"), seed + 0.2, lin_heads);
            push(tensors, &format!("{prefix}.linear_attn.dt_bias"), seed + 0.3, lin_heads);
            push(tensors, &format!("{prefix}.linear_attn.norm"), seed + 0.4, lin_dim);
            push(tensors, &format!("{prefix}.linear_attn.conv1d"), seed + 0.5, 3 * lin_heads * lin_dim * conv_k);
            push(tensors, &format!("{prefix}.linear_attn.in_proj_qkv"), seed + 0.6, 3 * lin_heads * lin_dim * hidden);
            push(tensors, &format!("{prefix}.linear_attn.in_proj_a"), seed + 0.7, lin_heads * hidden);
            push(tensors, &format!("{prefix}.linear_attn.in_proj_b"), seed + 0.8, lin_heads * hidden);
            push(tensors, &format!("{prefix}.linear_attn.in_proj_z"), seed + 0.9, lin_heads * lin_dim * hidden);
            push(tensors, &format!("{prefix}.linear_attn.out_proj"), seed + 1.0, hidden * lin_heads * lin_dim);
        };
        let full_units = |prefix: &str, tensors: &mut Vec<(String, Vec<u16>)>, seed: f32, pattern: &dyn Fn(f32, usize) -> Vec<u16>| {
            push(tensors, &format!("{prefix}.input_layernorm"), seed + 0.1, hidden);
            push(tensors, &format!("{prefix}.self_attn.q_proj"), seed + 0.2, 2 * q_heads * head_dim * hidden);
            push(tensors, &format!("{prefix}.self_attn.k_proj"), seed + 0.3, kv_heads * head_dim * hidden);
            push(tensors, &format!("{prefix}.self_attn.v_proj"), seed + 0.4, kv_heads * head_dim * hidden);
            push(tensors, &format!("{prefix}.self_attn.o_proj"), seed + 0.5, hidden * q_heads * head_dim);
            push(tensors, &format!("{prefix}.self_attn.q_norm"), seed + 0.6, head_dim);
            push(tensors, &format!("{prefix}.self_attn.k_norm"), seed + 0.7, head_dim);
        };
        let moe_units = |prefix: &str, tensors: &mut Vec<(String, Vec<u16>)>, seed: f32, pattern: &dyn Fn(f32, usize) -> Vec<u16>| {
            push(tensors, &format!("{prefix}.post_attention_layernorm"), seed + 0.1, hidden);
            push(tensors, &format!("{prefix}.mlp.gate"), seed + 0.2, experts * hidden);
            tensors.push((format!("{prefix}.mlp.experts.gate_up_proj"), pattern(seed + 0.3, experts * 2 * moe_inter * hidden)));
            tensors.push((format!("{prefix}.mlp.experts.down_proj"), pattern(seed + 0.4, experts * hidden * moe_inter)));
            push(tensors, &format!("{prefix}.mlp.shared_expert.gate_proj"), seed + 0.5, moe_inter * hidden);
            push(tensors, &format!("{prefix}.mlp.shared_expert.up_proj"), seed + 0.6, moe_inter * hidden);
            push(tensors, &format!("{prefix}.mlp.shared_expert.down_proj"), seed + 0.7, hidden * moe_inter);
            push(tensors, &format!("{prefix}.mlp.shared_expert_gate"), seed + 0.8, hidden);
        };
        // Two layers: 0 = linear, 1 = full (the explicit rhythm).
        linear_units("model.language_model.layers.0", &mut tensors, 2.0, &pattern);
        moe_units("model.language_model.layers.0", &mut tensors, 3.0, &pattern);
        full_units("model.language_model.layers.1", &mut tensors, 4.0, &pattern);
        moe_units("model.language_model.layers.1", &mut tensors, 5.0, &pattern);
        push(&mut tensors, "model.language_model.norm", 6.0, hidden);

        // Serialize the safetensors + write the units manifest.
        let mut json_tensors = serde_json::Map::new();
        for (index, (name, data)) in tensors.iter().enumerate() {
            let header = format!(
                "{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[0,{}]}}",
                data.len(),
                data.len() * 2
            );
            json_tensors.insert(name.clone(), serde_json::Value::String(header));
            let _ = index;
        }
        let _ = json_tensors;
        // The manifest the store reads: cheetah_units.json — reuse the
        // cheetah init schema (unit id → {shape, dtype, file, offset}).
        let mut units = Vec::new();
        let mut blob: Vec<u8> = Vec::new();
        // The shard is a REAL safetensors file (the store parses its header):
        // [u64 header_len][header json][8-aligned data]. Data offsets are
        // relative to the byte buffer (after 8 + header_len).
        let mut safetensor_header = serde_json::Map::new();
        let mut data_offset = 0usize;
        let mut placements: Vec<(String, usize, usize)> = Vec::new(); // (name, byte_start, byte_len)
        for (name, data) in &tensors {
            let byte_len = data.len() * 2;
            let start = (data_offset + 7) / 8 * 8;
            safetensor_header.insert(
                name.clone(),
                serde_json::json!({"dtype": "BF16", "shape": [data.len()], "data_offsets": [start, start + byte_len]}),
            );
            placements.push((name.clone(), start, byte_len));
            data_offset = start + byte_len;
        }
        let header_json = serde_json::to_string(&safetensor_header).unwrap();
        let header_len = header_json.len() as u64;
        blob.extend_from_slice(&header_len.to_le_bytes());
        blob.extend_from_slice(header_json.as_bytes());
        for (name, data) in &tensors {
            let (_, start, byte_len) = *placements
                .iter()
                .find(|(n, _, _)| n == name)
                .unwrap();
            while blob.len() < 8 + header_json.len() + start {
                blob.push(0);
            }
            for value in data {
                blob.extend_from_slice(&value.to_le_bytes());
            }
        }
        for (name, data) in &tensors {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let layer_id = if name.contains(".layers.0.") {
                0
            } else if name.contains(".layers.1.") {
                1
            } else {
                0
            };
            let shape = if name.contains("embed_tokens") {
                vec![vocab as u64, hidden as u64]
            } else {
                vec![data.len() as u64]
            };
            units.push(serde_json::json!({
                "unit_id": name,
                "name": name,
                "dtype": "bf16",
                "shape": shape,
                "bytes": bytes.len(),
                "source_file": "weights.safetensors",
                "source_offset": placements
                    .iter()
                    .find(|(n, _, _)| n == name)
                    .map(|(_, start, _)| *start)
                    .unwrap(),
                "shard": "weights.safetensors",
                "layer_id": layer_id,
            }));
            blob.extend_from_slice(&bytes);
        }
        std::fs::write(dir.join("cheetah_units.json"), serde_json::to_string(&units).unwrap()).unwrap();
        std::fs::write(dir.join(".cheetah/weights/weights.safetensors"), &blob).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string(&serde_json::json!({
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": hidden,
                    "num_hidden_layers": 2,
                    "num_attention_heads": q_heads,
                    "num_key_value_heads": kv_heads,
                    "head_dim": head_dim,
                    "vocab_size": vocab,
                    "intermediate_size": moe_inter,
                    "moe_intermediate_size": moe_inter,
                    "num_local_experts": experts,
                    "num_experts_per_tok": 2,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default", "partial_rotary_factor": 0.25, "mrope_section": [2, 2, 2]},
                    "layer_types": ["linear_attention", "full_attention"],
                    "linear_num_key_heads": lin_heads,
                    "linear_num_value_heads": lin_heads,
                    "linear_key_head_dim": lin_dim,
                    "linear_value_head_dim": lin_dim,
                    "linear_conv_kernel_dim": conv_k,
                    "tie_word_embeddings": true,
                    "attn_output_gate": true
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // Load through the registration path and run one forward.
        let raw: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json")).unwrap(),
        )
        .unwrap();
        let store = MmapWeightStore::open(&dir).unwrap();
        let family = qwen3_5_moe_family();
        let cfg = DecoderConfig::resolve(Some(&raw), &store, Some(family)).unwrap();
        assert_eq!(cfg.num_local_experts, experts, "the expert count resolves");
        let ctx = OpsToolbox::open(&dir, &raw, &BTreeMap::new(), family).unwrap();
        let kinds = super::super::qwen3_5_registration::parse_layer_kinds(&raw);
        let mut executor = super::super::qwen3_5_registration::Qwen35Native::new(ctx, kinds.unwrap());
        executor.cfg = cfg;
        let logits = executor.forward(&[7], 0).unwrap();
        assert_eq!(logits.len(), vocab);
        // Determinism: the second run over a cleared state reproduces.
        executor.clear_cache();
        let logits2 = executor.forward(&[7], 0).unwrap();
        assert_eq!(logits, logits2, "the machinery is not deterministic");
        eprintln!("moe machinery forward ok: logits[0..4] = {:.4?}", &logits[..4]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
