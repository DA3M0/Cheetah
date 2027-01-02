//! Registration for `muse_glimmer` — the Meta Muse Glimmer line (30B + 1.5,
//! one model_type — 1.5 is the continued generation). The mechanisms (locked
//! from the HF modeling source): the gemma2/3 sandwich residual flow with
//! the offset CenteredRMSNorm, the per-layer rope-theta array (0 = NoPE on
//! the full layers), the pure-normalize qk_norm × qk_scale_factor (3.87 —
//! replacing 1/√dim as the effective attention scale), the gated attention
//! (a separate gate_proj from the normed input, the sigmoid gate on the
//! attention output), the weight-less embedding norm, the 3:1 sliding/full
//! rhythm (window 2048), and the output tail: logits × output_multiplier /
//! softcap → tanh → × softcap.

use super::native::decoder::DecoderConfig;
use super::native::ops::{self, ChunkScratch, OpsToolbox, Scratch};
use super::{
    AntTierControl, BackendLoader, ChatTemplate, KvSnapshot, ModelFamily, ModelForward,
    ModelRegistration,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
#[cfg(test)]
use std::sync::Arc;

pub(crate) const ARCHITECTURES: &[&str] = &["MuseGlimmerForConditionalGeneration"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "gemma",
        render: super::templates::gemma,
        header_renderer: None,
    },
    stop_markers: &["<end_of_turn>"],
    backends: model_backends(),
    family: Some(muse_glimmer_family()),
    modality: super::Modality::TextOnly,
};

const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    &[("native", BackendLoader::Native(muse_glimmer_native_loader))]
}

const fn muse_glimmer_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 500_000.0,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: false,
        profiles: &[(6656, 202048, 32, 2, 128)], // Glimmer-30B / 1.5-30B
        extra_config_json: "{\"hidden_act\":\"silu\"}",
        max_position_embeddings: Some(1048576),
        unit_prefix: "model.language_model",
        moe_layout: super::native::decoder::MoEExpertLayout::MIXTRAL,
        features: super::native::decoder::LLAMA_BASELINE,
    }
}

/// The Muse Glimmer native runtime. A dedicated executor (the mechanisms
/// don't overlap cleanly with the gemma or qwen3_5 executors).
#[derive(Clone)]
pub(crate) struct MuseGlimmerNative {
    pub(crate) cfg: DecoderConfig,
    pub(crate) ctx: OpsToolbox,
    /// The per-layer rope thetas (from `layer_rope_theta`; 0 = NoPE).
    thetas: Vec<f32>,
    /// The attention scale override (`qk_scale_factor`; when present, the
    /// query is pre-multiplied by this after the qk norm — the existing
    /// 1/√dim attention kernel handles the rest).
    qk_scale_factor: Option<f32>,
    /// The logit softcap (`final_logit_softcapping`).
    softcap: Option<f32>,
    /// The output multiplier (`output_multiplier` — applied before the softcap).
    output_multiplier: Option<f32>,
}

impl MuseGlimmerNative {
    pub(crate) fn new(ctx: OpsToolbox, cfg: DecoderConfig) -> Self {
        // The per-layer thetas from the config's `layer_rope_theta` array.
        let thetas = cfg
            .layer_rope_thetas
            .clone()
            .unwrap_or_default();
        Self {
            thetas,
            qk_scale_factor: cfg.qk_scale,
            softcap: cfg.logit_softcapping,
            output_multiplier: cfg.output_multiplier,
            cfg,
            ctx,
        }
    }

    fn run_forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.ctx.validate_tokens(tokens)?;
        self.ctx.reserve_kv(offset + tokens.len());
        let hidden = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let prefix = self.cfg.unit_prefix.to_string();
        let embed_unit = format!("{prefix}.embed_tokens.weight");
        let head_unit = if self.cfg.tie_word_embeddings {
            embed_unit.clone()
        } else {
            "lm_head.weight".to_string()
        };
        let num_layers = self.cfg.num_layers;
        let mut final_hidden = Vec::new();
        for (step, &token) in tokens.iter().enumerate() {
            let position = offset + step;
            let mut hidden_state = vec![0.0f32; hidden];
            self.ctx
                .embedding_row_into_unit(&embed_unit, token as usize, &mut hidden_state)?;
            // The weight-less embedding norm.
            self.ctx.rmsnorm(
                &format!("{prefix}.embed_norm"),
                &mut hidden_state,
            )?;
            for layer in 0..num_layers {
                self.forward_layer(layer, position, &mut hidden_state)?;
            }
            if step + 1 == tokens.len() {
                final_hidden = hidden_state;
            }
        }
        self.ctx.drop_disk_units_of_layer(0);
        // The final offset norm → the output multiplier.
        self.ctx
            .rmsnorm_offset(&format!("{prefix}.norm"), &mut final_hidden)?;
        if let Some(mult) = self.output_multiplier {
            for value in final_hidden.iter_mut() {
                *value *= mult;
            }
        }
        // The lm head + the softcap.
        let mut logits = vec![0.0f32; vocab];
        self.ctx.lm_head_into(head_unit.as_str(), &final_hidden, &mut logits)?;
        if let Some(cap) = self.softcap {
            for value in logits.iter_mut() {
                *value = cap * (*value / cap).tanh();
            }
        }
        Ok(logits)
    }

    fn forward_layer(
        &mut self,
        layer: usize,
        position: usize,
        hidden_state: &mut [f32],
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let prefix = cfg.unit_prefix.to_string();
        let base = format!("{prefix}.layers.{layer}.self_attn");
        let q_dim = cfg.q_heads * cfg.head_dim;
        let kv_dim = cfg.kv_heads * cfg.head_dim;

        // The sandwich flow: norm before attention, the offset post-attention
        // norm on the projection before the residual add.
        let mut normed = hidden_state.to_vec();
        self.ctx.rmsnorm_offset(
            &format!("{prefix}.layers.{layer}.input_layernorm"),
            &mut normed,
        )?;

        // The projections.
        let mut query = vec![0.0f32; q_dim];
        self.ctx
            .linear(&format!("{base}.q_proj.weight"), q_dim, cfg.hidden_size, &normed, &mut query)?;
        let mut keys = vec![0.0f32; kv_dim];
        self.ctx
            .linear(&format!("{base}.k_proj.weight"), kv_dim, cfg.hidden_size, &normed, &mut keys)?;
        let mut values = vec![0.0f32; kv_dim];
        self.ctx
            .linear(&format!("{base}.v_proj.weight"), kv_dim, cfg.hidden_size, &normed, &mut values)?;
        // The gate: a SEPARATE projection from the normed input (not a q split).
        let mut gate = vec![0.0f32; q_dim];
        self.ctx
            .linear(&format!("{base}.gate_proj.weight"), q_dim, cfg.hidden_size, &normed, &mut gate)?;

        // The pure-normalize qk norm (no affine scale), then the qk_scale.
        self.ctx
            .qk_norm_pure(&mut query, cfg.q_heads, cfg.head_dim);
        self.ctx
            .qk_norm_pure(&mut keys, cfg.kv_heads, cfg.head_dim);
        if let Some(scale) = self.qk_scale_factor {
            for value in query.iter_mut() {
                *value *= scale;
            }
        }

        // The rope (the per-layer theta; 0 = NoPE → a no-op).
        let theta = self
            .thetas
            .get(layer)
            .copied()
            .unwrap_or(cfg.rope_theta);
        if theta > 0.0 {
            ops::rope_heads_scaled(
                &mut query,
                cfg.q_heads,
                cfg.head_dim,
                cfg.head_dim,
                position,
                theta,
                &ops::RopeScaling::None,
            );
            ops::rope_heads_scaled(
                &mut keys,
                cfg.kv_heads,
                cfg.head_dim,
                cfg.head_dim,
                position,
                theta,
                &ops::RopeScaling::None,
            );
        }

        self.ctx.cache_append(layer, &keys, &values);
        let mut attn_out = vec![0.0f32; q_dim];
        self.ctx.attention(layer, position, &query, &mut attn_out);

        // The gate: the sigmoid gate (from the normed input) multiplies the
        // attention output.
        for (value, gate_value) in attn_out.iter_mut().zip(&gate) {
            *value *= 1.0 / (1.0 + (-*gate_value).exp());
        }

        let mut projected = vec![0.0f32; cfg.hidden_size];
        self.ctx
            .linear(&format!("{base}.o_proj.weight"), cfg.hidden_size, q_dim, &attn_out, &mut projected)?;

        // The offset post-attention norm on the projection before the add.
        self.ctx.rmsnorm_offset(
            &format!("{prefix}.layers.{layer}.post_attention_layernorm"),
            &mut projected,
        )?;
        for (value, residual) in projected.iter().zip(hidden_state.iter_mut()) {
            *residual += *value;
        }

        // The pre-FFN norm → the SiLU MLP → the offset post-FFN norm → the
        // residual add.
        let mut normed2 = hidden_state.to_vec();
        self.ctx.rmsnorm_offset(
            &format!("{prefix}.layers.{layer}.pre_feedforward_layernorm"),
            &mut normed2,
        )?;
        let intermediate = cfg.intermediate_size;
        let mut gate_proj = vec![0.0f32; intermediate];
        self.ctx.linear(
            &format!("{prefix}.layers.{layer}.mlp.gate_proj.weight"),
            intermediate,
            cfg.hidden_size,
            &normed2,
            &mut gate_proj,
        )?;
        let mut up_proj = vec![0.0f32; intermediate];
        self.ctx.linear(
            &format!("{prefix}.layers.{layer}.mlp.up_proj.weight"),
            intermediate,
            cfg.hidden_size,
            &normed2,
            &mut up_proj,
        )?;
        ops::silu_multiply(&mut gate_proj, &mut up_proj);
        let mut mlp_out = vec![0.0f32; cfg.hidden_size];
        self.ctx.linear(
            &format!("{prefix}.layers.{layer}.mlp.down_proj.weight"),
            cfg.hidden_size,
            intermediate,
            &gate_proj,
            &mut mlp_out,
        )?;
        self.ctx.rmsnorm_offset(
            &format!("{prefix}.layers.{layer}.post_feedforward_layernorm"),
            &mut mlp_out,
        )?;
        for (value, residual) in mlp_out.iter().zip(hidden_state.iter_mut()) {
            *residual += *value;
        }
        Ok(())
    }
}

impl ModelForward for MuseGlimmerNative {
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.run_forward(tokens, offset)
    }

    fn clear_cache(&mut self) {
        self.ctx.clear_kv();
    }

    fn kv_snapshot(&self) -> Option<KvSnapshot> {
        Some(self.ctx.kv_snapshot())
    }

    fn restore_kv_prefix(&mut self, snapshot: &KvSnapshot, positions: usize) -> bool {
        self.ctx.restore_kv_prefix(snapshot, positions)
    }

    fn kv_truncate(&mut self, positions: usize) -> bool {
        self.ctx.kv_truncate(positions);
        true
    }

    fn forward_last_hidden(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        // The pre-final-norm hidden of the last position (the draft head's
        // input contract). The run_forward tail applies the norm + the
        // multiplier + the softcap — for the draft path we need the RAW
        // pre-norm hidden instead.
        let mut hidden = Vec::new();
        std::mem::swap(&mut hidden, &mut {
            let mut scratch = self.run_stack_internal(tokens, offset)?;
            scratch
        });
        Ok(hidden)
    }

    fn lm_head_score(&mut self, hidden: &[f32]) -> Result<Vec<f32>, String> {
        let prefix = self.cfg.unit_prefix.to_string();
        let head_unit = if self.cfg.tie_word_embeddings {
            format!("{}.embed_tokens.weight", prefix)
        } else {
            "lm_head.weight".to_string()
        };
        let mut normed = hidden.to_vec();
        self.ctx
            .rmsnorm_offset(&format!("{prefix}.norm"), &mut normed)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.ctx.lm_head_into(head_unit.as_str(), &normed, &mut logits)?;
        Ok(logits)
    }

    fn embedding_row(&mut self, token: usize) -> Result<Vec<f32>, String> {
        let mut row = Vec::new();
        self.ctx.embedding_row_into_unit(
            &format!("{}.embed_tokens.weight", self.cfg.unit_prefix),
            token,
            &mut row,
        )?;
        self.ctx.rmsnorm(&format!("{}.embed_norm", self.cfg.unit_prefix), &mut row)?;
        Ok(row)
    }

    fn device_name(&self) -> &'static str {
        "native-cpu"
    }

    fn as_ant_tier_control(&mut self) -> Option<&mut dyn AntTierControl> {
        Some(self)
    }
}

impl MuseGlimmerNative {
    /// The layer stack without the output tail (the draft head's raw
    /// pre-norm hidden).
    fn run_stack_internal(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.ctx.validate_tokens(tokens)?;
        self.ctx.reserve_kv(offset + tokens.len());
        let hidden = self.cfg.hidden_size;
        let prefix = self.cfg.unit_prefix.to_string();
        let embed_unit = format!("{prefix}.embed_tokens.weight");
        let num_layers = self.cfg.num_layers;
        let mut final_hidden = Vec::new();
        for (step, &token) in tokens.iter().enumerate() {
            let position = offset + step;
            let mut hidden_state = vec![0.0f32; hidden];
            self.ctx
                .embedding_row_into_unit(&embed_unit, token as usize, &mut hidden_state)?;
            self.ctx.rmsnorm(&format!("{prefix}.embed_norm"), &mut hidden_state)?;
            for layer in 0..num_layers {
                self.forward_layer(layer, position, &mut hidden_state)?;
            }
            if step + 1 == tokens.len() {
                final_hidden = hidden_state;
            }
        }
        self.ctx.drop_disk_units_of_layer(0);
        Ok(final_hidden)
    }
}

impl AntTierControl for MuseGlimmerNative {
    fn page_in_unit(&mut self, unit_id: &str, _tier: i32) -> bool {
        self.ctx.page_in_unit(unit_id)
    }

    fn evict_unit(&mut self, unit_id: &str) -> bool {
        self.ctx.evict_unit(unit_id)
    }
}

/// Native loader: opens the store, resolves the config, and builds the
/// executor from the family + the config's mechanism fields.
pub(crate) fn muse_glimmer_native_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    let text = raw_config.get("text_config").unwrap_or(raw_config);
    let ctx = OpsToolbox::open(model_dir, raw_config, plan, family)?;
    let cfg = ctx.cfg.clone();
    let thetas = text
        .get("layer_rope_theta")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .map(|value| value.as_f64().unwrap_or(0.0) as f32)
                .collect()
        });
    let mut executor = MuseGlimmerNative::new(ctx, cfg);
    executor.thetas = thetas.unwrap_or_default();
    executor.qk_scale_factor = text
        .get("qk_scale_factor")
        .and_then(Value::as_f64)
        .map(|value| value as f32);
    executor.softcap = text
        .get("final_logit_softcapping")
        .and_then(Value::as_f64)
        .map(|value| value as f32);
    executor.output_multiplier = text
        .get("output_multiplier")
        .and_then(Value::as_f64)
        .map(|value| value as f32);
    Ok(Box::new(executor))
}
