//! Registration for `llama` — declarative capability plus the family's
//! native forward assembly.
//!
//! build.rs collects every file in `src/chat/registrations/` into the
//! generated `REGISTRY`. The declarative half of this file (architectures,
//! chat template, stop markers, backends, family constants) is the single
//! source of truth the lookups derive from; the runtime half implements
//! `ModelForward` by composing the native OpsToolbox
//! (`super::native::ops`) in the llama-shaped order: embedding → per layer
//! (input RMSNorm → attention → residual → post-attention RMSNorm → SiLU
//! gated MLP → residual) → final RMSNorm → lm head. Llama specifics: untied
//! lm head, no attention biases (the bias adds stay — they are unit-optional
//! no-ops), full-rope rotate-half attention over split `q/k/v_proj`.

use super::native::decoder::DecoderConfig;
use super::native::ops::{self, ChunkScratch, OpsToolbox, Scratch};
#[cfg(test)]
use super::native::store::MmapWeightStore;
#[cfg(test)]
use super::native::ops::DebugCapture;
use super::templates::{llama2, llama3};
use super::{
    AntTierControl, BackendLoader, ChatTemplate, KvSnapshot, ModelFamily, ModelForward,
    ModelRegistration,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
#[cfg(test)]
use std::sync::Arc;

/// Architecture names served by this registration; the generated
/// `ALL_ARCHITECTURES` index collects them at build time.
pub(crate) const ARCHITECTURES: &[&str] = &["LlamaForCausalLM", "llama"];

pub(crate) const REGISTRATION: ModelRegistration = ModelRegistration {
    architectures: ARCHITECTURES,
    chat_template: ChatTemplate {
        id: "llama",
        render: llama2,
        header_renderer: Some(llama3),
    },
    stop_markers: &["<|eot_id|>", "</s>"],
    backends: model_backends(),
    family: Some(llama_family()),
    modality: super::Modality::TextOnly,
};

/// Backends registered for this architecture: the native mmap backend (real
/// Ant tiering) always, and Vulkan when compiled in.
const fn model_backends() -> &'static [(&'static str, BackendLoader)] {
    #[cfg(feature = "vulkan")]
    {
        &[
            ("native", BackendLoader::Native(llama_native_loader)),
            ("vulkan", BackendLoader::Vulkan(llama_vulkan_loader)),
        ]
    }
    #[cfg(not(feature = "vulkan"))]
    {
        &[("native", BackendLoader::Native(llama_native_loader))]
    }
}

/// Family constants for the Llama family: fallback inference parameters and
/// the known hidden/vocab profiles of published sizes (llama2 is MHA with a
/// 32k vocab, llama3 is GQA with a 128k vocab — same hidden size).
const fn llama_family() -> ModelFamily {
    ModelFamily {
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: false,
        profiles: &[
            (2048, 128256, 32, 8, 64),  // Llama-3.2-1B (tied)
            (3072, 128256, 24, 8, 128), // Llama-3.2-3B (tied)
            (4096, 128256, 32, 8, 128), // Llama-3-8B / 3.1-8B
            (4096, 32000, 32, 32, 128), // Llama-2-7B (MHA)
        ],
        extra_config_json: "",
        max_position_embeddings: Some(4096),
        unit_prefix: "model",
        moe_layout: super::native::decoder::MoEExpertLayout::MIXTRAL,
        features: super::native::decoder::LLAMA_BASELINE,
    }
}

// ---------------------------------------------------------------------------
// Native forward assembly (the llama-shaped baseline).
// ---------------------------------------------------------------------------

/// The llama family's native runtime: a sequential-residual decoder over the
/// mmap-backed weight store. The toolbox owns the store, KV caches, and
/// quantized linear buffers; the scratch buffers live next to it so toolbox
/// calls can take them as disjoint borrow arguments.
#[derive(Clone)]
pub(crate) struct LlamaNative {
    /// Resolved hyper-parameters (config → units manifest → family constants).
    pub(crate) cfg: DecoderConfig,
    /// Shared operators + inference state (store, caches, Ant plumbing).
    pub(crate) ctx: OpsToolbox,
    /// Reusable activation buffers (preallocated at capacity).
    pub(crate) scratch: Scratch,
    /// Chunked-prefill activation buffers (`[rows, width]` stacks).
    pub(crate) chunk: ChunkScratch,
}

impl LlamaNative {
    /// Fixture/test constructor around an already-resolved config and store.
    #[cfg(test)]
    pub(crate) fn with_store(cfg: DecoderConfig, store: Arc<MmapWeightStore>) -> Self {
        let ctx = OpsToolbox::with_store(cfg.clone(), store);
        Self {
            scratch: Scratch::new(&cfg),
            chunk: ChunkScratch::new(),
            cfg,
            ctx,
        }
    }

    /// Loader-path constructor: the toolbox already carries the resolved
    /// config and the installed Ant residency plan.
    fn new(ctx: OpsToolbox) -> Self {
        let cfg = ctx.cfg.clone();
        Self {
            scratch: Scratch::new(&cfg),
            chunk: ChunkScratch::new(),
            cfg,
            ctx,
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
        self.ctx.validate_tokens(tokens)?;
        // Reserve the KV span for the whole prefill up front: growth into
        // reserved capacity instead of doubling copies mid-prefill.
        self.ctx.reserve_kv(offset + tokens.len());
        if tokens.len() == 1 {
            self.forward_position(tokens[0] as usize, offset)?;
        } else {
            self.forward_chunked(tokens, offset, chunk_rows)?;
        }
        self.lm_head()
    }

    /// Llama keeps a separate lm_head tensor (untied embeddings); the tied
    /// branch reads the embedding table instead. Ant: layer 0's bucket also
    /// holds the embedding / final norm, whose pages lm_head just swept; the
    /// disk-tier ones drop now and re-fault from the OS page cache.
    fn lm_head(&mut self) -> Result<Vec<f32>, String> {
        let head_unit = if self.cfg.tie_word_embeddings {
            "model.embed_tokens.weight"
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
        self.ctx
            .embedding_row_into(token, &mut self.scratch.hidden)?;
        for layer in 0..self.cfg.num_layers {
            self.forward_layer(layer, position)?;
            // Ant: release this layer's disk-tier pages right away so the
            // transient footprint stays near one layer, not the whole model.
            self.ctx.drop_disk_units_of_layer(layer as i32);
        }
        self.ctx.rmsnorm("model.norm", &mut self.scratch.hidden)?;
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
        let hidden = self.cfg.hidden_size;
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
        // Only the final position feeds the LM head: norm its residual row
        // into `scratch.hidden` (the caller's logits input).
        let last_row_start = (rows - 1) * hidden;
        self.scratch.hidden.clear();
        self.scratch
            .hidden
            .extend_from_slice(&self.chunk.hidden[last_row_start..last_row_start + hidden]);
        self.ctx.rmsnorm("model.norm", &mut self.scratch.hidden)?;
        Ok(())
    }

    /// One decoder layer over a whole chunk — the llama block shape with the
    /// projections batched. Biases are family-optional: llama carries none,
    /// so the adds stay unit-optional no-ops.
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
        let prefix = format!("model.layers.{layer}.");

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
        let prefix = format!("model.layers.{layer}.");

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
        self.forward_mlp(&prefix)?;
        let mlp_out = std::mem::take(&mut self.scratch.mlp_out);
        for (value, residual) in mlp_out.iter().zip(self.scratch.hidden.iter_mut()) {
            *residual += value;
        }
        self.scratch.mlp_out = mlp_out;
        Ok(())
    }

    /// Attention block over `scratch.normed`, written to
    /// `scratch.attn_projected` (the caller owns the residual add). Split
    /// `q/k/v_proj` projections, full-span rotate-half rope, GQA attention
    /// over the cached keys, then `o_proj`. Biases are family-optional — the
    /// adds are unit-optional no-ops (llama carries none; qwen2 does).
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

    /// Test helper: stage-wise layer-0 attention capture for the last input
    /// position, used by the native attention capture test.
    #[cfg(test)]
    pub(crate) fn debug_attention_out(&mut self, tokens: &[u32]) -> Result<DebugCapture, String> {
        for (index, &token) in tokens.iter().enumerate().take(tokens.len() - 1) {
            self.run_forward(&[token], index)?;
        }
        self.ctx.arm_debug_capture();
        let last = tokens.len() - 1;
        self.run_forward(&[tokens[last]], last)?;
        self.ctx
            .take_debug_capture()
            .ok_or_else(|| "Native backend: layer-0 attention capture did not run.".into())
    }
}

impl ModelForward for LlamaNative {
/// Runs the Llama forward pass over `tokens` starting at absolute
/// position `offset` and returns the final-position logits — the
/// backend-agnostic [`ModelForward`] entry delegating to `run_forward`.
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        self.run_forward(tokens, offset)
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
        self.ctx.restore_kv_prefix(snapshot, positions);
        true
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
        if tokens.len() == 1 {
            return self.forward(tokens, offset);
        }
        self.ctx.validate_tokens(tokens)?;
        self.ctx.reserve_kv(offset + tokens.len());
        self.forward_chunked(tokens, offset, ops::prefill_chunk_size())?;
        let hidden = self.cfg.hidden_size;
        let head_unit = if self.cfg.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let mut all = Vec::with_capacity(tokens.len() * self.cfg.vocab_size);
        let mut logits = std::mem::take(&mut self.scratch.logits);
        for row in 0..tokens.len() {
            self.scratch.hidden.clear();
            self.scratch
                .hidden
                .extend_from_slice(&self.chunk.hidden[row * hidden..(row + 1) * hidden]);
            self.ctx.rmsnorm("model.norm", &mut self.scratch.hidden)?;
            logits.clear();
            logits.resize(self.cfg.vocab_size, 0.0);
            self.ctx
                .lm_head_into(head_unit, &self.scratch.hidden, &mut logits)?;
            all.extend_from_slice(&logits);
        }
        self.scratch.logits = logits;
        self.ctx.drop_disk_units_of_layer(0);
        Ok(all)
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

impl AntTierControl for LlamaNative {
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

/// Native backend loader for this registration: opens the mmap store,
/// resolves the decoder config through the parameter fallback chain, and
/// installs the Ant residency plan before the first forward.
fn llama_native_loader(
    model_dir: &Path,
    _config_bytes: &[u8],
    raw_config: &Value,
    plan: &BTreeMap<String, String>,
    family: ModelFamily,
) -> Result<Box<dyn ModelForward>, String> {
    let ctx = OpsToolbox::open(model_dir, raw_config, plan, family)?;
    Ok(Box::new(LlamaNative::new(ctx)))
}

// ---------------------------------------------------------------------------
// Vulkan executor entry (moved from the former central `vulkan::load`
// dispatch: each registration now owns its executor feature selection).
// ---------------------------------------------------------------------------

/// Vulkan transformer features for the Llama family.
#[cfg(feature = "vulkan")]
fn llama_vulkan_config(
    raw_config: &Value,
) -> Result<crate::chat::vulkan::transformer::VulkanTransformerConfig, String> {
    use crate::chat::vulkan::transformer::TransformerFeatures;

    if raw_config
        .get("rope_scaling")
        .is_some_and(|value| !value.is_null())
    {
        return Err("Vulkan Llama does not support RoPE scaling.".into());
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
        return Err("Vulkan Llama does not support MoE experts.".into());
    }
    let mut features = TransformerFeatures::standard("Llama");
    features.attention_bias = raw_config
        .get("attention_bias")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    features.attention_output_bias = features.attention_bias;
    features.tie_word_embeddings = raw_config
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    crate::chat::vulkan::transformer::VulkanTransformerConfig::from_raw(raw_config, features)
}

/// Vulkan loader for this registration: build the llama family's own
/// executor (the decode graph below) around the llama feature set.
#[cfg(feature = "vulkan")]
fn llama_vulkan_loader(
    weight_paths: &[std::path::PathBuf],
    _config_bytes: &[u8],
    raw_config: Value,
    plan: &BTreeMap<String, String>,
) -> Result<Box<dyn ModelForward>, String> {
    let config = llama_vulkan_config(&raw_config)?;
    Ok(Box::new(LlamaVulkanExecutor::load(weight_paths, &config, plan)?))
}

// ---------------------------------------------------------------------------
// The family's own Vulkan executor (Part B Phase 2): the decode graph lives
// in this registration file, composed from the shared machinery
// (`vulkan::context`, `vulkan::weights`). Llama's block is the baseline:
// RMSNorm → split q/k/v → full-span rotate-half rope → GQA attention
// (optional sliding window) → o_proj → residual → RMSNorm → gate/up
// activation/down → residual. No qk-norm, no embedding scale, dense
// feed-forward — the shapes qwen3/gemma/mixtral override are absent here.
// ---------------------------------------------------------------------------

#[cfg(feature = "vulkan")]
use crate::chat::vulkan::context::{
    Activation, GpuKvCache, apply_activation, page_linear, validate_sequence,
};
#[cfg(feature = "vulkan")]
use crate::chat::vulkan::batch::{Batch, Span};
#[cfg(feature = "vulkan")]
use crate::chat::vulkan::transformer::VulkanTransformerConfig;
#[cfg(feature = "vulkan")]
use crate::chat::vulkan::weights::{
    Linear, WeightData, load_weights, take_linear, take_weight, validate_shape,
};

/// One llama decoder layer on the GPU: the two norms, the four attention
/// projections, the dense feed-forward triple, and the layer's KV cache.
#[cfg(feature = "vulkan")]
#[derive(Clone)]
struct LlamaVulkanLayer {
    input_norm: WeightData,
    post_attention_norm: WeightData,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    kv: GpuKvCache,
}

/// The llama family's Vulkan executor.
#[cfg(feature = "vulkan")]
#[derive(Clone)]
pub(crate) struct LlamaVulkanExecutor {
    config: VulkanTransformerConfig,
    embedding: WeightData,
    layers: Vec<LlamaVulkanLayer>,
    final_norm: WeightData,
    lm_head: WeightData,
    /// Lazily-uploaded resident copy of the embedding table for the batched
    /// decode path: a per-forward host upload of the full table (the eager
    /// path's behavior) dwarfs every other cost at real vocabulary sizes, so
    /// the batched path binds the table by handle when the backend can serve
    /// it (BF16; f32/f16 keep the per-forward upload).
    embedding_slot: Option<crate::chat::vulkan::weights::VulkanWeightSlot>,
    /// Lazily-uploaded resident copy of the lm head: without it every Vulkan
    /// path streams the head from host PER FORWARD — for a real vocabulary
    /// that is hundreds of MB per decoded token (Qwen3-4B: ~778 MB/token),
    /// the single largest remaining decode cost.
    lm_head_slot: Option<crate::chat::vulkan::weights::VulkanWeightSlot>,
}

#[cfg(feature = "vulkan")]
impl LlamaVulkanExecutor {
    /// Load entry with guaranteed substrate teardown on failure.
    fn load(
        paths: &[std::path::PathBuf],
        config: &VulkanTransformerConfig,
        plan: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        crate::chat::vulkan::load_with_substrate(|| Self::load_initialized(paths, config, plan))
    }

    /// The load graph: embedding + final norm, tied-or-untied lm head, then
    /// per layer the two norms, the four attention projections (bias capture
    /// per the config's attention-bias flags) and the dense feed-forward —
    /// with Ant-bucket resident uploads for VRAM-tier units per the plan.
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
            layers.push(LlamaVulkanLayer {
                input_norm,
                post_attention_norm,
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
    /// Tied embeddings reuse the embedding slot's buffer.
    fn ensure_lm_head_slot(&mut self) {
        if self.lm_head_slot.is_some() {
            return;
        }
        if self.config.features.tie_word_embeddings
            && let Some(slot) = &self.embedding_slot
        {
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

    /// The llama decode graph: validate, gather embeddings as a shader, then
    /// per layer the block above; final norm + lm head on the last position.
    /// Decode and small chunks take the batched path (two submissions per
    /// layer, issue #3) when every layer weight lives in the Ant VRAM
    /// bucket; anything else runs the eager per-operator graph below.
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
        // scale — llama has none).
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
    /// layer linear must live in the Ant VRAM bucket (a streaming weight
    /// needs per-column host stitching a recorded batch cannot express) and
    /// `CHEETAH_VK_BATCH=0` opts out (the parity harness compares the two
    /// paths through it).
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

    /// The batched forward (issue #3): the eager graph's per-operator
    /// submit/wait cycle becomes two recorded submissions per layer — the
    /// attention block (norm, q/k/v, rope; k/v rows read back for the host KV
    /// append) and the attention+MLP block (attention, o_proj, both
    /// residuals, post-norm, gate/up/activation/down). Only the activations
    /// cross a batch boundary (a few KiB per decode step); every intermediate
    /// stays device-side. The lm head stays eager (its output is the forward
    /// result and it has no Ant slot).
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
        let embedding_scale = cfg.features.embedding_scale;
        let rope_freqs = crate::chat::native::ops::scaled_freqs(
            cfg.rope_theta,
            head_dim,
            &cfg.rope_scaling,
        );
        // Bind the embedding table once (resident BF16 upload); f32/f16 keep
        // the per-forward host upload the eager path pays.
        if self.embedding_slot.is_none() {
            self.embedding_slot =
                crate::chat::vulkan::weights::upload_slot("model.embed_tokens.weight", &self.embedding, 0);
        }
        let (table_ptr, table_format, table_elements) = self.embedding.ffi_parts();
        let table_span = match &self.embedding_slot {
            Some(slot) => Span::resident(slot.handle),
            None => {
                let element_size = if table_format == 0 { 4 } else { 2 };
                Span::uploaded(
                    table_ptr,
                    table_elements * element_size,
                )
            }
        };

        // Embedding gather; the activations cross to host for the first
        // per-layer batch.
        let mut batch = Batch::begin(8)?;
        let activations = batch.gather(
            tokens,
            &table_span,
            table_format,
            hidden,
            embedding_scale,
        )?;
        let mut activations_host = vec![0.0f32; sequence * hidden];
        batch.readback(&activations, &mut activations_host)?;
        batch.end()?;

        for (layer_index, layer) in self.layers.iter_mut().enumerate() {
            let mut batch = Batch::begin(24)?;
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
            // device-resident KV buffer; no row touches host memory and the
            // whole layer records into one submission.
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
                Activation::Gelu => {
                    batch.gelu_mul(&gate, &up, false)?
                }
                Activation::NewGelu => {
                    batch.gelu_mul(&gate, &up, true)?
                }
            };
            let feed_forward = batch.linear_resident(&layer.down, &activated, sequence)?;
            let output = batch.add(&mlp_residual, &feed_forward)?;
            batch.readback(&output, &mut activations_host)?;
            batch.end()?;
        }

        // Final norm on the last position, then the eager lm head (its
        // result is the forward's return value and it carries no Ant slot).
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
impl ModelForward for LlamaVulkanExecutor {
    fn forward(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<f32>, String> {
        LlamaVulkanExecutor::forward(self, tokens, offset)
    }

    fn clear_cache(&mut self) {
        LlamaVulkanExecutor::clear_cache(self);
    }

    fn device_name(&self) -> &'static str {
        "Vulkan"
    }

    fn as_ant_tier_control(&mut self) -> Option<&mut dyn AntTierControl> {
        Some(self)
    }
}

#[cfg(feature = "vulkan")]
impl AntTierControl for LlamaVulkanExecutor {
    fn page_in_unit(&mut self, unit_id: &str, _tier: i32) -> bool {
        self.page_weight(unit_id, true)
    }

    fn evict_unit(&mut self, unit_id: &str) -> bool {
        self.page_weight(unit_id, false)
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod batched_parity_tests {
    use super::*;
    use crate::chat::registry::self;
    use std::collections::BTreeMap;

    /// Writes a tiny BF16 llama checkpoint: every tensor (and embedding row)
    /// carries a distinct deterministic pattern so the two decode paths must
    /// reproduce the same arithmetic to agree.
    pub(crate) fn write_fixture(directory: &std::path::Path) {
        let config = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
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

    /// Loads the fixture through the registration table with every layer
    /// linear planned into the VRAM bucket (the batched path's requirement)
    /// and runs one forward under the given CHEETAH_VK_BATCH setting.
    /// Loads the fixture through the registration table with every layer
    /// linear planned into the VRAM bucket (the batched path's requirement)
    /// and device-resident KV promoted (the 1.4 path).
    fn load_model() -> Box<dyn ModelForward> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("cheetah-batch-parity-{nonce}"));
        write_fixture(&base);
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
            registry::backend_loader_for_architecture("llama", "vulkan")
                .expect("llama registers a vulkan backend")
        else {
            unreachable!()
        };
        load(&paths, &[], raw, &plan).unwrap()
    }

    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn batched_forward_matches_eager_reference() {
        let _serial = crate::chat::vulkan::batch::device_test_guard();
        let mut eager = load_model();
        let mut batched = load_model();
        // SAFETY: test-scoped process env mutation; single-threaded test.
        unsafe { std::env::set_var("CHEETAH_VK_BATCH", "0") };
        let prompt = [3u32, 17, 25];
        let eager_logits = eager.forward(&prompt, 0).unwrap();
        let batched_logits = batched.forward(&prompt, 0).unwrap();
        assert_eq!(eager_logits.len(), batched_logits.len());
        for (index, (eager_value, batched_value)) in
            eager_logits.iter().zip(&batched_logits).enumerate()
        {
            assert!(
                (eager_value - batched_value).abs() <= 1e-3,
                "prefill logit {index}: eager {eager_value} vs batched {batched_value}"
            );
        }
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
            let next = argmax(&eager_logits);
            for (index, (eager_value, batched_value)) in
                eager_logits.iter().zip(&batched_logits).enumerate()
            {
                // The Q8 KV quantization step is the decode-step noise floor
                // (the eager GEMV vs the batched GEMM row noise, amplified to
                // one code step when a row value straddles a quantization
                // boundary). A graph bug diverges at O(1), far past this
                // bound.
                assert!(
                    (eager_value - batched_value).abs() <= 5e-2,
                    "step {step} logit {index}: eager {eager_value} vs batched {batched_value}"
                );
            }
            assert_eq!(
                next,
                argmax(&batched_logits),
                "step {step}: greedy token diverged"
            );
            token = next;
        }
        // SAFETY: test-scoped process env mutation.
        unsafe { std::env::remove_var("CHEETAH_VK_BATCH") };
        cheetah::native::vulkan::shutdown().unwrap();
    }

    fn argmax(values: &[f32]) -> u32 {
        values
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index as u32)
            .unwrap_or(0)
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod profile_probe {
    use super::batched_parity_tests::write_fixture;
    use crate::chat::registry::self;
    use std::collections::BTreeMap;

    /// Prints the CHEETAH_VK_PROFILE report for one batched decode session
    /// (the CLI skips destructors, so the substrate never reports there).
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn profile_batched_decode() {
        let _serial = crate::chat::vulkan::batch::device_test_guard();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("cheetah-profile-{nonce}"));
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
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            ] {
                plan.insert(format!("model.layers.{layer}.{unit}.weight"), "vram".to_string());
            }
        }
        let registry::BackendLoader::Vulkan(load) =
            registry::backend_loader_for_architecture("llama", "vulkan").unwrap()
        else { unreachable!() };
        let mut model = load(&paths, &[], raw, &plan).unwrap();
        let mut token = 3u32;
        for step in 0..8usize {
            let _ = model.forward(&[token], step).unwrap();
            token = (token + 5) % 30;
        }
        // Drain every lease so the substrate really shuts down and the
        // CHEETAH_VK_PROFILE report prints.
        for _ in 0..4 {
            let _ = cheetah::native::vulkan::shutdown();
        }
        let _ = std::fs::remove_dir_all(&base);
    }
}
