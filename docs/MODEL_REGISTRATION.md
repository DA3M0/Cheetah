# Registering a model family — step-by-step

The hands-on guide for making a new model run on Cheetah. This is the
walkthrough; [REGISTRY.md](REGISTRY.md) is the field-by-field reference
for the resolution layer, and [CONTRIBUTING.md](CONTRIBUTING.md) rates
the work. Read this first, keep REGISTRY.md open beside it.

The punchline up front: **adding a family is adding a file** —
`src/chat/registrations/<family>.rs`. build.rs discovers every file in
that directory automatically (the directory is the contract: no
exclusion list, no table edits, no core-code branches). Most of the work
is reading the model's `config.json` and the checkpoint's tensor names,
not writing code.

---

## Step 0 — Classify the shape (do this before writing anything)

Cheetah is **decoder-only, text-only**: a causal autoregressive decoder
stack over plain text. Encoder–decoder architectures (BERT/T5-style),
bidirectional attention, and multimodal inputs are out of scope by
design ([CAPABILITIES.md](CAPABILITIES.md) §7).

Classify the checkpoint against the **registered families** (see the
table at the bottom of this page):

| the checkpoint's architecture | the tier | the work |
|---|---|---|
| An existing family's shape (a same-shape release, a distilled or fine-tuned variant) | **T0 — already runs, probably** | Validate (Step 5) and publish; possibly a config probe for a field variant |
| A known family with structural deltas (a new norm placement, a window pattern, a pooling variant) | **T1 — wiring** | Compose the existing operators per Step 2; at most 1-2 small ops |
| A genuinely new block topology (a new attention form, an MLP variant) | **T2 — new family file** | Steps 1-5 in full |
| A new *kernel mechanism* (a new attention math, a new KV layout) | **T3 — the core-kernel work** | A design pass first ([PLAN_REDUCTIONS.md] style); the operator catalog gets the op |

**Try running it first.** Many same-shape releases run today:
download → `cheetah init <repo> <dest>` → `echo 'Hello' |
cheetah <dest> --max-tokens 32 --temperature 0`. If it generates
coherently, the registration work is validation and docs, not code.

## Step 1 — Read the model's own metadata

From the checkpoint's `config.json` (and `generation_config.json` for
the terminators):

- `architectures[0]` (e.g. `Qwen2ForCausalLM`) — the registry's lookup
  key; a family declares which architecture names it answers to.
- The head parameters: `hidden_size`, `num_attention_heads`,
  `num_key_value_heads` (GQA), `head_dim` (may differ from
  `hidden_size / num_attention_heads`), `num_hidden_layers`,
  `intermediate_size`, `vocab_size`.
- `rms_norm_eps`, `rope_theta`, `rope_scaling` (linear / llama3 are
  resolved; other types error at resolution).
- `tie_word_embeddings` (the lm head reads the embedding table when
  true), `sliding_window` + `layer_types` (the hybrid window patterns).
- The MoE fields when present: `num_local_experts`,
  `num_experts_per_tok`, the expert intermediate size.

Then list the checkpoint's tensor names (`safetensors` header or
`huggingface-cli`): the **unit naming** is what the weight store keys on
(`model.embed_tokens.weight`, `model.layers.N.self_attn.q_proj.weight`,
`model.norm`, `lm_head.weight`, ...). A fused checkpoint (the HF
wrapper-style releases) nests these under a prefix or inside a
sub-config — see Step 4.

## Step 2 — Register by tier

### T0 — the same-shape validation

Nothing to write if the model loads and generates. The work:
validate on a real prompt (coherent greedy output over 32+ tokens),
record the result in the validated-models list (docs/REGISTRY.md), and
— if the config carried a field variant no probe reads — add the
smallest probe to `DecoderConfig::resolve` (Step 3's probe section).

### T1/T2 — the family file

Add `src/chat/registrations/<family>.rs` (copy the closest existing
file — `llama.rs` is the dense template, `mixtral.rs` the MoE one,
`qwen.rs` the newest qwen skeleton (qwen2 + qwen3 + qwen3_moe in one topology-true file)). The skeleton with STEP markers lives inline below
([TOOLBOX.md](TOOLBOX.md) is the operator menu). The file has four parts
([REGISTRY.md](REGISTRY.md) §2 is the field-by-field reference):

1. **The declarative constants**: the architecture names answered to,
   the chat template id, the stop markers, the backend loaders
   (native always; vulkan when the family has an executor), the family
   constants (the per-published-size profile table — hidden alone is
   ambiguous within a family).
2. **The config probes**: `DecoderConfig::resolve` reads the model's
   config.json into the decoder's shape. Extend it only when this family
   carries fields no existing probe reads.
3. **The `ModelForward` implementation**: the forward composed from the
   `OpsToolbox` operators in the family's order — embedding row →
   per-layer (rmsnorm → q/k/v batched linear → rope → cache append →
   attention → o_proj → residual → rmsnorm → mlp → residual) → final
   norm → lm head. **A new shape is new composition, not new core code**
   — the shared math operators live family-free in `native/ops.rs`.
4. **The tests**: the forward-parity suite (the reference math +
   residency parity, the same pattern as the gemma/phi suites in
   `native/decoder.rs`).

The skeleton with STEP markers (a walkthrough artifact — NOT compiled;
the real references are the family files themselves):

```rust
// The family registration skeleton — the shape every registration file
// shares (llama/qwen/mistral/gemma/phi/mixtral are the references).
// The ops menu: docs/TOOLBOX.md.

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
    // The native loader always; the GPU loaders behind the features.
    #[cfg(feature = "vulkan")]
    { &[("native", BackendLoader::Native(x_native_loader)),
       ("vulkan", BackendLoader::Vulkan(x_vulkan_loader))] }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    { &[("native", BackendLoader::Native(x_native_loader)),
       ("metal", BackendLoader::Metal(x_metal_loader))] }
    #[cfg(not(any(feature = "vulkan", all(target_os = "macos", feature = "metal"))))]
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

// ==== STEP 6 — the GPU executors (behind the features) ====
// The config fn (the feature set per generation), the loader, the decode
// graph (one layer struct per GPU layer; the shared machinery in
// src/chat/vulkan/ and the metal executor's substrate in src/chat/metal.rs
// + substrate/metal/).

// ==== STEP 7 — the tests ====
// The reference-math suite (the whole forward vs plain tensor math),
// the residency parity, the chunked/verify bit-exactness, the HF-reference
// parity via the fixture harness (scripts/parity/ — see docs/PARITY.md).
```

Rebuild — the registry tests assert the name uniqueness, the
native→family presence, and the backend agreement at compile/test time.

### T3 — a new kernel mechanism

Stop. Write a design pass first (the measured justification, the
numerics plan, the parity strategy — see PLAN_REDUCTIONS.md Part P for
the house format), get it reviewed, then: the operator(s) join the
`src/chat/ops/` catalog (one file, one catalog code, the reference
fixture FIRST), and the family composes them. The recent worked
example: the online-block attention (PLAN_REDUCTIONS.md, P1 #3).

## Step 3 — Fused checkpoints (the HF wrapper-style releases)

Wrapper-style checkpoints nest or rename the standard tensors:
- A **unit prefix** (everything under `model.` or a custom root) —
  the weight store keys on the full tensor names; the registration's
  unit constants carry the prefix (see the `unit_prefix` handling in
  the existing families).
- A **text_config sub-object** (the multimodal wrappers) — flatten it:
  the text decoder's fields live under `text_config.` in config.json;
  the resolve probes read the sub-object when the parent names it.
- **Fused projections** (qkv fused into one tensor) — split at load
  (the phi registration is the fused-projection template; see its
  tensor set).

The test: `cheetah init` must produce a prepared directory whose
manifest lists every unit the forward assembly names — a missing unit
is a naming mismatch, visible at init time, not at generation time.

### The gated models (the license-gated repos)

The license-gated repos (the Gemma/LLaMA-class) block the anonymous
pulls. Three routes, in preference order:

1. **The community ungated copies** — the identical configs/weights
   re-uploaded ungated (e.g. `unsloth/gemma-3-4b-it`): the fastest route
   for the registration analysis (the config is byte-identical).
2. **`HF_TOKEN`** — the hub reads it natively (hub.rs); the token needs
   the gated repo's license accepted on the account.
3. **The mirrors** pass the auth through for the ungated repos only.

The registration analysis needs only the config — the ungated copy
suffices; the license-clean weights remain the user's init choice.

## Step 3b — The validation layering (the config-driven registration)

The registration itself is **config-driven**: the probes read the
config's fields, the shapes derive from it, and the profiles table lists
the size variants — **the whole registration needs only the
`config.json`** (under a kilobyte). The weights split across three
layers, and the developer's machine never stores a full checkpoint:

| Layer | What it needs | Where it runs |
|-------|---------------|---------------|
| **The registration** | `config.json` only (the field shapes, the architecture id, the chat template) | Local — kilobytes |
| **The correctness suite** | The tiny fixture (the seed-42 random weights, generated locally by the fixture harness — zero downloads) | Local — kilobytes |
| **The end-to-end validation** | The real checkpoint | **The CI cloud pulls it on demand** (the e2e-lane pattern: the hub download inside the runner — Qwen2.5-0.5B fetched in 6.3s) |

The honest trade-off: the config sometimes disagrees with the actual
tensors (a missing tokenizer, a dtype variance, a field the probes
mis-derive) — those mismatches surface in the CI e2e (one round trip),
not locally. The trade buys a zero-storage registration workflow: the
real checkpoints join only when a model is demoed or benchmarked
locally, or when a full-featured runner (the self-hosted one) runs the
acceptance suite against the downloaded weights.

## Step 4 — Validate (the acceptance workflow)

1. **Prepare**: `cheetah init <source> <dest>` — the C-side writer
   produces the aligned shards, the manifest (`cheetah_manifest.json`),
   the units manifest, and copies the config/tokenizer. A missing unit
   at init = a tensor-name mismatch (Step 3).
2. **The generation smoke**: `echo 'Hello' | cheetah <dest>
   --max-tokens 64 --temperature 0` — coherent greedy output, no
   NaN/inf in the stream.
3. **The logits parity** (the strong check): generate the reference
   logits from a transformers run of the same tokens (the fixture
   pattern — see `scripts/parity/llava_tower_fixture.py` for the generator
   style, the tower block-boundary fixtures for the tolerance
   conventions) and assert `max_diff` within the tolerance. The
   forward-parity suite in `native/decoder.rs` is the pattern for the
   family-level tests.
4. **The residency parity** (the Ant-enabled machines): the same
   generation under the tier transitions — the reference suite in
   `native/decoder.rs` covers the pattern.
5. **The performance sanity**: the tokens/s at a short context should
   land in the family's expected band (a wild deviation usually means a
   dtype fell back unexpectedly).

## Step 5 — Publish

- docs/REGISTRY.md: the family's entry in the validated-models list
  (the sizes, the precision notes, the quirks).
- The CHANGELOG entry (the Unreleased section).
- The issue: close the registration line's item (or the validation
  comment on the tracking issue).

---

## The registered families (the shape reuse table)

| family file | covers | notes |
|---|---|---|
| `qwen.rs` | Qwen2 / Qwen3 / Qwen3-MoE (the merged qwen family; the loaders dispatch on the config's model_type) | the newest full-wired skeleton (the chunk-batched attention, the speculative primitives) |
| `llama.rs` | Llama 2/3.x (the llama3 rope scaling resolved) | the speculative primitives wired; the fixture template |
| `mistral.rs` | Mistral / Nemo-class | |
| `mixtral.rs` | Mixtral MoE | the MoE routing + the batched expert template (the Qwen3MoE fusion source) |
| `phi.rs` | Phi family | the fused-projection template |
| `gemma.rs` | Gemma (the simplified full-span attention) | Gemma 3's QK-norm/window deltas are the documented wiring tier |
| `qwen2_embedding.rs` | the Qwen embedding family | the mean-pooled sentence vector + `/v1/embeddings` |

The full-wired = the prefix cache + the speculative primitives (the
per-family state as of this writing; the closeout batch tracks the
gaps — see PLAN_REDUCTIONS.md P3.4).

---

## The quick checklist

- [ ] Step 0: the shape classified; the already-runs case tried first
- [ ] The config.json + the tensor names read; the unit naming mapped
- [ ] The tier's path: T0 validate / T1-T2 the family file / T3 the
      design pass first
- [ ] `DecoderConfig::resolve` extended only for the new fields
- [ ] The parity tests added (the reference math + the residency)
- [ ] `cheetah init` clean; the generation smoke coherent
- [ ] The logits parity within the tolerance
- [ ] docs/REGISTRY.md + the CHANGELOG + the issue closed

---

## The parity gate (the HF-reference harness)

Every registration's validation now includes the HF-reference parity:
add the architecture to `scripts/parity/hf_reference_fixture.py`'s config map,
generate the tiny fixture, wire the parity test (the mistral/qwen2
modules are the templates), and assert 1e-4 against the committed
PyTorch reference. The full contract — the precision policy, the
envelopes, and what the harness has caught — lives in
[PARITY.md](PARITY.md).
