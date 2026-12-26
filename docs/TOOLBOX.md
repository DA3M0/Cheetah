# The OpsToolbox — the operator API sheet

The family author's menu: every operator the toolbox offers, its
contract, and when to call it. The field-by-field function reference
lives in [CODING_STANDARDS.md](CODING_STANDARDS.md) §10.15; this sheet
is the task-organized version. The worked example of composing these
into a family: [MODEL_REGISTRATION.md](MODEL_REGISTRATION.md) — the
registration template: [family_template.rs](family_template.rs).

**The one rule**: the toolbox carries operators and state, never model
structure — no family branch anywhere inside. The registration file
composes; the toolbox executes.

## The linear dispatch (the workhorse)

| Op | Signature | Contract |
|----|-----------|----------|
| `linear` | `(&mut self, unit, rows, cols, x, y)` | `y[rows] = W[unit]·x[cols]`. The dispatch chain: the registered quantized buffer → lazy first-use quantization (the source pages drop after) → stored-precision gemv. The LoRA branch adds `scale·B·(A·x)` after the base when `CHEETAH_LORA` is set. |
| `linear_batch` | `(unit, rows, cols, x, y)` | The chunked-prefill counterpart: `y[n, rows] = x[n, cols]·Wᵀ` — one weight read per row group instead of per token. |

**Unit ids are exact HF tensor names including `.weight`** — the id the
dispatch receives must match the manifest byte for byte.

## Norms (pick per the family's convention)

| Op | Convention | Families |
|----|------------|----------|
| `rmsnorm(unit, x)` | `x/√(mean(x²)+ε)·w` | llama/qwen/mistral/qwen3 |
| `rmsnorm_offset(unit, x)` | `(1+w)` variant | gemma |
| `layernorm(unit, x)` | mean-subtract + weight+bias | phi |

## The unit-optional pattern (the composition core)

`add_bias(values, unit)` and `qk_norm(values, heads, head_dim, unit)`
**no-op when the unit is absent from the manifest** — call them
unconditionally and let the checkpoint decide. This is what lets llama
(no biases) and qwen2 (biases) share one code shape. A delta that CANNOT
be expressed as unit-optionality (a different residual structure,
activation or projection naming) is a NEW FILE, not a flag.

## Embedding & head tails

| Op | Contract |
|----|----------|
| `embedding_row_into(token, out)` / `_unit(unit, token, out)` | One embedding row (the `_unit` form for wrapped checkpoints) |
| `lm_head_into(unit, hidden, logits)` | Vocabulary logits via the chunked Ant sweep (16k-row chunks, each released) |

## Attention & KV

| Op | Contract |
|----|----------|
| `cache_append(layer, k, v)` | Appends one position's K/V (post-rope keys) |
| `attention(layer, position, q, out)` | Per-token GQA decode (the sliding window resolves from config) |
| `attention_chunk(layer, offset, rows, q, out)` | The chunk-batched prefill attention (the KV read once per chunk) |
| `kv_truncate(positions)` | The speculative rollback (the rejection trims; re-appending is bit-equivalent) |
| `clear_kv()` | Between generations |

Rope runs host-side via `ops::rope_heads_scaled(values, heads, head_dim,
rotary_dim, position, theta, &scaling)` — the shared scaling table both
backends consume.

## Activations (ops.rs free functions)

`ops::silu_multiply(gate, up)` (llama-shaped SwiGLU),
`ops::gelu_multiply` (gemma GeGLU), `ops::gelu` (phi's tanh-GELU).

## The MoE block

A sparse family's feed-forward: the router linear → the shared
`chat::moe::select_experts` (softmax → top-k → renormalize) → the
per-expert gate/up/down with route-weighted accumulation — the mixtral
pattern (see mixtral.rs's `forward_moe_block`; qwen.rs carries the
Qwen3-MoE variant with the `MoEExpertLayout::QWEN3_MOE` naming).

## The Ant hooks (per forward step)

| Op | When |
|----|------|
| `drop_disk_units_of_layer(layer)` | After every layer's step — the transient stays one layer |
| `apply_tiers(plan)` | At load (the plan install) |
| `page_in_unit` / `evict_unit` | The AntTierControl impl forwards |

## The speculative primitives (2.0)

| Op | Contract |
|----|----------|
| `forward_verify` | The span forward returning the flattened per-position logits |
| `forward_verify_with_hidden` | The logits AND the per-position pre-norm hiddens (the draft head's loop) |
| `kv_truncate` | The rollback to the accepted prefix |
| `forward_last_hidden` / `embedding_row` / `lm_head_score` | The head-loop's input/scoring trio |

## The shape of a family file

Every registration file carries, in order: the declarative constants
(architectures/template/stops/backends/family) → the native runtime
struct + constructors → the forward assembly (position + chunk paths) →
the ModelForward/AntTierControl impls → the loaders → the family's
vulkan executor → the tests. The template with STEP markers:
[family_template.rs](family_template.rs); the walkthrough:
[MODEL_REGISTRATION.md](MODEL_REGISTRATION.md).
