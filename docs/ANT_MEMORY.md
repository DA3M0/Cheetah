# Ant memory manager — developer guide

This is the developer documentation for Ant, Cheetah's model memory manager,
and for the native CPU inference backend that implements it. It covers the
file formats, the parameter-resolution chain, the residency planner, the
native backend architecture, the SIMD kernels, the testing infrastructure, and
the step-by-step process for adding a new model family.

For the architecture-driven model resolution layer (how a model family gets
its chat template, backend capability, and inference constants), read
[REGISTRY.md](REGISTRY.md) alongside this document.

---

## 1. Design goals and context

Cheetah decided early on **not to support GGUF**. Ant (VRAM / RAM / Disk
tiers) is therefore the project's only memory-management direction, and the
native CPU backend is its execution vehicle.

The core idea: after `cheetah init`, a model is split into **atomic units**
(one per tensor). Every unit is assigned a **residency tier**:

| Tier | Meaning | Real memory behavior (native backend) |
|------|---------|----------------------------------------|
| `VRAM` (0) | hot resident | pages stay faulted in across generation steps |
| `RAM` (1) | resident | pages stay faulted in across generation steps |
| `Disk` (2) | cold | pages are dropped with `madvise(MADV_DONTNEED)` and stream back in per step (Linux/macOS; on Windows no madvise is wired — the drop is a no-op and disk-tier pages stay resident until OS memory pressure reclaims them) |

On the native backend, tiers act on **real memory pages**, not bookkeeping.
That is the central design point: a `Disk`-tier unit contributes ~0 resident
bytes; its bytes re-fault from the OS page cache on the next access.

History: the first implementation phase ran tiers on the original owned-tensor backend, where
they were bookkeeping-only (measured RSS was identical with Ant on or off —
see §13 for the full measurement history). The native backend exists because
The original backend's owned-tensor design cannot keep weights mmap-backed.

---

## 2. Terminology

- **Atomic unit** — one Safetensors tensor in a prepared model, identified by
  its tensor name (`unit_id`, e.g. `model.layers.0.self_attn.q_proj.weight`).
- **Prepared model directory** — output of `cheetah init`: aligned shards
  under `.cheetah/weights/`, plus `cheetah_units.json`, `cheetah_manifest.json`,
  a copied `config.json` and `tokenizer.json`.
- **Residency plan** — map `unit_id → tier` produced by the planner.
- **Family** — a model family (llama, qwen2, …) with its own fallback
  inference constants (`ModelFamily`) and native backend support.
- **Runner** — a family's native forward implementation: one
  `ModelForward` struct per registration file
  (`src/chat/registrations/<family>.rs`, e.g. `LlamaNative`,
  `MixtralNative`, `PhiNative`) that composes the shared `OpsToolbox`
  (`src/chat/native/ops.rs`) in its architecture's order. The toolbox
  carries the operators and inference state; the runner carries the layer
  stacking.

---

## 3. Prepared-directory file formats

### 3.1 `cheetah_units.json` (written by `cheetah init`, C side)

A JSON array, one entry per tensor. Schema:

```json
{
  "unit_id": "model.layers.0.self_attn.q_proj.weight",
  "name": "model.layers.0.self_attn.q_proj.weight",
  "dtype": "BF16",
  "shape": [896, 896],
  "bytes": 1605632,
  "source_file": "layer_0.safetensors",
  "source_offset": 28000256,
  "shard": "layer_0.safetensors",
  "layer_id": 0
}
```

Notes:

- **`source_offset` is relative to the shard's payload section**, not the file
  start. Absolute byte position = `8 + header_length + source_offset`
  (Safetensors layout: 8-byte LE header length, JSON header, payload).
- **`layer_id` semantics**: tensors whose name matches `layers.N` get `N`;
  everything else (embeddings, final norm, head) shares `layer_id 0` with the
  first decoder layer. The decoder layer count is `max(layer_id) + 1`.
- `dtype` is the *stored* dtype of the prepared shards (typically `BF16`).

### 3.2 `cheetah_manifest.json` (written by `cheetah init`)

The manifest makes a prepared directory **self-describing**. The `model`
object is the authoritative parameter snapshot:

```json
{
  "format": "cheetah-vulkan-safetensors-v1",
  "alignment": 4096,
  "model": {
    "model_type": "qwen2",
    "num_hidden_layers": 24,
    "hidden_size": 896,
    "intermediate_size": 4864,
    "vocab_size": 151936,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "max_position_embeddings": 4096,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-06,
    "tie_word_embeddings": true
  },
  "chat_template": "qwen",
  "stop_markers": ["<|im_end|>", "<|endoftext|>"],
  "shards": [ { "group": "layer_0.safetensors", "file": "...", "size": 29843456 } ],
  "tensors": [ ... ]
}
```

Every heuristic-derived field carries a `_source` annotation:

- `model_type_source`: `"source config.json"` or `"tensor-name heuristic"`.
- `num_attention_heads_source`: `"source config.json"`,
  `"inferred from q_norm and q_proj tensor shapes"` (exact), or
  `"estimated from hidden_size; verify"` (heuristic — the config path takes
  precedence when available).
- `max_position_embeddings_source`: `"source config.json"` or
  `"default (4096)"`.
- `rope_theta_source` / `rms_norm_eps_source` /
  `tie_word_embeddings_source`: `"source config.json"` (present when the
  source config carried the field).

Source layout in `cheetah_init.c`: `json_number_field_from_file` /
`json_bool_field_from_file` snapshot the fields out of the source
`config.json` during init; `finalize_inference` applies config values over the
shape heuristics (heuristic `head_dim`: `hidden >= 2048 → 128`, else 64).

### 3.3 `cheetah_ant_settings.json` (user-managed)

Written automatically by `cheetah init` (the auto plan) or hand-tuned in place. Schema:

```json
{
  "enabled": true,
  "topology": "discrete_gpu",
  "vram_pool_bytes": 16000000,
  "ram_budget_bytes": 32000000,
  "disk_dir": null,
  "resident_units": [],
  "eviction_policy": "lru",
  "prefetch_stages": 2,
  "allow_vram_swap": true
}
```

- `topology` (v2.1.0, Ant v2 skeleton) = the memory affinity ladder the
  planner walks: `discrete_gpu` → {vram, ram, disk} (the default, always
  executed), `unified` → {unified, disk} executes under the `ant-uma`
  capability (2.1.0 beta — on a unified-memory Mac the host RAM IS the
  GPU-accessible pool; see docs/CAPABILITIES.md §6), `npu` → {npu,
  unified, disk} stays DECLARED-but-unexecuted (the backend is delayed
  indefinitely). A declared-but-unexecutable topology refuses LOUDLY
  with the capability named. Missing key = the discrete default (every
  preset written before the field still loads). On `unified` the
  `ram_budget_bytes` funds the single pool (`vram_pool_bytes` is
  meaningless there).
- `resident_units` are **pinned** units (lead-affinity tier in the planner).
- `prefetch_stages` = units paged back in per generation step.
- `allow_vram_swap` = permit evict-to-fit during VRAM-targeted swap-ins.
- `eviction_policy` (`lru|clock|clock2`) is metadata today.

Resolution order (see `resolve_ant_settings` in `src/main.rs`):
**preset file (when `enabled`) → built-in defaults**. `cheetah init` writes
the preset automatically; all
three entry points (init / chat / serve) then execute with exactly those
settings.

---

## 4. Parameter-resolution chain

The native backend must keep working when the model directory's
`config.json` is missing or incomplete ("directory completeness"). Parameters
resolve field-by-field through a three-level fallback:

```text
config.json field  →  units-manifest derivation  →  architecture family default
```

1. **config.json** (authoritative when present). `Engine::load` reads it; if
   the file is missing, `synth_config_from_manifest` rebuilds a minimal config
   from the manifest snapshot, merging the family's `extra_config_json`
   (config fields such as `hidden_act`, `sliding_window`) and family
   fallback values for any field the snapshot does not carry (backwards
   compatible with manifests written before the snapshot was extended).
2. **units-manifest derivation** (`DecoderConfig::resolve`):
   - `hidden_size`, `vocab_size` ← `model.embed_tokens.weight` shape
     (`[vocab, hidden]`),
   - `num_hidden_layers` ← `max(layer_id) + 1`,
   - `intermediate_size` ← `mlp.gate_proj.weight` out-features,
   - `q_out`/`k_out` ← `self_attn.q_proj.weight` / `k_proj.weight`
     out-features.
3. **family defaults** (`ModelFamily`, see [REGISTRY.md](REGISTRY.md) §2):
   `rope_theta`, `rms_norm_eps`, `tie_word_embeddings`, and the **size
   profile table**.

The one thing that cannot be derived from shapes is the
**q_heads / kv_heads / head_dim split** (hidden 4096 could be 32×128 or
28×128, and hidden alone is ambiguous inside a family — llama2-7B and
llama3-8B share hidden 4096 but differ in vocab and kv heads). The family
`profiles: &[(hidden_size, vocab_size, q_heads, kv_heads, head_dim)]` table
declares it for published sizes; when neither config nor profile resolves it,
the backend errors with a clear message instead of guessing.

---

## 5. Residency planning

`Ant::plan_residency` (in `src/ant.rs`) is a pure function:
`(units, settings) → BTreeMap<unit_id, tier>`.

Algorithm:

1. Units whose `unit_id` appears in `settings.resident_units` are **pinned**
   and sorted first (they get VRAM unconditionally).
2. Remaining units sort by `(layer_id, unit_id)` — **numeric layer order**, so
   the VRAM→RAM boundary falls inside one layer deterministically. (The first
   implementation sorted by `unit_id` string, which scattered `layers.10`
   before `layers.2`; layer-ordered fill makes partial layers meaningful.)
3. Greedy fill per unit:
   - `bytes > vram_pool` → never fits VRAM,
   - else if `vram_used + bytes <= vram_pool` → `vram`,
   - else if `ram_used + bytes <= ram_budget` → `ram`,
   - else → `disk`.

Because units are per-tensor and some are tiny (layernorms ~1.8 KB, biases
~256 B), a layer whose budget sliver still admits its small units becomes a
**partial layer** (some units VRAM, rest RAM/Disk). Partial layers are
explicitly tracked: `Ant::layer_residency_summary` returns per-layer
VRAM/RAM/Disk unit+byte counts with states `full_vram` / `partial` /
`full_ram` / `full_disk`, and the startup banner prints the breakdown
(`ant layers: 0 full-vram, 24 partial, ...`).

`ant_apply_budget` runs after planning at load time: when the total resident
bytes exceed the budget (and the device is an accelerator), units are evicted
lowest-priority-first (RAM tier before VRAM, higher layers first; pinned
units never move).

---

## 6. Load pipeline (`Engine::load`)

The full sequence, in order:

1. Read `config.json` (or synthesize from the manifest — §4).
2. Parse `ModelConfig` (architecture lookup via the normalized architecture
   name, `max_position_embeddings`, eos ids).
3. Read tokenizer, resolve chat template / stop markers.
4. Resolve Ant settings (§3.3).
5. Open the units manifest and plan residency (`plan_residency`).
6. Apply the budget (`ant_apply_budget`) → `ant_evicted` list.
7. Derive the layer summary (§5) and seed the runtime bookkeeping (§7.8).
8. **Native selection**: on CPU devices, look up
   `backend_loader_for_architecture(architecture, "native")` (see
   [REGISTRY.md](REGISTRY.md) §2). When the architecture resolves to a native
   backend, the native loader receives `(model_dir, config_bytes, raw_config,
   plan, family)` and builds the runtime with tiers applied to real pages.
9. Otherwise fall through to the device backends: Vulkan → the
   independent executor. The original CPU path is retired
   (an explicit guidance error, not a silent fallback).
10. Seed `AntRuntimeState` from the plan (§7.8) and print the startup banner
    (`ant plan`, `ant layers`, `ant swap`, `backends`).

---

## 7. Native backend architecture

Files (all under `src/chat/native/`):

| File | Role |
|------|------|
| `store.rs` | `MmapWeightStore`: shard mapping + unit index + tier table + madvise control |
| `ops.rs` | the OpsToolbox: compute kernels (gemv, rmsnorm (+ gemma offset), layernorm, rope, softmax, silu, gelu (tanh), dequant) + the shared inference state (KV caches, quantized linear dispatch, routing-aware expert residency, Ant tier plumbing, debug capture). No family branches |
| `decoder.rs` | `DecoderConfig` resolution (config.json → units manifest → family constants) + the declarative delta tags (`DenseFeatures`, `MoEExpertLayout`) + the native forward test suite |
| `kernels.rs` | compatibility alias re-exporting `ops` (the precision registry reaches `gemv_q8`/`gemv_q4` through this path) |
| `mod.rs` | module glue and docs |

The per-family runners live outside this directory, in the registration files
(`src/chat/registrations/<family>.rs`): each one implements
`ModelForward` (+ `AntTierControl`) by composing toolbox ops —
`LlamaNative` / `Qwen2Native` / `Qwen3Native` / `MistralNative` /
`MixtralNative` (sparse MoE with router + per-token expert routing via
`num_experts_per_tok`) / `GemmaNative` (offset norms + embedding scale +
GeGLU) / `PhiNative` (LayerNorm + parallel residual + fused projections).

### 7.1 `MmapWeightStore`

- Opens every shard referenced by the units manifest (one `memmap2::Mmap`
  each), parses the Safetensors header (8-byte LE length + JSON) and records
  `data_start = 8 + header_len` per shard.
- Unit → absolute byte range: `data_start + source_offset`, length `bytes`.
- `slice(unit_id) -> (&[u8], WeightDType, &[usize])` — zero-copy view;
  `unit_shape` / `contains` / `max_layer_id` support parameter derivation.
- **Tier state** lives in a `Mutex<HashMap<String, Tier>>` (the store is
  shared as `Arc` across runtime clones; interior mutability required).
- **Page control**:
  - `page_in(unit)` — touches one byte per page so RSS reflects the tier
    immediately;
  - `drop_pages(unit)` / `drop_range(unit, start, len)` —
    `madvise(MADV_DONTNEED)`; the mapping stays valid and re-faults on the
    next access (no-op on Windows — no madvise there; see §1);

  - `drop_disk_units_of_layer(layer)` — called after every layer's step so a
    generation holds only the planned resident bytes (plus one transient
    layer);
  - `lm_head_into` sweeps the head unit (tied → the embedding, untied →
    `lm_head.weight`) in 16k-row chunks and drops each chunk (the ~272 MB
    0.5B embedding is the largest transient).

### 7.2 Forward pipeline (registration-owned, OpsToolbox-driven)

Per position (looped over the token sequence):

```
hidden = embed_row(token)                       // gather hidden bf16 → f32
for each layer:
    normed = rmsnorm(hidden, input_layernorm)   // f32 activations
    q = gemv(q_proj, normed) [+ bias]           // optional bias (llama: none)
    k = gemv(k_proj, normed) [+ bias]
    v = gemv(v_proj, normed) [+ bias]
    [q_norm per head] [k_norm per head]         // qwen3-style, optional, pre-rope
    rope(q, pos), rope(k, pos)                  // rotate-half, matches the reference computation
    kv cache append (post-rope keys)
    attention: GQA (q_heads/kv_heads groups), causal via cache length and the
               sliding window (`window_start` masks keys outside the window),
               4-accumulator softmax-weighted value sum
    hidden += o_proj(attn_out)
    normed = rmsnorm(hidden, post_attention_layernorm)
    dense:   hidden += down(silu(gate(normed)) ⊙ up(normed))
    MoE:     router logits → select_experts (softmax → top-k → renormalize)
             hidden += Σ route_weight · down_e(silu(gate_e(normed)) ⊙ up_e(normed))
    drop_disk_units_of_layer(layer)             // Ant: release cold pages
hidden = rmsnorm(hidden, model.norm)
logits = lm_head(hidden)                        // tied → embed rows; untied → lm_head.weight
drop_disk_units_of_layer(0)                     // embed/norm bucket
```

- **KV cache**: per layer, flattened as
  `[position * kv_heads * head_dim + index]`. Default storage is signed
  int8 codes plus one f32 scale per (`CHEETAH_KV_Q8=0` restores f32):
  `(position, kv_head)` (symmetric per-head `max|v|/127`). `cache_append`
  quantizes at append time, so continuation and snapshot/restore stay
  bit-exact within one storage mode; attention expands codes in the score and
  value loops rather than materializing an f32 cache. Snapshots carry the
  same storage mode (`QuantizedKvSnapshot`), keeping the prefix cache compact.
- **Optional units** are resolved by `store.contains` — attention biases and
  q/k norms are family-optional; tied-vs-untied embeddings likewise. Each
  family's runner expresses its own shape (llama: no bias, untied; qwen2:
  bias, tied; qwen3: q/k norms, tie varies) and the unit-optional ops
  (`add_bias`, `qk_norm`) keep the composition branch-free.
- **`DecoderConfig::resolve`** implements the parameter chain (§4).
- **Sparse (sliding-window) attention**: `DecoderConfig.sliding_window`
  resolves from `use_sliding_window` (default `true`) × `sliding_window`;
  `window_start = position + 1 - window` (clamped so the softmax is never
  all-masked) starts both the score and the accumulation loops, so keys older
  than the window are never read. `window == 0` attends to the whole cache —
  the same rule `shared_ops.comp` applies on Vulkan.
- **MoE feed-forward**: `forward_moe_block` (vs `forward_dense_mlp`) — router
  logits go through the shared `chat::moe::select_experts` rule (softmax over
  all experts → top-k by logit → selected weights renormalized to 1), each
  selected expert's down-projection joins the residual scaled by its route
  weight, and per-(layer, expert) residency follows the selection. Unit ids
  carry the full tensor name including the `.weight` suffix
  (`MoEExpertLayout::router_unit` / `expert_unit`).
- **Speculative + prefix-cache hooks**: the native families implement
  `kv_snapshot` / `restore_kv_prefix` (bit-exact prefix reuse across
  generations, the KV stored in its cache mode) and, where the chunk path
  exists, `kv_truncate` / `forward_verify` — the speculative-decoding
  rollback plus the batched verify forward, bit-exact with the
  per-position walk.
- `forward` returns the final-position logits only (`Vec<f32>`), matching the
  backend-agnostic `ModelForward::forward(&[u32], usize)` boundary.

### 7.3 Compute kernels (native/ops.rs)

- `gemv(weight_bytes, dtype, rows, cols, x, y)` — rows ≤ `GEMV_CHUNK_ROWS`
  (128) run sequentially (rayon fork/join would exceed the compute); larger
  matrices split into 128-row rayon chunks. Non-BF16 dtypes dequantize into
  one scratch buffer per sequential call or per rayon chunk, never per row.
- `gemv_q8` / `gemv_q4` — quantized-domain matvecs (row scale × int8/int4
  codes in f32 accumulate). The row dot is AVX2+FMA (`_mm256_cvtepi8_epi32`
  widening for q8; nibble unpack + 4-bit sign extension for q4) with portable
  scalar tails, so Q8/Q4 weights stream at a fraction of the f32 bandwidth.
- `dot_row_bf16_fused` — the hot f32-weight path. Two implementations behind
  one call site:
  - **AVX2+FMA intrinsics** (x86_64, `is_x86_feature_detected!` guarded,
    `#[target_feature(enable = "avx2,fma")]`): one 256-bit load = 16 bf16
    lanes; each 128-bit half is zero-extended (`cvtepu16_epi32`) and shifted
    (`slli_epi32(16)`) — the u32 lane becomes `bf16 << 16`, which bit-casts to
    the f32 value with lanes preserved — then two `_mm256_fmadd_ps` per
    16-element chunk; horizontal reduction once per row (store + sum).
  - **Portable fused loop** (`as_chunks::<8>` row × `as_chunks::<4>` x, four
    accumulators, pure bit arithmetic). On AVX2 hardware LLVM compiles this to
    equivalent vector code (measured parity — see §10), so the portable path
    is the correctness reference and the non-AVX2 fallback in one.
- `gemm_q8` / `gemm_q4` (v1.3.4) — batched multi-token matmuls over the
  quantized buffers: each weight row's codes are read once per token group
  (≤ 4 tokens) instead of once per token, fixing the quantized prefill
  regression; wired through the precision registry's `NativeOps.gemm` and
  `OpsToolbox::linear_batch`. Isolation tests pin bit parity against the
  per-token gemv path.
- `scaled_freqs` (v1.3.4) — the per-index RoPE frequency table under
  `RopeScaling` (None / linear / llama3 NTK-by-parts): the single source of
  truth both backends consume (the native kernel rotates against it; the
  Vulkan shader receives it through buffer b4).
- `reduce_argmax` / `reduce_sum` / `reduce_mean` / `reduce_max` (v1.3.1) —
  reductions over one axis of a row-major buffer; the argmax replicates
  `sample_token`'s `max_by(total_cmp)` greedy scan exactly. Validated
  against the PyTorch reference (see docs/REDUCTIONS_VALIDATION.md).
- `rmsnorm`, `rope_in_place` (rotate-half; **`f32::sin_cos` returns
  `(sin, cos)` — historically swapped, guarded by a comment and tests**),
  `silu_multiply`, `softmax` (stable, in place).
- `rope_heads` — per-head rotate-half with one sin/cos table per call (the
  angles depend only on position, so a decode step no longer runs `powf` +
  `sin_cos` per head per dim). `rope_in_place` remains the single-head entry
  point and shares the same kernel.
- `attention` — GQA over the f32 or Q8 cache. Short/decode caches run
  sequentially and reuse the toolbox's score scratch (one allocation per
  toolbox, not per head); heads fan out to rayon only at
  `cache_len >= ATTENTION_PARALLEL_MIN_CACHE` (384), where the fork/join pays
  for itself. Q8 keys/values are expanded per head inside the loops.

### 7.4 SIMD kernels — AVX2+FMA detail

`dot_row_bf16_fused` is the hottest per-token path. Two implementations
behind one call site, dispatched by `is_x86_feature_detected!("avx2") &&
is_x86_feature_detected!("fma")`:

- **AVX2+FMA intrinsics** (`#[target_feature(enable = "avx2,fma")]`):
  one 256-bit load = 16 bf16 lanes; each 128-bit half is zero-extended
  (`_mm256_cvtepu16_epi32`) and shifted left 16 (`_mm256_slli_epi32`) — the
  u32 lane becomes `bf16 << 16`, which bit-casts to the f32 value with lanes
  preserved — then two `_mm256_fmadd_ps` per 16-element chunk. Horizontal
  reduction once per row (store + sum).
- **Portable fused loop** (`as_chunks::<8>` row × `as_chunks::<4>` x, four
  accumulators, pure bit arithmetic): on AVX2 hardware LLVM compiles this to
  equivalent vector code (measured parity), so the portable path is the
  correctness reference and the non-AVX2 fallback in one.

Other kernels (`rmsnorm`, `rope_in_place`, `silu_multiply`, `softmax`) are
scalar loops in f32 — they are not bandwidth-bound and do not benefit from
explicit SIMD at current model sizes.

### 7.5 Q8 quantization (the weight-precision operator registry)

Quantization lives in the declarative precision registry
(`src/chat/precision/` — see CODEBASE §3): quantized registrations (`q8` =
row-wise int8, selector `CHEETAH_QUANT_Q8`; `q6` = row-wise int6, selector
`CHEETAH_QUANT_Q6` — the quality tier between q8 and q4, native quantize +
gemv only, its Vulkan arm paused; `q4` = row-wise int4, selector
`CHEETAH_QUANT_Q4`) each declare their operator tables (native gemv for
every format; streaming/resident matmul + upload on Vulkan where the
format's arm is wired — an unwired arm fails loudly, never silently) —
load-time `quantize`, streaming and resident matmul plus resident upload on
Vulkan, and quantize + `gemv_<format>` on the native backend. The C substrate
is format-generic (`g_quant_formats` table in cheetah_vulkan.c): a new
quantization format adds one table row, one `.comp` shader and one
registration file. `CHEETAH_QUANT_Q8=1` (or `CHEETAH_QUANT_Q4=1`) quantizes
every Linear projection to that format's symmetric range at load time. The
quantized buffer layout (shared by every registered operator, the shader, and
the CPU gemv — q4 packs two codes per byte, low nibble = even column):

```
┌─────────────────────────────────────────────────────────┐
│ f32 scale[0] │ f32 scale[1] │ ... │ f32 scale[n-1]      │  ← head (n×4 B)
├─────────────────────────────────────────────────────────┤
│ i8 row 0, col 0..(cols+3)/4*4  (padded to 4-byte)       │  ← packed
│ i8 row 1, ...                                           │
│ ...                                                     │
└─────────────────────────────────────────────────────────┘
```

The shaders (`matmul_q8.comp` / `matmul_q4.comp`) unpack the packed lanes per
u32 word with sign-extending shifts and multiply by the row scale loaded from
the head.
Dedicated pipeline (`ensure_matmul_q8_pipeline`) with its own descriptor
layout and push-constant layout to avoid NULL-layout crashes on first use.
The native CPU gemvs (`kernels::gemv_q8` / `gemv_q4`) run the same math: codes
unpack and multiply their row scale, f32 accumulate — the compute stays in the
quantized domain, never a bulk dequantize into another storage width.

Native path: the decoder quantizes a linear unit at first use
(`QuantState::gemv_linear`) through the registered operator, releases the
unit's source pages (`madvise(DONTNEED)`) since they are never read again,
and computes from the owned quantized buffer from then on — the same
coverage the Vulkan executor's `take_linear` provides (layer linear
projections; `lm_head` keeps its chunked source-precision sweep on both
backends).

Coverage: Linear projections only (norms, biases and the embedding stay in
their original precision). Both the host-streaming and the resident path
consume the same quantized buffer layout.

Memory: ~0.25 bytes of scale overhead per weight on top of the int8 payload —
roughly half the footprint of BF16. The per-row symmetric quantization bounds
the dequantization error to ±scale/2 (±max|w|/254).

### 7.5.1 Q8 KV cache (activation-precision, opt-in)

The native KV cache defaults to symmetric per-head (since v1.3.3; `CHEETAH_KV_Q8=0` restores f32)
int8: each layer stores `codes[position * kv_dim + index]` plus
`scales[position * kv_heads + head]` (`scale = max|v|/127` for that head's
row, zero rows use 1.0). `cache_append` quantizes each row as it is written,
so appending keeps the same throughput profile and `kv_len`/clear/clone
semantics. `attention` computes key scores as int8×f32 dots and the value
mix as weighted int8 accumulations, applying scales per `(position, head)` on
the fly — no dequantized copy of the cache ever exists. AVX2+FMA widening
kernels handle both loops, with portable scalar fallbacks.

Snapshots preserve the storage mode: `KvSnapshot::q8` carries
`QuantizedKvSnapshot { kv_k, kv_v }` (codes + scales per layer) and leaves the
f32 vectors empty, so the engine's prefix cache charges the int8 payload
(plus the scale head) instead of inflating back to f32. Restore converts
across modes when needed (Q8 snapshot → f32 cache dequantizes; f32 snapshot →
Q8 cache re-quantizes). Within one mode, continuation and truncated restore
remain bit-exact; Q8 vs f32 attention/logits differ only by quantization
error (covered by kernel and decoder parity tests).

Cost: int8 × f32 widening is compute-heavier per element than a pure f32 dot,
but the cache is 4× smaller, so long-context decode reads a quarter of the
memory. Memory: 1 byte/element + 4 bytes per `(position, kv_head)`. For
`head_dim = 128` that is ~1.03 bytes/element versus 4 — roughly a 3.9×
reduction.

### 7.6 Vulkan bucketed residency

The Vulkan executor's weights live in two memory pools, mapped to Ant tiers:

| Ant tier | Vulkan memory | Shader access |
|----------|--------------|---------------|
| VRAM/RAM (resident) | DEVICE_LOCAL (real VRAM) | fast GPU-local reads |
| Disk (streaming) | HOST_COHERENT (host RAM) | GPU reads via PCIe each step |

- **Load**: VRAM-tier weights are uploaded once via
  `cheetah_vulkan_weight_upload_bf16` / `_q8` into persistent device-local
  buffers; disk-tier weights stay in the host-coherent streaming path.
- **Per step**: disk-tier weights are staged through the HOST_COHERENT pool
  (a copy into a pool buffer + one dispatch), then the pool space is released.
  Resident weights stay bound in place — no per-step copy.
- **Ant page-in / evict** (`AntTierControl`): moves a unit's buffer between
  the two buckets (upload = allocate device-local + copy; evict = free the
  device allocation; the host copy in `WeightData` is always authoritative).

Measured on GT 730M (983 MB VRAM): tiered plans show real VRAM residency
(7 → 25 MiB), full-resident plans degrade gracefully bucket-by-bucket when
VRAM is insufficient, output unchanged.

The executor requires a HOST_VISIBLE|HOST_COHERENT heap for the streaming
bucket — discrete GPUs whose DEVICE_LOCAL memory is not host-coherent
(most discrete GPUs) keep weights in host RAM, so the GPU runs compute
shaders with PCIe data reads. True VRAM residency requires the device-local
bucket to fit the resident tier's bytes.

### 7.7 Vulkan operator library (shared_ops.comp)

The shared compute shader (`substrate/shaders/shared_ops.comp`) dispatches
ops 0–9 below through a push-constant `op` selector; the catalog has since
grown past it (ops 10–22: activations, elementwise binops, extra norms,
the gated-delta step op 17, reductions op 18, the Q8-KV attention pair
ops 20–21, the sequence-pooling gather op 22) — the catalog's source of
truth is `src/chat/ops.rs` + `src/chat/ops/`:

| op | Function | Notes |
|----|----------|-------|
| 0 | rms_norm | weight_format supports f32/f16/bf16 |
| 1 | elementwise add | |
| 2 | silu_mul | silu(gate) ⊙ up |
| 3 | rotary | rotate-half GQA-aware |
| 4 | attention | causal, softmax fused |
| 5 | gelu_mul (exact) | gelu_erf(gate) ⊙ up |
| 6 | gelu_mul (tanh approx) | |
| 7 | layer_norm | mean-subtract variant |
| **8** | **embedding_gather** | token ids + table → rows, with scale |
| **9** | **bias_add** | broadcast bias over matmul output |

The format encoding for `load_weight` / `load_bias` in shared_ops.comp is
**0 = f32, 2 = f16, 3 = bf16** (the f16 branch uses `unpackHalf2x16`; the
bf16 branch uses bit-shift widening). This encoding differs from the C-side
matmul pipeline's `weight_format` (which uses bit 1 for f16/bf16 selection) —
`WeightData::ffi_parts` normalizes to the shared_ops encoding.

### 7.8 Engine-side runtime accounting (`AntRuntimeState`)

Phase-3 bookkeeping that the generation hooks keep up to date (in `Engine`,
behind a `Mutex`):

- `vram_used_bytes` / `ram_used_bytes` — live occupancy;
- `evicted` — units evicted at runtime (start = load-time evictions);
- `runtime_resident` — disk-tier units paged in by overrides;
- `promotion_queue` — RAM-tier resident units in layer order, next in line
  for VRAM promotion;
- counters (`swaps_in` / `swaps_out` / `swap_skips`).

Every generation: `apply_ant_request_overrides` → `prefetch_ant_units` →
`promote_ant_units` → `enforce_ant_budget`. Each swap routes through
`ant_swap_in_unit`, which **re-checks the budget before executing** (and again
after each eviction), evicts residents only when the preset's `allow_vram_swap`
permits it, and updates the engine accounting plus the real pages via
`AntTierControl` (`page_in_unit` / `evict_unit`).

---

## 7b. The auto-fit derivation (2.1.0) — the machine-aware automatic plan

The absent-preset branch of `resolve_ant_settings` (main.rs) no longer
writes the fixed defaults: `auto_fit_settings(model_bytes, machine_ram)`
(ant.rs, PURE — the machine RAM is a parameter, the platform read is a
thin shell: Linux /proc/meminfo, macOS sysctl hw.memsize) derives:

- **The full-resident posture** when the model fits inside 60% of the
  machine: `vram_pool_bytes = 0` (the engine reads a zero pool as
  enforcement OFF — `ant_apply_budget`/`enforce_ant_budget` skip it) and
  `ram_budget_bytes = model × 1.25`, floored at 256 MiB;
- **The tiered posture** otherwise: `ram_budget_bytes = machine/2 −
  model/4`, clamped to [256 MiB, 8 GiB]; `vram_pool_bytes` keeps the
  default (the discrete ladder's VRAM tier stays available when a GPU is
  present).

The output keeps the existing schema (the values change, never the
format); the hand-tuned presets are never touched; the reads failing
degrade to the defaults (the derivation never guesses). Four branch
tests cover the arithmetic without a real machine.

**The Metal residency (2.1.0)**: on macOS the Metal executor uploads the
weights through `mt_alloc_vram` (the retained shared-mode MTLBuffers —
the same physical pages serve the GPU and the host on the unified
memory) and writes them through `mt_vram_write` (the contents bridge —
the object pointer itself is the ObjC header, never a destination). The
Ant plan labels the units `full-vram` on the Metal path; the tier-split
and the page-in/evict wiring for Metal ride the later segments.

## 8. C layer (`cheetah_memory.c`)

The C manager predates the native backend and today fills two roles:

1. **Manifest/units parsing** (`cheetah_ant_load_model`,
   `load_units_from_json`) and metadata queries (`unit_tier`, `unit_list`).
2. **Bookkeeping target** for the engine hooks: `page_in` / `evict_unit` /
   `unit_pin` flip tier integers (the native backend performs the real page
   operations through `AntTierControl`).

It also owns the prepared-directory check (`model_is_initialized` —
`.cheetah/weights` presence) and the not-initialized warning. Known semantic
quirks: `unit_pin(true)` sets tier RAM (not VRAM), and the unit index append
must copy `tier`/`source_offset` (fixed in ant patch-2 — the index previously
contained uninitialized tiers from realloc memory).

The Vulkan substrate (`cheetah_vulkan.c`) is a separate C component (device
init, VRAM allocator, matmul/rope/attention shaders) consumed by the
independent Vulkan executor — see [REGISTRY.md](REGISTRY.md) §4.4 for the
feature build. `cheetah_vulkan.c` logs the selected device at startup
(`cheetah-vulkan: device '...' (API ..., discrete=N)`); the executor requires
a HOST_VISIBLE|HOST_COHERENT heap, so weights stay in host RAM and the GPU
runs compute shaders only (measured: GT 730M 0.3 tok/s vs 8 tok/s native CPU
— see §10).

---

## 9. Testing infrastructure

- **The HF-reference parity gates** (`*_hf_parity` modules): every decoder
  family's forward is verified against committed PyTorch reference logits
  (tiny seed-42 checkpoints, all-position logits, ~2.4e-7 measured vs the
  1e-4 assert) — see [PARITY.md](PARITY.md). This is the harness every new
  registration inherits; the fixture generators live in `scripts/parity/`.
- **The decoder.rs forward suites**: gemma/phi full-forward reference math,
  residency-parity cycles (dense + MoE), sliding-window masking, router
  mixing, and the bit-exact chunked-prefill / speculative-verify contracts.
- **The cross-backend precision test** (weights.rs): any newly registered
  precision format is automatically covered by
  `quantized_formats_match_across_backends`.
- **Chat template / stop-marker tests** (`src/chat/registry.rs`,
  `src/chat/mod.rs` tests): instruction prompts for llama / mistral / qwen
  render correctly, stop markers resolve per architecture, and unsupported
  architectures surface clear resolution errors.
- **Backend capability tests** (`src/chat/registry.rs` tests): the
  native/vulkan backend tables, backend lookup, and the no-native guidance
  error.
- **Kernel isolation tests** (`native/ops.rs`): `dot_row_bf16_fused` vs
  dequant+dot on exact bf16 integers (8 and 896 lanes — the full-width test
  exercises AVX2 tail handling). These caught the acc[1]/acc[3] word-mapping
  bug immediately.
- The lifecycle test (`ant_lifecycle_against_real_prepared_model`) skips
  itself when the local prepared model is absent.

Lessons worth keeping:

1. **Bit-math paths need isolation tests** — the AVX2/fused acc mapping bug
   was invisible in end-to-end numbers until the exact-integer test.
2. **Never measure performance from a stale binary** — two measurement rounds
   ran against failed builds; always confirm zero compile errors first.
3. **A reference computation is the oracle** — the sin/cos swap bug was caught
   by the kernel reference tests, not by review.

---

## 10. Performance history (qwen-0.5b, CPU, 16M/32M tiered unless noted)

| Iteration | tok/s | Change |
|-----------|-------|--------|
| Original-backend baseline (F32 materialized) | 3.5–4.0 | retired CPU path; 2.5 GB RSS |
| Native, scalar `from_le_bytes` gemv | 0.40 | first correct version |
| + dequant scratch + 4-acc f32 dot | 1.46 | bulk dequant, vectorizable |
| + 8-lane accumulator (`as_chunks::<8>`) | 2.9 | fixed-width inner loop vectorizes |
| + fused bf16 (bit widening in accumulator) | 3.7 | parity with the retired path |
| + AVX2 explicit intrinsics | 3.0–3.7 | parity (LLVM already auto-vectorized the portable path) |
| Machine idle, latest build | **7.9–8.4** | same binary, unloaded host |
| Vulkan GT 730M, BF16 streaming | 0.3 | old per-step weight copy design |
| Vulkan GT 730M, BF16 bucketed residency | 0.47 | resident matmul skips weight copy |
| Vulkan GT 730M, Q8 bucketed residency | ~0.5 (est.) | halved weight footprint; Kepler shader-limited |

Memory is an idle baseline that inference climbs away from slowly — not a
single steady number (serve, qwen-0.5b-prepared, ~1.4k-token prompt, v1.2.0):

| Plan | idle RSS | warmup transient (HWM) | inference peak (HWM) | after request |
|------|----------|------------------------|----------------------|---------------|
| 16M/32M tiered (rest disk) | **123 MB** | 152 MB (per-layer drop releases it before the listener binds) | **~255 MB** | ~210 MB |
| RAM-tier plan: 16M VRAM / 512M RAM (rest disk) | **~603 MB** | ~630 MB | **~735 MB** | ~689 MB |
| **default** — full-resident, 8G/16G budgets (measured via a model preset and with no preset file — identical; Ant is enabled by default) | **~1.0 GB** | ≈ idle | **~1.12 GB** | ~1.10 GB |

Idle RSS ≈ resident plan bytes (VRAM + RAM tiers; disk tier ≈ 0 until touched)
+ ~70 MB runtime. The growth over idle is the KV cache (~35 MB at this length)
plus the KV prefix-cache snapshot (≤ ~25 MB), chunked-prefill working buffers
and allocator retention. With the default Q8 KV cache the live KV cache and prefix
snapshot shrink roughly 4×; the rest of the profile is unchanged. vs the retired baseline
2,497/3,704 MB (F32 materialized).

Startup timeline (0.2 s sampling, full-resident): spawn ~24 MB → load window
~50–62 MB (weights mmap'd untouched — the transient "cold" shape one can
catch with a monitor before warmup finishes) → warmup faults everything in →
idle baseline, flat for 200 s idle with no memory pressure. Clean file pages
are kernel-reclaimable under pressure and re-fault from the page cache, so a
pressured host can see the idle baseline decay and then climb again during
inference. The warmup raises the full-resident idle baseline from the
~50–62 MB load shape to the resident size (TTFT-vs-idle-RAM trade); tiered
plans keep their small idle either way.

Ant tiering overhead vs full-resident: ~10 % (page-cache re-faults; per-layer
`DONTNEED` keeps transients to one layer plus the chunked lm_head sweep).

**Post-1.5 status (2026-12):** the tables above are the 1.2→1.5 history
(and the cross-engine comparison lives in [BENCHMARKS.md](BENCHMARKS.md)).
The 1.6 performance line has since moved the attention path (the
group-blocked kernel: 1.37–1.53× prefill; W1, the Q8-KV device storage +
W2a, the dot collapse: prefill 2.01×, decode 5.4× measured on the
floor-bound dGPU, the collapsed dot's kernel-level measurement ~129×) and
the F16 batched prefill (1.75×). An end-to-end rerun against llama.cpp on
these kernels has not been taken yet.

Vulkan executor devices (HOST_COHERENT design — weights in host RAM, shaders
on GPU): GT 730M 0.3 tok/s, Lavapipe and Haswell iGPU verified functionally.

---

## 11. Adding a new family — checklist

> **Scope:** decoder-only, text-only families. The forward contract (one
> causal autoregressive stack over `&[u32]` text tokens) and the KV-cache
> design assume it; encoder or encoder–decoder architectures and multimodal
> inputs are out of scope by design.

1. **Add the registration file** `src/chat/registrations/<family>.rs`
   (build.rs picks it up and regenerates the registry; see
   [REGISTRY.md](REGISTRY.md) §2). It carries the declarative capability
   (architectures / template / stops / backends) + family constants and
   profiles — `(hidden, vocab, q, kv, head_dim)` for every published size;
   hidden alone is ambiguous within a family.
2. **Implement the family's `ModelForward` in that same file**: the layer
   stacking composes the `OpsToolbox` ops (`linear`, `rmsnorm` /
   `rmsnorm_offset` / `layernorm`, `qk_norm`, `add_bias`, `rope_heads`,
   `cache_append`, `attention`, `lm_head_into`, `drop_disk_units_of_layer`)
   in the architecture's order. Reuse the existing ops — anything genuinely
   new as a *math operator* goes into `native/ops.rs` family-free; anything
   structural (residual topology, projection naming, activation) stays in
   the registration file. Sliding-window attention and the MoE
   router/experts block are shared ops already — a sparse family only needs
   the config fields (`use_sliding_window` / `sliding_window`,
   `num_local_experts`, `num_experts_per_tok`) to resolve.
3. **Extend `DecoderConfig::resolve`** (native/decoder.rs) if the family
   carries new config fields, and declare the delta tags in `DenseFeatures`
   when the resolution probes need them (fused projection naming, partial
   rotary).
4. **Add the forward tests** for the family's structural deltas (reference
   math + residency parity, same pattern as the gemma / phi suites).
5. **Run the comparison** — native forward output must match the reference
   before the family is announced.
6. Update the backend capability tests and this document.

---

## 12. Known limitations

- Rope scaling: linear and llama3 (NTK-by-parts) are implemented on BOTH
  backends (v1.3.4, the shared `scaled_freqs` table); any other scaling
  type fails loudly at config resolution.
- Untied `lm_head` is supported; tied/untied is driven by
  `tie_word_embeddings`.
- Vulkan inference of real Qwen2-0.5B weights fails at the first matmul
  (`expected A/B lengths 29568/802816, received 29568/896`) — an executor
  B-length derivation bug on that model's tied-embedding config, present
  since before RC4 and unrelated to the registration layer. Synthetic-model
  Vulkan runs and the native backend are unaffected. (Recorded before the
  1.3.4 executor rewrite — re-verify on the current per-family executors
  before relying on either direction.)
- Chunked prefill (batched-GEMM passes over prompt-token chunks,
  `CHEETAH_PREFILL_CHUNK`) is implemented for every family — each dense
  registration file carries its own `forward_chunked` path, and mixtral's
  chunks the sparse block per picked expert (one batched gate/up/down GEMM
  triple per expert bucket, rows accumulated in score order so the result is
  bit-exact against the per-position path). The qwen3moe MoE prefill falls
  back to per-position (correct-first; the batched MoE prefill is a 2.0
  optimization).
- Sliding-window attention resolves per layer: `sliding_window_pattern`
  (every Nth layer full attention) and explicit `layer_types` lists are
  supported on both backends.
- MoE routing-aware offload (per-expert residency) is implemented as of RC2-B:
  both backends now track per-(layer, expert) residency from the router's
  expert selections. The native runner pages in freshly selected experts and
  evicts experts the selection moved away from during a generation; the
  Vulkan executor performs the same transitions against its resident bucket
  (GPU DEVICE_LOCAL upload / release) inside the MoE forward. The C-side
  `eviction_policy` (`lru|clock|clock2`) is metadata only; the native backend's
  effective policy is tier-driven. RC2-A (MoE expert-parameter generality:
  expert naming and routing driven by configuration instead of Mixtral-only
  hardcoding) preceded it in the same RC2 sparse-architecture (MoE) milestone.
- Sparse attention window defaults differ by backend when the config omits
  `sliding_window`: Vulkan falls back to `max_position_embeddings`, the native
  runner resolves `0` (full attention). `use_sliding_window: false` resolves
  to full attention on both backends.
- Q8 quantization changes the numerics (per-row int8 bounds the error to
  ±max|w|/254 per weight). Outputs differ from BF16/F32 runs.
- The default Q8 KV cache is lossy: K/V rows round to ±max|v|/254 per
  head, so attention scores and logits differ slightly from the f32 cache.
  Continuation and snapshot/restore stay bit-exact within Q8 mode.
- Vulkan resident bucket (DEVICE_LOCAL) requires the VRAM-tier bytes to fit
  in the device's memory heap. Oversized uploads fall back to the
  host-coherent streaming path per weight.

---

## 13. Measurement history — why the native backend exists

The first phase ran tiers on the original CPU backend. Measured (2026-11-13,
qwen-0.5b, serve RSS): Ant off, the 16M/32M preset, and forced near-full
budgets all produced identical RSS (~2,565 MB), and all-disk budgets failed
with `cannot find tensor`. Three structural causes, all rooted in the original backend's
owned-tensor design:

1. **Sliver effect**: tiny units from every layer fit into budget slivers, so
   every shard keeps a resident unit and file-level exclusion never fires.
2. **The builder materializes every tensor**: construction requests each
   tensor by name from all mapped shards; excluding a required shard breaks
   the build.
3. **DType::F32 conversion dominates**: BF16 (~988 MB) shards upconvert to
   ~2 GB regardless of tiering.

A custom `SimpleBackend` could not fix this (the original backend's tensors always own their
bytes; `from_raw_buffer` copies). The native backend keeps weights mmap-backed
instead — that is the entire reason it exists.
