# The HF-reference parity harness

The cross-implementation fidelity contract: cheetah's forwards are
verified against **PyTorch reference logits** on tiny random-weight
checkpoints, per architecture, at the highest available precision. This
is the P3.3 "test-infrastructure precedes the tested" rule in its
landed form — the harness exists before every registration that relies
on it.

## The components

| Piece | Role |
|-------|------|
| `scripts/parity/hf_reference_fixture.py` | The generator: builds a TINY random-weight checkpoint per architecture (fixed seed 42, torch fp32, eager attention), saves it in the cheetah-preparable layout, and dumps the **all-position** reference logits (raw f32 LE, `[rows, vocab]`). |
| `parity/fixtures/<arch>/` | The committed fixtures: `config.json` + `model.safetensors` + `reference.logits` + `reference.meta.json` — kilobytes, versioned with the code. |
| The Rust parity tests (`*_hf_parity` modules) | Load the committed fixture through the **real native loader** (init → prepare → OpsToolbox), forward the same token stream, and chase the reference within the asserted tolerance — **no python needed** in any test lane. |

## Usage

```sh
# Regenerate one architecture's fixture (torch + transformers required;
# transformers ≥ 5 with the Qwen3-MoE classes for the moe target)
python scripts/parity/hf_reference_fixture.py mistral
# → parity/fixtures/mistral/{config,model.safetensors,reference.logits,...}
```

The generator is deterministic (seed 42): re-running reproduces the
weights and the reference bit-for-bit, so a committed fixture is stable
across machines.

## The fixture → gate map

| Fixture | Gate (`*_hf_parity`) | What it guards |
|---------|----------------------|----------------|
| `mistral` | `mistral_hf_parity` | the base gate; `sliding_window=8` cuts the 12-token stream so the windowed path is under parity, not bypassed |
| `mistral1` | `mistral1_hf_parity` | the second mistral config shape (nested `rope_parameters`) |
| `mistral_nemo` | `mistral_nemo_hf_parity` | the Nemo variant: explicit head_dim, wide sliding window, 1M theta through the nested field |
| `qwen2` | `qwen2_hf_parity` | the qwen2 family chain — caught the transformers-≥5 nested-`rope_theta` parsing bug |
| `qwen3moe` | `qwen3moe_hf_parity` | the MoE path: router softmax → top-k → the route-weighted expert mix |
| `phi4` | `phi4_hf_parity` (ignored) | documents the phi-3/phi-4 executor gap until the topology-true executor lands |

All gates assert 1e-4; the measured reality is ~2.4e-7 (the fp32 floor).
A new registration inherits the recipe: extend the generator's config map →
generate → wire the test → converge (see [MODEL_REGISTRATION.md]
(MODEL_REGISTRATION.md)).

## The precision contract

- The parity tests call `OpsToolbox::force_kv_f32()` (test-gated): the
  HF reference runs the fp32 KV cache, so the contract is
  cross-implementation fidelity at the **highest** precision. The KV Q8
  quantization (the default) carries its own ~0.4%-of-row-max error —
  by design, with its own envelope sample (`mistral1_hf_parity`, the
  5e-3 assert).
- The asserted tolerance is **1e-4**; the measured reality is
  **~2.4e-7** (≈ 2 ulps of fp32 — the theoretical floor for two
  independent implementations).
- The known by-design deviations and their envelopes live here, not in
  silent tolerance creep: a tolerance change without a written reason
  is a bug.

## What the harness has caught

1. **The KV Q8 quantization error** (by design): the first parity run's
   1.8e-3 deviation bisected to the KV cache's default Q8 mode — the
   half-step error ≈ 0.4% of the row max, confirmed by the 1-layer
   fixture on the default mode vs the f32-KV collapse to 1e-7.
2. **The transformers ≥ 5 `rope_theta` nesting** (a real bug, fixed):
   transformers ≥ 5 nests the rope settings under
   `rope_parameters.rope_theta` (the flat field disappears). Cheetah's
   config parsers missed the nested field and fell back to the family
   constants — the mistral family's 10k default coinciding with the
   transformers-4-era exports masked the bug for mistral entirely, while
   the qwen2 family's 1M default exposed it (row 0 exact — rope at
   position 0 is identity — row 1+ deviating, the rope fingerprint).
   Fixed in both config parsers (the native resolution + the vulkan
   transformer config); every model exported by transformers ≥ 5 would
   have silently run the wrong rope.

## The Metal device parity (2.1.0 — the second parity lane)

The HF-reference harness compares against PYTHON-computed references and
runs everywhere. The Metal lane is the complementary half: **the device
kernels vs the portable Rust references, executed on real Apple
silicon** (the CI `macos-metal-skeleton` leg). The MSL libraries compile
at runtime (`mt_load_library`) — a shader bug surfaces as a load or
parity failure, never a silent fallback.

| Layer | Tests | The reference |
|-------|-------|---------------|
| matmul + gemv (f32/bf16/q8/q4/q6) | `metal_matmul_*` / `metal_gemv_*` | the CPU dot/matmul on the same decoded values |
| the shared-ops catalog (0-18 + 22, incl. the device-KV attention family) | `metal_shared_*` | the same `native_op_for` operators and tolerances the Vulkan parity uses |
| the custom-shader lane (mish) | `custom.rs` + the end-to-end dispatch test | the native `act.mish` reference |
| the executor (segment 5) | the Metal decode logits vs the native executor | the committed fixture forward |

Every test serializes on `METAL_LOCK` (the device is a process global —
parallel init/shutdown would race). The lane is non-gating while the
segment proves itself; the promotion follows the vulkan precedent.

## Extending the harness

Every new registration (and every new architecture) ships its parity
fixture the same way: add the arch to the generator's config map,
generate, wire the test (the mistral/qwen2 modules are the templates),
assert 1e-4. The fixture generator runs on the dev machine; the
committed artifacts keep every CI lane python-free.
