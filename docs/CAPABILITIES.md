# Capability features — the extension architecture

Status: the `image` capability shipped in v1.5; the audio/video domains
and image v2 are the 2.0 capability lanes (see the Part P2 FINAL ruling
in the plan notes and issue #10).
This document is the contract for how Cheetah gains capabilities (vision,
audio, video, …) without ever reworking the main logic.

## 1. The principle

A **capability feature** is a cargo feature that carries ONE capability
domain's full coverage behind a single flag: operators, registration,
serving surface, preprocessing, and tests. Three rules make it an
extension architecture rather than a collection of flags:

1. **Per-domain.** Image, audio, video are SEPARATE features
   (`--features image`, later `--features audio`, `--features video`) —
   not kinds inside one umbrella flag. Domains never couple to each
   other; the main logic knows none of them by name.
2. **Versioned scope.** A domain's feature carries a version that defines
   its scope — which capabilities of the domain, which operators, which
   models. `image` v1 (v1.5) covers one model (LLaVA-OneVision-0.5B) and
   the minimal operator set; v2+ expands the scope additively (more
   vision capabilities, more operators, more model families) inside an
   unchanged feature boundary.
3. **Full coverage, main logic untouched.** Default builds stay
   text-only in behavior AND dependency graph (capability crates pull in
   only under the feature). Capability code activates only when the
   feature is compiled AND the loaded model declares the domain; requests
   beyond the declaration get clean errors, never silent fallback.
   Corollary (the modality belongs to the MODEL, the feature to the
   ENGINE): a declared model without the feature still loads as its TEXT
   self — the vision weights ride the store unmapped-cost-free and image
   requests get the clean not-compiled-in error. The feature enables
   exercising what the model already carries; it does not gate whether
   the model can load.

`vulkan` is a *backend* feature (where the math runs); capability features
are *what the math is for*. The two compose orthogonally: `--features
vulkan,multimodal` runs the vision tower on the GPU.

## 2. The declaration model

- The registry's `ModelRegistration` gains an optional modality
  declaration referencing the domain feature. Text-only remains the
  default posture; a model that needs vision declares it.
- The engine routes on the declaration: content parts matching a declared
  domain are processed by that domain's pipeline; everything else gets a
  clean, specific error ("capability not compiled in" vs "capability not
  declared by this model" vs "kind not yet supported by this version").
- Preprocessing is declaration-driven data (resize/normalize parameters
  live in the registration), while preprocessing CODE is platform
  (engine-side, family-free).

## 3. The growth model — two additive acts

| Growth | Act | Main-logic change |
|--------|-----|-------------------|
| In-domain (image v1 → v2) | expand the version's scope: more vision capabilities, operators, model families | none — the feature boundary never changes |
| New domain (image → audio) | one new feature, same shape as `image` | none — domains are self-contained and zero-coupled |

Both are the same act as the registry's additive-model expansion: data
plus one self-contained module.

## 4. The `image` feature (v1.5)

First model: **LLaVA-OneVision-0.5B** (Qwen2-0.5B decoder backbone + SigLIP
vision tower). What the feature gates:

- the **vision tower** module (SigLIP: patch embedding expressed through
  existing matmul primitives host-side, transformer blocks over the
  existing operator surface);
- the **one new dual-backend operator**: non-causal dense attention
  (additive catalog — operators are still added, never mutated);
- the **LLaVA registration** declaring vision, splicing tower features
  into the EXISTING Qwen2 decoders (native + Vulkan — decoders are
  reused, not forked);
- **serving**: `/v1/chat/completions` accepts image content parts when
  the feature is compiled and the model declares vision;
- the **image preprocessor** (decode/resize/normalize) engine-side,
  parameters from the declaration;
- **all vision tests**, feature-gated so the default suites are
  byte-identical in count.

Bring-up order: declaration + serve gating → non-causal attention op →
native vision tower + HF embeds parity → splice + decoder parity → API
end-to-end → Vulkan vision tower.

**The component library and the declarative assembly.** The feature's
payload is a library of vision components — tower implementations
(SigLIP first), the connectors (the embedding-stream scatter), the
projector shapes, and the catalog operators they need (`attn.dense`) —
plus the engine surface that exercises them (preprocessing, image
content parts). A multimodal model's registration file DECLARES its
assembly from that library: which tower with which parameters, which
connector, which projector shape, which backbone — the engine assembles
the runtime from shared components, and same-shape models register as
pure data. The capability enables exercising vision; it can also stay
disabled, in which case a declared model loads as its text self (§1's
corollary — the vision weights ride the store unmapped-cost-free). The
assembly is EXTRACTED: the generic runtime (`image/runtime.rs`,
`MultimodalRuntime<B>` over the `EmbeddingSpliceBackbone` trait — the
splice contract the bit-exact test pins) assembles any declared model
from the components; a registration shrinks to the declaration, the
family, and a loader that names the components. Towers stay code — architecture differences are
real implementation differences the declaration selects, not generates.

## 5. The `speculative` capability (v2.0 beta)

Speculative decoding (draft verification) is gated as a **beta capability**
under the `speculative` cargo feature. The flag covers the entire speculative
domain: the L6 sibling-draft model path (`--draft`) and the trained draft
head path (`CHEETAH_DRAFT_HEAD` / `--draft-head`).

**The beta contract**:
- Default builds carry **neither** speculative path. The `--draft` and
  `CHEETAH_DRAFT_HEAD` flags error cleanly with "the speculative
  capability (beta) is not compiled in" rather than silently falling back
  to the plain single-token loop.
- The LOSSLESS contract is structural: the verify alone decides what ships,
  so a garbage head degrades to the plain loop's output — never corrupts it.
- The feature composes orthogonally with `vulkan` and the quantization
  tiers: `--features vulkan,speculative` runs the draft verify on the GPU;
  `--features avx2,speculative` builds with the AVX2 kernels.

**What the feature gates** (`--features speculative`):
- The `src/chat/draft_head.rs` module (the trained head's executor, the
  forward_verify_with_hidden primitive, the embedding_row and lm_head_score
  accessors);
- The `generate_speculative` and `generate_speculative_head` decode loops;
- The speculative_tests module (the lossless contract test);
- The `load_draft` and `load_draft_head` attach methods (default-build
  stubs return the clean "not compiled in" error).

**Why beta**: the draft head's quality depends on a trained checkpoint matching
the target's geometry (verified at load). The harness ships in
`scripts/train_draft_head.py`; trained checkpoints live in the
[cheetah-heads](https://github.com/DA3M0/cheetah-heads) release. The beta
posture signals that the training pipeline and the acceptance-rate
guarantees are still stabilizing; the LOSSLESS contract itself is already
proven and bit-exact.

## 6. The `ant-uma` capability (2.1.0 beta)

Ant-UMA is the **memory capability** — the third capability class alongside
the backend features (where the math runs: `vulkan`, `metal`) and the
modality features (what the math is for: `image`, `speculative`). Where
the bytes LIVE is its own domain: the Ant affinity model declares memory
topologies, and `ant-uma` is the feature that gives the non-discrete
topologies an executor.

**The contract** (`--features ant-uma`):
- The schema v2 Ant settings declare `"topology": "unified"`; the unified
  ladder executes on the NATIVE backend — on a unified-memory Mac the
  host RAM IS the GPU-accessible pool, so the store's Resident tier maps
  the unified affinity directly (the tier priority treats unified ≡ ram
  in the engine's eviction ordering).
- `MemoryTopology::executable()` derives from the feature (`cfg!`), and
  `refusal()` derives from `executable()` — the two can never disagree
  (a test pins both directions). A declared-but-unexecutable topology
  refuses LOUDLY with the capability named: "the Ant-UMA capability is
  not compiled in (--features ant-uma)" — the schema v2 convention.
- The pressure hook rides the substrate: `os_proc_available_memory`
  (via the .mm base) is the macOS source for the Ant-UMA budget's
  pressure-response legs.
- Default builds keep the discrete ladder (`discrete_gpu`) and refuse
  `unified` with the same clean error — declaring the topology without
  the feature never silently falls back.

**Why beta**: the unified-memory fleet validation is CI-young (the
macos-15-arm64 lane), the Disk tier of the unified ladder rides a later
2.1.0 segment, and the pressure-response behavior on real 8-32 GB
unified machines is still being characterized. The topology gate
itself is proven — the refusal path is tested on every build.

## 7. Future domains — the same shape

`audio` and `video` follow identically: one feature per domain, a
versioned scope starting minimal (one model, minimal operators), expanding
additively. Nothing in the engine, the registry, or the serving surface
predetermines their internals — the domain's tower module and declaration
parameters carry the difference.

Backends join through the same additive act: `vulkan` proved the shape.
The `npu` backend is DELAYED INDEFINITELY (2026-12-26, per directive):
it is the only backend no CI lane can ever reach, the vendor SDKs
fragment it into n ports (OpenVINO / QNN / CoreML / RKNN — one graph
format and op set per vendor), and the static-shape deployment graphs
the toolchains bake fight cheetah's dynamic execution (the speculative
verify, the prefix cache, the Ant paging). The Ant affinity model keeps
the NPU topology reserved at zero cost (the unified topology EXECUTES
under `ant-uma`, §6) — the re-entry condition is a real device in the
test fleet AND an SDK whose op coverage fits dynamic execution.

## 8. The v1.5 roadmap — executed as planned (shipped 2026-12-19)

The L0-L5 phases below all shipped in the v1.5 series (the benchmark
baseline lives in [BENCHMARKS.md](BENCHMARKS.md), the image capability
above, the Hub-direct init + the embedding family + the Q8-KV default
in the CHANGELOG):

| Phase | Content |
|-------|---------|
| L0 | llama.cpp benchmark baseline (docs/BENCHMARKS.md) — the gate |
| L2 | `image` capability feature (above) |
| L3 | model expansion: `cheetah init <hf-repo>` (Hub-direct) + the embedding family (decoder + mean pooling) |
| L4 | memory/perf line (the Q8-KV default landed; the streaming quantization, the chunked pool, the prefix-cache and the fusion ride 1.6/2.0) |
| L5 | verification + v1.5.0 |

## 9. Policy

Cheetah is decoder-only by design. **Text-only is the default posture;
image-text is an optional declared capability** (the `image` feature,
v1.5), with audio/video as future declared domains. Speculative decoding
is an optional optimization capability (the `speculative` feature, v2.0
beta — see §5). The memory topology is an optional declared capability
(the `ant-uma` feature, 2.1.0 beta — see §6): the discrete ladder is the
default posture, the unified ladder declares itself. Encoder and
encoder-decoder architectures (BERT/T5-style) remain out of scope.
