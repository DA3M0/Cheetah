# Changelog

The user-facing version history. The per-release pages live on the GitHub
releases.

## Unreleased — 2.1.4

- **The audio domain's first code** (the `audio` feature flag, the
  conv/DDPM executor, the serve audio endpoint — the code plan and the
  model table are in MODEL_REGISTRATION.md §"The audio domain").

## v2.1.3 — gemma4, the Muse Glimmer line and the dual-primary lanes (2027-01-02)

- **The qwen3_5_moe registration** (Qwen3.6-35B-A3B and its riders): the
  hybrid KDA/full executor branches into the MoE feed-forward block —
  the softmax top-8 router with renormalized scores, the FUSED per-expert
  `gate_up_proj` rows (addressed through the new row-ranged
  `OpsToolbox::linear_expert_row` — per-expert lazy quantization,
  sibling-safe page release), and the gated shared expert. Tier-3
  validated (the tiny-fixture machinery run; the conventions locked from
  the HF modeling source).
- **The MTP auto-wiring (the speculative capability)**: the checkpoint's
  own `mtp.*` units as the drafter — the `MtpDraftExecutor` loads from the
  target's prepared store (zero extra artifacts), the per-round draft KV
  restarts every round (no cross-round rollback), and the engine
  AUTO-ATTACHES at load (zero config; the explicit trained head wins;
  `CHEETAH_NO_MTP=1` opts out). The `HeadDrafter` trait unifies the
  trained MLP head (2.0) and the MTP block (2.1.2) under one speculative
  loop. **The lossless contract, real model**: the MTP-drafted output ==
  the plain loop's output, token for token (the qwen3.5-2B prepared dir).
- **The minicpmo registration** (the MiniCPM-o 5.5 omni wrapper — the
  sweep's T0 rider over the `qwen3_5_moe_text` core): the `llm.model`
  wrapper prefix, untied embeddings, the 248168 vocab cut; the
  audio/TTS towers ride the audio domain. Tier 2 validation (a local
  checkpoint pending).
- qwen3_5's speculative trait surfaces (`forward_last_hidden`,
  `lm_head_score`, `embedding_row`, `forward_verify_with_hidden` —
  run_forward splits into the layer stack + the norm/lm-head tail).
- The hybrid families' linear-attention dims resolve from the config
  (`DecoderConfig`'s `linear_*` fields — no executor hardcoding).

## v2.1.1 — the hybrid linear-attention family, gemma3 and the rope resolver (2027-01-02)

- **The gemma3 registration (native + vulkan)**: the gemma2/3 block topology
  over the gemma offset-norm machinery — the sandwich residual flow
  (norm-before-add on both blocks + the `pre/post_feedforward_layernorm`
  pair), per-head q/k norms (the offset flavor), the 6:1 sliding pattern,
  and the local/global rope split (`rope_local_base_freq`). The
  `DecoderConfig` grows `sliding_rope_theta` + `rope_params_for_layer` (the
  per-layer-kind rope) and `DenseFeatures` grows `qk_norm` +
  `sandwich_norms`; the wrapper prefix (`language_model.model`) rides the
  config. Compile-level validation (no local checkpoint yet).
- **The qwen3_5 registration (the hybrid linear-attention family, native)**:
  the 3:1 KDA/full hybrid executor — causal conv1d → SiLU → the gated delta
  rule (the recurrence exactly as HF's, with the dt_bias on the decay branch
  only), gated RMSNorm output; the full layers run gated GQA (per-head
  [value|gate] q split, the sigmoid gate on the attention output), q/k
  offset norms, and the partial half-split rope (the text mrope reduction).
  **Real-model validated** against the 2B checkpoint: the per-layer hidden
  norms track the HF run within ~1% across all 24 layers and the
  full-vocabulary argmax matches (the bf16-reference drift makes per-logit
  bounds meaningless — the acceptance is argmax + the top-5 set). The
  groundwork operators (`causal_conv1d_step`, `gated_delta_step`,
  `rmsnorm_gated`, the conv1d/gated-delta shaders) wire through here; the
  metal/vulkan executor rows land with the catalog-dispatch port.
- **The rope resolver workstream (one pass, five families)**: `RopeScaling`
  grows **YaRN** (the correction-band recipe + the attention `mscale`
  folded into the query, keeping every backend's `1/√dim` attention exact)
  and **LongRope** (the phi per-dimension divisor tables, resolved long/short
  at load); `partial_rotary_factor` resolves from `rope_parameters` too.
  Feeds gpt-oss, Aion, phimoe/phi-4-mini, DeepSeek, and the per-layer-type
  dual-rope families.
- **The MinGW lane**: the CI `windows-gnu` leg (the substrate + the crate
  compile and test under `x86_64-pc-windows-gnu` with the runner's pinned
  mingw64) and the install.ps1 GNU branch — a `gcc.exe` on PATH with no MSVC
  reroutes the installer to the GNU triple (the build pins `--target`); the
  no-toolchain guidance names the checksummed pinned MinGW package.
- The mistral/qwen test-module imports fixed (the pre-existing
  `--features vulkan` test-compile breakage from the qwen family merge).

## v2.1.0 — the Metal backend, the Ant-UMA capability and the auto-fit (2027-01-01)

- **The Metal backend ships (beta, the `metal` capability — macOS)**: the
  full compute stack in three layers — the ObjC++ substrate
  (cheetah_metal.mm: the device lifecycle, the runtime-compiled MSL
  libraries, the dispatch entries with the length-based source contract and
  the hang-detection diagnostics), the op catalog (the shared-ops kernel
  covering the catalog 0-22 including the device-KV GQA attention, the
  quantized matmul/gemv families across q8/q4/q6, the custom-shader lane
  with mish as the precedent), and the family executors (qwen/qwen3 and
  mistral wired through `CHEETAH_DEVICE=metal`; the engine's load path
  routes the metal selection through the per-family gate and the
  capability-named refusals). The embedding gather and the lm head stay
  host-side (the memory-bound one-row reads the GPU gains nothing from);
  the weights upload resident once (mt_alloc_vram + the contents-bridge
  write) and bind in place per dispatch. The Rust module mirrors the
  vulkan tree (metal/{mod,ffi,dispatch,resident}). The correctness
  validation on the GitHub-hosted runners covers the compile/load layers;
  the kernel-execution validation requires real Apple hardware (the
  hosted VMs' paravirtual GPU hangs compute — documented; the
  self-hosted Mac runner is the 2.1.x validation path).
- **The Ant-UMA capability (beta, the `ant-uma` feature)**: the memory
  topology as a declared capability — the unified ladder executes on the
  native backend (the host RAM IS the GPU-accessible pool), the
  executable()/refusal() pairing tested both directions, the pressure
  hook via the substrate. The charter: docs/CAPABILITIES.md §6.
- **The auto-fit init derivation**: `cheetah init`'s automatic Ant plan
  derives from the actual machine and the model's footprint instead of
  the fixed defaults — the full-resident posture when the model fits
  inside 60% of the machine (the zero pool = enforcement off), the tiered
  budgets otherwise (the clamped derivation), the pure-function core
  tested without a machine. The hand-tuned presets are never touched.
- **The stable-only ARM ladder**: the aarch64 extension tiers compile
  with plain stable rustc — neon/fp16/bf16 shipped and CI-proven on real
  ARM; the nightly-gated dotprod/i8mm tiers removed (they return when
  Rust stabilizes the gates); the installer's tier detection and the CI
  lanes aligned. The aarch64 portable lane green end to end.
- **The Windows installer (install.ps1)**: the install.sh contract
  mirrored for the MSVC world — the releases-driven version resolution,
  the toolchain provisioning from the channel manifest, the
  pwsh-Intrinsics tier probe, the MSVC gate via vswhere + the winget
  guidance, the %LOCALAPPDATA% install. CI-gated: the windows-installer
  lane ran the in-checkout flow end to end.
- **The macos-e2e lane**: the real-model inference diagnostic — the hub
  download → the Ant auto-fit prepare → `CHEETAH_DEVICE=metal` serve →
  the OpenAI-compatible completion. The lane caught the integration gaps
  the unit suite structurally cannot see (the engine's load path, the
  TTY-only REPL) and validated the compile/load layers on real Apple
  silicon.
- **Also in 2.1.0** (the earlier waves): the multi-model runtime tenants
  (load/unload + the admission), the LoRA merge (`cheetah merge`), the
  sliding-window dead-KV pruning (16×), the speculative capability beta,
  the installer v2 (the releases-driven resolution + the tiered build),
  the heterogeneous-concurrency switch for the serving lanes, and the capability
  documentation (CAPABILITIES.md §6, the parity lane charter).

## v2.0.1 — the speculative capability gates as beta (2026-12-28)

- **The speculative decoding path is now a cargo feature** (`speculative`):
  the draft model (`--draft`) and the trained draft head (`CHEETAH_DRAFT_HEAD`)
  are gated behind `--features speculative`. Default builds carry neither path;
  the flags error cleanly with "the speculative capability (beta) is not
  compiled in" rather than silently falling back to the plain single-token
  loop. The LOSSLESS contract is structural (the verify alone decides what
  ships), so a garbage head degrades to the plain loop's output — never
  corrupts it. The feature composes orthogonally with `vulkan` and the
  quantization tiers.
- **The beta posture signals the training pipeline is stabilizing**: the
  draft head's quality depends on a trained checkpoint matching the target's
  geometry (verified at load). The harness ships in
  `scripts/train_draft_head.py`; trained checkpoints live in the
  [cheetah-heads](https://github.com/DA3M0/cheetah-heads) release. The
  capability documentation (docs/CAPABILITIES.md §5) describes the contract.

## v2.0.0 — the capability grand slam: production serving semantics at edge scale (2026-12-26)

- **The trained draft head lands end to end** (the local segment's
  first): the checkpoint contract (the geometry fingerprint verified
  against the loaded model at the first round), the pre-final-norm
  hidden exposure (the ModelForward trait; the qwen3 native executor —
  the exposure reproduces the forward's logits bit for bit), the
  MLP-only head executor (the stateless v0 cut: no attention/rope/KV,
  the chain runs through the draft token embeddings), the
  head-drafted speculative loop (ONE verify-with-hidden forward per
  round produces both the acceptance scoring and the next round's
  draft input — the lossless contract structural: a garbage head
  degrades to the plain loop's output, never corrupts it), and the
  training harness (`scripts/train_draft_head.py`: self-distillation
  on plain text — the frozen target is the teacher, no labels; the
  held-out acceptance proxy measured pre-ship). Configured via
  `CHEETAH_DRAFT_HEAD=<checkpoint dir>`.
- **Multi-model serve v0** (the Ant multi-tenant act): `--model` (the
  primary) + repeatable `--extra-model` tenants behind ONE process —
  the OpenAI `model` field becomes the route key, every tenant holds a
  deterministic Ant budget share (the later tenants plan against the
  budget the earlier ones left; the residents' sum can never exceed
  the machine), `/v1/models` lists all tenants. One global generation
  queue (the compute-serialization decision); runtime load/unload and
  the cross-tenant dynamic eviction ride 2.0.x.
- **LoRA v0**: the runtime low-rank branch (NOT merge-at-load) —
  lossless on any base storage precision, hot-switchable, ~4 MB
  resident, ~1% decode; PEFT-format direct read (the ecosystem's
  thousands of adapters servable with no new format). Configured via
  `CHEETAH_LORA=<adapter dir>`.
- **The /v1/rerank route** (the Cohere/Jina shape): decoder-based
  relevance scoring through the Qwen3-Reranker instruction format +
  the yes/no logit convention — a reranker-trained decoder loads
  through the EXISTING qwen3 registration (zero new arch).
- **The contribution surface**: docs/TOOLBOX.md (the OpsToolbox as a
  task-organized API sheet), docs/family_template.rs (the registration
  skeleton with STEP markers), the walkthrough links wired.
- **The scope decisions**: the npu backend delayed indefinitely (the
  only backend no CI lane can reach; the vendor fragmentation; the
  static-shape graphs vs the dynamic execution — the Ant affinity
  model keeps the {NPU, unified, disk} topology reserved); the image
  line bundles with #9/#10 as its own future version (the tower work
  lands together, performance included).

## v1.6.1 — the parity-forged registrations close the 1.6 series (2026-12-25)

- **q6 joins the precision registry**: row-wise int6 (6-bit codes, per-row
  f32 scales, 8 codes per 6-byte group), selector `CHEETAH_QUANT_Q6` — the
  quality tier between q8 and q4. Both arms ship: the native quantize +
  gemv AND the Vulkan unpack shader + streaming/resident matmul + upload
  (the q8/q4 contract; the vulkan-vs-native parity verified on device).
  The Q6-KV storage stays out (its own coherence gate, a later item).
- **Qwen3MoE lands**: the qwen3 registration accepts `qwen3_moe` /
  `Qwen3MoeForCausalLM` — the MoE block (router top-k → batched experts)
  rides the new `MoEExpertLayout::QWEN3_MOE` naming; MoE prefill falls
  back to per-position (correct-first). HF-reference parity green.
- **mistral_nemo** joins as the mistral config-shape variant (explicit
  head_dim, wide sliding window, 1M theta through the nested
  `rope_parameters`) — HF-reference parity green.
- **The qwen family merges into one file and one executor per backend**:
  `qwen2.rs` + `qwen3.rs` → `qwen.rs` (one REGISTRATION serving qwen2 /
  qwen3 / qwen3_moe, one family constant, the loaders dispatching on the
  config's model_type), then the native executors unify into a single
  `QwenNative` (the qwen3 logic as the superset; qwen2's unit-prefix
  machinery and the image-splice methods ride along) and the vulkan
  executors into a single `QwenVulkanExecutor` (the q/k norms gate on the
  config's feature flag). Net −1,400 lines; every HF-parity, bit-exact
  and device-parity gate green throughout.
- Contributor tooling moves to `scripts/parity/` (the fixture generators;
  `parity/` now holds only the committed fixtures), and the parity fixture
  weights are committed — the HF-parity gates now run on every fresh
  clone/CI instead of panicking on the missing safetensors.

- The three 1.6.1 operators land (P3.3's frozen list), each with both
  arms per the NATIVE_ONLY discipline: **pool.last** (the sequence
  last-position gather — the pooling op behind the embedding/rerank
  tails; op 22, the full stack: the native gather, the shader kernel,
  the registry entry, and the vulkan-vs-native bit-exact parity) and
  **attn.qk_norm** (the per-head QK norm — the Gemma-3/Qwen3 style;
  registered as its own entry because the native arm loops the heads
  while the whole-slice rmsnorm would mix them; the vulkan arm rides the
  per-row rmsnorm shader; the last-ulp tolerance documents the GLSL
  inversesqrt approximation). The gated-delta-rule step
  (`attn.gated_delta_step`, op 17 — already full-stack) gains its
  independent-formula parity test (the outer-product reference vs the
  implementation's row-walk: the new state matches bit-exact). The HF
  reference generator covers all six registration targets.
- The HF-reference parity harness lands (P3.3's
  test-infrastructure-first rule) and its first run catches a real bug:
  transformers ≥ 5 nests the rope settings under
  `rope_parameters.rope_theta` (the flat field disappears) — cheetah's
  config parsers missed the nested field and fell back to the family
  constants (the mistral family's 10k default masked it; the qwen2
  family's 1M default exposed it as a rope deviation from row 1, where
  the rope first rotates). Fixed in both config parsers. The parity
  outcome: the mistral and qwen2 forwards are verified against the
  PyTorch reference at **~2.4e-7** (≈ 2 ulps of fp32 — the theoretical
  floor for two independent implementations) as permanent gates; the
  KV-Q8 quantization error is documented as the by-design envelope
  (5e-3 sample). See docs/PARITY.md.
- The installer grows the platform/instruction-set detection ahead of the
  heterogeneous arrivals: the aarch64 path is structured end to end (the
  Rust dist triple, the portable scalar build, and a forward probe that
  reports which of the ARM instruction tiers — fp16/dotprod/i8mm/sve —
  the cpu would take once 1.6.1+ unlocks them, P1 #9), **macOS joins the
  supported platforms** (Intel + Apple Silicon, the CPU-native build —
  the sysctl tier probe, the apple-darwin toolchain, the CLT dialog for
  a missing cc; the mac FEATURE layer stays 2.0), unsupported platforms
  and architectures fail loudly, and the piped-install default source
  pin moves v1.5.3 → v1.6.0. The CI matrix gains the aarch64 lane (the
  free ubuntu-24.04-arm runner — its first run caught and fixed the
  unconditional is_x86_feature_detected! in has_avx2) and the macOS
  probe (its own dispatch-only workflow after the hosted macos-14
  label retired and the placement starved). **The installer ships as
  BETA**: the Linux paths are CI-verified, macOS is
  structured-but-unverified (the hosted-runner check is pending),
  Windows is untracked (issue #16).

## v1.6.0 — the performance cycle opens (2026-12-23)

- The P3.4 closeout batch brings the per-family wiring to FULL coverage
  on the native backend: the chunk-batched attention (the KV read once
  per chunk instead of once per row) now serves llama, qwen3, gemma,
  mistral, mixtral and phi — each locked bit-exact against the
  per-position path by the existing per-family chunked-prefill parity
  tests — and the speculative-decoding capability (kv_truncate +
  forward_verify) joins gemma, mistral, mixtral and phi, each with its
  own verify-rows parity test in the decoder matrix. Every registered
  chat family is now a first-class citizen: the prefix cache, the
  speculative decoding and the chunked prefill everywhere.
- The attention shader drops the value pass's per-dim dot recomputation
  (W2a): the online softmax and the head_dim-wide output accumulator now
  advance in ONE pass over the cache — each position's QK dot runs once
  where the old value loop recomputed the full dot per output dim (an
  O(head_dim²) term that dominated long-context attention). Both the f32
  (op 4) and the Q8 (op 20) read paths restructured identically, and
  `head_dim > 256` keeps the legacy two-pass body as the fallback.
  Measured on the GT 730M (0.5B, release): the 258-token prefill **2.01×
  faster** (781 → 388 ms per token) and decode **5.4×** (0.10 → 0.54
  tokens/s) — on a compute-floor-bound device; the margin grows with
  head_dim and cache length.
- The Vulkan device-resident KV cache stores Q8 by default (W1): every
  promoted layer keeps symmetric int8 codes per direction — quantized per
  (position, kv_head) with the native KV quantizer's exact scheme — plus
  one interleaved scale buffer, the attention shader reads the codes
  directly (shared op 20) and the batched appends quantize on device
  (op 21 into transients, then the existing transfer copies). The device
  KV read traffic and the residency halve by construction; nothing in a
  cache ever moves on append (the interleaved scales grow at the tail).
  Transparent to callers: snapshots/restore still exchange f32 rows (one
  quantization step of error per element), the eager and batched paths
  agree, and `CHEETAH_VK_DEVICE_KV_F32=1` restores the full-precision
  residency for parity (configs whose head_dim is not a multiple of four
  fall back automatically). Storage round-trip, restore-continuation, and
  the op 20 dequantized-reference parity are gated in the CI vulkan lane.
- The prefix cache extends to the Vulkan backend: the executor implements
  the KV snapshot/restore (the device rows read back to host at a
  generation boundary, the truncated restore re-uploads with a growth
  block) — multi-turn conversations on Vulkan skip the shared-prefix
  re-prefill entirely (the native-side proof: a 43-token prefix saved
  ~1050 ms of a 112-token turn's prefill; the 8k-class extrapolation is
  the full ~610 s re-prefill skipped on a hit). The device-side restore
  contract (readback → clear → restore → continue, bit-exact with a full
  append path) is gated in the CI vulkan lane.
- Speculative decoding v1 (L6, `--draft <path>` on chat): a smaller
  same-tokenizer checkpoint drafts up to 3 continuations per round; ONE
  batched verify forward accepts the target's own token plus every draft
  the target agrees with, the KV rolls back to the accepted prefix, and
  the round's last token re-feeds as the next round's input. Greedy-only
  (lossless — every emitted token is the target's own argmax), native
  CPU backends, all 7 chat families wired (the P3.4 closeout). The
  underpinnings: the
  chunked verify path is now BIT-EXACT with the per-position decode (the
  bf16 single-token kernel's reduction was a scalar sum where the
  multi-token kernel uses the tree sum — 2e-5 of noise at real-model
  widths, enough to flip near-tie argmaxes) and the KV truncation
  rollback (`kv_truncate`) is parity-proven. CI: the linux-speculative
  lane gates the lossless contract + the real-model verify probe on
  every push.
- F16 checkpoints join the batched prefill: the blocked GEMM path that
  Bf16/Q8 ride now serves F16 too (each weight row's half lanes decode
  once per token group instead of once per token) — **1.75× faster f16
  prefill** measured on the Qwen FFN shape, bit-exact with the per-token
  path (the contract test locks it).
- `install.sh`: the zero-prerequisite installer — `curl -fsSL
  https://raw.githubusercontent.com/DA3M0/Cheetah/main/install.sh | sh`
  provisions the minimal Rust toolchain itself (the rustc/cargo/rust-std
  component tarballs from the official dist, no rustup), detects the CPU
  tier, builds the machine-optimal release and installs it to
  `~/.local/bin`. `CHEETAH_VULKAN=1` opts into the GPU backend (the
  prerequisites are checked, with per-distro install hints); the CI gained
  the end-to-end installer job covering both the in-checkout and the
  curl|sh paths.

## v1.5.3 — structured output v1 (2026-12-19)

- `response_format: {"type": "json_object"}` on `/v1/chat/completions`:
  the model's output is guaranteed to be a valid JSON document — tokens
  that would break the grammar are masked before sampling.
- The strict JSON rules: objects, arrays, strings with escapes, the RFC
  8259 numbers, booleans, null, whitespace between tokens.
- The generation ends naturally when the JSON document completes.
- Backend-agnostic: one implementation covers the native CPU and Vulkan
  backends.
- `json_schema` rides a later version (a clean 400 with the note).

## v1.5.2 — the Hub download path + the embedding family (2026-12-19)

- `cheetah init <hf-repo> <dest>`: download straight from the Hugging
  Face Hub — the models API list, Range-resume downloads, the LFS sha256
  gate, `HF_TOKEN`, and `HF_ENDPOINT` mirror support (the verified
  working path for networks that cannot reach huggingface.co directly).
- The embedding family: an ordinary qwen2 checkpoint serves as a text
  embedder (`Qwen2TextEmbedding` architectures) — the layers + the final
  norm over every position + the sequence mean.
- `POST /v1/embeddings`: the OpenAI-shaped embedding route.
- The Q8+Vulkan segfault resolved (the resident lm_head path's missing
  GEMV pipeline ensure — validation-layer proven, validated on the
  Intel HasVK iGPU and the NVIDIA GT 730M/470; legacy NVIDIA drivers
  gate with a startup warning).
- The feature-off text-self degradation: a declared multimodal model
  without the `image` feature still loads as its text self.

## v1.5.1 — the image capability feature (2026-12-18)

- Image-text understanding end to end: `POST /v1/chat/completions` with
  `image_url` content parts (data URLs) — first model:
  LLaVA-OneVision-0.5B (SigLIP-SO400M + Qwen2-0.5B).
- Full-model parity vs transformers fp32: max|Δ| = 0.0017 with f32 KV
  (greedy continuation identical); the Q8-KV deviation (2.75, argmax
  unchanged) is the documented 4× memory trade.
- The capability declaration layer: `Modality::TextOnly | ImageText` —
  the model declares its vision wiring; text-only stays the default
  posture.
- The feature-off text-self degradation for declared multimodal models.
- The multimodal parity CI lane (workflow_dispatch): the checkpoint
  download → init → fixtures → the gated tests, in the cloud.

## v1.5.0 — the shared quant cache (2026-12-18)

- **Q8 prefill fixed: 23 s → 1.05 s (22×) at 1.5B** (0.5B: 15×). The
  per-generation runtime clone re-quantized every linear unit inside the
  prefill clock — the quantized-buffer table is now shared process-wide.
- Q8 is the best native configuration end to end (fastest prefill AND
  decode); Q8 decode wins 1.5B vs llama.cpp.
- `docs/BENCHMARKS.md`: the honest year-end baseline vs llama.cpp.
- The capability-feature architecture (the growth model for domains and
  backends).
- The Windows native line (v1.4.3) and the full 1.4.x feature set:
  device-resident Q8 KV, resident lm_head + GEMV, `cheetah ppl`, tool
  calls, MCP, AVX-512/VNNI kernels.

## Earlier

The 1.3.x/1.4.x history lives in the git tags and their GitHub release
pages.
