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

### The domain verdict — non-LM shapes (the 2026-12 → 2027-01 config sweep)

The sweep judged ~20 checkpoints across eight families (DeepSeek V4.x,
GLM 5.3/5.4, Kimi K3/K3.1, MiniMax M3/M3.1, Qwen 3.5→4, Gemma 3/4,
Muse). One landed **outside the registry**:

`AutoencoderKLMiniMaxH3` (MiniMax-H3) — a **diffusers video-generation
VAE** (latent_channels 24, clip_length 17, spatial/temporal downsample
towers, register tokens + rope in the decoder; no vocab, no causal
attention, no `model_type`). Verdict: **not registrable — a different
domain**. Cheetah's video capability (v1/v2) is *understanding*-side
(frames → vision tokens into a causal decoder); the H3 VAE is
*generation*-side (the latent compressor of a diffusion pipeline). The
config stays archived as the recorded entry point for the generation
domain.

The phase positioning behind that verdict (locked 2027-01-01):

- **Phase 2 (2.1.x → 2.3.x) — catch-up.** The understanding-side
  surface reaches parity with the industrial engines: the hybrid /
  MLA / sparse-indexing / MoE absorption sequence feeds the
  registration window A (eight families, ten models). Nothing here is
  unique; the point is completeness.
- **Phase 3 (2.4+, generation v1) — the first differentiator.** Image
  diffusion (DiT backbones + a single-frame VAE) reuses the Vulkan
  operator base, the Ant residency, and the FP8/FP4 loaders built in
  absorption stage three; serve grows `/v1/images`. The diffusion
  runtime reuses ~90% of the existing operators; the new surface is
  the scheduler loop and the VAE conv tower.
- **Phase 3 mature (3.0, generation v2) — the moat.** Video diffusion:
  the H3-style spatiotemporal VAE + a video DiT + frame-series memory
  scheduling. No local engine plays here at cheetah's systems depth
  (ComfyUI is a node graph, diffusers is a Python library) — this is
  where cheetah stops matching the field and starts being alone.

### The sweep ledger — the 2026-12 → 2027-01 judgments

Every checkpoint judged in the sweep, in one table. The tiers follow
Step 0; the "increment" column is what the family adds beyond the
absorption sequence's shared parts.

| family | the checkpoints | tier | the verdict |
|---|---|---|---|
| DeepSeek V4 | V4.1-Flash (×2 revisions), V4, V4-Pro (`deepseek_v41`/`deepseek_v4`) | T3++ | one mechanism family (MLA + yarn ×16 + indexer + sigmoid MoE + FP8). V4/V4-Pro = one dual-model registration; Flash alone carries engram (384M-entry ngram), dspark native speculation, MTP ×3, kv/index-source sharing |
| GLM | 5.3 (`glm_moe_dsa`), 5.4 (`glm_loop`), 5.3-Flash (`glm5_next`) | T3++ | the DeepSeek chassis. 5.3 = zero increment (cheapest of the three). 5.4 adds the loop-recursive executor (26 + 28×2 + 24, damp gates) and mxfp8 [1,32]. Flash is the crossbreed: KDA hybrid (3:1) + HC + DSA + kpool indexer + nope-only MLA |
| Kimi | K3 (`kimi_k3`), K3.1 (`kimi_k31`) | T3++ | KDA hybrid (69 + 24, 3:1) + MLA + sigmoid MoE (896 experts × 16). Increments: the `situ` activation (beta 4.0/25.0), mxfp4-pack quant, full-rank gate, latent-MoE norm, MLA output gate. K3.1 = K3 + the DSA arm on the full-attention layers. No MTP |
| MiniMax | M3, M3.1-Flash (`minimax_m3_vl`) | T3+ | GQA (16:1) + the block-sparse indexer (**form #2**: 4 index heads, block-level topk 16×128) + swigluoai (clamp-SwiGLU, alpha 1.702/limit 7.0) + gemma norm + MTP ×7 (the largest draft stack seen). M3.1 = per-module mixed quant (mxfp8 text + NVFP4 experts); M3 is bf16-native |
| OpenAI | gpt-oss 20b, 120b, Safeguard 20b/120b (`gpt_oss`) | T1-2 | the cleanest architecture in the sweep (no MLA/indexer/HC). Increments: **YaRN resolution** (the registry errors on yarn today), **attention sinks** (per-head learnable, lives in weights as `self_attn.sinks` — not in config), clamp-SwiGLU (shared with MiniMax). Native MXFP4 rides absorption stage 3; community bf16-dequant checkpoints serve the T0 landing. Safeguard = byte-identical shape, T0 |
| MiniCPM | 5.5 (`minicpmo`) | **T0 rider** | `text_model_type: "qwen3_5_moe_text"` — the text core is field-identical to qwen3_5_moe (30+10 hybrid, 16/32 linear heads, 256 experts, mrope [11,11,10], MTP ×1). Rides the qwen3_5_moe registration for free. The omni shell (vision inserted at L6, Whisper-medium ASR encoder, streaming TTS, duplex slot protocol) is the audio domain's first full target |
| Muse (Meta) | **the full line, swept 2027-01-02**: Glimmer-30B + **Glimmer-1.5-30B** (`muse_glimmer`, one model_type — 1.5 is the continued generation, the local-community flagship at millions of downloads), **Muse-Spark-Open-816B-A42B** (`muse_spark`) + the `muse_spark_dspark` speculative sibling | **T3+ → upgraded priority** | the Glimmer mechanisms (per-layer rope-theta arrays doubling as NoPE flags, qk_scale_factor, output_multiplier, post-norm, softcap 20, sliding 2048) run the whole line; Spark adds the residual-gate temperature + omni (audio/video) + the 256×8 MoE, and shares the softcap ticket with gemma4. The official line ships **QAT INT4/NVFP4 variants** (quantization-aware trained — first-class 4-bit accuracy for the FP4 loaders), **assistant/draft model pairs** (qwen3-based, the `dflash` speculative protocol — an official draft-model ecosystem), and **ExecuTorch edge exports** (Meta competes in the edge-runtime lane directly). Tier 2 validation for Glimmer (30B, shard-loadable), Tier 3 for Spark (the trl tiny fixture makes the machinery run free). Placement: Glimmer in the 2.1.3/2.1.4 band as planned, Spark rides window B after it |
| MiniMax H3 | `AutoencoderKLMiniMaxH3` | **out of registry** | video-generation VAE (diffusers) — the generation-domain entry point, archived above |
| xAI | Grok-1 (Apache 2.0), Grok-2, the grok-oss line | **shape reuse** | the grok-oss finetunes ride llama/mistral shapes — T0 validation only, no scheduled slot |
| Recursive AI | Flint, Flint-v1.1 (`flint`) | T2 rider | identical configs across both generations (v1.1 = post-training refresh, one registration covers both). 2 full + 3 sliding rhythm (window **513 — non-power-of-2**, a mask edge case), NoPE on the full-attention layers (rides the Muse pattern), 256-expert sigmoid MoE (rides the qwen3_5_moe arm), and `softmax_type: learnable` = **per-head attention sinks** (the model card confirms it — the same mechanism as gpt-oss, so the sink ticket feeds two families). 39.8B-A2.5B, the coding-agent flagship (SWE-bench Verified 76.6%, MCP-Atlas 66.8% — pairs with cheetah's native MCP); NVFP4-robust, the edge story runs on the 4-bit checkpoints |
| ByteDance Seed | Seed-OSS-36B (`seed_oss`); Seed-Coder-8B line (`llama`), Seed-X (`mistral`), UI-TARS (`qwen2_5_vl`) | **T1 wiring** | the flagship is a pure llama-shape delta (64L / 5120 / 80 heads GQA-8 / head_dim 128 / **512K context on raw 10M theta** / attention_bias) — likely a config probe away from running. Everything else in the org rides existing shapes T0. BAGEL / SeedVR2 = generation-domain signals, archived |
| Microsoft (batch 2 — **validated through the resolver chain 2.1.3**; the **VibeVoice audio pair** = the audio domain's first catalogued mechanisms: the conv tokenizer (rides op 16) + the DDPM diffusion head (v_prediction, 20 steps — the diffusion machinery's first flight inside the audio domain) + the qwen2 decoder (T0, rides the existing qwen2 family)) | Aion-1.0-2.3B (`aion_instruct`), Phi-3.5-MoE (`phimoe`), VibeVoice-ASR-Streaming + VibeVoice-Realtime-TTS (`vibevoice`) | T2 riders + **domain components** | Aion: 28L sliding hybrid (window 2048) + per-layer-type dual rope (full=YaRN ×16, sliding=default — the gemma4 pattern) + o200k-lineage vocab. phimoe: 16-expert/2-active mini-MoE (the mixtral template fits) + **LongRope resolution**. VibeVoice: the first **domain-component registrations** (non-chat) — decoder rides qwen2, conv tokenizer rides op 16, and a 4-layer DDPM diffusion head (v-prediction, 20 steps) gives the diffusion machinery a low-cost first flight inside the audio domain, two phases before generation v1. Sico-GUI / UserRepGen / FrogNano all ride qwen3_5 T0, **phi-4 is
a direct `phi3` T0** (40L / 40-head GQA-10 / 16K / theta 250K — no new
fields; validation-line only), and **phi-4-mini is a `phi3` T1**
(32L / 3072, LongRope — the second consumer — plus
`partial_rotary_factor: 0.75`, which joins the resolver workstream as
a shared item: MiniMax 0.5 / Qwen4 0.25 / MiniCPM 0.25 / phi-4-mini
0.75; vocab 200064 confirms the o200k lineage), **phi-4 has a 32K
refresh cup** (same 40L/5120 shape, theta 500K — still T0), and
**Phi-4-multimodal (`phi4mm`) closes the line as a T2**: the phi-4-mini
text core rides the T1 parts, and the increments are the vision arm
(crop-448 hd-transform), the **NeMo conformer audio encoder**
(24 blocks, depthwise-separable conv, swish GLU, t5-relative attention
bias — the audio domain's first concrete encoder candidate, the
alternative to the Whisper route), and **modality-as-LoRA routing**
(frozen base + per-modality adapters r256/r320 on attention and MLP
projections — a new small mechanism) |
| StepFun | Step-5-Preview (`step5` / `step5_vl`) | **T3++ (window B's first candidate)** | 92L / 4096 / 64 heads ×192 / GQA-4 / 1M ctx / **MTP ×3** (Flash-tier). Real increments: (1) **per-layer rope-theta AND partial-rotary arrays** (sliding 10K/1.0, full 10M/0.333 — the Muse pattern fused with partial rotary; rides the Muse registration), (2) **the indexer's form #3 — CSA region-compressed sparse** (proxy 256, 16-head indexer, topk 512, region_block 8, the `ssmax` softmax variant at q-head granularity, applied to the full-attention layers only), (3) **head-wise attention gate**. Everything else is harvest-table parts: 3+1 sliding rhythm, 352-expert MoE (8 active, fp32 gate, router bias), per-layer clamp-SwiGLU arrays (7.0), FP8 [128,128] (near-BF16 checkpoint — most linears excluded), llama3 scaling with `yarn_only_types` (per-layer-type scaling selection — a small resolver addition), and a Meta Perception-Encoder vision tower (47L — a new encoder family for the vision domain). The layering is the point: with Muse registered and absorption stage 2 built, Step-5 assembles from parts |
| sand-ai | **MAGI-2** (`magi-2`, the unified text/video/audio GENERATION model — released 2026-12, the quant ecosystem forming within days: NVFP4, W3A8 low-vram, ComfyUI) | **out of the causal registry — the generation domain's OMNI wing** (next to H3's video wing and diffusion_gemma's text wing) | the backbone is LLM-shaped (40L/6144/64-head GQA-8, 256×8 MoE with **16-head routing** and **modality-specific expert sizing**, **4-stream hyper-connections (mhc)**, multimodal rope, mm fusion layers at both stack ends [0,1,38,39]) — every mechanism is a future harvest point for the omni/generation work, and the days-fast quant ecosystem proves local unified generation is being demand-tested right now |
| Lightricks | **LTX-2.5** (diffusion-single-file + Diffusers, ~7M downloads across the ecosystem, 18.5K likes — the local video-generation demand KING) | **out of the causal registry — the generation domain's omni wing, the demand-proven anchor** | the gated Diffusers layout shows the multi-component class our generation tickets build: a backbone transformer + **diffusion_decoder** (latents → pixels) + **audio_vae** (joint A/V — text-to-audio-video, video-to-audio) + **duration_head** (timing) + modality connectors; the IC-LoRA line (camera control, character consistency, layout-to-render) shows a LoRA workflow ecosystem forming on top. Lightricks' whole business is local video generation — the market maturity signal for the 2.4+ tickets |
| Google (the org crawl, 2027-01-02) | **the gemma4 lineup is wider than the sweep's 42L cup**: 31B, **26B-A4B (a MoE cup)**, **12B-`gemma4_unified`** (48L/3840 + an audio_config — the omni arm, its own model_type), **E4B/E2B** (the effective-MoE cups, the gemma3n mechanism carried in); **gemma3n** still ships as its own model_type (the LiteRT edge line); **`diffusion_gemma-26B-A4B`** (`diffusion_gemma_text`, 451K downloads — the first open block-diffusion text model: a gemma-shaped dense body under a non-causal block-unmasking decode loop — OUT of the causal registry, recorded as the generation domain's TEXT wing, next to H3's video wing; the body reuses the gemma family and the denoise-loop machinery transfers from the diffusion tickets); **embeddinggemma-2** (the embeddings capability rider, the qwen2_embedding pattern); the verticals (medgemma ×3, cellgemma, translategemma, functiongemma-270m) all ride gemma3/4 shapes T0; magenta-realtime (audio generation, tflite) = the omni-adjacent watch item | T2-T3 | the gemma4 registration covers the lineup as delta arms (the E-cup per-layer embeddings, the 26B MoE, the unified audio arm — the audio domain's third target); diffusion_gemma is a domain verdict, not a registration |
| Meta Llama 4 | Scout (17B-A1.7B), Maverick (`llama4`) | **T2-3, the llama-line delta** | the 3:1 iRoPE rhythm (no-rope layers ride the Muse NoPE pattern) + **chunked attention** (`attention_chunk_size 8192` — the third local-attention mode, distinct from sliding windows) + **attention temperature tuning** (`attn_scale`/`floor_scale` on the no-rope layers — new small ticket) + top-1 MoE (16 experts — the mixtral template config-driven) + QK norm + llama3 ×16 on the global layers; the 10M-context claim rides iRoPE+chunking. 109B/400B → Tier 3 validation (tiny fixture + the static tensor map). One registration covers both cups; the vision tower rides multimodal v2 |

### The registration window A (after absorption stage 3)

Eight families, ten models — all of them assemble from the absorption
sequence's parts:

DeepSeek V4 + V4-Pro → GLM-5.3 → GLM-5.4 → GLM-5.3-Flash → Kimi K3 →
K3.1 → MiniMax M3 → M3.1-Flash.

The Tier 1-2 sidecars ride earlier versions: gpt-oss 双杯
(2.1.2/2.1.3; the YaRN + sink + clamp-SwiGLU tickets come first),
MiniCPM 5.5 (rides qwen3_5_moe, 2.1.2), gemma3/gemma4/qwen4/muse as
already scheduled.

**The window execution plan** (locked 2027-01-01). Inside each
window the order follows "dependency ascending, increment
descending" — every step introduces exactly one new piece:

- **A1: DeepSeek V4 + V4-Pro** (the anchor — the absorption
  sequence's acceptance test; if A1 is green, the whole absorption
  investment is validated). Then A2 GLM-5.3 (zero increment —
  proves the assembly-type registration), A3 GLM-5.4 (the loop
  executor + mxfp8), A4 GLM-5.3-Flash (kpool + nope-MLA), A5 Kimi
  K3 (situ + mxfp4 — FP4 loader's first battle), A6 K3.1 (the DSA
  arm), A7 MiniMax M3 (block-sparse form #2 + swigluoai + MTP×7),
  A8 M3.1-Flash (NVFP4 experts + per-module mixed quant — the
  loader's stress test). A step that turns red localizes to its one
  new piece.
- **Window B opens early**: Step-5's checkpoint is near-BF16 (the
  FP8 declaration excludes almost every linear), so it does **not**
  wait for absorption stage 3. B1 (Step-5) interleaves between
  absorption 2 and 3, then the window stays open as the rolling
  intake for new T3++ flagships during 2.2–2.3 — dependency chain
  complete → enter; no version is opened for a single family.
- **The interleaved timeline**: 2.1.x (Tier 1-2 + MTP wiring, the
  shared precondition) → 2.2.x (absorption 1–2; window B opens,
  B1 Step-5) → 2.3.0 (absorption 3; window A opens, A1–A8 in
  order) → 2.3.x (window A closes; window B rolls) → 2.4+ (the
  domain rollout consumes both windows' registered assets).
- **Risk hedge**: a family that turns out to carry an unplanned
  big mechanism drops to the window-B rolling queue instead of
  blocking the main line — the windows ARE the schedule's elastic
  buffer.

**MTP auto-wire** (rides window A's delivery): the sweep found 9 of
17 families shipping native draft heads (MTP ×1–×3, MiniMax's
×7-module stack) — MTP is now the industry's standard speculation
plug. The registry grows a `mtp_layers` field; `init` detects it,
attaches the draft stack automatically, and auto-fit reserves the
draft residency — zero user configuration. Combined with the heads
farm for the MTP-less lines (llama / gpt-oss / Flint), speculative
decoding covers all 17 families with no gap: the native-MTP track
(costs nothing) plus the trained-head track. The 2.1.2 qwen3.5
wiring is the mechanism's generalization point; the field makes
every later family a free rider.

### The harvest table — one absorption, many customers

| absorbed part | the customers |
|---|---|
| KDA / gated-delta linear attention | qwen3_5, GLM-5.3-Flash, Kimi K3/K3.1, MiniCPM 5.5 |
| MLA (incl. nope-only variant) | DeepSeek ×4, GLM ×3, Kimi ×2 |
| indexer sparse attention | **three forms, one build**: token-level (DeepSeek, GLM ×3, Kimi K3.1 — form #1); block-level (MiniMax M3/M3.1 — form #2); region-compressed with the `ssmax` softmax variant (Step-5 — form #3). Absorption stage 2 designs all three shapes in one pass |
| hyper-connections | Qwen4 family, GLM-5.3-Flash |
| sigmoid / noaux_tc MoE | DeepSeek, GLM, Kimi, MiniMax |
| clamp-SwiGLU | gpt-oss, MiniMax |
| FP4 loaders (mxfp4-pack g32 / mxfp4 native / NVFP4 / the q4_0 + w4a16-ct QAT lines) | Kimi, gpt-oss, MiniMax M3.1, **the QAT checkpoints as the validation set** — Meta (Glimmer NVFP4/INT4) and Google (Gemma 3/4 across the whole line, including the unified omni cup) both ship quantization-AWARE-trained 4-bit weights: the loaders' acceptance checkpoints of choice, first-class accuracy. **Google's QAT release posture is the industry's most complete**: four formats per model (q4_0-gguf / q4_0-unquantized / w4a16-ct / mobile-transformers) — the same weights in four encodings make a natural **cross-format parity harness** (load each encoding, assert the same logits) once the format matrix lands |
| YaRN rope scaling | gpt-oss first; DeepSeek V4 (×16) at absorption 1 |

The standing rule holds: no absorption stage is built for a single
family. The smallest stage feeds three; the largest feeds nine.

### The audio/omni decision

Gemma4's audio-domain project (2.1.3) targets **MiniCPM 5.5** as the
first full omni delivery: wav → mel → the Whisper encoder → token
stream into the qwen3_5_moe core (understanding side, the same shape
as the vision-token path), and audio-token streaming out through the
TTS head. The duplex slot protocol goes to the omni v2 design review.
Local full-duplex voice is a llama.cpp-ecosystem-shaped gap — the
same class of vacuum the generation domain occupies.

**The omni line is phase 3's second pillar** (alongside the
generation domain — the two are the dual trump cards, and they play
by opposite rules):

- Generation competes on the quality ceiling; omni competes on the
  **latency floor**. The cloud route has a physical bound (network
  RTT); the local bound is set by how streaming the inference stack
  is — a systems problem, which is cheetah's home turf.
- The KPI is not audio fidelity. **omni v1's acceptance line is
  end-to-end round-trip < 500 ms, interrupt response < 200 ms** —
  the metric that forces the whole chain (Ant residency, dispatch,
  serve's SSE lane) to go bubble-free streaming.
- The version ladder: **omni v1** (2.2–2.3, streaming ASR in +
  streaming TTS out, the round-trip line), **omni v2** (2.4+, full
  duplex + interruption + VAD wake gating, alongside image
  diffusion), **omni v3** (3.0, with video diffusion — the complete
  edge embodiment: sees, speaks, draws).
- The asset mapping is already deep: always-on zero-cold-start is
  Ant residency + auto-fit's native case; the tiered plan gives
  "small models resident + the LLM woken on demand" for free;
  speculative decoding accelerates the TTS audio-token stream the
  same way it accelerates text.

### The domain ladder and the admission rule

The sweep surfaced adjacent domains beyond understanding/generation/
omni (Microsoft alone ships visual parsing, depth/4D, image-to-3D).
The phase-3 target is an **edge AI runtime**: understanding (text /
vision / audio), generation (image / video / 3D), and perception
(depth / parsing) on one systems substrate. To keep that from
becoming domain sprawl, every candidate domain passes three gates:

1. **Substrate reuse ≥ 80%** — the domain must ride the existing
   operator catalog, memory model, and quantization loaders.
2. **A real edge workload** — a use case people run on constrained
   devices (AR, game assets, computer-use), not a demo.
3. **A vacuum** — no incumbent system-level player in the local
   space (the llama.cpp-shaped gap test).

**The ladder:**

- **Phase 3 core** (locked): image diffusion → video diffusion →
  omni (the dual trump cards).
- **Phase 3 riders**: visual parsing (Florence-2 / OmniParser) and
  depth/4D (MoGe) ride the vision domain at near-zero cost — and
  parsing is the eyes of the computer-use agent stack
  (screen-read + screen-act on device).
- **Phase 3.5**: image-to-3D as generation v1.5 (the TRELLIS.2
  entry point — 4B-class, hot demand, no system-level incumbent;
  the new surface is sparse 3D conv operators).
- **Excluded**: robotics VLA — fails gate 1 (real-time control
  loops and sensor IO are a world outside the substrate) and gate 2
  (the hard parts live beyond inference). Out of the roadmap, not
  on a watchlist — by decision.

### The audio domain's mechanism catalog (the scoping entry, 2.1.3 — the CODE is the 2.1.4 first ticket)

The VibeVoice pair established the audio domain's mechanism set — the
conv tokenizer (depthwise causal conv, rides op 16 + the existing
`causal_conv1d_step`), the DDPM diffusion head (v_prediction, cosine
schedule, 20 inference steps — the same denoise-loop class the
generation domain uses), and the qwen2 decoder (the existing family,
T0).

**The honest status: zero audio inference code exists.** The
mechanisms are catalogued and the models judged, but the `audio`
feature flag, the conv tokenizer encode/decode loop, the DDPM
inference scheduler, the WAV/PCM IO layer, and the serve audio
endpoint are all unwritten. This is a full session's work (comparable
to the gemma4 or qwen3_5_moe tickets).

**The 2.1.4 code plan:**

1. The `audio` feature flag in Cargo.toml (the optional dependency
   set: no new crates needed — the conv/DDPM math is f32 native).
2. The `audio/` module: the conv tokenizer encode (wav/mel → latents)
   and decode (latents → wav samples) loops; the DDPM v-prediction
   scheduler (cosine schedule, 20 steps); the duration head.
3. The VibeVoice executor: the qwen2 backbone (T0 via the existing
   qwen2 family) + the conv tokenizer + the diffusion head wired into
   a single streaming inference pipeline (text → semantic tokens →
   DDPM → conv decoder → wav samples).
4. The serve endpoint: `POST /v1/audio/speech` (the OpenAI-compatible
   TTS surface) — text in, WAV bytes out. The streaming variant
   (chunked transfer) rides the omni v2 ticket.

**The models needed (the user downloads):**

| model | size | role |
|---|---|---|
| `microsoft/VibeVoice-Realtime-0.5B` | ~1GB bf16 | the TTS backbone (the qwen2 0.5B decoder + the acoustic tokenizer + the diffusion head) |
| `microsoft/VibeVoice-ASR-Streaming-1.5B` | ~3GB bf16 | the ASR encoder (the Whisper-class mel → token stream into the qwen2 core) |

Both are ungated, MIT-licensed, and fit the dev box for a Tier 1
real-model validation.

### The vendor coverage (the sweep's closing state)

In the map (the sweep's closing state, 2027-01-01): Alibaba Qwen,
Google Gemma, DeepSeek, Zhipu GLM, Moonshot Kimi, MiniMax, Meta
(Llama + Muse), NVIDIA, Microsoft (Phi + BitNet + Aion + VibeVoice),
Mistral, OpenAI (gpt-oss + Safeguard), xAI (shape reuse), OpenBMB
(MiniCPM), Recursive AI (Flint), ByteDance Seed (one T1 + riders).
Declined in the sweep (no slot, judged viable): Amazon Ergo,
Ornith-1.5, Ternary-Bonsai (ties to the 2.2.0 BitNet line if
revisited), DeepSeek-V3.2 (the DSA origin — worth a config if the
absorption sequence needs a pre-V4 reference). Low priority: Baidu
ERNIE, Tencent Hunyuan, Ant Group Ling. Separate track: the SSM
cluster (Nemotron-H / Falcon-H1 / Jamba / Granite-4), 2.4+.

Two cross-batch conclusions close the sweep:

- **The rope-resolver workstream** (one ticket, five families):
  llama3-linear (existing), YaRN (gpt-oss / Aion / DeepSeek ×16),
  LongRope (phimoe), and per-layer-type dual rope (Aion / gemma4 /
  GLM-Flash). One resolver pass in 2.1.x feeds them all.
- **"Domain component" is now a registration category**: VibeVoice's
  ASR/TTS are the first non-chat registrations — gated by the domain
  flags (audio on → the components resolve). The registration
  system's layering pays off before any code is written.

### The dual-primary expansion lanes (Microsoft + Google, 2027-01-02)

Two vendors earn primary treatment — the only organizations whose open
catalogs span the whole domain ladder with an edge posture:

- **Microsoft**: text (phi-2→phi-4, Aion), extreme quantization
  (BitNet), vision (phi4mm, Florence-2, OmniParser), audio/omni
  (VibeVoice streaming pairs, the phi4mm conformer), perception
  (MoGe depth/4D), 3D (TRELLIS.2), agents (Sico-GUI riding qwen3_5,
  Mu-0.83B), the MAI-DS-R1 large-cup rider.
- **Google**: text (gemma2→4, the E-cups, gemma3n, the 270m micro),
  the omni arm (gemma4_unified's audio), the verticals (medgemma,
  cellgemma, translategemma, functiongemma — T0 riders),
  **diffusion_gemma** (the generation domain's text wing), the
  embeddings rider (embeddinggemma-2), magenta-realtime (audio
  generation, tflite), and the QAT-quantization convention (the
  qat-q4_0 line across gemma 3/4).

The shared commitments (both lanes):

1. **The vendor compatibility matrices** — one tracking table each,
   beside the 2.2.0 matrix; the goal lines read "the entire Microsoft
   open catalog runs on cheetah" and "the entire Google gemma-family
   catalog runs on cheetah."
2. **The lanes cut in line**: phi-4 / phi-4-mini (T0/T1) and the
   VibeVoice pair join the 2.1.x validation batch; the gemma3
   checkpoint closure is already scheduled (the qat-q4_0 target); the
   E-cup + unified arms ride the gemma4 registration.
3. **The official-runtime benchmark slots** (BENCHMARKS): Microsoft's
   models face **ONNX Runtime**; Google's gemma line faces **LiteRT**
   (the litert-lm/preview variants are Google's own edge runtime) —
   winning tokens/s on each vendor's own models under their own
   runtimes is the phase-3 moat's flagship evidence, two fronts.

### The variant reality — the three-tier release pattern

The sweep's checkpoints confirm a new release convention: every
notable model ships in three tiers — the official **BF16** (the
parity/reference artifact: Flint, Step-5 near-BF16, Seed-OSS,
MiniMax M3), the official **low-bit** (flint-nvfp4 / int4-MLX, Kimi
mxfp4-pack, DeepSeek FP8, the MiniMax mixed format), and the
community re-quant inside 72 hours (the unsloth/bartowski GGUF
fleet, ternary Bonsai). Three consequences, locked:

1. **Variant-aware registration**: a quantized variant is a same-
   shape T0. The family file is written once per mechanism; the
   format matrix (BF16 / FP8 [128,128] / mxfp8 [1,32] / mxfp4-pack /
   NVFP4 / ternary) is queried per checkpoint. Ledger verdicts are
   two-part from now on: the shape verdict + the format list.
2. **The BF16-first registration path**: any new model enters via
   its BF16 artifact (the gpt-oss and Step-5 precedent); native
   low-bit arrives as the upgrade when the absorption-3 loaders
   land. Registration timelines stay decoupled from the quant
   tickets — neither window A nor window B waits on FP8/FP4.
3. **auto-fit variant selection (2.2.0)**: the same model exists in
   several precisions in the hub — `init` picks the best variant
   that fits the device's memory budget (a 32G machine takes the
   ~20G NVFP4 build; the 80G BF16 build goes to bigger iron).
   llama.cpp makes the user pick the GGUF grade by hand; cheetah
   lets the device decide. auto-fit extends from a residency plan
   to a download decision — slotted into 2.2.0 beside the hub-side
   work.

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

### The validation tier by model scale (the 2.1.1 rule)

The acceptance depth follows the checkpoint's size — the qwen3_5 session
established both ends (the 2B model ran the full path; the 1T-class MoEs
never fit a dev box):

- **Tier 1 — the model fits the dev box (≲15B bf16)**: the full real run
  — `init` → the generation smoke → the logits/argmax对拍 against the HF
  run (the qwen3_5 template: the per-layer hidden-norm trace + the
  full-vocabulary argmax).
- **Tier 2 — large but shard-loadable on CPU (the 30-80B bf16 band)**:
  the per-layer hidden-norm diff against the HF run over a short real
  sequence (stream the shards — HF's `low_cpu_mem_usage` loads one at a
  time) + the tiny-fixture machinery smoke below. No full real run.
- **Tier 3 — not loadable at all (the 100B+/1T MoE band)**: the
  **tiny random fixture of the same architecture** (tiny dims, the same
  `layer_types`/mechanisms — the `write_fixture` pattern the families
  already ship) runs the ENTIRE machinery mechanically (init, the
  executor, the attention/delta paths) on the dev box; the real
  checkpoint verifies statically (the tensor-name/shape map from its
  index, the config conventions from the modeling source); and a remote
  reference对拍 joins when a hosted run is affordable.

The tier never skips the modeling-source reading (the checklist above) —
the conventions are cheap to get right and expensive to debug.

**Validation attaches to mechanisms, not checkpoints.** The operator/
mechanism catalog carries a validated set (KDA, MLA, the indexer forms,
the gated norms, the rope pairings — each diff'd against a reference
once, when it first landed). A registration reusing ONLY validated
mechanisms needs assembly verification alone — the probes, the naming,
the layer rhythm — no matter how many times those mechanisms recombine.
llama.cpp never runs every added model either; the shape-reuse families
inherit the community's runs, and we inherit our own catalog. The per-
model tiers above price the FIRST instance of a mechanism; every later
instance rides it.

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
| `gemma3.rs` | **Gemma 3 (the multimodal wrapper)** — registered 2.1.1 | the gemma offset-norm machinery with the gemma2/3 deltas: the sandwich residual flow (norm-before-add + the pre/post_feedforward pair), per-head q/k norms (offset flavor), the 6:1 sliding pattern, and the local/global rope split (`rope_local_base_freq`); the tensor prefix is `language_model.model`. Validated compile-level (no local checkpoint yet); native + vulkan. The validation target is **google/gemma-3-12b-it-qat-q4_0-unquantized** (the official QAT release — 12B bf16-equivalent shapes, the q4_0 payload doubles as the FP4 loader's first real checkpoint) |
| `qwen3_5.rs` | **Qwen3.5 (the hybrid linear-attention family)** — registered + real-model-validated 2.1.1 | the 3:1 KDA/full hybrid: causal conv1d → SiLU → the gated delta rule (the dt_bias rides the decay branch only — `g = -exp(A_log)·softplus(a + dt_bias)`, `β = sigmoid(b)`), gated RMSNorm output; the full layers run gated GQA (per-head [value\|gate] q split, the sigmoid gate multiplies the attention OUTPUT), q/k offset norms, and the partial half-split rope (the text mrope reduction). Validated against the 2B checkpoint: the per-layer hidden norms track the HF run within ~1% across all 24 layers, and the full-vocabulary argmax matches (bf16-reference drift makes per-logit bounds meaningless). Qwen3.8 (the second family profile) joins when its checkpoint is local. Native backend; the vulkan/metal rows land with the catalog-dispatch port of the linear path (the op entries already carry the GPU kernels) |
| `qwen2_embedding.rs` | the Qwen embedding family | the mean-pooled sentence vector + `/v1/embeddings` |

The full-wired = the prefix cache + the speculative primitives (the
per-family state as of this writing; the closeout batch tracks the
gaps — see PLAN_REDUCTIONS.md P3.4).

### The 2.1.1 follow-ups (the open tails of the landed work)

- **gemma3**: the real-model validation (download a gemma-3-4b-it
  checkpoint — the multimodal release — run `cheetah init` + the
  generation smoke + the parity fixture); the batched vulkan path gains
  the per-head qk-norm op (it falls back to eager meanwhile).
- **qwen3_5 / qwen3_5_moe**: the vulkan + metal executor rows (the
  linear path's catalog-dispatch port — `conv.causal1d_step` /
  `attn.gated_delta_step` already carry the GPU kernels; the marshaling
  is the work); the **Qwen3.8 second profile** (the 64L / 5120 config —
  joins when its checkpoint is local; the family file + the probes are
  the only work).
- **minicpmo**: Tier 2 validation stays checkpoint-pending — the ~28GB
  bf16 checkpoint exceeds the dev box's memory (the user's call,
  2027-01-02: no real-run); the registration rides on the shared
  modeling source + the Qwen3.6 static tensor map (the shape-identical
  core). A local copy (the NVFP4 community cut at ~8GB would fit) or a
  remote对拍 joins when available.
- **install.ps1**: the full auto-provisioning of MinGW with the pinned
  version + the SHA-256 checksum verify (today: a GNU gcc on PATH
  reroutes to the gnu target; the no-toolchain guidance names the
  checksummed package).
- **The metal row for gemma3/qwen3_5** follows the metal-executor port
  (the mistral/qwen metal template; requires a macOS host to verify).

---

## The quick checklist

- [ ] **The reference modeling source read BEFORE the forward is written**:
      `transformers` ships the authoritative implementation for every
      registered `model_type` (`transformers/models/<type>/modeling_*.py` —
      pick the version matching the checkpoint's `transformers_version`).
      The config.json carries the SHAPES; the modeling source carries the
      MATH CONVENTIONS the config never states — the norm flavor
      (`(1 + w)` vs plain), the gate position (on q vs on the output), which
      branch owns the `dt_bias`, the rope pairing, the delta-rule read
      order. The qwen3_5 session (2027-01-01) spent three hours blind-
      writing these and ten minutes reading them — the rule is now: read
      first, then implement, then diff per-layer against the reference run.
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
