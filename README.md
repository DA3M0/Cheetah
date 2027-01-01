# Cheetah

**Cheetah** is a local language-model CLI and OpenAI-compatible API gateway, written in Rust and C. It runs Safetensors decoder models with a self-describing prepared-model format and **Ant tiered memory** — real page-level VRAM/RAM/Disk control — across two independent backends.

| | |
|---|---|
| 🧠 **Ant tiered memory** | per-tensor VRAM/RAM/Disk residency acting on real pages — idle RSS scales with the plan on a 0.5B model: ~123 MB (16 MB/32 MB, nearly all disk) → ~0.6 GB (RAM-tier 512 MB) → ~1.0 GB full-resident — and climbs slowly to the inference peak from that baseline (vs 2.5 GB untiered) |
| 🚀 **native CPU backend** | mmap-backed BF16 weights, AVX2 SIMD kernels — up to ~14 tok/s on Qwen2-0.5B (Q8; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); chunked prefill runs batched GEMMs (`CHEETAH_PREFILL_CHUNK`), an int8 KV cache by default (`CHEETAH_KV_Q8=0` restores bit-exact f32) cuts cache and prefix-snapshot memory ~4× and speeds attention up (measured: -16% prefill, +13% decode), an LRU KV-prefix cache skips re-prefilling shared history across turns, and serve warms the model up before binding |
| ⚡ **Vulkan backend** | one registration per family on the GPU too; batched decode records a whole decoder layer into one submission (llama/qwen3 when every weight is Ant-VRAM-resident) instead of one submit per operator, and the KV cache is device-resident by default (`CHEETAH_VK_DEVICE_KV=0` restores the host mirror) — appended rows never round-trip through host memory; `CHEETAH_VK_PROFILE=1` prints per-op dispatch/traffic statistics at shutdown |
| 🧩 **declarative model registry** | one registration file per family — architecture, chat template, stop markers, both backends, family constants; build.rs generates the registry, lookups derive from it |
| 🔌 **OpenAI-compatible API** | `/v1/chat/completions` with SSE streaming, tool calls, API keys |
| 🧰 **MCP, both directions** | **Server**: built into `cheetah serve` — the model is exposed at `POST /mcp` for any MCP agent, no flags needed. **Client**: `--mcp-server` / `--mcp-config` connects MCP servers whose tools the model calls in an agentic loop. Guide: [docs/MCP.md](docs/MCP.md) |
| 🛠️ **no GGUF** | Safetensors in, self-describing prepared directory out (`cheetah init`) |

```
                 ┌─────────────────────────────────────────────┐
  CLI / OpenAI ──▶ Engine (chat/serve) ──▶ ModelForward boundary ──▶ ┐
                 └─────────────────────────────────────────────┘      │
                                                                      ▼
                    ┌──────────────────────┬──────────────────────────┐
                    │ native (CPU)         │ Vulkan executor           │
                    │ mmap + Ant tiers     │ Ant GPU buckets       │
                    └──────────────────────┴──────────────────────────┘
```

**Newcomer paths**

- 📖 *I want to read the documentation*: the [wiki](https://github.com/DA3M0/Cheetah/wiki) — the full docs, synced from the repository on every push, searchable and always current. The offline way: everything lives in [`docs/`](#developer-documentation--contributing) inside the clone.
- 👤 *I just want to run a model*: follow the [beginner tutorial](#beginner-tutorial) — five steps, ~10 minutes.
- 🧑‍💻 *I want to contribute*: [CONTRIBUTING.md](CONTRIBUTING.md) → [docs/CODEBASE.md](docs/CODEBASE.md) (repository map) → pick a task in §3.
- 📜 *What changed per version*: [CHANGELOG.md](CHANGELOG.md).
- 🔬 *I want to understand the memory system*: [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md).

**Table of contents** — [Beginner tutorial](#beginner-tutorial) · [Build](#build) · [Chat](#chat) · [Model initialization](#model-initialization) · [Ant memory optimization](#ant-memory-optimization) · [Model inspection](#model-inspection) · [API server](#openai-compatible-api-server) · [Supported models](#supported-models-and-limitations) · [Contributing](#contributing)

Human-readable CLI output uses semantic colors on terminals; colors are disabled for redirected output and when `NO_COLOR` is set. Model text and machine-readable JSON/API responses are never colored.

## Beginner tutorial

This section walks a new user from a clean machine to the first generated response.

**Suggested learning path**

| Time | Goal | Section |
|------|------|---------|
| ~10 min | Build and chat with a real model | this tutorial |
| +15 min | Prepare a model with Ant and watch the tiered-memory banner | [Model initialization](#model-initialization) + [Ant memory optimization](#ant-memory-optimization) |
| +30 min | Serve an OpenAI-compatible endpoint and hit it with curl or the Python client | [API server](#openai-compatible-api-server) |
| First PR | Add a native model family or a kernel tweak | [CONTRIBUTING.md](CONTRIBUTING.md) → [docs/CODEBASE.md](docs/CODEBASE.md) |

### 1. Install Cheetah

**The one-command path (recommended, BETA)** — the installer provisions a minimal
Rust toolchain itself (the rustc + cargo + rust-std component tarballs from
the official dist, no rustup), detects your platform and CPU tier (the
x86_64 extension tiers — AVX2 / AVX-VNNI / AVX-512 / AVX-512-VNNI, highest
first), builds the machine-optimal binary and installs it to `~/.local/bin`.
The only prerequisites: a C compiler and curl or wget.

> **Installer status: beta.** The Linux paths (x86_64 / aarch64) are
> CI-verified on every push; **macOS is structured but not yet verified
> end to end** (the hosted-runner verification is pending — report what
> you hit as an issue), and **Windows has no installer yet** (follow the
> build-from-source path; the guided installer is tracked in issue #16).

```sh
curl -fsSL https://raw.githubusercontent.com/DA3M0/Cheetah/main/install.sh | sh
```

Or from a clone — the same installer, building the checkout:

```sh
git clone https://github.com/DA3M0/cheetah.git
cd cheetah
sh install.sh
```

The knobs (all optional): `CHEETAH_VULKAN=1` builds the Vulkan backend in
(the installer checks for a GLSL compiler + the Vulkan headers and tells
you exactly what to install), `CHEETAH_VERSION` pins the source tag for the
`curl | sh` path (`main` tracks the branch), `CHEETAH_FEATURES="avx512 hub"`
overrides the feature set wholesale, `CHEETAH_RUST_MIRROR` points the
toolchain download at a mirror.

**The manual path** — you need a Rust toolchain (2024 edition or newer), a
C compiler and linker, and Git. On Ubuntu or Debian:

```sh
sudo apt update
sudo apt install -y build-essential git
```

Install Rust via [rustup](https://rustup.rs/) and verify with `rustc --version` and `cargo --version`.

### 2. Build Cheetah

Used the installer? Skip ahead to [3. Get a model](#3-get-a-model).

```sh
git clone https://github.com/DA3M0/cheetah.git
cd cheetah
cargo build --release
```

The first build compiles dependencies and may take a while. When it finishes, the executable is `target/release/cheetah`.

### 3. Get a model

Cheetah runs Safetensors decoder models. The native CPU backend (the default) requires a **prepared model directory** — run `cheetah init` to convert a Hugging Face model into the mmap-friendly format:

```sh
# Download a small Qwen2 model (~1 GB)
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir /tmp/qwen-0.5b

# Prepare it for the native backend
cheetah init /tmp/qwen-0.5b /tmp/qwen-0.5b-prepared

# ── Peak-performance build (recommended for known hardware) ──────────
# The tier features + the native targeting: the whole crate compiles for
# YOUR CPU (the auto-vectorization + the guaranteed instructions). The
# resulting binary requires that CPU. Without the tier features the
# build stays runtime-dispatched (runs everywhere, ~85-95% of peak).
RUSTFLAGS="-C target-cpu=native" cargo build --release --features avx2

# On aarch64 (Apple silicon, Graviton, Ampere): the NEON tier — the bf16
# and int8 dot kernels on the decode hot path; the higher tiers (fp16,
# bf16, dotprod, i8mm) compile the ladder for hardware that has them.
cargo build --release --features neon

# Chat with the prepared model
cheetah /tmp/qwen-0.5b-prepared
```

(No `huggingface-cli`? With the `hub` feature, `cheetah init` downloads
straight from the Hugging Face Hub — no external tooling:

```sh
cargo build --release --features hub
cheetah init --endpoint hf Qwen/Qwen2.5-0.5B-Instruct /tmp/qwen-0.5b-prepared
```

`--endpoint` picks where to download from: `hf` (the default Hub),
`hf-mirror` (the mirror for networks that cannot reach huggingface.co
directly), or any URL. Range-resume + sha256 verification included; the
env forms (`HF_ENDPOINT`, `HF_TOKEN`) still work and lose to the flag.)

The Vulkan backend can also read raw Hugging Face directories directly (set `CHEETAH_DEVICE=vulkan`), but the native backend — which is the default and the fastest CPU path — requires the prepared layout with `.cheetah/weights/` shards and `cheetah_manifest.json`.

GGUF files are not supported; use a Safetensors conversion of the model instead.

### 4. Environment variables

Cheetah reads several environment variables to select the backend and configure memory. These must be **visible to the Cheetah process** — either `export`ed or set inline:

```sh
# Inline (one command only — the variable is gone after the command exits):
CHEETAH_DEVICE=vulkan ./target/release/cheetah /path/to/model

# Export (persists for the entire shell session — all subsequent commands see it):
export CHEETAH_DEVICE=vulkan
./target/release/cheetah /path/to/model
```

> **⚠️ Common pitfall:** writing `CHEETAH_DEVICE=vulkan` on its own line **without `export`** creates a shell variable that child processes cannot see. Cheetah will silently fall back to the default (`cpu`) — no error is printed. Always use `export` or the inline prefix form.

Key variables (full list in [docs/CODEBASE.md](docs/CODEBASE.md) §4):

| Variable | Values | Default |
|----------|--------|---------|
| `CHEETAH_DEVICE` | `cpu` / `vulkan` | `cpu` (native backend) |
| `CHEETAH_QUANT_Q8` | `1` / `0` | `0` (full precision; both backends) — works for EVERY supported model (runtime weight quantization, not a checkpoint format). Measure the quality cost with `cheetah ppl <model> --corpus <text-file>`: run it under `CHEETAH_QUANT_Q8=0` and `=1` and compare the perplexity |
| `CHEETAH_KV_Q8` | `1` / `0` | `1` (int8 KV cache; `0` = bit-exact f32) |
| `CHEETAH_QUANT_Q4` | `1` / `0` | `0` (runtime row-wise int4 — a quarter of the BF16 weight footprint; both backends; quality-check with `cheetah ppl` exactly like Q8) |
| `CHEETAH_PREFILL_CHUNK` | positive integer | `256` (rows per chunked-prefill GEMM batch, native backend) |
| `RUST_LOG` | env-filter | `info` in serve (per-request TTFT/prefill timing on stderr) |
| `CHEETAH_VRAM_POOL_SIZE` | bytes | `838860800` (800 MiB; Vulkan C substrate pool — also bounds the device-resident KV cache; raise it for long contexts on the Vulkan path) |
| `CHEETAH_VK_BATCH` | `1` / `0` | `1` (Vulkan batched decode: one recorded submission per layer when every layer weight is Ant-VRAM-resident; `0` = per-operator eager graph) |
| `CHEETAH_VK_DEVICE_KV` | `1` / `0` | `1` (Vulkan device-resident KV cache: rows append on-device and attention binds the persistent buffers; `0` = legacy host-mirror cache) |
| `CHEETAH_VK_PROFILE` | `1` / `0` | off (print per-op dispatch/submit/byte-traffic/fence-wait statistics at Vulkan shutdown) |
| `CHEETAH_VK_DEVICE` | name substring | unset (first eligible device) — pin a device on multi-GPU hosts: `Intel`, `NVIDIA`, `Radeon`… |

### The distribution philosophy

**Source-first**: the self-compiled build (the tier features +
`-C target-cpu=native`) is the PEAK-performance path — the
machine-targeted compilation beats the generic binaries by ~5-15% (the
kernels are per-function optimized either way; the generic code's
auto-vectorization is the difference). `cargo install` (crates.io,
planned) gives the Rust users the self-compiled performance with the
version-discovery convenience. The pre-built binaries are the deferred
convenience option (the shader-embedding prerequisite noted in the
release-engineering issue).

### Structured output (JSON mode)

With `response_format: {"type": "json_object"}` on
`/v1/chat/completions`, the model's output is guaranteed to be a valid
JSON document — tokens that would break the grammar are masked before
sampling (backend-agnostic: one implementation covers the CPU and Vulkan
backends). `text` is the default; `json_schema` rides a later version.

### Multimodal (image-text) quickstart

Models that declare the vision capability (first: LLaVA-OneVision) accept
image content parts on `/v1/chat/completions` when built with the `image`
feature:

```sh
cargo build --release --features image
cheetah serve /path/to/prepared-llava-model
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "llava",
  "messages": [{"role": "user", "content": [
    {"type": "image_url",
     "image_url": {"url": "data:image/png;base64,<payload>"}},
    {"type": "text", "text": "Describe this picture."}
  ]}]
}'
```

v1 carries one base64 data-URL image per request at the model's declared
base resolution (the vision weights ride the model checkpoint and tier
through Ant like every other unit); http(s) fetches ride the L4 hub later.
Models without the declaration reject image parts with a clean error —
never a silent fallback.

### 5. Run a chat

```sh
cheetah /path/to/prepared-model
```

Then type a message at the `> ` prompt and press Enter. Use `/exit` to quit, `/clear` to reset the conversation, `/save <name>` to save it, and `/help` to list chat commands. Start with a small model and a small context for quick feedback:

```sh
cheetah /path/to/prepared-model --ctx-size 1024 --max-tokens 128
```

### 6. Try the OpenAI-compatible server

```sh
cheetah serve /path/to/prepared-model --port 8080
```

Then send chat completion requests to the local endpoint.

See the rest of this README for build options, generation parameters, context management, Ant memory optimization, model inspection, and the full API reference.

## Build

### Beginner-friendly build guide

The default build uses the CPU backend and is the easiest way to get started. Build commands below are run from a terminal in the repository directory.

#### 1. Install the prerequisites

- **Rust and Cargo:** install the latest stable toolchain with [rustup](https://rustup.rs/). This project uses Rust 2024 edition (Rust 1.85 or newer). Check your installation with `rustc --version` and `cargo --version`.
- **Git:** required to download the source code.
- **A native C compiler and linker:** the build compiles a small C component.

On Ubuntu or Debian, install the native build tools with:

```sh
sudo apt update
sudo apt install -y build-essential git
```

On macOS, install Apple's command-line build tools:

```sh
xcode-select --install
```

On Windows, use **WSL2 with Ubuntu** and follow the Linux instructions inside the WSL terminal. Native Windows builds are not currently documented or verified; the C initialization code uses POSIX APIs.

#### 2. Download the source code

```sh
git clone https://github.com/DA3M0/cheetah.git
cd cheetah
```

If you already have the source code, open a terminal in that directory instead.

#### 3. Build the CPU version

```sh
cargo build --release
```

The first build downloads and compiles Rust dependencies and may take a while. When it finishes successfully, the executable is `target/release/cheetah`. Check that it runs:

```sh
./target/release/cheetah help
```

To start chatting, you also need a prepared model directory:

```sh
./target/release/cheetah init /path/to/hf-model /path/to/prepared-model
./target/release/cheetah /path/to/prepared-model
```

Without `CHEETAH_DEVICE`, Cheetah uses the native CPU backend.

#### Optional: build with the Vulkan backend

The Vulkan backend is the only GPU option. It requires a Vulkan development environment with headers, the loader/runtime, a C compiler, and `glslc`. On Ubuntu or Debian:

```sh
sudo apt install -y build-essential libvulkan-dev glslc
cargo build --release --features vulkan
CHEETAH_DEVICE=vulkan ./target/release/cheetah /path/to/model   # inline = one-shot
```

**Windows native** is also supported for the CPU (native) backend — no
WSL2 needed: install Rust and run `cargo build --release` (MSVC compiles
the C substrate automatically; the platform layer is a single header).
The `vulkan` feature on Windows compiles but has no device validation on
this line yet (a Windows Vulkan GPU has not been in the verification
loop — see the device & driver requirements above).

You also need a Vulkan-capable device and its driver. If `glslc` is not on `PATH`, set `GLSLC` to its executable path before building. Vulkan inference is available for Qwen2, Qwen3, Gemma, Llama, Phi, Mistral, and Mixtral when built with `--features vulkan`; support depends on compatible model configuration and weights. Vulkan builds on platforms other than Linux require a compatible Vulkan SDK and loader.

**Metal (macOS, beta — the `metal` feature):**

```sh
cargo build --release --features metal
```

Metal inference runs the same families on Apple silicon through the native Metal substrate (no SDK install — the MSL compiles at runtime). The Metal capability is beta in 2.1.0: the hosted CI runners' paravirtual GPUs cannot execute compute, so the kernel-execution validation lands with real Apple hardware (the self-hosted runner path); the compile/load layers are CI-proven.

#### Vulkan device & driver requirements

**Hard requirements** (checked at device init with clear errors):

- a Vulkan 1.0+ physical device with a compute queue;
- a `HOST_VISIBLE | HOST_COHERENT` memory heap of at least `CHEETAH_VRAM_POOL_SIZE` (default 800 MiB — this also bounds the device-resident KV cache);
- `maxComputeWorkGroupInvocations ≥ 256` and 16×16 workgroups (the matmul shaders).

**Device selection**: devices are walked in driver enumeration order and the
first one passing all three filters wins — a `HOST_VISIBLE | HOST_COHERENT`
heap large enough for the pool, a compute queue, and (when set) a
case-sensitive `CHEETAH_VK_DEVICE` name-substring match. There is no
discrete-over-integrated preference: on iGPU+dGPU hosts the default may be
the iGPU, so pin one explicitly with `CHEETAH_VK_DEVICE=...`. The chosen
device is announced on stderr at startup
(`cheetah-vulkan: device '...' (API x.y.z, discrete=N)`).

**Minimum driver versions** (per vendor; the batched decode path records multi-dispatch command buffers, which one legacy driver stack is known to mishandle):

| Vendor | Batched decode | Notes |
|--------|----------------|-------|
| Intel (Mesa ANV) | ✅ | Haswell (2013) iGPUs and newer — oldest verified stack, all v1.4 paths green. Mesa's open-source drivers have no EOL cut, so the floor is architectural, not a driver version |
| AMD (Mesa RADV) | expected ✅ | GCN1 (HD 7000) and newer; vanilla SPIR-V 1.0 usage; not vendor-verified yet |
| NVIDIA | expected ✅ on **GTX 10xx (Pascal) and newer, current mainline** | untested on real hardware; the batch-submit pattern is standard usage, so a mainline break is unlikely — but the exact cutoff is unmeasured. Note NVIDIA moves GPU generations to the legacy branch over time (Maxwell/Pascal/Volta end at the 580 branch): re-verify batched decode on a generation's terminal driver before relying on it long-term. The conservative floor for batched decode is therefore **Turing (RTX 20xx) and newer** |
| NVIDIA **470 legacy branch** | ❌ | the terminal branch for Keplar/Maxwell/Volta (GT 6xx/7xx/9xxM-class): segfaults nondeterministically inside `libnvidia-glcore` on ANY batched submission. The eager per-op path (incl. device-resident KV) works and is the supported fallback for these GPUs |
| Lavapipe (software) | ✅ | CI parity device |

**Hardware floor, one line:** batched decode = NVIDIA GTX 10xx+ (conservatively RTX 20xx+), AMD GCN1+, Intel Haswell iGPU+ — i.e. any GPU whose vendor still ships a current driver branch. Older hardware runs the eager per-op path (full features, slower); the CPU backend runs everywhere.

**Verified devices** (full operator parity vs the CPU reference, re-run per release): Intel HD Graphics 4600 (Haswell iGPU) and Lavapipe — both green across the whole v1.4 surface (device-resident KV, batched decode, resident lm_head, GEMV); NVIDIA GT 730M — per-op parity at v1.3.4, re-partially-verified at v1.4.1 (all eager paths incl. device-resident KV, GEMV, quantized formats), batched submissions broken as above. On multi-GPU hosts, pin a device by name substring with `CHEETAH_VK_DEVICE` (e.g. `CHEETAH_VK_DEVICE=Intel`).

On Windows, GPU builds under WSL2 additionally require the relevant GPU and driver support to be available inside WSL; the Linux commands alone do not install or configure that support.

#### Troubleshooting

- If `cargo` or `rustc` is not found, install Rust with rustup and reopen the terminal so its `PATH` changes take effect.
- If the build reports that a C compiler is missing, install the native build tools listed above.
- If the Vulkan build fails, check that the Vulkan SDK, headers, libraries, and runtime/driver are installed. Verify that `glslc` is available or set `GLSLC`.

### Vulkan

The optional Vulkan feature uses native C compute operators for all registered architectures (Qwen2, Llama, Qwen3, Gemma, Mistral, Mixtral, Phi). See the beginner build guide above for the Vulkan build command and prerequisites. The compute shaders are compiled with `glslc`.

**Supported weight precisions:** F32, F16, BF16, **Q8** (row-wise int8, `CHEETAH_QUANT_Q8=1`), **Q6** (row-wise int6, `CHEETAH_QUANT_Q6=1`; native backend) and **Q4** (row-wise int4, `CHEETAH_QUANT_Q4=1`) with per-row f32 scales. Q8 roughly halves the weight footprint compared to BF16; Q6 sits between Q8 and Q4; Q4 quarters it. Mixtral uses the sparse-expert architecture with per-token expert routing (`num_experts_per_tok`). Not every configuration is supported; unavailable devices or model initialization/loading errors report a diagnostic and stop with guidance (there is no silent CPU fallback). An error during active Vulkan inference is returned rather than silently switching devices.

**Ant bucketed residency:** VRAM-tier weights are uploaded once into DEVICE_LOCAL memory (real VRAM); disk-tier weights stream through a HOST_COHERENT pool each step. Ant page-in/evict moves weights between the two buckets. On GPUs with small VRAM, oversized uploads automatically fall back to the streaming path per weight.

**Operator library** (`substrate/shaders/shared_ops.comp`, ops 0–9 plus catalog ops 10–22): rms_norm (op 0), elementwise add/sub (ops 1–2), rotary (op 3), attention (op 4), silu_mul (op 5), gelu_mul — exact + tanh (op 6), layer_norm (op 7), embedding_gather (op 8), bias_add (op 9); catalog codes 10–22 cover activations, elementwise binops, extra norms, the stateful gated-delta step (op 17), reductions — sum/mean/max/argmax over one axis of a row-major buffer (op 18), the Q8-KV attention pair (ops 20–21), and the sequence-pooling gather (op 22). Dedicated matmul pipelines for f32, bf16, f16, q8, and q4.

Compiled shader paths can be overridden per operator:

| Shader | Override variable | Default |
|--------|-------------------|---------|
| f32 matmul | `CHEETAH_MATMUL_SPV` | embedded at build time |
| bf16 matmul | `CHEETAH_MATMUL_BF16_SPV` | embedded at build time |
| q8 matmul | `CHEETAH_MATMUL_Q8_SPV` | embedded at build time |
| shared ops (10 ops) | `CHEETAH_QWEN_OPS_SPV` | embedded at build time |

Vulkan operator tests that exercise a real device are ignored by default and require a Vulkan compute device and `glslc`:

```sh
cargo test --features vulkan
cargo test --features vulkan qwen_operators_match_cpu_reference -- --ignored --nocapture
```

## Chat

```sh
# Interactive chat with a prepared model directory
cheetah /path/to/prepared-model

# Chat using a Safetensors file (Vulkan backend only)
CHEETAH_DEVICE=vulkan cheetah /path/to/model/model.safetensors

# Configure generation
cheetah /path/to/prepared-model --threads 8 --max-tokens 128
cheetah /path/to/prepared-model --temperature 0.7 --top-k 50 --seed 42
cheetah /path/to/prepared-model --system "You are a concise assistant."
```

| Option | Default | Description |
| --- | --- | --- |
| `--threads N` | Physical core count | CPU inference thread count |
| `--max-tokens N` | 256 | Maximum generated tokens per turn |
| `--ctx-size N` | 8192 | Context window size in tokens |
| `--temperature F` | 0 | Sampling temperature; `0` uses deterministic greedy decoding |
| `--top-p F` | 0.9 | Nucleus sampling threshold; used when temperature is greater than zero |
| `--top-k N` | Disabled | Limit **sampling** to the top K candidates (0 disables; unrelated to MoE expert routing, which is model-configured) |
| `--repeat-penalty F` | 1 (disabled) | Repetition penalty |
| `--seed N` | Random | Seed for reproducible sampling |
| `--system "..."` | Built-in concise assistant prompt | System prompt, injected at the beginning of the conversation |
| `--context <name>` | None | Restore a saved conversation |
| `--context-dir <path>` | Platform application-data directory | Override context archive storage |
| `--mcp-server name=cmd [args...]` | None | Connect one MCP stdio server; its tools are offered to the model and executed server-side in the agentic loop (repeatable) |
| `--mcp-config <path>` | None | JSON file: `{servers: [{name, command, args: [...]}]}` (once); see [docs/MCP.md](docs/MCP.md) |

After each reply, interactive chat displays the number of generated tokens, the decoding speed in tokens per second, and the prefill window (prompt tokens and wall time). The speed excludes prompt prefill and queueing; it is unavailable when no tokens are generated.

At the chat prompt, use `/exit` or `/quit` to leave, `/clear` to reset the conversation, `/save <name>` to save it, and `/help` to list chat commands. `Ctrl-C` interrupts the current generation; `Ctrl-D` exits.

### Context management

Restore a saved conversation by passing the same model and context name:

```sh
cheetah /path/to/prepared-model --context work
cheetah context list
cheetah context delete work
```

Contexts preserve the conversation and inference settings. The model path and explicitly supplied settings must be compatible with the saved context. `--context-dir <path>` can be used with chat and context-management commands to choose a different storage directory. The default location is platform-specific: `$XDG_DATA_HOME/cheetah/contexts` (or `~/.local/share/cheetah/contexts`) on Linux, `~/Library/Application Support/cheetah/contexts` on macOS, and `%LOCALAPPDATA%\cheetah\contexts` on Windows.

## Model initialization

`cheetah init` prepares a Hugging Face model directory for static, mmap-friendly loading. It recursively scans Safetensors weights, writes aligned per-layer shards below `.cheetah/weights/`, and emits `cheetah_manifest.json`. A missing `config.json` can be inferred; tokenizer files are copied when present. The source directory is not modified. `prepare` is an alias for `init`.

```sh
cheetah init /path/to/hf-model /path/to/prepared-model
cheetah inspect /path/to/prepared-model
```

The destination is generated model data: initialization replaces unsharded Safetensors weight files there and manages stale generated shards.

## Ant memory optimization

Ant is Cheetah's fine-grained model memory optimization for local inference. After `cheetah init`, Safetensors weights are split into atomic units (one per tensor), and each unit is assigned a residency tier:

- **VRAM (tier 0):** hot resident — pages stay faulted in.
- **RAM (tier 1):** resident — pages stay faulted in.
- **Disk (tier 2):** cold — pages dropped with `madvise(DONTNEED)` and streamed back in per step.

Set `export CHEETAH_QUANT_Q8=1` (or inline `CHEETAH_QUANT_Q8=1 cheetah ...`) to quantize linear projections to row-wise int8 on both backends (roughly half the weight footprint; norms, biases and embeddings stay in original precision; the native backend quantizes at first use and releases the source pages). The native KV cache is int8 by default (one scale per `(position, kv_head)`, about a quarter of the f32 cache bytes, with prefix-cache snapshots kept in the same quantized form; measured faster attention too). Set `CHEETAH_KV_Q8=0` when bit-exact f32 cache parity matters.

On the default CPU path (the native backend), tiers act on **real memory pages**: a disk-tier unit contributes ~0 resident bytes, and the OS page cache absorbs re-reads. Memory is not a single steady number — RSS sits at an idle baseline and **climbs slowly during inference** as the KV cache, the prefix-cache snapshot and per-chunk working sets accumulate. Measured on qwen-0.5b (serve, ~1.4k-token prompt, post-warmup):

| Ant plan | idle RSS | inference peak | after request |
|----------|----------|----------------|---------------|
| tiered (16 MB VRAM / 32 MB RAM, rest disk) | **123 MB** (vs 2,497 MB pre-tiering) | **~220 MB** | ~210 MB |
| RAM-tier plan (16 MB VRAM / 512 MB RAM, rest disk) | **~603 MB** | **~735 MB** | ~689 MB |
| **default** — full-resident (8 GiB/16 GiB budgets; measured both via a model preset and with no preset file — identical) | **~1.0 GB** | **~1.12 GB** | ~1.10 GB |

Ant is **enabled by default** (`AntSettings::default()`: 8 GiB/16 GiB budgets, full-resident plan for models that fit); a model-dir preset overrides the budgets, CLI flags override the preset. Idle RSS tracks the residency plan — VRAM- and RAM-tier units are resident and count toward it (idle ≈ resident bytes + ~70 MB runtime), disk-tier units contribute ~0 until touched.

The startup RSS timeline has four phases (sampled at 0.2 s on qwen-0.5b): process spawn ~24 MB → **load window ~50–62 MB** (weights mmap'd but untouched — the disk-tier "cold" shape; transient, before the first request is accepted) → warmup forward faults everything in → **idle baseline** (1017 MB full-resident / 123 MB tiered), which stays flat when idle (200 s sampled, no pressure — clean pages are kernel-reclaimable and re-fault from page cache, so a memory-pressured host can decay it). Inference then climbs slowly from that baseline. Note the warmup raises the full-resident idle baseline from the ~50–62 MB load shape to the resident size — that is the TTFT-vs-idle-RAM trade; tiered plans keep their small idle either way (warmup's transient peaks are released per layer).

Ant configures itself: `cheetah init` resolves the automatic plan (default budgets: VRAM pool 8 GiB, RAM budget 16 GiB) and writes the preset file — there are no Ant command-line flags. A hand-tuned `cheetah_ant_settings.json` in the model directory is honored as data.

### Interactive Ant preset

The interactive preset wizard was removed in v1.3.3: `cheetah init` auto-configures Ant (writes `cheetah_ant_settings.json` with the automatic full-resident-when-it-fits plan), and chat/serve load that preset. To customize, edit the preset file directly — it is plain JSON and stays the single source of truth.

### Backend landscape

| Device | Backend | Notes |
|--------|---------|-------|
| `CHEETAH_DEVICE=cpu` (default) | native mmap backend (Qwen2, Llama, Qwen3, Mixtral MoE, Mistral, Gemma, Phi) | Ant-tiered, SIMD kernels; requires a prepared model directory (`cheetah init`); architectures without a native backend report guidance |
| `CHEETAH_DEVICE=vulkan` | independent Vulkan executor (`--features vulkan`) | Ant bucketed residency (VRAM/streams); Q8 quantization; device-resident KV + batched decode + GEMV — minimum driver per vendor table in the Vulkan section (NVIDIA 470 legacy branch unsupported for batched decode) |

The Ant topology declares the memory ladder in `cheetah_ant_settings.json`
(`"topology"`): `discrete_gpu` is the default and always executes;
`unified` executes under the `ant-uma` capability (`--features ant-uma`,
2.1.0 beta — on a unified-memory Mac such as Apple Silicon the host RAM IS
the GPU-accessible pool, so the Resident tier maps the unified affinity
directly); a declared-but-unexecutable topology refuses loudly with the
capability named rather than silently falling back (see
[docs/CAPABILITIES.md](docs/CAPABILITIES.md) §6).

The startup banner prints the backend capability list per architecture (`backends: native, vulkan`) and the resolved device (`device: native-cpu` / `device: Vulkan`). If the device does not match your expectation, check that `CHEETAH_DEVICE` is exported — an unexported variable silently falls back to the default. The OpenAI-compatible server resolves Ant from the model's preset file like chat; generation requests may additionally pass a `resident_units` override list.

### Developer documentation & contributing

The documentation lives in two forms with one source: the [wiki](https://github.com/DA3M0/Cheetah/wiki) is the browsable view (synced from this repository on every push), and the files below are the **offline source of truth** — they version with the code and travel with every clone.

- [CONTRIBUTING.md](CONTRIBUTING.md) — start here: build/test commands, step-by-step contribution workflows, the debugging toolbox, and the error-message cheat sheet.
- [docs/CODEBASE.md](docs/CODEBASE.md) — repository map: every file's role, request data flows, module index, environment surface, test matrix, and the invariants that must not break.
- [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) — Ant memory manager and the native backend: file formats, the parameter-resolution chain, the residency planner, page-level tier control, SIMD kernels, the comparison-test infrastructure, and the add-a-family checklist.
- [docs/REGISTRY.md](docs/REGISTRY.md) — the model resolution layer: architecture → chat template / backend capability / family constants, backend selection, and how to add an architecture, family, or backend.
- [docs/MCP.md](docs/MCP.md) — MCP, both directions: the built-in `POST /mcp` server endpoint, client configuration, the agentic loop, streaming hold-back, and testing.
- [docs/REDUCTIONS_VALIDATION.md](docs/REDUCTIONS_VALIDATION.md) — reduction operators vs the PyTorch reference: fixture method, deviation tables (max/argmax bit-exact; sum/mean at f32 rounding noise), and reproduction steps.
- [docs/PARITY.md](docs/PARITY.md) — the HF-reference parity harness: the tiny-fixture generator, the committed references, the precision contract (2.4e-7 measured vs PyTorch), and the envelopes.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — cheetah vs llama.cpp: the benchmark protocol, the ratio tables (the CPU/Vulkan/memory-limits), and the findings ledger.
- [docs/CAPABILITIES.md](docs/CAPABILITIES.md) — the capability-feature system: the per-domain architecture (image today; audio/video as the 2.0 lanes) and the policy.
- [docs/MODEL_REGISTRATION.md](docs/MODEL_REGISTRATION.md) — registering a model family, step by step: the shape classification, the three registration tiers, the fused-checkpoint handling, and the validation workflow.
- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) — coding conventions and the complete per-function reference (every function in the codebase, analyzed).

## Model inspection

```sh
cheetah formats
cheetah inspect /path/to/model
cheetah inspect /path/to/model/model.safetensors --all
cheetah inspect /path/to/model/model.safetensors --json --output report.json
```

`load` is a compatibility alias for `inspect`. Inspection supports Safetensors files and model directories, reports model/tensor metadata, and validates file headers and tensor data ranges. By default, at most 20 tensors are shown; `--all` shows every tensor. `--output` overwrites the specified report file and suppresses terminal output.

## OpenAI-compatible API server

Start a server with a prepared model path, or resolve a model by name under `--model-dir`:

```sh
cheetah serve /path/to/prepared-model --host 127.0.0.1 --port 8080

# Resolve "qwen" in ./models and generate an API key
cheetah serve qwen --model-dir ./models --port 8080 --generate-key
```

The service prints its URL and, when enabled, its API key at startup. Press `Ctrl-C` to stop it.

| Option | Default | Description |
| --- | --- | --- |
| `<name-or-path>` | Required | Model name or Safetensors model path |
| `--model <name-or-path>` | Not applicable | Compatibility syntax for supplying the model |
| `--model-dir <directory>` | `.` | Directory searched when a model name is used |
| `--host <address>` | `127.0.0.1` | Listening address |
| `--port <port>` | 8080 | Listening port; `0` selects an available port |
| `--max-concurrent-generations N` | 1 | Maximum simultaneous inference requests |
| `--generate-key` | Disabled | Generate and print an API key |
| `--api-key <KEY>` | None | Set an API key; mutually exclusive with `--generate-key` |
| `--mcp-server name=cmd [args...]` | None | Connect one MCP stdio server; its tools join every request and execute server-side (repeatable) |
| `--mcp-config <path>` | None | JSON file: `{servers: [{name, command, args: [...]}]}` (once) |

`POST /mcp` exposes the model **as** an MCP server for agents on the same HTTP server (see [docs/MCP.md](docs/MCP.md) §1) — one JSON-RPC 2.0 message per request (`initialize`, `tools/list`, `tools/call` with `chat_generate`/`model_info`), sharing the OpenAI endpoints' auth and FIFO generation queue.
Chat options can also be supplied to `serve` to set generation defaults. Without authentication, the server refuses non-loopback listen addresses. Requests other than `GET /health` require `Authorization: Bearer <key>`.

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Chat completions, including SSE streaming with `stream: true` |
| `POST` | `/v1/completions` | Non-streaming text completion; the prompt is treated as one user message |
| `POST` | `/mcp` | MCP JSON-RPC 2.0 server endpoint (`initialize`, `tools/list`, `tools/call` with `chat_generate`/`model_info`); see [docs/MCP.md](docs/MCP.md) §1 |
| `GET` | `/v1/models` | List the loaded model |
| `GET` | `/v1/models/:id` | Get the loaded model |
| `GET` | `/health` | Health check; no authentication required |

Example requests:

```sh
curl http://localhost:8080/v1/models \
  -H "Authorization: Bearer YOUR_API_KEY"

curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'

curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

The standard OpenAI Python client can use the local server by setting `base_url`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="YOUR_API_KEY",
)

response = client.chat.completions.create(
    model="qwen-0.5b",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=128,
)
print(response.choices[0].message.content)
```

The chat endpoint accepts `model`, `messages`, `stream`, `temperature`, `top_p`, `top_k`, `max_tokens` or `max_completion_tokens`, `stop`, `seed`, `n` (only `1`), `tools`, and `tool_choice`. Supported roles are `system`, `developer` (mapped to system), `user`, `assistant`, and `tool`. Tool-call handling depends on where the tool lives: calls to **MCP-configured tools execute server-side** in the agentic loop (the answer incorporates their results), while **client-declared tool calls are returned to the client** in the OpenAI `tool_calls` shape for client-side execution. See [docs/MCP.md](docs/MCP.md). The text-completion endpoint supports `prompt`, `stream` (streaming is not supported), `temperature`, `top_p`, `max_tokens`, `stop`, `seed`, and `echo` (not currently supported).

Speculative decoding (beta, the `speculative` capability — `cargo build --features speculative`) takes a draft (`--draft`, a smaller sibling) or a trained draft head (`CHEETAH_DRAFT_HEAD`, 2.0 — self-trained via `scripts/train_draft_head.py`, the trained checkpoints live in [cheetah-heads](https://github.com/DA3M0/cheetah-heads/releases)), verifying every proposal against the target in one batched forward (lossless — the verify alone decides what ships, so a garbage head degrades to the plain loop's output). Default builds carry neither path: `--draft` / `CHEETAH_DRAFT_HEAD` error cleanly with "the speculative capability (beta) is not compiled in" rather than silently falling back. The server loads one primary model plus optional `--extra-model` tenants (2.0): requests route by the OpenAI `model` field, each tenant holding a deterministic Ant budget share, and the residents' sum can never exceed the machine. Generation requests are queued in arrival order, with concurrency limited by `--max-concurrent-generations`; raising the limit may increase memory use. `POST /v1/embeddings` serves the embedding-model registrations (v1.5.2), `POST /v1/rerank` scores document relevance against a query for reranker-trained decoders such as Qwen3-Reranker (2.0) and image content parts serve the declared vision models (v1.5.1). The LoRA loop completes (2.1.0): `cheetah merge <model-dir> --lora <adapter-dir> -o <dir>` bakes the adapter into a COPY of the prepared model — the merged tensors keep their exact shapes (the shard layout survives, only the adapted units' byte ranges change), so the output loads as a standalone model directory with no adapter attached, in any engine. Runtime tenant management (2.1.0): `POST /v1/tenants` loads another model into the running server (the same Ant admission — the residents' sum can never exceed the machine), `DELETE /v1/tenants/{id}` unloads it (in-flight requests drain; the primary tenant is the default route and refuses), and `GET /v1/tenants` lists the tenants with their backends. Audio and video endpoints are not supported.

## Supported models and limitations

- **Inference:** Safetensors **decoder-only** models — Cheetah runs causal,
  autoregressive decoder architectures; encoder or encoder–decoder models
  (BERT/T5-style bidirectional attention, cross-attention) are out of scope
  by design. **Text-only is the default posture; image-text is an optional
  declared capability** landing as the `image` feature in v1.5
  (LLaVA-OneVision family first — see [docs/CAPABILITIES.md](docs/CAPABILITIES.md)), with
  audio/video as future declared domains. Supported families: Qwen2, Llama, Qwen3, Qwen3-MoE, the Qwen2 embedding family (mean-pooled text embeddings), Mixtral (native CPU backend, Ant-tiered; Mixtral and Qwen3-MoE are mixture-of-experts with per-token expert routing via `num_experts_per_tok`), plus the dense delta families Mistral / Mistral-Nemo (decoding-time sliding window), Gemma (offset norms, sqrt(hidden) embedding scale, GeGLU), and Phi (biased LayerNorms, parallel residual, fused projections, partial rotary). Every family also runs on the independent Vulkan executor with F32, F16, BF16, Q8 (row-wise int8) or Q4 (row-wise int4) weights, subject to model configuration compatibility.
- **Inspection and preparation:** Safetensors model directories and weight files.
- **Not supported:** encoder or encoder–decoder architectures (BERT/T5-style), GGUF inference, ONNX, and PyTorch `.bin`/pickle inference. Cheetah's `formats` command lists its supported inputs. Multimodal model inputs arrive as the `image` capability feature in v1.5 (see [docs/CAPABILITIES.md](docs/CAPABILITIES.md)); audio/video follow as future declared domains. Also not supported by policy: a CUDA backend — Vulkan and Metal are the GPU strategies (macOS and Windows/Linux respectively).

Model inference requires enough system or GPU memory for the weights, context, and generated output. Actual performance depends on model size, backend, and hardware.

## Contributing

Contributions are welcome — the codebase is structured so the common tasks are mechanical:

- **Add a native model family** (highest value): add a registration file in `src/chat/registrations/` (build.rs picks it up and regenerates the registry) that declares the family's capability **and implements its `ModelForward` assembly** — the layer stacking composes the shared `OpsToolbox` ops, so a new shape is new composition, not core-code changes. Extend the native forward-parity tests. Step-by-step: [docs/REGISTRY.md](docs/REGISTRY.md) §4 and [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) §11. Reference files: llama (baseline), qwen3 (per-head q/k RMSNorm), mistral (sliding window), gemma (offset norms + embedding scale + GeGLU), phi (LayerNorm + parallel residual + fused projections), mixtral (sparse MoE).
- **Kernels / memory control**: the compute hot paths are the fused BF16 gemv (decode) and the blocked multi-token GEMM (chunked prefill) in `src/chat/native/ops.rs` — the OpsToolbox module (AVX2 intrinsics with a portable fallback; `native/kernels.rs` re-exports it for compatibility); Ant page control lives in `native/store.rs`. Isolation tests and the native forward-parity checks guard correctness.
- **Server / CLI work**: `src/serve/` and `src/cli.rs` are self-contained.

Start with [CONTRIBUTING.md](CONTRIBUTING.md) (workflows, debugging toolbox, error-message cheat sheet, review checklist) and the [repository map](docs/CODEBASE.md). Model-specific Vulkan compute shaders (optional `src/chat/registrations/<name>.comp`) are discovered at build time and exposed through the generated shader registry.

## FAQ

**Which backend runs on my machine?**
`cpu` (default) → the native backend for architecture-resolved families (Qwen2, Llama, Qwen3, Mixtral, Mistral, Gemma, Phi); `vulkan` → the independent executor (requires `--features vulkan` build). The startup banner prints `backends: ...` for the loaded architecture.

**Why did I get "no native CPU backend available"?**
That architecture has no native implementation yet. Use `CHEETAH_DEVICE=vulkan` (independent executor), or contribute the family — see [Contributing](#contributing) below.

**Why is the model directory missing `config.json` after `cheetah init`?**
It is not required: init snapshots the model parameters into `cheetah_manifest.json`, and loading falls back to that snapshot (plus registered family defaults) when the file is absent.

**My model loads but outputs look wrong.**
Run the native backend tests (`cargo test native_`) — if the backend tests pass but your model misbehaves, the issue is likely a config/manifest mismatch rather than the kernels; check the manifest's `*_source` annotations.

**Do I need a GPU?**
No — the native CPU path is the primary backend and needs no GPU. The Vulkan backend can use a GPU but keeps weights in host memory (HOST_COHERENT design); on small models the native CPU path is often faster.

**How do I enable Q8 quantization?**
For weights, set `CHEETAH_QUANT_Q8=1` before starting. **Every supported model** can run this way — Q8 is a runtime compute mode, not a checkpoint format: linear projections are quantized to row-wise int8 at first use (once per process — the quantized buffers persist across generations; roughly half the weight footprint; norms, biases and embeddings stay in original precision), on both the Vulkan and native CPU backends. Prefill runs a batched int8 GEMM (v1.3.4) that measures FASTER than bf16 (1.75–1.9× on the reference models, 2026-12-18 re-run of docs/BENCHMARKS.md), and decode — which is memory-bandwidth-bound — speeds up with the halved weight bytes: same-window interleaved A/B on the reference model measured identical greedy output at **~2× decode rate** under desktop memory load (+14% on a quiet machine; the gain scales with bandwidth contention). Norms, biases and embeddings stay in full precision. The native KV cache is int8 by default: key/value rows are int8 codes with per-head scales (~4× smaller cache and prefix snapshots), at a small loss of attention precision; `CHEETAH_KV_Q8=0` restores f32.

**Why does CHEETAH_DEVICE=VULKAN (uppercase) fail?**
Older builds used case-sensitive device lookup. This was fixed — all casing now works (`vulkan`, `VULKAN`, `Vulkan`). If you still see `Unsupported CHEETAH_DEVICE`, rebuild from the latest code.


## License

Cheetah is distributed under the [Apache-2.0](LICENSE) license.

**Third-party code:** the Windows directory shim (`substrate/platform/dirent.h`) is
vendored from [tronkko/dirent](https://github.com/tronkko/dirent)
(© Toni Ronkko, MIT license — the full license text lives in the file's
header).
