# Contributing to Cheetah

This guide gets a new contributor from clone to first contribution. The deep
technical guides are [docs/CODEBASE.md](docs/CODEBASE.md) (repository map),
[docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) (memory manager + native backend),
and [docs/REGISTRY.md](docs/REGISTRY.md) (model resolution layer).

---


## The issue-driven workflow (bugs and plans are public)

Bugs and feature plans are tracked as GitHub issues — we file them for
ourselves too, so the roadmap and the known problems are visible to
everyone. Plans live in two tiers: the deep design notes are local, the
issue carries the full self-contained scope (an outsider needs nothing
else). Scope note: the current issue set carries the roadmap through the
2.0 series; the maintainers do not self-file issues beyond it — external
bug reports are always welcome as issues, and post-2.0 planning lives in
the developer documentation instead.

## The contribution ladder

The contribution difficulty is tiered by design — pick the rung that
matches what you want to touch:

- **accessible**: usage bug reports (with repro steps), hardware reports
  (your device + the env-gated test results — invaluable), docs;
- **moderate**: a model-family registration (the declarative pattern is
  documented; the invariant tests and the four-combination CI guard it) —
  the step-by-step guide: [docs/MODEL_REGISTRATION.md](docs/MODEL_REGISTRATION.md);
- **the hard core**: SIMD kernels, the Vulkan C substrate, the Ant page
  tiering, the precision matrix — these carry bit-exact contracts and a
  zero-warning standard across four feature combinations; a PR here
  needs the contracts understood, and the contracts will verify it
  either way.

When in doubt, open an issue first — the triage will point at the right
rung.

## 1. Quick start

```sh
# Build (native backend; no GPU needed)
cargo build --release

# Run the full test suite (self-contained; no model downloads)
cargo test -- --test-threads=4

# Contributor tooling (the parity fixture generators): scripts/parity/ —
# see scripts/README.md and docs/PARITY.md

# Try it end to end — init auto-configures Ant (writes the preset file),
# chat needs no flags
./target/release/cheetah init <hf-model-dir> /tmp/my-model
printf "hi\n/quit\n" | ./target/release/cheetah chat /tmp/my-model --max-tokens 24
```

Feature builds:

```sh
cargo build --release --features vulkan   # needs glslc (Vulkan shader compilation)
cargo build --release --features metal    # macOS only
# Compile-time CPU feature tiers (opt-in; the binary then requires a CPU
# with the feature): avx2 < avx512 < avx512-vnni — 512-bit kernel variants
# light up under avx512 and above
cargo build --release --features avx2
cargo build --release --features avx512
cargo build --release --features avx512-vnni
```

Device selection is `CHEETAH_DEVICE` (`cpu` default → native; `vulkan` → the
independent executor; `metal` → the Metal executor on macOS). See
[docs/CODEBASE.md](docs/CODEBASE.md) §4 for the full environment surface.

---

## 2. Where to look for what

| Task / question | Document |
|-----------------|----------|
| "Where does X live in the code?" | [docs/CODEBASE.md](docs/CODEBASE.md) (§1 tree, §2 flows, §3 module index) |
| "How do Ant tiers actually free memory?" | [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) §7 |
| "How do model parameters resolve without a complete directory?" | [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) §4 |
| "How do I add a model / add a backend?" | [docs/REGISTRY.md](docs/REGISTRY.md) §4 |
| "Which backend runs on this machine and why?" | [docs/REGISTRY.md](docs/REGISTRY.md) §2 |
| "The logits look wrong / numerics diverge" | [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) §9 (comparison harness + isolation tests) |
| "How do I benchmark honestly?" | [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) §10 + lesson 2 |

---

## 3. Common contributions, step by step

### 3.1 Add a native model family (the highest-value contribution)

Full checklist: [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) §11 and
[docs/REGISTRY.md](docs/REGISTRY.md) §4.2. Short form:

> Cheetah is decoder-only and text-only by design: new families must be
> causal, autoregressive decoder stacks over plain text.
> Encoder/encoder–decoder architectures and multimodal inputs are out of
> scope.

1. Implement the forward deltas in the shared native runner
   (`src/chat/native/decoder.rs`) — usually nothing: the `DenseFeatures`
   flags cover all published dense deltas, config accessors fall back to the
   nested `text_config` for VL wrappers, and optional units are detected via
   `store.contains`, so families with missing pieces (biases, q/k norms,
   separate lm_head) need no fork.
2. **Add the registration file** `src/chat/registrations/<family>.rs`
   (copy the closest existing one): architectures, chat template, stop
   markers, both backend loaders, family constants (including `unit_prefix`
   — `"model"`, or `"model.language_model"` for VL wrappers) + the
   published-size profile table. build.rs regenerates the registry — no
   table edits.
3. Extend the forward/native tests for any structural deltas and add
   forward-parity tests.
4. The backend capability tests read the generated registry — they only need
   updating when the family introduces a new backend kind.
5. Acceptance: forward output agrees with the reference before the family is
   announced, and a real prepared model (when available) loads end to end.

Reference migrations to copy from: llama (optional bias, untied lm_head),
qwen3 (per-head q/k RMSNorm), mistral (sliding window), gemma (offset norms +
embedding scale + GeGLU), phi (LayerNorm + parallel residual + fused
projections).

### 3.2 Touch the kernels or memory control

- Every bit-math change needs the kernel isolation tests to pass
  (`dot_row_bf16_fused_matches_dequant_dot`, the 896-lane full-width test,
  the `q4_gemm_matches_per_token_gemv_bit_exact` batched-Q4 test) AND
  a native forward-parity run — see the acc-mapping bug history in
  [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md) §9. The 512-bit kernel variants
  (under the `avx512`/`avx512-vnni` features) carry their own self-gating
  tests — they only execute on AVX-512 hardware and have NOT been validated
  on real AVX-512 hardware yet (one pairing bug was caught by inspection).
- Quantized formats ride the precision registry: the q8/q4 batched
  multi-token GEMM operators (`gemm_q8`/`gemm_q4`) live in
  `src/chat/native/ops.rs` and are wired through `NativeOps.gemm` — a new
  quantized format should wire the same pair (gemv + batched gemm).
- Anything that changes what stays resident must keep the Ant contract:
  disk-tier pages are dropped every step (invariant 3 in
  [docs/CODEBASE.md](docs/CODEBASE.md) §6).

### 3.3 Server / CLI work

`serve/` and `cli.rs` are self-contained. Ant has no CLI flags (removed in
v1.3.3): `cheetah init` writes the preset file automatically and
`resolve_ant_settings` (main.rs) resolves preset-file-first for both chat
and serve. Backend-selection-facing CLI changes belong in `cli.rs` so the
subcommands keep one syntax.

---

## 4. Debugging toolbox

### 4.1 Startup diagnostics

The banner and logs answer most "which path am I on" questions:

```
device:        native-cpu          ← backend actually selected
backends:      native, vulkan      ← what the registration declares for this architecture
ant layers:    0 full-vram, 24 partial, 0 ram, 0 disk
ant swap:      10 queued for VRAM promotion, 0 evicted at load
cheetah-vulkan: device '...' (API ..., discrete=N)   ← vulkan builds only
```

### 4.2 Environment knobs

> **⚠️ These must be `export`ed or set inline** (`VAR=value command`). A bare `VAR=value` on its own line creates a shell variable invisible to Cheetah.

| Variable | Use when |
|----------|----------|
| `CHEETAH_DEVICE=cpu\|vulkan` | force a device path (the GPU strategy is Vulkan-only) |
| `CHEETAH_NATIVE=0` | policy testing: skip native selection (expect the guidance error) |
| `CHEETAH_VRAM_POOL_SIZE=<bytes>` | Vulkan allocator pool size |
| `GLSLC=<path>` | nonstandard shader compiler location |

### 4.3 Known error messages → causes

| Error | Cause | Fix |
|-------|-------|-----|
| `Architecture 'X' has no native CPU backend available...` | the architecture has no native implementation yet | run it on Vulkan (`CHEETAH_DEVICE=vulkan`), or contribute the family (§3.1) |
| `cannot determine the attention head layout for hidden size N` | neither config.json nor the family profile covers this size | provide config.json, or add the profile row to the family table |
| `Invalid model configuration: missing field ...` (synth path) | family `extra_config_json` lacks a field the family profile covers | extend the family's `extra_config_json` |
| `Native backend: unknown unit '...'` | the runner requested a unit the family does not carry | make the unit optional (bias/qk-norm pattern) or fix the name |
| `neither tied embeddings nor a separate 'lm_head.weight' tensor` | the config's `tie_word_embeddings` contradicts the units manifest | fix the config or the manifest (re-run `cheetah init`) |
| `no Vulkan device has a compute queue and a sufficiently large ... heap` | no ICD satisfies the pool requirement | install a driver/ICD, or lower `CHEETAH_VRAM_POOL_SIZE` |
| segfault inside `libnvidia-glcore` during Vulkan decode | the NVIDIA 470 legacy branch (Keplar and older) cannot execute the batch-submit pattern | upgrade past the 470 legacy branch, or pin another device with `CHEETAH_VK_DEVICE` (eager per-op paths still run on 470, unsupported) |
| `Failed to read .../config.json ... manifest snapshot is missing '...'` | directory was never `cheetah init`-ed | run `cheetah init` |

---

## CI

Every push and pull request runs the test suite on GitHub Actions
(`.github/workflows/ci.yml`): the default-features gate, the Vulkan feature
against the lavapipe software device (glslc from the LunarG SDK), the CPU
feature-tier compile gates plus the AVX-512/VNNI kernel tests when the
runner CPU supports them, and an exploratory macOS run. CI is a second
hardware-validation lane: the AVX-512/VNNI kernel tests execute on runner
CPUs that carry those features (the dev fleet has no AVX-512 machine).

---

## 5. Conventions

- **Comments**: implementation comments are English; user-facing strings and
  some section comments are bilingual (EN + 中文) — follow the file's existing
  style.
- **Errors are sentences**, not codes: `"Native backend: cannot determine ..."`,
  and retirement/guidance messages always name the alternative
  (`use CHEETAH_DEVICE=vulkan ...`).
- **Capability is declarative**: each family's capability lives in a
  `src/chat/registrations/<family>.rs` file (`&'static` constants —
  fn pointers, `&'static` slices); build.rs generates `REGISTRY` and every
  runtime lookup derives from it.
- **Tests**: any behavioral change ships with a test; numerics changes ship
  with a forward-parity test; backend capability changes update the capability
  tests.
- **Performance claims** require a fresh release build and a like-for-like
  baseline (same token count, same stop behavior) — see the stale-binary and
  9-vs-24-token measurement traps in [docs/ANT_MEMORY.md](docs/ANT_MEMORY.md).
- **Commit style**: short imperative subjects, historically `ant patch-N` /
  `update create` for the memory-manager line; group related work into one
  patch with the tests included.

---

## 6. Contribution review checklist

Before opening a change, verify:

- [ ] `cargo build` + `cargo test` clean (default features)
- [ ] `cargo test --features vulkan` clean if `src/chat/vulkan/`,
      `registry.rs`, or shader-adjacent code changed
- [ ] New native paths: comparison test added and passing (<1e-3)
- [ ] Ant-touching changes: tier invariants hold
      ([docs/CODEBASE.md](docs/CODEBASE.md) §6)
- [ ] Docs updated: REGISTRY.md §4 (registration files), ANT_MEMORY.md
      §10 (performance history), CODEBASE.md §1/§3 (new files/items)
- [ ] Banner-visible behavior changes are reflected in `print_model_info`
      tests or output examples
