# Cheetah — the documentation wiki

**Cheetah** is a local inference engine for safetensors checkpoints: the
native CPU backend (mmap weights + the Ant memory tiers) and the Vulkan
GPU backend (the resident buckets + the batched dispatch), one model
registry, an OpenAI-compatible server, MCP in both directions, and the
capability system (image today; audio/video as the 2.0 lanes).

This wiki is a **view**: it mirrors the repository's documentation and
re-syncs on every push to `main`. The offline source of truth lives in
the repository (`docs/` inside the clone) and versions with the code —
clone it and the docs travel with it.

## Start here

- [README](README) — the landing page: the install, the beginner
  tutorial (~10 minutes), the environment surface, the OpenAI-compatible
  server, and the supported models.
- [MODEL_REGISTRATION](MODEL_REGISTRATION) — registering a model family,
  step by step: the shape classification, the three registration tiers,
  the fused-checkpoint handling, and the validation workflow.
- [BENCHMARKS](BENCHMARKS) — cheetah vs llama.cpp: the protocol, the
  ratio tables, and the findings ledger.

## The reference shelf

- [CODING_STANDARDS](CODING_STANDARDS) — the coding conventions and the
  complete per-function reference (every function in the codebase,
  analyzed).
- [CODEBASE](CODEBASE) — the repository map: every file's role, the
  request data flows, the module index, and the invariants.
- [ANT_MEMORY](ANT_MEMORY) — the Ant memory manager and the native
  backend deep-dive.
- [REGISTRY](REGISTRY) — the model resolution layer: architecture →
  chat template / backend capability / family constants.
- [CAPABILITIES](CAPABILITIES) — the capability-feature system.
- [MCP](MCP) — MCP, both directions.
- [REDUCTIONS_VALIDATION](REDUCTIONS_VALIDATION) — the reduction
  operators vs the PyTorch reference.
- [CONTRIBUTING](https://github.com/DA3M0/Cheetah/blob/main/CONTRIBUTING.md)

## The history

- [CHANGELOG](https://github.com/DA3M0/Cheetah/blob/main/CHANGELOG.md)
  and the
  [releases](https://github.com/DA3M0/Cheetah/releases) — the
  per-version notes.

---

*Synced from the repository by the wiki-sync workflow. Edit the docs in
the repo, never here — the next push re-renders this space.*
