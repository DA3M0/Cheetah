# Contributor tooling

Standalone scripts that generate test data or drive checks. The test
contract itself stays in `cargo test` — the Rust lanes never need a
python install, because every fixture these scripts produce is committed
under `parity/fixtures/` and versioned with the code.

| Script | What it does | Needs |
|--------|--------------|-------|
| `parity/hf_reference_fixture.py` | Builds a tiny random-weight checkpoint per registered architecture (seed 42, torch fp32, eager attention) and dumps the **all-position** PyTorch reference logits — the parity target the `*_hf_parity` tests chase. Usage: `python scripts/parity/hf_reference_fixture.py <arch> [out-dir]` (`arch`: qwen2 \| qwen3 \| mistral \| mixtral \| phi \| qwen3moe). | torch + transformers (≥ 5 for the Qwen3-MoE target) |
| `scripts/parity/llava_tower_fixture.py` | The SigLIP vision-tower fixture: every block-boundary hidden state (patch embed, 26 encoder layers, post-LayerNorm, projector) for the `image` tower tests. | torch + transformers |
| `scripts/parity/llava_full_logits_fixture.py` | The full LLaVA forward (tower + projector + masked-scatter splice + Qwen2 decoder) — last-position reference logits for the image-path parity. | torch + transformers |
| `scripts/train_draft_head.py` | Trains a draft head against a frozen HF teacher: overlapping corpus windows, KL to the teacher's distribution, the scoring path mirrors the runtime byte for byte (pre-norm hidden → target final norm → lm head). The artifact goes to the `heads` release of **DA3M0/cheetah-heads**. Usage in the file's docstring. | torch + transformers |
| `scripts/kaggle_head_farm.ipynb` | The Kaggle lane of the head farm: import into Kaggle, GPU T4 session, trains on the full cheetah-corpora set and ships the artifact to the heads release from the notebook. For 7B+ teachers and deep epoch sweeps where the M1 CI farm is too slow. | a Kaggle account with phone verification + a GitHub PAT (Contents: rw on cheetah-heads) in Kaggle Secrets as `GH_HEADS_TOKEN` |

Regeneration is deterministic: the same script version reproduces the
committed fixture bytes bit-for-bit, so a re-run is a no-op diff.

Further reading: the harness design and tolerance policy live in
[docs/PARITY.md](../docs/PARITY.md); the registration walkthrough that
consumes the fixtures lives in
[docs/MODEL_REGISTRATION.md](../docs/MODEL_REGISTRATION.md).


## The fixture-generation environment (maintainer note)

The generators run on the miniconda3 **base** interpreter
(`/home/benny/miniconda3/bin/python3.14`) whose user-site
(`~/.local/lib/python3.14/site-packages`) carries **transformers 5.24.1 +
torch 2.15 (CUDA)**. This is the only environment with transformers ≥ 5 —
the `qwen3moe` target requires it. Do not treat
`~/.local/lib/python3.14` as an orphan: it is the fixture env's package
home (conda list does not show user-site packages).
