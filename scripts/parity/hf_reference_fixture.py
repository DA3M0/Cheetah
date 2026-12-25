"""The HF reference fixture generator (P3.3: the test infrastructure
precedes the tested).

For each registered architecture, builds a TINY random-weight checkpoint
(fixed seed), saves it in the cheetah-preparable layout
(config.json + model.safetensors), and dumps the PyTorch reference
logits for a fixed token stream — the parity target the Rust tests
chase on every push WITHOUT a python install (the reference is
committed alongside the checkpoint).

The all-position logits (not just the last row) make the fixture catch
position-dependent drift (rope, the causal masking, the KV layout) —
not just the final projection.

Usage:
  python scripts/parity/hf_reference_fixture.py <arch> [out-dir]
    arch: qwen2 | qwen3 | mistral | mixtral | phi | qwen3moe
  out-dir default: parity/fixtures/<arch>

The committed layout (per arch):
  config.json         the HF config (the model_type cheetah's registry maps)
  model.safetensors   the tiny random weights (fp32)
  reference.logits    raw f32 LE, [12, vocab] all-position, row-major
  reference.meta.json the tokens, the shape, the seed, the stack versions
"""

import json
import os
import struct
import sys

import torch
from transformers import AutoModelForCausalLM

SEED = 42
TOKENS = list(range(1, 13))  # 12 tokens, ids 1..12 (the vocab is 128)

# The tiny dims (the family requirements hold: the GQA 4:2, the head_dim
# 16, the rope theta 10k) — the compute is seconds, the files are
# kilobytes, and every architecture-specific field the registrations
# parse is exercised (the mistral sliding window CUTS the 12-token
# stream, the phi partial rotary, the MoE routing on both mixtral and
# qwen3moe).
VOCAB = 128
HIDDEN = 64
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 16
LAYERS = 2
INTERMEDIATE = 96
MOE_INTERMEDIATE = 32


def base_config() -> dict:
    return {
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "num_hidden_layers": LAYERS,
        "intermediate_size": INTERMEDIATE,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "use_cache": False,
    }


def configs() -> dict:
    qwen = base_config()
    phi = base_config()
    phi.update({"model_type": "phi3", "partial_rotary_factor": 0.25})
    # phi-4 shape: the same phi3 architecture with the quarter rotary and
    # the explicit sliding window (phi-4-mini carries one).
    phi4 = dict(phi, sliding_window=8)
    # mistral-nemo shape: the explicit head_dim + the wide window + theta 1M
    # (the nested rope_parameters path the parsers must handle).
    nemo = dict(base_config(), model_type="mistral", head_dim=16)
    nemo.update({"sliding_window": 12, "rope_theta": 1000000.0})
    mixtral = base_config()
    mixtral.update({
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": MOE_INTERMEDIATE,
    })
    qwen3_moe = base_config()
    # The real Qwen3-MoE config carries NO flat `intermediate_size` — only
    # `moe_intermediate_size` (the dense field's absence lets the config
    # resolution fall through to the expert gate rows).
    qwen3_moe.pop("intermediate_size", None)
    qwen3_moe.update({
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "norm_topk_prob": True,
        "attention_bias": False,
    })
    mistral = base_config()
    mistral["model_type"] = "mistral"
    mistral1 = dict(mistral, num_hidden_layers=1)
    qwen["model_type"] = "qwen2"
    mixtral["model_type"] = "mixtral"
    phi["model_type"] = "phi3"
    qwen3_moe["model_type"] = "qwen3_moe"
    return {
        "qwen2": qwen,
        "qwen3": {**qwen, "model_type": "qwen3"},
        "mistral": mistral,
        "mistral1": mistral1,
        "mixtral": mixtral,
        "phi": phi,
        "phi4": phi4,
        "mistral_nemo": nemo,
        "qwen3moe": qwen3_moe,
    }


def build(arch: str, out_dir: str):
    cfg_dict = configs()[arch]
    cfg_dict["model_type"] = cfg_dict.get("model_type", arch)
    torch.manual_seed(SEED)
    from transformers import AutoConfig
    cfg = AutoConfig.for_model(**cfg_dict)
    # The eager attention: the cleanest reference semantics (the sdpa
    # kernels' fused softmax differs from cheetah's loop in fp rounding
    # order — eager is the honest baseline).
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    model.eval()

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)

    tokens = torch.tensor([TOKENS])
    with torch.no_grad():
        logits = model(tokens).logits[0]  # [12, vocab]

    flat = logits.to(torch.float32).flatten().tolist()
    with open(os.path.join(out_dir, "reference.logits"), "wb") as handle:
        handle.write(struct.pack(f"<{len(flat)}f", *flat))
    meta = {
        "arch": arch,
        "tokens": TOKENS,
        "rows": len(TOKENS),
        "vocab": logits.shape[-1],
        "seed": SEED,
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
    }
    with open(os.path.join(out_dir, "reference.meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)
    print(
        f"{arch}: {len(TOKENS)} rows x {logits.shape[-1]} vocab -> {out_dir} "
        f"({os.path.getsize(os.path.join(out_dir, 'model.safetensors'))} bytes)"
    )


def main():
    arch = sys.argv[1] if len(sys.argv) > 1 else ""
    out_dir = sys.argv[2] if len(sys.argv) > 2 else f"parity/fixtures/{arch}"
    if arch not in configs():
        fail = f"unknown arch '{arch}' — known: {', '.join(sorted(configs()))}"
        raise SystemExit(fail)
    build(arch, out_dir)


if __name__ == "__main__":
    main()
