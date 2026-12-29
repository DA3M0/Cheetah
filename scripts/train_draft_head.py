#!/usr/bin/env python3
"""The draft-head training harness (2.0): self-distillation on plain text.

Trains cheetah's MLP-only draft head against a FROZEN target model: the
target's own next-token distribution is the teacher — no labels, no
annotation, any plain-text corpus is the only input. The output is a
cheetah draft-head checkpoint (config.json + model.safetensors) that
`--draft-head <dir>` (or CHEETAH_DRAFT_HEAD) serves directly.

The head's runtime contract (src/chat/draft_head.rs): one step is
  [target_hidden, token_emb] → fc → norm → SwiGLU MLP → +residual → norm
→ the approximated next PRE-final-norm hidden — the target's final norm +
lm_head then produce the draft distribution. The harness trains exactly
that chain against the target's hidden_states[-2] (the pre-final-norm
residual, the same convention cheetah's forward_last_hidden exposes).
Each training step pairs that state at position p with the embedding and
teacher logits at position p+1, matching the runtime's drafted-token input.

The CI shape: headless, parametrized, the output lands in --output (the
release-asset artifact). The capture/train is ONE loop (the target
forward per batch, no_grad — cheaper than fine-tuning: no target
backward). After saving, the script RELOADS the checkpoint from disk and
re-verifies it (strict keys, logit parity, proxy parity) — a broken
export exits non-zero instead of shipping.

Usage:
  python3 scripts/train_draft_head.py \
      --target <hf-model-dir> --corpus <text-file> --output <head-dir> \
      [--head-intermediate N] [--epochs 2] [--batch 8] [--max-len 256] \
      [--lr 1e-4] [--device cpu] [--eval-split 0.1]
"""

import argparse
import json
import math
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", required=True, help="the HF model directory (the frozen teacher)")
    parser.add_argument("--corpus", required=True, help="a plain-text file (any text; the distribution defines the head)")
    parser.add_argument("--output", required=True, help="the output draft-head directory")
    parser.add_argument("--head-intermediate", type=int, default=None,
                        help="the head's feed-forward width (default: the target's intermediate)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=128,
                        help="window length in tokens; the teacher's logits "
                             "tensor is batch*len*vocab fp32, so 8*256 on a "
                             "151936 vocab alone is 1.2GB+ and OOMs MPS")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval-split", type=float, default=0.1,
                        help="the held-out fraction for the acceptance proxy")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class DraftHead(nn.Module):
    """The torch mirror of the executor's block — the SAME state-dict names
    the safetensors export uses, so the checkpoint loads byte-compatible."""

    def __init__(self, hidden: int, head_intermediate: int):
        super().__init__()
        self.fc = nn.Linear(2 * hidden, hidden, bias=False)
        self.ln_fc = nn.Parameter(torch.ones(hidden))
        self.gate = nn.Linear(hidden, head_intermediate, bias=False)
        self.up = nn.Linear(hidden, head_intermediate, bias=False)
        self.down = nn.Linear(head_intermediate, hidden, bias=False)
        self.ln_out = nn.Parameter(torch.ones(hidden))

    @staticmethod
    def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return x * scale * weight

    def forward(self, target_hidden: torch.Tensor, token_emb: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([target_hidden, token_emb], dim=-1)
        x = self.rmsnorm(self.fc(concat), self.ln_fc)
        mlp = self.down(F.silu(self.gate(x)) * self.up(x))
        return self.rmsnorm(x + mlp, self.ln_out)


def corpus_sequences(corpus_path: str, tokenizer, max_len: int):
    """Tokenizes the corpus and cuts OVERLAPPING training windows (stride
    max_len/2): each window yields (input tokens, next tokens) — the causal
    pairs. Overlapping doubles the window count from the same text, which
    matters when the corpus is small; the overlap also means a boundary
    phrase trains from both sides."""
    with open(corpus_path, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    ids = tokenizer.encode(text)
    step = max(max_len // 2, 1)
    for start in range(0, len(ids) - max_len, step):
        yield ids[start:start + max_len]


def main():
    args = parse_args()
    if args.max_len < 3:
        raise SystemExit("--max-len must be at least 3 to train a draft step.")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    print(f"Loading the frozen teacher: {args.target}")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(
        args.target, torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device).eval()
    for param in target.parameters():
        param.requires_grad = False

    cfg = target.config
    hidden = cfg.hidden_size
    head_intermediate = args.head_intermediate or getattr(cfg, "intermediate_size", 4 * hidden)
    vocab = target.config.vocab_size
    print(f"target: hidden={hidden}, intermediate={head_intermediate}, vocab={vocab}")

    sequences = list(corpus_sequences(args.corpus, tokenizer, args.max_len))
    if len(sequences) < 8:
        raise SystemExit(f"The corpus yields only {len(sequences)} windows — add more text.")
    random.shuffle(sequences)
    eval_count = max(1, int(len(sequences) * args.eval_split))
    eval_seqs = sequences[:eval_count]
    train_seqs = sequences[eval_count:]
    print(f"windows: {len(train_seqs)} train / {len(eval_seqs)} eval")

    head = DraftHead(hidden, head_intermediate).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)

    # The embedding and lm_head: the TARGET's, frozen and shared (the head
    # checkpoint carries neither — zero duplication, the runtime reuses the
    # target's tables).
    embedding = target.get_input_embeddings().weight.detach()
    lm_head_weight = target.lm_head.weight.detach()
    # The target's FINAL norm (weight + eps) — the runtime's lm_head_score
    # applies it to the head's output before the lm head, so the training
    # scoring path must do exactly the same or the head's output distribution
    # is scaled differently at runtime than at train time.
    norm_weight = target.model.norm.weight.detach()
    norm_eps = float(getattr(cfg, "rms_norm_eps", 1e-5))

    def head_logits(head_hidden):
        # Mirror the runtime byte for byte: the head emits an approximated
        # PRE-norm hidden; the target's final norm + lm_head produce the
        # distribution. (The head's own ln_out inside DraftHead is part of
        # that approximation — the target's norm rides ON TOP, both sides.)
        v = head_hidden.float()
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + norm_eps)
        return F.linear(v * norm_weight, lm_head_weight)

    def run_batch(batch_seqs, train: bool, model=None):
        # One target forward per batch captures the pre-final-norm hiddens.
        # At runtime the head receives the embedding of the token just sampled
        # from position p, so train it on that token and position p+1's logits.
        model = model if model is not None else head
        inputs = torch.tensor(batch_seqs, dtype=torch.long, device=device)
        with torch.no_grad():
            out = target(inputs, output_hidden_states=True)
            # hidden_states[-1] is POST-final-norm (HF appends it after
            # self.norm); [-2] is the last layer's residual — the
            # PRE-norm hidden the runtime's forward_last_hidden exposes
            # and the head's own ln_fc pipeline expects.
            target_hidden = out.hidden_states[-2]       # [B, L, H] pre-norm
            target_logits = out.logits                  # [B, L, V]
        token_emb = embedding[inputs]                   # [B, L, H]
        steps = inputs.shape[1] - 2
        loss = torch.tensor(0.0, device=device)
        correct = 0
        total = 0
        for position in range(steps):
            head_hidden = model(target_hidden[:, position, :], token_emb[:, position + 1, :])
            logits = head_logits(head_hidden)
            labels = inputs[:, position + 2]
            # The head imitates the TARGET's own choice (the distribution's
            # argmax is the speculative proposal; the CE against the target's
            # distribution trains the imitation, not the corpus directly).
            teacher = F.softmax(target_logits[:, position + 1, :], dim=-1)
            step_loss = F.kl_div(
                F.log_softmax(logits, dim=-1), teacher, reduction="batchmean"
            )
            loss = loss + step_loss
            if not train:
                correct += (logits.argmax(-1) == teacher.argmax(-1)).sum().item()
                total += labels.numel()
        return loss / steps, correct, total

    print("Training (the teacher is frozen; only the head learns)...")
    batch_size = args.batch
    # The acceptance proxy: the head's argmax matching the target's argmax
    # on the held-out windows — the honest predictor of the runtime
    # acceptance length. Evaluated per epoch: the epoch-wise curve is the
    # convergence data (the 24-epoch control showed the held-out proxy
    # DEGRADE with passes on a small corpus — the curve distinguishes
    # underfitting from memorization).
    def acceptance_proxy() -> float:
        head.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for start in range(0, len(eval_seqs), batch_size):
                batch = eval_seqs[start:start + batch_size]
                _, batch_correct, batch_total = run_batch(batch, train=False)
                correct += batch_correct
                total += batch_total
        return correct / max(1, total)

    print(f"acceptance proxy (pre-train): {acceptance_proxy():.1%}")

    # Keep-best early stopping: the head shipped at the end is the BEST
    # proxy epoch, not necessarily the last — the 24-epoch control showed
    # the held-out proxy DEGRADE with extra passes, so the last epoch can
    # sit past the peak.
    best_accuracy = -1.0
    best_state = None

    for epoch in range(args.epochs):
        head.train()
        total_loss = 0.0
        batches = 0
        start = 0
        while start < len(train_seqs):
            batch = train_seqs[start:start + batch_size]
            optimizer.zero_grad()
            try:
                loss, _, _ = run_batch(batch, train=True)
                loss.backward()
            except torch.OutOfMemoryError:
                # Unified-memory GPUs (MPS) report OOM asynchronously; drop
                # the graph, shrink the batch, and retry this batch once.
                optimizer.zero_grad(set_to_none=True)
                if device.type == "mps":
                    torch.mps.empty_cache()
                if batch_size <= 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f"  OOM — batch halved to {batch_size}, retrying the batch")
                continue
            optimizer.step()
            total_loss += loss.item()
            batches += 1
            start += batch_size
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"epoch {epoch + 1}/{args.epochs}: train loss {total_loss / max(1, batches):.4f}")
        epoch_accuracy = acceptance_proxy()
        print(f"acceptance proxy (epoch {epoch + 1}): {epoch_accuracy:.1%}")
        # Keep-best early stopping: the head saved at the end is the BEST
        # proxy epoch, not necessarily the last — the 24-epoch control
        # showed the held-out proxy DEGRADE with extra passes, so the last
        # epoch can sit past the peak.
        if epoch_accuracy > best_accuracy:
            best_accuracy = epoch_accuracy
            best_state = {key: value.detach().clone() for key, value in head.state_dict().items()}
    if best_state is not None:
        head.load_state_dict(best_state)
    accuracy = best_accuracy
    print(f"acceptance proxy (final): {accuracy:.1%} (the shipped checkpoint is the best epoch)")

    # The acceptance proxy: the head's argmax matching the target's argmax
    # on the held-out windows — the honest predictor of the runtime
    # acceptance length (the real number measures in cheetah via
    # CHEETAH_SPEC_STATS after a real head trains). Evaluated per epoch:
    # the epoch-wise curve is the convergence data (the 24-epoch control
    # showed the held-out proxy DEGRADE with passes on a small corpus —
    # the curve distinguishes underfitting from memorization).


    os.makedirs(args.output, exist_ok=True)
    config = {
        "arch": "cheetah_draft_head",
        "target_family": cfg.model_type,
        "hidden_size": hidden,
        "vocab_size": vocab,
        "head_intermediate": head_intermediate,
    }
    with open(os.path.join(args.output, "config.json"), "w") as handle:
        json.dump(config, handle, indent=2)
    state = {
        "fc.weight": head.fc.weight.detach().cpu().to(torch.float32),
        "ln_fc.weight": head.ln_fc.detach().cpu().to(torch.float32).unsqueeze(0),
        "gate.weight": head.gate.weight.detach().cpu().to(torch.float32),
        "up.weight": head.up.weight.detach().cpu().to(torch.float32),
        "down.weight": head.down.weight.detach().cpu().to(torch.float32),
        "ln_out.weight": head.ln_out.detach().cpu().to(torch.float32).unsqueeze(0),
    }
    save_file(state, os.path.join(args.output, "model.safetensors"))

    # The checkpoint self-check (regression guard): reload what was written
    # to disk and verify it in place — key names, shapes, dtypes, logits,
    # and the proxy. The export path has broken the head before (ln_fc
    # [896] vs [1,896]); a mismatch here exits non-zero, turning the farm
    # run red instead of shipping a broken head to the release.
    fresh = DraftHead(hidden, head_intermediate).to(device)
    state_on_disk = load_file(os.path.join(args.output, "model.safetensors"))
    # The export uses the runtime's key convention (ln_fc.weight [1,H]);
    # the torch module's own state dict names the bare parameters (ln_fc
    # [H]) — remap before the strict load.
    remapped = {}
    for key, value in state_on_disk.items():
        if key == "ln_fc.weight":
            remapped["ln_fc"] = value.squeeze(0)
        elif key == "ln_out.weight":
            remapped["ln_out"] = value.squeeze(0)
        else:
            remapped[key] = value
    missing, unexpected = fresh.load_state_dict(remapped, strict=False)
    if missing or unexpected:
        raise SystemExit(f"self-check FAILED: missing={missing}, unexpected={unexpected}")
    fresh.eval()
    with torch.no_grad():
        probe = torch.tensor([eval_seqs[0]], dtype=torch.long, device=device)
        out = target(probe, output_hidden_states=True)
        pos_hidden = out.hidden_states[-2][:, 0, :]
        pos_emb = embedding[probe][:, 0, :]
        mem_logits = head_logits(head(pos_hidden, pos_emb))
        disk_logits = head_logits(fresh(pos_hidden, pos_emb))
        drift = (mem_logits - disk_logits).abs().max().item()
        agree = (mem_logits.argmax(-1) == disk_logits.argmax(-1)).float().mean().item()
    if drift > 1e-4 or agree < 1.0:
        raise SystemExit(f"self-check FAILED: logit drift {drift:.2e}, argmax agreement {agree:.1%}")
    fresh_correct = fresh_total = 0
    with torch.no_grad():
        for start in range(0, len(eval_seqs), batch_size):
            _, c, t = run_batch(eval_seqs[start:start + batch_size], train=False, model=fresh)
            fresh_correct += c
            fresh_total += t
    fresh_acc = fresh_correct / max(1, fresh_total)
    if abs(fresh_acc - accuracy) > 0.001:
        raise SystemExit(f"self-check FAILED: reloaded proxy {fresh_acc:.1%} != trained proxy {accuracy:.1%}")
    print(f"checkpoint self-check: OK (logit drift {drift:.2e}, reloaded proxy {fresh_acc:.1%})")
    print(f"the head checkpoint: {args.output} (config.json + model.safetensors)")


if __name__ == "__main__":
    main()
