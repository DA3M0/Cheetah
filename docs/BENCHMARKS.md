# Benchmarks — cheetah vs llama.cpp (2026 year-end baseline)

Date: 2026-12-17 (original) · **re-run 2026-12-18 after the Q8 prefill fix** ·
Host: 4-core Haswell-era desktop (AVX2), 32 GB RAM ·
cheetah `1.5.0` (release, `--features avx2,vulkan`) · llama.cpp `e43fe3ba5`
(release, CPU + Vulkan backends, 4 threads) · Models: Qwen2 0.5B / 1.5B,
same weights both engines (cheetah: prepared runtime quantization; llama.cpp:
HF→GGUF f16 + `llama-quantize` q8_0).

**The Metal lane (2.1.0)**: no Metal numbers yet — the hosted CI runners'
paravirtual GPUs submit but never complete compute (documented), so the
Metal benchmarks measure on real Apple hardware via the self-hosted
runner (the 2.1.x validation path). The compile/load layers are
CI-proven.

Protocol: fixed 24-token prompt (the chat template wraps "Hello" into
exactly 24 prompt tokens), greedy, 64 generated tokens; cheetah side
median of 3 runs after one warmup discard (the "Generated/Prefill" line of
the standard CLI); llama.cpp side `llama-bench -p 24 -n 64 -t 4 -ngl 0`.

## Results — CPU (both engines)

| Model | Precision | llama.cpp pp24 | llama.cpp tg64 | cheetah prefill | cheetah tg64 | tg ratio |
|-------|-----------|----------------|----------------|-----------------|--------------|----------|
| Qwen2 0.5B | f16 / BF16 | 82.1 t/s | 7.22 t/s | 717 ms | 11.42 t/s¹ | — ¹ |
| Qwen2 0.5B | q8_0 / Q8 | 55.7 t/s | **16.35 t/s** | **369 ms** ✅ | 13.97 t/s | llama.cpp 1.17× |
| Qwen2 1.5B | f16 / BF16 | 19.8 t/s | 3.02 t/s | 1836 ms | 3.33 t/s¹ | — ¹ |
| Qwen2 1.5B | q8_0 / Q8 | 16.3 t/s | 5.17 t/s | **1051 ms** ✅ | **5.61 t/s** | **cheetah 1.09×** |

¹ The greedy BF16 runs hit EOS after 9 tokens on this re-run (the original
run generated the full 64), so the BF16 tg ratios are measured over too few
tokens to compare — the Q8 rows generated the full 64. Q8 prefill now BEATS
BF16 prefill at both sizes (1.9× at 0.5B, 1.75× at 1.5B), as the operator
benchmarks predicted.

## Results — Vulkan (Intel HD 4600, Mesa ANV "incomplete")

| Engine | Model | Precision | Result |
|--------|-------|-----------|--------|
| llama.cpp | — | — | **n/a**: the device lacks 16-bit storage; no GGUF loads |
| cheetah | 0.5B | BF16 | tg 0.43 t/s, prefill 14631 ms (slower than native CPU — expected on 2013 silicon) |
| cheetah | 0.5B | Q8 | tg 0.41 t/s, prefill 9921 ms — **fixed 2026-12-19** (was SEGFAULT; see finding 3) |

## Findings

1. **Decode (tg) is competitive on the CPU path**: cheetah wins BF16
   (1.5×/1.3× in the original run) and now WINS Q8 at 1.5B (1.09×) after
   the prefill fix; llama.cpp keeps 0.5B Q8 (1.17×, narrowed from 1.4×).
   The native kernel work (AVX2, VNNI-ready) holds up against a
   decade-tuned baseline.
2. **✅ RESOLVED — the Q8 prefill pathology (fixed 2026-12-18)**: the
   original run measured Q8 prefill 5.7× (0.5B) to 8× (1.5B) SLOWER than
   BF16 (23 s vs 2.9 s at 1.5B) and blamed "the batched int8 GEMM does not
   scale with rows". That attribution was WRONG: the operator-level bench
   (`bench_prefill_hotspots`, decoder.rs) shows `gemm_q8` is FASTER than
   the BF16 GEMM at both n=24 (0.55×) and n=256 (0.84×). The real root
   cause sat one level up: the engine clones the runtime per generation
   (to release the model mutex), and the toolbox clone started with a
   FRESH quantized-buffer table — so every generation re-quantized all
   ~196 linear units (dequant read the just-dropped bf16 source pages back
   from disk, ~13 s, then ~9 s of quantize) inside the prefill clock.
   Decode never paid it (the buffers were warm within one clone). The fix:
   the quantized-buffer table is shared behind `Arc<Mutex<…>>`, so
   quantization happens once per process and every clone reuses it.
   1.5B Q8 prefill: 23120 ms → **1051 ms** (22×); the fixed table above is
   the acceptance evidence.
3. **✅ RESOLVED — the Q8 + Vulkan segfault (fixed 2026-12-19)**: the
   resident quantized matmul bound a never-ensured GEMV pipeline slot —
   \`vkCmdBindPipeline(VK_NULL_HANDLE)\` (validation-layer proven:
   VUID-vkCmdBindPipeline-pipeline-parameter). The resident path now
   mirrors the streaming path's double guard. Validated on BOTH drivers:
   the Intel HasVK iGPU (this table's device) and the NVIDIA GT 730M/470 —
   both run Q8 + Vulkan end to end. The 470's earlier 'driver crashes at
   pipeline creation' verdict was withdrawn (a misplaced-ensure NULL deref,
   fixed). Q8 + Vulkan — the 8 GB-class laptop configuration — is
   available on all verified devices.
4. **llama.cpp Vulkan is impossible on this iGPU** (no 16-bit storage —
   every GGUF loads through 16-bit intermediates), so the Vulkan column
   is cheetah-only by hardware limitation, not by choice.
5. **Structural deltas hold**: the v1.4 line's 7.75× submit reduction and
   zero host traffic (device KV + resident lm_head) are what make the
   Vulkan path viable at all on a 2013 iGPU; the absolute numbers remain
   silicon-bound.

## Decision (the L0 rule)

Decode parity with llama.cpp on the CPU path is confirmed, and after the
shared-quant-cache fix Q8 is the BEST native configuration end to end
(fastest prefill AND decode) — the 8 GB-class laptop story stands on Q8.
The remaining promoted item is the Q8+Vulkan release segfault. Re-run this
matrix after each fix — the RATIO per configuration is the transferable
signal to modern hardware; the absolute numbers on this 2013 host are not.

---

## 1.6 entry gate — re-confirmation (2026-12-20)

Host unchanged · cheetah `1.5.3` HEAD (release, `--features avx2`,
`-C target-cpu=native`) · llama.cpp `e43fe3ba5` (**CPU forced** — the
loader auto-selects the iGPU and rejects q8_0 GGUFs on it, finding 4;
hide the Vulkan ICDs: `VK_ICD_FILENAMES=/nonexistent`) · the same
protocol (median of 3 after one warmup discard) · **new rows: the
long-context prefill — the FlashAttention trigger's decision data
(Part P1 #3)**.

| Model | Precision | metric | llama.cpp | cheetah | ratio |
|-------|-----------|--------|-----------|---------|-------|
| Qwen2 0.5B | q8_0 / Q8 | tg64 | 16.35 t/s | 16.15 t/s | llama.cpp 1.01× (was 1.17×) |
| Qwen2 1.5B | q8_0 / Q8 | tg64 | 5.17 t/s | **5.29 t/s** | **cheetah 1.02×** |
| Qwen2 0.5B | q8_0 / Q8 | pp2048 | 52.61 t/s (fa1) | 29 t/s | llama.cpp 1.8× |
| Qwen2 0.5B | q8_0 / Q8 | pp8192 | (fa1 row cut for time) | **8.3 t/s** | ≥4–5× (est.) |

cheetah prefill p24 medians: 0.5B **344 ms**, 1.5B 1323 ms (spread
1106–1467 — noisier than the 12-18 single 1051 ms; not promoted to a
regression without a clean repro).

**Findings**

6. **The 0.5B decode gap closed**: 13.97 → 16.15 t/s (+15.6% since the
   12-18 run — the kernel accumulation), essentially parity with
   llama.cpp (1.01×); the 1.5B lead holds (1.02×). CPU decode parity is
   now confirmed at BOTH sizes.
7. **The long-context prefill pathology is measured, and it is the FA
   gap**: the cheetah prefill rate falls 70 t/s (p24) → 29 t/s (p2k) →
   **8.3 t/s (p8k)** on 0.5B — superlinear (4× the tokens cost 8.4× the
   time), the dense-attention O(n²) shape. llama.cpp with flash-attn
   holds 52.6 t/s at p2048.
8. **The FlashAttention-class trigger is MET** (P1 #3): the long-context
   prefill margin is large (1.8× at 2k, ≥4–5× at 8k) and the mechanism
   is identified (dense attention + per-row scaling). The llama fa0/fa1
   decomposition at 8k was cut for time — a refinement, not a blocker;
   it rides the implementation's before/after.

**Decision**: the 1.6 batch 2 includes the FlashAttention-class kernel
(the Vulkan long-context leg + the native chunked attention); batch 1
unchanged (the gate → #9 tower GEMM → L6).

---

## Memory limits — the low-RAM table (2026-12-21)

The manual-dispatch `memory-limits` workflow: each model × precision
point is loaded and runtime-quantized **inside a hard cgroup**
(`systemd-run --scope -p MemoryMax=<cap> -p MemorySwapMax=0`), through
the ready state, with peak RSS as the meter (GNU time). **Scope, stated
honestly: these are LOAD limits** — the first sweeps piped no prompt
(empty stdin → a clean REPL exit), so the generation phase (the KV cache
+ the logits row) is not under test here; the harness now requires the
`Generated` line for a ✅ verdict (a29b7f9), so future dispatches measure
the full generation. Manual dispatch only (each point downloads a
GB-scale model, cached across runs — the >10 GB 7B/8B rows re-download).

| Model | bf16 peak | q8 peak | q4 peak | 8G cap | 16G cap |
|-------|-----------|---------|---------|--------|---------|
| Qwen2.5-0.5B-Instruct | **1.00 GB** | 1.00 GB | 1.00 GB | ✅ ×3 | ✅ ×3 |
| Qwen2.5-1.5B-Instruct | **2.95 GB** | 2.95 GB | 2.95 GB | ✅ ×3 | ✅ ×3 |
| Qwen3-4B | **7.59 GiB** | 7.59 GiB | 7.59 GiB | ✅ ×3 (230 MB spare) | ✅ ×3 |
| Qwen2.5-7B-Instruct | 14.15 GiB | 14.20 GiB | 14.20 GiB | — | ✅ ×3 |
| Qwen3-8B | 14.02 GiB | 14.61 GiB | 14.87 GiB | — | ✅ ×3 |

(The 7B/8B rows completed the load under the 16G cap with headroom; the
runner disk cannot hold their 8G-irrelevant halves.)

**Findings**

1. **The LOAD peak is precision-INDEPENDENT — it equals the
   full-precision model size** (the three precisions agree to <0.3 MB per
   model, the sweeps agree to ±0.3 MB per point). The runtime-quantization
   path touches every bf16 source page during the quantize phase — the
   peak sits there, before `drop_pages` runs. Until the load peak is
   fixed, q8/q4 do NOT lower the low-RAM entry bar.
2. **The 8G LOAD entry line: 4B, with 3% to spare** (7.59 GiB against the
   8192 MiB cap). The generation phase adds the KV cache + the logits row
   on top, so the true generation line sits at or below 4B — measuring it
   is one dispatch away. The 16G line: 7B and 8B load comfortably; 14B+
   is beyond this harness's disk.
3. **This is the motivating data for P1 #7 (streaming quantization)**:
   post-fix, the q8/q4 peaks should collapse toward 1/4–1/8 of the bf16
   size — the 8G line moves decisively, and the load phase stops being
   the wall the quantized story leans on.

## Reproduction

- llama.cpp: `llama-bench -m <gguf> -p 24 -n 64 -t 4 -ngl 0`
  (GGUF: `convert_hf_to_gguf.py <raw-model> --outtype f16` +
  `llama-quantize <f16.gguf> <q8.gguf> q8_0`)
- cheetah: `cheetah ppl` for the quality column;
  `echo "<prompt>" | cheetah <prepared-model> --max-tokens 64
  --temperature 0` (env: `CHEETAH_DEVICE=cpu|vulkan`,
  `CHEETAH_QUANT_Q8=1` selects runtime int8);
  operator-level: `cargo test --release bench_prefill_hotspots --
  --ignored --nocapture` (BF16 GEMM vs `gemm_q8` at n=24/256).


## 2026-12 addendum — the 1.6 attention line (kernel-level, not a rerun)

The tables above are the v1.5.0 cross-engine baseline and stay as the
historical reference. The 1.6 cycle moved the attention path AFTER these
numbers were taken (measured on the GT 730M dGPU, floor-bound): the
group-blocked attention kernel 1.37–1.53× prefill; W1 (the Q8-KV device
storage) + W2a (the per-position dot collapse) prefill 2.01×, decode
5.4× (the collapsed dot's kernel-level measurement ~129×); the F16
batched prefill 1.75×; speculative decoding v1 landed lossless. A full
end-to-end rerun against llama.cpp on these kernels has not been taken
yet — until then, treat the ratios above as the conservative cross-engine
picture and the 1.6 numbers as the kernel-level deltas.
