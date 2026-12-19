# Benchmarks — cheetah vs llama.cpp (2026 year-end baseline)

Date: 2026-12-17 (original) · **re-run 2026-12-18 after the Q8 prefill fix** ·
Host: 4-core Haswell-era desktop (AVX2), 32 GB RAM ·
cheetah `1.5.0` (release, `--features avx2,vulkan`) · llama.cpp `e43fe3ba5`
(release, CPU + Vulkan backends, 4 threads) · Models: Qwen2 0.5B / 1.5B,
same weights both engines (cheetah: prepared runtime quantization; llama.cpp:
HF→GGUF f16 + `llama-quantize` q8_0).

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
