# Benchmarks — cheetah vs llama.cpp (2026 year-end baseline)

Date: 2026-12-17 · Host: 4-core Haswell-era desktop (AVX2), 32 GB RAM ·
cheetah `1.4.2` (release, `--features avx2,vulkan`) · llama.cpp `e43fe3ba5`
(release, CPU + Vulkan backends, 4 threads) · Models: Qwen2 0.5B / 1.5B,
same weights both engines (cheetah: prepared runtime quantization; llama.cpp:
HF→GGUF f16 + `llama-quantize` q8_0).

Protocol: fixed 24-token prompt, greedy, 64 generated tokens; cheetah side
median of 3 runs after one warmup discard (the "Generated/Prefill" line of
the standard CLI); llama.cpp side `llama-bench -p 24 -n 64 -t 4 -ngl 0`.

## Results — CPU (both engines)

| Model | Precision | llama.cpp pp24 | llama.cpp tg64 | cheetah prefill | cheetah tg64 | tg ratio |
|-------|-----------|----------------|----------------|-----------------|--------------|----------|
| Qwen2 0.5B | f16 / BF16 | 82.1 t/s | 7.22 t/s | 1002 ms | **10.94 t/s** | **cheetah 1.5×** |
| Qwen2 0.5B | q8_0 / Q8 | 55.7 t/s | **16.35 t/s** | 5702 ms ⚠ | 11.73 t/s | llama.cpp 1.4× |
| Qwen2 1.5B | f16 / BF16 | 19.8 t/s | 3.02 t/s | 2938 ms | **3.91 t/s** | **cheetah 1.3×** |
| Qwen2 1.5B | q8_0 / Q8 | 16.3 t/s | **5.17 t/s** | 23120 ms ⚠ | 5.48 t/s | ≈ par |

## Results — Vulkan (Intel HD 4600, Mesa ANV "incomplete")

| Engine | Model | Precision | Result |
|--------|-------|-----------|--------|
| llama.cpp | — | — | **n/a**: the device lacks 16-bit storage; no GGUF loads |
| cheetah | 0.5B | BF16 | tg 0.43 t/s, prefill 14631 ms (slower than native CPU — expected on 2013 silicon) |
| cheetah | 0.5B | Q8 | **SEGFAULT** (release-only; core dumped) — bug, see below |

## Findings

1. **Decode (tg) is competitive on the CPU path**: cheetah wins BF16
   (1.5×/1.3×) and ties Q8 at 1.5B; llama.cpp wins 0.5B Q8 (1.4×). The
   native kernel work (AVX2, VNNI-ready) holds up against a decade-tuned
   baseline.
2. **⚠ Discovered bug — Q8 prefill pathology**: native Q8 prefill is
   5.7× (0.5B) to 8× (1.5B) SLOWER than BF16 prefill (23 s vs 2.9 s at
   1.5B). The batched int8 GEMM path does not scale with rows/chunks.
   This contradicts the earlier -16% prefill measurement (taken at a
   smaller chunk shape) and is the top item of the 1.5 performance
   package.
3. **⚠ Discovered bug — Q8 + Vulkan release segfault**: release build,
   Q8 quantization, Vulkan device → core dump after the lm_head page-in
   (debug builds pass the same path). Optimization-sensitive — suspect
   undefined behavior in the Vulkan Q8 prefill/resident path. Blocker for
   Q8-on-Vulkan until root-caused.
4. **llama.cpp Vulkan is impossible on this iGPU** (no 16-bit storage —
   every GGUF loads through 16-bit intermediates), so the Vulkan column
   is cheetah-only by hardware limitation, not by choice.
5. **Structural deltas hold**: the v1.4 line's 7.75× submit reduction and
   zero host traffic (device KV + resident lm_head) are what make the
   Vulkan path viable at all on a 2013 iGPU; the absolute numbers remain
   silicon-bound.

## Decision (the L0 rule)

Decode parity with llama.cpp on the CPU path is confirmed. The Q8 prefill
pathology and the Q8+Vulkan segfault are promoted to the front of the 1.5
performance package (Part L4) ahead of fusion. Re-run this matrix after
each fix — the RATIO per configuration is the transferable signal to
modern hardware; the absolute numbers on this 2013 host are not.

## Reproduction

- llama.cpp: `llama-bench -m <gguf> -p 24 -n 64 -t 4 -ngl 0`
  (GGUF: `convert_hf_to_gguf.py <raw-model> --outtype f16` +
  `llama-quantize <f16.gguf> <q8.gguf> q8_0`)
- cheetah: `cheetah ppl` for the quality column;
  `echo "<prompt>" | cheetah <prepared-model> --max-tokens 64
  --temperature 0` (env: `CHEETAH_DEVICE=cpu|vulkan`,
  `CHEETAH_VK_DEVICE=Intel`, `CHEETAH_QUANT_Q8=0|1`), median of 3.
