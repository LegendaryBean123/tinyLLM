# Benchmark results

Machine: Core Ultra X7 358H (16 cores, no AVX-512), 32 GB LPDDR5X-9600, Windows 11, MSVC 14.51, Release build. Plugged in, Samsung power plan, nothing else running on purpose.

## Speed

One row per change. Each is `tinyllm -m MODEL --bench`: 128 prompt and 64 generated tokens, median of 5 runs after a warm-up. Rows differ by a few percent from run to run. Prompt speed is higher because only the last prompt token needs logits and, from M5 step 4, because tokens are processed in batches.

| Date | Change | Model | Threads | Prompt tokens/s | Generation tokens/s | Peak memory | Peak private memory |
|---|---|---|---|---|---|---|---|
| 2026-12-29 | M4: KV cache, scalar fp32 | stories15M | 1 | 374.1 | 147.0 | 68.8 MB | 4.5 MB |
| 2026-12-29 | M4: KV cache, scalar fp32 | stories110M | 1 | 23.9 | 18.3 | 518.1 MB | 77.4 MB |
| 2026-12-29 | M5.2: AVX2 + FMA dot product | stories15M | 1 | 1,194.6 | 409.1 | 68.8 MB | 4.5 MB |
| 2026-12-29 | M5.2: AVX2 + FMA dot product | stories110M | 1 | 89.2 | 66.9 | 518.1 MB | 77.4 MB |
| 2026-12-29 | M5.3: thread pool | stories15M | 12 | 2,253 | 957 | not recorded | not recorded |
| 2026-12-29 | M5.3: thread pool | stories110M | 12 | 234.1 | 175.6 | not recorded | not recorded |
| 2026-12-29 | M5.4: batched prompt | stories15M | 12 | 8,378 | 1,056 | 70.3 MB | 5.6 MB |
| 2026-12-29 | M5.4: batched prompt | stories110M | 12 | 1,029 | 179.5 | 520.2 MB | 79.0 MB |
| 2026-12-29 | M5.5: cache-blocked matmul | stories15M | 12 | 8,145 | 992 | 70.3 MB | 5.6 MB |
| 2026-12-29 | M5.5: cache-blocked matmul | stories110M | 12 | 1,405 | 173.9 | 520.2 MB | 79.0 MB |

Peak memory includes the parts of the mapped model file that were read. Private memory leaves the file out, and is mostly the KV cache.

Steps 4 and 5 change only prompt processing, so the generation differences in those rows are noise.

## Quantization (M6)

Q4_0 keeps the token embeddings at Q8_0, as llama.cpp does. "Pure" makes them 4-bit too. Perplexity is on the full `models/tinystories.txt` (lower is better).

| Model | Format | Size | Peak memory | Perplexity | Change |
|---|---|---|---|---|---|
| stories15M | fp32 | 60.8 MB | 70.3 MB | 4.8887 | |
| stories15M | Q8_0 | 16.2 MB | 25.7 MB | 4.8920 | +0.07% |
| stories15M | Q4_0 | 13.2 MB | 22.7 MB | 5.4023 | +10.5% |
| stories15M | Q4_0 pure | 8.6 MB | 18.1 MB | 5.5351 | +13.2% |
| stories110M | fp32 | 438.4 MB | 520.2 MB | 3.7753 | |
| stories110M | Q8_0 | 116.4 MB | 198.6 MB | 3.7763 | +0.03% |
| stories110M | Q4_0 | 74.0 MB | 156.2 MB | 3.8271 | +1.4% |
| stories110M | Q4_0 pure | 61.7 MB | 143.9 MB | 3.8550 | +2.1% |

About 75 MB of the stories110M memory is the fp32 KV cache.

Speeds from `python tools/bench_models.py` with the eight model files, plugged in, 12 threads. Median of five rounds that alternate between the models; the range covers generation:

| Model | Format | Prompt tokens/s | Generation tokens/s | Range | Generation vs fp32 | Share of bandwidth ceiling |
|---|---|---|---|---|---|---|
| stories15M | fp32 | 9,260 | 1,256 | 1,187 to 1,365 | | |
| stories15M | Q8_0 | 9,095 | 2,291 | 2,114 to 2,733 | 1.8x | |
| stories15M | Q4_0 | 9,260 | 2,527 | 2,441 to 2,818 | 2.0x | |
| stories15M | Q4_0 pure | 8,927 | 2,541 | 2,335 to 3,050 | 2.0x | |
| stories110M | fp32 | 1,629 | 202 | 198 to 207 | | 68% |
| stories110M | Q8_0 | 1,548 | 480 | 447 to 488 | 2.4x | 43% |
| stories110M | Q4_0 | 1,362 | 519 | 513 to 569 | 2.6x | 29% |
| stories110M | Q4_0 pure | 1,436 | 594 | 534 to 611 | 2.9x | 28% |

- The ceiling is 130.7 GB/s divided by the model size. It doesn't apply to stories15M, which mostly or entirely fits in the caches.
- Q4_0 reads 36% fewer bytes than Q8_0 on stories110M but is only 8% faster, so memory is no longer the main limit there.
- Prompts are no faster than fp32, because the quantized kernels have no blocked version yet.
- fp32 is faster here than in the M5 rows above (202 against 174 tokens/s). Those were measured in a different session, so compare speeds only within one table.
- AVX-VNNI against plain AVX2 was measured only on battery: 247 and 243 tokens/s for Q8_0, 273 and 258 for Q4_0. Both differences are within the noise.
- On battery, fp32 fell to 118 tokens/s and measured bandwidth to 100 GB/s, so the script refuses to run unplugged.

## SmolLM2-135M against llama.cpp (M7)

`python tools/bench_llamacpp.py`: the same GGUF file, 12 threads, 128 prompt tokens, then 64 generated. llama.cpp is its official CPU-only build b13805 with default settings. The two programs alternate, three rounds of five runs each, and the table has the medians.

| Format | Size | Generation, tinyLLM | Generation, llama.cpp | tinyLLM reaches | Prompt, tinyLLM | Prompt, llama.cpp | tinyLLM reaches | Peak memory, tinyLLM | Peak memory, llama.cpp |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 540 MB | 100 | 145 | 69% | 825 | 3,452 | 24% | 555 MB | 587 MB |
| Q8_0 | 145 MB | 188 | 325 | 58% | 664 | 2,119 | 31% | 160 MB | 192 MB |
| Q4_0 | 92 MB | 173 | 414 | 42% | 524 | 3,343 | 16% | 107 MB | 199 MB |

**The laptop was running slowly in this session.** It was plugged in, but measured bandwidth was 101 GB/s instead of 131, and stories110M fp32 reached 128 tokens/s instead of 202. The cause is unknown. Both programs ran under the same conditions, so compare them with each other but not with the other tables.

Accuracy, on the same files:

| Format | Perplexity | Change | Greedy tokens that match llama.cpp | Average difference in log probability |
|---|---|---|---|---|
| fp32 | 8.8756 (PyTorch: 8.8756) | | 100 of 100 | 0.0008 |
| Q8_0 | 8.9552 | +0.9% | 96 of 100 | 0.088 |
| Q4_0 | 10.6888 | +20.4% | 100 of 100 | 0.075 |

The tokens are compared one step at a time, always continuing from llama.cpp's own text.

Where a generated token's time goes (Q8_0, 12 threads, timers in a scratch copy): matmul 62%, attention 32%, SiLU 4%, everything else 2%. SmolLM2 has 30 thin layers, so each token takes 211 matmuls of about 18 microseconds, and handing one job to 12 threads costs about 4.

Two changes, each compared by alternating builds (Q8_0, median tokens/s):

| Change | SmolLM2 prompt | SmolLM2 generation | stories110M prompt | stories110M generation | Kept |
|---|---|---|---|---|---|
| Before | 471 | 158 | 643 | 264 | |
| Compute RoPE angles once per batch, not per layer and head | 630 | 167 | 915 | 305 | Yes |
| Also store each head's keys and values together | 586 | 160 | 884 | 311 | No, no clear gain |

## Profile before M5 (step 1)

stories110M, scalar, one thread. Measured with timers around each kernel in a scratch copy, not with the Visual Studio profiler:

| Part | Share of time |
|---|---|
| Matmul in the layers | 88.9% |
| Matmul for the output | 8.7% |
| Attention: dot products, softmax and summing values | 1.8% |
| RMSNorm and RoPE | 0.4% |
| SiLU | 0.1% |

## Thread count

stories110M, with all of M5:

| Threads | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Generation, tokens/s | 64.4 | 80.6 | 120.4 | 148.4 | 156.9 | 174.1 | 174.6 | 176.8 | 145.2 |
| Prompt, tokens/s | 448 | 619 | 943 | 1,108 | 1,220 | 1,465 | 1,382 | 1,569 | 1,384 |

```mermaid
xychart-beta
    title "stories110M generation speed by thread count"
    x-axis "Threads" [1, 2, 4, 6, 8, 10, 12, 14, 16]
    y-axis "Tokens/s" 0 --> 200
    line [64.4, 80.6, 120.4, 148.4, 156.9, 174.1, 174.6, 176.8, 145.2]
```

Generation levels off from 10 threads. At 16 it drops: every job waits for all threads, and with no core free, any other program's work holds them up. The default is three quarters of the cores, 12 here.

## Does cache blocking help the prompt?

Three builds run alternately, five times each, 12 threads. Median prompt tokens/s:

| Model | One row and one vector at a time | 3 x 4 blocks | 3 x 4 blocks, chunks aligned to blocks |
|---|---|---|---|
| stories15M | 7,669 | 7,523 | 7,901 |
| stories110M | 989 | 1,401 | 1,543 |

On stories110M the final version is 56% faster than no blocking. On stories15M the differences are within the noise.

## What the KV cache changed

Time to process one more token of stories15M in M4, before the fast kernels (`token_times`):

| Tokens so far | With cache | Without cache |
|---|---|---|
| 16 | 6.60 ms | 40.7 ms |
| 32 | 6.59 ms | 78.4 ms |
| 64 | 6.63 ms | 154 ms |
| 128 | 6.80 ms | 299 ms |
| 256 | 6.94 ms | 623 ms |

## Memory bandwidth

Reading a 512 MB buffer with AVX2 (`memory_bandwidth`), median of 5 runs:

| Threads | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| GB/s | 33.5 | 59.7 | 95.4 | 110.8 | 126.3 | 130.7 |

The best, 130.7 GB/s, is 85% of the theoretical 153.6 GB/s. Four threads already reach 73% of that best.

## Ceiling

Generating a token reads every weight once, so bandwidth / model size limits the speed of models too big for the cache:

| Model | Size | Ceiling | M4 | M5 |
|---|---|---|---|---|
| stories110M fp32 | 438.4 MB | 298 tokens/s | 18.3 tokens/s (6%) | 173.9 tokens/s (58%) |

The M5 goal was at least 50%, about 149 tokens/s.
