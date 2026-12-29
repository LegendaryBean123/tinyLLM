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
