# Benchmark results

Machine: Core Ultra X7 358H (16 cores, no AVX-512), 32 GB LPDDR5X-9600, Windows 11, MSVC 14.51, Release build. Plugged in, Samsung power plan, nothing else running on purpose.

## Speed

One row per change. Each is `tinyllm -m MODEL --bench`: 128 prompt and 64 generated tokens, median of 5 runs after a warm-up. Prompt speed is higher because only the last prompt token needs logits.

| Date | Change | Model | Threads | Prompt tokens/s | Generation tokens/s | Peak memory | Peak private memory |
|---|---|---|---|---|---|---|---|
| 2026-12-29 | M4: KV cache, scalar fp32 | stories15M | 1 | 374.1 | 147.0 | 68.8 MB | 4.5 MB |
| 2026-12-29 | M4: KV cache, scalar fp32 | stories110M | 1 | 23.9 | 18.3 | 518.1 MB | 77.4 MB |

Peak memory includes the parts of the mapped model file that were read. Private memory leaves the file out, and is mostly the KV cache.

## What the KV cache changed

Time to process one more token of stories15M (`token_times`):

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

| Model | Size | Ceiling | Now | Share of ceiling |
|---|---|---|---|---|
| stories110M fp32 | 438.4 MB | 298 tokens/s | 18.3 tokens/s | 6% |

M5 aims for at least 50%, which is about 149 tokens/s.
