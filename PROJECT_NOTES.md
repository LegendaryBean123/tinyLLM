# tinyLLM: project notes

Raw material for the README and a portfolio blurb. Covers M0 to M4, as of 2026-12-29. Milestones are defined in `PLAN.md`.

## In one sentence

A C++20 program that loads pretrained Llama-style weights and generates text on the CPU, with no ML libraries, checked step by step against PyTorch.

## Status

| Milestone | State |
|---|---|
| M0 Setup, M1 Load weights, M2 Forward pass, M3 Text generation, M4 KV cache and benchmarks | Done |
| M5 AVX2 and threading | Next |
| M6 int8 and 4-bit, M7 SmolLM2 and llama.cpp comparison, M8 Write-up | Planned |

**Don't claim yet:** quantization, SIMD, multithreading, GGUF support, SmolLM2 support, or a llama.cpp comparison. The current math is plain single-threaded scalar code, so the speeds below are a baseline, not a selling point.

## Key stats

### Accuracy against PyTorch (fp32)

| | stories260K | stories15M |
|---|---|---|
| Parameters | 260,032 | 15,191,712 |
| Tokens in the step-by-step comparison | 512 | 64 |
| Worst error in any intermediate step (limit 1e-4) | 6.1e-5 | 6.2e-5 |
| Logits error (limit 1e-3) | 9.9e-6 | 4.5e-6 |
| Most likely token matches | 512 of 512 | 64 of 64 |
| Greedy generation matches | 200 of 200 tokens | 200 of 200 tokens |
| Perplexity, tinyLLM and PyTorch | 5.1424 | 4.8887 |

- Error is the largest difference divided by the RMS of the expected values. Attention weights use the absolute difference instead (see issue 1).
- Perplexity is measured on 32 KB of TinyStories validation text: 8,691 tokens for stories15M and 15,695 for stories260K. For stories15M, the text was compared in five parts, which agreed to at least 6 figures.
- The tokenizer matches SentencePiece on 24 test strings for stories15M (emoji, accents, Japanese, Cyrillic, repeated spaces, empty input) and 18 for stories260K, plus the full perplexity text for both.

### Speed (scalar, one thread, fp32)

| | stories15M | stories110M |
|---|---|---|
| Prompt | 374 tokens/s | 23.9 tokens/s |
| Generation | 147 tokens/s | 18.3 tokens/s |
| Peak memory, including the mapped model | 69 MB | 518 MB |

- **KV cache:** at 256 tokens of context, stories15M takes 6.9 ms per new token instead of 623 ms, about 90 times faster. The logits are bit-for-bit identical to the uncached version.
- **Memory bandwidth:** 130.7 GB/s measured, 85% of the theoretical 153.6 GB/s. That caps stories110M at about 298 tokens/s, and the baseline reaches 6% of it.
- Full tables are in `bench/RESULTS.md`.

### Code

| | |
|---|---|
| C++ source | about 1,480 lines |
| C++ tests | about 830 lines, plus 140 for standalone benchmarks |
| Python reference and download tools | about 350 lines, plus llama2.c's `model.py` |
| Tests | 17, passing in Debug and Release |
| Compiler warnings at `/W4` | 0 |
| Dependencies of the program | C++ standard library and Windows API only |
| Release executable | 109 KB (uses the shared Microsoft C++ runtime) |

### Test machine

Intel Core Ultra X7 358H, 16 cores, 32 GB memory, Windows 11, MSVC 14.51. AVX2, FMA, F16C and AVX-VNNI are available; AVX-512 is not.

## What it does today

- Memory-maps the model file and uses the weights in place, without copying them
- Implements the Llama architecture: RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU
- Tokenizes with SentencePiece-style BPE, including raw-byte fallback for characters outside the vocabulary
- Samples greedily, or with temperature and top-p, with repeatable seeds
- Measures perplexity on a text file
- Rejects truncated, oversized or nonsensical model files with a clear error

Sample, from stories15M at temperature 0.8, top-p 0.9, seed 1:

> Once upon a time, there was a little boy named Timmy. Timmy loved to play with his toys and run around outside. One day, Timmy's mommy asked him to clean up his toys. Timmy didn't want to clean up, but his mommy said it was important

## Issues and what they taught

### 1. A failing test where the measurement was wrong, not the code

- **Problem:** one step, the attention weights on stories260K, failed at 5.3e-4 against a limit of 1e-4. Every step after it passed.
- **Investigation:** I ran PyTorch in fp64 as a more exact answer. PyTorch's own fp32 result was 3.2e-4 away from it by the same measure, so no fp32 program could reliably pass.
- **Cause:** most attention weights are nearly zero, so dividing by their RMS exaggerated tiny differences.
- **Fix:** compare that step by absolute difference, since the weights are probabilities. The result is 1.4e-5.
- **Lesson:** find out why a test fails before loosening it.

### 2. Bugs that still produce plausible text

- **Problem:** mistakes such as swapping two feed-forward matrices can still give readable output, so reading the text proves little.
- **Approach:** compare every intermediate step in the first layer, and every layer's output, with PyTorch. The test names the first step that differs.
- **Check:** I planted five bugs: swapped matrices, no causal mask, no score scaling, wrong rotary pairing, and wrong KV head. The test caught all five at the step where each began.
- **Lesson:** the KV head bug was invisible on stories15M, which matched perfectly with the bug in place. Only stories260K shares KV heads, so the smallest model is an essential test.

### 3. A weight file with no labels

- **Problem:** the format is a 28-byte header followed by unnamed numbers. Several matrices are the same size, so reading them in the wrong order would still pass a file size check.
- **Fix:** one function describes the layout and drives both the size check and the pointers. Separately, a Python script compares every weight with the original checkpoint by name.

### 4. Two tokenizers with different rules for spaces

- **Problem:** the small model's tokenizer strips and collapses spaces, while the main one keeps them. The small model's exported file doesn't record this.
- **Decision:** follow the main tokenizer, leave the affected strings out of the small model's test, and document the limitation.

### 5. Making the tokenizer fast enough for long text

- **Problem:** the simple method rescans the whole text after every merge, so its cost grows with the square of the length.
- **Fix:** a priority queue of possible merges over a linked list of pieces. Outdated entries are skipped when they reach the front.

### 6. Reference code that hides what you need

- **Problem:** by default, llama2.c's `model.py` returns only the last position's logits, and PyTorch's built-in attention hides the intermediate scores.
- **Fix:** request logits for every position and switch to its manual attention path, without editing the reference file.

### 7. A wrong estimate in the plan

- **Problem:** the plan put the 4-bit SmolLM2 file at 76 MB. llama.cpp's source shows that it stores this model's token embeddings as 8-bit even in a 4-bit file.
- **Fix:** the estimate is now about 90 MB, and the theoretical speed ceiling dropped from about 2,030 to 1,710 tokens/s.

## Known limitations

- Slow for its hardware so far: one thread and no SIMD. M5 addresses this.
- Windows and MSVC only.
- Loads only llama2.c's fp32 format.
- The models write simple children's stories. They are not chat models.

## Draft blurbs

**Short**

> tinyLLM is a from-scratch LLM inference engine in C++20. It loads pretrained Llama-style models and generates text on the CPU with no ML libraries, and its results are verified step by step against PyTorch.

**Longer**

> I built tinyLLM to understand how language models work below the library level. It memory-maps the model weights and implements the tokenizer, transformer and sampler in C++20, using only the standard library and the Windows API. Every step of the first layer, and the output of every layer, is tested against PyTorch. On a 15-million-parameter model, 200 greedily generated tokens match exactly and perplexity agrees to four decimal places. I also planted bugs on purpose to confirm that the tests catch them. A KV cache makes each new token about 90 times cheaper at 256 tokens of context. Next steps are AVX2 and multithreading, and 4-bit quantization, benchmarked against llama.cpp.

**Resume bullets**

- Built an LLM inference engine in C++20 with no ML libraries, including the BPE tokenizer, transformer and sampling
- Matched PyTorch within a 1e-4 error limit at every compared step, with identical greedy output over 200 tokens on two models
- Designed a comparison test that names the first diverging step, and validated it by planting five realistic bugs

## Fill in later

- [ ] Speedup from each optimization, with a chart (M5)
- [ ] Size, memory, speed and perplexity at fp32, 8-bit and 4-bit (M6)
- [ ] Comparison with llama.cpp on SmolLM2-135M (M7)

## Credits

- Models and reference implementation: Andrej Karpathy's llama2.c and tinyllamas (`model.py` is included under its MIT license)
- Perplexity text: the TinyStories dataset (CDLA-Sharing-1.0)
- Built with Claude Code as an AI coding assistant
