# tinyLLM: project notes

Raw material for the README and a portfolio blurb. Covers M0 to M8, as of 2026-12-30. Milestones are defined in `PLAN.md`.

## In one sentence

A C++20 program that loads pretrained Llama-style weights and generates text on the CPU, with no ML libraries, checked step by step against PyTorch.

## Status

| Milestone | State |
|---|---|
| M0 Setup, M1 Load weights, M2 Forward pass, M3 Text generation, M4 KV cache and benchmarks, M5 AVX2 and threading, M6 Quantization, M7 SmolLM2 and llama.cpp comparison, M8 Write-up and final optimizations | Done |

**Don't claim:** that it is faster than llama.cpp in general. It generates faster on one small model, on one laptop, and is slower on fp32 and 4-bit prompts. Don't claim either that it loads any GGUF file. It loads Llama models in F32, Q8_0 or Q4_0 with SmolLM's tokenizer.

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

### Speed (fp32, as measured in M4 and M5)

Final speeds are in the next sections and in `bench/RESULTS.md`.

| | stories15M | stories110M |
|---|---|---|
| Generation, scalar on 1 thread | 147 tokens/s | 18.3 tokens/s |
| Generation, AVX2 on 1 thread | 409 tokens/s | 66.9 tokens/s |
| Generation, AVX2 on 12 threads | about 990 tokens/s | 174 tokens/s |
| Prompt, scalar on 1 thread | 374 tokens/s | 23.9 tokens/s |
| Prompt, AVX2 on 12 threads, batched and cache-blocked | about 7,900 tokens/s | about 1,540 tokens/s |
| Peak memory, including the mapped model | 70 MB | 520 MB |

- **Overall on stories110M:** generation is 9.5 times faster than the scalar version, and prompt processing about 65 times faster.

- **KV cache:** at 256 tokens of context, stories15M takes 6.9 ms per new token instead of 623 ms, about 90 times faster (scalar code). The logits were bit-for-bit identical to the uncached version.
- **Memory bandwidth:** 130.7 GB/s measured, 85% of the theoretical 153.6 GB/s. That caps stories110M at about 298 tokens/s, and generation now reaches 58% of that.
- Full tables are in `bench/RESULTS.md`.

### Quantization

| | fp32 | 8-bit (Q8_0) | 4-bit (Q4_0) |
|---|---|---|---|
| stories110M size | 438 MB | 116 MB | 74 MB |
| stories110M perplexity | 3.7753 | 3.7763 (+0.03%) | 3.8271 (+1.4%) |
| stories15M perplexity | 4.8887 | 4.8920 (+0.07%) | 5.4023 (+10.5%) |
| stories110M generation | 202 tokens/s | 480 tokens/s (2.4x) | 519 tokens/s (2.6x) |
| stories110M peak memory | 520 MB | 199 MB | 156 MB |

- The formats are those of llama.cpp, and the files match its Python implementation byte for byte.
- 4-bit costs the small model much more quality than the large one.
- 4-bit is only 8% faster than 8-bit despite reading 36% fewer bytes: compute, not memory, has become the main limit.
- These speeds come from a later session than the fp32 table above, where the same fp32 model measured 174 tokens/s. Compare speeds only within one table.

### Final speed

stories110M, every version measured in one session, tokens/s:

| | Generation | Prompt |
|---|---|---|
| Scalar, 1 thread | 17 | 22 |
| Final, fp32 | 239 (14 times faster) | 3,952 (183 times faster) |
| Final, 8-bit | 689 (41 times) | 3,504 |
| Final, 4-bit | 914 (54 times) | 3,207 |

### SmolLM2-135M against llama.cpp

| | fp32 | 8-bit (Q8_0) | 4-bit (Q4_0) |
|---|---|---|---|
| Generation, tinyLLM and llama.cpp | 182 and 149 tokens/s (1.22x) | 475 and 356 (1.34x) | 607 and 424 (1.43x) |
| Prompt, tinyLLM and llama.cpp | 2,955 and 3,350 tokens/s (0.88x) | 2,529 and 2,043 (1.24x) | 2,298 and 3,202 (0.72x) |
| Peak memory, tinyLLM and llama.cpp | 558 and 587 MB | 164 and 192 MB | 111 and 199 MB |
| Perplexity | 8.8756, equal to PyTorch | 8.9616 (+1.0%) | 10.6918 (+20.5%) |
| Share of the bandwidth ceiling | 75% | 52% | 42% |

- fp32 greedy output matches llama.cpp for 100 of 100 tokens, and token IDs match on 62 varied strings.

### Code

| | |
|---|---|
| C++ source | about 3,490 lines, plus a generated Unicode table |
| C++ tests | about 1,780 lines, plus 145 for standalone benchmarks |
| Python reference and download tools | about 910 lines, plus llama2.c's `model.py` |
| Tests | 30, passing in Debug and Release |
| Compiler warnings at `/W4` | 0 |
| Dependencies of the program | C++ standard library and Windows API only |
| Release executable | 201 KB (uses the shared Microsoft C++ runtime) |

### Test machine

Intel Core Ultra X7 358H, 16 cores, 32 GB memory, Windows 11, MSVC 14.51. AVX2, FMA, F16C and AVX-VNNI are available; AVX-512 is not.

## What it does today

- Memory-maps the model file and uses the weights in place, without copying them
- Implements the Llama architecture: RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU
- Loads GGUF files made by llama.cpp, taking all settings and the tokenizer from the file
- Tokenizes with SentencePiece-style BPE, including raw-byte fallback, or GPT-2-style BPE with Unicode-aware word splitting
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

### 8. A bug that appeared only with one thread

- **Problem:** the thread pool promised to hand out work in small pieces, but with one thread it passed everything in a single call. The attention code relied on the promise, so it computed only the first head.
- **How it was found:** a new unit test for the pool failed. The model tests passed, because they all used four threads.
- **Fix:** the pool now keeps its promise at any thread count, and the model test runs with 1, 3 and 8 threads. That test gives wrong results at every position if the bug is put back.
- **Lesson:** test the simplest configuration too.

### 9. More threads made it slower

- **Problem:** on a 16-core CPU, generation peaked at about 177 tokens/s with 14 threads and fell to 145 with 16.
- **Likely cause:** every step waits for all threads, so with no core free, any other program's work delays everyone.
- **Fix:** hand out small pieces of work on demand, since the cores run at different speeds, and use three quarters of the cores by default.

### 10. A benchmark too noisy to trust

- **Problem:** two runs minutes apart disagreed on whether a small change to the matmul helped.
- **Fix:** build every variant and alternate between them, five runs each. The change was worth about 10% on stories110M, and nothing measurable on stories15M.

### 11. When a tiny difference grows to 23%

- **Problem:** with quantized weights, the fast code and the scalar reference disagreed by up to 23% in the logits.
- **Investigation:** I nudged the scalar code's own input by one part in a million. Its output moved by up to 40%, while the fp32 model barely moved. So the model was sensitive, not the fast code wrong.
- **Cause:** a tiny change can flip a value from one int8 step to the next, and later layers amplify it.
- **Fix:** instead of a loose limit, stricter tests in the right places. The kernels are compared on every matrix with identical inputs, and results must be bit-for-bit identical for any batch size or thread count.

### 12. A slowdown with the wrong explanation

- **Problem:** after the quantization work, fp32 generation had dropped from 174 to 118 tokens/s.
- **First explanation:** the previous version was now just as slow, and the laptop was on battery. So I blamed the battery, and made the benchmark scripts refuse to run on it.
- **What was wrong:** later the laptop ran just as slowly while plugged in, and then at full speed on battery. The scripts had been blocking good sessions and allowing a bad one.
- **Fix:** the scripts now measure memory bandwidth before and after each benchmark, since it shows the slowdown directly. The real cause is still unknown.
- **Lesson:** one coincidence isn't a cause. Check the thing that matters, not a stand-in for it.

### 13. The same angles, computed 360 times

- **Problem:** SmolLM2 ran at a much smaller share of its speed limit than stories110M.
- **Cause:** the rotary embedding recomputed its cosines and sines for every head in every layer, on one thread. In 12 layers this went unnoticed; SmolLM2 has 30.
- **Fix:** compute them once per batch. Prompts became about 35 to 40% faster on both models.
- **Also tried:** storing each head's cache together. It made no clear difference, so I took it out again. (It paid off in M8, once attention itself was fast.)

### 14. Which Unicode?

- **Problem:** the tokenizer splits text by letters and digits, and my table disagreed with llama.cpp's on 4,382 characters.
- **Investigation:** all of them were added in Unicode 16, and llama.cpp's table is older. I tested the original tokenizer on those characters, and it uses Unicode 16.
- **Decision:** follow the original.

### 15. Catching up with llama.cpp by looking in the right place

- **Problem:** in the first comparison, tinyLLM generated at 42% to 69% of llama.cpp's speed, and processed prompts at 16% to 31%.
- **Expected cause:** the matrix kernels.
- **What the profile showed:** on fp32 prompts, attention took 38% of the time for very little arithmetic. It used a scalar `exp` and went through memory for every earlier token.
- **Fix:** AVX2 attention first, then kernels that work on four vectors or rows at once, fewer and larger thread jobs, and larger batches. Each was compared by alternating builds.
- **Result:** generation 1.2 to 1.4 times llama.cpp's speed on this model and laptop, and prompts 0.7 to 1.2 times.

### 16. Was that a coin flip or a bug?

- **Problem:** after the new kernels, a quantized model picked a different token from the reference at 1 of 64 positions.
- **Tempting answer:** "just rounding", and loosen the test.
- **Investigation:** I changed one layer's norm in the reference by a few parts in a million, 11 times. The gap between those two tokens moved between -0.12 and +0.15, and up to 2 of 64 picks changed.
- **Fix:** test limits based on that measurement, while the kernels are still compared strictly on identical inputs.

## Known limitations

- Needs a CPU with AVX2, FMA and F16C.
- Windows and MSVC only.
- Of GGUF files, loads only Llama models in F32, Q8_0 or Q4_0 with SmolLM's tokenizer rules. Otherwise only llama2.c's fp32 format and its own quantized files.
- Special tokens can't be written in a prompt, so there is no chat mode.
- 4-bit prompts are slower than llama.cpp's, which rearranges the weights at load time.
- The stories models write simple children's stories, and SmolLM2-135M is a small base model. None is a chat model.

## Draft blurbs

**Short**

> tinyLLM is a from-scratch LLM inference engine in C++20. It loads pretrained Llama-style models and generates text on the CPU with no ML libraries, and its results are verified step by step against PyTorch.

**Longer**

> I built tinyLLM to understand how language models work below the library level. It memory-maps the model weights and implements the tokenizer, transformer and sampler in C++20, using only the standard library and the Windows API. Every step of the first layer, and the output of every layer, is tested against PyTorch. On a 15-million-parameter model, 200 greedily generated tokens match exactly and perplexity agrees to four decimal places. I also planted bugs on purpose to confirm that the tests catch them. Using AVX2, a thread pool and cache blocking, a 110-million-parameter model generates 239 tokens per second on a laptop, 14 times faster than my scalar version and 80% of what the memory bandwidth allows. 8-bit weights raise that to 689 with almost no loss of quality. It also runs SmolLM2-135M from GGUF files. There it matches llama.cpp token for token over 100 tokens and, on my laptop, generates 1.2 to 1.4 times as fast.

**Resume bullets**

- Built an LLM inference engine in C++20 with no ML libraries, including the BPE tokenizer, transformer and sampling
- Matched PyTorch within a 1e-4 error limit at every compared step, with identical greedy output over 200 tokens on two models
- Sped up fp32 generation 14 times and prompt processing about 180 times over scalar code on a 110M-parameter model, using AVX2, a thread pool and cache-blocked matrix multiplication
- Added 8-bit and 4-bit weights and a GGUF loader; generates 1.2 to 1.4 times as fast as llama.cpp's CPU build on SmolLM2-135M on the test laptop
- Designed a comparison test that names the first diverging step, and validated it by planting five realistic bugs

## Fill in later

- [x] Chart of the speedup from each optimization, from the table in `bench/RESULTS.md` (M8)
- [x] Size, memory, speed and perplexity at fp32, 8-bit and 4-bit (M6)
- [x] Comparison with llama.cpp on SmolLM2-135M (M7)
- [x] The same comparison with the laptop at full speed

## Credits

- Models and reference implementation: Andrej Karpathy's llama2.c and tinyllamas (`model.py` is included under its MIT license)
- SmolLM2-135M: Hugging Face (Apache 2.0). GGUF conversion, quantization and reference results: llama.cpp (MIT)
- Perplexity text: the TinyStories dataset (CDLA-Sharing-1.0)
- Built with Claude Code as an AI coding assistant
