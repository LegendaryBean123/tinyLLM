# tinyLLM: build plan

A C++ program that loads pretrained Llama-style weights and generates text on the CPU, with no ML libraries. Python is used only to produce reference outputs for tests.

**Finished means:** it runs SmolLM2-135M from a GGUF file at fp32, int8, and 4-bit, matches reference outputs, and has a benchmark table comparing it with llama.cpp.

Do the milestones in order, and don't start one until the previous one's "Done when" list passes. A bug carried from M2 into M5 is very hard to find.

## Target machine

| | This machine | What it means for the plan |
|---|---|---|
| CPU | Core Ultra X7 358H, 16 cores, no hyperthreading | Core types run at different speeds, which affects threading (M5) |
| SIMD | AVX2, **no AVX-512** | Write AVX2 kernels only. AVX-VNNI (fast int8 dot products) is available |
| Memory | 32 GB LPDDR5X-9600, 128-bit | 153.6 GB/s theoretical; the CPU cores reach 130.7 GB/s (measured in M4) |
| Cache | 24 MB L2 in total, 18 MB L3 | A quantized 15M model fits in cache, so it can't demonstrate the bandwidth limit |
| Tools | MSVC 14.51, CMake 4.5, git, Python 3.14 with numpy | PyTorch is in `.venv`; set it up with `tools/requirements.txt` |

## Models

| Model | Shape | Used for |
|---|---|---|
| stories260K | dim 64, 5 layers, 8 heads, **4 KV heads**, vocab 512 | Fast tests. Its shared KV heads exercise code that stories15M doesn't. Needs its own tokenizer file |
| stories15M | dim 288, 6 layers, 6 heads, 6 KV heads, vocab 32000 | Main development model, M1 to M6 |
| stories110M | dim 768, 12 layers, 12 heads, 12 KV heads, vocab 32000 | Speed tests in M4 to M6, because it is too big for cache |
| SmolLM2-135M | dim 576, 30 layers, 9 heads, 3 KV heads, vocab 49152 | Final target, M7 |

The stories models are in the Hugging Face repo `karpathy/tinyllamas`. Download both versions of each: `.bin` for tinyLLM, and `.pt` for llama2.c's `model.py`, which can't load `.bin` directly.

Tokenizer files:
- **stories15M and stories110M:** `tokenizer.bin` and `tokenizer.model`, from the `karpathy/llama2.c` GitHub repo
- **stories260K:** `tok512.bin` and `tok512.model`, from the `stories260K` folder of the Hugging Face repo

The `.bin` files are for tinyLLM; the `.model` files are for the Python reference tokenizer.

`tools/download_models.py` downloads all of these and checks their hashes. Then `tools/dump_reference.py` and `tools/dump_text_reference.py` create the reference files the tests need.

## Code layout

```
src/
  main.cpp         command line
  mmap_file.*      read-only file mapping
  model.*          config, weight pointers, llama2.c loader
  gguf.*           GGUF loader (M7)
  forward.*        transformer
  kernels.*        matmul, rmsnorm, softmax: scalar and AVX2 versions
  quant.*          int8 and 4-bit formats (M6)
  tokenizer.*      SentencePiece-style BPE
  bpe_tokenizer.*  GPT-2-style BPE (M7)
  sampler.*        greedy, temperature, top-p
  threadpool.*     (M5)
tests/             unit tests and reference comparisons
tools/             Python: reference dumps, plots
bench/RESULTS.md   one row per measured change
```

Keep the scalar kernels permanently. They are what the fast ones are tested against.

---

## M0: Setup

- [x] Install CMake: `winget install Kitware.CMake`. Ninja is not needed, because the presets use the Visual Studio generator
- [x] `git init`; ignore `build/`, `models/`, and the Python virtual environment
- [x] Keep builds and models out of OneDrive (`C:\dev` is outside it)
- [x] CMake project: C++20, `/W4`, `/arch:AVX2`, Debug and Release, tests run by `ctest`
- [x] Virtual environment with PyTorch, for `tools/` only
- [x] Small startup report that uses CPUID to print AVX2, FMA, F16C, and AVX-VNNI support

**Done when:** a clean clone builds and a trivial test passes in both configurations.

## M1: Load weights

- [x] `MmapFile`: `CreateFileMapping` / `MapViewOfFile`, unmapped in the destructor
- [x] Parse the header, seven int32 values: `dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len`. A negative `vocab_size` means the output matrix is stored separately
- [x] Point into the mapping without copying, in this order: token embeddings; attention norms; wq; wk; wv; wo; FFN norms; w1; w2; w3; final norm; two unused RoPE tables; output matrix if separate. Each per-layer item is stored for all layers together
- [x] Reject truncated files and nonsensical headers

**Done when:**
- The computed size equals the file size exactly: 60,816,028 bytes for stories15M
- A few values from the first and last tensors match the same values read in numpy
- A truncated file gives a clear error, not a crash

## M2: Correct forward pass

Use plain scalar loops and reprocess the full sequence each time. Clarity matters here, speed doesn't.

- [x] First write `tools/dump_reference.py`: run llama2.c's `model.py` on fixed token IDs and save the output of every step in layer 0, the output of every layer, and the final logits
  - Pass `targets` to the model, or it returns logits for the last position only
  - Set `flash` to false on each attention module and register a causal `mask` buffer. The default built-in attention hides the scores and softmax output
- [x] Implement and test one at a time: matmul, RMSNorm (epsilon 1e-5), softmax, RoPE, attention, SwiGLU
- [x] Assemble the block: `x += attn(norm(x))`, then `x += ffn(norm(x))`
- [x] Comparison test that reports the **first** step that diverges

Likely bugs:
- RoPE pairs adjacent elements `(0,1), (2,3)...` here; the Hugging Face code pairs the two halves
- SwiGLU is `w2(silu(w1(x)) * w3(x))`, and swapping w1 and w3 still gives plausible text
- Missing causal mask, or missing `1/sqrt(head_dim)`

**Done when:** on both stories260K and stories15M, every step is within about 1e-4 relative error, logits are within about 1e-3, and the top token matches at every position. Error is the largest difference divided by the RMS of the expected values, except for attention weights, where it is the absolute difference: most are nearly zero, so even PyTorch fp32 is 3e-4 from fp64 by the RMS measure.

## M3: Generation

- [x] Add `sentencepiece` to the virtual environment as the reference tokenizer
- [x] Load `tokenizer.bin`: max token length, then a score, a length, and bytes per token
- [x] Encode: add BOS and a leading space, split into characters with byte fallback, then repeatedly merge the best-scoring pair
- [x] Decode, including raw-byte tokens such as `<0x0A>`
- [x] Sampler: greedy, temperature, top-p, with a fixed seed option
- [x] Command line: `tinyllm -m model.bin -p "Once upon a time" -n 200 --temp 0.8 --top-p 0.9 --seed 1`
- [x] `--perplexity file.txt` mode. M6 depends on it, and it's another correctness check now
  - Use `models/tinystories.txt` for every measurement in M3 and M6. `tools/download_models.py` creates it: 32 KB of whole stories from the TinyStories validation set
  - Split its tokens into non-overlapping chunks of 255, put BOS in front of each, and average the loss over all predicted tokens. Use the same chunks for every model: 256 positions is the most stories15M can handle

fp32 baseline on that text: 4.8887 for stories15M, 5.1424 for stories260K.

The stories260K tokenizer collapses repeated spaces, but `tok512.bin` doesn't record that. tinyLLM keeps them, as the main tokenizer does, so the stories260K comparison leaves those strings out.

**Done when:** token IDs match the reference tokenizer on about 20 strings (include emoji, accents, repeated spaces, and an empty string), greedy output matches llama2.c for 200 tokens, and perplexity matches PyTorch to 3 significant figures.

## M4: KV cache and benchmarking

- [x] Preallocate keys and values per layer, sized with `n_kv_heads`
- [x] Change the interface to `forward(token, position)`; stop cleanly when the context is full
- [x] `--bench` mode: prompt and generation tokens/s reported separately, median of 5 runs after a warm-up, plus peak memory (`GetProcessMemoryInfo`)
- [x] Small multithreaded memory-read benchmark to find the real bandwidth
- [x] Record the first rows in `bench/RESULTS.md`

**Done when:** logits with the cache match M2's at every position, and time per token no longer grows steeply with sequence length.

## M5: Speed

Make one change at a time. Each gets a test against the scalar version and a row in the results table.

1. [x] **Profile** (done with timers around each kernel). Matmul takes 97.6% of the time
2. [x] **AVX2 + FMA dot product**, with several accumulators to hide FMA latency
3. [x] **Thread pool** with persistent workers. Hand out small chunks of rows on demand: with an equal split, the fast cores wait for the slow ones. Plot tokens/s from 1 to 16 threads; the best count may be below 16
4. [x] **Batched prompt processing**: run many prompt tokens through each layer together, which turns matrix-vector work into matrix-matrix work
5. [x] **Cache-blocked matmul** for that batched path

Steps 4 and 5 speed up the prompt only. Generation handles one token at a time, so each weight is read once per token and there is nothing for blocking to reuse.

Result on stories110M: generation went from 18.3 to 174 tokens/s (58% of the ceiling), and the prompt from 23.9 to about 1,500. See `bench/RESULTS.md`.

**Done when:** M2 and M3 tests still pass, and fp32 generation on stories110M reaches at least 50% of `measured bandwidth / model size` (298 tokens/s, so at least 149), or you can show with a profile why it doesn't.

## M6: Quantization

Use the GGUF block layouts from the start so M7 can reuse the kernels:

| Format | Block of 32 weights | Shrink from fp32 |
|---|---|---|
| Q8_0 | fp16 scale + 32 int8 = 34 bytes | 3.76x |
| Q4_0 | fp16 scale + 16 bytes = 18 bytes | 7.1x |

- [x] Offline `quantize` tool that writes a new file, so peak memory reflects the small model
- [x] Scalar Q8_0 matmul: quantize the input vector to int8, take integer dot products per block, then scale. Norms stay fp32
- [x] AVX2 version, plus AVX-VNNI (M0 confirmed this CPU has it). The VNNI instruction needs unsigned x signed inputs, so move the signs from one operand to the other
- [x] The same for Q4_0: unpack 4-bit values to int8, then reuse the int8 dot product
- [x] Table of size, peak memory, perplexity, and both speeds for fp32, Q8_0, and Q4_0

Use stories15M and stories110M here. stories260K stays fp32 because its hidden size (172) isn't a multiple of 32.

Results, full text: Q8_0 perplexity is +0.07% on stories15M and +0.03% on stories110M. Q4_0 is +10.5% and +1.4%. Quantized files match llama.cpp's Python implementation byte for byte (`tools/check_quantized.py`).

Whole-model logits can't test the quantized kernels: a change of one part in a million flips int8 roundings, and that grows to several percent. So the kernels are compared matrix by matrix, on identical inputs.

Generation on stories110M: 202 tokens/s at fp32, 480 at Q8_0, 519 at Q4_0. Prompts are no faster than fp32, because the quantized kernels have no blocked version.

**Done when:** SIMD and scalar integer sums are identical, Q8_0 perplexity is within about 1% of fp32, and the Q4_0 loss is measured and reported.

## M7: Real model and llama.cpp comparison

- [x] GGUF parser: header, typed metadata, tensor table, aligned data. Dimensions are listed in the reverse of PyTorch's order. Read each tensor's type separately, since files mix them
- [x] Take settings from metadata, not constants: RoPE base (100000 for SmolLM2, 10000 for the stories models), norm epsilon, KV heads
- [x] GPT-2-style BPE tokenizer: byte-to-unicode mapping, pre-splitting rules, ranked merges, special tokens. This is a second tokenizer, not a tweak to the first
- [x] Create fp32, Q8_0, and Q4_0 files with llama.cpp's own conversion and quantization tools
- [x] Support Q4_0 and Q8_0 tensors in the same file. SmolLM2 has no separate output matrix, so llama.cpp's quantizer stores its token embeddings as Q8_0 even in a Q4_0 file
- [x] `--ctx` option, by default the model's maximum up to 2048. At SmolLM2's full 8192 context the fp32 KV cache is about 377 MB, several times the 4-bit model; 2048 needs about 94 MB
- [x] Benchmark against a CPU-only llama.cpp build with the same file, thread count, prompt, and token count

RoPE trap: llama.cpp's converter reorders the Q and K weights for Llama models so that adjacent pairing works. Your M2 RoPE is therefore right for GGUF files, but would be wrong for the original Hugging Face weights.

`tools/setup_smollm2.py` downloads everything and creates the GGUF files; `tools/dump_smollm2_reference.py` writes the references.

Results: token IDs match llama.cpp and the original tokenizer on 62 strings, including the 32 KB text. fp32 greedy output matches llama.cpp for 100 of 100 tokens, with log probabilities within 0.004, and perplexity equals PyTorch's (8.8756). tinyLLM generates at 69% of llama.cpp's speed at fp32, 58% at Q8_0 and 42% at Q4_0, and processes prompts at 16% to 31%. See `bench/RESULTS.md`.

One known difference: letters added in Unicode 16 are split as the original tokenizer does, while llama.cpp's older table treats them as symbols.

**Done when:** token IDs match llama.cpp on a varied test set, greedy fp32 output agrees with it for at least 50 tokens, and the comparison table is complete. Later differences can come from rounding, so check that the logits are close before treating one as a bug.

## M8: Write-up

- [x] README: what it does, how to build it, sample output
- [x] Chart of tokens/s after each optimization
- [x] Measured speed against the bandwidth ceiling at each precision
- [x] Explanation of the gap to llama.cpp, backed by profiles
  - The profiles pointed to attention, the quantized kernels, and too many small jobs. Fixing those took generation from 42-69% of llama.cpp's speed to 122-143%, and prompts from 16-31% to 72-124%
- [x] Repeat the llama.cpp comparison when the laptop runs at full speed (`memory_bandwidth` showed 128 to 131 GB/s; M7 had 101)

Theoretical ceilings for SmolLM2-135M (134.5M parameters) at the theoretical 153.6 GB/s and the 130.7 GB/s measured in M4:

| Precision | Size | Theoretical ceiling | Measured ceiling |
|---|---|---|---|
| fp32 | 538 MB | about 285 tokens/s | about 243 tokens/s |
| Q8_0 | 143 MB | about 1,070 tokens/s | about 914 tokens/s |
| Q4_0 | 90 MB | about 1,710 tokens/s | about 1,450 tokens/s |

The Q4_0 row counts the token embeddings as Q8_0, as llama.cpp writes them.

Expect to get close at fp32 and fall well short at Q4_0. As the model shrinks, compute and thread synchronization take over from memory as the limit. Showing where that happens is the most interesting result in the project.

---

## Good stopping points

- **After M3:** a working, verified text generator
- **After M6:** a complete performance project, on toy models
- **After M8:** the full version

## Out of scope

Training, GPU, other architectures, serving over a network, and batching multiple users.
