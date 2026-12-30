# tinyLLM

A language model inference engine written from scratch in C++20. It loads pretrained Llama-style models, including GGUF files, and generates text on the CPU without any machine learning library.

- **No dependencies:** only the C++ standard library and the Windows API. The program is a 200 KB executable.
- **Verified:** every step of the math is tested against PyTorch, and the output against llama.cpp.
- **Fast:** in my benchmark of SmolLM2-135M it generates text 1.2 to 1.4 times as fast as llama.cpp's CPU build.

```
> tinyllm -m stories110M-q8_0.bin -p "Once upon a time" -n 70 --seed 1
Once upon a time, there was a little boy named Timmy. Timmy loved to play with his
toys and run around outside. One day, Timmy's mommy told him that he had to go to
school to learn math. Timmy didn't like math very much, but he knew he had to go.
When Timmy got to
```

## What's inside

| Part | How it works |
|---|---|
| [Model loading](src/model.cpp) | Memory-maps the file and uses the weights in place. Has its own [GGUF parser](src/gguf.cpp) |
| [Transformer](src/decoder.cpp) | RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU, KV cache |
| [Tokenizers](src/tokenizer.cpp) | SentencePiece-style BPE, and [GPT-2-style BPE](src/bpe_tokenizer.cpp) with Unicode-aware word splitting |
| [Quantization](src/quant.cpp) | 8-bit and 4-bit weights in llama.cpp's Q8_0 and Q4_0 formats |
| [Kernels](src/quant_avx2.cpp) | AVX2, FMA and AVX-VNNI, chosen at run time. Every one has a scalar version it is tested against |
| [Thread pool](src/threadpool.cpp) | Hands out small pieces of work on demand, because this CPU's cores run at different speeds |

[src/forward.cpp](src/forward.cpp) is a second, deliberately simple implementation of the whole model. It is slow, easy to read, and the reference for the fast one.

## Speed

![Bar chart of tokens per second on stories110M after each optimization. Generation rises from 17 to 914, and prompt processing from 22 to 3,952.](bench/history.svg)

### Against llama.cpp

SmolLM2-135M, with the same GGUF file, 12 threads and token counts, in tokens per second:

| Format | Generation: tinyLLM | llama.cpp | Prompt: tinyLLM | llama.cpp | Peak memory: tinyLLM | llama.cpp |
|---|---|---|---|---|---|---|
| fp32 | **182** | 149 | 2,955 | **3,350** | 558 MB | 587 MB |
| 8-bit | **475** | 356 | **2,529** | 2,043 | 164 MB | 192 MB |
| 4-bit | **607** | 424 | 2,298 | **3,202** | 111 MB | 199 MB |

This is one small model on one laptop (Intel Core Ultra X7 358H), against llama.cpp's official CPU build b13805 with default settings. llama.cpp supports far more models and hardware, and other combinations may rank differently.

### What limits it

Generating a token reads every weight once, so memory bandwidth (131 GB/s here) divided by the model's size is a hard ceiling:

| SmolLM2-135M | Ceiling | Reached | Share |
|---|---|---|---|
| fp32 | 243 tokens/s | 182 | 75% |
| 8-bit | 914 | 475 | 52% |
| 4-bit | 1,450 | 607 | 42% |

At fp32, memory is the main limit. As the weights shrink, arithmetic and handing work to the threads take over, so halving the bits no longer doubles the speed. [bench/RESULTS.md](bench/RESULTS.md) has all the measurements and profiles.

## Accuracy

| Check | Result |
|---|---|
| Intermediate steps against PyTorch | Within 1e-4 at every step |
| Greedy text against llama.cpp, SmolLM2 fp32 | 100 of 100 tokens match |
| Tokenizer against llama.cpp and the original | Identical on 62 strings, from emoji to source code |
| Perplexity against PyTorch, SmolLM2 fp32 | 8.8756 in both |

Quantization costs some quality. Perplexity measures how surprised the model is by real text, so lower is better:

| Model | fp32 | 8-bit | 4-bit |
|---|---|---|---|
| SmolLM2-135M | 8.8756 | 8.9616 (+1.0%) | 10.6918 (+20.5%) |
| stories110M | 3.7753 | 3.7765 (+0.03%) | 3.8263 (+1.4%) |

## Build and run

You need Windows, Visual Studio with C++, CMake 3.25 or newer, Python 3, and a CPU with AVX2, FMA and F16C.

```
cmake --preset default
cmake --build --preset release

python -m venv .venv
.venv\Scripts\python tools\download_models.py

build\Release\tinyllm.exe -m models\stories15M.bin -p "Once upon a time"
```

The download is about 560 MB. To make a smaller, faster model:

```
build\Release\quantize.exe models\stories110M.bin models\stories110M-q8_0.bin q8_0
```

For SmolLM2-135M, the setup script downloads the model and llama.cpp, and converts the model with llama.cpp's own tools (about 1.5 GB):

```
.venv\Scripts\python -m pip install -r tools\requirements.txt
.venv\Scripts\python tools\setup_smollm2.py
build\Release\tinyllm.exe -m models\smollm2\smollm2-135m-q8_0.gguf -p "The capital of France is"
```

Run `tinyllm` with an unknown option, such as `--help`, to list all the options. They include temperature, top-p, seed, context size, threads, `--perplexity` and `--bench`.

### Tests

```
ctest --preset release
```

Tests that need a downloaded or generated file are skipped if it is missing. The scripts `dump_reference.py`, `dump_text_reference.py` and `dump_smollm2_reference.py` in [tools](tools) create the reference files.

## Limitations

- Windows and MSVC only
- GGUF support covers Llama models in F32, Q8_0 or Q4_0 that use SmolLM's tokenizer
- No chat mode; these are small base models that continue text, and they often get facts wrong

## Credits

- [llama2.c](https://github.com/karpathy/llama2.c) and the tinyllamas models by Andrej Karpathy. Its `model.py` is included under the MIT license
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF and quantization formats, and as a reference
- [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by Hugging Face, and the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset
- Built with Claude Code as an AI coding assistant

## License

[MIT](LICENSE). The files in [tools/llama2c](tools/llama2c) are by Andrej Karpathy, under [their own MIT license](tools/llama2c/LICENSE).
