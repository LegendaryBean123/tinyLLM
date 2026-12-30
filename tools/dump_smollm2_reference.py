"""Save llama.cpp and PyTorch results for SmolLM2-135M, for the C++ tests.

Usage: python tools/dump_smollm2_reference.py
Needs the files that tools/setup_smollm2.py creates.

Writes one .ref file next to each GGUF file, in the format of dump_text_reference.py
plus one line per generated token with llama.cpp's most likely tokens at that step:
  top N ID LOGPROB ID LOGPROB ...
Token IDs, greedy text and log probabilities come from llama.cpp. The perplexity chunks
come from PyTorch with the original weights, and only the fp32 file has them. The script
also reports whether PyTorch agrees with llama.cpp on everything else.
"""
import json
import pathlib
import subprocess
import time
import urllib.request

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from dump_text_reference import CASES, CHUNK, PROMPT, hexed

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILES = ROOT / "models/smollm2"
SERVER = ROOT / "external/llama-bin/llama-server.exe"
URL = "http://127.0.0.1:18080"
BOS = 0
N_GENERATED = 100
N_TOP = 10

MORE_CASES = [
    "I'm sure they've said we'll go, isn't it? He'd say you're right. IT'S 'sudden' 'tis",
    "x=1+22-333*4444; y = 3.14159e-10", "in 2024 there were 1,000,000 people", "a1b22c333", "  12  34",
    "\n\n\n", "\r\n\r\n", " \n \n x", "a\n b\n  c\n   d", "tab\t\tthen  \t mixed", "end with newline\n",
    "    def f(self):\n        return self.x[0]\n\n\nclass A:\n    pass\n",
    "<|endoftext|>", "<|im_start|>user\nHi<|im_end|>", "a\u00a0b\u3000c\u2003 d\u0085e", "½ ² Ⅷ ٣٤٥ १२३ 一二三",
    "中文字符和한국어 텍스트", "नमस्ते दुनिया", "مرحبا بالعالم", "ẞ ﬁ Ǆ ʰ", "e\u0301\u0302\u0303", "🏳️‍🌈🇫🇷👍🏽",
    "\u0004\u0006x\u0013", "\u0000a", "'", "''s", "' s", "$100 & 50% #tag @user ~/path/to_file.txt",
    "https://example.com/a?b=c&d=%20e#f", "<html><body class=\"x\">&nbsp;</body></html>", "…—–‘’“”«»",
    "supercalifragilisticexpialidocious antidisestablishmentarianism", "ALL CAPS and CamelCaseWords",
    "∑∫√∞≠≤ αβγδ ℝ∈∉", "\ufeffBOM", "zero\u200bwidth\u200djoin", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𠜎𠜱",
]


def post(path, **body):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as r:
        return json.load(r)


def start_server(model):
    # fp32 keys and values, as in tinyLLM; llama.cpp's default is fp16.
    server = subprocess.Popen(
        [SERVER, "-m", model, "--host", "127.0.0.1", "--port", "18080", "-c", "1024", "-np", "1",
         "-t", "8", "-ctk", "f32", "-ctv", "f32", "--offline"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        if server.poll() is not None:
            raise SystemExit("llama-server stopped early; is the port in use?")
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            return server
        except OSError:
            time.sleep(0.1)
    server.kill()
    raise SystemExit("llama-server didn't start")


def tokenize(text):
    return post("/tokenize", content=text, add_special=False, parse_special=False)["tokens"]


def write_generation(f):
    """Returns the prompt and generated IDs, and the top tokens of each step."""
    prompt = tokenize(PROMPT)
    result = post("/completion", prompt=prompt, n_predict=N_GENERATED, temperature=0, ignore_eos=False,
                  n_probs=N_TOP, return_tokens=True, cache_prompt=False)
    ids = prompt + result["tokens"]
    print("greedy", hexed(PROMPT), len(ids), *ids, file=f)
    tops = [[(t["id"], t["logprob"]) for t in step["top_logprobs"]]
            for step in result["completion_probabilities"]]
    for top in tops:
        print("top", len(top), *(v for pair in top for v in pair), file=f)
    return ids, len(prompt), tops


@torch.inference_mode()
def main():
    text = (ROOT / "models/tinystories.txt").read_bytes().decode()
    original = Tokenizer.from_file(str(FILES / "hf/tokenizer.json"))
    original.encode_special_tokens = True  # as ordinary text
    model = AutoModelForCausalLM.from_pretrained(FILES / "hf", dtype=torch.float32)

    for name in ["f32", "q8_0", "q4_0"]:
        gguf = FILES / f"smollm2-135m-{name}.gguf"
        server = start_server(gguf)
        try:
            with open(gguf.with_suffix(".ref"), "w", newline="\n") as f:
                if name == "f32":
                    cases = CASES + MORE_CASES + [text]
                    for case in cases:
                        ids = tokenize(case)
                        expected = original.encode(case).ids
                        if ids != expected:
                            print("tokenizers disagree on", ascii(case[:60]), ids[:20], expected[:20])
                        print("encode", hexed(case), hexed(original.decode(ids, skip_special_tokens=False)),
                              len(ids), *ids, file=f)
                    print(f"{len(cases)} strings; the text is {len(ids)} tokens")
                    text_ids = ids
                generated, n_prompt, tops = write_generation(f)
                if name == "f32":
                    logprobs = model(torch.tensor([generated])).logits[0].double().log_softmax(-1)
                    matches = sum(int(logprobs[n_prompt - 1 + i].argmax()) == generated[n_prompt + i]
                                  for i in range(len(tops)))
                    worst = max(abs(logprobs[n_prompt - 1 + i][t].item() - p)
                                for i, top in enumerate(tops) for t, p in top)
                    print(f"PyTorch picks the same token at {matches} of {len(tops)} steps; "
                          f"largest log probability difference {worst:.2e}")
                    total = 0.0
                    for i in range(0, len(text_ids), CHUNK):
                        chunk = text_ids[i:i + CHUNK]
                        logits = model(torch.tensor([[BOS] + chunk[:-1]])).logits[0].double()
                        nll = F.cross_entropy(logits, torch.tensor(chunk), reduction="sum").item()
                        print("chunk", len(chunk), repr(nll), file=f)
                        total += nll
                    print(f"perplexity {torch.tensor(total / len(text_ids)).exp().item():.4f}")
        finally:
            server.kill()
            server.wait()
        print(name, ascii(original.decode(generated)[:200]))


if __name__ == "__main__":
    main()
