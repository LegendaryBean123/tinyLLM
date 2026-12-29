"""Save tokenizer, greedy generation and perplexity results for the C++ tests.

Usage: python tools/dump_text_reference.py CHECKPOINT.pt TOKENIZER.model TEXT.txt OUTPUT.txt

Output is whitespace-separated, one record per line. Text is hex-encoded, with
"-" for empty text, and the token lists don't include BOS:
  encode TEXT DECODED_TEXT N IDS...
  greedy PROMPT N IDS...          IDS include the prompt
  chunk N_TOKENS TOTAL_NLL        one per perplexity chunk, in order
"""
import pathlib
import sys

import torch
import torch.nn.functional as F
from sentencepiece import SentencePieceProcessor

from dump_reference import BOS, load_checkpoint

CHUNK = 255
PROMPT = "Once upon a time"
CASES = [
    "", "a", "Hello, world!", "Once upon a time, there was a little girl named Lily.",
    "a  b", " leading", "trailing ", "   ", "a          b", "line one\nline two\n\n", "\ttab\tbetween",
    "café naïve Ångström", "cafe\u0301", "😀", "family: 👨‍👩‍👧‍👦!", "日本語のテキスト", "Привет, мир",
    "<s> and </s>", "<0x0A>", "\u2581a", "1234567890 3.14159", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "for (int i = 0; i < n; ++i) { x[i] += 1; }", "“Curly quotes” — and dashes…",
]


def hexed(text):
    return text.encode().hex() or "-"


@torch.inference_mode()
def main():
    checkpoint, tokenizer_path, text_path, out_path = sys.argv[1:5]
    model = load_checkpoint(checkpoint)
    sp = SentencePieceProcessor(model_file=tokenizer_path)
    text = pathlib.Path(text_path).read_bytes().decode()

    # The stories260K tokenizer strips and collapses spaces. Its .bin file doesn't
    # record that and tinyLLM doesn't do it, so leave those strings out.
    keeps_spaces = sp.decode(sp.encode("a  b")) == "a  b"
    cases = [c for c in CASES if keeps_spaces or c.replace("\u2581", " ") == " ".join(
        c.replace("\u2581", " ").split(" ")).strip(" ") and "  " not in c]

    with open(out_path, "w", newline="\n") as f:
        def write_encoding(s):
            ids = sp.encode(s)
            print("encode", hexed(s), hexed(sp.decode(ids)), len(ids), *ids, file=f)
            return ids

        for case in cases:
            write_encoding(case)
        ids = write_encoding(text)

        prompt = [BOS] + sp.encode(PROMPT)
        out = model.generate(torch.tensor([prompt]), 200, temperature=0.0)[0].tolist()
        print("greedy", hexed(PROMPT), len(out) - 1, *out[1:], file=f)

        total = 0.0
        for i in range(0, len(ids), CHUNK):
            chunk = ids[i:i + CHUNK]
            logits = model(torch.tensor([[BOS] + chunk[:-1]]), targets=torch.tensor([chunk]))
            nll = F.cross_entropy(logits[0].double(), torch.tensor(chunk), reduction="sum").item()
            print("chunk", len(chunk), repr(nll), file=f)
            total += nll

    perplexity = torch.tensor(total / len(ids)).exp().item()
    print(f"{out_path}: {len(cases)} strings, {len(ids)} text tokens, perplexity {perplexity:.4f}")
    print(ascii(sp.decode(out[1:])))
    print("BOS/EOS in greedy output:", any(i in (1, 2) for i in out[1:]))


if __name__ == "__main__":
    main()
