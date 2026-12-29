"""Download every file the tests need into models/, checking each SHA-256.

Usage: python tools/download_models.py
Files that are already present and correct are left alone.
"""
import hashlib
import pathlib
import re
import urllib.request

HF = "https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/"
GITHUB = "https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/"
MODELS = pathlib.Path(__file__).resolve().parent.parent / "models"

FILES = {
    "stories15M.bin": (HF, "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a"),
    "stories15M.pt": (HF, "3da00c0fef684f3f83b457736837c46ab55e92a26662b61d6104de2d271c708d"),
    "stories110M.bin": (HF, "515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24"),
    "stories260K/stories260K.bin": (HF, "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"),
    "stories260K/stories260K.pt": (HF, "eec953f9d0f139e894ef8996302680e64b24813c7a98425424f5c85f7cf4abb1"),
    "stories260K/tok512.bin": (HF, "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312"),
    "stories260K/tok512.model": (HF, "dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5"),
    "tokenizer.bin": (GITHUB, "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361"),
    "tokenizer.model": (GITHUB, "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"),
}

# The fixed text for every perplexity measurement: whole stories from the start of
# the TinyStories validation set (license: CDLA-Sharing-1.0).
STORIES_URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
               "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-valid.txt")
STORIES_BYTES = 32768
STORIES_SHA256 = "327cc3a3b8365e7011d1d8003731bb39aadc40f94c7f8548f0141ee8d4258b9e"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, headers={}):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
        return r.read()


def perplexity_text():
    raw = fetch(STORIES_URL, {"Range": f"bytes=0-{STORIES_BYTES - 1}"})[:STORIES_BYTES]
    # The first and last stories are cut off.
    stories = raw.split(b"<|endoftext|>")[1:-1]
    # Tidy the spaces, because the stories260K tokenizer collapses repeated ones.
    lines = b"\n\n".join(s.strip() for s in stories).split(b"\n")
    return b"\n".join(re.sub(rb" +", b" ", line).strip() for line in lines) + b"\n"


def ensure(name, expected, get):
    path = MODELS / name
    if path.exists() and sha256(path.read_bytes()) == expected:
        print("ok        ", name)
        return
    data = get()
    if sha256(data) != expected:
        raise SystemExit(f"{name}: SHA-256 is {sha256(data)}, expected {expected}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print("downloaded", name)


def main():
    for name, (base, digest) in FILES.items():
        ensure(name, digest, lambda: fetch(base + name))
    ensure("tinystories.txt", STORIES_SHA256, perplexity_text)


if __name__ == "__main__":
    main()
