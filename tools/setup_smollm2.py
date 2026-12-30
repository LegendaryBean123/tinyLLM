"""Download SmolLM2-135M and llama.cpp, and make the GGUF files for the tests.

Usage: python tools/setup_smollm2.py
Everything is pinned to one version and checked by SHA-256. Needs about 1.5 GB in
models/smollm2/ and external/, and the packages in tools/requirements.txt. Afterwards,
run tools/dump_smollm2_reference.py.

The GGUF files are made by llama.cpp's own tools, so the tests check that tinyLLM reads
what llama.cpp writes.
"""
import io
import pathlib
import subprocess
import sys
import tarfile
import zipfile

from download_models import MODELS, ensure, fetch, sha256

HF = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/"
HF_FILES = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "generation_config.json": "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059",
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    "special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
}

EXTERNAL = MODELS.parent / "external"
LLAMA = "https://github.com/ggml-org/llama.cpp/"
BINARIES = (LLAMA + "releases/download/b13805/llama-b13805-bin-win-cpu-x64.zip",
            "af28a189f4e95251f042aae6cca8a7574164f8bab1f3884db5403ef808d5a1fd")
# Only for the conversion script. GitHub makes this archive on demand.
SOURCE = (LLAMA + "archive/7bbd213072979b31829186d401fdfd8bd917e655.tar.gz",
          "8a82eee24222f8657c8d07c08b5bc25c9e5d6c27597fa830a3698f0d13512a5d")

GGUF_FILES = {
    "f32": "64c98950052fe62e82f1b6454edab4764771452915888bd56c567cc6987ed6b6",
    "q8_0": "3e9c8ccc9c72a02485a353c2b201f970d62a4bf88f0920fb268655dae85befbf",
    "q4_0": "610308d8e119be746db8a4686e3610ac630547a9a9dc49e11edabdfb42d281c5",
}


def checked_fetch(url, expected):
    data = fetch(url)
    if sha256(data) != expected:
        raise SystemExit(f"{url}: SHA-256 is {sha256(data)}, expected {expected}")
    return io.BytesIO(data)


def main():
    for name, digest in HF_FILES.items():
        ensure(f"smollm2/hf/{name}", digest, lambda: fetch(HF + name))

    quantize = EXTERNAL / "llama-bin/llama-quantize.exe"
    if not quantize.exists():
        zipfile.ZipFile(checked_fetch(*BINARIES)).extractall(quantize.parent)
    convert = EXTERNAL / "llama-src/convert_hf_to_gguf.py"
    if not convert.exists():
        with tarfile.open(fileobj=checked_fetch(*SOURCE)) as archive:
            members = archive.getmembers()
            for m in members:
                m.name = m.name.partition("/")[2]  # drop the top folder
            archive.extractall(convert.parent, [m for m in members if m.name], filter="data")

    folder = MODELS / "smollm2"
    original = folder / "smollm2-135m-f32.gguf"
    for name, digest in GGUF_FILES.items():
        path = folder / f"smollm2-135m-{name}.gguf"
        if not path.exists():
            command = ([sys.executable, convert, folder / "hf", "--outtype", "f32", "--outfile", path]
                       if name == "f32" else [quantize, original, path, name.upper()])
            result = subprocess.run(command, capture_output=True, text=True, errors="replace")
            if result.returncode != 0:
                raise SystemExit(result.stderr[-2000:])
        if sha256(path.read_bytes()) != digest:
            raise SystemExit(f"{path} differs from the expected file; delete it and try again")
        print("ok        ", path.name)


if __name__ == "__main__":
    main()
