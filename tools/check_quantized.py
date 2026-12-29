"""Compare a file written by `quantize` with llama.cpp's own quantization, byte for byte.

Usage: python tools/check_quantized.py ORIGINAL.bin QUANTIZED.bin
"""
import sys

import numpy as np
from gguf import GGMLQuantizationType, quants


def main():
    original, path = sys.argv[1:3]
    dim, hidden, layers, heads, kv_heads, vocab, _ = (
        int(v) for v in np.fromfile(original, "<i4", 7))
    assert vocab > 0, "separate output matrices aren't supported here"
    kv = dim // heads * kv_heads
    floats = np.memmap(original, "<f4", "r", offset=28)

    # llama2.c order: each kind of tensor for all layers together.
    pos, source = vocab * dim, {"embedding": floats[:vocab * dim].reshape(vocab, dim)}
    for name, rows, cols in (("attention_norm", 1, dim), ("wq", dim, dim), ("wk", kv, dim),
                             ("wv", kv, dim), ("wo", dim, dim), ("ffn_norm", 1, dim),
                             ("w1", hidden, dim), ("w2", dim, hidden), ("w3", hidden, dim)):
        for l in range(layers):
            source[l, name] = floats[pos:pos + rows * cols].reshape(rows, cols)
            pos += rows * cols
    source["final_norm"] = floats[pos:pos + dim]

    data = np.memmap(path, np.uint8, "r")
    header = np.frombuffer(data[:44], "<i4")
    assert bytes(data[:4]) == b"TLLM"
    matrix_type, embedding_type = GGMLQuantizationType(header[9]), GGMLQuantizationType(header[10])

    pos = 44
    order = ["embedding"] + [(l, n) for l in range(layers) for n in (
        "attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3")] + ["final_norm"]
    for key in order:
        if "norm" in str(key):
            expected = source[key].tobytes()
        else:
            kind = embedding_type if key == "embedding" else matrix_type
            expected = quants.quantize(np.array(source[key]), kind).tobytes()
        pos = (pos + 31) // 32 * 32
        assert data[pos:pos + len(expected)].tobytes() == expected, f"{key} differs"
        pos += len(expected)
    assert pos == data.size
    print(f"{path}: all {len(order)} tensors match llama.cpp ({matrix_type.name}, "
          f"embeddings {embedding_type.name})")


if __name__ == "__main__":
    main()
