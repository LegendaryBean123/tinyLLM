"""Print sample weights from a llama2.c .bin file, as reference values for tests.

Usage: python tools/print_weight_samples.py models/stories15M.bin
"""
import sys

import numpy as np


def main():
    path = sys.argv[1]
    dim, hidden, layers, heads, kv_heads, vocab, seq = (
        int(v) for v in np.fromfile(path, dtype="<i4", count=7))
    separate_output = vocab < 0
    vocab = abs(vocab)
    head_dim = dim // heads
    kv_dim = head_dim * kv_heads

    shapes = [
        ("token_embedding", (vocab, dim)),
        ("attention_norm", (layers, dim)),
        ("wq", (layers, dim, dim)),
        ("wk", (layers, kv_dim, dim)),
        ("wv", (layers, kv_dim, dim)),
        ("wo", (layers, dim, dim)),
        ("ffn_norm", (layers, dim)),
        ("w1", (layers, hidden, dim)),
        ("w2", (layers, dim, hidden)),
        ("w3", (layers, hidden, dim)),
        ("final_norm", (dim,)),
        ("rope_cos", (seq, head_dim // 2)),
        ("rope_sin", (seq, head_dim // 2)),
    ]
    if separate_output:
        shapes.append(("output", (vocab, dim)))

    data = np.memmap(path, dtype="<f4", mode="r", offset=28)
    pos = 0
    for name, shape in shapes:
        n = int(np.prod(shape))
        t = data[pos:pos + n]
        print(f"{name:16} {str(shape):18} first {t[0]:.9g}, {t[1]:.9g}  last {t[-1]:.9g}")
        pos += n
    print(f"floats used {pos}, floats in file {data.size}")


if __name__ == "__main__":
    main()
