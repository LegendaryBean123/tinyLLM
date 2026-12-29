"""Run llama2.c's model.py and save every step for the C++ comparison test.

Usage: python tools/dump_reference.py CHECKPOINT.pt MODEL.bin OUTPUT.ref [N_TOKENS]

The input is BOS followed by the model's own greedy continuation, so the text is
realistic without needing a tokenizer. The token IDs are saved in the output.

Output format, little-endian:
  "TLRF", int32 n_tokens, int32 tokens[n_tokens], int32 n_tensors, then for each
  tensor: int32 name_length, name, int32 n_floats, float32 data[n_floats]
"""
import struct
import sys

import numpy as np
import torch

from llama2c import model as llama

BOS = 1


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = llama.Transformer(llama.ModelArgs(**ckpt["model_args"]))
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Old checkpoints may carry RoPE or mask buffers; no weight may be missing.
    assert not missing, missing
    assert all("freqs" in k or "mask" in k for k in unexpected), unexpected
    return model.eval()


def use_manual_attention(model):
    """The built-in attention hides the scores and softmax output."""
    n = model.params.max_seq_len
    mask = torch.triu(torch.full((1, 1, n, n), float("-inf")), diagonal=1)
    for layer in model.layers:
        layer.attention.flash = False
        layer.attention.register_buffer("mask", mask, persistent=False)


def check_bin_matches(model, path):
    """Compare the .bin with the checkpoint by weight name."""
    layers = model.layers
    tensors = [model.tok_embeddings.weight]
    tensors += [l.attention_norm.weight for l in layers]
    for name in ("wq", "wk", "wv", "wo"):
        tensors += [getattr(l.attention, name).weight for l in layers]
    tensors += [l.ffn_norm.weight for l in layers]
    for name in ("w1", "w2", "w3"):
        tensors += [getattr(l.feed_forward, name).weight for l in layers]
    tensors.append(model.norm.weight)

    data = np.memmap(path, dtype="<f4", mode="r", offset=28)
    pos = 0
    for t in tensors:
        t = t.detach().numpy().ravel()
        assert np.array_equal(data[pos:pos + t.size], t), f"mismatch at float {pos}"
        pos += t.size
    print(f"{path}: all {pos} weights match the checkpoint")


def capture_steps(model, tokens):
    steps = {}

    def save(name, t):
        steps[name] = t.detach().contiguous().numpy().astype("<f4").ravel()

    def output_of(module, name):
        module.register_forward_hook(lambda m, args, out: save(name, out[0]))

    def input_of(module, name):
        module.register_forward_pre_hook(lambda m, args: save(name, args[0][0]))

    first = model.layers[0]
    att, ffn = first.attention, first.feed_forward
    output_of(model.tok_embeddings, "embedding")
    output_of(first.attention_norm, "layers.0.attention_norm")
    output_of(att.wq, "layers.0.q")
    output_of(att.wk, "layers.0.k")
    output_of(att.wv, "layers.0.v")
    input_of(att.wo, "layers.0.heads_out")
    output_of(att.wo, "layers.0.attention_out")
    input_of(first.ffn_norm, "layers.0.after_attention")
    output_of(first.ffn_norm, "layers.0.ffn_norm")
    output_of(ffn.w1, "layers.0.w1")
    output_of(ffn.w3, "layers.0.w3")
    input_of(ffn.w2, "layers.0.gated")
    output_of(ffn.w2, "layers.0.ffn_out")
    for i, layer in enumerate(model.layers):
        output_of(layer, f"layers.{i}.output")
    output_of(model.norm, "final_norm")
    output_of(model.output, "logits")

    # RoPE and softmax are plain functions, so wrap them. Only the first call
    # of each belongs to layer 0.
    rope, softmax = llama.apply_rotary_emb, llama.F.softmax

    def rope_wrapper(*args):
        q, k = rope(*args)
        if "layers.0.q_rope" not in steps:
            save("layers.0.q_rope", q[0])
            save("layers.0.k_rope", k[0])
        return q, k

    def softmax_wrapper(scores, dim):
        out = softmax(scores, dim=dim)
        if "layers.0.scores" not in steps:
            # Masked entries are -inf; store 0 so they can be compared.
            save("layers.0.scores", scores[0].masked_fill(torch.isinf(scores[0]), 0.0))
            save("layers.0.attention_weights", out[0])
        return out

    llama.apply_rotary_emb, llama.F.softmax = rope_wrapper, softmax_wrapper
    try:
        # Passing targets makes the model return logits for every position.
        model(tokens, targets=tokens)
    finally:
        llama.apply_rotary_emb, llama.F.softmax = rope, softmax

    # Dict order is the order the steps ran in.
    return steps


@torch.inference_mode()
def main():
    checkpoint, bin_path, out_path = sys.argv[1:4]
    n_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 64

    model = load_checkpoint(checkpoint)
    check_bin_matches(model, bin_path)
    tokens = model.generate(torch.tensor([[BOS]]), n_tokens - 1, temperature=0.0)

    use_manual_attention(model)
    steps = capture_steps(model, tokens)

    ids = tokens[0].tolist()
    with open(out_path, "wb") as f:
        f.write(b"TLRF")
        f.write(struct.pack(f"<i{len(ids)}i", len(ids), *ids))
        f.write(struct.pack("<i", len(steps)))
        for name, data in steps.items():
            assert np.isfinite(data).all(), name
            f.write(struct.pack("<i", len(name)) + name.encode())
            f.write(struct.pack("<i", data.size) + data.tobytes())
    print(f"{out_path}: {len(ids)} tokens, {len(steps)} steps")
    print("tokens:", ids[:16], "...")
    print("steps:", ", ".join(steps))


if __name__ == "__main__":
    main()
