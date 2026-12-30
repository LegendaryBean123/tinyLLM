"""Compare tinyLLM's speed and memory with llama.cpp's on SmolLM2-135M.

Usage: python tools/bench_llamacpp.py
Both get the same file, thread count, prompt length (128) and generated tokens (64, after
that prompt), and a context just large enough. llama.cpp is the CPU-only build that
tools/setup_smollm2.py downloads, with its default settings. The two alternate, so that
drifts in the machine's speed affect both alike. Refuses to run on battery.
"""
import csv
import ctypes
import io
import pathlib
import re
import statistics
import subprocess
import sys

from bench_models import TINYLLM, on_battery

ROOT = pathlib.Path(__file__).resolve().parent.parent
LLAMA_BENCH = ROOT / "external/llama-bin/llama-bench.exe"
ROUNDS = 3
THREADS = 12


def run(command):
    """The program's output and its peak working set in MB."""
    class Memory(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong), ("peak", ctypes.c_size_t),
                    ("rest", ctypes.c_size_t * 7)]

    process = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True)
    out = process.communicate()[0]
    if process.returncode != 0:
        raise SystemExit(f"{command[0]} failed")
    memory = Memory(cb=ctypes.sizeof(Memory))
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(int(process._handle)),
                                                    ctypes.byref(memory), memory.cb):
        raise SystemExit("cannot read the memory use")
    return out, memory.peak / 1e6


def tinyllm(model):
    out, memory = run([TINYLLM, "-m", model, "--bench", "--threads", THREADS, "--ctx", 192])
    return [float(re.search(rf"{name}\s+([\d.]+)", out)[1]) for name in ("prompt", "generation")] + [memory]


def llamacpp(model):
    speeds, memories = [], []
    for test in (["-p", 128, "-n", 0], ["-p", 0, "-n", 64, "-d", 128]):
        out, memory = run([LLAMA_BENCH, "-m", model, "-t", THREADS, "-r", 5, *test, "--offline", "-o", "csv"])
        speeds.append(float(next(csv.DictReader(io.StringIO(out)))["avg_ts"]))
        memories.append(memory)
    return speeds + [max(memories)]


def main():
    if on_battery():
        sys.exit("On battery power, so the results wouldn't be comparable. Plug in and try again.")
    models = {t: ROOT / f"models/smollm2/smollm2-135m-{t}.gguf" for t in ("f32", "q8_0", "q4_0")}
    results = {}
    for _ in range(ROUNDS):
        for name, model in models.items():
            for program in (tinyllm, llamacpp):
                results.setdefault((name, program.__name__), []).append(program(model))
    if on_battery():
        sys.exit("The power was unplugged during the run. Plug in and try again.")

    print(f"{'':16} {'prompt':>8} {'(range)':>14} {'generation':>11} {'(range)':>12} {'peak MB':>8}")
    for (name, program), rows in results.items():
        prompt, generation, memory = zip(*rows)
        print(f"{name:5} {program:10} {statistics.median(prompt):8.0f} "
              f"{f'{min(prompt):.0f}-{max(prompt):.0f}':>14} {statistics.median(generation):11.1f} "
              f"{f'{min(generation):.0f}-{max(generation):.0f}':>12} {max(memory):8.1f}")


if __name__ == "__main__":
    main()
