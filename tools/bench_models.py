"""Compare the speed of several models fairly, for bench/RESULTS.md.

Usage: python tools/bench_models.py MODEL.bin [MODEL.bin ...]

Alternates between the models, so that slow drifts in the machine's speed affect
all of them alike, and prints the median of each. Stops if the computer is running
slowly.
"""
import pathlib
import re
import statistics
import subprocess
import sys

ROUNDS = 5
TINYLLM = pathlib.Path(__file__).resolve().parent.parent / "build/Release/tinyllm.exe"
MEMORY_BANDWIDTH = TINYLLM.with_name("memory_bandwidth.exe")
MIN_BANDWIDTH = 120


def bandwidth():
    out = subprocess.run([MEMORY_BANDWIDTH, "16"], capture_output=True, text=True, check=True).stdout
    return float(out.split()[-2])


def check_speed(when):
    """This laptop sometimes runs a third slower, on battery or not, and Windows doesn't
    say so. Memory bandwidth shows it, and doesn't depend on the code being measured."""
    speed = bandwidth()
    print(f"memory bandwidth {when}: {speed:.0f} GB/s (usually 130)")
    if speed < MIN_BANDWIDTH:
        sys.exit("The computer is running slowly, so the results wouldn't be comparable. Try again later.")


def main():
    models = sys.argv[1:]
    if not models:
        sys.exit(__doc__)
    check_speed("before")

    names = ["prompt", "generation", "peak memory", "peak private"]
    results = {m: {n: [] for n in names} for m in models}
    for _ in range(ROUNDS):
        for m in models:
            out = subprocess.run([TINYLLM, "-m", m, "--bench"], capture_output=True, text=True,
                                 check=True).stdout
            for n in names:
                results[m][n].append(float(re.search(rf"{n}\s*([\d.]+)", out)[1]))
    check_speed("after")

    print(f"{'model':32} {'prompt':>10} {'generation':>11}  {'(range)':18} {'peak MB':>8} {'private':>8}")
    for m in models:
        r = results[m]
        mid = {n: statistics.median(r[n]) for n in names}
        spread = f"({min(r['generation']):.0f} to {max(r['generation']):.0f})"
        print(f"{pathlib.Path(m).stem:32} {mid['prompt']:10.1f} {mid['generation']:11.1f}  "
              f"{spread:18} {mid['peak memory']:8.1f} {mid['peak private']:8.1f}")


if __name__ == "__main__":
    main()
