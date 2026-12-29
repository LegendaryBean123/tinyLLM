"""Compare the speed of several models fairly, for bench/RESULTS.md.

Usage: python tools/bench_models.py MODEL.bin [MODEL.bin ...]

Alternates between the models, so that slow drifts in the machine's speed affect
all of them alike, and prints the median of each. Refuses to run on battery, where
this laptop is about a third slower.
"""
import ctypes
import pathlib
import re
import statistics
import subprocess
import sys

ROUNDS = 5
TINYLLM = pathlib.Path(__file__).resolve().parent.parent / "build/Release/tinyllm.exe"


def on_battery():
    class PowerStatus(ctypes.Structure):
        _fields_ = [("ac_line", ctypes.c_byte), ("battery_flag", ctypes.c_byte),
                    ("battery_percent", ctypes.c_byte), ("system_flag", ctypes.c_byte),
                    ("battery_seconds", ctypes.c_ulong), ("battery_full_seconds", ctypes.c_ulong)]

    status = PowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return status.ac_line == 0


def main():
    models = sys.argv[1:]
    if not models:
        sys.exit(__doc__)
    if on_battery():
        sys.exit("On battery power, so the results wouldn't be comparable. Plug in and try again.")

    names = ["prompt", "generation", "peak memory", "peak private"]
    results = {m: {n: [] for n in names} for m in models}
    for _ in range(ROUNDS):
        for m in models:
            out = subprocess.run([TINYLLM, "-m", m, "--bench"], capture_output=True, text=True,
                                 check=True).stdout
            for n in names:
                results[m][n].append(float(re.search(rf"{n}\s*([\d.]+)", out)[1]))
    if on_battery():
        sys.exit("The power was unplugged during the run. Plug in and try again.")

    print(f"{'model':32} {'prompt':>10} {'generation':>11}  {'(range)':18} {'peak MB':>8} {'private':>8}")
    for m in models:
        r = results[m]
        mid = {n: statistics.median(r[n]) for n in names}
        spread = f"({min(r['generation']):.0f} to {max(r['generation']):.0f})"
        print(f"{pathlib.Path(m).stem:32} {mid['prompt']:10.1f} {mid['generation']:11.1f}  "
              f"{spread:18} {mid['peak memory']:8.1f} {mid['peak private']:8.1f}")


if __name__ == "__main__":
    main()
