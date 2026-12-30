"""Measure how each optimization changed the speed, and draw bench/history.svg.

Usage: python tools/bench_history.py
Builds the M4 and M5 versions from git history into build/history/, so every version is
measured in the same session, on stories110M. Rounds alternate between the versions,
except for the slow single-threaded ones, which run once. Stops if the computer is
running slowly.
"""
import pathlib
import re
import statistics
import subprocess

from bench_models import TINYLLM, check_speed

ROOT = pathlib.Path(__file__).resolve().parent.parent
HISTORY = ROOT / "build/history"
OUTPUT = ROOT / "bench/history.svg"
ROUNDS = 5


def build(name, commit):
    folder = HISTORY / name
    exe = folder / "b/Release/tinyllm.exe"
    if not exe.exists():
        folder.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "archive", commit], cwd=ROOT, stdout=subprocess.PIPE, check=True)
        subprocess.run(["tar", "x"], cwd=folder, input=archive.stdout, check=True)
        for command in (["cmake", "-S", folder, "-B", folder / "b", "-DBUILD_TESTING=OFF"],
                        ["cmake", "--build", folder / "b", "--config", "Release", "--target", "tinyllm"]):
            subprocess.run([str(c) for c in command], stdout=subprocess.DEVNULL, check=True)
    return exe


def measure(exe, model, *options):
    out = subprocess.run([exe, "-m", ROOT / "models" / model, "--bench", *options],
                         capture_output=True, text=True, check=True).stdout
    return [float(re.search(rf"{name}\s+([\d.]+)", out)[1]) for name in ("prompt", "generation")]


def draw(rows, note):
    """Two panels of horizontal bars, one hue: the steps share an order, not an identity."""
    label_width, bar_width, row, top = 236, 200, 34, 92
    panel = bar_width + 86
    width, height = label_width + 2 * panel, top + row * len(rows) + 34
    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="t d">
<title id="t">Speed on stories110M after each optimization</title>
<desc id="d">{"; ".join(f"{name}: generation {g:,.0f}, prompt {p:,.0f} tokens per second" for name, p, g in rows)}</desc>
<style>
  svg {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 13px; }}
  .surface {{ fill: #ffffff; }} .ink {{ fill: #191919; }} .muted {{ fill: #666666; }}
  .bar {{ fill: #257de0; }} .axis {{ stroke: #c2c2c2; }}
  .title {{ font-size: 16px; font-weight: 600; }} .head {{ font-weight: 600; }}
  @media (prefers-color-scheme: dark) {{
    .surface {{ fill: #191919; }} .ink {{ fill: #efefef; }} .muted {{ fill: #9c9c9c; }}
    .bar {{ fill: #338ced; }} .axis {{ stroke: #474747; }}
  }}
</style>
<rect class="surface" width="{width}" height="{height}"/>
<text class="ink title" x="16" y="28">Speed on stories110M after each optimization</text>
<text class="muted" x="16" y="48">Tokens per second, one laptop CPU. Each panel has its own scale.</text>''']
    for k, title in ((0, "Generation"), (1, "Prompt")):
        x = label_width + k * panel
        values = [r[2 - k] for r in rows]
        parts.append(f'<text class="ink head" x="{x}" y="{top - 12}">{title}</text>')
        for i, value in enumerate(values):
            y = top + i * row + (row - 20) / 2
            w = max(value / max(values) * bar_width, 4)
            r = min(4, w / 2)
            parts.append(f'<path class="bar" d="M{x} {y}h{w - r:.1f}q{r} 0 {r} {r}v{20 - 2 * r}q0 {r} -{r} {r}h-{w - r:.1f}z"/>')
            parts.append(f'<text class="ink" x="{x + w + 7:.1f}" y="{y + 14.5}">{value:,.0f}</text>')
        parts.append(f'<line class="axis" x1="{x}" x2="{x}" y1="{top}" y2="{top + row * len(rows)}"/>')
    for i, (name, _, _) in enumerate(rows):
        parts.append(f'<text class="ink" x="{label_width - 12}" y="{top + i * row + row / 2 + 4.5}" text-anchor="end">{name}</text>')
    parts.append(f'<text class="muted" x="16" y="{height - 12}">{note}</text>\n</svg>\n')
    OUTPUT.write_text("\n".join(parts), encoding="utf-8", newline="\n")


def main():
    check_speed("before")
    m4, m5 = build("m4", "2e4e7e3"), build("m5", "ca74fbc")
    fp32, q8, q4 = "stories110M.bin", "stories110M-q8_0.bin", "stories110M-q4_0.bin"
    versions = {
        "Scalar, 1 thread (M4)": (m4, fp32),
        "AVX2, 1 thread (M5)": (m5, fp32, "--threads", "1"),
        "12 threads, blocking (M5)": (m5, fp32, "--threads", "12"),
        "Faster attention, fewer jobs (M8)": (TINYLLM, fp32),
        "+ 8-bit weights": (TINYLLM, q8),
        "+ 4-bit weights": (TINYLLM, q4),
    }
    results = {name: [] for name in versions}
    for r in range(ROUNDS):
        for name, command in versions.items():
            if r == 0 or "1 thread" not in name:
                results[name].append(measure(*command))
    check_speed("after")
    rows = [(name, *(statistics.median(v) for v in zip(*runs))) for name, runs in results.items()]
    for name, prompt, generation in rows:
        print(f"{name:36} prompt {prompt:8.1f}   generation {generation:7.1f}")
    draw(rows, "128 prompt + 64 generated tokens, medians. Intel Core Ultra X7 358H.")
    print("wrote", OUTPUT)


if __name__ == "__main__":
    main()
