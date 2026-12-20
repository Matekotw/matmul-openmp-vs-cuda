#!/usr/bin/env python3
"""Wykresy z pliku CSV generowanego przez run_all.sh.

Użycie:  python3 scripts/plot_results.py [plik.csv] [katalog_wyjsciowy]
Wymaga:  matplotlib
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "wyniki_rtx4050_i7-12650h.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "D", "^", "v"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})

rows = []
with open(CSV, newline="") as f:
    for r in csv.DictReader(f):
        if r["status"] != "OK":
            continue
        rows.append({"var": r["wariant"], "n": int(r["N"]), "t": int(r["watki_lub_blok"]),
                     "ms": float(r["czas_ms"]), "gflops": float(r["GFLOPS"])})


def best_per_n(variant):
    """Najlepszy wynik (max GFLOPS) dla każdego N - na CPU po wszystkich liczbach wątków."""
    best = {}
    for r in rows:
        if r["var"] == variant and r["gflops"] > best.get(r["n"], 0):
            best[r["n"]] = r["gflops"]
    return sorted(best.items())


# ---- 1. GFLOPS w funkcji N
series = [("omp_ikj", "OpenMP ikj (CPU)"), ("omp_tiled", "OpenMP tiled (CPU)"),
          ("cuda_naive", "CUDA naive"), ("cuda_shared", "CUDA shared memory"),
          ("omp_target", "OpenMP target (GPU)")]
fig, ax = plt.subplots(figsize=(7.5, 5.0))
for (var, label), color, marker in zip(series, COLORS, MARKERS):
    pts = best_per_n(var)
    if not pts:
        continue
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.5, label=label)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks([256, 512, 1024, 2048, 4096], ["256", "512", "1024", "2048", "4096"])
ax.set_xlabel("matrix size N")
ax.set_ylabel("GFLOPS (log scale)")
ax.set_title("Matrix multiplication: CPU vs GPU throughput", loc="left", fontweight="bold")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9)
fig.text(0.01, 0.01, "CPU: best thread count for each N; GPU: kernel time only, without host-device copies",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "gflops_vs_n.png")
plt.close(fig)

# ---- 2. Skalowanie OpenMP na CPU dla największego N
n_max = max(r["n"] for r in rows if r["var"] == "omp_tiled")
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for (var, label), color, marker in zip(series[:2], COLORS, MARKERS):
    pts = sorted((r["t"], r["ms"]) for r in rows if r["var"] == var and r["n"] == n_max)
    if not pts:
        continue
    t1 = dict(pts)[1]
    xs = [t for t, _ in pts]
    ys = [t1 / ms for _, ms in pts]
    ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.5, label=label)
    ax.annotate(f"{ys[-1]:.1f}×", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)
xs = sorted({r["t"] for r in rows if r["var"] == "omp_tiled"})
ax.plot(xs, xs, color=INK2, lw=1, ls="--", label="ideal scaling")
ax.set_xticks(xs, [str(x) for x in xs])
ax.set_xlim(0, max(xs) + 1.5)
ax.set_ylim(0, max(xs) + 1)
ax.set_xlabel("OpenMP threads")
ax.set_ylabel("speedup vs 1 thread")
ax.set_title(f"OpenMP scaling on CPU (N = {n_max})", loc="left", fontweight="bold")
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "omp_scaling.png")
plt.close(fig)

print(f"Zapisano: {OUT / 'gflops_vs_n.png'}, {OUT / 'omp_scaling.png'}")
