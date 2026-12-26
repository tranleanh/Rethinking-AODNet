"""Does a standard fixed-A=1 model perform the same as AOD-Net?

Compares phys_A1 (A = 1, one 1/t shared by the three channels, t in (0.1, 1))
against aod_A1 (= AOD-Net) using the per-image results already written by
evaluate_airlight_comparison.py. Nothing is retrained or re-tested.

Per image, each metric is averaged over the seeds, then the paired difference
(phys_A1 - aod_A1) is taken, with a 95% t-interval over images. Verdict for
PSNR uses the 0.1 dB equivalence margin of the paper (set after the training runs, as stated there).

Usage: python compare_fixedA1_vs_aodnet.py [--margin 0.1]
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

PER_IMAGE = Path("results/airlight_comparison/per_image")
OUT = Path("results/airlight_comparison/fixedA1_vs_aodnet.md")
SETTINGS = [("S2", "S2"), ("S3", "S3"), ("S2", "sots_outdoor"), ("S3", "sots_outdoor")]
METRICS = [("psnr", "PSNR (dB)"), ("ssim", "SSIM"), ("de2000", "CIEDE2000")]
SEEDS = (0, 1, 2)


def load(model, regime, test):
    """Return {image name: {metric: mean over seeds}}."""
    per_seed = []
    for s in SEEDS:
        path = PER_IMAGE / f"{model}_{regime}_s{s}__{test}.csv"
        with open(path, newline="") as f:
            per_seed.append({r["name"]: r for r in csv.DictReader(f)})
    names = sorted(set.intersection(*(set(d) for d in per_seed)))
    return {n: {m: np.mean([float(d[n][m]) for d in per_seed]) for m, _ in METRICS} for n in names}


def ci95(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def verdict(lo, hi, m):
    if -m < lo and hi < m:
        return f"same (within +/-{m})"
    if lo >= m:
        return f"better by > {m}"
    if hi <= -m:
        return f"worse by > {m}"
    return "not within margin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=0.1)
    args = ap.parse_args()

    lines = ["# Standard fixed-A=1 model (phys_A1) vs AOD-Net (aod_A1)", "",
             "Difference = phys_A1 - aod_A1, per image (mean over 3 seeds), 95% CI over images. "
             f"PSNR verdict: equivalence margin {args.margin} dB.", "",
             "| Train -> test | N | AOD-Net PSNR | phys_A1 PSNR | dPSNR [95% CI] | Verdict | dSSIM [95% CI] | dCIEDE2000 [95% CI] |",
             "|---|---|---|---|---|---|---|---|"]
    for regime, test in SETTINGS:
        a, p = load("aod_A1", regime, test), load("phys_A1", regime, test)
        names = sorted(set(a) & set(p))
        cells = []
        for m, _ in METRICS:
            d = np.array([p[n][m] - a[n][m] for n in names])
            cells.append(ci95(d))
        (dp, lo, hi), (ds, slo, shi), (dc, clo, chi) = cells
        pa = np.mean([a[n]["psnr"] for n in names])
        pp = np.mean([p[n]["psnr"] for n in names])
        lines.append(f"| {regime} -> {test} | {len(names)} | {pa:.2f} | {pp:.2f} | "
                     f"{dp:+.2f} [{lo:+.2f}, {hi:+.2f}] | {verdict(lo, hi, args.margin)} | "
                     f"{ds:+.4f} [{slo:+.4f}, {shi:+.4f}] | {dc:+.2f} [{clo:+.2f}, {chi:+.2f}] |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
