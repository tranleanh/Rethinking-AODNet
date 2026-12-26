"""Test the finished runs of the airlight comparison and build the comparison table.

Each run is tested at full resolution on
  - the test set of its own training set (S2 or S3: 250 images from 50 held-out scenes), and
  - SOTS-Outdoor (500 images), except the "true" airlight models (SOTS gives no airlight).
Optionally the official AOD-Net weights are tested on the same sets as a reference.

Outputs in --out:
  per_image/<run>__<testset>.csv   metrics of every test image (reused unless --force)
  summary.csv                      mean metrics per run and test set
  table.md                         the comparison: for each head, A = 1 against DCP's A and the true A

In table.md, "dPSNR vs A=1" is a paired difference: for every test image the PSNR of the
model minus the PSNR of the A = 1 model with the same head, averaged over the seeds; the
table gives its mean over images with a 95% confidence interval (t-interval over images),
and the differences of the per-seed means.

Verdict (margin m = 0.1 dB by default, the margin of the paper; it was set after the training runs):
  "same as A=1"         the whole CI lies inside (-m, +m)
  "better by > m"       the whole CI lies above +m
  "worse by > m"        the whole CI lies below -m
  "not within margin"   the CI reaches beyond +m or -m but not entirely

Usage:
    python evaluate_airlight_comparison.py
    python evaluate_airlight_comparison.py --caffemodel references/AOD_Net.caffemodel
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import stats

from aodx.data import OTSRegime, SOTSOutdoor, airlight_for, to_gpu
from aodx.metrics import image_metrics
from aodx.model import AIRLIGHTS, HEAD_CHANNELS, Dehazer
from aodx.official import load_official

TESTSETS = ("S2", "S3", "sots_outdoor")
METRICS = ("psnr", "ssim", "de2000")


def read_csv(path):
    with open(path) as f:
        return [{k: (v if k == "name" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_runs(folder):
    """{run name: (cfg, model)} for finished runs."""
    runs = {}
    for run in sorted(Path(folder).iterdir()):
        if (run / "final.json").exists():
            cfg = yaml.safe_load((run / "config.yaml").read_text())
            m = Dehazer(cfg["model"])
            m.load_state_dict(torch.load(run / "best.pt", weights_only=True))
            runs[run.name] = (cfg, m.eval())
    return runs


def test_all(runs, official, out, force, device):
    per_image = {}  # (run, testset) -> rows
    for ts in TESTSETS:
        todo = {n: m for n, (c, m) in runs.items()
                if (c["regime"] == ts or ts == "sots_outdoor") and not (ts == "sots_outdoor" and m.airlight == "true")}
        if official is not None:
            todo["official"] = official
        need = {n: m for n, m in todo.items() if force or not (out / "per_image" / f"{n}__{ts}.csv").exists()}
        for n in set(todo) - set(need):
            per_image[n, ts] = read_csv(out / "per_image" / f"{n}__{ts}.csv")
        if not need:
            continue
        data = SOTSOutdoor() if ts == "sots_outdoor" else OTSRegime(ts)
        rows = defaultdict(list)
        with torch.no_grad():
            for s in data.images("test"):
                I, J = to_gpu(s["I"], device), to_gpu(s["J"], device)
                t = torch.from_numpy(s["t"]())[None].to(device) if s["t"] else None
                for n, m in need.items():
                    m.to(device)
                    x = m(I, airlight_for(m, s["dcp"], s["true"], device))
                    rows[n].append(dict(name=s["name"], **image_metrics(x, I, J, t)))
        for n, rs in rows.items():
            write_csv(out / "per_image" / f"{n}__{ts}.csv", rs)
            per_image[n, ts] = rs
            print(f"{ts:13s} {n:28s} PSNR {np.mean([r['psnr'] for r in rs]):.2f}", flush=True)
    return per_image


def ci95(d):
    d = np.asarray(d)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def verdict(lo, hi, m):
    if -m < lo and hi < m:
        return "same as A=1"
    if lo >= m:
        return f"better by > {m}"
    if hi <= -m:
        return f"worse by > {m}"
    return "not within margin"


def build_table(runs, per_image, margin):
    lines = ["# Airlight comparison: same network, only A changes", "",
             "Mean over seeds (+/- std of the per-seed means). dPSNR: paired per image against A = 1 "
             "(same head, same training set), mean with 95% CI over images. "
             f"Verdict: equivalence margin {margin} dB on the CI.", ""]
    groups = defaultdict(lambda: defaultdict(dict))  # (regime, testset, head) -> airlight -> seed -> rows
    for (n, ts), rows in per_image.items():
        if n == "official":
            continue
        c, m = runs[n]
        groups[c["regime"], ts, m.head][m.airlight][c["seed"]] = rows
    for regime in ("S2", "S3"):
        for ts in (regime, "sots_outdoor"):
            for head in HEAD_CHANNELS:
                g = groups.get((regime, ts, head))
                if not g:
                    continue
                lines += [f"## Trained on {regime}, tested on {ts}, head {head}", "",
                          "| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |",
                          "|---|---|---|---|---|---|---|---|"]
                for a in AIRLIGHTS:
                    if a not in g:
                        continue
                    seeds = sorted(g[a])
                    cell = []
                    for k in METRICS:
                        v = [np.mean([r[k] for r in g[a][s]]) for s in seeds]
                        cell.append(f"{np.mean(v):.{4 if k == 'ssim' else 2}f} +/- {np.std(v):.{4 if k == 'ssim' else 2}f}")
                    if a == "1" or "1" not in g:
                        diff, per_seed, verd = "-", "-", "-"
                    else:
                        common = [s for s in seeds if s in g["1"]]
                        d = np.mean([[r["psnr"] - r1["psnr"] for r, r1 in zip(g[a][s], g["1"][s])] for s in common], 0)
                        mean, lo, hi = ci95(d)
                        diff = f"{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                        verd = verdict(lo, hi, margin)
                        per_seed = ", ".join(f"{np.mean([r['psnr'] for r in g[a][s]]) - np.mean([r['psnr'] for r in g['1'][s]]):+.2f}"
                                             for s in common)
                    lines.append(f"| {a} | {len(seeds)} | " + " | ".join(cell) + f" | {diff} | {verd} | {per_seed} |")
                lines.append("")
    if any(n == "official" for n, _ in per_image):
        lines += ["## Reference: official AOD-Net weights (trained on NYU by the authors)", "",
                  "| Test set | PSNR | SSIM | CIEDE2000 |", "|---|---|---|---|"]
        for ts in TESTSETS:
            if ("official", ts) in per_image:
                rs = per_image["official", ts]
                lines.append(f"| {ts} | " + " | ".join(f"{np.mean([r[k] for r in rs]):.{4 if k == 'ssim' else 2}f}"
                                                     for k in METRICS) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs/airlight_comparison"))
    ap.add_argument("--caffemodel", type=Path, help="also test the official weights")
    ap.add_argument("--out", type=Path, default=Path("results/airlight_comparison"))
    ap.add_argument("--force", action="store_true", help="re-test even if per-image results exist")
    ap.add_argument("--margin", type=float, default=0.1, help="equivalence margin in dB")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (args.out / "per_image").mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.runs)
    official = load_official(args.caffemodel).eval() if args.caffemodel else None
    per_image = test_all(runs, official, args.out, args.force, device)
    summary = [dict(run=n, testset=ts, images=len(rs), **{k: np.mean([r[k] for r in rs]) for k in rs[0] if k != "name"})
               for (n, ts), rs in sorted(per_image.items())]
    write_csv(args.out / "summary.csv", summary)
    (args.out / "table.md").write_text(build_table(runs, per_image, args.margin), encoding="utf-8")
    print((args.out / "table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
