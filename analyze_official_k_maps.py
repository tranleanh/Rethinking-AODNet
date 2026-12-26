"""Statistics of the K map of the official AOD-Net weights, read as u = 1/t with A = 1.

For every test image it reports how far K is from a physical inverse transmission:
  - K < 1 (t > 1, impossible for real haze with A = 1; the output brightens that channel)
  - K > 10 (t < 0.1) and K = 0 (switched off by the ReLU)
  - spread across R, G, B: (max_c K - min_c K) / mean_c K  (0 for a physical t)
On the OTS test sets, where the true A and t are known, it also compares K with the
true 1/t and relates the per-channel deviation to the airlight (theory:
K - 1/t = (1 - A)(1/t - 1)/(I - 1), which is <= 0 and grows with 1 - A).

Pixel shares are pooled over all pixels of a test set. Pixels with I_c > 0.98 in any
channel are counted separately as well, since there K barely affects J (J = K(I-1)+1).

Usage:
    python analyze_official_k_maps.py --caffemodel references/AOD_Net.caffemodel \
        --testsets sots_outdoor S1 S2 S3 --out results/k_stats_official
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from aodx.data import OTSRegime, SOTSOutdoor, to_gpu
from aodx.official import load_official


def image_stats(K, I, u_true=None, A=None):
    """K, I: (3,H,W) tensors; u_true: (H,W) or None; A: list of 3 or None."""
    k_min, k_max, k_mean = K.amin(0), K.amax(0), K.mean(0)
    spread = (k_max - k_min) / k_mean.clamp_min(1e-6)
    keep = I.amax(0) <= 0.98
    s = dict(pixels=K[0].numel(), pixels_keep=int(keep.sum()),
             k_lt1_any=int((k_min < 1).sum()), k_lt1_any_keep=int(((k_min < 1) & keep).sum()),
             k_gt10_any=int((k_max > 10).sum()), k_zero_any=int((k_min == 0).sum()),
             spread_gt005=int((spread > 0.05).sum()), spread_gt010=int((spread > 0.10).sum()),
             spread_gt010_keep=int(((spread > 0.10) & keep).sum()),
             spread_mean=float(spread.mean()), k_mean=float(K.mean()),
             k_p01=float(torch.quantile(K.flatten()[::7], 0.01)),
             k_p99=float(torch.quantile(K.flatten()[::7], 0.99)))
    for c, n in enumerate("rgb"):
        s[f"k_lt1_{n}"] = int((K[c] < 1).sum())
    if u_true is not None:
        d = K - u_true
        s.update(mae_vs_true=float(d.abs().mean()),
                 corr_vs_true=float(torch.corrcoef(torch.stack((K.mean(0).flatten(), u_true.flatten())))[0, 1]))
        for c, n in enumerate("rgb"):
            s[f"dev_{n}"] = float(d[c].mean())   # mean(K_c - 1/t)
            s[f"A_{n}"] = A[c]
    return s


def pooled(rows, key, base="pixels"):
    return sum(r[key] for r in rows) / sum(r[base] for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caffemodel", type=Path, default=Path("references/AOD_Net.caffemodel"))
    ap.add_argument("--testsets", nargs="+", default=["sots_outdoor", "S1", "S2", "S3"])
    ap.add_argument("--out", type=Path, default=Path("results/k_stats_official"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_official(args.caffemodel).to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = []
    for ts in args.testsets:
        data = SOTSOutdoor() if ts == "sots_outdoor" else OTSRegime(ts)
        rows = []
        with torch.no_grad():
            for smp in data.images("test"):
                I = to_gpu(smp["I"], device)
                _, K = model(I, return_param=True)
                u = torch.from_numpy(1 / smp["t"]()).to(device) if smp["t"] else None
                rows.append(dict(name=smp["name"], **image_stats(K[0], I[0], u, smp["true"])))
        with open(args.out / f"{ts}_per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        s = dict(testset=ts, images=len(rows),
                 share_k_lt1_any=pooled(rows, "k_lt1_any"),
                 share_k_lt1_any_ignoring_bright=pooled(rows, "k_lt1_any_keep", "pixels_keep"),
                 share_k_lt1_r=pooled(rows, "k_lt1_r"), share_k_lt1_g=pooled(rows, "k_lt1_g"),
                 share_k_lt1_b=pooled(rows, "k_lt1_b"),
                 share_k_gt10=pooled(rows, "k_gt10_any"), share_k_zero=pooled(rows, "k_zero_any"),
                 share_spread_gt5pct=pooled(rows, "spread_gt005"),
                 share_spread_gt10pct=pooled(rows, "spread_gt010"),
                 share_spread_gt10pct_ignoring_bright=pooled(rows, "spread_gt010_keep", "pixels_keep"),
                 mean_spread=float(np.mean([r["spread_mean"] for r in rows])),
                 mean_k=float(np.mean([r["k_mean"] for r in rows])),
                 k_p01_median=float(np.median([r["k_p01"] for r in rows])),
                 k_p99_median=float(np.median([r["k_p99"] for r in rows])))
        if "mae_vs_true" in rows[0]:
            for name, sel in (("A_eq_1", lambda r: r["A_r"] == r["A_g"] == r["A_b"] == 1.0),
                              ("A_lt_1", lambda r: not (r["A_r"] == r["A_g"] == r["A_b"] == 1.0))):
                sub = [r for r in rows if sel(r)]
                if sub:
                    s[f"mae_vs_true_{name}"] = float(np.mean([r["mae_vs_true"] for r in sub]))
                    s[f"corr_vs_true_{name}"] = float(np.mean([r["corr_vs_true"] for r in sub]))
                    s[f"images_{name}"] = len(sub)
            dev = np.array([r[f"dev_{c}"] for r in rows for c in "rgb"])
            gap = np.array([1 - r[f"A_{c}"] for r in rows for c in "rgb"])
            s["corr_dev_vs_1_minus_A"] = float(np.corrcoef(dev, gap)[0, 1]) if gap.std() > 0 else None
        summary.append(s)
        print(json.dumps(s, indent=1), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
