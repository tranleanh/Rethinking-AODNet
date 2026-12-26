"""Does the K of the official AOD-Net weights adapt to the airlight A?

Check 1 (channel spread, S1/S2/S3 test sets): compare the R/G/B spread of the model's K
with the spread of the ideal K, the K for which K(I - 1) + 1 equals the clean image:
  - ideal_obs:  K* = (1 - J) / (1 - I) from the stored hazy JPEG and the clear image;
  - ideal_phys: the same with I re-synthesized noise-free as J t + A (1 - t).
Spread at a pixel = (max_c K - min_c K) / mean_c K. Pixels are kept where 1 - I_c >= 0.05
and 1 - J_c >= 0.05 in every channel (elsewhere K* is ill-conditioned).

Check 2 (controlled airlight sweep, the 50 S3 test scenes): for fixed scene and beta,
synthesize I = J t + A (1 - t) (rounded to 8 bits) for
  - grey:   A = (a, a, a),  a in {0.8, 0.85, 0.9, 0.95, 1.0}
  - colour: A = (1, a, a)
and compare how the model's K and the ideal K respond to a. Mask: the same rule as
check 1, taken at a = 1 (I grows with a, so this mask is valid for all a).

Usage:
    python check_k_airlight_response.py --out results/k_airlight_checks
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from aodx.data import OTSRegime, to_gpu
from aodx.official import load_official

MARGIN = 0.05
LEVELS = [0.8, 0.85, 0.9, 0.95, 1.0]
BETAS = [0.08, 0.16]


def spread(K):
    """K: (3, N) -> (N,) relative spread."""
    return (K.amax(0) - K.amin(0)) / K.mean(0).clamp_min(1e-6)


def summarize(s):
    s = s.double()
    return dict(mean=float(s.mean()), median=float(s.median()), p95=float(torch.quantile(s[::5], 0.95)),
                max=float(s.max()), share_gt5pct=float((s > 0.05).double().mean()),
                share_gt10pct=float((s > 0.10).double().mean()))


def check_channel_spread(model, device, sets):
    out = {}
    for ts in sets:
        data = OTSRegime(ts)
        acc = {"model": [], "ideal_obs": [], "ideal_phys": []}
        kept = total = 0
        with torch.no_grad():
            for smp in data.images("test"):
                I = to_gpu(smp["I"], device)[0]
                J = to_gpu(smp["J"], device)[0]
                t = torch.from_numpy(smp["t"]()).to(device)
                A = torch.tensor(smp["true"], device=device).view(3, 1, 1)
                _, K = model(I[None], return_param=True)
                K = K[0]
                I_phys = J * t + A * (1 - t)
                m = ((1 - I).amin(0) >= MARGIN) & ((1 - J).amin(0) >= MARGIN) & ((1 - I_phys).amin(0) >= MARGIN)
                kept, total = kept + int(m.sum()), total + m.numel()
                acc["model"].append(spread(K[:, m]))
                acc["ideal_obs"].append(spread(((1 - J) / (1 - I))[:, m]))
                acc["ideal_phys"].append(spread(((1 - J) / (1 - I_phys))[:, m]))
        out[ts] = dict(images=sum(1 for _ in data.images("test")), pixels_kept=kept / total,
                       **{k: summarize(torch.cat(v)) for k, v in acc.items()})
        print(ts, json.dumps(out[ts], indent=1), flush=True)
    return out


def check_sweep(model, device):
    data = OTSRegime("S3")
    scenes = {}
    for smp in data.images("test"):
        scenes.setdefault(smp["scene"], smp)
    rows = []
    with torch.no_grad():
        for scene, smp in sorted(scenes.items()):
            J = to_gpu(smp["J"], device)[0]
            d = torch.from_numpy(np.load(data.root / "OTS_S3" / "depth" / f"{scene}.npy").astype(np.float32)).to(device)
            for beta in BETAS:
                t = torch.exp(-beta * d)
                I1 = J * t + (1 - t)
                m = ((1 - I1).amin(0) >= MARGIN) & ((1 - J).amin(0) >= MARGIN)
                if m.sum() < 1000:
                    continue
                for mode in ("grey", "colour"):
                    for a in LEVELS:
                        A = torch.tensor([a, a, a] if mode == "grey" else [1.0, a, a], device=device).view(3, 1, 1)
                        I = torch.round((J * t + A * (1 - t)) * 255) / 255
                        _, K = model(I[None], return_param=True)
                        Km, Ki = K[0][:, m], ((1 - J) / (1 - I))[:, m]
                        rows.append(dict(scene=scene, beta=beta, mode=mode, a=a,
                                         model_k=Km.mean().item(), ideal_k=Ki.mean().item(),
                                         model_k_c=Km.mean(1).tolist(), ideal_k_c=Ki.mean(1).tolist(),
                                         model_rg=(Km[0] - Km[1:].mean(0)).mean().item(),
                                         ideal_rg=(Ki[0] - Ki[1:].mean(0)).mean().item(),
                                         model_spread=spread(Km).mean().item(),
                                         ideal_spread=spread(Ki).mean().item(),
                                         pixels=int(m.sum())))
    summary = {}
    for mode in ("grey", "colour"):
        for beta in BETAS:
            sel = [r for r in rows if r["mode"] == mode and r["beta"] == beta]
            key = f"{mode}_beta{beta}"
            per_a = {}
            for a in LEVELS:
                ra = [r for r in sel if r["a"] == a]
                per_a[str(a)] = {k: float(np.mean([r[k] for r in ra]))
                                 for k in ("model_k", "ideal_k", "model_rg", "ideal_rg", "model_spread", "ideal_spread")}
            # change from a = 1.0 to a = 0.8, per scene, then averaged
            def delta(k):
                lo = {r["scene"]: r[k] for r in sel if r["a"] == 0.8}
                hi = {r["scene"]: r[k] for r in sel if r["a"] == 1.0}
                return np.array([lo[s] - hi[s] for s in lo])
            dm, di = delta("model_k"), delta("ideal_k")
            cm, ci = delta("model_rg"), delta("ideal_rg")
            summary[key] = dict(scenes=len({r["scene"] for r in sel}), per_a=per_a,
                                delta_mean_k_model=float(dm.mean()), delta_mean_k_ideal=float(di.mean()),
                                response_ratio_mean_k=float(dm.mean() / di.mean()),
                                delta_rg_model=float(cm.mean()), delta_rg_ideal=float(ci.mean()),
                                response_ratio_rg=float(cm.mean() / ci.mean()) if abs(ci.mean()) > 1e-9 else None)
            print(key, json.dumps(summary[key], indent=1), flush=True)
    return rows, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caffemodel", type=Path, default=Path("references/AOD_Net.caffemodel"))
    ap.add_argument("--out", type=Path, default=Path("results/k_airlight_checks"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_official(args.caffemodel).to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    c1 = check_channel_spread(model, device, ["S1", "S2", "S3"])
    (args.out / "check1_channel_spread.json").write_text(json.dumps(c1, indent=2))
    rows, c2 = check_sweep(model, device)
    (args.out / "check2_sweep_rows.json").write_text(json.dumps(rows))
    (args.out / "check2_sweep_summary.json").write_text(json.dumps(c2, indent=2))


if __name__ == "__main__":
    main()
