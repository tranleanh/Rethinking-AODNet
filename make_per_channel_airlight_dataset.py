"""Build regime S3 (per-channel airlight) from the OTS training set.

OTS has 5 airlights x 7 betas per scene, all grey. For a fixed beta the slope of
I against A is (1 - t), which gives t without needing the clean image, and hence
relative depth d = -log(t)/beta by weighted least squares over the 7 betas.
Haze is then re-synthesized with the SAME scene, beta and split as each row of
the OTS manifest, but an airlight drawn independently per channel from the same
five values, so S2 and S3 differ only in the colour of A. Files are saved with
the source file's JPEG tables and chroma subsampling.

Each row also records `recon_rmse`: the 8-bit RMSE between the original OTS hazy
image and its re-synthesis from the recovered depth (a check on the depth).

Usage:
    python make_per_channel_airlight_dataset.py --ots-root /path/to/RESIDE/OTS \
        --ots-set datasets/OTS --out datasets/OTS_S3 --seed 0 --workers 6
"""
import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin

AIRLIGHTS = ["0.8", "0.85", "0.9", "0.95", "1"]
BETAS = ["0.04", "0.06", "0.08", "0.1", "0.12", "0.16", "0.2"]
_zips = {}


def read_member(root, part, scene, a, beta):
    if part not in _zips:
        _zips[part] = zipfile.ZipFile(Path(root) / f"{part}.zip")
    im = Image.open(io.BytesIO(_zips[part].read(f"{part}/{scene}_{a}_{beta}.jpg")))
    return np.asarray(im.convert("RGB"), np.float32) / 255


def recover_depth(root, part, scene):
    a = np.array([float(x) for x in AIRLIGHTS], np.float32)
    w = (a - a.mean()) / ((a - a.mean()) ** 2).sum()
    num = den = 0
    for beta in BETAS:
        slope = sum(wi * read_member(root, part, scene, ai, beta).mean(-1) for wi, ai in zip(w, AIRLIGHTS))
        t = np.clip(1 - slope, 0.01, 1)
        b = float(beta)
        num = num + t ** 2 * b * -np.log(t)
        den = den + t ** 2 * b * b
    return num / den


def process_scene(job):
    root, ots_set, out, seed, rows = job
    scene, part = rows[0]["scene"], rows[0]["source"]
    depth = recover_depth(root, part, scene).astype(np.float16)
    np.save(out / "depth" / f"{scene}.npy", depth)
    clear = np.asarray(Image.open(ots_set / rows[0]["clear"]).convert("RGB"), np.float32) / 255
    rng = np.random.default_rng([seed, int(scene)])
    result = []
    for k, r in enumerate(rows):
        t = np.exp(-float(r["beta"]) * depth.astype(np.float32))[..., None]
        src = Image.open(ots_set / r["hazy"])
        recon = clear * t + float(r["A"]) * (1 - t)
        err = np.sqrt(((recon - np.asarray(src, np.float32) / 255) ** 2).mean()) * 255
        air = rng.choice([float(x) for x in AIRLIGHTS], 3)
        hazy = clear * t + air.astype(np.float32) * (1 - t)
        rel = f"{r['split']}/hazy/{scene}_{k}_{r['beta']}.jpg"
        Image.fromarray((hazy.clip(0, 1) * 255).round().astype(np.uint8)).save(
            out / rel, "JPEG", qtables=src.quantization, subsampling=JpegImagePlugin.get_sampling(src))
        result.append(dict(split=r["split"], scene=scene, A_r=air[0], A_g=air[1], A_b=air[2], beta=r["beta"],
                           hazy=rel, clear=r["clear"], recon_rmse=round(float(err), 3),
                           t_min=round(float(t.min()), 4), t_mean=round(float(t.mean()), 4),
                           frac_t_lt_03=round(float((t < .3).mean()), 5), frac_t_lt_05=round(float((t < .5).mean()), 5)))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ots-root", type=Path, required=True)
    ap.add_argument("--ots-set", type=Path, default=Path("datasets/OTS"))
    ap.add_argument("--out", type=Path, default=Path("datasets/OTS_S3"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; remove it or choose another --out")
    for d in ("train/hazy", "val/hazy", "depth"):
        (args.out / d).mkdir(parents=True, exist_ok=True)

    scenes = defaultdict(list)
    for r in csv.DictReader(open(args.ots_set / "manifest.csv")):
        scenes[r["scene"]].append(r)
    jobs = [(args.ots_root, args.ots_set, args.out, args.seed, rows) for rows in scenes.values()]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(process_scene, jobs, chunksize=4), 1):
            rows += res
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} scenes", flush=True)
    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    err = np.array([r["recon_rmse"] for r in rows])
    summary = dict(seed=args.seed, scenes=len(jobs), images=len(rows),
                   recon_rmse_8bit=dict(median=float(np.median(err)), p95=float(np.percentile(err, 95)), max=float(err.max())),
                   t_mean=float(np.mean([r["t_mean"] for r in rows])), t_min=float(min(r["t_min"] for r in rows)),
                   frac_t_below_0_3=float(np.mean([r["frac_t_lt_03"] for r in rows])),
                   frac_t_below_0_5=float(np.mean([r["frac_t_lt_05"] for r in rows])))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
