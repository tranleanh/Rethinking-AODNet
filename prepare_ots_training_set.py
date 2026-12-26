"""Build a paired hazy/clean training set from the RESIDE OTS zip archives.

Scenes that also appear in SOTS-Outdoor are excluded. The remaining scenes are
split BY SCENE into train/val. For each scene, one hazy version is drawn per
airlight value A, with beta chosen at random. Files are copied byte-for-byte
from the archives (no re-encoding). OTS names are <scene>_<A>_<beta>.jpg.

Output:
    <out>/{train,val}/clear/<scene>.jpg
    <out>/{train,val}/hazy/<scene>_<A>_<beta>.jpg
    <out>/manifest.csv, <out>/summary.json

Usage:
    python prepare_ots_training_set.py --ots-root /path/to/RESIDE/OTS \
        --out datasets/OTS --per-airlight 1 --val-scenes 100 --seed 0
"""
import argparse
import csv
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

PARTS = ["part1", "part2", "part3", "part4"]


def jpgs(zf):
    return [n for n in zf.namelist() if n.lower().endswith(".jpg")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ots-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("datasets/OTS"))
    ap.add_argument("--exclude", type=Path, help="scene ids to drop (default: <ots-root>/overlap_with_SOTS_Outdoor.txt)")
    ap.add_argument("--per-airlight", type=int, default=1, help="hazy versions per scene per A value (max 7)")
    ap.add_argument("--val-scenes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; remove it or choose another --out")

    exclude_file = args.exclude or args.ots_root / "overlap_with_SOTS_Outdoor.txt"
    excluded = set(exclude_file.read_text().split())
    zips = {p: zipfile.ZipFile(args.ots_root / f"{p}.zip") for p in ["clear"] + PARTS}

    clear = {PurePosixPath(n).stem: n for n in jpgs(zips["clear"])}
    hazy = defaultdict(lambda: defaultdict(list))  # scene -> A -> [(beta, part, member)]
    for part in PARTS:
        for name in jpgs(zips[part]):
            scene, a, beta = PurePosixPath(name).stem.split("_")
            hazy[scene][a].append((beta, part, name))

    scenes = sorted((set(clear) & set(hazy)) - excluded)
    rng = random.Random(args.seed)
    val = set(rng.sample(scenes, args.val_scenes))

    for split in ("train", "val"):
        for kind in ("clear", "hazy"):
            (args.out / split / kind).mkdir(parents=True, exist_ok=True)

    rows = []
    for scene in scenes:
        split = "val" if scene in val else "train"
        clear_rel = f"{split}/clear/{scene}.jpg"
        (args.out / clear_rel).write_bytes(zips["clear"].read(clear[scene]))
        for a in sorted(hazy[scene], key=float):
            for beta, part, name in sorted(rng.sample(sorted(hazy[scene][a]), args.per_airlight)):
                hazy_rel = f"{split}/hazy/{PurePosixPath(name).name}"
                (args.out / hazy_rel).write_bytes(zips[part].read(name))
                rows.append(dict(split=split, scene=scene, A=float(a), beta=float(beta),
                                 hazy=hazy_rel, clear=clear_rel, source=part))

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "seed": args.seed, "per_airlight": args.per_airlight,
        "scenes_in_ots": len(clear), "scenes_excluded": len(excluded & set(clear)),
        "scenes": {"train": len(scenes) - len(val), "val": len(val)},
        "pairs": dict(Counter(r["split"] for r in rows)),
        "A_counts": dict(sorted(Counter(str(r["A"]) for r in rows).items())),
        "beta_counts": dict(sorted(Counter(str(r["beta"]) for r in rows).items())),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
