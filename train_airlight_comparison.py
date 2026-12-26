"""Train the airlight comparison: the same network with A = 1, DCP's A or the true A.

For each training set, the images are loaded to the GPU once and shared by all its runs.
Finished runs (with final.json) are skipped, so the command can be re-run after an interruption.

Usage:
    # full experiment: 6 models x S2, S3 x 3 seeds = 36 runs
    python train_airlight_comparison.py
    # short trial (2 epochs, separate folder)
    python train_airlight_comparison.py --regime S3 --seed 0 --epochs 2 --out runs/trial
"""
import argparse

import yaml

from aodx.data import OTSRegime
from aodx.model import MODELS
from aodx.train_loop import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    ap.add_argument("--regime", nargs="+", choices=["S2", "S3"], default=["S2", "S3"])
    ap.add_argument("--seed", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--config", default="configs/airlight_comparison.yaml")
    ap.add_argument("--epochs", type=int, help="override the config")
    ap.add_argument("--out", help="override the config")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg.update({k: v for k, v in vars(args).items() if v is not None and k in ("epochs", "out")})
    for regime in args.regime:
        data = OTSRegime(regime).to_device("cuda")
        for seed in args.seed:
            for model in args.models:
                run, final = train(dict(cfg, model=model, regime=regime, seed=seed), data)
                print(run, final, flush=True)
        del data
