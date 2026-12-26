"""Training of one run: one model, one training set (S2 or S3), one seed.

Each run writes to <out>/<model>_<regime>_s<seed>/:
  config.yaml   settings, parameter count, software versions
  metrics.csv   per epoch: training loss, validation PSNR, gradient norms, share of u = 0
  best.pt       weights at the best validation PSNR (used for testing)
  last.pt       weights after the last epoch
  final.json    best validation PSNR and its epoch; written last, so a run with it is finished
  samples/      hazy | output | clean strips for 4 validation scenes
"""
import csv
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from .data import OTSRegime, airlight_for, to_gpu
from .metrics import psnr
from .model import Dehazer, count_params


def set_deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def validate(model, data, device):
    """Mean PSNR over the validation images, and the per-channel share of pixels with u = 0."""
    ps, zero = [], []
    for s in data.images("val"):
        I, J = to_gpu(s["I"], device), to_gpu(s["J"], device)
        out, u = model(I, airlight_for(model, s["dcp"], s["true"], device), return_param=True)
        ps.append(psnr(out.clamp(0, 1), J))
        zero.append((u <= 0).float().mean((0, 2, 3)))
    return torch.cat(ps).mean().item(), torch.stack(zero).mean(0).tolist()


@torch.no_grad()
def save_samples(model, data, out, device, n=4):
    out.mkdir(exist_ok=True)
    seen = set()
    for s in data.images("val"):
        if s["scene"] in seen:
            continue
        seen.add(s["scene"])
        J = model(to_gpu(s["I"], device), airlight_for(model, s["dcp"], s["true"], device))
        J = (J.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(np.concatenate((np.asarray(s["I"].cpu()), J, np.asarray(s["J"].cpu())), 1)).save(out / f"{s['name']}.png")
        if len(seen) == n:
            break


def run_name(cfg):
    return f"{cfg['model']}_{cfg['regime']}_s{cfg['seed']}"


def train(cfg, data=None):
    """cfg keys: model regime seed epochs batch crop lr weight_decay clip u0 out.
    `data` (already on the GPU) is shared by all runs of one training set."""
    set_deterministic(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(cfg["out"]) / run_name(cfg)
    if (run / "final.json").exists():
        print(f"{run} already finished, skipped", flush=True)
        return run, json.loads((run / "final.json").read_text())
    run.mkdir(parents=True, exist_ok=True)
    data = data or OTSRegime(cfg["regime"]).to_device(device)
    model = Dehazer(cfg["model"], cfg["u0"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    info = dict(cfg, params=count_params(model), torch=str(torch.__version__), device=device,
                train_scenes=len(data.scenes))
    (run / "config.yaml").write_text(yaml.safe_dump(info, sort_keys=False))

    best, start = dict(val_psnr=-1.0, epoch=0), time.time()
    with open(run / "metrics.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_psnr", "grad_mean", "grad_max", "clip_share",
                      "u_zero_share", "seconds"])
        for epoch in range(1, cfg["epochs"] + 1):
            t0, losses, norms = time.time(), [], []
            for I, J, dcp, true in data.batches(cfg["seed"], epoch, cfg["batch"], cfg["crop"]):
                I, J = to_gpu(I, device), to_gpu(J, device)
                loss = F.mse_loss(model(I, airlight_for(model, dcp, true, device)), J)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]))
                opt.step()
                losses.append(loss.detach())
            losses, norms = torch.stack(losses), torch.stack(norms)
            if not torch.isfinite(losses).all():
                (run / "FAILED.txt").write_text(f"non-finite loss in epoch {epoch}")
                raise RuntimeError(f"{run.name}: non-finite loss in epoch {epoch}")
            val, zero = validate(model, data, device)
            log.writerow([epoch, losses.mean().item(), val, norms.mean().item(), norms.max().item(),
                          (norms > cfg["clip"]).float().mean().item(),
                          " ".join(f"{z:.4f}" for z in zero), round(time.time() - t0, 2)])
            f.flush()
            if val > best["val_psnr"]:
                best = dict(val_psnr=val, epoch=epoch)
                torch.save(model.state_dict(), run / "best.pt")
            if epoch <= 2 or epoch % 10 == 0 or epoch == cfg["epochs"]:
                print(f"{run.name} ep {epoch}: loss {losses.mean():.5f} val {val:.2f} dB "
                      f"({time.time() - t0:.1f}s)", flush=True)
    torch.save(model.state_dict(), run / "last.pt")
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True))
    save_samples(model, data, run / "samples", device)
    final = dict(best_val_psnr=best["val_psnr"], best_epoch=best["epoch"], last_val_psnr=val,
                 minutes=round((time.time() - start) / 60, 2))
    (run / "final.json").write_text(json.dumps(final, indent=2))
    return run, final
