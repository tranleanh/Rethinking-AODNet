"""Datasets: OTS regimes S1/S2/S3 and SOTS-Outdoor.

Images are decoded once into flat uint8 files (datasets/cache), and to_device() copies
the train/val part to the GPU (~8 GB for S2/S3), so runs do not depend on disk speed. The epoch plan (scene order, haze
version, crop, flip) depends only on (seed, epoch): all variants see equal data,
and S2/S3 share the same scene, beta and crop at every step.
"""
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .haze import dcp_airlight

ROOT = Path("datasets")
SOTS = Path(os.environ.get("SOTS_OUTDOOR", "datasets/SOTS_outdoor"))  # hazy/<id>.jpg, gt/<id>.png


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


class Pack:
    """Flat uint8 store of variable-size images, plus DCP airlight if hazy.
    Delete datasets/cache after changing image files in place."""

    def __init__(self, name, paths, hazy, root=ROOT):
        cache = Path(root) / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        self.bin, meta = cache / f"{name}.bin", cache / f"{name}.json"
        paths = [Path(p).as_posix() for p in paths]
        if not meta.exists() or json.loads(meta.read_text())["paths"] != paths:
            self._build(paths, hazy, meta)
        m = json.loads(meta.read_text())
        self.shapes, self.offsets, self.dcp = m["shapes"], m["offsets"], m["dcp"]
        self.data = np.memmap(self.bin, np.uint8, "r")

    def _build(self, paths, hazy, meta):
        def work(p):
            im = load_rgb(p)
            return im, dcp_airlight(im).tolist() if hazy else None

        shapes, offsets, dcp, pos = [], [], [], 0
        with open(self.bin, "wb") as f, ThreadPoolExecutor(8) as ex:
            for s in range(0, len(paths), 256):
                for im, a in ex.map(work, paths[s:s + 256]):
                    f.write(im.tobytes())
                    shapes.append(im.shape[:2])
                    offsets.append(pos)
                    dcp.append(a)
                    pos += im.size
        meta.write_text(json.dumps(dict(paths=paths, shapes=shapes, offsets=offsets, dcp=dcp)))

    def __getitem__(self, i):
        h, w = self.shapes[i]
        return self.data[self.offsets[i]:self.offsets[i] + h * w * 3].reshape(h, w, 3)


def read_manifest(regime, root=ROOT):
    """All rows of a regime with split in {train, val, test}. The 100 held-out
    scenes are divided alternately: 50 for checkpoint selection, 50 for testing."""
    folder = Path(root) / ("OTS_S3" if regime == "S3" else "OTS")
    rows = []
    with open(folder / "manifest.csv") as f:
        for r in csv.DictReader(f):
            A = [float(r[k]) for k in ("A_r", "A_g", "A_b")] if regime == "S3" else [float(r["A"])] * 3
            rows.append(dict(scene=r["scene"], split=r["split"], A=A, beta=float(r["beta"]),
                             hazy=folder / r["hazy"], clear=Path(root) / "OTS" / r["clear"]))
    held = sorted({r["scene"] for r in rows if r["split"] == "val"})
    test = set(held[1::2])
    for r in rows:
        if r["scene"] in test:
            r["split"] = "test"
    return rows


class OTSRegime:
    def __init__(self, regime, root=ROOT):
        assert regime in ("S1", "S2", "S3")
        self.regime, self.root = regime, Path(root)
        self.rows = read_manifest(regime, root)
        self.hazy = Pack("hazy_S3" if regime == "S3" else "hazy_OTS", [r["hazy"] for r in self.rows], True, root)
        clear = sorted({r["clear"] for r in self.rows})
        self.clear = Pack("clear_OTS", clear, False, root)
        where = {p: i for i, p in enumerate(clear)}
        for i, r in enumerate(self.rows):
            r["i"], r["c"], r["dcp"] = i, where[r["clear"]], self.hazy.dcp[i]
        if regime == "S1":
            self.rows = [r for r in self.rows if r["A"][0] == 1.0]
        self.by_scene = {}
        for r in self.rows:
            if r["split"] == "train":
                self.by_scene.setdefault(r["scene"], []).append(r)
        self.scenes = sorted(self.by_scene)

    def epoch_plan(self, seed, epoch, crop=256):
        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(len(self.scenes))
        u = rng.random((len(order), 4))
        plan = []
        for s, (uv, uy, ux, uf) in zip(order, u):
            versions = self.by_scene[self.scenes[s]]
            r = versions[int(uv * len(versions))]
            h, w = self.clear.shapes[r["c"]]
            plan.append((r, int(uy * (max(h - crop, 0) + 1)), int(ux * (max(w - crop, 0) + 1)), uf < 0.5))
        return plan

    def to_device(self, device, splits=("train", "val")):
        """Copy the needed images to the GPU once; training and validation then never touch the disk."""
        self.device = device
        rows = [r for r in self.rows if r["split"] in splits]
        self.gpu = {}
        for key, pack, ids in (("I", self.hazy, sorted({r["i"] for r in rows})),
                               ("J", self.clear, sorted({r["c"] for r in rows}))):
            sizes = [pack.shapes[i][0] * pack.shapes[i][1] * 3 for i in ids]
            start = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
            flat = torch.empty(int(start[-1]), dtype=torch.uint8, device=device)
            for s in range(0, len(ids), 128):
                part = np.concatenate([pack[i].reshape(-1) for i in ids[s:s + 128]])
                flat[int(start[s]):int(start[s]) + len(part)] = torch.from_numpy(part).to(device)
            self.gpu[key] = (flat, {i: int(o) for i, o in zip(ids, start)})
        return self

    def _crops(self, key, ids, shapes, ys, xs, flips, crop):
        flat, start = self.gpu[key]
        dev = self.device
        off, h, w, y, x, f = torch.tensor(
            [(start[i], sh[0], sh[1], a, b, c) for i, sh, a, b, c in zip(ids, shapes, ys, xs, flips)],
            device=dev).T[:, :, None]
        r = torch.arange(crop, device=dev)
        yi, xi = y + r, x + torch.where(f > 0, crop - 1 - r, r)
        yi = torch.where(yi >= h, 2 * (h - 1) - yi, yi)  # reflect: 3 scenes are slightly small
        xi = torch.where(xi >= w, 2 * (w - 1) - xi, xi)
        pix = off[:, :, None] + (yi[:, :, None] * w[:, :, None] + xi[:, None, :]) * 3
        return flat[pix[..., None] + torch.arange(3, device=dev)]

    def batches(self, seed, epoch, batch=8, crop=256):
        """Yield (I, J, A_dcp, A_true); images are uint8 BHWC on the GPU. Drops the last partial batch."""
        plan = self.epoch_plan(seed, epoch, crop)
        for k in range(0, len(plan) - batch + 1, batch):
            rows, ys, xs, flips = zip(*plan[k:k + batch])
            shapes = [self.clear.shapes[r["c"]] for r in rows]
            flips = [int(f) for f in flips]
            yield (self._crops("I", [r["i"] for r in rows], shapes, ys, xs, flips, crop),
                   self._crops("J", [r["c"] for r in rows], shapes, ys, xs, flips, crop),
                   torch.tensor([r["dcp"] for r in rows]), torch.tensor([r["A"] for r in rows]))

    def _image(self, key, pack, i):
        if hasattr(self, "gpu") and i in self.gpu[key][1]:
            flat, start = self.gpu[key]
            h, w = pack.shapes[i]
            return flat[start[i]:start[i] + h * w * 3].view(h, w, 3)
        return pack[i]

    def load_t(self, r):
        d = np.load(self.root / "OTS_S3" / "depth" / f"{r['scene']}.npy").astype(np.float32)
        return np.exp(-r["beta"] * d)

    def images(self, split):
        """Yield full-size samples; `t` is a function returning the HxW transmission."""
        for r in self.rows:
            if r["split"] == split:
                yield dict(name=r["hazy"].stem, scene=r["scene"], beta=r["beta"], I=self._image("I", self.hazy, r["i"]),
                           J=self._image("J", self.clear, r["c"]), dcp=r["dcp"], true=r["A"], t=lambda r=r: self.load_t(r))


class SOTSOutdoor:
    """500 pairs. A, beta and t are not provided, so the "true" airlight models cannot be evaluated here."""

    def __init__(self, root=ROOT):
        self.names = sorted(p.stem for p in (SOTS / "gt").glob("*.png"))
        self.hazy = Pack("hazy_SOTS", [SOTS / "hazy" / f"{n}.jpg" for n in self.names], True, root)
        self.clear = Pack("clear_SOTS", [SOTS / "gt" / f"{n}.png" for n in self.names], False, root)

    def images(self, split="test"):
        for i, n in enumerate(self.names):
            yield dict(name=n, scene=n, beta=None, I=self.hazy[i], J=self.clear[i],
                       dcp=self.hazy.dcp[i], true=None, t=None)


def to_gpu(u8, device):
    """uint8 HWC or BHWC (numpy/torch) -> float BCHW in [0,1]."""
    x = torch.from_numpy(np.array(u8)) if isinstance(u8, np.ndarray) else u8
    if x.ndim == 3:
        x = x[None]
    return x.to(device).permute(0, 3, 1, 2).float().div_(255).contiguous()


def airlight_for(model, dcp, true, device):
    """Airlight tensor (B,3,1,1) for the "dcp" and "true" models, None for A = 1."""
    src = {"dcp": dcp, "true": true}.get(model.airlight)
    if src is None:
        return None
    return torch.as_tensor(src, dtype=torch.float32, device=device).reshape(-1, 3, 1, 1)
