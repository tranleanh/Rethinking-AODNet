"""Load the official AOD_Net.caffemodel into the aod_A1 model with a minimal protobuf reader (no Caffe)."""
from pathlib import Path

import numpy as np
import torch

from .model import Dehazer


def _fields(buf):
    """Yield (field number, value) of one protobuf message."""
    i = 0

    def varint():
        nonlocal i
        v = s = 0
        while True:
            b = buf[i]
            i += 1
            v |= (b & 127) << s
            s += 7
            if b < 128:
                return v

    while i < len(buf):
        key = varint()
        wire = key & 7
        if wire == 0:
            val = varint()
        elif wire in (1, 2, 5):
            n = {1: 8, 5: 4}.get(wire) or varint()
            val = buf[i:i + n]
            i += n
        else:
            raise ValueError(f"bad wire type {wire}")
        yield key >> 3, val


def read_blobs(path):
    """{layer name: [flat float arrays]} for new (field 100) and V1 (field 2) layers."""
    out = {}
    for num, layer in _fields(Path(path).read_bytes()):
        if num not in (100, 2):
            continue
        name_f, blob_f = (1, 7) if num == 100 else (4, 6)
        fs = list(_fields(layer))
        name = next(v for k, v in fs if k == name_f).decode()
        blobs = [np.frombuffer(b"".join(d for n, d in _fields(v) if n == 5), "<f4").copy()
                 for k, v in fs if k == blob_f]
        if blobs:
            out[name] = blobs
    return out


def load_official(path):
    model = Dehazer("aod_A1")
    blobs = read_blobs(path)
    with torch.no_grad():
        for name, conv in model.net.named_children():
            w, b = blobs[name]
            conv.weight.copy_(torch.from_numpy(w).reshape(conv.weight.shape))
            conv.bias.copy_(torch.from_numpy(b).reshape(conv.bias.shape))
    return model
