"""Haze model equations, DCP atmospheric light, and closed-form transmission."""
import cv2
import numpy as np


def synthesize(J, t, A):
    """Eq. (1): I = J t + A (1 - t)."""
    return J * t + A * (1 - t)


def invert(I, t, A):
    """Eq. (2): J = (I - A)/t + A."""
    return (I - A) / t + A


def k_from_physics(I, t, A, b=1.0):
    """Eq. (3): the K for which K (I - 1) + b equals Eq. (2)."""
    return ((I - A) / t + (A - b)) / (I - 1)


def reconstruct_from_k(I, K, b=1.0):
    return K * (I - 1) + b


def closed_form_t(I, J, A, t_min=None):
    """Least-squares t per pixel, shared by channels (last axis)."""
    t = ((I - A) * (J - A)).sum(-1) / np.maximum(((J - A) ** 2).sum(-1), 1e-12)
    return t if t_min is None else np.clip(t, t_min, 1.0)


def dcp_airlight(img_u8, patch=15, top=0.001):
    """He et al.: among the brightest 0.1% dark-channel pixels, the RGB of the
    input pixel with the highest intensity (channel mean). Returns [0,1] RGB."""
    dark = cv2.erode(img_u8.min(-1), np.ones((patch, patch), np.uint8))
    n = max(1, int(dark.size * top))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    cand = img_u8.reshape(-1, 3)[idx]
    return cand[cand.sum(-1, dtype=np.int32).argmax()].astype(np.float32) / 255
