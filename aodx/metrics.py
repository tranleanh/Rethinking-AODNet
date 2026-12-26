"""Metrics on BCHW float tensors in [0,1]."""
import math

import torch
import torch.nn.functional as F


def psnr(x, y):
    """Per-image PSNR (B,)."""
    return -10 * torch.log10(((x - y) ** 2).mean((1, 2, 3)).clamp_min(1e-12))


def ssim(x, y, size=11, sigma=1.5):
    """Per-image Gaussian-window SSIM on RGB, valid region only (Wang et al.)."""
    g = torch.arange(size, dtype=x.dtype, device=x.device) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    c = x.shape[1]

    def blur(a):
        a = F.conv2d(a, g.view(1, 1, 1, -1).expand(c, 1, 1, size), groups=c)
        return F.conv2d(a, g.view(1, 1, -1, 1).expand(c, 1, size, 1), groups=c)

    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return s.mean((1, 2, 3))


def rgb_to_lab(x):
    x = torch.where(x > 0.04045, ((x + 0.055) / 1.055).clamp_min(0) ** 2.4, x / 12.92)
    M = x.new_tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
    xyz = torch.einsum("ij,bjhw->bihw", M, x) / x.new_tensor([0.95047, 1.0, 1.08883]).view(1, 3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    X, Y, Z = f.unbind(1)
    return torch.stack((116 * Y - 16, 500 * (X - Y), 200 * (Y - Z)), 1)


def ciede2000(x, y):
    """Per-pixel CIEDE2000 (B,H,W) between sRGB images."""
    L1, a1, b1 = rgb_to_lab(x).unbind(1)
    L2, a2, b2 = rgb_to_lab(y).unbind(1)
    Cb = (torch.hypot(a1, b1) + torch.hypot(a2, b2)) / 2
    G = 0.5 * (1 - torch.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1, a2 = a1 * (1 + G), a2 * (1 + G)
    C1, C2 = torch.hypot(a1, b1), torch.hypot(a2, b2)
    h1, h2 = torch.atan2(b1, a1) % (2 * math.pi), torch.atan2(b2, a2) % (2 * math.pi)
    dh = h2 - h1
    dh = torch.where(dh > math.pi, dh - 2 * math.pi, torch.where(dh < -math.pi, dh + 2 * math.pi, dh))
    grey = C1 * C2 == 0
    dh = torch.where(grey, torch.zeros_like(dh), dh)
    dL, dC, dH = L2 - L1, C2 - C1, 2 * torch.sqrt(C1 * C2) * torch.sin(dh / 2)
    hs = h1 + h2
    hm = torch.where((h1 - h2).abs() > math.pi,
                     torch.where(hs < 2 * math.pi, hs + 2 * math.pi, hs - 2 * math.pi), hs) / 2
    hm = torch.where(grey, hs, hm)
    r = math.radians
    T = (1 - 0.17 * torch.cos(hm - r(30)) + 0.24 * torch.cos(2 * hm)
         + 0.32 * torch.cos(3 * hm + r(6)) - 0.20 * torch.cos(4 * hm - r(63)))
    Lm, Cm = (L1 + L2) / 2, (C1 + C2) / 2
    SL = 1 + 0.015 * (Lm - 50) ** 2 / torch.sqrt(20 + (Lm - 50) ** 2)
    SC, SH = 1 + 0.045 * Cm, 1 + 0.015 * Cm * T
    RT = (-2 * torch.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7))
          * torch.sin(r(60) * torch.exp(-((torch.rad2deg(hm) - 275) / 25) ** 2)))
    q = (dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH)
    return torch.sqrt(q.clamp_min(0))


def mean_residual_mse(x, y):
    """AOD-Net Table 3 split of the MSE, in 8-bit units: (mean image, residual)."""
    d = x - y
    m = d.mean((2, 3), keepdim=True)
    return (m ** 2).mean((1, 2, 3)) * 255 ** 2, ((d - m) ** 2).mean((1, 2, 3)) * 255 ** 2


def region_masks(I, J, t=None, margin=2 / 255, t_dense=0.5):
    """(B,H,W) masks from ground truth. The margin keeps JPEG noise out of `bright`."""
    masks = {"bright": (J > I + margin).any(1), "saturated": I.amax(1) > 0.9}
    if t is not None:
        masks["dense"] = t < t_dense
    return masks


def image_metrics(x, I, J, t=None):
    """All metrics for ONE image (batch size 1); x is the output before clamping.
    Region sums (_sse, _sae, _n) are pooled over images by the evaluator."""
    x = x.clamp(0, 1)
    mean_mse, res_mse = mean_residual_mse(x, J)
    d = x - J
    bias = d.mean((0, 2, 3))
    out = dict(psnr=psnr(x, J)[0], ssim=ssim(x, J)[0], de2000=ciede2000(x, J).mean(),
               bias_r=bias[0], bias_g=bias[1], bias_b=bias[2], cast=bias.max() - bias.min(),
               mse_mean=mean_mse[0], mse_residual=res_mse[0])
    for k, m in region_masks(I, J, t).items():
        n = m.sum()
        out[f"{k}_share"] = n / m.numel()
        out[f"{k}_sse"] = (d ** 2 * m[:, None]).sum() / 3
        out[f"{k}_sae"] = (d.abs() * m[:, None]).sum() / 3
        out[f"{k}_n"] = n
    return dict(zip(out, torch.stack([v.double() for v in out.values()]).tolist()))
