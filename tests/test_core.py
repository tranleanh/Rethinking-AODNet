"""Unit tests. Run: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aodx import haze, metrics
from aodx.model import MODELS, Dehazer, count_params


class Equations(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.J, self.A = rng.random((5000, 3)), rng.uniform(0.6, 0.99, 3)
        self.t = rng.uniform(0.1, 1, (5000, 1))
        self.I = haze.synthesize(self.J, self.t, self.A)

    def test_eq4_equals_eq3(self):
        for b in (0.0, 0.5, 1.0, 1.7):
            K = haze.k_from_physics(self.I, self.t, self.A, b)
            err = np.abs(haze.reconstruct_from_k(self.I, K, b) - haze.invert(self.I, self.t, self.A)).max()
            self.assertLess(err, 1e-6)

    def test_k_is_inverse_t_when_a_is_1(self):
        I = haze.synthesize(self.J, self.t, 1.0)
        np.testing.assert_allclose(haze.k_from_physics(I, self.t, 1.0),
                                   np.broadcast_to(1 / self.t, I.shape), rtol=1e-8)

    def test_k_formula_for_a_below_1(self):
        u = 1 / self.t
        np.testing.assert_allclose(haze.k_from_physics(self.I, self.t, self.A),
                                   u - (1 - self.A) * (u - 1) / (1 - self.I), rtol=1e-6, atol=1e-9)

    def test_closed_form_t(self):
        np.testing.assert_allclose(haze.closed_form_t(self.I, self.J, self.A), self.t[:, 0], atol=1e-6)

    def test_dcp_airlight_on_uniform_haze(self):
        img = (np.random.default_rng(1).random((100, 100, 3)) * 100).astype(np.uint8)
        img[:40] = (200, 210, 220)
        np.testing.assert_allclose(haze.dcp_airlight(img), np.array([200, 210, 220]) / 255, atol=1e-6)


class Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.I, self.A = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 1, 1) * 0.4 + 0.6

    def test_six_models(self):
        self.assertEqual(MODELS, ["aod_A1", "aod_Adcp", "aod_Atrue", "phys_A1", "phys_Adcp", "phys_Atrue"])

    def test_param_counts(self):
        for name in MODELS:
            self.assertEqual(count_params(Dehazer(name)), 1761 if name.startswith("aod") else 1543, name)

    def test_u_ranges(self):
        z = torch.linspace(-50, 50, 1000)
        self.assertGreaterEqual(Dehazer("aod_A1").u(z).min().item(), 0)
        u = Dehazer("phys_A1").u(z)
        self.assertGreaterEqual(u.min().item(), 1 - 1e-6)
        self.assertLessEqual(u.max().item(), 10 + 1e-5)

    def test_aod_a1_is_aod_net_formula(self):
        """aod_A1 computes ReLU(K (I - 1) + 1) with K = ReLU(z): the official AOD-Net."""
        m = Dehazer("aod_A1")
        J, u = m(self.I, return_param=True)
        K = torch.relu(m.net(self.I))
        self.assertLess((J - torch.relu(K * self.I - K + 1)).abs().max().item(), 1e-6)
        self.assertEqual((u - K).abs().max().item(), 0)

    def test_only_airlight_differs(self):
        """With the same weights, A = 1 and an airlight input of 1 give the same output."""
        for head in ("aod", "phys"):
            torch.manual_seed(3)
            a1 = Dehazer(f"{head}_A1")
            ad = Dehazer(f"{head}_Adcp")
            ad.load_state_dict(a1.state_dict())
            self.assertLess((a1(self.I) - ad(self.I, torch.ones(2, 3, 1, 1))).abs().max().item(), 1e-6)

    def test_matched_start(self):
        """With zero conv5 weights every model starts at J = ReLU(1.5 (I - A) + A)."""
        for name in MODELS:
            m = Dehazer(name, u0=1.5)
            torch.nn.init.zeros_(m.net.conv5.weight)
            A = 1.0 if name.endswith("A1") else self.A
            J = m(self.I, None if name.endswith("A1") else self.A)
            self.assertLess((J - (1.5 * (self.I - A) + A).clamp_min(0)).abs().max().item(), 1e-5, name)

    def test_airlight_required(self):
        for name in ("aod_Adcp", "phys_Atrue"):
            with self.assertRaises(ValueError):
                Dehazer(name)(self.I)

    def test_official_weights_load(self):
        path = ROOT / "references" / "AOD_Net.caffemodel"
        if not path.exists():
            self.skipTest("official weights not found")
        from aodx.official import load_official
        m = load_official(path)
        self.assertAlmostEqual(m.net.conv5.bias.mean().item(), 1.06, 1)


class Metrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.random((60, 70, 3))
        self.y = np.clip(self.x + rng.normal(0, .1, self.x.shape), 0, 1)
        self.x[:5] = .5
        self.tx, self.ty = (torch.from_numpy(a).permute(2, 0, 1)[None] for a in (self.x, self.y))

    def test_against_skimage(self):
        from skimage.color import deltaE_ciede2000, rgb2lab
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
        self.assertAlmostEqual(metrics.psnr(self.tx, self.ty).item(),
                               peak_signal_noise_ratio(self.y, self.x, data_range=1), 6)
        s = structural_similarity(self.x, self.y, data_range=1, channel_axis=2, gaussian_weights=True,
                                  sigma=1.5, use_sample_covariance=False)
        self.assertAlmostEqual(metrics.ssim(self.tx, self.ty).item(), s, 5)
        ref = deltaE_ciede2000(rgb2lab(self.x), rgb2lab(self.y))
        self.assertLess(np.abs(metrics.ciede2000(self.tx, self.ty)[0].numpy() - ref).max(), 0.02)

    def test_mse_decomposition(self):
        a, b = metrics.mean_residual_mse(self.tx, self.ty)
        self.assertAlmostEqual((a + b).item(), ((self.x - self.y) ** 2).mean() * 255 ** 2, 6)


class GpuCrops(unittest.TestCase):
    def test_crops_match_numpy(self):
        """Crop indexing on the GPU cache (offset, flip, reflect padding) equals a plain numpy crop."""
        from aodx.data import OTSRegime
        rng = np.random.default_rng(0)
        shapes = [(300, 280), (250, 300), (270, 249)]
        ims = [rng.integers(0, 256, (*s, 3), dtype=np.uint8) for s in shapes]
        d = OTSRegime.__new__(OTSRegime)
        d.device = "cpu"
        start = np.concatenate(([0], np.cumsum([i.size for i in ims])))
        d.gpu = {"I": (torch.from_numpy(np.concatenate([i.ravel() for i in ims])), {k: int(start[k]) for k in range(3)})}
        ys, xs, fl = (30, 0, 14), (5, 44, 0), (1, 0, 1)
        got = d._crops("I", [0, 1, 2], shapes, ys, xs, fl, 256).numpy()
        for g, im, y, x, f in zip(got, ims, ys, xs, fl):
            c = im[y:y + 256, x:x + 256]
            c = np.pad(c, ((0, 256 - c.shape[0]), (0, 256 - c.shape[1]), (0, 0)), "reflect")
            np.testing.assert_array_equal(g, c[:, ::-1] if f else c)


if __name__ == "__main__":
    unittest.main()
