# Standard fixed-A=1 model (phys_A1) vs AOD-Net (aod_A1)

Difference = phys_A1 - aod_A1, per image (mean over 3 seeds), 95% CI over images. PSNR verdict: equivalence margin 0.1 dB.

| Train -> test | N | AOD-Net PSNR | phys_A1 PSNR | dPSNR [95% CI] | Verdict | dSSIM [95% CI] | dCIEDE2000 [95% CI] |
|---|---|---|---|---|---|---|---|
| S2 -> S2 | 250 | 24.15 | 24.13 | -0.02 [-0.06, +0.02] | same (within +/-0.1) | -0.0053 [-0.0069, -0.0037] | +0.01 [-0.01, +0.03] |
| S3 -> S3 | 250 | 23.72 | 23.69 | -0.02 [-0.05, +0.01] | same (within +/-0.1) | -0.0067 [-0.0083, -0.0051] | +0.01 [-0.02, +0.03] |
| S2 -> sots_outdoor | 500 | 23.40 | 23.43 | +0.03 [+0.01, +0.06] | same (within +/-0.1) | -0.0001 [-0.0006, +0.0004] | -0.05 [-0.06, -0.03] |
| S3 -> sots_outdoor | 500 | 23.45 | 23.45 | -0.00 [-0.02, +0.02] | same (within +/-0.1) | -0.0021 [-0.0029, -0.0013] | -0.04 [-0.05, -0.03] |
