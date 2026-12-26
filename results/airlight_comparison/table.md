# Airlight comparison: same network, only A changes

Mean over seeds (+/- std of the per-seed means). dPSNR: paired per image against A = 1 (same head, same training set), mean with 95% CI over images. Verdict: equivalence margin 0.1 dB on the CI.

## Trained on S2, tested on S2, head aod

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 24.15 +/- 0.05 | 0.9290 +/- 0.0140 | 5.22 +/- 0.06 | - | - | - |
| dcp | 3 | 24.21 +/- 0.08 | 0.9289 +/- 0.0058 | 5.52 +/- 0.05 | +0.06 [-0.24, +0.36] | not within margin | +0.04, +0.04, +0.11 |
| true | 3 | 24.96 +/- 0.10 | 0.9325 +/- 0.0092 | 4.80 +/- 0.06 | +0.81 [+0.48, +1.13] | better by > 0.1 | +0.88, +0.65, +0.88 |

## Trained on S2, tested on S2, head phys

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 24.13 +/- 0.07 | 0.9238 +/- 0.0091 | 5.23 +/- 0.06 | - | - | - |
| dcp | 3 | 24.14 +/- 0.07 | 0.9219 +/- 0.0036 | 5.59 +/- 0.04 | +0.01 [-0.29, +0.31] | not within margin | +0.05, +0.10, -0.11 |
| true | 3 | 24.90 +/- 0.08 | 0.9272 +/- 0.0032 | 4.80 +/- 0.04 | +0.77 [+0.44, +1.10] | better by > 0.1 | +0.84, +0.86, +0.61 |

## Trained on S2, tested on sots_outdoor, head aod

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 23.40 +/- 0.09 | 0.9132 +/- 0.0034 | 5.68 +/- 0.06 | - | - | - |
| dcp | 3 | 23.83 +/- 0.05 | 0.9191 +/- 0.0031 | 5.54 +/- 0.05 | +0.43 [+0.29, +0.56] | better by > 0.1 | +0.31, +0.60, +0.37 |

## Trained on S2, tested on sots_outdoor, head phys

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 23.43 +/- 0.07 | 0.9132 +/- 0.0037 | 5.64 +/- 0.04 | - | - | - |
| dcp | 3 | 23.77 +/- 0.04 | 0.9151 +/- 0.0022 | 5.52 +/- 0.02 | +0.34 [+0.19, +0.48] | better by > 0.1 | +0.29, +0.31, +0.42 |

## Trained on S3, tested on S3, head aod

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 23.72 +/- 0.02 | 0.9263 +/- 0.0103 | 7.35 +/- 0.01 | - | - | - |
| dcp | 3 | 24.15 +/- 0.04 | 0.9295 +/- 0.0064 | 6.82 +/- 0.03 | +0.43 [+0.17, +0.70] | better by > 0.1 | +0.49, +0.39, +0.41 |
| true | 3 | 24.79 +/- 0.03 | 0.9246 +/- 0.0023 | 5.38 +/- 0.02 | +1.07 [+0.84, +1.30] | better by > 0.1 | +1.07, +1.05, +1.08 |

## Trained on S3, tested on S3, head phys

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 23.69 +/- 0.09 | 0.9196 +/- 0.0059 | 7.36 +/- 0.05 | - | - | - |
| dcp | 3 | 24.06 +/- 0.08 | 0.9260 +/- 0.0124 | 6.84 +/- 0.09 | +0.37 [+0.11, +0.62] | better by > 0.1 | +0.32, +0.45, +0.32 |
| true | 3 | 24.67 +/- 0.18 | 0.9192 +/- 0.0100 | 5.41 +/- 0.10 | +0.97 [+0.75, +1.20] | better by > 0.1 | +1.10, +1.22, +0.60 |

## Trained on S3, tested on sots_outdoor, head aod

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 23.45 +/- 0.04 | 0.9155 +/- 0.0033 | 5.67 +/- 0.04 | - | - | - |
| dcp | 3 | 23.80 +/- 0.06 | 0.9201 +/- 0.0030 | 5.53 +/- 0.07 | +0.35 [+0.21, +0.49] | better by > 0.1 | +0.31, +0.46, +0.28 |

## Trained on S3, tested on sots_outdoor, head phys

| Airlight | Seeds | PSNR | SSIM | CIEDE2000 | dPSNR vs A=1 (95% CI) | Verdict | per-seed dPSNR |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 23.45 +/- 0.06 | 0.9134 +/- 0.0019 | 5.63 +/- 0.05 | - | - | - |
| dcp | 3 | 23.67 +/- 0.14 | 0.9156 +/- 0.0029 | 5.51 +/- 0.04 | +0.22 [+0.07, +0.37] | not within margin | +0.25, +0.30, +0.11 |

## Reference: official AOD-Net weights (trained on NYU by the authors)

| Test set | PSNR | SSIM | CIEDE2000 |
|---|---|---|---|
| S2 | 17.85 | 0.8592 | 10.35 |
| S3 | 17.50 | 0.8514 | 12.48 |
| sots_outdoor | 20.47 | 0.9072 | 7.13 |
