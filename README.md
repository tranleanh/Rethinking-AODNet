# Rethinking the Joint Estimation in AOD-Net

Code for the paper **"Rethinking the Joint Estimation in AOD-Net"** (Le-Anh Tran).

AOD-Net reformulates the atmospheric scattering model so that the transmission and the
atmospheric light are "jointly" estimated in one variable K(x). The paper shows that, with
the bias b = 1 used in AOD-Net, this reformulation is exactly the scattering model with the
atmospheric light fixed to A = 1 and a three-channel inverse transmission that is only
constrained to be nonnegative. This repository contains the code to reproduce all experiments:

- the analysis of the released AOD-Net model (does K adapt to the atmospheric light?),
- the comparison of AOD-Net with **FixA**, a standard fixed-airlight model with a single
  bounded inverse transmission (Table 3),
- the same networks with the DCP estimate of A or the true A (Appendix A, Table 4).

## Model names

All models share the AOD-Net K-estimation network and the output `J = ReLU(u (I - A) + A)`;
they differ only in the inverse transmission `u` (the "head") and the atmospheric light `A`:

| Code name | Paper | `u` | `A` |
|---|---|---|---|
| `aod_A1` | AOD-Net | three-channel, `ReLU(z)` | 1 |
| `phys_A1` | FixA | one channel shared by R, G, B, `1 + 9 sigmoid(z)`, i.e. `t` in (0.1, 1) | 1 |
| `aod_Adcp`, `phys_Adcp` | DCP baseline (Appendix A) | as above | DCP estimate |
| `aod_Atrue`, `phys_Atrue` | true airlight (Appendix A) | as above | true A (OTS only) |

With `A = 1`, `aod_A1` is exactly AOD-Net (`J = K(I - 1) + 1`, Proposition 1); the released
AOD-Net weights load into it directly (`aodx/official.py`).

## Repository layout

```
aodx/      shared code: haze equations, data, model, metrics, training loop
configs/   training settings (Sec. 6.1)
data/      the OTS scenes shared with SOTS-Outdoor (excluded from training)
results/   the results behind Tables 1, 3 and 4 of the paper
tests/     unit tests
*.py       scripts (see below)
```

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.9, PyTorch 2.5.1 (CUDA 12.1). Training copies the training images to the
GPU once (about 8 GB for S2 or S3).

### Data

- **RESIDE OTS** (training and test sets S2/S3). Put the archives `clear.zip` and
  `part1.zip` ... `part4.zip` in one folder, then build the two sets:

  ```
  python prepare_ots_training_set.py --ots-root /path/to/OTS --exclude data/overlap_with_SOTS_Outdoor.txt
  python make_per_channel_airlight_dataset.py --ots-root /path/to/OTS
  ```

  This writes `datasets/OTS` (S2: original OTS images, gray airlight) and `datasets/OTS_S3`
  (S3: re-synthesized with a colored airlight). The 75 OTS scenes shared with SOTS-Outdoor are
  excluded; of the remaining scenes, 1,886 are used for training, 50 for validation and 50 for
  testing.

- **SOTS-Outdoor** (500 test pairs), arranged as `datasets/SOTS_outdoor/hazy/<id>.jpg` and
  `datasets/SOTS_outdoor/gt/<id>.png` with matching names (or set the environment variable
  `SOTS_OUTDOOR` to another folder with this layout).

- **Released AOD-Net weights**: download `AOD_Net.caffemodel` from the official repository
  (https://github.com/Boyiliee/AOD-Net) and put it at `references/AOD_Net.caffemodel`. It is
  read with a small protobuf reader; Caffe is not needed.

### Trained models

The 36 models of the paper (6 models x S2, S3 x 3 seeds) are provided as
`Rethinking-AODNet_models.zip` under [Releases](https://github.com/tranleanh/Rethinking-AODNet/releases).
Unzip it in the repository root; it creates `runs/airlight_comparison/<model>_<set>_s<seed>/`.

## Reproducing the paper

| Paper | Command | Output |
|---|---|---|
| Table 1 (channel spread of K), Table 2 (airlight sweep) | `python check_k_airlight_response.py` | `results/k_airlight_checks/` |
| Sec. 5.2 (K statistics on SOTS-Outdoor) | `python analyze_official_k_maps.py` | `results/k_stats_official/` |
| Training (36 runs: 6 models x S2, S3 x 3 seeds) | `python train_airlight_comparison.py` | `runs/airlight_comparison/` |
| Testing, Table 4 | `python evaluate_airlight_comparison.py --caffemodel references/AOD_Net.caffemodel` | `results/airlight_comparison/table.md` |
| Table 3 (FixA vs AOD-Net) | `python compare_fixedA1_vs_aodnet.py` | `results/airlight_comparison/fixedA1_vs_aodnet.md` |

Notes:

- Either train the models or unzip the released ones (see above). `train_airlight_comparison.py`
  skips finished runs, so to retrain next to the released models use another output folder,
  e.g. `--out runs/retrain`.
- Run `evaluate_airlight_comparison.py` before `compare_fixedA1_vs_aodnet.py`: it writes the
  per-image results (`results/airlight_comparison/per_image/`) that the comparison reads. The equivalence margin (default 0.1 dB, `--margin`) was set after the training
  runs, as stated in the paper.
- Unit tests: `python -m unittest discover tests`.

## Citation

```
@misc{tran2026rethinking,
  title  = {Rethinking the Joint Estimation in AOD-Net},
  author = {Tran, Le-Anh},
  year   = {2026}
}
```

## Acknowledgments

AOD-Net: B. Li, X. Peng, Z. Wang, J. Xu, and D. Feng, "AOD-Net: All-in-one dehazing network," ICCV 2017.
Datasets: RESIDE (B. Li et al., IEEE TIP 2019).
