# UQ-INR: test-time alignment for multi-focus TEM

Code for **Robust Multi-Focus TEM Image Analysis via SAHI-Enhanced Elastic Drift Correction**.

UQ-INR aligns an over-focused TEM image to an under-focused reference using an implicit deformation network. Image similarity, detector-prediction consistency and uncertainty weighting guide registration. The resulting composite is evaluated by the same frozen INR-TEM detector used for the comparison methods.

**Data and pretrained weights:** [Figshare, DOI: 10.6084/m9.figshare.34908264](https://doi.org/10.6084/m9.figshare.34908264). Large files are hosted on Figshare; this GitHub repository contains the source, evaluation settings and instructions.

## Install

The recorded research environment is Python 3.8.18, PyTorch 2.2.0 and CUDA 12.1. Full evaluations require a compatible NVIDIA GPU.

```bash
git clone https://github.com/VillaHsu/UQ-INR.git
cd UQ-INR
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Download data and weights

Run these commands from the repository root:

```bash
# Inspect sizes and destinations without downloading anything.
python scripts/download_assets.py --dry-run

# Download both archives, verify SHA-256, and install only the assets.
python scripts/download_assets.py

# Check source/input hashes, dataset layout and imports.
python scripts/verify.py --hashes
```

Allow approximately **10 GiB** of disk space for the downloaded archives and extracted assets, plus space for experiment outputs. Archives are cached in `.downloads/`. The installer preserves the GitHub source and documentation and refuses to overwrite a differing existing asset. It can be rerun after an interrupted installation.

If you already have the two Figshare ZIP files, reuse them without downloading:

```bash
python scripts/download_assets.py --archive-dir /path/to/folder/containing/the/two/zips --offline
```

The files are [`01_code_and_weights.zip`](https://ndownloader.figshare.com/files/71063943) and [`02_datasets.zip`](https://ndownloader.figshare.com/files/71063946). The installer extracts only the checkpoints from the first ZIP, then the datasets and synthetic backgrounds from the second. Do not extract the archived source over this GitHub checkout. Use `--only weights` or `--only datasets` for a partial installation; full verification and recorded evaluations require both.

## Run an evaluation

```bash
# Preview commands, then run three seeds.
bash run_experiments.sh rigid uqinr --dry-run
bash run_experiments.sh rigid uqinr
```

Datasets: `rigid`, `elastic`, `focal`, `mixed`, `real`. Seeds and common settings are at the top of `run_experiments.sh`. Each run writes to a new directory under `outputs/`.

| Method argument | Registration objective |
|---|---|
| `geometric` | Image similarity and deformation regularization; prediction-loss weight is zero |
| `consistency` | Add unweighted prediction consistency; retain the foreground mask |
| `entropy` | Use entropy-weighted prediction consistency |
| `uqinr` | Add SAHI variance weighting to entropy-weighted consistency |

All four use the shared prediction-consistency procedure. The geometric control still computes auxiliary detector predictions, but their loss coefficient is zero. The simple script uses 200 optimization steps (500 for real TEM), learning rate 1e-4, fold weight 200, and SAHI patch/overlap/variance coefficient 512/0.25/10 (patch 256 for real TEM). This script uses common defaults; use recorded replay below to match a particular reported experiment.

## Reproduce recorded results

`reproduction/runs.json` records 52 evaluations with their arguments, seeds and reference metrics. Replay uses the corresponding diagnostic observers and creates a fresh output directory for every invocation.

```bash
# List available runs.
python scripts/reproduce.py --list

# Preview the three recorded rigid UQ-INR commands.
python scripts/reproduce.py --dataset rigid --method uqinr --study 0918

# Execute those three runs.
python scripts/reproduce.py --dataset rigid --method uqinr --study 0918 --execute

# Recalculate reference means and population SD without inference.
python scripts/reproduce.py --reference-summary
```

| Result group | Study / dataset / method |
|---|---|
| Rigid UQ-INR | `0918 / rigid / uqinr` |
| Elastic main comparison UQ-INR | `0917 / elastic / uqinr` |
| Geometric and entropy controls | `0918 / rigid or elastic / geometric or entropy` |
| Unweighted consistency | `0921 / rigid or elastic / unweighted` |
| Elastic controlled-ablation UQ-INR | `0918 / elastic / uqinr` |
| Focal geometric and UQ-INR | `0918 / focal / geometric or uqinr` |
| Mixed and real TEM UQ-INR | `0917 / mixed or real / uqinr` |
| Recorded focal/real baseline runs | Inspect `--list --study baseline` |

Study codes identify archived experiment protocols. Elastic main-comparison and controlled-ablation results use different recorded runs; do not combine their averages. The simple script calls unweighted consistency `consistency`, whereas recorded replay calls it `unweighted`.

Replay outputs include commands, console logs, `metrics.json`, observer diagnostics where applicable, and evaluator visualizations. A completed batch produces `selected_attempts.json` and `summary.csv` under `outputs/reproductions/`. Only the explicitly selected successful runs in that batch are summarized. `reproduction/reference_summary.csv` contains the archived reference summary.

Evaluation retains the original selection of detection thresholds and NMS settings using evaluation labels. Population SD describes variation across optimization runs; displacement measures movement, rather than alignment error. Results may vary with hardware and software. Some earlier baseline runs lack complete argument/seed records and are not represented as exact replays; the available training tools do not reconstruct missing detector-training histories.

## Files and additional methods

| Location | Purpose |
|---|---|
| `src/registration.py` | Corrected implicit registration and uncertainty weighting |
| `src/eval.py`, `src/eval_focal.py` | Detection evaluation; focal uses the latter |
| `src/model.py`, `src/swin_transformer_v2/` | INR-TEM detector and backbone |
| `src/idir_baseline.py`, `src/baselines.py` | IDIR and VoxelMorph implementations |
| `src/dataset.py`, `utils.py`, `metrics.py` | Loading, normalization and detection metrics |
| `src/train.py`, `train_voxelmorph.py`, `predict.py` | Training and prediction utilities |
| `src/prepare_real_tem_dataset.py`, `_render_tem_annotations.py` | Real TEM TIFF/SVG conversion |
| `simulated data/` | Synthetic generation and original SIFT correction |
| [`data/README.md`](data/README.md) | Dataset paths, image channels and annotation format |
| `weights/` | Downloaded detector and VoxelMorph checkpoints |
| `reproduction/` | Recorded arguments, reference metrics, hashes and diagnostic observers |
| `scripts/`, `tests/` | Asset installation, replay and validation |

Run individual entry points from `src/` so the existing backbone path resolves:

```bash
cd src
python eval.py --help
python eval_focal.py --help
```

No alignment uses `--skip_alignment`. Evaluate stored SIFT-corrected images from `composite_correction/test` with `--skip_alignment`. IDIR uses `--alignment_method idir`; VoxelMorph uses `--alignment_method voxelmorph --voxelmorph_model_path <checkpoint>`. Both evaluators also need the data and detector arguments shown in their help. Optional TIFF/SVG preparation needs system Python with Cairo, GI and Rsvg; it is not required to evaluate the prepared datasets.

The six files in `weights/` comprise three detectors (`sim`, `under`, `over`) and three VoxelMorph checkpoints. A seventh required checkpoint is installed at `src/swin_transformer_v2/cifar10_swin_t_deformable_best_model_backbone.pt`.

## Validation

```bash
python tests/test_download_assets.py
python scripts/verify.py --hashes
python tests/check_registration.py --variant-dir . --output-dir outputs/registration_checks
```

Registration checks cover known-answer SAHI variance/layout and deformation derivatives. The scientific source matches the corrected experiment implementation; source provenance is recorded in `reproduction/source_origins.json`. Git ignores downloaded data, checkpoints, archives, caches and generated outputs.
