# Datasets

Datasets and checkpoints are hosted on [Figshare](https://doi.org/10.6084/m9.figshare.34908264). From the GitHub repository root, run `python scripts/download_assets.py` to install them into the layout below. See the [main README](../README.md) for offline installation using already downloaded ZIP files. Preserve all training images used for evaluation normalization.

| Dataset | Folder below `data/` | Test pairs |
|---|---|---:|
| Rigid | `motion_blur_exp/` | 10 |
| Elastic | `elastic/` | 20 |
| Focal | `focal/` | 20 |
| Mixed | `mix/` | 30 |
| Real TEM | `20260617_IRP_Over and Underfocus TEM for cavities/` | 5 |

The evaluation path is `<folder>/composite_misaligned/test`, containing `images/*.png` and matching `labels/*.txt`. Composite images are 1024×1024, with **RGB = [zero, under-focused, over-focused]**. Each label line is `0 x1 y1 x2 y2 ...`, a polygon in normalized image coordinates. The evaluator derives bounding boxes from polygon extrema.

Keep each composite's `train/images/`: evaluation derives normalization from these images. Real TEM normalization images are copies of the focal training images, so no external links are needed. Where present, `composite_correction/` contains original SIFT-corrected composites; evaluate them with `--skip_alignment`.

Other image folders retain the source views and available train/validation splits. `drift_meta/` stores synthetic displacement fields and generation parameters. `composite_1/` contains the existing detector dataset and SNR test variants. `simulated data/real_backgrounds/` supplies backgrounds for the synthetic generator.

The real TEM folder retains the original TIFF images and Inkscape SVG/PNG annotations. Each `pair_01`–`pair_05` corresponds to the original `Pair 1`–`Pair 5` folder. Under-focused images have −1 µm defocus; over-focused images have +5 µm defocus. Full images were resized with bilinear interpolation. Under-focused SVG objects define the labels for both composite versions; the over-focused channel alone is moved by SIFT correction.

| Pair | Label objects |
|---|---:|
| pair_01 | 48 |
| pair_02 | 42 |
| pair_03 | 22 |
| pair_04 | 30 |
| pair_05 | 21 |
