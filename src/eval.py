"""
Eval script: runs detection + (optional) TTA alignment, then performs the same threshold grid search
and reports P/R/mAP/F1.

## Usage (how to run each method)

Assume you run from `src/` (or adjust paths):

- Baseline (no alignment):
  `python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --skip_alignment`

- LNCC (SIREN + LNCC):
  `python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --alignment_method lncc`

- Prediction consistency (requires under/over single-view models):
  `python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --alignment_method prediction_consistency --alignment_model_under <UNDER_PTH> --alignment_model_over <OVER_PTH>`

  Optional (SAHI trust map):
  `--alignment_use_sahi --alignment_patch_size 512 --alignment_overlap_ratio 0.25`

- VoxelMorph (needs pretrained weights):
  `python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --alignment_method voxelmorph --voxelmorph_model_path <VOXELMORPH_PTH>`

- Detection vis + **warp grid** (needs alignment; not with `--skip_alignment`):
  Set `--save_vis_dir`, then add `--save_warp_grid`. Also writes `{stem}_warp_grid.png` (aligned moving grayscale + drift mesh consistent with `grid_sample`).
  Example:
  `python eval.py ... --save_vis_dir ../vis/run1 --save_warp_grid`

- **Joint uncertainty (entropy + SAHI)** (`prediction_consistency` only; needs `--alignment_use_sahi` and `--save_vis_dir`):
  `--save_joint_uq` also saves `{stem}_joint_uq.png` (Fixed | \(U_{joint}=\beta H_U + \beta_v U_{var}\)).
"""

import os
import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, ToTensor, Normalize, Resize
from model import INRObjectDetection
from dataset import CavityDataset
from utils import apply_nms, visualize_boxes, compute_mean_std
from log import setup_logger
from metrics import compute_metrics, PascalVOCMetrics
from real_world_results import save_eval_metrics
import itertools
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from registration import (
    optimize_alignment,
    optimize_alignment_prediction_consistency,
    optimize_alignment_prediction_consistency_idir_step4,
    optimize_alignment_new_lncc_idir_style,
)
from idir_baseline import optimize_alignment_idir
from torchvision.utils import save_image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Module-level logger; set by main or by search_alignment_params before calling evaluate_model()
logger = None

# Methods that use under/over models + optional SAHI joint UQ visualization
PRED_CONSISTENCY_LIKE_METHODS = frozenset(
    {"prediction_consistency", "prediction_consistency_idir_step4"}
)


def _save_boxes_vis(image, pred_boxes, gt_boxes, save_path):
    """Draw GT (yellow) first, then pred (red) so red boxes appear on top. Save to save_path."""
    fig, ax = plt.subplots(1, figsize=(8, 8))
    if image.dim() == 3 and image.shape[0] == 3:
        ax.imshow(image.permute(1, 2, 0).cpu().numpy())
    else:
        ax.imshow(image.cpu().numpy().squeeze(), cmap="gray")
    for box in gt_boxes:
        x_min, y_min, x_max, y_max = box.cpu().numpy()
        rect = patches.Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            linewidth=2,
            edgecolor="yellow",
            facecolor="none",
        )
        ax.add_patch(rect)
    for box in pred_boxes:
        x_min, y_min, x_max, y_max = box.cpu().numpy()
        rect = patches.Rectangle(
            (x_min, y_min),
            x_max - x_min,
            y_max - y_min,
            linewidth=2,
            edgecolor="r",
            facecolor="none",
        )
        ax.add_patch(rect)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _warp_ij_to_px_eval(drift: np.ndarray, i: int, j: int) -> tuple:
    """Same as registration / paper_figures.warp_grid: normalized grid + drift → pixel coords (origin=upper)."""
    H, W, _ = drift.shape
    denom_x = max(W - 1, 1)
    denom_y = max(H - 1, 1)
    nx = 2.0 * j / denom_x - 1.0
    ny = 2.0 * i / denom_y - 1.0
    wx = nx + float(drift[i, j, 0])
    wy = ny + float(drift[i, j, 1])
    px = (wx + 1.0) * 0.5 * denom_x
    py = (wy + 1.0) * 0.5 * denom_y
    return px, py


def _plot_warp_grid_ax_eval(ax, drift: np.ndarray, stride: int, color: str, lw: float, alpha: float) -> None:
    H, W, _ = drift.shape
    st = max(1, int(stride))
    for i in range(0, H, st):
        for j in range(0, W - 1, st):
            j1 = min(j + st, W - 1)
            x0, y0 = _warp_ij_to_px_eval(drift, i, j)
            x1, y1 = _warp_ij_to_px_eval(drift, i, j1)
            ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha)
    for j in range(0, W, st):
        for i in range(0, H - 1, st):
            i1 = min(i + st, H - 1)
            x0, y0 = _warp_ij_to_px_eval(drift, i, j)
            x1, y1 = _warp_ij_to_px_eval(drift, i1, j)
            ax.plot([x0, x1], [y0, y1], color=color, lw=lw, alpha=alpha)


def _save_warp_grid_png(
    drift_hw2: np.ndarray,
    bg_hw: np.ndarray,
    save_path: str,
    *,
    stride: int = 24,
    color: str = "red",
    linewidth: float = 0.9,
    alpha: float = 0.95,
    dpi: int = 150,
) -> None:
    """drift [H,W,2] float32; bg [H,W] grayscale in [0, 1]."""
    H, W, _ = drift_hw2.shape
    if bg_hw.shape != (H, W):
        raise ValueError(f"bg shape {bg_hw.shape} != drift ({H},{W})")
    fig_w = 8.0
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_w * H / max(W, 1)))
    ax.imshow(bg_hw, cmap="gray", vmin=0, vmax=1, aspect="auto")
    _plot_warp_grid_ax_eval(ax, drift_hw2, stride, color, linewidth, alpha)
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def _save_joint_uq_vis(fixed_1ch: torch.Tensor, uq_bhw1: torch.Tensor, save_path: str) -> None:
    """Side-by-side: fixed [1,1,H,W] gray | U_joint [1,h,w,1] upsampled heatmap (percentile scaling)."""
    fixed_np = fixed_1ch[0, 0].cpu().numpy()
    fh, fw = fixed_np.shape
    t = uq_bhw1.permute(0, 3, 1, 2).float()
    if t.shape[2] != fh or t.shape[3] != fw:
        t = F.interpolate(t, size=(fh, fw), mode="bilinear", align_corners=False)
    u_np = t[0, 0].detach().cpu().numpy()
    u_np = np.clip(u_np, 0, None)
    if np.isfinite(u_np).any():
        lo = float(np.percentile(u_np, 1))
        hi = float(np.percentile(u_np, 99))
    else:
        lo, hi = 0.0, 1.0
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = lo + 1e-6
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(fixed_np, cmap="gray")
    axes[0].set_title("Fixed (under)")
    axes[0].axis("off")
    im = axes[1].imshow(u_np, cmap="viridis", vmin=lo, vmax=hi)
    axes[1].set_title("Joint uncertainty")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# Custom collate function for handling BoxList objects
def custom_collate(batch):
    images = torch.stack([item[0] for item in batch])  # Stack images into a tensor
    targets = [item[1] for item in batch]  # Keep targets as a list
    return images, targets


def _compute_eval_metrics(detections, class_labels, box_labels, imgsz):
    """Adapt the shared evaluator's legacy empty result without editing metrics.py."""
    result = compute_metrics(detections, class_labels, box_labels, imgsz)
    if not isinstance(result, PascalVOCMetrics):
        return result

    # Only the no-predictions branch returns this dataclass. Keep zero scores and
    # count GT sizes using the same float64 boxes and boundaries as voc_eval.
    counts = {"Overall": result.total_ground_truth_detections,
              "Small": 0, "Medium": 0, "Large": 0}
    small_threshold = 0.001 * (imgsz * imgsz)
    large_threshold = 0.005 * (imgsz * imgsz)
    for boxes in box_labels:
        boxes = boxes.numpy().astype(np.float64)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        counts["Small"] += int((areas < small_threshold).sum())
        counts["Medium"] += int(((areas >= small_threshold) & (areas < large_threshold)).sum())
        counts["Large"] += int((areas >= large_threshold).sum())
    return {
        group: {"Total Ground Truth": count, "TP": 0, "FP": 0,
                "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "mAP": 0.0}
        for group, count in counts.items()
    }


def evaluate_model(
    model,
    test_dataloader,
    device,
    imgsz,
    output_size,
    args,
    alignment_model_under=None,
    alignment_model_over=None,
    return_metrics=False,
    save_vis_dir=None,
    mean=None,
    std=None,
    test_dataset=None,
    save_warp_grid=False,
    save_joint_uq=False,
    save_metrics=False,
):
    """
    Evaluate the trained model on test data.
    If return_metrics=True, returns (best_f1, best_metrics, best_thresholds) for use by param search or run_eval_from_spec.
    If save_vis_dir is set (and mean, std, test_dataset provided), saves per-image vis after Phase 2 (composite + GT/pred boxes).
    When args.skip_alignment=True, composite = fixed + original moving (no alignment).
    If save_warp_grid=True (requires save_vis_dir and alignment), also saves {stem}_warp_grid.png per image.
    If save_joint_uq=True (requires save_vis_dir, prediction_consistency, alignment_use_sahi, not skip_alignment), saves {stem}_joint_uq.png (U_joint).
    If save_metrics=True (requires visualization inputs), saves metrics.json including mean drift for repeat summaries.
    """
    model.eval()
    logger.info("Starting inference & alignment (Phase 1)...")
    if args.skip_alignment:
        logger.info("⚠️  SKIPPING Alignment Step (Baseline Mode)")

    # --- PHASE 1: INFERENCE (Run Once) ---
    all_raw_predictions = []  # Store (cls, reg, center, image_shape)
    all_ground_truths = []  # Store (bbox, label)
    all_images = []  # Optional: Store for visualization
    all_composites = []  # For save_vis_dir: (fixed + aligned_moving) or (fixed + moving) when skip_alignment
    all_drifts = []  # For save_warp_grid: per-sample drift [1,H,W,2] CPU or None
    all_joint_uq = []  # For save_joint_uq: {"fixed", "uq"} CPU per image
    drift_magnitudes = []
    do_vis = save_vis_dir and mean is not None and std is not None and test_dataset is not None
    if save_metrics and not do_vis:
        raise ValueError("save_metrics requires save_vis_dir and mean/std/test_dataset")
    want_drift = bool((save_warp_grid or save_metrics) and do_vis and not args.skip_alignment)
    want_joint_uq = bool(
        save_joint_uq
        and do_vis
        and not args.skip_alignment
        and getattr(args, "alignment_method", "lncc") in PRED_CONSISTENCY_LIKE_METHODS
        and bool(getattr(args, "alignment_use_sahi", False))
    )
    if save_joint_uq:
        if not do_vis:
            raise ValueError("save_joint_uq requires save_vis_dir and mean/std/test_dataset")
        if args.skip_alignment:
            raise ValueError("save_joint_uq is incompatible with skip_alignment")
        if getattr(args, "alignment_method", "lncc") not in PRED_CONSISTENCY_LIKE_METHODS:
            raise ValueError(
                "save_joint_uq only supports alignment_method in "
                f"{sorted(PRED_CONSISTENCY_LIKE_METHODS)}"
            )
        if not getattr(args, "alignment_use_sahi", False):
            raise ValueError("save_joint_uq requires alignment_use_sahi=True (needs U_var)")
    if do_vis:
        os.makedirs(save_vis_dir, exist_ok=True)
    if save_metrics:
        # Also invalidate previous results for callers using evaluate_model directly.
        (Path(save_vis_dir) / "metrics.json").write_text('{"schema_version": 1, "completed": false}\n')

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(test_dataloader):
            images = images.to(device)

            # --- ALIGNMENT ---
            # Green (1) = Fixed (Under), Blue (2) = Moving (Over)
            if images.shape[0] >= 1:  # Handle batch size
                # Slicing keeps dimension [B, 1, H, W]
                fixed = images[:, 1:2, :, :].clone()
                moving = images[:, 2:3, :, :].clone()

                # Run TTA Optimization
                final_drift = None
                uq = None
                if not args.skip_alignment:
                    method = getattr(args, "alignment_method", "lncc")
                    if method == "prediction_consistency":
                        rd, rjuq = want_drift, want_joint_uq
                        out = optimize_alignment_prediction_consistency(
                            fixed,
                            moving,
                            alignment_model_under,
                            alignment_model_over,
                            steps=getattr(args, "alignment_steps", 200),
                            lr=getattr(args, "alignment_lr", 1e-4),
                            beta=getattr(args, "alignment_beta", 1.0),
                            tau=getattr(args, "alignment_tau", 0.02),
                            lambda_img_start=getattr(args, "alignment_lambda_img_start", 1.0),
                            lambda_img_end=getattr(args, "alignment_lambda_img_end", 0.1),
                            lambda_pred_start=getattr(args, "alignment_lambda_pred_start", 0.1),
                            lambda_pred_end=getattr(args, "alignment_lambda_pred_end", 1.0),
                            lambda_smooth=getattr(args, "alignment_reg_weight", 0.1),
                            lambda_smooth_start=getattr(args, "alignment_smooth_start", 0.02),
                            lambda_fold=getattr(args, "alignment_fold_weight", 200.0),
                            use_sahi=getattr(args, "alignment_use_sahi", False),
                            patch_size=getattr(args, "alignment_patch_size", 512),
                            overlap_ratio=getattr(args, "alignment_overlap_ratio", 0.25),
                            beta_v=getattr(args, "alignment_beta_v", 10.0),
                            return_drift=rd,
                            return_joint_uq=rjuq,
                        )
                        if rd and rjuq:
                            aligned_moving, final_drift, uq = out
                        elif rd:
                            aligned_moving, final_drift = out
                        elif rjuq:
                            aligned_moving, uq = out
                        else:
                            aligned_moving = out
                    elif method == "prediction_consistency_idir_step4":
                        rd, rjuq = want_drift, want_joint_uq
                        out = optimize_alignment_prediction_consistency_idir_step4(
                            fixed,
                            moving,
                            alignment_model_under,
                            alignment_model_over,
                            steps=getattr(args, "alignment_steps", 2500),
                            lr=getattr(args, "alignment_lr", 1e-5),
                            beta=getattr(args, "alignment_beta", 1.0),
                            tau=getattr(args, "alignment_tau", 0.02),
                            lambda_img_start=getattr(args, "alignment_lambda_img_start", 1.0),
                            lambda_img_end=getattr(args, "alignment_lambda_img_end", 0.1),
                            lambda_pred_start=getattr(args, "alignment_lambda_pred_start", 0.1),
                            lambda_pred_end=getattr(args, "alignment_lambda_pred_end", 1.0),
                            use_sahi=getattr(args, "alignment_use_sahi", False),
                            patch_size=getattr(args, "alignment_patch_size", 512),
                            overlap_ratio=getattr(args, "alignment_overlap_ratio", 0.25),
                            beta_v=getattr(args, "alignment_beta_v", 10.0),
                            return_drift=rd,
                            return_joint_uq=rjuq,
                            alpha_bending=getattr(args, "idir_bending", 10.0),
                            coord_batch_size=getattr(args, "idir_coord_batch", 10000),
                            omega=32.0,
                            seed=getattr(args, "seed", None),
                        )
                        if rd and rjuq:
                            aligned_moving, final_drift, uq = out
                        elif rd:
                            aligned_moving, final_drift = out
                        elif rjuq:
                            aligned_moving, uq = out
                        else:
                            aligned_moving = out
                    elif method == "lncc":
                        if want_drift:
                            aligned_moving, final_drift = optimize_alignment(
                                fixed,
                                moving,
                                steps=getattr(args, "alignment_steps", 200),
                                lr=getattr(args, "alignment_lr", 1e-4),
                                lambda_smooth=getattr(args, "alignment_reg_weight", 0.1),
                                lambda_smooth_start=getattr(args, "alignment_smooth_start", 0.02),
                                lambda_fold=getattr(args, "alignment_fold_weight", 200.0),
                                return_drift=True,
                            )
                        else:
                            aligned_moving = optimize_alignment(
                                fixed,
                                moving,
                                steps=getattr(args, "alignment_steps", 200),
                                lr=getattr(args, "alignment_lr", 1e-4),
                                lambda_smooth=getattr(args, "alignment_reg_weight", 0.1),
                                lambda_smooth_start=getattr(args, "alignment_smooth_start", 0.02),
                                lambda_fold=getattr(args, "alignment_fold_weight", 200.0),
                            )
                    elif method == "voxelmorph":
                        from baselines import align_voxelmorph

                        aligned_moving, final_drift = align_voxelmorph(
                            fixed,
                            moving,
                            model_path=getattr(args, "voxelmorph_model_path", None),
                        )
                    elif method == "new_lncc_idir_style":
                        if want_drift:
                            aligned_moving, final_drift = optimize_alignment_new_lncc_idir_style(
                                fixed,
                                moving,
                                steps=getattr(args, "alignment_steps", 2500),
                                lr=getattr(args, "alignment_lr", 1e-5),
                                alpha_bending=getattr(args, "idir_bending", 10.0),
                                coord_batch_size=getattr(args, "idir_coord_batch", 10000),
                                return_drift=True,
                                seed=getattr(args, "seed", None),
                            )
                        else:
                            aligned_moving = optimize_alignment_new_lncc_idir_style(
                                fixed,
                                moving,
                                steps=getattr(args, "alignment_steps", 2500),
                                lr=getattr(args, "alignment_lr", 1e-5),
                                alpha_bending=getattr(args, "idir_bending", 10.0),
                                coord_batch_size=getattr(args, "idir_coord_batch", 10000),
                                return_drift=False,
                                seed=getattr(args, "seed", None),
                            )
                    elif method == "idir":
                        # IDIR-style: see idir_baseline.py; alignment_reg_weight -> alpha_bending (run.py uses ~10)
                        if want_drift:
                            aligned_moving, final_drift = optimize_alignment_idir(
                                fixed,
                                moving,
                                steps=getattr(args, "alignment_steps", 2500),
                                lr=getattr(args, "alignment_lr", 1e-5),
                                alpha_bending=getattr(args, "idir_bending", 10.0),
                                return_drift=True,
                            )
                        else:
                            aligned_moving = optimize_alignment_idir(
                                fixed,
                                moving,
                                steps=getattr(args, "alignment_steps", 2500),
                                lr=getattr(args, "alignment_lr", 1e-5),
                                alpha_bending=getattr(args, "idir_bending", 10.0),
                                return_drift=False,
                            )
                    else:
                        raise ValueError(f"Unknown alignment_method: {method}")
                else:
                    aligned_moving = moving

                if save_metrics:
                    if args.skip_alignment:
                        drift_magnitudes.append(0.0)
                    else:
                        if final_drift is None:
                            raise ValueError("Alignment did not return drift for metrics export")
                        drift_magnitudes.extend(
                            (final_drift.detach() ** 2).sum(dim=-1).sqrt().flatten(1).mean(1).cpu().tolist()
                        )

                # Update the Blue channel with aligned version
                images[:, 2:3, :, :] = aligned_moving
                if do_vis:
                    composite = torch.zeros(3, fixed.shape[2], fixed.shape[3], device=fixed.device)
                    composite[0:1], composite[1:2], composite[2:3] = (
                        0.0,
                        fixed.squeeze(1),
                        aligned_moving.squeeze(1),
                    )
                    composite_denorm = composite.clone()
                    composite_denorm[1:2] = composite[1:2].float() * float(std[1]) + float(mean[1])
                    composite_denorm[2:3] = composite[2:3].float() * float(std[2]) + float(mean[2])
                    all_composites.append(composite_denorm.clamp(0.0, 1.0))
                    if want_drift and final_drift is not None:
                        all_drifts.append(final_drift.detach().cpu())
                    else:
                        all_drifts.append(None)
                    if want_joint_uq and uq is not None:
                        all_joint_uq.append({"fixed": fixed.detach().cpu(), "uq": uq.detach().cpu()})

                # OPTIONAL: Save first aligned image to check quality
                if batch_idx == 0:
                    # Create visualization: Fixed | Original Moving | Aligned Moving
                    debug_grid = torch.cat([fixed, moving, aligned_moving], dim=3)
                    save_image(debug_grid, "../debug_alignment_check.png")
                    logger.info("Saved debug_alignment_check.png")

            # --- INFERENCE ---
            cls_pred, reg_pred, centerness_pred = model(images)

            # Store raw data for threshold search
            # We move tensors to CPU to save GPU memory during the grid search
            all_raw_predictions.append(
                {
                    "cls": cls_pred.cpu(),
                    "reg": reg_pred.cpu(),
                    "center": centerness_pred.cpu(),
                    "shape": [images.shape[0], images.shape[1], 1024, 1024],
                }
            )

            # Process Ground Truths once
            batch_gt = []
            for target in targets:
                gt_boxes = target.bbox * torch.tensor([imgsz, imgsz, imgsz, imgsz], device=target.bbox.device)
                gt_labels = target.get_field("labels")
                batch_gt.append((gt_boxes.cpu(), gt_labels.cpu()))
            all_ground_truths.append(batch_gt)

    # --- PHASE 2: THRESHOLD SEARCH (Fast) ---
    logger.info("Starting threshold grid search (Phase 2)...")

    score_thresholds = np.linspace(0.01, 0.9, num=90)
    iou_thresholds = [0.1, 0.15, 0.2, 0.25, 0.3]

    best_f1 = 0
    best_thresholds = (0.05, 0.3)
    best_metrics = None

    for score_threshold, iou_threshold in itertools.product(score_thresholds, iou_thresholds):
        current_detections = []
        current_gt_boxes = []
        current_gt_labels = []

        # Re-construct lists for compute_metrics without re-running model
        for i, pred_data in enumerate(all_raw_predictions):
            # Decode boxes
            detections = apply_nms(
                pred_data["shape"],
                pred_data["cls"],
                pred_data["reg"],
                pred_data["center"],
                1024 / output_size,
                score_threshold,
                iou_threshold,
            )
            current_detections.extend(detections)

            # Add GT
            gt_batch = all_ground_truths[i]
            for gt_boxes, gt_labels in gt_batch:
                current_gt_boxes.append(gt_boxes)
                current_gt_labels.append(gt_labels)

        # Compute Metrics
        metrics = _compute_eval_metrics(current_detections, current_gt_labels, current_gt_boxes, imgsz)
        f1_score = metrics["Overall"]["F1"]

        if best_metrics is None or f1_score > best_f1:
            best_f1 = f1_score
            best_thresholds = (score_threshold, iou_threshold)
            best_metrics = metrics
            logger.info(
                f"New Best F1: {best_f1:.4f} (Score={score_threshold:.2f}, IoU={iou_threshold:.2f})"
            )

    # Log results
    logger.info(
        f"Best F1 Score: {best_f1:.4f} at Score Threshold={best_thresholds[0]}, IoU Threshold={best_thresholds[1]}"
    )

    # Save per-image visualization (e.g. skip_alignment baseline: fixed + moving, pred/GT boxes)
    if do_vis and all_composites:
        stride = 1024 // output_size
        score_th, iou_th = best_thresholds
        for idx in range(len(all_composites)):
            pred_data = all_raw_predictions[idx]
            detections = apply_nms(
                pred_data["shape"],
                pred_data["cls"],
                pred_data["reg"],
                pred_data["center"],
                stride,
                score_th,
                iou_th,
            )
            pred_list = detections[0] if detections else []
            pred_boxes = (
                torch.tensor([d.bbox for d in pred_list], dtype=torch.float32)
                if pred_list
                else torch.zeros(0, 4)
            )
            gt_boxes = all_ground_truths[idx][0][0]
            name = Path(test_dataset.image_files[idx]).stem
            _save_boxes_vis(
                all_composites[idx],
                pred_boxes,
                gt_boxes,
                os.path.join(save_vis_dir, f"{name}.png"),
            )
            if save_warp_grid and idx < len(all_drifts) and all_drifts[idx] is not None:
                drift_t = all_drifts[idx]
                drift_np = drift_t[0].numpy().astype(np.float32)
                bg = all_composites[idx][2].detach().cpu().numpy()
                if bg.ndim == 3:
                    bg = np.squeeze(bg, axis=0)
                _save_warp_grid_png(
                    drift_np,
                    bg,
                    os.path.join(save_vis_dir, f"{name}_warp_grid.png"),
                )
            if save_joint_uq and idx < len(all_joint_uq):
                juq = all_joint_uq[idx]
                _save_joint_uq_vis(
                    juq["fixed"],
                    juq["uq"],
                    os.path.join(save_vis_dir, f"{name}_joint_uq.png"),
                )
        logger.info("Saved %d visualizations -> %s", len(all_composites), save_vis_dir)
        if save_warp_grid and do_vis and all_composites:
            n_grid = sum(1 for d in all_drifts if d is not None)
            logger.info(
                "Saved %d warp_grid images (*_warp_grid.png) -> %s", n_grid, save_vis_dir
            )
        if save_joint_uq and all_joint_uq:
            logger.info(
                "Saved %d joint_uq images (*_joint_uq.png) -> %s",
                len(all_joint_uq),
                save_vis_dir,
            )

    if best_metrics:
        logger.info(f"🔹 Best Overall Metrics (Score={best_thresholds[0]}, IoU={best_thresholds[1]}):")
        logger.info(
            f"  Total Ground Truths: {best_metrics['Overall']['Total Ground Truth']}, "
            f"TP: {best_metrics['Overall']['TP']}, FP: {best_metrics['Overall']['FP']}, "
            f"Precision: {best_metrics['Overall']['Precision']:.4f}, Recall: {best_metrics['Overall']['Recall']:.4f}, "
            f"mAP: {best_metrics['Overall']['mAP']:.4f}, F1: {best_metrics['Overall']['F1']:.4f}"
        )

        logger.info(f"🔹 Best Small Cavity Metrics:")
        logger.info(
            f"  Total Small Ground Truths: {best_metrics['Small']['Total Ground Truth']}, "
            f"TP: {best_metrics['Small']['TP']}, FP: {best_metrics['Small']['FP']}, "
            f"Precision: {best_metrics['Small']['Precision']:.4f}, Recall: {best_metrics['Small']['Recall']:.4f}, "
            f"mAP: {best_metrics['Small']['mAP']:.4f}, F1: {best_metrics['Small']['F1']:.4f}"
        )

        logger.info(f"🔹 Best Medium Cavity Metrics:")
        logger.info(
            f"  Total Medium Ground Truths: {best_metrics['Medium']['Total Ground Truth']}, "
            f"TP: {best_metrics['Medium']['TP']}, FP: {best_metrics['Medium']['FP']}, "
            f"Precision: {best_metrics['Medium']['Precision']:.4f}, Recall: {best_metrics['Medium']['Recall']:.4f}, "
            f"mAP: {best_metrics['Medium']['mAP']:.4f}, F1: {best_metrics['Medium']['F1']:.4f}"
        )

        logger.info(f"🔹 Best Large Cavity Metrics:")
        logger.info(
            f"  Total Large Ground Truths: {best_metrics['Large']['Total Ground Truth']}, "
            f"TP: {best_metrics['Large']['TP']}, FP: {best_metrics['Large']['FP']}, "
            f"Precision: {best_metrics['Large']['Precision']:.4f}, Recall: {best_metrics['Large']['Recall']:.4f}, "
            f"mAP: {best_metrics['Large']['mAP']:.4f}, F1: {best_metrics['Large']['F1']:.4f}"
        )

    if save_metrics:
        if not drift_magnitudes:
            raise ValueError("No images evaluated; cannot export completed metrics")
        mean_drift = float(np.mean(drift_magnitudes))
        metrics_path = save_eval_metrics(
            save_vis_dir, args, best_metrics, best_thresholds, mean_drift, test_dataset.image_files
        )
        logger.info("Mean |drift| (normalized sampling coordinates): %.6f", mean_drift)
        logger.info("Saved full-precision metrics to %s", metrics_path)

    if return_metrics:
        return (best_f1, best_metrics, best_thresholds)


if __name__ == "__main__":
    _USAGE = (
        "Usage examples (run from src/):\n"
        "  Baseline (no alignment):\n"
        "    python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --skip_alignment\n"
        "  LNCC:\n"
        "    python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --alignment_method lncc\n"
        "  Prediction consistency:\n"
        "    python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --alignment_method prediction_consistency \\\n"
        "      --alignment_model_under <UNDER_PTH> --alignment_model_over <OVER_PTH>\n"
        "  VoxelMorph:\n"
        "    python eval.py --test_dir <TEST_DIR> --model_path <DETECT_PTH> --alignment_method voxelmorph --voxelmorph_model_path <VOXELMORPH_PTH>\n"
        "  Vis + deformation grid (needs alignment; use with --save_vis_dir):\n"
        "    python eval.py ... --save_vis_dir ../vis/run1 --save_warp_grid\n"
        "  Vis + joint uncertainty (prediction_consistency + SAHI only):\n"
        "    python eval.py ... --save_vis_dir ../vis/run1 --save_joint_uq --alignment_use_sahi\n"
    )
    parser = argparse.ArgumentParser(
        description="Evaluate INRObjectDetection Model",
        epilog=_USAGE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--test_dir", type=str, required=True, help="Path to test dataset")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model checkpoint")
    parser.add_argument("--imgsz", type=int, default=1024, help="Input image size")
    parser.add_argument("--output_size", type=int, default=256, help="Output feature map size")

    parser.add_argument("--skip_alignment", action="store_true", help="Skip TTA alignment (Baseline mode)")
    parser.add_argument(
        "--alignment_method",
        type=str,
        default="lncc",
        choices=[
            "lncc",
            "prediction_consistency",
            "prediction_consistency_idir_step4",
            "voxelmorph",
            "idir",
            "new_lncc_idir_style",
        ],
        help="lncc; prediction_consistency; voxelmorph = baselines.py",
    )
    parser.add_argument("--alignment_steps", type=int, default=200, help="Steps for prediction_consistency alignment")
    parser.add_argument("--alignment_lr", type=float, default=1e-4, help="Learning rate for SIREN warp in prediction_consistency")
    parser.add_argument("--alignment_beta", type=float, default=1.0, help="UQ trust: weight = exp(-beta * entropy)")
    parser.add_argument(
        "--alignment_tau",
        type=float,
        default=0.02,
        help="Only pixels with p_U > tau drive consistency; raise (e.g. 0.05–0.1) to focus on object regions and reduce background",
    )
    parser.add_argument("--alignment_lambda_img_start", type=float, default=1.0, help="Coarse: LNCC weight at step 0 (img dominates early)")
    parser.add_argument("--alignment_lambda_img_end", type=float, default=0.1, help="LNCC weight at last step")
    parser.add_argument("--alignment_lambda_pred_start", type=float, default=0.1, help="Fine: pred consistency weight at step 0")
    parser.add_argument("--alignment_lambda_pred_end", type=float, default=1.0, help="Pred consistency weight at last step")
    parser.add_argument(
        "--alignment_reg_weight",
        type=float,
        default=0.1,
        help="lncc / prediction_consistency only: final smoothness weight (lambda_smooth); ramps from alignment_smooth_start",
    )
    parser.add_argument(
        "--alignment_smooth_start",
        type=float,
        default=0.02,
        help="lncc / prediction_consistency only: smooth weight at step 0; ramps to alignment_reg_weight",
    )
    parser.add_argument(
        "--alignment_fold_weight",
        type=float,
        default=200.0,
        help="lncc / prediction_consistency only: fold barrier loss weight (lambda_fold)",
    )
    parser.add_argument("--alignment_use_sahi", action="store_true", help="Use SAHI overlap variance for trust map (with entropy); off = original entropy-only trust")
    parser.add_argument("--alignment_patch_size", type=int, default=512, help="SAHI patch size (when alignment_use_sahi); patches resized to imgsz for model")
    parser.add_argument("--alignment_overlap_ratio", type=float, default=0.25, help="SAHI overlap ratio in (0,1) (when alignment_use_sahi)")
    parser.add_argument("--alignment_beta_v", type=float, default=10.0, help="Weight for variance in trust: exp(-beta*H - beta_v*U_var) when alignment_use_sahi")
    parser.add_argument(
        "--alignment_model_under",
        type=str,
        default=None,
        help="Underfocus single-view checkpoint (grayscale→RGB [under,under,under]); required for prediction_consistency",
    )
    parser.add_argument(
        "--alignment_model_over",
        type=str,
        default=None,
        help="Overfocus single-view checkpoint (grayscale→RGB [over,over,over]); required for prediction_consistency",
    )
    parser.add_argument(
        "--voxelmorph_model_path",
        type=str,
        default=None,
        help="Path to VoxelMorph checkpoint (when --alignment_method voxelmorph)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (e.g. best_run_seed from search_alignment_params)")
    # IDIR-like stage hyperparams (used by alignment_method=new_lncc_idir_style)
    parser.add_argument("--idir_bending", type=float, default=10.0)
    parser.add_argument("--idir_coord_batch", type=int, default=10000)
    parser.add_argument("--save_vis_dir", type=str, default=None, help="If set, save per-image vis (composite + GT/pred boxes). With --skip_alignment = baseline no-alignment vis.")
    parser.add_argument("--save_metrics", action="store_true",
                        help="With --save_vis_dir, save full-precision metrics.json and mean drift for repeat summaries.")
    parser.add_argument(
        "--save_warp_grid",
        action="store_true",
        help="With --save_vis_dir and alignment: also save {stem}_warp_grid.png (aligned gray + warp mesh). Ignored if --skip_alignment.",
    )
    parser.add_argument(
        "--save_joint_uq",
        action="store_true",
        help="With --save_vis_dir and prediction_consistency+SAHI: save {stem}_joint_uq.png (U_joint = beta*H_U + beta_v*U_var).",
    )

    args = parser.parse_args()
    if getattr(args, "save_warp_grid", False) and not args.save_vis_dir:
        raise SystemExit("--save_warp_grid requires --save_vis_dir")
    if getattr(args, "save_joint_uq", False) and not args.save_vis_dir:
        raise SystemExit("--save_joint_uq requires --save_vis_dir")
    if getattr(args, "save_joint_uq", False) and args.skip_alignment:
        raise SystemExit("--save_joint_uq cannot be used with --skip_alignment")
    if getattr(args, "save_joint_uq", False) and getattr(args, "alignment_method", "lncc") not in PRED_CONSISTENCY_LIKE_METHODS:
        raise SystemExit(
            "--save_joint_uq only supports alignment_method in "
            f"{sorted(PRED_CONSISTENCY_LIKE_METHODS)}"
        )
    if getattr(args, "save_joint_uq", False) and not getattr(args, "alignment_use_sahi", False):
        raise SystemExit("--save_joint_uq requires --alignment_use_sahi (joint needs U_var)")

    if args.save_metrics:
        if not args.save_vis_dir:
            raise SystemExit("--save_metrics requires --save_vis_dir")
        os.makedirs(args.save_vis_dir, exist_ok=True)
        # Invalidate old completed results before model/dataset loading can fail.
        (Path(args.save_vis_dir) / "metrics.json").write_text('{"schema_version": 1, "completed": false}\n')

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)

    test_tag = Path(args.test_dir).name
    model_tag = Path(args.model_path).stem
    log_name = f"eval_{test_tag}_{model_tag}_{args.imgsz}.log"

    # Setup logger
    log_dir = "../logs"
    logger = setup_logger(log_dir, log_filename=log_name)
    logger.info("Logger initialised ➜ %s/%s", log_dir, log_name)
    if args.seed is not None:
        logger.info("Reproducibility: seed=%d", args.seed)

    # Load model (dual-view, for final detection)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = INRObjectDetection(args.output_size, args.imgsz).to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Loaded model checkpoint from {args.model_path}")

    # Load under/over single-view models for prediction_consistency (required when using that method)
    alignment_model_under = None
    alignment_model_over = None
    if getattr(args, "alignment_method", "lncc") in PRED_CONSISTENCY_LIKE_METHODS:
        under_path = getattr(args, "alignment_model_under", None)
        over_path = getattr(args, "alignment_model_over", None)
        if not under_path or not over_path:
            raise SystemExit(
                f"{args.alignment_method} requires both --alignment_model_under and --alignment_model_over"
            )
        alignment_model_under = INRObjectDetection(args.output_size, args.imgsz).to(device)
        alignment_model_over = INRObjectDetection(args.output_size, args.imgsz).to(device)
        alignment_model_under.load_state_dict(torch.load(under_path, map_location=device)["model_state_dict"])
        alignment_model_over.load_state_dict(torch.load(over_path, map_location=device)["model_state_dict"])
        logger.info(f"Loaded underfocus model from {args.alignment_model_under}")
        logger.info(f"Loaded overfocus model from {args.alignment_model_over}")

    # Define dataset paths
    test_image_dir = os.path.join(args.test_dir, "images")
    test_label_dir = os.path.join(args.test_dir, "labels")

    train_image_dir = Path(test_image_dir).parent.parent / 'train' / 'images'
    train_label_dir = Path(test_label_dir).parent.parent / 'train' / 'labels'

    mean, std = compute_mean_std(train_image_dir)

    transform = Compose([Resize(args.imgsz), ToTensor(), Normalize(mean=[0, mean[1], mean[2]], std=[1, std[1], std[2]])])

    # Load dataset
    test_dataset = CavityDataset(test_image_dir, test_label_dir, transform=transform, output_size=args.output_size)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=custom_collate)

    # Run evaluation
    evaluate_model(
        model,
        test_dataloader,
        device,
        args.imgsz,
        args.output_size,
        args,
        alignment_model_under=alignment_model_under,
        alignment_model_over=alignment_model_over,
        save_vis_dir=getattr(args, "save_vis_dir", None),
        mean=mean,
        std=std,
        test_dataset=test_dataset,
        save_warp_grid=getattr(args, "save_warp_grid", False),
        save_joint_uq=getattr(args, "save_joint_uq", False),
        save_metrics=getattr(args, "save_metrics", False),
    )

#python eval.py --test_dir ../data/composite/test --model_path ../logs/best_model_ver1.pth --imgsz 1024 --output_size 256
#python eval.py --test_dir ../data/small_cavity/test --model_path ../logs/best_model_256_small.pth --imgsz 256 --output_size 256
