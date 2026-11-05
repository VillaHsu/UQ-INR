"""
Focal Plane Change (defocus) evaluation: run detection + alignment on focal dataset,
save entropy/deformation visualizations, and report metrics + mean |drift|.
Ablation-style script; does not modify eval.py or search_alignment_params*.py.

Usage (run from src/):
  # Baseline (no alignment)
  python eval_focal.py --test_dir ../data/focal/composite_misaligned/test --model_path ../best_model_sim_1024_swin_256.pth --output_dir ../output/eval_focal_baseline --skip_alignment [--save_n_samples 5]

  # LNCC alignment
  python eval_focal.py --test_dir ../data/focal/composite_misaligned/test --model_path ../best_model_sim_1024_swin_256.pth --output_dir ../output/eval_focal_lncc --alignment_method lncc [--save_n_samples 5]

  # Prediction consistency (+ SAHI, same as spec/best_run_spec_small_sahi.json)
  python eval_focal.py --test_dir ../data/focal/composite_misaligned/test --model_path ../best_model_sim_1024_swin_256.pth --output_dir ../output/eval_focal_consistency --alignment_method prediction_consistency --alignment_model_under ../best_model_under_1024_swin_256.pth --alignment_model_over ../best_model_over_1024_swin_256.pth --alignment_use_sahi [--seed 5235] [--save_n_samples 5]

  # new_lncc_idir_style (GNCC+bending, IDIR Siren); align steps/lr like eval.py defaults
  python eval_focal.py ... --alignment_method new_lncc_idir_style [--alignment_steps 2500 --alignment_lr 1e-5 --idir_bending 10]

  # prediction_consistency_idir_step4 (+ optional SAHI): needs under/over
  python eval_focal.py ... --alignment_method prediction_consistency_idir_step4 \
    --alignment_model_under <UNDER_PTH> --alignment_model_over <OVER_PTH> [--alignment_use_sahi]

Outputs in --output_dir: entropy_under_*, entropy_over_aligned_*, deformation_mag_*, alignment_*, detection_* (.png), and log with Mean |drift| + F1/P/R/mAP.
"""
import os
import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, ToTensor, Normalize, Resize
from model import INRObjectDetection
from dataset import CavityDataset
from utils import apply_nms, compute_mean_std
from log import setup_logger
from metrics import compute_metrics, PascalVOCMetrics
import itertools
from pathlib import Path
import torch.nn.functional as F
from registration import (
    optimize_alignment,
    optimize_alignment_prediction_consistency,
    optimize_alignment_new_lncc_idir_style,
    optimize_alignment_prediction_consistency_idir_step4,
)
from idir_baseline import optimize_alignment_idir
from real_world_results import save_focal_metrics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = None

def custom_collate(batch):
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets


def _compute_focal_metrics(detections, class_labels, box_labels, imgsz):
    """Adapt the legacy empty result locally, keeping metrics.py unchanged."""
    result = compute_metrics(detections, class_labels, box_labels, imgsz)
    if not isinstance(result, PascalVOCMetrics):
        return result

    # Match eval.py's handling and voc_eval's GT size boundaries. Nonempty
    # prediction results pass through above without changing their scores.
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


def _save_entropy_sidebyside(fixed_1ch, H_map, path, title_right="Entropy (H)"):
    """fixed_1ch [1,1,H,W], H_map [1,h,w,1] -> side-by-side figure."""
    fixed_np = fixed_1ch[0, 0].cpu().numpy()
    # H_map may be [1,H,W,1]; grid_sample coords use last dim as x,y so model output is often [B,h,w,1]
    H_t = H_map.permute(0, 3, 1, 2)  # -> [1,1,h,w]
    if H_t.shape[2] != fixed_np.shape[0] or H_t.shape[3] != fixed_np.shape[1]:
        H_t = F.interpolate(H_t, size=(fixed_np.shape[0], fixed_np.shape[1]), mode="bilinear", align_corners=False)
    H_np = H_t[0, 0].cpu().numpy()
    H_np = np.clip(H_np, 0, None)
    if H_np.max() > H_np.min():
        H_np = (H_np - H_np.min()) / (H_np.max() - H_np.min())
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(fixed_np, cmap="gray")
    axes[0].set_title("Fixed (Under)")
    axes[0].axis("off")
    im = axes[1].imshow(H_np, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title(title_right)
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1])
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _save_deformation_mag(drift, path, vmax=None):
    """drift [1,H,W,2] -> magnitude heatmap. If vmax is set, use vmin=0 for comparable scale across runs."""
    d = drift[0].cpu().numpy()
    mag = np.sqrt(d[:, :, 0] ** 2 + d[:, :, 1] ** 2)
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    vmin = 0.0
    if vmax is not None:
        im = ax.imshow(mag, cmap="magma", vmin=vmin, vmax=vmax)
    else:
        im = ax.imshow(mag, cmap="magma")
    ax.set_title("|drift|")
    ax.axis("off")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _save_deformation_quiver(drift, fixed_1ch, path, stride=32):
    """drift [1,H,W,2], fixed_1ch [1,1,H,W]; subsampled quiver on fixed."""
    H, W = drift.shape[1], drift.shape[2]
    fixed_np = fixed_1ch[0, 0].cpu().numpy()
    dx = drift[0, :, :, 0].cpu().numpy()
    dy = drift[0, :, :, 1].cpu().numpy()
    y_idx = np.arange(0, H, stride)
    x_idx = np.arange(0, W, stride)
    yy, xx = np.meshgrid(y_idx, x_idx, indexing="ij")
    u = dx[y_idx[:, None], x_idx[None, :]]
    v = dy[y_idx[:, None], x_idx[None, :]]
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.imshow(fixed_np, cmap="gray")
    ax.quiver(x_idx, y_idx, u.T, v.T, color="red", scale=1e-4 if np.abs(u).max() < 1e-2 else None)
    ax.set_title("Deformation (quiver)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _save_alignment_three(fixed, moving, aligned, path):
    """Three panels: Fixed | Moving | Aligned moving."""
    f = fixed[0, 0].cpu().numpy()
    m = moving[0, 0].cpu().numpy()
    a = aligned[0, 0].cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, t in zip(axes, [f, m, a], ["Fixed", "Moving", "Aligned"]):
        ax.imshow(img, cmap="gray")
        ax.set_title(t)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _save_detection(image_tensor, detections_list, gt_boxes, path):
    """image_tensor [C,H,W], detections_list list of Detection, gt_boxes [N,4]. Save composite with red=pred, green=GT."""
    img = image_tensor.permute(1, 2, 0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    fig, ax = plt.subplots(1, figsize=(8, 8))
    ax.imshow(img)
    for box in gt_boxes:
        x_min, y_min, x_max, y_max = box.cpu().numpy()
        ax.add_patch(plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, linewidth=1.5, edgecolor="g", facecolor="none"))
    for det in detections_list:
        x_min, y_min, x_max, y_max = det.bbox
        ax.add_patch(plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, linewidth=1.5, edgecolor="r", facecolor="none"))
    ax.plot([], [], color="g", label="GT")
    ax.plot([], [], color="r", label="Det")
    ax.legend()
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def run_eval_focal(
    model,
    test_dataloader,
    test_dataset,
    device,
    imgsz,
    output_size,
    args,
    output_dir,
    alignment_model_under=None,
    alignment_model_over=None,
):
    model.eval()
    logger.info("Focal eval: inference + alignment (with optional viz)")
    if args.skip_alignment:
        logger.info("⚠️  SKIPPING Alignment (Baseline)")

    all_raw_predictions = []
    all_ground_truths = []
    saved_for_detection_viz = []  # (batch_idx, stem, image_tensor, gt_boxes)
    save_n = getattr(args, "save_n_samples", None)
    save_quiver = getattr(args, "save_quiver", False)
    method = getattr(args, "alignment_method", "lncc")
    drift_magnitudes = []

    for batch_idx, (images, targets) in enumerate(test_dataloader):
        images = images.to(device)
        fixed = images[:, 1:2, :, :].clone()
        moving = images[:, 2:3, :, :].clone()
        B, C, H, W = fixed.shape

        aligned_moving = None
        final_drift = None
        H_U, H_O = None, None

        if args.skip_alignment:
            aligned_moving = moving
            final_drift = torch.zeros(1, H, W, 2, device=device)
        else:
            if method == "prediction_consistency":
                out = optimize_alignment_prediction_consistency(
                    fixed,
                    moving,
                    alignment_model_under,
                    alignment_model_over,
                    steps=getattr(args, "alignment_steps", 150),
                    lr=getattr(args, "alignment_lr", 1e-4),
                    beta=getattr(args, "alignment_beta", 1.0),
                    tau=getattr(args, "alignment_tau", 0.02),
                    lambda_img_start=getattr(args, "alignment_lambda_img_start", 1.0),
                    lambda_img_end=getattr(args, "alignment_lambda_img_end", 0.1),
                    lambda_pred_start=getattr(args, "alignment_lambda_pred_start", 0.1),
                    lambda_pred_end=getattr(args, "alignment_lambda_pred_end", 1.0),
                    lambda_smooth=getattr(args, "alignment_reg_weight", 0.1),
                    lambda_smooth_start=getattr(args, "alignment_smooth_start", 0.02),
                    lambda_fold=getattr(args, "alignment_fold_weight", 100.0),
                    use_sahi=getattr(args, "alignment_use_sahi", False),
                    patch_size=getattr(args, "alignment_patch_size", 640),
                    overlap_ratio=getattr(args, "alignment_overlap_ratio", 0.25),
                    beta_v=getattr(args, "alignment_beta_v", 10.0),
                    return_drift=True,
                    return_entropy=True,
                )
                aligned_moving, final_drift, H_U, H_O = out
            elif method == "prediction_consistency_idir_step4":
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
                    patch_size=getattr(args, "alignment_patch_size", 640),
                    overlap_ratio=getattr(args, "alignment_overlap_ratio", 0.25),
                    beta_v=getattr(args, "alignment_beta_v", 10.0),
                    return_drift=True,
                    return_entropy=True,
                    alpha_bending=getattr(args, "idir_bending", 10.0),
                    coord_batch_size=getattr(args, "idir_coord_batch", 10000),
                    omega=32.0,
                    seed=getattr(args, "seed", None),
                )
                aligned_moving, final_drift, H_U, H_O = out
            elif method == "new_lncc_idir_style":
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
                H_U, H_O = None, None
            elif method == "lncc":
                aligned_moving, final_drift = optimize_alignment(
                    fixed,
                    moving,
                    steps=getattr(args, "alignment_steps", 500),
                    lr=getattr(args, "alignment_lr", 1e-4),
                    lambda_smooth=getattr(args, "alignment_reg_weight", 0.1),
                    lambda_smooth_start=getattr(args, "alignment_smooth_start", 0.02),
                    lambda_fold=getattr(args, "alignment_fold_weight", 100.0),
                    return_drift=True,
                )
            elif method == "idir":
                aligned_moving, final_drift = optimize_alignment_idir(
                    fixed,
                    moving,
                    steps=getattr(args, "alignment_steps", 2500),
                    lr=getattr(args, "alignment_lr", 1e-5),
                    alpha_bending=getattr(args, "idir_bending", 10.0),
                    return_drift=True,
                )
            elif method == "voxelmorph":
                from baselines import align_voxelmorph
                aligned_moving, final_drift = align_voxelmorph(
                    fixed,
                    moving,
                    model_path=getattr(args, "voxelmorph_model_path", None),
                )
            else:
                raise ValueError(f"Unknown alignment_method: {method}")

        images[:, 2:3, :, :] = aligned_moving
        mag = (final_drift ** 2).sum(dim=-1).sqrt().mean().item()
        if not np.isfinite(mag):
            logger.warning("Sample %d (%s): |drift| is nan/inf (alignment may have diverged)", batch_idx, test_dataset.image_files[batch_idx] if batch_idx < len(test_dataset.image_files) else "?")
        drift_magnitudes.append(mag)

        do_save = save_n is None or batch_idx < save_n
        if do_save and batch_idx < len(test_dataset.image_files):
            stem = Path(test_dataset.image_files[batch_idx]).stem
            if H_U is not None:
                _save_entropy_sidebyside(
                    fixed, H_U, os.path.join(output_dir, f"entropy_under_{stem}.png"), "H_U"
                )
            if H_O is not None:
                _save_entropy_sidebyside(
                    fixed, H_O, os.path.join(output_dir, f"entropy_over_aligned_{stem}.png"), "H_O (aligned)"
                )
            _save_deformation_mag(
                final_drift,
                os.path.join(output_dir, f"deformation_mag_{stem}.png"),
                vmax=getattr(args, "deform_vmax", None),
            )
            _save_alignment_three(fixed, moving, aligned_moving, os.path.join(output_dir, f"alignment_{stem}.png"))
            if save_quiver:
                _save_deformation_quiver(final_drift, fixed, os.path.join(output_dir, f"deformation_quiver_{stem}.png"))
            gt_boxes_batch = (targets[0].bbox * torch.tensor([imgsz, imgsz, imgsz, imgsz], device=targets[0].bbox.device)).cpu()
            saved_for_detection_viz.append((batch_idx, stem, images[0].clone().cpu(), gt_boxes_batch))

        with torch.no_grad():
            cls_pred, reg_pred, centerness_pred = model(images)
        all_raw_predictions.append({
            "cls": cls_pred.cpu(),
            "reg": reg_pred.cpu(),
            "center": centerness_pred.cpu(),
            "shape": [images.shape[0], images.shape[1], 1024, 1024],
        })
        batch_gt = []
        for target in targets:
            gt_boxes = target.bbox * torch.tensor([imgsz, imgsz, imgsz, imgsz], device=target.bbox.device)
            gt_labels = target.get_field("labels")
            batch_gt.append((gt_boxes.cpu(), gt_labels.cpu()))
        all_ground_truths.append(batch_gt)

    mean_drift = np.nanmean(drift_magnitudes)
    n_nan = sum(1 for m in drift_magnitudes if not np.isfinite(m))
    if n_nan > 0:
        logger.warning("Mean |drift| excludes %d nan/inf sample(s): %.6f", n_nan, mean_drift)
    logger.info("Mean |drift| (stability): %.6f", mean_drift)

    # Threshold search (same as eval.py)
    score_thresholds = np.linspace(0.01, 0.9, num=90)
    iou_thresholds = [0.1, 0.15, 0.2, 0.25, 0.3]
    best_f1 = 0
    best_thresholds = (0.05, 0.3)
    best_metrics = None
    for score_threshold, iou_threshold in itertools.product(score_thresholds, iou_thresholds):
        current_detections = []
        current_gt_boxes = []
        current_gt_labels = []
        for i, pred_data in enumerate(all_raw_predictions):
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
            gt_batch = all_ground_truths[i]
            for gt_boxes, gt_labels in gt_batch:
                current_gt_boxes.append(gt_boxes)
                current_gt_labels.append(gt_labels)
        metrics = _compute_focal_metrics(current_detections, current_gt_labels, current_gt_boxes, imgsz)
        f1_score = metrics["Overall"]["F1"]
        if best_metrics is None or f1_score > best_f1:
            best_f1 = f1_score
            best_thresholds = (score_threshold, iou_threshold)
            best_metrics = metrics
            logger.info("New Best F1: %.4f (Score=%.2f, IoU=%.2f)", best_f1, score_threshold, iou_threshold)

    logger.info("Best F1: %.4f at Score=%.2f, IoU=%.2f", best_f1, best_thresholds[0], best_thresholds[1])
    if best_metrics:
        logger.info(
            "Overall: TP=%d FP=%d P=%.4f R=%.4f mAP=%.4f F1=%.4f",
            best_metrics["Overall"]["TP"],
            best_metrics["Overall"]["FP"],
            best_metrics["Overall"]["Precision"],
            best_metrics["Overall"]["Recall"],
            best_metrics["Overall"]["mAP"],
            best_metrics["Overall"]["F1"],
        )

    # Save detection visualizations (aligned image + pred boxes + GT) for saved samples
    score_th, iou_th = best_thresholds
    for batch_idx, stem, img_tensor, gt_boxes in saved_for_detection_viz:
        pred_data = all_raw_predictions[batch_idx]
        detections = apply_nms(
            pred_data["shape"], pred_data["cls"], pred_data["reg"], pred_data["center"],
            1024 / output_size, score_th, iou_th,
        )
        _save_detection(img_tensor, detections[0], gt_boxes, os.path.join(output_dir, f"detection_{stem}.png"))

    metrics_path = save_focal_metrics(
        output_dir, args, best_metrics, best_thresholds, mean_drift, test_dataset.image_files
    )
    logger.info("Saved full-precision metrics to %s", metrics_path)
    return best_f1, best_metrics, mean_drift


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Focal (defocus) eval: metrics + entropy/deformation viz")
    parser.add_argument("--test_dir", type=str, required=True,
                        help="Path to test set (e.g. ../data/focal/composite_misaligned/test)")
    parser.add_argument("--model_path", type=str, required=True, help="Dual-view detection checkpoint")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--output_size", type=int, default=256)
    parser.add_argument("--output_dir", type=str, default="../logs/eval_focal", help="Where to save viz")
    parser.add_argument("--deform_vmax", type=float, default=0.05,
                        help="Fixed vmax for |drift| heatmap (vmin=0) so LNCC vs consistency use same color scale; e.g. 0.05")
    parser.add_argument("--save_n_samples", type=int, default=None,
                        help="Save viz for first N samples only (default: all)")
    parser.add_argument("--save_quiver", action="store_true", help="Save deformation quiver plots")
    parser.add_argument("--skip_alignment", action="store_true", help="Baseline: no alignment")
    parser.add_argument(
        "--alignment_method",
        type=str,
        default="lncc",
        choices=[
            "lncc",
            "prediction_consistency",
            "prediction_consistency_idir_step4",
            "new_lncc_idir_style",
            "voxelmorph",
            "idir",
        ],
    )
    parser.add_argument("--alignment_steps", type=int, default=200)
    parser.add_argument("--alignment_lr", type=float, default=1e-4)
    parser.add_argument("--alignment_beta", type=float, default=1.0)
    parser.add_argument("--alignment_tau", type=float, default=0.02)
    parser.add_argument("--alignment_lambda_img_start", type=float, default=1.0)
    parser.add_argument("--alignment_lambda_img_end", type=float, default=0.1)
    parser.add_argument("--alignment_lambda_pred_start", type=float, default=0.1)
    parser.add_argument("--alignment_lambda_pred_end", type=float, default=1.0)
    parser.add_argument("--alignment_reg_weight", type=float, default=0.1)
    parser.add_argument("--alignment_smooth_start", type=float, default=0.02)
    parser.add_argument("--alignment_fold_weight", type=float, default=200.0)
    parser.add_argument("--alignment_use_sahi", action="store_true")
    parser.add_argument("--alignment_patch_size", type=int, default=640)
    parser.add_argument("--alignment_overlap_ratio", type=float, default=0.25)
    parser.add_argument("--alignment_beta_v", type=float, default=10.0)
    parser.add_argument("--idir_bending", type=float, default=10.0)
    parser.add_argument("--idir_coord_batch", type=int, default=10000)
    parser.add_argument("--alignment_model_under", type=str, default=None)
    parser.add_argument("--alignment_model_over", type=str, default=None)
    parser.add_argument("--voxelmorph_model_path", type=str, default=None,
                        help="Path to VoxelMorph checkpoint (when --alignment_method voxelmorph)")
    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    log_dir = Path(args.output_dir) if os.path.isabs(args.output_dir) else Path("../logs")
    os.makedirs(args.output_dir, exist_ok=True)
    # A failed rerun must not leave an old completed record available for averaging.
    (Path(args.output_dir) / "metrics.json").write_text('{"schema_version": 1, "completed": false}\n')
    test_tag = Path(args.test_dir).name
    model_tag = Path(args.model_path).stem
    log_name = f"eval_focal_{test_tag}_{model_tag}_{args.imgsz}.log"
    logger = setup_logger(str(log_dir), log_filename=log_name)
    logger.info("Focal eval ➜ %s | log %s/%s", args.test_dir, log_dir, log_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = INRObjectDetection(args.output_size, args.imgsz).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device)["model_state_dict"])
    logger.info("Loaded %s", args.model_path)

    alignment_model_under = None
    alignment_model_over = None
    if args.alignment_method in ("prediction_consistency", "prediction_consistency_idir_step4"):
        if not args.alignment_model_under or not args.alignment_model_over:
            raise SystemExit(
                f"{args.alignment_method} requires --alignment_model_under and --alignment_model_over"
            )
        alignment_model_under = INRObjectDetection(args.output_size, args.imgsz).to(device)
        alignment_model_over = INRObjectDetection(args.output_size, args.imgsz).to(device)
        alignment_model_under.load_state_dict(torch.load(args.alignment_model_under, map_location=device)["model_state_dict"])
        alignment_model_over.load_state_dict(torch.load(args.alignment_model_over, map_location=device)["model_state_dict"])
        logger.info("Loaded under/over for %s", args.alignment_method)

    test_image_dir = os.path.join(args.test_dir, "images")
    test_label_dir = os.path.join(args.test_dir, "labels")
    train_image_dir = str(Path(test_image_dir).parent.parent / "train" / "images")
    train_label_dir = str(Path(test_label_dir).parent.parent / "train" / "labels")
    mean, std = compute_mean_std(train_image_dir)
    transform = Compose([
        Resize(args.imgsz),
        ToTensor(),
        Normalize(mean=[0, mean[1], mean[2]], std=[1, std[1], std[2]]),
    ])
    test_dataset = CavityDataset(test_image_dir, test_label_dir, transform=transform, output_size=args.output_size)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=custom_collate)

    best_f1, best_metrics, mean_drift = run_eval_focal(
        model, test_dataloader, test_dataset, device, args.imgsz, args.output_size, args, args.output_dir,
        alignment_model_under=alignment_model_under, alignment_model_over=alignment_model_over,
    )
    logger.info("Done. Mean |drift| = %.6f", mean_drift)
