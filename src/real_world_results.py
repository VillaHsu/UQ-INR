"""Save evaluation metrics and summarize the five real-data methods."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


METRICS = ("TP", "FP", "FN", "precision", "recall", "F1", "mAP", "mean_drift")


def save_eval_metrics(output_dir, args, best_metrics, thresholds, mean_drift, image_names, evaluator="eval.py"):
    """Export the final selected metrics without rounding the evaluator's values."""
    if best_metrics is None:
        raise ValueError("The evaluator recorded no best metrics; cannot export a completed result")
    overall = best_metrics["Overall"]
    gt, tp, fp = (int(overall[key]) for key in ("Total Ground Truth", "TP", "FP"))
    metrics = {
        "GT": gt, "TP": tp, "FP": fp, "FN": gt - tp,
        "precision": float(overall["Precision"]), "recall": float(overall["Recall"]),
        "F1": float(overall["F1"]), "mAP": float(overall["mAP"]),
        "mean_drift": float(mean_drift),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite final metrics; cannot export a completed result")
    record = {
        "schema_version": 1, "completed": True, "seed": args.seed, "evaluator": evaluator,
        "alignment_method": "skip_alignment" if args.skip_alignment else args.alignment_method,
        "test_dir": str(Path(args.test_dir).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "image_names": list(image_names), "metrics": metrics,
        "thresholds": {"score": float(thresholds[0]), "nms_iou": float(thresholds[1]),
                       "detection_matching_iou": 0.5},
        "threshold_selection": "best F1 on evaluation labels",
        "drift_units": "normalized sampling coordinates; additional evaluation-time warp",
        "parameters": vars(args),
    }
    destination = Path(output_dir) / "metrics.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    return destination


def save_focal_metrics(output_dir, args, best_metrics, thresholds, mean_drift, image_names):
    """Preserve the existing focal evaluator's reporting interface."""
    return save_eval_metrics(output_dir, args, best_metrics, thresholds, mean_drift, image_names,
                             evaluator="eval_focal.py")


def collect_results(results_dir, seeds=(123, 1234, 12345), uqinr_seeds=None):
    """Require every expected result; never silently average an incomplete repeat."""
    root = Path(results_dir)
    if uqinr_seeds is None:
        uqinr_seeds = seeds
    expected = [(method, seeds[0], root / method / "metrics.json")
                for method in ("no_alignment", "sift", "voxel")]
    expected += [(method, seed, root / method / ("seed_" + str(seed)) / "metrics.json")
                 for method, method_seeds in (("idir", seeds), ("uqinr", uqinr_seeds))
                 for seed in method_seeds]
    rows = []
    reference = None
    repeated_parameters = {}
    for method, seed, path in expected:
        record = json.loads(path.read_text())
        if record.get("schema_version") != 1 or not record.get("completed") or record.get("seed") != seed:
            raise ValueError("Incomplete or unexpected-seed result: " + str(path))
        wanted_method = {"no_alignment": "skip_alignment", "sift": "skip_alignment",
                         "voxel": "voxelmorph", "idir": "idir", "uqinr": "prediction_consistency"}[method]
        if record.get("alignment_method") != wanted_method:
            raise ValueError("Unexpected method: " + str(path))
        m = record["metrics"]
        if not all(math.isfinite(m[key]) for key in ("GT",) + METRICS):
            raise ValueError("Non-finite metrics: " + str(path))
        if m["GT"] <= 0 or not (0 <= m["TP"] <= m["GT"]) or m["FP"] < 0 or m["FN"] != m["GT"] - m["TP"]:
            raise ValueError("Invalid detection counts: " + str(path))
        identity = (record["image_names"], m["GT"], record["model_path"], record.get("evaluator", "eval_focal.py"))
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("Image inventory, ground-truth count, detector, or evaluator differs: " + str(path))
        if method in ("idir", "uqinr"):
            parameters = {k: v for k, v in record["parameters"].items() if k not in ("seed", "output_dir", "save_vis_dir")}
            if method in repeated_parameters and parameters != repeated_parameters[method]:
                raise ValueError("Repeated runs changed settings besides seed/output: " + str(path))
            repeated_parameters[method] = parameters
        rows.append({"method": method, "seed": seed, **m,
                     "score_threshold": record["thresholds"]["score"],
                     "nms_iou_threshold": record["thresholds"]["nms_iou"],
                     "metrics_file": str(path.resolve())})
    return rows


def average_results(rows):
    summaries = []
    for method in ("no_alignment", "sift", "voxel", "idir", "uqinr"):
        runs = [row for row in rows if row["method"] == method]
        if not runs:
            raise ValueError("Missing method: " + method)
        summary = {"method": method, "runs": len(runs), "GT_per_run": runs[0]["GT"]}
        for key in METRICS:
            values = [row[key] for row in runs]
            summary[key + "_mean"] = statistics.mean(values)
            summary[key + "_std"] = statistics.pstdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries


def write_summaries(results_dir, rows, summaries):
    root = Path(results_dir)
    for name, records in (("per_run_metrics.csv", rows), ("summary.csv", summaries)):
        with (root / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    lines = ["| Method | Runs | Precision | Recall | F1 | mAP | Mean drift |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for summary in summaries:
        cells = [summary["method"], str(summary["runs"])]
        for key in ("precision", "recall", "F1", "mAP", "mean_drift"):
            digits = 6 if key == "mean_drift" else 4
            cell = format(summary[key + "_mean"], "." + str(digits) + "f")
            if summary[key + "_std"] is not None:
                cell += " ± " + format(summary[key + "_std"], "." + str(digits) + "f")
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Repeated methods show arithmetic mean ± population standard deviation across seeds.",
              "Each run evaluates the same image pairs; repeats are not additional independent test images.",
              "F1 is averaged directly across runs, not recomputed from mean precision and recall.",
              "Single-run methods have no estimated run-to-run standard deviation.",
              "Drift is the additional evaluation-time warp in normalized sampling coordinates.",
              "Each run selects detection thresholds on its evaluation labels.", ""]
    (root / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 1234, 12345])
    parser.add_argument("--uqinr_seeds", type=int, nargs=3, default=None,
                        help="Override only UQ-INR seeds; keep saved baseline/IDIR seeds from --seeds.")
    args = parser.parse_args()
    if len(args.seeds) != 3 or len(set(args.seeds)) != 3:
        parser.error("Provide three distinct seeds")
    if args.uqinr_seeds is not None and len(set(args.uqinr_seeds)) != 3:
        parser.error("Provide three distinct UQ-INR seeds")
    rows = collect_results(args.results_dir, args.seeds, uqinr_seeds=args.uqinr_seeds)
    summaries = average_results(rows)
    write_summaries(args.results_dir, rows, summaries)
    print((args.results_dir / "summary.md").read_text())
    print("Saved per_run_metrics.csv, summary.csv, and summary.md in", args.results_dir.resolve())


if __name__ == "__main__":
    main()
