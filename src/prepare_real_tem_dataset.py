"""Prepare real TEM pairs and SVG instance labels, then run existing SIFT correction.

Run in an environment containing PIL, NumPy, OpenCV, PyTorch, and torchvision.
SVG rendering uses the installed system Python's Rsvg/Cairo bindings. Outputs
are built and checked in a temporary folder; existing deliverables are never
overwritten. Use a fresh --output-dir to repeat a conversion for comparison.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
SIZE = 1024
GROUPS = ("composite_misaligned", "composite_correction")
DELIVERABLES = GROUPS + ("conversion_review", "conversion_manifest.json")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_file(folder, prefix, suffix):
    matches = sorted(p for p in folder.iterdir() if p.name.startswith(prefix) and p.suffix.lower() == suffix)
    if len(matches) != 1:
        raise ValueError("Expected one {}*{} in {}; found {}".format(prefix, suffix, folder, matches))
    return matches[0]


def discover_pairs(source):
    pairs = []
    for folder in (source / "Original TEM images").iterdir():
        match = re.fullmatch(r"Pair\s+(\d+)", folder.name)
        if not folder.is_dir() or not match:
            continue
        annotations = source / "Labelled TEM images" / folder.name
        pairs.append({
            "number": int(match.group(1)),
            "under": unique_file(folder, "-", ".tif"),
            "over": unique_file(folder, "+", ".tif"),
            "svg": unique_file(annotations, "-", ".svg"),
            "png": unique_file(annotations, "-", ".png"),
        })
    if not pairs:
        raise ValueError("No Pair N input folders found")
    pairs.sort(key=lambda pair: pair["number"])
    if len({p["number"] for p in pairs}) != len(pairs):
        raise ValueError("Duplicate pair numbers")
    return pairs


def read_view(path):
    with Image.open(path) as image:
        pixels = np.asarray(image)
        if image.mode != "RGB" or pixels.dtype != np.uint8:
            raise ValueError("Expected original 8-bit RGB grayscale TIFF: {}".format(path))
        if not (np.array_equal(pixels[..., 0], pixels[..., 1]) and np.array_equal(pixels[..., 0], pixels[..., 2])):
            raise ValueError("Original has distinct RGB channels: {}".format(path))
        original_size = image.size
        resized = image.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized), original_size


def polygon_from_mask(mask):
    """Keep SVG instances separate; never merge/split ambiguous components."""
    binary = np.asarray(mask > 0, dtype=np.uint8)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if component_count == 1:
        return None, "outside_canvas"
    if component_count != 2:
        raise ValueError("One SVG object rendered as {} disconnected components".format(component_count - 1))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        raise ValueError("Expected a single exterior contour")
    polygon = contours[0].reshape(-1, 2)
    kind = "contour"
    if len(polygon) < 3 or cv2.contourArea(contours[0]) <= 0:
        x, y, width, height, _ = stats[1]
        polygon = np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])
        kind = "pixel_bounding_rectangle"
    return polygon.astype(np.float64), kind


def serialize_polygon(polygon):
    return "0 " + " ".join("{:.6f}".format(value / SIZE) for value in polygon.ravel())


def binary_png(path):
    with Image.open(path) as image:
        if image.size != (SIZE, SIZE):
            raise ValueError("Expected 1024x1024 annotation mask: {}".format(path))
        return np.asarray(image.convert("L")) > 127


def check_instance_union(union, rendered):
    # Overlapping antialiased edges can exceed the threshold when rendered
    # together, although neither separate object exceeds it at that pixel.
    # Permit only one-pixel boundary differences, never missing interior data.
    difference = union ^ rendered
    binary = union.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    boundary = (cv2.dilate(binary, kernel) != cv2.erode(binary, kernel))
    if np.any(difference & ~boundary):
        raise ValueError("Isolated object union differs from full SVG away from antialiased boundaries")
    return int(difference.sum())


def prepare_labels(pair, work, review, svg_python):
    mask_dir = work / ("masks_" + pair["stem"])
    command = [svg_python, str(REPO / "src/_render_tem_annotations.py"), str(pair["svg"]), str(mask_dir)]
    process = subprocess.run(command, capture_output=True, text=True, check=True)
    metadata = json.loads(process.stdout)
    viewbox = [float(value) for value in metadata["viewBox"].split()]
    if viewbox != [0, 0, *pair["original_size"]]:
        raise ValueError("SVG canvas differs from original TIFF: {}".format(pair["svg"]))
    polygons, objects = [], []
    union = np.zeros((SIZE, SIZE), dtype=bool)
    png_mask = binary_png(pair["png"])
    for item in metadata["objects"]:
        mask = binary_png(mask_dir / item["mask"])
        try:
            polygon, kind = polygon_from_mask(mask)
        except ValueError as error:
            raise ValueError("{} / {}: {}".format(pair["stem"], item["id"], error)) from error
        union |= mask
        item = dict(item)
        item.pop("mask")
        item["conversion"] = kind
        item["pixel_area"] = int(mask.sum())
        item["png_support_fraction"] = float((mask & png_mask).sum() / mask.sum()) if mask.any() else None
        item["label_line"] = None
        if polygon is not None:
            polygons.append(polygon)
            item["label_line"] = len(polygons)
            item["normalized_bbox"] = (np.concatenate((polygon.min(axis=0), polygon.max(axis=0))) / SIZE).tolist()
        objects.append(item)
    rendered = binary_png(mask_dir / "all_objects.png")
    boundary_differences = check_instance_union(union, rendered)
    if not polygons:
        raise ValueError("No in-frame annotations: {}".format(pair["stem"]))
    intersection = int((union & png_mask).sum())
    combined = int((union | png_mask).sum())
    comparison = {
        "svg_png_iou": intersection / combined,
        "different_pixels": int((union ^ png_mask).sum()),
        "svg_only_pixels": int((union & ~png_mask).sum()),
        "png_only_pixels": int((png_mask & ~union).sum()),
        "separate_vs_combined_svg_boundary_pixels": boundary_differences,
    }
    Image.fromarray(union.astype(np.uint8) * 255).save(review / (pair["stem"] + "_svg_mask.png"))
    difference = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    difference[union & png_mask] = (180, 180, 180)
    difference[union & ~png_mask] = (255, 0, 0)
    difference[png_mask & ~union] = (0, 255, 255)
    Image.fromarray(difference).save(review / (pair["stem"] + "_svg_png_difference.png"))
    return polygons, objects, comparison


def save_overlay(under, polygons, destination):
    image = Image.fromarray(under).convert("RGB")
    draw = ImageDraw.Draw(image)
    for index, polygon in enumerate(polygons, 1):
        points = [tuple(map(int, point)) for point in polygon]
        draw.line(points + [points[0]], fill=(255, 65, 65), width=2)
        draw.text(points[0], str(index), fill=(255, 255, 0), stroke_width=1, stroke_fill=(0, 0, 0))
    image.save(destination)


def validate_composites(stage, pairs, work):
    records = []
    for pair in pairs:
        stem = pair["stem"]
        under = np.asarray(Image.open(work / "under_focused" / (stem + ".png")))
        over = np.asarray(Image.open(work / "over_misaligned" / (stem + ".png")))
        uncorrected = None
        for group in GROUPS:
            path = stage / group / "test/images" / (stem + ".png")
            image = Image.open(path)
            rgb = np.asarray(image)
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image.mode != "RGB" or rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
                raise ValueError("Invalid composite format: {}".format(path))
            if not np.array_equal(bgr, rgb[..., ::-1]):
                raise ValueError("PIL/OpenCV channel mismatch")
            if np.any(rgb[..., 0]) or not np.array_equal(rgb[..., 1], under):
                raise ValueError("Fixed image or zero red channel changed")
            if group == "composite_misaligned":
                if not np.array_equal(rgb[..., 2], over):
                    raise ValueError("Moving channel differs from resized source")
                uncorrected = rgb.copy()
            else:
                absolute = np.abs(rgb[..., 2].astype(np.int16) - over.astype(np.int16))
                records.append({"pair": stem, "changed_over_pixels": int((absolute > 0).sum()),
                                "mean_absolute_over_difference": float(absolute.mean()),
                                "max_absolute_over_difference": int(absolute.max())})
                before_after = Image.new("RGB", (2 * SIZE, SIZE + 28), "black")
                before_after.paste(Image.fromarray(uncorrected), (0, 28))
                before_after.paste(Image.fromarray(rgb), (SIZE, 28))
                draw = ImageDraw.Draw(before_after)
                draw.text((10, 7), stem + " - original composite", fill="white")
                draw.text((SIZE + 10, 7), "Existing motion_correct.py output", fill="white")
                before_after.save(stage / "conversion_review" / (stem + "_before_after.png"))
        label_paths = [stage / group / "test/labels" / (stem + ".txt") for group in GROUPS]
        if label_paths[0].read_bytes() != label_paths[1].read_bytes():
            raise ValueError("Fixed-frame labels differ between variants")
    return records


def validate_loading(stage, pairs, normalization):
    import torch
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    from dataset import CavityDataset
    from utils import compute_mean_std

    torch.set_num_threads(2)
    mean, std = compute_mean_std(str(normalization))
    if not all(np.isfinite(std[index]) and std[index] > 0 for index in (1, 2)):
        raise ValueError("Invalid normalization channel statistics")
    transform = Compose([Resize(SIZE), ToTensor(), Normalize([0, mean[1], mean[2]], [1, std[1], std[2]])])
    expected = [pair["stem"] for pair in pairs]
    totals = {}
    for group in GROUPS:
        split = stage / group / "test"
        if sorted(p.stem for p in (split / "images").iterdir()) != expected:
            raise ValueError("Unexpected image inventory")
        if sorted(p.stem for p in (split / "labels").iterdir()) != expected:
            raise ValueError("Image/label inventory mismatch")
        dataset = CavityDataset(str(split / "images"), str(split / "labels"), transform, output_size=256)
        count = 0
        for index, pair in enumerate(pairs):
            lines = (split / "labels" / (pair["stem"] + ".txt")).read_text().splitlines()
            for line in lines:
                values = np.array([float(value) for value in line.split()])
                if values[0] != 0 or len(values) < 7 or (len(values) - 1) % 2:
                    raise ValueError("Invalid class or polygon length")
                points = values[1:].reshape(-1, 2)
                if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any() or (np.ptp(points, axis=0) <= 0).any():
                    raise ValueError("Invalid normalized polygon bounds")
            image, target, coord, cell = dataset[index]
            if tuple(image.shape) != (3, SIZE, SIZE) or not torch.isfinite(image).all():
                raise ValueError("Dataset image shape/normalization failed")
            if len(target.bbox) != len(lines) or not (target.area() > 0).all() or not (target.labels == 1).all():
                raise ValueError("Dataset label interpretation failed")
            count += len(lines)
        totals[group] = {"images_loaded": len(dataset), "boxes_loaded": count}
    return {"dataset_loading": totals, "normalization_mean_rgb": mean, "normalization_std_rgb": std}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Defaults to the source folder; deliverables must not already exist")
    parser.add_argument("--normalization-images", type=Path, default=REPO / "data/focal/composite_misaligned/train/images")
    parser.add_argument("--svg-python", default="/usr/bin/python3")
    args = parser.parse_args()
    source = args.source_dir.resolve()
    output = (args.output_dir or source).resolve()
    normalization = args.normalization_images.resolve()
    if not normalization.is_dir() or not any(normalization.iterdir()):
        raise ValueError("Normalization images missing")
    for name in DELIVERABLES:
        if os.path.lexists(output / name):
            raise FileExistsError("Refusing to replace {}; select a fresh --output-dir".format(output / name))
    pairs = discover_pairs(source)
    motion_script = REPO / "simulated data/motion_correct.py"
    tracked_sources = [motion_script, REPO / "src/registration.py"]
    for pair in pairs:
        tracked_sources.extend(pair[key] for key in ("under", "over", "svg", "png"))
    original_hashes = {str(path): sha256(path) for path in tracked_sources}
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="prepare_real_tem_") as temporary:
        work = Path(temporary)
        stage = work / "deliverables"
        review = stage / "conversion_review"
        review.mkdir(parents=True)
        for folder in ("under_focused", "over_misaligned"):
            (work / folder).mkdir()
        for group in GROUPS:
            for folder in ("test/images", "test/labels", "train"):
                (stage / group / folder).mkdir(parents=True, exist_ok=True)
            link = os.path.relpath(normalization, output / group / "train")
            (stage / group / "train/images").symlink_to(link, target_is_directory=True)
        manifest_pairs = []
        for pair in pairs:
            pair["stem"] = "pair_{:02d}".format(pair["number"])
            under, size_under = read_view(pair["under"])
            over, size_over = read_view(pair["over"])
            if size_under != size_over or size_under[0] != size_under[1]:
                raise ValueError("Original pair canvases must match and be square")
            pair["original_size"] = size_under
            stem = pair["stem"]
            print("Preparing {}".format(stem), flush=True)
            Image.fromarray(under).save(work / "under_focused" / (stem + ".png"))
            Image.fromarray(over).save(work / "over_misaligned" / (stem + ".png"))
            rgb = np.stack((np.zeros_like(under), under, over), axis=-1)
            Image.fromarray(rgb).save(stage / "composite_misaligned/test/images" / (stem + ".png"))
            polygons, objects, comparison = prepare_labels(pair, work, review, args.svg_python)
            label_text = "\n".join(serialize_polygon(polygon) for polygon in polygons) + "\n"
            for group in GROUPS:
                (stage / group / "test/labels" / (stem + ".txt")).write_text(label_text)
            save_overlay(under, polygons, review / (stem + "_under_labels.png"))
            manifest_pairs.append({"pair": stem, "original_size": size_under,
                                   "sources": {key: {"path": str(pair[key].relative_to(source)), "sha256": original_hashes[str(pair[key])]}
                                               for key in ("under", "over", "svg", "png")},
                                   "label_count": len(polygons), "svg_objects": objects, "png_comparison": comparison})
            print("  {} labels; SVG/PNG IoU {:.6f}".format(len(polygons), comparison["svg_png_iou"]), flush=True)
        print("Running unchanged motion_correct.py in temporary working directory", flush=True)
        process = subprocess.run([sys.executable, str(motion_script)], cwd=work, capture_output=True, text=True)
        (review / "motion_correct.log").write_text(process.stdout + process.stderr)
        process.check_returncode()
        for pair in pairs:
            filename = pair["stem"] + ".png"
            shutil.copy2(work / "composite_correction" / filename, stage / "composite_correction/test/images" / filename)
        pixel_checks = validate_composites(stage, pairs, work)
        print("Validating both splits through CavityDataset and focal normalization", flush=True)
        validation = validate_loading(stage, pairs, normalization)
        for path, checksum in original_hashes.items():
            if sha256(path) != checksum:
                raise ValueError("Source file changed during conversion: {}".format(path))
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(), "source_dir": str(source), "output_dir": str(output),
            "image_size": [SIZE, SIZE], "image_dtype": "uint8", "rgb_channels": ["zero", "under_focus_fixed", "over_focus_moving"],
            "resize": "PIL bilinear, full canvas, no intensity normalization", "labels": "under-focus SVG instances; class 0; normalized polygons; six decimals",
            "annotation_mask_threshold": ">127 after rendering SVG at output resolution", "normalization_images": str(normalization),
            "correction": {"script": str(motion_script), "sha256": original_hashes[str(motion_script)], "execution": "unchanged script in isolated temporary cwd", "log": "conversion_review/motion_correct.log"},
            "tool_versions": {"python": sys.version, "opencv": cv2.__version__, "svg_python": args.svg_python},
            "converter_sha256": sha256(__file__), "renderer_sha256": sha256(REPO / "src/_render_tem_annotations.py"),
            "pairs": manifest_pairs, "validation": validation, "correction_pixel_changes": pixel_checks,
            "source_integrity": "SHA-256 unchanged for all used source files, registration.py, and motion_correct.py",
        }
        (review / "README.md").write_text(
            "**Conversion review**\n\n"
            "`*_under_labels.png`: authoritative SVG polygons on the fixed under-focus image, numbered by TXT line.\n\n"
            "`*_before_after.png`: original composite (left), unchanged SIFT script output (right).\n\n"
            "`*_svg_mask.png`: union of separately rendered SVG objects.\n\n"
            "`*_svg_png_difference.png`: gray = agreement, red = SVG-only, cyan = PNG-only. SVG is authoritative.\n\n"
            "The linked synthetic train images supply normalization only. Real pairs are test-only.\n\n"
            "Use `--skip_alignment` when evaluating composite_correction as the stored SIFT baseline.\n"
        )
        manifest["output_sha256"] = {str(path.relative_to(stage)): sha256(path)
                                      for path in sorted(stage.rglob("*")) if path.is_file() and not path.is_symlink()}
        (stage / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        output.mkdir(parents=True, exist_ok=True)
        for name in DELIVERABLES:
            if os.path.lexists(output / name):
                raise FileExistsError("Output appeared during preparation: {}".format(output / name))
        for name in DELIVERABLES:
            shutil.move(str(stage / name), str(output / name))
        for group in GROUPS:
            if (output / group / "train/images").resolve() != normalization:
                raise ValueError("Published normalization link is incorrect")
        print(json.dumps({"output_dir": str(output), "pairs": len(pairs), "labels_per_split": sum(p["label_count"] for p in manifest_pairs), "validation": validation}, indent=2))


if __name__ == "__main__":
    main()
