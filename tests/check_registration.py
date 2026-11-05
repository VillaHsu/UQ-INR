#!/usr/bin/env python3
"""Check the copied registration helpers against independently known answers.

The unchanged copy is expected to reproduce specifically identified defects.
The corrected copy must satisfy every numerical contract. Crop coverage is
characterized separately: this experiment deliberately preserves crop starts.
"""

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True


def plain(value):
    if hasattr(value, "detach"):
        return plain(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": str(value)}
    return value


def same(actual, expected, tolerance=1e-6):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(same(actual[key], item, tolerance)
                        for key, item in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(same(left, right, tolerance)
                        for left, right in zip(actual, expected)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return (isinstance(actual, (int, float)) and math.isfinite(actual)
                and abs(actual - expected) <= tolerance)
    return actual == expected


def write_reports(output_dir, result):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Registration numerical validation", "",
        f"Variant: **{result['variant']}**", "",
        f"Completed: `{result['completed']}`; expectations met: `{result['passed']}`; "
        f"all numerical contracts passed: `{result['numerical_passed']}`.", "",
        f"Source SHA-256: `{result['source_hash']}`", "",
        "An expected legacy failure reproduces a documented defect; it does not "
        "mean that the numerical calculation is correct.", "",
        "| Check | Numerical contract | Expected behavior for this variant |",
        "|---|---|---|",
    ]
    for check in result.get("checks", []):
        lines.append(
            f"| {check['name']} | {'PASS' if check['numerical_passed'] else 'FAIL'} "
            f"| {'matched' if check['expectation_matched'] else 'UNEXPECTED'} |"
        )
    lines += ["", "## Exact known-answer records", ""]
    for check in result.get("checks", []):
        lines += [f"### {check['name']}", "", "```json",
                  json.dumps(check, indent=2, allow_nan=False), "```", ""]
    lines += [
        "## Unchanged crop-policy characterization", "",
        "Coverage is informational about the preserved sampling policy, not a "
        "requirement for full coverage. Locations with zero or one observing "
        "crop have zero measured variance, which does not establish confidence.", "",
        "```json", json.dumps(result.get("coverage", []), indent=2), "```", "",
    ]
    if "error" in result:
        lines += ["## Unexpected error", "", "```text", result["error"], "```", ""]
    (output_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    experiment_root = Path(__file__).resolve().parents[1]
    variant_dir = args.variant_dir.resolve()
    output_dir = args.output_dir.resolve()
    source = variant_dir / "src" / "registration.py"
    result = {
        "variant": "corrected",
        "variant_dir": str(variant_dir),
        "source": str(source),
        "source_hash": None,
        "completed": False,
        "passed": False,
        "numerical_passed": False,
        "checks": [],
        "coverage": [],
        "tolerance": 1e-6,
        "variance_convention": "population variance over observing crops; zero for <=1 observer",
        "crop_policy": "original regular stride; no edge-aligned additional crops",
    }
    try:
        result["source_hash"] = hashlib.sha256(source.read_bytes()).hexdigest()
        sys.path.insert(0, str(variant_dir / "src"))
        import torch
        torch.set_num_threads(1)
        reg = importlib.import_module("registration")
        if Path(reg.__file__).resolve() != source:
            raise RuntimeError(f"Wrong registration module imported: {reg.__file__}")
        result["torch_version"] = torch.__version__
        legacy = False

        def add(name, calculate, expected, legacy_actual=None, legacy_exception=None):
            record = {"name": name, "expected": plain(expected),
                      "numerical_passed": False, "expectation_matched": False}
            if legacy_actual is not None:
                record["known_legacy_actual"] = plain(legacy_actual)
            if legacy_exception is not None:
                record["known_legacy_exception"] = legacy_exception
            try:
                actual = plain(calculate())
                record["actual"] = actual
                record["numerical_passed"] = same(actual, record["expected"])
                variant_expected = legacy_actual if legacy and legacy_actual is not None else expected
                record["expectation_matched"] = same(actual, plain(variant_expected))
                if legacy and legacy_exception is not None:
                    record["expectation_matched"] = False
            except Exception as exc:
                record["actual"] = None
                record["exception_type"] = type(exc).__name__
                record["exception"] = str(exc)
                record["expectation_matched"] = bool(
                    legacy and legacy_exception == type(exc).__name__
                )
            result["checks"].append(record)

        def variance(observations):
            patches = [(y, x, torch.full((1, 4, 4, 1), probability))
                       for y, x, probability in observations]
            return reg._compute_sahi_variance_map(
                patches, full_size=16, patch_size=8, output_size=4,
                model_input_size=16, device="cpu",
            )

        add("variance_identical_observers", lambda: variance([(0, 0, .8), (0, 0, .8)])[0, 0, 0, 0], 0.)
        add("variance_point_two_and_point_eight", lambda: variance([(0, 0, .2), (0, 0, .8)])[0, 0, 0, 0], .09)
        add("variance_absent_observer_excluded", lambda: variance([(0, 0, .8), (0, 8, .8)])[0, 0, 0, 0], 0., legacy_actual=.16)
        add("variance_zero_observers_at_location", lambda: variance([(8, 8, .8)])[0, 0, 0, 0], 0.)
        add("variance_one_observer", lambda: variance([(0, 0, .8)])[0, 0, 0, 0], 0.)

        spatial_probabilities = torch.tensor([
            [.2, .4, .6, .8], [.8, .6, .4, .2],
            [.1, .3, .5, .7], [.7, .5, .3, .1],
        ]).reshape(1, 4, 4, 1)
        spatial_expected = spatial_probabilities.square() / 4

        def asymmetric_variance():
            return reg._compute_sahi_variance_map(
                [(0, 0, torch.zeros_like(spatial_probabilities)),
                 (0, 0, spatial_probabilities)], full_size=16, patch_size=16,
                output_size=4, model_input_size=16, device="cpu",
            )

        add("variance_asymmetric_spatial_layout", asymmetric_variance, spatial_expected,
            legacy_actual=spatial_expected.permute(0, 2, 3, 1))

        def weight_shape():
            probability = torch.full((1, 4, 4, 1), .8)
            weights = (probability > .02).float() * torch.exp(
                -reg._entropy_map(probability) - 10 * asymmetric_variance()
            )
            return list(weights.shape)

        add("trust_weight_spatial_shape", weight_shape, [1, 4, 4, 1],
            legacy_actual=[1, 4, 4, 4])

        def coordinates(batched, single=False):
            values = [[.3, .2]] if single else [[0., 0.], [0., 1.], [1., 0.], [2., 0.]]
            tensor = torch.tensor(values)
            if batched:
                tensor = tensor.unsqueeze(0)
            return tensor.requires_grad_(True)

        def displacement(coords, kind):
            if kind == "identity":
                return coords * 0
            if kind == "translation":
                return coords * 0 + torch.tensor([.25, -.4])
            if kind == "reflection":
                return torch.stack((-2 * coords[..., 0], coords[..., 1] * 0), dim=-1)
            if kind == "cubic":
                return torch.stack((coords[..., 0] ** 3, coords[..., 1] * 0), dim=-1)
            if kind == "expansion":
                return 2 * coords
            raise ValueError(kind)

        def deformation_values(kind, batched, single=False):
            coords = coordinates(batched, single)
            output = displacement(coords, kind)
            j00, j01, j10, j11 = reg.compute_jacobian_matrix(coords, output)
            determinant = j00 * j11 - j01 * j10
            smooth, topology = reg.compute_elastic_loss(coords, output)
            return {"determinant_min": determinant.min(),
                    "determinant_max": determinant.max(),
                    "smoothness": smooth, "topology": topology}

        def jacobian_shapes(batched):
            coords = coordinates(batched)
            return [list(item.shape) for item in reg.compute_jacobian_matrix(coords, coords * 0)]

        add("jacobian_shape_unbatched", lambda: jacobian_shapes(False), [[4]] * 4)
        add("jacobian_shape_batched", lambda: jacobian_shapes(True), [[1, 4]] * 4,
            legacy_actual=[[1, 2]] * 4)
        identity = {"determinant_min": 1., "determinant_max": 1., "smoothness": 0., "topology": 0.}
        reflection = {"determinant_min": -1., "determinant_max": -1., "smoothness": 4., "topology": 1.1}
        legacy_reflection = {"determinant_min": 1., "determinant_max": 1., "smoothness": 4., "topology": 0.}
        expansion = {"determinant_min": 9., "determinant_max": 9., "smoothness": 8., "topology": .4}
        for batched in (False, True):
            layout = "batched" if batched else "unbatched"
            for kind, expected in (("identity", identity), ("translation", identity),
                                   ("reflection", reflection), ("expansion", expansion)):
                add(f"{kind}_{layout}", lambda k=kind, b=batched: deformation_values(k, b), expected,
                    legacy_actual=legacy_reflection if batched and kind == "reflection" else None)

            def cubic(b=batched):
                coords = coordinates(b)
                return reg.compute_elastic_loss(coords, displacement(coords, "cubic"))[0]

            add(f"cubic_smoothness_{layout}", cubic, 38.25,
                legacy_actual=0. if batched else None)
            add(f"single_point_identity_{layout}",
                lambda b=batched: deformation_values("identity", b, single=True), identity,
                legacy_exception="IndexError" if batched else None)

            def parameter_gradient(b=batched):
                coords = coordinates(b)
                coefficient = torch.tensor(.3, requires_grad=True)
                output = torch.stack((coefficient * coords[..., 0], coords[..., 1] * 0), dim=-1)
                smooth, _ = reg.compute_elastic_loss(coords, output)
                gradient = torch.autograd.grad(smooth, coefficient)[0]
                return {"smoothness": smooth, "derivative_wrt_a": gradient}

            add(f"smoothness_parameter_gradient_{layout}", parameter_gradient,
                {"smoothness": .09, "derivative_wrt_a": .6})

        coverage_references = {
            512: {"patch_count": 4, "coverage_fraction": .765625, "max_observers": 4},
            256: {"patch_count": 25, "coverage_fraction": 1., "max_observers": 4},
            640: {"patch_count": 1, "coverage_fraction": .390625, "max_observers": 1},
        }
        for patch_size, reference in coverage_references.items():
            patches = reg._sahi_slice_patches(torch.zeros(1, 1, 1024, 1024), patch_size, .25)
            counts = torch.zeros((1024, 1024), dtype=torch.int32)
            for y, x, _ in patches:
                counts[y:y + patch_size, x:x + patch_size] += 1
            actual = {"patch_count": len(patches),
                      "coverage_fraction": (counts > 0).float().mean().item(),
                      "max_observers": counts.max().item()}
            result["coverage"].append({
                "patch_size": patch_size, "overlap_ratio": .25,
                "starts": [[y, x] for y, x, _ in patches],
                "actual": actual, "reference_policy": reference,
                "policy_matches_reference": same(actual, reference),
                "multiple_observer_fraction": (counts > 1).float().mean().item(),
            })
            del patches, counts

        result["completed"] = True
        result["numerical_passed"] = all(check["numerical_passed"] for check in result["checks"])
        result["passed"] = (all(check["expectation_matched"] for check in result["checks"])
                            and all(item["policy_matches_reference"] for item in result["coverage"]))
        result["numerical_pass_count"] = sum(check["numerical_passed"] for check in result["checks"])
        result["numerical_check_count"] = len(result["checks"])
    except Exception:
        result["error"] = traceback.format_exc()

    write_reports(output_dir, result)
    print(f"{result['variant']}: completed={result['completed']}, "
          f"expectations_met={result['passed']}, all_numerical_passed={result['numerical_passed']}")
    print(output_dir / "results.json")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
