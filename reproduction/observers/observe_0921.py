#!/usr/bin/env python3
"""Run an unedited copied evaluator, observing without extra model evaluations.

No random draws, objective rewrites, optimizer changes, or source edits occur here.
All checks inspect values already computed by the evaluator. Finite-difference
Jacobian maps are diagnostics, not the analytic Jacobian used in optimization.
"""

import argparse
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import runpy
import sys
import time
import traceback


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inside(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Observer:
    def __init__(self, args, evaluator_argv):
        self.args = args
        self.variant_dir = Path(args.variant_dir).resolve()
        self.src = self.variant_dir / "src"
        self.original_root = self.variant_dir
        self.output = Path(args.output_dir).resolve()
        if not inside(self.output, self.variant_dir):
            raise ValueError("Attempt output must remain inside this experiment")
        if Path.cwd().resolve() != self.src:
            raise ValueError("Launch with working directory %s" % self.src)
        self.corrected = True  # This repository distributes the corrected implementation.
        self.output.mkdir(parents=True, exist_ok=True)
        self.diagnostics = self.output / "diagnostics"
        self.diagnostics.mkdir(exist_ok=True)
        self.report = {
            "schema_version": 2, "completed": False, "passed": False,
            "variant": "corrected", "stage": args.stage,
            "observer": {"path": str(Path(__file__).resolve()), "sha256": file_hash(__file__)},
            "cwd": str(Path.cwd()), "evaluator_argv": evaluator_argv,
            "imports": {}, "items": [], "failures": [], "detectors": [],
            "observation_policy": {
                "extra_model_calls": 0, "extra_random_draws": 0,
                "visualization_rng": "Python, NumPy, CPU and CUDA RNG states are preserved across diagnostic plotting",
                "jacobian_diagnostics": "Finite differences on the normalized [-1,1] grid; not the optimization penalty",
                "frozen_detectors": "State parameters and buffers hashed before first forward and after evaluation",
                "legacy_layout": "Known malformed uncertainty layouts are recorded, not repaired",
                "sampling_hash": "SHA256 of sampled indices as contiguous little-endian int64 bytes; aggregate concatenates steps in execution order",
            },
        }
        self.image_names = []
        self.active = None
        self.pending_detection = None
        self.detectors = []
        self.handles = []
        self.patches = []
        self.last_over_entropy = None
        self.maps = {}
        self.fixed_before = None
        self.moving_before = None
        self.write_report()

    def write_report(self):
        atomic_json(self.output / "observation.json", self.report)

    def fail(self, message):
        self.report["failures"].append(message)
        self.write_report()
        raise RuntimeError(message)

    def check(self, condition, message):
        if not condition:
            self.fail(message)

    def install(self):
        sys.dont_write_bytecode = True
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.environ["MPLBACKEND"] = "Agg"
        retained = []
        for entry in sys.path:
            path = Path(entry or Path.cwd()).resolve()
            if inside(path, self.original_root):
                continue
            retained.append(entry)
        sys.path[:] = [str(self.src)] + retained
        import numpy as np
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import registration
        import model
        import dataset
        import metrics
        self.np, self.torch, self.plt = np, torch, plt
        self.registration = registration
        for module in (registration, model, dataset, metrics):
            path = Path(module.__file__).resolve()
            self.check(inside(path, self.src), "Source import escaped copy: %s" % path)
            self.report["imports"][module.__name__] = {
                "path": str(path), "sha256": file_hash(path),
            }
        self.report["sys_path"] = list(sys.path)
        self.patch_dataset(dataset.CavityDataset)
        self.patch_detectors(model.INRObjectDetection)
        self.patch_aligner(registration.SIREN_Deform)
        self.patch_registration(registration)
        self.write_report()

    def patch(self, owner, name, replacement):
        self.patches.append((owner, name, getattr(owner, name)))
        setattr(owner, name, replacement)

    def state_hash(self, module):
        digest = hashlib.sha256()
        for name, tensor in module.state_dict().items():
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(str(array.dtype).encode())
            digest.update(str(tuple(array.shape)).encode())
            digest.update(memoryview(array).cast("B"))
        return digest.hexdigest()

    def finite(self, tensor, label):
        self.check(bool(self.torch.isfinite(tensor).all().item()),
                   "Non-finite %s" % label)

    def scalar(self, tensor, label):
        value = float(tensor.detach().item())
        self.check(math.isfinite(value), "Non-finite %s" % label)
        return value

    def tensor_summary(self, tensor, label, bounds=None):
        self.finite(tensor, label)
        summary = {
            "shape": list(tensor.shape), "min": float(tensor.detach().min().item()),
            "max": float(tensor.detach().max().item()),
            "mean": float(tensor.detach().mean().item()), "finite": True,
        }
        if bounds is not None:
            self.check(summary["min"] >= bounds[0] - 1e-6 and
                       summary["max"] <= bounds[1] + 1e-6,
                       "%s outside expected range %r" % (label, bounds))
        return summary

    def distribution(self, values):
        """Finite JSON statistics; an empty foreground has explicit null values."""
        values = self.np.asarray(values).reshape(-1)
        self.check(bool(self.np.isfinite(values).all()), "Non-finite diagnostic distribution")
        names = ("min", "p25", "p50", "p75", "p90", "p95", "p99", "max")
        result = {"count": int(values.size), "mean": None}
        result.update({name: None for name in names})
        if values.size:
            result["mean"] = float(values.mean(dtype=self.np.float64))
            quantiles = self.np.quantile(values, (0, .25, .5, .75, .9, .95, .99, 1))
            result.update({name: float(value) for name, value in zip(names, quantiles)})
        return result

    def observation_count(self, config):
        """Observation-index geometry only; never recompute detector predictions."""
        output_size = int(config["output_size"])
        coverage = self.np.zeros((output_size, output_size), dtype=self.np.int16)
        scale = 4.0 * config["patch_size"] / config["model_input_size"]
        for y, x, cls in config["patches_with_cls"]:
            iy = self.np.floor((y + self.np.arange(cls.shape[1]) * scale) / 4).astype(int)
            ix = self.np.floor((x + self.np.arange(cls.shape[2]) * scale) / 4).astype(int)
            iy = self.np.unique(iy[(iy >= 0) & (iy < output_size)])
            ix = self.np.unique(ix[(ix >= 0) & (ix < output_size)])
            coverage[self.np.ix_(iy, ix)] += 1
        return coverage

    def record_sahi_diagnostics(self, params, local, initial_sum):
        """Inspect actual pre-fallback tensors, including the configured tau/beta_v."""
        item = self.active
        variance = local["U_var"].detach()
        probabilities, entropy = local["p_U"].detach(), local["H_U"].detach()
        self.check(variance.shape == probabilities.shape, "SAHI diagnostic layout mismatch")
        self.finite(probabilities, "under probabilities for SAHI diagnostics")
        foreground = probabilities > float(params["tau"])
        # The marginal variance factor uses the original tensor dtype, including
        # float32 underflow at large beta_v. This does not replace actual weights.
        attenuation = self.torch.exp(-float(params["beta_v"]) * variance)
        self.finite(attenuation, "marginal SAHI attenuation")
        entropy_only_sum = self.scalar(
            (foreground.float() * self.torch.exp(-float(params["beta"]) * entropy)).sum(),
            "foreground entropy-only weight sum")
        foreground_array = foreground.cpu().numpy()[0, :, :, 0]
        variance_array = variance.cpu().numpy()[0, :, :, 0]
        attenuation_array = attenuation.cpu().numpy()[0, :, :, 0]
        self.maps["sahi_attenuation_factor"] = attenuation_array
        self.maps["sahi_foreground_mask"] = foreground_array
        coverage = self.maps["sahi_observation_count"]
        self.check(coverage.shape == foreground_array.shape, "SAHI coverage diagnostic layout mismatch")
        foreground_count = int(foreground_array.sum())
        fallback = initial_sum < 1.0
        item["sahi_diagnostics"] = {
            "patch_size": int(params["patch_size"]),
            "overlap_ratio": float(params["overlap_ratio"]),
            "beta_v": float(params["beta_v"]), "tau": float(params["tau"]),
            "patch_count": item["sahi_coverage"]["patch_count"],
            "coverage_any_fraction": float((coverage > 0).mean()),
            "coverage_multiple_fraction": float((coverage >= 2).mean()),
            "foreground_count": foreground_count,
            "foreground_fraction": float(foreground_array.mean()),
            "foreground_coverage_any_fraction": float((coverage[foreground_array] > 0).mean()) if foreground_count else None,
            "foreground_coverage_multiple_fraction": float((coverage[foreground_array] >= 2).mean()) if foreground_count else None,
            "variance_quantiles": {
                "overall": self.distribution(variance_array),
                "foreground": self.distribution(variance_array[foreground_array]),
            },
            "attenuation_quantiles": {
                "overall": self.distribution(attenuation_array),
                "foreground": self.distribution(attenuation_array[foreground_array]),
            },
            "attenuation_definition": "exp(-beta_v * U_var), original tensor dtype; marginal factor before fallback",
            "attenuation_has_foreground_effect": bool((attenuation_array[foreground_array] < 1).any()),
            "foreground_weight_sum_without_sahi": entropy_only_sum,
            "foreground_weight_sum_with_sahi": initial_sum,
            "foreground_weight_sum_ratio": initial_sum / entropy_only_sum if entropy_only_sum > 0 else None,
            "fallback_triggered": fallback,
            "sahi_weight_discarded": fallback,
            "effective_sahi_weighting": not fallback and item["prediction_consistency_active"],
            "effective_weighting_note": "SAHI term retained by the objective after fallback; can still be neutral when variance is zero",
            "effective_under_weight_sum": None,
        }

    def patch_dataset(self, cls):
        original = cls.__init__

        @functools.wraps(original)
        def init(dataset, *args, **kwargs):
            original(dataset, *args, **kwargs)
            all_images = list(dataset.image_files)
            all_labels = list(dataset.label_files)
            if self.args.stage == "smoke":
                image_name = self.args.image_name or "image_1.png"
                self.check(image_name in all_images, "Smoke pair %s is missing" % image_name)
                image_index = all_images.index(image_name)
                self.check(Path(all_labels[image_index]).stem == Path(image_name).stem,
                           "Smoke image/label pairing differs")
                dataset.image_files = [all_images[image_index]]
                dataset.label_files = [all_labels[image_index]]
            self.image_names = list(dataset.image_files)
            self.report["dataset"] = {
                "images_dir": str(dataset.images_dir),
                "labels_dir": str(dataset.labels_dir),
                "original_image_count": len(all_images),
                "image_names": self.image_names,
                "label_names": list(dataset.label_files),
                "smoke_image_requested": self.args.image_name if self.args.stage == "smoke" else None,
                "normalization_unchanged": True,
                "normalization_note": "Original evaluator computes training statistics before dataset construction",
            }

        self.patch(cls, "__init__", init)

    def patch_detectors(self, cls):
        original = cls.__init__

        @functools.wraps(original)
        def init(detector, *args, **kwargs):
            original(detector, *args, **kwargs)
            index = len(self.detectors)
            record = {"role": ("final", "under", "over")[index] if index < 3 else str(index)}
            self.detectors.append((detector, record))
            self.report["detectors"].append(record)

            def before_forward(module, inputs):
                if "state_sha256_before" not in record:
                    record["state_sha256_before"] = self.state_hash(module)
                if index == 0:
                    self.check(self.pending_detection is not None,
                               "Final detector called without an observed alignment")
                    images = inputs[0]
                    self.finite(images, "final detector input")
                    self.check(bool((images[:, 0] == 0).all().item()),
                               "Composite red channel is not zero")
                    self.check(self.torch.equal(images[:, 1:2].detach().cpu(),
                                                self.pending_detection[1]),
                               "Composite fixed under-focus channel changed")
                    self.pending_detection[0]["composite_invariants"] = {
                        "red_zero": True, "under_focus_unchanged": True,
                    }

            def after_forward(module, inputs, outputs):
                if index == 0:
                    for output_index, tensor in enumerate(outputs):
                        self.finite(tensor, "final detector output %d" % output_index)
                    self.pending_detection[0]["detector_predictions_finite"] = True

            self.handles.append(detector.register_forward_pre_hook(before_forward))
            self.handles.append(detector.register_forward_hook(after_forward))

        self.patch(cls, "__init__", init)

    def patch_aligner(self, cls):
        original = cls.__init__

        @functools.wraps(original)
        def init(aligner, *args, **kwargs):
            original(aligner, *args, **kwargs)
            if self.active is None:
                return
            item = self.active
            item["initial_aligner_sha256"] = self.state_hash(aligner)
            item["parameter_gradient_observations"] = 0
            item["parameter_gradients_finite"] = True
            item["maximum_absolute_parameter_gradient"] = (
                0.0 if self.args.stage == "smoke" else None)
            for name, parameter in aligner.named_parameters():
                if not parameter.requires_grad:
                    continue

                def gradient_hook(gradient, parameter_name=name):
                    self.finite(gradient, "aligner parameter gradient " + parameter_name)
                    item["parameter_gradient_observations"] += 1
                    if self.args.stage == "smoke":
                        magnitude = float(gradient.detach().abs().max().item())
                        item["maximum_absolute_parameter_gradient"] = max(
                            item["maximum_absolute_parameter_gradient"], magnitude)
                    return None

                self.handles.append(parameter.register_hook(gradient_hook))

        self.patch(cls, "__init__", init)

    def patch_registration(self, registration):
        original_entropy = registration._entropy_map

        @functools.wraps(original_entropy)
        def entropy(*args, **kwargs):
            result = original_entropy(*args, **kwargs)
            if self.active is not None:
                if "entropy_under" not in self.maps:
                    self.active["entropy_under"] = self.tensor_summary(
                        result, "under entropy", (0.0, math.log(2)))
                    self.maps["entropy_under"] = result.detach().cpu().numpy()
                else:
                    self.last_over_entropy = result.detach()
            return result

        self.patch(registration, "_entropy_map", entropy)
        original_variance = registration._compute_sahi_variance_map
        variance_signature = inspect.signature(original_variance)

        @functools.wraps(original_variance)
        def variance(*args, **kwargs):
            started = time.perf_counter()
            result = original_variance(*args, **kwargs)
            if self.active is not None:
                bound = variance_signature.bind(*args, **kwargs)
                bound.apply_defaults()
                config = bound.arguments
                output_size = int(config["output_size"])
                shape = list(result.shape)
                expected = [1, output_size, output_size, 1]
                self.active["sahi_variance"] = self.tensor_summary(
                    result, "SAHI variance", (0.0, 0.25))
                self.active["runtime"]["sahi_variance_call_wall_seconds"] = time.perf_counter() - started
                self.active["sahi_variance"]["expected_shape"] = expected
                self.active["sahi_variance"]["layout_correct"] = shape == expected
                if self.corrected:
                    self.check(shape == expected, "Corrected SAHI variance layout mismatch")
                self.maps["sahi_variance_actual_layout"] = result.detach().cpu().numpy()
                coverage = self.observation_count(config)
                self.maps["sahi_observation_count"] = coverage
                self.active["sahi_coverage"] = {
                    "patch_count": len(config["patches_with_cls"]),
                    "observed_fraction": float((coverage > 0).mean()),
                    "multiple_observer_fraction": float((coverage > 1).mean()),
                    "unobserved_variance_interpretation": "Zero is absence of variance evidence, not verified confidence",
                }
            return result

        self.patch(registration, "_compute_sahi_variance_map", variance)
        original_jacobian = registration.compute_jacobian_matrix

        @functools.wraps(original_jacobian)
        def jacobian(coords, output):
            result = original_jacobian(coords, output)
            if self.active is not None and "analytic_jacobian" not in self.active:
                shapes = [list(tensor.shape) for tensor in result]
                expected = list(coords.shape[:-1])
                self.active["analytic_jacobian"] = {
                    "coordinate_shape": list(coords.shape),
                    "component_shapes": shapes, "expected_component_shape": expected,
                    "layout_correct": all(shape == expected for shape in shapes),
                }
                if self.corrected:
                    self.check(all(shape == expected for shape in shapes),
                               "Corrected analytic Jacobian shape mismatch")
            return result

        self.patch(registration, "compute_jacobian_matrix", jacobian)
        for name in ("optimize_alignment", "optimize_alignment_prediction_consistency"):
            self.patch(registration, name, self.alignment_wrapper(getattr(registration, name)))

    def alignment_wrapper(self, original):
        source_lines, start_line = inspect.getsourcelines(original)
        backward_lines = {
            start_line + index for index, text in enumerate(source_lines)
            if text.strip() == "total_loss.backward()"
        }
        trust_fallback_lines = {
            start_line + index for index, text in enumerate(source_lines)
            if text.strip() == "if w_U.sum() < 1.0:"
        }
        signature = inspect.signature(original)

        @functools.wraps(original)
        def alignment(*args, **kwargs):
            self.check(self.active is None, "Nested alignment is not supported")
            index = len(self.report["items"])
            self.check(index < len(self.image_names), "More alignments than dataset images")
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            params = bound.arguments
            self.check(original.__name__ == "optimize_alignment_prediction_consistency",
                       "Component comparison requires the common prediction-consistency alignment path")
            self.check(params.get("return_drift") is True,
                       "Observation requires the original evaluator's return_drift option")
            alignment_parameters = {
                name: value for name, value in params.items()
                if value is None or isinstance(value, (str, bool, int, float))
            }
            for name, value in alignment_parameters.items():
                if isinstance(value, (int, float)):
                    self.check(math.isfinite(value), "Non-finite alignment parameter " + name)
            prediction_active = not (
                params["lambda_pred_start"] == 0 and params["lambda_pred_end"] == 0)
            unweighted = prediction_active and not params.get("use_sahi") and params["beta"] == 0
            component_arm = ("unweighted" if unweighted else ("uqinr" if params.get("use_sahi") else "entropy")) if prediction_active else "geometric"
            item = {
                "image": self.image_names[index], "index": index,
                "function": original.__name__, "finite": False, "completed": False,
                "steps": int(params["steps"]), "loss_history": [],
                "runtime": {
                    "alignment_call_wall_seconds": None,
                    "sahi_variance_call_wall_seconds": None,
                    "note": "Wall time includes observation and device synchronization; not an uninstrumented speed benchmark",
                },
                "alignment_parameters": alignment_parameters,
                "component_arm": component_arm,
                "prediction_consistency_active": prediction_active,
                "uncertainty_maps_used_by_objective": prediction_active and not unweighted,
                "uncertainty_usage_note": (
                    "Entropy is computed diagnostically but beta=0 disables both entropy factors; foreground mask and empty-mask fallback are preserved" if unweighted else
                    "Uncertainty weights contribute to the prediction-consistency objective" if prediction_active else
                    "Entropy/trust maps are computed but unused by the objective: prediction coefficient is zero at every step"),
            }
            self.report["items"].append(item)
            self.active = item
            self.maps = {}
            self.last_over_entropy = None
            fixed, moving = params["fixed_img"], params["moving_img"]
            self.finite(fixed, "fixed input")
            self.finite(moving, "moving input")
            fixed_before = fixed.detach().cpu().clone()
            moving_before = moving.detach().cpu().clone()
            prior_trace = sys.gettrace()
            self.check(prior_trace is None, "Unexpected pre-existing Python tracing")
            sampling_digest = hashlib.sha256()

            def trace(frame, event, arg):
                if frame.f_code is not original.__code__:
                    return None
                if event == "line" and frame.f_lineno in trust_fallback_lines:
                    initial_sum = self.scalar(frame.f_locals["w_U"].sum(), "initial under-trust sum")
                    fallback_triggered = initial_sum < 1.0
                    item["trust_fallback"] = {
                        "initial_weight_sum": initial_sum,
                        "threshold": 1.0,
                        "triggered": fallback_triggered,
                        "sahi_weight_discarded": bool(params.get("use_sahi") and fallback_triggered),
                        "note": "Observed original branch; fallback replaces weights with exp(-beta * H_U)",
                    }
                    if params.get("use_sahi"):
                        self.record_sahi_diagnostics(params, frame.f_locals, initial_sum)
                if event == "line" and frame.f_lineno in backward_lines:
                    local = frame.f_locals
                    step = int(local["i"])
                    loss = {"step": step + 1}
                    for key in ("total_loss", "loss_lncc", "loss_img", "loss_pred", "loss_smooth", "loss_fold"):
                        if key in local:
                            loss[key] = self.scalar(local[key], key)
                    coefficients = {
                        "image": float(local["lam_img"]),
                        "prediction": float(local["lam_pred"]),
                        "smoothness": float(local["lambda_smooth_current"]),
                        "fold": float(local["lambda_fold"]),
                    }
                    self.check(all(math.isfinite(value) for value in coefficients.values()),
                               "Non-finite objective coefficient")
                    sigma = float(local["current_sigma"])
                    self.check(math.isfinite(sigma), "Non-finite image blur sigma")
                    blurred = sigma > 0.5
                    criterion = local["criterion_lncc_blur" if blurred else "criterion_lncc_sharp"]
                    loss["coefficients"] = coefficients
                    loss["image_similarity"] = {
                        "sigma": sigma, "window_size": int(criterion.win),
                        "stage": "blurred" if blurred else "sharp",
                        "operation_order": "warp_then_blur",
                    }
                    contribution = self.scalar(
                        local["loss_pred"].detach() * coefficients["prediction"],
                        "weighted prediction contribution")
                    loss["weighted_prediction_contribution"] = contribution
                    if unweighted:
                        expected_mask = (local['p_U'].detach() > params['tau']).float()
                        foreground_count = int(expected_mask.sum().item())
                        fallback = foreground_count == 0
                        if fallback:
                            expected_mask = self.torch.ones_like(expected_mask)
                        self.check(self.torch.equal(local['w'].detach(), expected_mask),
                                   'Unweighted control has nonuniform or unexpected foreground weights')
                        expected_kl = (expected_mask * local['kl_per_pixel'].detach()).sum() / (expected_mask.sum() + 1e-8)
                        self.check(bool(self.torch.allclose(local['loss_pred'].detach(), expected_kl, rtol=1e-6, atol=1e-8)),
                                   'Unweighted consistency is not the masked mean KL')
                        loss['uniform_weights_verified'] = True
                        item['uniform_foreground_consistency'] = dict(
                            verified=True, foreground_pixels=foreground_count, all_pixels=expected_mask.numel(),
                            empty_foreground_fallback=fallback, entropy_coefficient=0, foreground_threshold=params['tau'])
                    if not prediction_active:
                        self.check(coefficients["prediction"] == 0.0 and contribution == 0.0,
                                   "Geometric arm has a nonzero prediction contribution")
                    idx = local["idx"]
                    self.check(idx.ndim == 1 and idx.dtype == self.torch.int64,
                               "Unexpected regularization sample index format")
                    expected_count = min(2048, fixed.shape[-2] * fixed.shape[-1])
                    self.check(idx.numel() == expected_count,
                               "Unexpected regularization coordinate sample count")
                    index_bytes = idx.detach().cpu().numpy().astype("<i8", copy=False).tobytes(order="C")
                    loss["sample_indices_count"] = idx.numel()
                    loss["sample_indices_sha256"] = hashlib.sha256(index_bytes).hexdigest()
                    sampling_digest.update(index_bytes)
                    item["loss_history"].append(loss)
                    if "w_U" in local and "trust_under" not in item:
                        item["trust_under"] = self.tensor_summary(local["w_U"], "under trust", (0, 1))
                        if "sahi_diagnostics" in item:
                            item["sahi_diagnostics"]["effective_under_weight_sum"] = self.scalar(
                                local["w_U"].sum(), "actual effective under-trust sum")
                        if self.corrected:
                            self.check(list(local["w_U"].shape) == list(local["H_U"].shape),
                                       "Corrected under-trust layout mismatch")
                        if local["w_U"].numel() <= 1024 * 1024:
                            self.maps["trust_under_actual_layout"] = local["w_U"].detach().cpu().numpy()
                    if "w" in local and step in (0, int(params["steps"]) - 1):
                        key = "trust_first" if step == 0 else "trust_last"
                        item[key] = self.tensor_summary(local["w"], key, (0, 1))
                        if self.corrected:
                            self.check(list(local["w"].shape) == list(local["H_U"].shape),
                                       "Corrected final-trust layout mismatch")
                        if local["w"].numel() <= 1024 * 1024:
                            self.maps[key + "_actual_layout"] = local["w"].detach().cpu().numpy()
                return trace

            try:
                alignment_started = time.perf_counter()
                sys.settrace(trace)
                result = original(*args, **kwargs)
            finally:
                sys.settrace(prior_trace)
            self.check(len(item["loss_history"]) == item["steps"],
                       "Did not observe every optimization step")
            item["sampling_sequence_sha256"] = sampling_digest.hexdigest()
            item["geometric_zero_prediction_verified"] = (
                all(entry["weighted_prediction_contribution"] == 0.0 for entry in item["loss_history"])
                if not prediction_active else None)
            self.check(item.get("parameter_gradient_observations", 0) > 0,
                       "No aligner parameter gradients observed")
            self.check(self.torch.equal(fixed.detach().cpu(), fixed_before),
                       "Alignment modified its fixed image input")
            self.check(self.torch.equal(moving.detach().cpu(), moving_before),
                       "Alignment modified its moving image input")
            self.check(isinstance(result, tuple) and len(result) >= 2,
                       "Missing alignment displacement return")
            warped, drift = result[0], result[1]
            self.finite(warped, "aligned moving image")
            self.finite(drift, "final displacement")
            item["runtime"]["alignment_call_wall_seconds"] = time.perf_counter() - alignment_started
            self.check(list(drift.shape) == [1, fixed.shape[-2], fixed.shape[-1], 2],
                       "Final displacement shape mismatch")
            if self.last_over_entropy is not None:
                item["entropy_over_last_observed"] = self.tensor_summary(
                    self.last_over_entropy, "over entropy", (0, math.log(2)))
                self.maps["entropy_over_last_observed"] = self.last_over_entropy.cpu().numpy()
                item["entropy_over_note"] = (
                    "Final aligned entropy" if params.get("return_entropy") else
                    "Last pre-update optimization entropy; no extra detector forward was added")
            item["alignment_inputs_unchanged"] = True
            # Plotting libraries are outside the scientific calculation. Protect
            # all RNG states in case a dependency internally uses randomness.
            python_rng = random.getstate()
            numpy_rng = self.np.random.get_state()
            torch_rng = self.torch.get_rng_state()
            cuda_rng = self.torch.cuda.get_rng_state_all() if self.torch.cuda.is_initialized() else None
            try:
                self.save_diagnostics(item, fixed_before, moving_before,
                                      warped.detach().cpu(), drift.detach().cpu())
            finally:
                random.setstate(python_rng)
                self.np.random.set_state(numpy_rng)
                self.torch.set_rng_state(torch_rng)
                if cuda_rng is not None:
                    self.torch.cuda.set_rng_state_all(cuda_rng)
            item["visualization_rng_preserved"] = True
            item["finite"] = True
            item["completed"] = True
            self.pending_detection = (item, fixed_before)
            self.active = None
            self.last_over_entropy = None
            self.maps = {}
            self.write_report()
            return result

        return alignment

    def save_diagnostics(self, item, fixed, moving, warped, drift):
        folder = self.diagnostics / Path(item["image"]).stem
        folder.mkdir(exist_ok=True)
        array = drift.numpy()[0]
        height, width = array.shape[:2]
        dy, dx = 2.0 / (height - 1), 2.0 / (width - 1)
        ux_y, ux_x = self.np.gradient(array[..., 0], dy, dx, edge_order=2)
        uy_y, uy_x = self.np.gradient(array[..., 1], dy, dx, edge_order=2)
        determinant = (1.0 + ux_x) * (1.0 + uy_y) - ux_y * uy_x
        magnitude = self.np.linalg.norm(array, axis=-1)
        self.check(bool(self.np.isfinite(determinant).all()), "Non-finite diagnostic determinant")
        self.np.savez_compressed(folder / "drift.npz", drift=array,
                                 determinant_finite_difference=determinant)
        item["displacement"] = {
            "shape": list(drift.shape), "units": "normalized sampling-grid coordinates",
            "mean_magnitude": float(magnitude.mean()), "max_magnitude": float(magnitude.max()),
            "mean_magnitude_pixels": float(magnitude.mean() * (width - 1) / 2),
        }
        item["determinant_finite_difference"] = {
            "min": float(determinant.min()), "max": float(determinant.max()),
            "mean": float(determinant.mean()),
            "negative_fraction": float((determinant < 0).mean()),
            "below_barrier_fraction": float((determinant < 0.1).mean()),
            "note": "Approximate post-hoc derivative on dense grid, independent of training Jacobian",
        }
        if self.maps:
            self.np.savez_compressed(folder / "uncertainty.npz", **self.maps)
        item["diagnostic_directory"] = str(folder)
        fig, axes = self.plt.subplots(1, 5, figsize=(20, 4))
        for axis, image, title in zip(axes[:3], (fixed, moving, warped),
                                     ("Fixed under-focus", "Moving before", "Moving aligned")):
            axis.imshow(image.numpy()[0, 0], cmap="gray")
            axis.set_title(title)
        im = axes[3].imshow(magnitude, cmap="magma")
        axes[3].set_title("Displacement (normalized)")
        fig.colorbar(im, ax=axes[3], shrink=0.7)
        im = axes[4].imshow(determinant, cmap="coolwarm", vmin=0, vmax=2)
        axes[4].set_title("Finite-difference determinant")
        fig.colorbar(im, ax=axes[4], shrink=0.7)
        for axis in axes:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(folder / "alignment_diagnostics.png", dpi=100)
        self.plt.close(fig)
        if self.maps:
            fig, axes = self.plt.subplots(1, len(self.maps), figsize=(4 * len(self.maps), 4), squeeze=False)
            for axis, (name, value) in zip(axes[0], self.maps.items()):
                spatial = value.squeeze()
                if spatial.ndim != 2:
                    axis.text(0.5, 0.5, "Stored shape: %r" % (value.shape,), ha="center")
                else:
                    im = axis.imshow(spatial, cmap="viridis")
                    fig.colorbar(im, ax=axis, shrink=0.7)
                title = name.replace("_", " ")
                if name == "sahi_variance_actual_layout" and not item["sahi_variance"]["layout_correct"]:
                    title = "INVALID LAYOUT diagnostic\nNot a valid spatial UQ map"
                axis.set_title(title, fontsize=8)
                axis.axis("off")
            if not item["uncertainty_maps_used_by_objective"]:
                fig.suptitle(item['component_arm']+": entropy maps are diagnostic and do not weight the objective", fontsize=10)
            fig.tight_layout()
            fig.savefig(folder / "uncertainty_diagnostics.png", dpi=100)
            self.plt.close(fig)
        if self.args.stage == "smoke":
            fig, axis = self.plt.subplots(figsize=(8, 4))
            for key in ("total_loss", "loss_lncc", "loss_img", "loss_pred", "loss_smooth", "loss_fold"):
                values = [(entry["step"], entry[key]) for entry in item["loss_history"] if key in entry]
                if values:
                    axis.plot([value[0] for value in values], [value[1] for value in values], label=key)
            axis.set_xlabel("Optimization step")
            axis.set_ylabel("Observed scalar value")
            axis.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(folder / "loss_history.png", dpi=120)
            self.plt.close(fig)

    def finalize(self, succeeded):
        try:
            for detector, record in self.detectors:
                if "state_sha256_before" in record:
                    record["state_sha256_after"] = self.state_hash(detector)
                    record["unchanged"] = record["state_sha256_before"] == record["state_sha256_after"]
                    self.check(record["unchanged"], "Detector state changed: " + record["role"])
            if succeeded:
                self.check(len(self.report["items"]) == len(self.image_names) and bool(self.image_names),
                           "Not every requested image received an alignment")
                for item in self.report["items"]:
                    self.check(item.get("detector_predictions_finite", False),
                               "Final detection was not observed for " + item["image"])
                    item["frozen_detectors"] = all(record.get("unchanged", False)
                                                     for _, record in self.detectors)
                self.check(all(record.get("unchanged", False) for _, record in self.detectors),
                           "Incomplete frozen-detector verification")
                for name, record in self.report["imports"].items():
                    self.check(file_hash(record["path"]) == record["sha256"],
                               "Copied source changed during evaluation: " + name)
                self.check(file_hash(__file__) == self.report["observer"]["sha256"],
                           "Observer helper changed during evaluation")
                self.report["completed"] = True
                self.report["passed"] = not self.report["failures"]
        finally:
            self.write_report()
            for handle in self.handles:
                handle.remove()
            for owner, name, original in reversed(self.patches):
                setattr(owner, name, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stage", choices=("smoke", "full"), required=True)
    parser.add_argument("--image-name", help="Smoke-only pair filename; defaults to image_1.png")
    parser.add_argument("evaluator_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.image_name is not None and args.stage != "smoke":
        parser.error("--image-name is allowed only with --stage smoke")
    argv = args.evaluator_argv
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv or argv[0] not in ("eval.py", "eval_focal.py"):
        parser.error("Expected -- eval.py|eval_focal.py ORIGINAL_ARGUMENTS")
    observer = Observer(args, argv)
    succeeded = False
    try:
        observer.install()
        evaluator = observer.src / argv[0]
        observer.report["evaluator"] = {"path": str(evaluator), "sha256": file_hash(evaluator)}
        sys.argv = list(argv)
        try:
            runpy.run_path(str(evaluator), run_name="__main__")
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
        succeeded = True
    except BaseException as error:
        observer.report["failures"].append("%s: %s" % (type(error).__name__, error))
        observer.report["exception_traceback"] = traceback.format_exc()
        raise
    finally:
        observer.finalize(succeeded)
    print("Observation passed: %s" % (observer.output / "observation.json"))


if __name__ == "__main__":
    main()
