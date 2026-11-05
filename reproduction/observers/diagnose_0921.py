#!/usr/bin/env python3
"""Run the frozen evaluator/observer with first-failure-only numerical evidence.

CLI and scientific execution are delegated to the frozen observer. Existing helper
return locals are retained by temporary Python profiling; no new forward pass,
random draw, loss, gradient, optimizer operation, or scientific edit is introduced.
Statistics are calculated only after the frozen observer detects a nonfinite value.
"""

import functools
import importlib.util
import inspect
import math
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True
CONTINUATION = Path(__file__).resolve().parent
EXPERIMENT = CONTINUATION.parent
FROZEN_PATH = CONTINUATION / "observe_0921.py"
_spec = importlib.util.spec_from_file_location("sahi_frozen_observer", FROZEN_PATH)
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)


def json_number(value):
    """Represent nonfinite numbers as strings in otherwise strict JSON."""
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if value == math.inf:
        return "+Infinity"
    if value == -math.inf:
        return "-Infinity"
    return value


class DiagnosticObserver(frozen.Observer):
    def __init__(self, args, evaluator_argv):
        output = Path(args.output_dir).resolve()
        if not frozen.inside(output, Path(args.variant_dir).resolve()):
            raise ValueError("Diagnostic output must remain inside continuation_20260920")
        if any((output / name).exists() for name in ("observation.json", "first_failure.json")):
            raise ValueError("Diagnostic attempt already contains an observation or first failure")
        self._first_failure_captured = False
        self._helper_locals = {}
        self._alignment_codes = set()
        super().__init__(args, evaluator_argv)
        self.report["diagnostic_recorder"] = {
            "path": str(Path(__file__).resolve()),
            "sha256": frozen.file_hash(__file__),
            "frozen_observer_path": str(FROZEN_PATH),
            "frozen_observer_sha256": frozen.file_hash(FROZEN_PATH),
            "failure_record": None,
            "policy": {
                "extra_model_calls": 0,
                "extra_random_draws": 0,
                "scientific_source_edits": 0,
                "full_dataset_order": "Unchanged frozen observer/evaluator order",
                "helper_capture": "Detached existing return locals retained until total-loss check; no graph retention or helper recomputation",
                "summary_timing": "Only after the original observer detects nonfinite",
                "failure_handling": "Save first event then preserve the original abort",
            },
        }
        self.write_report()

    def _alignment_frame(self, start):
        frame = start
        while frame is not None:
            if frame.f_code in self._alignment_codes:
                return frame
            frame = frame.f_back
        return None

    def _retain_helper(self, original, name):
        """Observe a helper's actual return without replacing its computation."""
        code = original.__code__

        @functools.wraps(original)
        def observed(*args, **kwargs):
            # Release the previous graph before this helper's next computation.
            self._helper_locals.pop(name, None)
            prior_profile = sys.getprofile()

            def profile(frame, event, value):
                if event == "return" and frame.f_code is code:
                    alignment = self._alignment_frame(frame)
                    local_values = {
                        key: self._detach_value(obj) for key, obj in frame.f_locals.items()
                        if self.torch.is_tensor(obj) or obj is None
                        or isinstance(obj, (bool, int, float, str))
                    }
                    local_values["return_value"] = self._detach_value(value)
                    self._helper_locals[name] = {
                        "function": original.__qualname__,
                        "source": str(Path(code.co_filename).resolve()),
                        "return_line": frame.f_lineno,
                        "image": self.active.get("image") if self.active else None,
                        "step": int(alignment.f_locals["i"]) + 1
                        if alignment is not None and "i" in alignment.f_locals else None,
                        "locals": local_values,
                    }
                if prior_profile is not None:
                    prior_profile(frame, event, value)

            sys.setprofile(profile)
            try:
                return original(*args, **kwargs)
            finally:
                sys.setprofile(prior_profile)

        return observed

    def _detach_value(self, value):
        if self.torch.is_tensor(value):
            return value.detach()
        if isinstance(value, (list, tuple)):
            return type(value)(self._detach_value(item) for item in value)
        return value

    def scalar(self, tensor, label):
        value = super().scalar(tensor, label)
        if label == "total_loss":
            # Successful check: release even detached storage before backward/update.
            self._helper_locals.clear()
        return value

    def alignment_wrapper(self, original):
        baseline = super().alignment_wrapper(original)

        @functools.wraps(baseline)
        def alignment(*args, **kwargs):
            self._helper_locals.clear()
            try:
                return baseline(*args, **kwargs)
            finally:
                self._helper_locals.clear()

        return alignment

    def patch_registration(self, registration):
        self._alignment_codes = {
            registration.optimize_alignment.__code__,
            registration.optimize_alignment_prediction_consistency.__code__,
        }
        super().patch_registration(registration)
        for owner, attr, name in (
            (registration.LocalNormalizedCrossCorrelation, "forward", "lncc"),
            (registration, "_kl_bern_bern", "kl"),
            (registration, "compute_elastic_loss", "elastic"),
        ):
            self.patch(owner, attr, self._retain_helper(getattr(owner, attr), name))

    def _summarize_tensor(self, tensor):
        # Deliberately bypass frozen finite() / scalar(): evidence may be nonfinite.
        array = tensor.detach().to(device="cpu", dtype=self.torch.float64).numpy()
        finite = self.np.isfinite(array)
        finite_values = array[finite]
        result = {
            "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "device": str(tensor.device), "requires_grad": bool(tensor.requires_grad),
            "count": int(array.size), "finite_count": int(finite.sum()),
            "all_finite": bool(finite.all()),
            "nan_count": int(self.np.isnan(array).sum()),
            "positive_infinity_count": int(self.np.isposinf(array).sum()),
            "negative_infinity_count": int(self.np.isneginf(array).sum()),
            "finite_min": json_number(finite_values.min()) if finite_values.size else None,
            "finite_max": json_number(finite_values.max()) if finite_values.size else None,
            "finite_mean": json_number(finite_values.mean()) if finite_values.size else None,
            "finite_negative_count": int((finite_values < 0).sum()),
            "finite_zero_count": int((finite_values == 0).sum()),
            "finite_above_one_count": int((finite_values > 1).sum()),
            "first_nonfinite_indices": self.np.argwhere(~finite)[:8].tolist(),
        }
        if array.size == 1:
            result["value"] = json_number(array.reshape(-1)[0])
        return result

    def _summarize_value(self, value):
        if self.torch.is_tensor(value):
            return self._summarize_tensor(value)
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            return json_number(value)
        if isinstance(value, (tuple, list)):
            return [self._summarize_value(item) for item in value]
        return {"unrecorded_type": type(value).__name__}

    def _capture_first_failure(self, message):
        frame = inspect.currentframe()
        try:
            alignment = self._alignment_frame(frame)
            local = dict(alignment.f_locals) if alignment is not None else {}
            active = self.active or {}
            record = {
                "schema_version": 1,
                "failure": message,
                "image": active.get("image"),
                "image_index": active.get("index"),
                "step": int(local["i"]) + 1 if "i" in local else None,
                "source_location": {
                    "path": str(Path(alignment.f_code.co_filename).resolve()),
                    "line": alignment.f_lineno,
                    "function": alignment.f_code.co_name,
                } if alignment is not None else None,
                "evaluator_argv": self.report.get("evaluator_argv"),
                "dataset_image_order": list(self.image_names),
                "last_completed_loss_step": active.get("loss_history", [])[-1:][0]
                if active.get("loss_history") else None,
                "observed_parameter_gradients_before_failure": active.get("parameter_gradient_observations"),
                "initial_aligner_sha256": active.get("initial_aligner_sha256"),
                "source_hash": self.report.get("imports", {}).get("registration", {}).get("sha256"),
                "diagnostic_recorder": self.report["diagnostic_recorder"],
                "alignment_locals": {},
                "latest_helper_returns": {},
                "capture_errors": [],
                "interpretation_limit": (
                    "Captured at the first observer failure; summaries do not establish temporal "
                    "ordering among earlier helper computations. Helper image/step fields identify freshness. "
                    "Original abort is preserved; no repair, skip, or fallback is added."),
            }
            for name, value in local.items():
                if self.torch.is_tensor(value) or value is None or isinstance(value, (bool, int, float, str)):
                    try:
                        record["alignment_locals"][name] = self._summarize_value(value)
                    except Exception as error:
                        record["capture_errors"].append("alignment %s: %s" % (name, error))
            for name, info in self._helper_locals.items():
                summary = {key: value for key, value in info.items() if key != "locals"}
                summary["locals"] = {}
                for key, value in info["locals"].items():
                    try:
                        summary["locals"][key] = self._summarize_value(value)
                    except Exception as error:
                        record["capture_errors"].append("helper %s.%s: %s" % (name, key, error))
                record["latest_helper_returns"][name] = summary
            aligner = local.get("aligner")
            if aligner is not None:
                record["aligner_parameters"] = {
                    name: self._summarize_tensor(parameter)
                    for name, parameter in aligner.named_parameters()
                }
                record["aligner_parameter_gradients"] = {
                    name: self._summarize_tensor(parameter.grad) if parameter.grad is not None else None
                    for name, parameter in aligner.named_parameters()
                }
            optimizer = local.get("optimizer")
            if optimizer is not None and aligner is not None:
                record["optimizer_state"] = {
                    name: {key: self._summarize_value(value) for key, value in optimizer.state.get(parameter, {}).items()}
                    for name, parameter in aligner.named_parameters()
                }
            # Refuse to overwrite an earlier failure, including one from another process.
            path = self.output / "first_failure.json"
            if path.exists():
                raise FileExistsError("First failure already exists: %s" % path)
            frozen.atomic_json(path, record)
            self.report["diagnostic_recorder"]["failure_record"] = str(path)
        finally:
            del frame

    def fail(self, message):
        if message.startswith("Non-finite ") and not self._first_failure_captured:
            self._first_failure_captured = True
            try:
                self._capture_first_failure(message)
            except Exception:
                self.report.setdefault("diagnostic_recorder", {})["capture_error"] = traceback.format_exc()
            finally:
                self._helper_locals.clear()
        # The original exception and original stopping behavior are intentional.
        return super().fail(message)

    def finalize(self, succeeded):
        try:
            super().finalize(succeeded)
        finally:
            self._helper_locals.clear()


def main():
    frozen.Observer = DiagnosticObserver
    frozen.main()


if __name__ == "__main__":
    main()
