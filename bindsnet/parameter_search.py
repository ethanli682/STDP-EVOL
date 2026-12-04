"""Coordinate bisection for staged neuron calibration (no GA dependencies).

Each axis costs O(log(number of discrete values)) evaluations provided its
measured response is monotonic and brackets the target. This is NOT a global
optimizer for arbitrary, non-monotonic multi-parameter fitness landscapes.
"""
import copy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile


@dataclass(frozen=True)
class Axis:
    name: str
    low: float
    high: float
    step: float
    metric: str
    target: float
    tolerance: float

    @property
    def size(self):
        return int(round((self.high - self.low) / self.step)) + 1

    def value(self, index):
        return float(Decimal(str(self.low)) + index * Decimal(str(self.step)))


def bounds(spec):
    try:
        start, stop, step = map(Decimal, spec.split(":"))
    except (ValueError, InvalidOperation) as exc:
        raise ValueError("Bounds must be START:STOP:STEP") from exc
    if not all(v.is_finite() for v in (start, stop, step)) or step <= 0 or start > stop:
        raise ValueError("Bounds require finite START <= STOP and STEP > 0")
    if (stop - start) / step != ((stop - start) / step).to_integral_value():
        raise ValueError("STOP must align with START and STEP")
    return float(start), float(stop), float(step)


def bisect_axis(params, axis, evaluate):
    """Search a response crossing, retaining every tested point for comparison.

    `evaluate` accepts a complete parameter dict and returns a record with
    `params` and `metrics`. It may raise to exit once a validated stage passes.
    A missing bracket or observed monotonicity violation is logged explicitly.
    """
    samples = {}
    def sample(index):
        if index not in samples:
            candidate = dict(params, **{axis.name: axis.value(index)})
            samples[index] = evaluate(candidate)
        return samples[index]
    def response(index):
        return samples[index]["metrics"][axis.metric]
    lo, hi = 0, axis.size - 1
    sample(lo)
    sample(hi)
    sample((lo + hi) // 2)
    increasing = response(hi) >= response(lo)
    eps = max(1e-7, axis.tolerance * 0.1)
    while lo <= hi:
        ordered = sorted(samples)
        if any((response(b) - response(a)) * (1 if increasing else -1) < -eps
               for a, b in zip(ordered, ordered[1:])):
            logging.warning("NON_MONOTONIC axis=%s metric=%s; stopping this axis (no binary-search guarantee)",
                            axis.name, axis.metric)
            break
        if not min(response(0), response(axis.size - 1)) <= axis.target <= max(response(0), response(axis.size - 1)):
            logging.warning("UNBRACKETED axis=%s target=%g endpoint_responses=%g,%g; retaining closest tested point",
                            axis.name, axis.target, response(0), response(axis.size - 1))
            break
        mid = (lo + hi) // 2
        sample(mid)
        value = response(mid)
        if abs(value - axis.target) <= axis.tolerance:
            break
        if (value < axis.target) == increasing:
            lo = mid + 1
        else:
            hi = mid - 1
    return min(samples.values(), key=lambda r: (
        abs(r["metrics"][axis.metric] - axis.target), -r["metrics"]["fitness"]))


def acceptable(metrics, config):
    return (abs(metrics["active_fraction"] - .5) <= config["active_tolerance"]
            and abs(metrics["mean_spikes_active"] - config["target_spikes"]) <= config["spike_tolerance"]
            and metrics["fitness"] >= config["min_fitness"])


def atomic_json(path, value):
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".json")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class StagePassed(Exception):
    def __init__(self, record):
        self.record = record


class SearchPaused(Exception):
    pass


def calibrate(stages, baseline, config, evaluate, directory, resume=False,
              max_evaluations=None, should_stop=lambda: False):
    """Lock stages in order. Cache deterministic evaluations for safe resumption."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "checkpoint.json"
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if checkpoint.exists():
        if not resume:
            raise ValueError("Output directory already has a checkpoint; use --resume or a new directory")
        state = json.loads(checkpoint.read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("Configuration changed; use a new output directory")
    elif resume:
        raise ValueError("No checkpoint to resume")
    else:
        state = dict(fingerprint=fingerprint, params=dict(baseline), locked=[],
                     cache={}, best={}, status="running", evaluations=0)
        atomic_json(checkpoint, state)
        atomic_json(directory / "config.json", config)
    used = 0
    def save():
        atomic_json(checkpoint, state)
    def measure(params, layer, phase):
        nonlocal used
        # 0 and 0.0 are the same parameter, not separate cached evaluations.
        params = {key: float(value) for key, value in params.items()}
        key = json.dumps([layer, phase, params], sort_keys=True)
        if key in state["cache"]:
            return state["cache"][key]
        if should_stop() or (max_evaluations is not None and used >= max_evaluations):
            raise SearchPaused()
        metrics = evaluate(params, layer, phase)
        for name in ("fitness", "active_fraction", "mean_spikes_active", "mean_spikes_all"):
            if not math.isfinite(metrics[name]):
                raise ValueError(f"Non-finite {name} in {layer} {phase}")
        record = dict(layer=layer, phase=phase, params=dict(params), metrics=metrics)
        used += 1
        state["evaluations"] += 1
        state["cache"][key] = record
        with (directory / "evaluations.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        logging.info("layer=%s phase=%s fitness=%.6f active=%.2f%% active_mean=%.4f all_mean=%.4f params=%s",
                     layer, phase, metrics["fitness"], 100 * metrics["active_fraction"],
                     metrics["mean_spikes_active"], metrics["mean_spikes_all"], json.dumps(params, sort_keys=True))
        if phase == "search" and (layer not in state["best"] or
                metrics["fitness"] > state["best"][layer]["metrics"]["fitness"]):
            state["best"][layer] = copy.deepcopy(record)
            atomic_json(directory / "best_candidates.json", state["best"])
        save()
        return record
    try:
        for layer, axes in stages[len(state["locked"]):]:
            params = dict(state["params"])
            logging.info("STAGE %s: coordinate bisection; locked=%s", layer, [r["layer"] for r in state["locked"]])
            def candidate(values):
                result = measure(values, layer, "search")
                if acceptable(result["metrics"], config):
                    validation = measure(values, layer, "validation")
                    if acceptable(validation["metrics"], config):
                        raise StagePassed(validation)
                return result
            try:
                seen = set()
                for _ in range(config["search_passes"]):
                    signature = json.dumps(params, sort_keys=True)
                    if signature in seen:
                        logging.warning("Coordinate search cycled for %s", layer)
                        break
                    seen.add(signature)
                    candidate(params)
                    for axis in axes:
                        if should_stop():
                            raise SearchPaused()
                        params = bisect_axis(params, axis, candidate)["params"]
                    candidate(params)
            except StagePassed as passed:
                keys = [axis.name for axis in axes]
                state["params"].update({key: passed.record["params"][key] for key in keys})
                state["locked"].append(passed.record)
                save()
                atomic_json(directory / "locked_parameters.json", dict(
                    params=state["params"], stages=state["locked"], complete=False))
                logging.info("LOCKED %s: %s", layer, json.dumps({k: state["params"][k] for k in keys}))
                continue
            state["status"] = "target_not_reached"
            save()
            logging.error("%s did not reach validated targets; later layers were not started. See best_candidates.json", layer)
            return 2
        # Downstream tuning must not have invalidated any locked layer.
        for layer, _ in stages:
            if not acceptable(measure(state["params"], layer, "validation")["metrics"], config):
                state["status"] = "final_validation_failed"
                save()
                return 2
        state["status"] = "complete"
        save()
        atomic_json(directory / "locked_parameters.json", dict(
            params=state["params"], stages=state["locked"], complete=True))
        logging.info("COMPLETE: %s", directory / "locked_parameters.json")
        return 0
    except SearchPaused:
        state["status"] = "interrupted" if should_stop() else "evaluation_budget"
        save()
        logging.info("Paused safely; use --resume to continue using cached evaluations")
        return 130 if should_stop() else 0
