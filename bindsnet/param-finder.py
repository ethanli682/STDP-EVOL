#!/usr/bin/env python3
"""Standalone staged activity calibration, independent of Para-HADES.

Example (from the repository root):
    python -u bindsnet/param-finder.py --output runs/calibration
    python -u bindsnet/param-finder.py --output runs/calibration --resume
    python bindsnet/param-finder.py --dry-run --grid s_gc_pc1=2:6:0.5

The Cartesian products below are nested grid searches, not an evolutionary
algorithm. Defaults: scaler steps 0.5, trace/decay 20:100:20 ms. Override a stage
axis using --grid NAME=START:STOP:STEP or NAME=VALUE,VALUE,... .

Calibration replays fixed position pairs rather than moving an agent: every
candidate sees identical input spikes; target input is always enabled. Parameters
are locked in order PC_A -> PC_T -> AC -> MC. Learning is disabled throughout.
Trace time constants are searched as requested, but cannot affect firing in
this frozen LIF network. Checkpoints resume at the next unevaluated candidate.
"""

import argparse
import copy
import csv
import fcntl
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
from decimal import Decimal

# Support `python /absolute/path/bindsnet/param-finder.py` from any directory.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGES = (
    ("PC_A", ("s_gc_pc1", "pc_a_tc_trace", "pc_a_tc_decay")),
    ("PC_T", ("s_gc_pc2", "pc_t_tc_trace", "pc_t_tc_decay")),
    ("AC", ("s_pc_ac1", "s_pc_ac2", "s_inhib_ac")),
    ("MC", ("s_ac_mc", "s_inhib_mc")),
)
BASELINE = {
    "s_gc_pc1": 1.0, "s_gc_pc2": 1.0, "s_pc_ac1": 1.0,
    "s_pc_ac2": 1.0, "s_ac_mc": 1.0, "s_inhib_ac": 1.0,
    "s_inhib_mc": -1.0, "pc_a_tc_trace": 20.0, "pc_t_tc_trace": 20.0,
    "pc_a_tc_decay": 20.0, "pc_t_tc_decay": 20.0,
}


def values(spec):
    """Parse explicit values or an inclusive, regularly spaced decimal range."""
    if ":" in spec:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError("Ranges must be START:STOP:STEP")
        start, stop, step = map(Decimal, parts)
        if not all(x.is_finite() for x in (start, stop, step)) or step <= 0 or stop < start:
            raise ValueError("Range requires finite START <= STOP and positive STEP")
        steps = (stop - start) / step
        if steps != steps.to_integral_value():
            raise ValueError("STOP must be reachable from START in whole STEP increments")
        result = [float(start + i * step) for i in range(int(steps) + 1)]
    else:
        result = [float(x) for x in spec.split(",")]
    if not result or not all(math.isfinite(x) for x in result):
        raise ValueError("Grid values must be finite and nonempty")
    return list(dict.fromkeys(result))


def make_config(args):
    grids = {k: values(args.scaler_grid) for k in BASELINE if k.startswith("s_")}
    grids["s_inhib_mc"] = values(args.motor_inhibition_grid)
    for layer in ("pc_a", "pc_t"):
        grids[layer + "_tc_trace"] = values(args.trace_grid)
        grids[layer + "_tc_decay"] = values(args.decay_grid)
    for override in args.grid:
        key, spec = override.split("=", 1)
        if key not in grids:
            raise ValueError(f"Unknown parameter {key!r}; choose from {', '.join(grids)}")
        grids[key] = values(spec)
    for key, grid in grids.items():
        if "tc_" in key and min(grid) <= 0:
            raise ValueError(f"{key} must be positive")
        if key.startswith("s_") and key != "s_inhib_mc" and min(grid) < 0:
            raise ValueError(f"{key} must be nonnegative")
        if key == "s_inhib_mc" and max(grid) > 0:
            raise ValueError("s_inhib_mc must be nonpositive for opponent inhibition")
    for key in ("n_pc", "n_ac", "mc_pop", "dim", "windows", "validation_windows", "threads"):
        if getattr(args, key) <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("dt", "window_ms", "target_spikes", "gc_max_rate"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if args.window_ms / args.dt < 1 or not math.isclose(args.window_ms / args.dt, round(args.window_ms / args.dt)):
        raise ValueError("window_ms must be a positive whole number of timesteps")
    if not 0 < args.target_active < 1:
        raise ValueError("target_active must be strictly between 0 and 1")
    if not 0 <= args.active_tolerance < min(args.target_active, 1 - args.target_active):
        raise ValueError("active_tolerance must keep the acceptable band inside (0, 1)")
    if not 0 <= args.spike_tolerance < args.target_spikes or not 0 <= args.min_fitness <= 1:
        raise ValueError("Require 0 <= spike_tolerance < target_spikes and 0 <= min_fitness <= 1")
    if not math.isfinite(args.pc_threshold) or args.pc_threshold <= -64:
        raise ValueError("pc_threshold must exceed the resting voltage (-64) to avoid spontaneous firing")
    if args.max_evaluations is not None and args.max_evaluations <= 0:
        raise ValueError("max_evaluations must be positive")
    keys = ("n_pc", "n_ac", "mc_pop", "dim", "dt", "window_ms", "windows",
            "validation_windows", "seed", "device", "target_spikes", "target_active",
            "active_tolerance", "spike_tolerance", "min_fitness", "pc_threshold", "gc_max_rate")
    config = {key: getattr(args, key) for key in keys}
    config.update(grids=grids, schema=1)
    return config


def atomic_json(path, data):
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".json")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def score_counts(counts, config):
    """counts is [independent decision windows, neurons]; score per window."""
    import torch
    counts = counts.float()
    active = counts > 0
    number = active.sum(1)
    fractions = active.float().mean(1)
    participation = (1 - (fractions - config["target_active"]).abs()
                     / max(config["target_active"], 1 - config["target_active"])).clamp(0, 1)
    quality_per_neuron = 1 - ((counts - config["target_spikes"]) / config["target_spikes"]).square()
    quality = ((quality_per_neuron * active).sum(1) / number.clamp(min=1)).clamp(0, 1)
    fitness = participation * quality
    active_counts = counts[active]
    return {
        "fitness": fitness.mean().item(),
        "active_fraction": fractions.mean().item(),
        "active_percent": 100 * fractions.mean().item(),
        "active_mean": active_counts.mean().item() if active_counts.numel() else 0.0,
        "all_neuron_mean": counts.mean().item(),
        "active_rmse": ((active_counts - config["target_spikes"]).square().mean().sqrt().item()
                        if active_counts.numel() else config["target_spikes"]),
        "participation_score": participation.mean().item(),
        "count_score": quality.mean().item(), "windows": counts.shape[0],
    }


def acceptable(metrics, config):
    return (abs(metrics["active_fraction"] - config["target_active"]) <= config["active_tolerance"]
            and abs(metrics["active_mean"] - config["target_spikes"]) <= config["spike_tolerance"]
            and metrics["fitness"] >= config["min_fitness"])


def grid_candidate(config, stage_index, index, locked):
    """Mixed-radix indexing of the nested loops permits O(1) resume skipping."""
    _, keys = STAGES[stage_index]
    sizes = [len(config["grids"][key]) for key in keys]
    if not 0 <= index < math.prod(sizes):
        raise IndexError(index)
    coordinates = []
    for size in reversed(sizes):
        index, coordinate = divmod(index, size)
        coordinates.append(coordinate)
    candidate = dict(locked)
    candidate.update({key: config["grids"][key][coordinate]
                      for key, coordinate in zip(keys, reversed(coordinates))})
    return candidate


class Evaluator:
    """Frozen BindsNET network and common seeded inputs; no task/GA imports."""

    def __init__(self, config, threads):
        import numpy as np
        import torch
        self.config, self.torch = config, torch
        torch.set_num_threads(threads)
        if config["device"] == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        self.device = config["device"]
        dim = config["dim"]
        coords = np.array(list(itertools.product(range(dim), repeat=2)), dtype=np.float32)
        world = coords - (dim - 1) / 2
        extent = dim / 2
        fields = []
        # Same four scales, six rotations and 4x4 phases as the dot-tracing SNN.
        for spacing in (5, 7, 11, 13):
            sigma = spacing / 6
            b1 = spacing * np.array([1., 0.])
            b2 = spacing * np.array([.5, np.sqrt(3) / 2])
            limit = int(np.ceil(2 * extent / spacing)) + 2
            ij = np.array(list(itertools.product(range(-limit, limit + 1), repeat=2)), dtype=np.float32)
            lattice = ij[:, :1] * b1 + ij[:, 1:] * b2
            for rotation in range(6):
                angle = np.pi * rotation / 7
                matrix = np.array([[np.cos(angle), -np.sin(angle)],
                                   [np.sin(angle), np.cos(angle)]], dtype=np.float32)
                rotated = lattice @ matrix.T
                for a, b in itertools.product(range(4), repeat=2):
                    points = rotated + a / 4 * b1 + b / 4 * b2
                    points = points[(np.abs(points) <= extent + spacing).all(1)]
                    distances = ((world[:, None] - points[None]) ** 2).sum(-1)
                    field = np.exp(-distances.min(1) / (2 * sigma ** 2))
                    field[field < .01] = 0
                    fields.append(field.astype(np.float32))
        grid = torch.from_numpy(np.stack(fields, axis=1))
        grid = (grid / grid.max(0).values.clamp(min=1e-12)).clamp(0, 1)
        self.n_gc = grid.shape[1]
        self.inputs = {}
        from bindsnet.encoding import poisson
        for phase, windows, offset in (("search", config["windows"], 100),
                                       ("validation", config["validation_windows"], 200)):
            rng = np.random.default_rng(config["seed"] + offset)
            self.inputs[phase] = {}
            for index, layer in enumerate(("GC_A", "GC_T")):
                positions = rng.integers(0, dim * dim, windows)
                rates = grid[positions] * config["gc_max_rate"]
                # This CPU input bank is generated once and reused verbatim.
                torch.manual_seed(config["seed"] + offset + index)
                self.inputs[phase][layer] = poisson(rates, config["window_ms"], config["dt"]).to(self.device)
        self.weights = self._base_weights()

    def _base_weights(self):
        torch, c = self.torch, self.config
        n_gc, n_pc, n_ac, n_mc = self.n_gc, c["n_pc"], c["n_ac"], 5 * c["mc_pop"]
        weight_rng = torch.Generator().manual_seed(c["seed"] + 29)
        agent_rng = torch.Generator().manual_seed(c["seed"] + 20)
        target_rng = torch.Generator().manual_seed(c["seed"] + 23)
        result = {}
        for suffix, generator in (("a", agent_rng), ("t", target_rng)):
            mask = (torch.rand(n_gc, n_pc, generator=generator) < .4).float()
            result["gc_pc_" + suffix] = mask * torch.rand(n_gc, n_pc, generator=weight_rng)
            result["gc_pc_" + suffix] /= mask.sum(0).mean().clamp(min=1).sqrt()
        for suffix, generator in (("a", agent_rng), ("t", target_rng)):
            mask = (torch.rand(n_pc, n_ac, generator=generator) < .6).float()
            result["pc_ac_" + suffix] = mask * torch.rand(n_pc, n_ac, generator=weight_rng) / math.sqrt(2 * n_pc)
        result["rec"] = torch.randn(n_ac, n_ac, generator=weight_rng)
        result["rec"].fill_diagonal_(0)
        motor_rng = torch.Generator().manual_seed(c["seed"] + 4)
        result["ac_mc"] = (torch.rand(n_ac, n_mc, generator=motor_rng) < .7).float() * .3
        opponent_rng = torch.Generator().manual_seed(c["seed"] + 13)
        result["mc_opp"] = torch.zeros(n_mc, n_mc)
        for a, b in ((1, 3), (2, 4)):
            sa = slice(a * c["mc_pop"], (a + 1) * c["mc_pop"])
            sb = slice(b * c["mc_pop"], (b + 1) * c["mc_pop"])
            result["mc_opp"][sa, sb] = torch.rand(c["mc_pop"], c["mc_pop"], generator=opponent_rng)
            result["mc_opp"][sb, sa] = torch.rand(c["mc_pop"], c["mc_pop"], generator=opponent_rng)
        return {key: value.to(self.device) for key, value in result.items()}

    def network(self, params, stage_index, batch):
        from bindsnet.network import Network
        from bindsnet.network.nodes import Input, LIFNodes
        from bindsnet.network.topology import Connection
        from bindsnet.network.monitors import Monitor
        c = self.config
        net = Network(dt=c["dt"], batch_size=batch, learning=False)
        for suffix in ("a", "t"):
            layer = "PC_" + suffix.upper()
            if stage_index < 2 and layer != STAGES[stage_index][0]:
                continue
            source = "GC_" + suffix.upper()
            net.add_layer(Input(n=self.n_gc), name=source)
            net.add_layer(LIFNodes(n=c["n_pc"], traces=True, rest=-64., reset=-70.,
                                  thresh=c["pc_threshold"], refrac=1.,
                                  tc_trace=params[f"pc_{suffix}_tc_trace"],
                                  tc_decay=params[f"pc_{suffix}_tc_decay"], lbound=-80.), name=layer)
            net.add_connection(Connection(net.layers[source], net.layers[layer],
                w=self.weights["gc_pc_" + suffix] * params["s_gc_pc1" if suffix == "a" else "s_gc_pc2"]), source, layer)
        if stage_index >= 2:
            net.add_layer(LIFNodes(n=c["n_ac"], traces=True, rest=-64., reset=-70.,
                                  thresh=-62., refrac=1., tc_decay=20., tc_trace=20., lbound=-80.), name="AC")
            for layer, suffix, scale in (("PC_A", "a", "s_pc_ac1"), ("PC_T", "t", "s_pc_ac2")):
                net.add_connection(Connection(net.layers[layer], net.layers["AC"],
                    w=self.weights["pc_ac_" + suffix] * params[scale]), layer, "AC")
            net.add_connection(Connection(net.layers["AC"], net.layers["AC"],
                w=self.weights["rec"] * params["s_inhib_ac"]), "AC", "AC")
        if stage_index >= 3:
            net.add_layer(LIFNodes(n=5 * c["mc_pop"], traces=True, rest=-64., reset=-64.,
                                  thresh=-62., refrac=0., tc_decay=20., tc_trace=20., lbound=-80.), name="MC")
            net.add_connection(Connection(net.layers["AC"], net.layers["MC"],
                w=self.weights["ac_mc"] * params["s_ac_mc"]), "AC", "MC")
            net.add_connection(Connection(net.layers["MC"], net.layers["MC"],
                w=self.weights["mc_opp"] * params["s_inhib_mc"]), "MC", "MC")
        ticks = round(c["window_ms"] / c["dt"])
        for layer in ("PC_A", "PC_T", "AC", "MC"):
            if layer in net.layers:
                net.add_monitor(Monitor(net.layers[layer], ["s"], time=ticks, device=self.device), name=layer)
        return net.to(self.device)

    def evaluate(self, params, stage_index, phase="search"):
        import torch
        inputs = self.inputs[phase]
        batch = next(iter(inputs.values())).shape[1]
        net = self.network(params, stage_index, batch)
        with torch.inference_mode():
            net.run({key: value.clone() for key, value in inputs.items() if key in net.layers},
                    time=self.config["window_ms"])
            return {layer: score_counts(monitor.get("s").sum(0).reshape(batch, -1), self.config)
                    for layer, monitor in net.monitors.items()}


def append_record(directory, record):
    with (directory / "evaluations.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    path = directory / "evaluations.csv"
    exists = path.exists()
    keys = ("stage", "index", "phase", "fitness", "active_percent", "active_mean",
            "all_neuron_mean", "active_rmse", "accepted", "params")
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        if not exists:
            writer.writeheader()
        row = {key: record[key] for key in ("stage", "index", "phase", "accepted")}
        row.update({key: record["metrics"][record["stage"]][key]
                    for key in ("fitness", "active_percent", "active_mean", "all_neuron_mean", "active_rmse")})
        row["params"] = json.dumps(record["params"], sort_keys=True)
        writer.writerow(row)
    m = record["metrics"][record["stage"]]
    logging.info("stage=%s index=%s phase=%s fitness=%.6f active=%.2f%% active_mean=%.4f "
                 "all_mean=%.4f rmse=%.4f accepted=%s params=%s",
                 record["stage"], record["index"], record["phase"], m["fitness"],
                 m["active_percent"], m["active_mean"], m["all_neuron_mean"], m["active_rmse"],
                 record["accepted"], json.dumps(record["params"], sort_keys=True))


def run_search(config, directory, evaluator, resume=False, max_evaluations=None):
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint = directory / "checkpoint.json"
    if checkpoint.exists():
        if not resume:
            raise ValueError(f"{checkpoint} exists; use --resume or a new output directory")
        state = json.loads(checkpoint.read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("Search configuration changed; use a new output directory")
    elif resume:
        raise ValueError("No checkpoint to resume")
    else:
        state = dict(fingerprint=fingerprint, stage=0, next_index=0, status="running",
                     params=dict(BASELINE), locked=[], best={}, evaluations=0)
        atomic_json(checkpoint, state)
        atomic_json(directory / "config.json", config)
    stopped = []
    def request_stop(signum, frame):
        stopped.append(signum)
    previous_handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        count = 0
        while state["stage"] < len(STAGES):
            stage_index = state["stage"]
            layer, keys = STAGES[stage_index]
            total = math.prod(len(config["grids"][key]) for key in keys)
            logging.info("STAGE %s nested-loop axes=%s combinations=%d next=%d locked=%s",
                         layer, keys, total, state["next_index"], [r["stage"] for r in state["locked"]])
            while state["next_index"] < total:
                if stopped or (max_evaluations is not None and count >= max_evaluations):
                    state["status"] = "interrupted" if stopped else "evaluation_budget"
                    atomic_json(checkpoint, state)
                    logging.info("Checkpoint saved; resume with --resume")
                    return 130 if stopped else 0
                index = state["next_index"]
                params = grid_candidate(config, stage_index, index, state["params"])
                metrics = evaluator.evaluate(params, stage_index)
                passed = acceptable(metrics[layer], config)
                record = dict(stage=layer, index=index, phase="search", params=params,
                              metrics=metrics, accepted=passed)
                append_record(directory, record)
                count += 1
                state["evaluations"] += 1
                if layer not in state["best"] or metrics[layer]["fitness"] > state["best"][layer]["metrics"][layer]["fitness"]:
                    state["best"][layer] = copy.deepcopy(record)
                    atomic_json(directory / "best_candidates.json", state["best"])
                if passed:
                    validation = evaluator.evaluate(params, stage_index, "validation")
                    validation_passed = all(acceptable(validation[r["stage"]], config)
                                            for r in state["locked"]) and acceptable(validation[layer], config)
                    append_record(directory, dict(stage=layer, index=index, phase="validation",
                        params=params, metrics=validation, accepted=validation_passed))
                    if validation_passed:
                        # Only this stage's axes change; every earlier axis remains exact.
                        state["params"].update({key: params[key] for key in keys})
                        state["locked"].append(dict(stage=layer, params={key: params[key] for key in keys},
                                                    search=metrics[layer], validation=validation[layer]))
                        state["stage"] += 1
                        state["next_index"] = 0
                        state["status"] = "running"
                        atomic_json(directory / "locked_parameters.json", dict(
                            params=state["params"], stages=state["locked"], complete=False))
                        atomic_json(checkpoint, state)
                        logging.info("LOCKED %s: %s", layer, json.dumps(state["locked"][-1]["params"]))
                        break
                state["next_index"] = index + 1
                atomic_json(checkpoint, state)
            else:
                state["status"] = "exhausted"
                atomic_json(checkpoint, state)
                logging.error("Grid exhausted for %s. No validated candidate met the target; "
                              "downstream stages were NOT started. Best: %s", layer, json.dumps(state["best"].get(layer)))
                return 2
        final = evaluator.evaluate(state["params"], len(STAGES) - 1, "validation")
        if not all(acceptable(final[layer], config) for layer, _ in STAGES):
            state["status"] = "final_validation_failed"
            atomic_json(checkpoint, state)
            logging.error("Final validation failed: %s", json.dumps(final))
            return 2
        state["status"] = "complete"
        atomic_json(checkpoint, state)
        atomic_json(directory / "locked_parameters.json", dict(
            params=state["params"], stages=state["locked"], complete=True, validation=final))
        logging.info("COMPLETE: all layers validated; parameters=%s", directory / "locked_parameters.json")
        return 0
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("param-finder-runs/calibration"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print grids and counts without simulations or files")
    p.add_argument("--grid", action="append", default=[], metavar="NAME=START:STOP:STEP")
    p.add_argument("--scaler-grid", default="0:10:0.5")
    p.add_argument("--motor-inhibition-grid", default="-10:0:0.5")
    p.add_argument("--trace-grid", default="20:100:20")
    p.add_argument("--decay-grid", default="20:100:20")
    p.add_argument("--max-evaluations", type=int, help="Stop cleanly after this many additional search candidates")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--n-pc", type=int, default=500)
    p.add_argument("--n-ac", type=int, default=1000)
    p.add_argument("--mc-pop", type=int, default=100)
    p.add_argument("--dim", type=int, default=28)
    p.add_argument("--dt", type=float, default=1.)
    p.add_argument("--window-ms", type=float, default=100.)
    p.add_argument("--windows", type=int, default=32, help="Number of fixed independent position pairs")
    p.add_argument("--validation-windows", type=int, default=64)
    p.add_argument("--target-spikes", type=float, default=8.)
    p.add_argument("--target-active", type=float, default=.5)
    p.add_argument("--active-tolerance", type=float, default=.1, help="Absolute participation tolerance; .1 means 40-60%%")
    p.add_argument("--spike-tolerance", type=float, default=1.)
    p.add_argument("--min-fitness", type=float, default=.8)
    p.add_argument("--pc-threshold", type=float, default=-61.)
    p.add_argument("--gc-max-rate", type=float, default=80.)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        config = make_config(args)
        if args.dry_run:
            for layer, keys in STAGES:
                print(f"{layer}: {math.prod(len(config['grids'][key]) for key in keys)} combinations")
                for key in keys:
                    print(f"  {key}: {config['grids'][key]}")
            print("tc_trace does not change firing without trace-dependent learning.")
            return 0
        directory = args.output.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "search.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another job is using this output directory")
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                handlers=[logging.FileHandler(directory / "search.log"), logging.StreamHandler(sys.stdout)], force=True)
            logging.info("Output directory: %s", directory)
            logging.info("Bounds are configurable search choices, not LIF class limits. "
                         "tc_trace is inert for firing while learning is disabled.")
            evaluator = Evaluator(config, args.threads)
            return run_search(config, directory, evaluator, args.resume, args.max_evaluations)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
