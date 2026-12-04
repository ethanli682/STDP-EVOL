"""Persist and plot activity of the best evaluated candidate at each iteration."""

import csv
import fcntl
import json
import math
import os
import tempfile
from pathlib import Path


def average_activity_reports(reports):
    """Use the same equal weighting of successful repeats as mean fitness.

    Require measurements from every successful repeat for a layer. Historical
    results without telemetry must not be filled with zeros or partial means.
    """
    if not reports:
        return {}
    layers = set.intersection(*(set(report) for report in reports))
    result = {}
    fields = ("active_fraction", "mean_spikes_active", "mean_spikes_all",
              "fitness", "target_active", "target_spikes")
    for layer in sorted(layers):
        measurements = [report[layer] for report in reports]
        if not all(all(math.isfinite(float(m[k])) for k in fields) for m in measurements):
            continue
        result[layer] = {
            key: sum(float(m[key]) for m in measurements) / len(measurements)
            for key in fields
        }
        result[layer]["windows"] = sum(int(m["windows"]) for m in measurements)
        result[layer]["evaluations"] = len(measurements)
    return result


def _atomic_write(path, write):
    """Replace complete files so readers never see partial JSON/CSV/images."""
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    try:
        write(Path(temporary))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_csv(path, records):
    fields = ("epoch", "iteration", "complete", "agents_reporting", "agent_idx",
              "candidate_index", "fitness", "layer", "active_percent",
              "mean_spikes_active", "mean_spikes_all", "layer_fitness",
              "target_active_percent", "target_spikes", "windows", "evaluations")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            base = {key: record[key] for key in
                    ("epoch", "iteration", "complete", "agent_idx", "candidate_index", "fitness")}
            base["agents_reporting"] = len(record["agents_reporting"])
            for layer, m in sorted(record["layer_activity"].items()):
                writer.writerow({
                    **base, "layer": layer,
                    "active_percent": 100 * m["active_fraction"],
                    "mean_spikes_active": m["mean_spikes_active"],
                    "mean_spikes_all": m["mean_spikes_all"],
                    "layer_fitness": m["fitness"],
                    "target_active_percent": 100 * m["target_active"],
                    "target_spikes": m["target_spikes"],
                    "windows": m["windows"], "evaluations": m.get("evaluations", 1),
                })


def _plot_activity(records, graphs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = sorted({(r["epoch"], layer) for r in records for layer in r["layer_activity"]})
    if not series:
        print("[Activity plots] Skipped: the winning candidates have no layer_activity measurements.", flush=True)
        return
    for filename, metric, ylabel, target, multiplier in (
        ("best_gene_activity.png", "active_fraction", "Active neurons (%)", "target_active", 100),
        ("best_gene_spikes.png", "mean_spikes_active",
         "Mean spikes / active neuron / decision window", "target_spikes", 1),
    ):
        fig, ax = plt.subplots(figsize=(10, 5))
        try:
            for epoch, layer in series:
                selected = [r for r in records if r["epoch"] == epoch and layer in r["layer_activity"]]
                x = [r["iteration"] for r in selected]
                y = [multiplier * r["layer_activity"][layer][metric] for r in selected]
                label = f"{layer} (epoch {epoch})"
                line, = ax.plot(x, y, marker="o", markersize=4, label=label)
                ax.plot(x, [multiplier * r["layer_activity"][layer][target] for r in selected],
                        linestyle="--", color=line.get_color(), alpha=0.6,
                        label=f"{label} target")
                pending = [i for i, r in enumerate(selected) if not r["complete"]]
                if pending:
                    ax.scatter([x[i] for i in pending], [y[i] for i in pending],
                               marker="s", facecolors="none", edgecolors=line.get_color(),
                               s=65, label=f"{label} awaiting agents")
            ax.set(xlabel="Iteration", ylabel=ylabel,
                   title="Best candidate in each generation (by fitness)")
            if metric == "active_fraction":
                ax.set_ylim(0, 100)
            else:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=0.25)
            ax.legend(fontsize="small")
            fig.tight_layout()
            _atomic_write(graphs / filename, lambda path: fig.savefig(path, dpi=150))
            print(f"[Activity plots] Saved {(graphs / filename).resolve()}", flush=True)
        finally:
            plt.close(fig)


def record_best_activity(args, candidates):
    """Merge each agent's batch winner into the experiment-wide generation log.

    Iterations are keyed by (epoch, counter), not wall time. A generation is
    provisional until every agent reports; late agents can replace its winner.
    Use a file lock because Slurm agents update this shared history concurrently.
    """
    valid = [c for c in candidates if c.get("fitnessScore") is not None
             and math.isfinite(float(c["fitnessScore"]))]
    if not valid:
        return
    index, best = (max if args.evolutionTarget == 1 else min)(
        enumerate(valid), key=lambda pair: float(pair[1]["fitnessScore"]))
    root = Path(args.path)
    root.mkdir(parents=True, exist_ok=True)
    graphs = root / "graphs"
    graphs.mkdir(exist_ok=True)
    history_path = root / "best_gene_activity.json"
    epoch, iteration = int(args.epoch), float(args.agent_counter)
    key = f"{epoch}:{iteration:g}"
    with (root / "best_gene_activity.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = json.loads(history_path.read_text()) if history_path.exists() else {}
        previous = history.get(key)
        reporting = set(previous["agents_reporting"] if previous else [])
        reporting.add(int(args.agent_idx))
        # Keep a winner for every agent so retries can replace an agent's batch
        # without retaining a stale winner from an earlier delivery.
        agent_bests = previous.get("agent_bests", {}) if previous else {}
        agent_bests[str(args.agent_idx)] = {
            "agent_idx": int(args.agent_idx),
            "candidate_index": best.get("candidate_batch_index", index + 1),
            "fitness": float(best["fitnessScore"]),
            "param": best.get("param", {}),
            "layer_activity": best.get("layer_activity", {}),
        }
        winner = (max if args.evolutionTarget == 1 else min)(
            agent_bests.values(), key=lambda r: r["fitness"])
        record = {
            **winner, "epoch": epoch, "iteration": iteration,
            "agents_reporting": sorted(reporting),
            "complete": len(reporting) >= args.num_of_agents,
            "agent_bests": agent_bests,
        }
        history[key] = record
        _atomic_write(history_path, lambda path: path.write_text(
            json.dumps(history, indent=2, allow_nan=False)))
        records = sorted(history.values(), key=lambda r: (r["epoch"], r["iteration"]))
        _atomic_write(root / "best_gene_activity.csv", lambda path: _write_csv(path, records))
        _plot_activity(records, graphs)
        activity = " | ".join(
            f"{layer} active={m['active_fraction']:.2%}, "
            f"active_mean={m['mean_spikes_active']:.4f}, all_mean={m['mean_spikes_all']:.4f}"
            for layer, m in sorted(record["layer_activity"].items()))
        print(f"[Best gene activity] epoch={epoch} iteration={iteration:g} "
              f"agent={record['agent_idx']} fitness={record['fitness']:+.6f} "
              f"agents={len(reporting)}/{args.num_of_agents} | {activity}", flush=True)
