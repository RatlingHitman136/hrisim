"""Writes episodes.csv and summary.json. The format is described in docs/interfaces/metrics.md."""

import csv
import json
import math

import torch

from hrisim.metrics import RESULTS, VALUES

INVALID = RESULTS.index("invalid")


def rate(hits, total):
    """A share with its 95% Wilson interval."""
    if total == 0:
        return {"value": None, "low": None, "high": None, "episodes": 0}
    z, p = 1.96, hits / total
    middle, half = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return {"value": p, "low": max(0.0, (middle - half) / scale), "high": min(1.0, (middle + half) / scale), "episodes": total}


def average(values):
    """A mean with its 95% interval. Missing values are left out."""
    values = values[~torch.isnan(values)].double()
    n = len(values)
    if n == 0:
        return {"value": None, "low": None, "high": None, "episodes": 0}
    mean, half = values.mean().item(), 1.96 * values.std().item() / math.sqrt(n) if n > 1 else math.nan
    return {"value": mean, "low": mean - half if n > 1 else None, "high": mean + half if n > 1 else None, "episodes": n}


def write(folder, simulation, speed, changes=0):
    """Write both files and return the summary. Only finished episodes are written, which matters for a stopped run.

    changes: how many zone changes were made during the run. Any at all mark the results as edited.
    """
    metrics, names = simulation.metrics, simulation.zones.names
    result, values, zone = metrics.result.cpu(), metrics.values.cpu(), metrics.zone.cpu()[:, :, : len(names)]
    with open(folder / "episodes.csv", "w", newline="") as file:
        out = csv.writer(file)
        first, rest = metrics.names[:2], metrics.names[2:]
        out.writerow(["environment", "episode", "result", *first, "violated", rest[0], "violated_zones", *rest[1:]])
        whole = ("draws", "clamped_steps", "filtered_steps", "no_safe_command_steps", "protective_stops")
        cell = lambda name, v: "" if math.isnan(v) else int(v) if name in whole else f"{v:.6g}"
        for env, episode in (result >= 0).nonzero().tolist():
            row = dict(zip(metrics.names, values[env, episode].tolist()))
            hit = [names[i] for i in zone[env, episode].nonzero().flatten().tolist()]
            cells = {name: cell(name, v) for name, v in row.items()}
            out.writerow([env, episode, RESULTS[result[env, episode]], *(cells[k] for k in first), int(bool(hit)), cells[rest[0]], ";".join(hit), *(cells[k] for k in rest[1:])])

    valid = (result >= 0) & (result != INVALID)
    good, n = values[valid], int(valid.sum())
    column = lambda name: good[:, metrics.names.index(name)]
    counts = {name: int((result == i).sum()) for i, name in enumerate(RESULTS)}
    finished = int((result >= 0).sum())
    share = counts["invalid"] / max(finished, 1)
    summary = {
        "format": 1,
        "run": simulation.config.run.name,
        "episodes": {"total": finished, "planned": result.numel(), **counts},
        "edited": changes > 0,
        "changes": changes,
        "rejected_starts": int(simulation.rejected.sum()),
        "metrics": {
            "success_rate": rate(counts["success"], n),
            "violation_rate": rate(int(zone[valid].any(1).sum()), n),
            "time_to_goal_s": average(values[result == RESULTS.index("success")][:, VALUES.index("duration_s")]),
            **{name: average(column(name)) for name in metrics.names[2:]},
        },
        "zones": {name: {"violation_rate": rate(int(zone[valid][:, i].sum()), n)} for i, name in enumerate(names)},
        "warnings": [f"{share:.1%} of the episodes are invalid, which can hide difficult cases"] if share > 0.01 else [],
        "speed": speed,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
