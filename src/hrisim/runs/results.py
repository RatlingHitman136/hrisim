"""Writes episodes.csv and summary.json. The format is described in docs/interfaces/metrics.md."""

import csv
import json
import math

from hrisim.config import HUMAN_LINKS
from hrisim.runs.folders import replacing
from hrisim.simulator.metrics import RESULTS
from hrisim.simulator.statistics import INVALID, half_width, measure, rate


def write(folder, simulation, speed, changes=0):
    """Write both files and return the summary. Only finished episodes are written, which matters for a stopped run.

    changes: how many zone changes were made during the run. Any at all mark the results as edited.
    """
    metrics, names = simulation.metrics, simulation.zones.names
    result, values, zone = metrics.result.cpu(), metrics.values.cpu(), metrics.zone.cpu()[:, :, : len(names)]
    with replacing(folder / "episodes.csv") as file:
        out = csv.writer(file)
        first, rest = metrics.names[:2], metrics.names[2:]
        out.writerow(["environment", "episode", "result", *first, "violated", rest[0], "violated_zones", *rest[1:]])
        whole = ("draws", "clamped_steps", "missed_pose_steps", "filtered_steps", "no_safe_command_steps", "protective_stops", "contact_over_limit")
        cell = lambda name, v: "" if math.isnan(v) else HUMAN_LINKS[int(v)] if name == "contact_part" else int(v) if name in whole else f"{v:.6g}"
        for env, episode in (result >= 0).nonzero().tolist():
            row = dict(zip(metrics.names, values[env, episode].tolist()))
            hit = [names[i] for i in zone[env, episode].nonzero().flatten().tolist()]
            cells = {name: cell(name, v) for name, v in row.items()}
            out.writerow([env, episode, RESULTS[result[env, episode]], *(cells[k] for k in first), int(bool(hit)), cells[rest[0]], ";".join(hit), *(cells[k] for k in rest[1:])])

    valid = (result >= 0) & (result != INVALID)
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
        "metrics": measure(metrics),
        "zones": {name: {"violation_rate": rate(int(zone[valid][:, i].sum()), int(valid.sum()))} for i, name in enumerate(names)},
        "warnings": [f"{share:.1%} of the episodes are invalid, which can hide difficult cases"] if share > 0.01 else [],
        "speed": speed,
    }
    if target := simulation.config.run.target_precision:
        width = half_width(summary["metrics"][target.metric])
        reached = width is not None and width <= target.half_width
        summary["target_precision"] = {**target.model_dump(), "rounds": metrics.rounds, "reached": reached}
        if not reached:
            summary["warnings"].append(f"{target.metric} is not as precise as asked for: its half-width is {'unknown' if width is None else f'{width:.3g}'}, not {target.half_width:.3g}")
    column = lambda name: values[valid][:, metrics.names.index(name)]
    unjudged = int((~column("contact_speed_mps").isnan() & column("contact_over_limit").isnan()).sum())
    if metrics.judges_contact and unjudged:
        summary["warnings"].append(f"in {unjudged} episodes the robot touched a body part without a limit. They are left out of over_limit_rate, which may therefore be too low")
    with replacing(folder / "summary.json") as file:
        file.write(json.dumps(summary, indent=2) + "\n")
    return summary
