"""Writes episodes.csv, summary.json and human.npz. The format is described in docs/interfaces/metrics.md."""

import csv
import json
import math

import numpy as np

from hrisim.config import HUMAN_LINKS
from hrisim.runs.folders import replacing
from hrisim.simulator.human import Walk
from hrisim.simulator.metrics import RESULTS
from hrisim.simulator.statistics import INVALID, half_width, measure, rate

HUMAN = "human.npz"
ACTIVITIES = np.array([Walk.name, "pace", "wait"])  # by their number in simulator/objects.py, where the last two are -2 and -1


def write_transitions(folder, simulation):
    """What the person did in every finished episode. Returns warnings about it."""
    simulation.transitions += simulation.new_transitions()
    if not simulation.transitions:
        return []
    whole, real = (np.concatenate([np.asarray(part[i]) for part in simulation.transitions]) for i in (0, 1))
    lost = sum(part[2] for part in simulation.transitions)
    simulation.transitions = [(whole, real, lost)]
    result = simulation.metrics.kept[1].cpu().numpy()
    env, episode, step, track, number, kind = whole.T
    done = (episode < result.shape[1]) & (result[env, np.minimum(episode, result.shape[1] - 1)] >= 0)
    order = np.lexsort((kind != -2, number, step, episode, env))  # the GPU writes them down in any order
    order = order[done[order]]
    columns = dict(environment=env, episode=episode, step=step, number=number, activity=ACTIVITIES[kind], target=real[:, :3], amount=real[:, 3], whole=whole, real=real)
    with replacing(folder / HUMAN, "wb") as file:
        np.savez_compressed(file, **{name: values[order] for name, values in columns.items()}, lost=lost)
    warnings = [f"at least {lost} entries are missing in {HUMAN}, because the person's behavior gave too many orders at once, or the run was interrupted while they were collected. Everything else is complete"] if lost else []
    if broken := int((~np.isfinite(real[order]).all(1)).sum()):
        warnings.append(f"the person's behavior gave {broken} activities with a target, speed or time that is not a number. The person did not do them")
    return warnings


def read_transitions(folder, episodes):
    """What was written before a run was interrupted, for the episodes that don't start again. episodes: how many of them each environment has."""
    if not (folder / HUMAN).exists():
        return []
    with np.load(folder / HUMAN) as data:
        keep = data["episode"] < episodes[data["environment"]]
        return [(data["whole"][keep], data["real"][keep], int(data["lost"]))]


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
    summary["warnings"] += write_transitions(folder, simulation)
    with replacing(folder / "summary.json") as file:
        file.write(json.dumps(summary, indent=2) + "\n")
    return summary
