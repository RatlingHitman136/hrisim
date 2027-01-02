"""Keeps the finished episodes of a run, so that it can go on after it was stopped, failed or was ended by force.

Episodes that were still going start again from their beginning. Their starting conditions depend only on the seed, the
environment and the episode, so nothing else has to be kept, and controllers need no code for it.
"""

import json

import numpy as np
import torch

from hrisim.runs.folders import replacing
from hrisim.runs.results import read_transitions

FILE = "checkpoint.npz"


class CannotResume(Exception):
    pass


def settings(config):
    return json.dumps(config.resolved(), sort_keys=True)


def same(one, other):
    """Whether a run with one of these settings can go on with the other. What is recorded may differ: it goes on as it began."""
    one, other = json.loads(one), json.loads(other)
    for each in (one, other):
        for name in ("record_envs", "record_env"):  # the second one is from older versions
            each["output"].pop(name, None)
    return one == other


def save(folder, simulation, steps, real_s):
    metrics = simulation.metrics
    values, result, zone = (kept.cpu().numpy() for kept in metrics.kept)
    with replacing(folder / FILE, "wb") as file:
        np.savez(file, settings=settings(simulation.config), steps=steps, real_s=real_s,
                 rejected=simulation.rejected.cpu().numpy(), values=values, result=result, zone=zone)  # fmt: skip


def load(folder, config):
    """The last checkpoint of a run. Raises CannotResume if the run cannot go on from it."""
    try:
        with np.load(folder / FILE) as data:
            saved = dict(data)
    except FileNotFoundError:
        raise CannotResume(f"{folder} has no checkpoint. It is finished, or ended before the first one") from None
    if not same(str(saved["settings"]), settings(config)):
        raise CannotResume("the config was changed since the run was started, or the program was, so its parts would not fit together")
    return saved


def restore(folder, simulation, saved):
    """Put everything back, before the first step. Returns the zone changes that were made so far."""
    metrics = simulation.metrics
    for kept, name in zip(metrics.kept, ("values", "result", "zone")):
        kept[:] = torch.from_numpy(saved[name])
    simulation.episode[:] = (metrics.kept[1] >= 0).sum(1)
    simulation.transitions = read_transitions(folder, simulation.episode.cpu().numpy())
    # shortcut: episodes that start again draw their starts again, so rejected_starts can come out slightly high; count per episode if it matters
    simulation.rejected[:] = torch.from_numpy(saved["rejected"])
    log = folder / "changes.jsonl"
    changes = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    for entry in changes:
        simulation.zones.edit(entry["change"])
    return changes
