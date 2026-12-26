"""What the metrics of many episodes say, and how sure one can be. Described in docs/interfaces/metrics.md."""

import math

import torch

from hrisim.simulator.metrics import RESULTS, VALUES

INVALID = RESULTS.index("invalid")
METRICS = ("success_rate", "violation_rate", "collision_rate", "time_to_goal_s", *VALUES[2:])  # a task can add its own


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


def measure(metrics):
    """Every metric of the run so far, from the valid episodes that count."""
    result, values, violated = metrics.result.cpu(), metrics.values.cpu(), metrics.zone.any(2).cpu()
    valid = (result >= 0) & (result != INVALID)
    good, n, success = values[valid], int(valid.sum()), result == RESULTS.index("success")
    touched = good[:, VALUES.index("collision_s")]
    return {
        "success_rate": rate(int(success.sum()), n),
        "violation_rate": rate(int(violated[valid].sum()), n),
        "collision_rate": rate(int((touched > 0).sum()), int((~torch.isnan(touched)).sum())),  # nothing without obstacles
        "time_to_goal_s": average(values[success][:, VALUES.index("duration_s")]),
        **{name: average(good[:, i]) for i, name in enumerate(metrics.names) if i >= 2},
    }


def half_width(metric):
    """How far the value may be off, or None if that is not known."""
    return None if metric["low"] is None else (metric["high"] - metric["low"]) / 2


def precise(metrics, target):
    width = half_width(measure(metrics)[target.metric])
    return width is not None and width <= target.half_width
