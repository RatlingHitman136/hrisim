import copy
import gc
import os

import pytest
import torch
import warp as wp

from hrisim.config import ConfigError, check

wp.config.log_level = wp.LOG_WARNING
wp.init()
if "PYTEST_XDIST_WORKER" in os.environ:
    torch.set_num_threads(1)  # `pytest -n 4` uses the other cores for other tests

BASE = {
    "schema": 1,
    "run": {"name": "test", "seed": 1, "num_envs": 8, "episodes_per_env": 2, "episode_length_s": 3},
    "robot": {"type": "franka_fr3", "start_noise": 0.2},
    "task": {"type": "reach"},
    "controller": {"type": "joint_pd"},
}
WALL = {"name": "wall", "shape": {"type": "box", "size": [0.3, 0.3, 0.4]}, "position": [0.6, 0.35, 0.2]}


def raw_config(**sections):
    """The smallest valid config, with changes merged into its sections."""
    raw = copy.deepcopy(BASE)
    for name, change in sections.items():
        raw[name] = {**raw.get(name, {}), **change} if isinstance(change, dict) else change
    return raw


def make_config(**sections):
    config, problems = check(raw_config(**sections))
    if problems:
        raise ConfigError(problems)
    return config


@pytest.fixture(scope="session")
def device():
    """The GPU if there is one. Everything not marked `gpu` also works on the CPU, only slower."""
    return "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def forget():
    """A simulation is part of reference cycles, so it would stay in memory long after its test. With several processes, that fills the computer."""
    yield
    gc.collect()


def pytest_collection_modifyitems(items):
    if not torch.cuda.is_available():
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="needs an NVIDIA GPU"))
