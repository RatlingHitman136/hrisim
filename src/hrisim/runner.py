"""Runs a config from start to finish and writes the results."""

import importlib.metadata
import shutil
import time
from pathlib import Path

import torch
import yaml

from hrisim import results
from hrisim.loop import Simulation

LOOK_EVERY = 50  # control steps between two looks at the GPU


def new_folder(config):
    base = Path(config.output.folder) / f"{config.run.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder, count = base, 2
    while folder.exists():
        folder, count = Path(f"{base}-{count}"), count + 1
    folder.mkdir(parents=True)
    return folder


def run(config, source=None, device="cuda:0", report=lambda text: None):
    """Returns the run folder and the summary."""
    folder = new_folder(config)
    if source:
        shutil.copy(source, folder / "config.yaml")
    versions = {name: importlib.metadata.version(name) for name in ("hrisim", "newton", "mujoco-warp", "warp-lang", "torch")}
    versions["device"] = torch.cuda.get_device_name() if "cuda" in device else "cpu"
    (folder / "config.resolved.yaml").write_text(yaml.safe_dump(config.resolved() | {"versions": versions}, sort_keys=False))

    report("Preparing. The first time on a computer this takes a minute or two.")
    simulation = Simulation(config, device)
    total, steps, start, last = config.run.num_envs * config.run.episodes_per_env, 0, time.perf_counter(), 0.0
    finished = simulation.done()
    while not finished:
        for _ in range(LOOK_EVERY):
            simulation.step()
        steps += LOOK_EVERY
        finished = simulation.done()
        if finished or time.perf_counter() - last > 2:
            last = time.perf_counter()
            ended = int(simulation.episode.clamp(max=config.run.episodes_per_env).sum())
            report(f"{ended:,} of {total:,} episodes, {steps * simulation.period / (last - start):.1f} times real time")
    real, simulated = time.perf_counter() - start, steps * simulation.period
    # shortcut: results are written once, at the end. Checkpoints in stage 5 keep them when a run is interrupted.
    return folder, results.write(folder, simulation, {"simulated_s": simulated, "real_s": real, "times_real_time": simulated / real})
