"""Splits a run between processes, because Warp uses only one core on the CPU. Each one simulates some of the environments."""

import multiprocessing
import time
from multiprocessing.connection import wait
from types import SimpleNamespace

import torch
import warp as wp

from hrisim import config as configs
from hrisim.simulator.loop import Simulation, SimulationError

LOOK_EVERY = 50  # control steps between two reports


def simulate(config, processes, report=lambda done: None):
    """Everything that `results.write` reads from a simulation, and the control steps of the part that took longest.

    report: called every other second with the number of finished episodes.
    """
    spawn, n = multiprocessing.get_context("spawn"), config.run.num_envs
    processes = min(processes, n)
    firsts = [i * n // processes for i in range(processes + 1)]
    parts, done, results, last = {}, [0] * processes, [None] * processes, time.monotonic()
    try:
        for i, (first, end) in enumerate(zip(firsts, firsts[1:])):
            raw = config.resolved()
            raw["run"]["num_envs"], raw["output"]["record_env"] = end - first, None
            ours, theirs = spawn.Pipe(duplex=False)
            process = spawn.Process(target=_part, args=(theirs, raw, first, list(configs.allowed)), daemon=True)
            process.start()
            theirs.close()  # so that `ours` notices when the process is gone
            parts[ours] = i, process
        while waiting := [pipe for pipe, (i, _) in parts.items() if results[i] is None]:
            for pipe in wait(waiting, timeout=2):
                try:
                    message = pipe.recv()
                except EOFError:
                    raise SimulationError("one of the processes ended early. What it printed says why. If it was killed, there may be too little memory for so many") from None
                if isinstance(message, Exception):
                    raise message
                if isinstance(message, int):
                    done[parts[pipe][0]] = message
                else:
                    results[parts[pipe][0]] = message
            if time.monotonic() - last > 2:
                last = time.monotonic()
                report(sum(done))
    finally:
        for _, process in parts.values():
            process.terminate()
    joined = lambda name: torch.cat([torch.from_numpy(part[name]) for part in results])
    metrics = SimpleNamespace(names=results[0]["names"], rounds=config.run.episodes_per_env, values=joined("values"), result=joined("result"), zone=joined("zone"))
    whole = SimpleNamespace(config=config, metrics=metrics, rejected=joined("rejected"), zones=SimpleNamespace(names=results[0]["zones"]))
    return whole, max(part["steps"] for part in results)


def _part(pipe, raw, first, allowed):
    """One process. first: the number of its first environment in the whole run."""
    wp.config.log_level = wp.LOG_WARNING
    torch.set_num_threads(1)  # the other cores have parts of their own
    for name in allowed:
        configs.allow(name)
    config, problems = configs.check(raw)
    if problems:
        raise configs.ConfigError(problems)
    try:
        simulation, steps = Simulation(config, "cpu", first), 0
        while not simulation.done():
            for _ in range(LOOK_EVERY):
                simulation.step()
            steps += LOOK_EVERY
            pipe.send(int((simulation.metrics.result >= 0).sum()))  # fails when the run is gone, which ends this process too
    except SimulationError as error:
        pipe.send(error)
        return
    metrics = simulation.metrics
    arrays = {name: getattr(metrics, name).numpy() for name in ("values", "result", "zone")}  # NumPy, because PyTorch would send handles to memory that ends with this process
    pipe.send(arrays | {"rejected": simulation.rejected.numpy(), "steps": steps, "names": metrics.names, "zones": simulation.zones.names})
