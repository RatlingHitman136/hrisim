"""Runs a config from start to finish and writes the results."""

import importlib.metadata
import os
import shutil
import time
from pathlib import Path

import torch
import yaml

from hrisim import results
from hrisim.folders import new_folder, process_start, write_status
from hrisim.live import Channel, Live
from hrisim.loop import Simulation
from hrisim.tracking import Tracker
from hrisim.viewer import Recorder, Viewer

LOOK_EVERY = 50  # control steps between two looks at the GPU


def run(config, source=None, device="cuda:0", report=lambda text: None, folder=None):
    """Returns the run folder and the summary. folder: where to run, if it already exists."""
    folder = Path(folder) if folder else new_folder(config.output.folder, config.run.name)
    total = config.run.num_envs * config.run.episodes_per_env
    status = {"state": "starting", "pid": os.getpid(), "process_start": process_start(), "started": time.time(), "episodes_done": 0, "episodes_total": total}
    write_status(folder, status)  # first of all, because a folder without it looks like a run that failed
    if not (folder / "config.yaml").exists():  # the config as written, or the full one if it came from code
        if source:
            shutil.copy(source, folder / "config.yaml")
        else:
            (folder / "config.yaml").write_text(yaml.safe_dump(config.resolved(), sort_keys=False))
    versions = {name: importlib.metadata.version(name) for name in ("hrisim", "newton", "mujoco-warp", "warp-lang", "torch")}
    versions["device"] = torch.cuda.get_device_name() if "cuda" in device else "cpu"
    (folder / "config.resolved.yaml").write_text(yaml.safe_dump(config.resolved() | {"versions": versions}, sort_keys=False))
    tracker, opened = Tracker(folder, config, report), []
    try:
        report("Preparing. The first time on a computer this takes a minute or two.")
        simulation = Simulation(config, device)
        # Started after the simulation, which records GPU work: another thread must not use the GPU while it does.
        viewer = Viewer(config.robot.type, config.task_class.objects(config.task_params), len(simulation.physics.body_names))
        live = Live(simulation, Channel(), viewer, folder / "changes.jsonl")
        opened += [viewer, live.channel]
        recorder = Recorder(simulation, config.output.record_env) if config.output.record_env is not None else None
        status |= {"state": "running", "live_port": live.channel.port, "viewer_port": viewer.port}
        write_status(folder, status)
        report(f"Watch one environment at http://localhost:{viewer.port}")

        steps, start, last, stop = 0, time.perf_counter(), 0.0, False
        finished = simulation.done()
        try:
            while not finished and not stop:
                for _ in range(LOOK_EVERY):
                    stop = live.handle(steps * simulation.period)
                    if stop:
                        break
                    simulation.step()
                    steps += 1
                    if recorder:
                        recorder.record(steps)
                    live.update(steps * simulation.period, time.perf_counter() - start)
                finished = simulation.done()
                if recorder:
                    recorder.keep()
                if finished or time.perf_counter() - last > 2:
                    last = time.perf_counter()
                    progress = live.progress(steps * simulation.period, last - start)
                    report(f"{progress['episodes_done']:,} of {total:,} episodes, {progress['times_real_time']:.1f} times real time")
                    write_status(folder, status | {"success_rate": progress["success_rate"]["value"], **{k: progress[k] for k in ("episodes_done", "times_real_time")}})
                    tracker.progress(progress, steps)
        except KeyboardInterrupt:
            stop = True
        real, simulated = time.perf_counter() - start, steps * simulation.period
        live.update(simulated, real, force=True)
        # shortcut: results are written once, at the end or when stopped. Checkpoints in stage 5 keep them if the program is killed.
        summary = results.write(folder, simulation, {"simulated_s": simulated, "real_s": real, "times_real_time": simulated / max(real, 1e-9)}, len(live.changes))
        if recorder:
            recorder.save(folder / "replay.npz")
        state = "finished" if finished else "stopped"
        write_status(folder, status | {"state": state, "ended": time.time(), "episodes_done": summary["episodes"]["total"]})
        tracker.finish(folder, summary, state)
        return folder, summary
    except BaseException as error:
        write_status(folder, status | {"state": "failed", "ended": time.time(), "error": str(error) or type(error).__name__})
        tracker.finish(folder, None, "failed")
        raise
    finally:
        for part in opened:  # otherwise a script that runs several configs keeps a server open for each
            part.close()
