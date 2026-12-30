"""Runs a config from start to finish and writes the results."""

import contextlib
import importlib.metadata
import os
import shutil
import time
from pathlib import Path

import torch
import yaml

from hrisim.runs import checkpoint, results, split
from hrisim.runs.folders import alive, new_folder, process_start, read_json, write_status
from hrisim.runs.live import Channel, Live
from hrisim.simulator.loop import Simulation
from hrisim.runs.tracking import Tracker
from hrisim.runs.viewer import Recorder, Viewer

LOOK_EVERY = 50  # control steps between two looks at the GPU


def run(config, source=None, device="cuda:0", report=lambda text: None, folder=None, resume=False, processes=1):
    """Returns the run folder and the summary.

    folder: where to run, if it already exists. resume: go on with the run in that folder, from its last checkpoint.
    processes: how many share the work, on the CPU only. Such a run cannot be watched, changed or resumed.
    Raises CannotResume, before anything is changed, if that is not possible.
    """
    if processes > 1 and (resume or "cuda" in device or config.run.target_precision):
        raise ValueError("only a new run on the CPU without run.target_precision can be split between processes")
    folder = Path(folder) if folder else new_folder(config.output.folder, config.run.name)
    earlier, saved = read_json(folder / "status.json"), None
    if resume:
        if alive(earlier) and earlier["pid"] != os.getpid():
            raise checkpoint.CannotResume(f"{folder} is still running")
        saved = checkpoint.load(folder, config)
    status = {"state": "starting", "pid": os.getpid(), "process_start": process_start(), "started": time.time()}
    status |= {"episodes_done": earlier.get("episodes_done", 0), "episodes_total": config.run.num_envs * config.run.episodes_per_env}
    # Your own classes may sit next to the config file, so a resumed run has to know where that was.
    status["source"] = earlier.get("source") if resume else str(Path(source).resolve().parent) if source else None
    write_status(folder, status)  # first of all, because a folder without it looks like a run that failed
    if not (folder / "config.yaml").exists():  # the config as written, or the full one if it came from code
        if source:
            shutil.copy(source, folder / "config.yaml")
        else:
            (folder / "config.yaml").write_text(yaml.safe_dump(config.resolved(), sort_keys=False))
    versions = {name: importlib.metadata.version(name) for name in ("hrisim", "newton", "mujoco-warp", "warp-lang", "torch")}
    versions["device"] = torch.cuda.get_device_name() if "cuda" in device else "cpu"
    before = yaml.safe_load((folder / "config.resolved.yaml").read_text())["versions"] if resume else versions
    if before != versions:
        report(f"Careful: this run began with other versions or on another device: {before}")
    (folder / "config.resolved.yaml").write_text(yaml.safe_dump(config.resolved() | {"versions": versions}, sort_keys=False))
    tracker, opened = Tracker(folder, config, report, earlier.get("mlflow_run") if resume else None), []
    status["mlflow_run"] = tracker.run_id
    try:
        report("Preparing. The first time on a computer this takes a minute or two.")
        if processes > 1:
            # Its state stays "starting", because "running" promises a live connection.
            total, start = status["episodes_total"], time.perf_counter()

            def progress(done):
                report(f"{done:,} of {total:,} episodes")
                write_status(folder, status | {"episodes_done": done})

            whole, steps = split.simulate(config, processes, progress)
            real, simulated = time.perf_counter() - start, steps / config.controller.rate_hz
            summary = results.write(folder, whole, {"simulated_s": simulated, "real_s": real, "times_real_time": simulated / real})
            write_status(folder, status | {"state": "finished", "ended": time.time(), "episodes_done": summary["episodes"]["total"]})
            tracker.finish(folder, summary, "finished")
            return folder, summary
        simulation = Simulation(config, device)
        changes = checkpoint.restore(folder, simulation, saved) if resume else []
        # Started after the simulation, which records GPU work: another thread must not use the GPU while it does.
        viewer = Viewer(config.robot_description, config.task_class.objects(config.task_params), len(simulation.physics.body_names), obstacles=config.obstacles)
        live = Live(simulation, Channel(), viewer, folder / "changes.jsonl")
        live.changes = changes
        opened += [viewer, live.channel]
        recorder = Recorder(simulation, config.output.record_env) if config.output.record_env is not None else None
        if recorder and resume:
            recorder.load(folder / "replay.npz")
        status |= {"state": "running", "live_port": live.channel.port, "viewer_port": viewer.port}
        write_status(folder, status)
        report(f"Watch one environment at http://localhost:{viewer.port}")

        steps, stop, last, now = int(saved["steps"]) if resume else 0, False, 0.0, time.perf_counter()
        start, kept = now - (float(saved["real_s"]) if resume else 0.0), now

        def keep():
            """Write down everything up to now, so that the run could go on from here. Returns the summary."""
            real, simulated = time.perf_counter() - start, steps * simulation.period
            summary = results.write(folder, simulation, {"simulated_s": simulated, "real_s": real, "times_real_time": simulated / max(real, 1e-9)}, len(live.changes))
            if recorder:
                recorder.save(folder / "replay.npz")
            checkpoint.save(folder, simulation, steps, real)  # last, because the others are part of it
            return summary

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
                now = time.perf_counter()
                if finished or now - last > 2:
                    last = now
                    progress = live.progress(steps * simulation.period, last - start)
                    report(f"{progress['episodes_done']:,} of {progress['episodes_total']:,} episodes, {progress['times_real_time']:.1f} times real time")
                    status |= {"success_rate": progress["success_rate"]["value"], **{k: progress[k] for k in ("episodes_done", "episodes_total", "times_real_time")}}
                    write_status(folder, status)
                    tracker.progress(progress, steps)
                if not finished and not stop and now - kept > 60 * config.output.checkpoint_minutes:
                    try:
                        keep()
                    except OSError as error:  # such as a full disk. The run itself is fine
                        report(f"No checkpoint could be written: {error}")
                    kept = time.perf_counter()
        except KeyboardInterrupt:
            stop = True
        except Exception:
            with contextlib.suppress(Exception):  # it may not work any more. The error that matters is the first one
                keep()
            raise
        live.update(steps * simulation.period, time.perf_counter() - start, force=True)
        summary, state = keep(), "finished" if finished else "stopped"
        if finished:
            (folder / checkpoint.FILE).unlink()  # nothing is left to go on with
        episodes = summary["episodes"]
        write_status(folder, status | {"state": state, "ended": time.time(), "episodes_done": episodes["total"], "episodes_total": episodes["planned"]})
        tracker.finish(folder, summary, state)
        return folder, summary
    except BaseException as error:
        write_status(folder, status | {"state": "failed", "ended": time.time(), "error": str(error) or type(error).__name__})
        tracker.finish(folder, None, "failed")
        raise
    finally:
        for part in opened:  # otherwise a script that runs several configs keeps a server open for each
            part.close()
