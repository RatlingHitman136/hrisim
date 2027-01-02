"""Runs that end early and go on later, and runs that go on until they are precise enough."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
import yaml
from conftest import WALL, make_config, raw_config
from test_live import rows

from hrisim import cli
from hrisim.runs import checkpoint, runner, tracking
from hrisim.runs.checkpoint import FILE, CannotResume
from hrisim.runs.folders import read_json, recorded
from hrisim.runs.live import Live
from hrisim.simulator.loop import Simulation

NEAR = {**WALL, "position": [0.6, {"min": 0.3, "max": 0.4}, 0.2], "margin": {"min": 0, "max": 0.05}}


@contextlib.contextmanager
def stop_after(monkeypatch, seconds, change=None):
    """Stop the next run after this much simulated time. change: a zone change to make just before."""
    with monkeypatch.context() as patch:
        handle = Live.handle

        def stopping(self, now):
            if change and now >= seconds and not self.changes:
                self.channel.requests.put({"change": change})
            return handle(self, now) or now >= seconds

        patch.setattr(Live, "handle", stopping)
        yield


def same_episodes(first, second):
    """The same episodes with the same starts and results. Numbers differ a little, because no two runs are bit for bit the same."""
    assert [(r["environment"], r["episode"], r["result"], r["draws"]) for r in first] == [(r["environment"], r["episode"], r["result"], r["draws"]) for r in second]
    for a, b in zip(first, second):
        for key in ("duration_s", "min_clearance_m", "path_length_m", "effort_n2m2s"):
            assert abs(float(a[key]) - float(b[key])) <= 0.01 * max(abs(float(a[key])), 0.01), (a["environment"], a["episode"], key, a[key], b[key])


def test_a_run_stopped_halfway_and_resumed_equals_one_that_never_stopped(tmp_path, device, monkeypatch):
    config = make_config(run={"num_envs": 8, "episodes_per_env": 3}, zones={"items": [NEAR]}, output={"folder": str(tmp_path)})
    whole, summary = runner.run(config, device=device)
    with stop_after(monkeypatch, 2.5):
        folder, part = runner.run(config, device=device)
    assert read_json(folder / "status.json")["state"] == "stopped" and 0 < part["episodes"]["total"] < 24
    kept = rows(folder)
    fresh = Simulation(config, device)
    checkpoint.restore(folder, fresh, checkpoint.load(folder, config))
    assert fresh.episode.tolist() == [sum(int(r["environment"]) == env for r in kept) for env in range(8)], "finished episodes are not simulated again"
    folder, resumed = runner.run(config, device=device, folder=folder, resume=True)
    same_episodes(rows(whole), rows(folder))
    done = {(r["environment"], r["episode"]): r for r in rows(folder)}
    assert all(done[r["environment"], r["episode"]] == r for r in kept), "finished episodes stay exactly as they were"
    assert resumed["episodes"] == summary["episodes"] and resumed["speed"]["simulated_s"] >= summary["speed"]["simulated_s"], "with the time before the break"
    assert not (folder / FILE).exists() and not (whole / FILE).exists(), "a finished run has nothing to go on with"
    for path in (whole, folder):  # the recording has every counted episode once, also after the break
        assert recorded(path) == list(range(8)), "a small run records all of them"
        for env in range(8):
            frames = np.load(path / "replay.npz")[f"frames_{env}"]
            assert sorted(set(frames[:, 1])) == [0, 1, 2] and (np.diff(frames[:, 0]) < 0).sum() == 2
            assert abs(len(frames) * 0.05 - sum(float(r["duration_s"]) for r in rows(path) if r["environment"] == str(env))) < 0.3


def test_a_run_of_an_older_version_goes_on_with_its_one_environment(tmp_path, device, monkeypatch):
    config = make_config(run={"num_envs": 3, "episodes_per_env": 2, "episode_length_s": 0.5}, output={"folder": str(tmp_path)})
    with stop_after(monkeypatch, 0.7):
        folder, part = runner.run(config, device=device)
    assert part["episodes"]["total"] == 3
    with np.load(folder / "replay.npz") as data:
        old = {name: data[name] for name in data if name != "environments" and not name.startswith(("frames_", "contacts_"))} | {"frames": data["frames_1"]}
    np.savez_compressed(folder / "replay.npz", **old)
    saved, resolved = dict(np.load(folder / FILE)), yaml.safe_load((folder / "config.resolved.yaml").read_text())
    for known in (before := json.loads(str(saved["settings"])), resolved):  # where it said which one, instead of how many
        del known["output"]["record_envs"]
        known["output"]["record_env"] = 1
    np.savez(folder / FILE, **saved | {"settings": json.dumps(before, sort_keys=True)})
    (folder / "config.resolved.yaml").write_text(yaml.safe_dump(resolved))
    assert recorded(folder) == [1]
    runner.run(config, device=device, folder=folder, resume=True)
    assert recorded(folder) == [1]
    frames = np.load(folder / "replay.npz")["frames_1"]
    assert sorted(set(frames[:, 1])) == [0, 1] and len(frames) == pytest.approx(20, abs=2)


def test_zone_changes_last_beyond_a_break(tmp_path, device, monkeypatch):
    config = make_config(run={"episodes_per_env": 2}, zones={"items": [WALL]}, output={"folder": str(tmp_path)})
    everywhere = {"name": "everywhere", "shape": {"type": "sphere", "radius": 3}, "active": [[0.5, 100]]}
    with stop_after(monkeypatch, 0.2, {"action": "add", "zone": {**everywhere, "active": None}}):
        folder, part = runner.run(config, device=device)
    assert part["episodes"]["total"] == 0 and part["changes"] == 1
    with pytest.raises(Exception, match="no fair start.*'everywhere'"):  # it is there again, and fills every possible start
        runner.run(config, device=device, folder=folder, resume=True)
    summary = read_json(folder / "summary.json")
    assert summary["edited"] and summary["changes"] == 1 and len((folder / "changes.jsonl").read_text().splitlines()) == 1, "counted and written down once"


def test_a_run_ended_by_force_goes_on_from_its_checkpoint(tmp_path, device, capsys):
    """Started from a terminal, with a controller that sits next to the config file."""
    home = tmp_path / "mine"
    home.mkdir()
    (home / "my_controller.py").write_text("from hrisim.robot.controllers import JointPD\n\n\nclass Mine(JointPD):\n    pass\n")
    raw = raw_config(run={"episodes_per_env": 6}, controller={"type": "my_controller:Mine"}, zones={"items": [NEAR]}, output={"folder": str(tmp_path / "runs"), "checkpoint_minutes": 0.01})
    (home / "run.yaml").write_text(yaml.safe_dump(raw))
    command = [sys.executable, "-m", "hrisim.cli"]
    run = subprocess.Popen([*command, "run", str(home / "run.yaml"), "--device", device], cwd=tmp_path, stdout=subprocess.DEVNULL)
    saved = lambda: next((p.parent for p in (tmp_path / "runs").glob(f"*/{FILE}") if 5 <= (np.load(p)["result"] >= 0).sum() < 40), None)
    end = time.monotonic() + 240
    while not (folder := saved()):
        assert run.poll() is None and time.monotonic() < end, "it ended before there was a checkpoint"
        time.sleep(0.05)
    with pytest.raises(CannotResume, match="still running"):
        runner.run(make_config(), folder=folder, resume=True)
    os.kill(run.pid, signal.SIGKILL)
    run.wait()
    kept = rows(folder)  # as of some checkpoint, complete and readable
    assert len(kept) >= 5 and read_json(folder / "status.json")["state"] == "running", "nobody was there to say otherwise"
    assert subprocess.run([*command, "resume", str(folder), "--device", device], cwd=tmp_path, stdout=subprocess.DEVNULL).returncode == 0
    table = rows(folder)
    assert [(int(r["environment"]), int(r["episode"])) for r in table] == [(e, k) for e in range(8) for k in range(6)]
    assert all(r in table for r in kept) and read_json(folder / "status.json")["state"] == "finished"
    import mlflow

    mlflow.set_tracking_uri(tracking.store(tmp_path / "runs"))
    logged = mlflow.search_runs(experiment_names=["test"])
    assert len(logged) == 1 and logged.iloc[0]["status"] == "FINISHED", "MLflow goes on with the same run"
    assert cli.main(["resume", str(folder), "--device", device]) == 1 and "no checkpoint" in capsys.readouterr().err


def test_a_changed_config_is_refused_and_leaves_everything_alone(tmp_path, device, monkeypatch):
    with stop_after(monkeypatch, 0.1):
        folder, _ = runner.run(make_config(output={"folder": str(tmp_path)}), device=device)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(CannotResume, match="config was changed"):
        runner.run(make_config(run={"seed": 2}, output={"folder": str(tmp_path)}), device=device, folder=folder, resume=True)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_a_run_that_fails_keeps_its_finished_episodes(tmp_path, device, monkeypatch):
    step = Simulation.step

    def breaking(self):
        step(self)
        if (self.episode >= 1).all():
            raise RuntimeError("out of memory")

    config = make_config(run={"episode_length_s": 0.5}, output={"folder": str(tmp_path)})
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="out of memory"):
        patch.setattr(Simulation, "step", breaking)
        runner.run(config, device=device)
    folder = next(p.parent for p in tmp_path.glob("*/status.json"))
    assert len(rows(folder)) == 8 and read_json(folder / "status.json")["error"] == "out of memory"
    assert runner.run(config, device=device, folder=folder, resume=True)[1]["episodes"]["total"] == 16


def precise(device, tmp_path=None, **target):
    """Nothing moves, so nothing succeeds: 0 of n, whose half-width is known. Episodes last 0.1 s."""
    target = {"metric": "success_rate", "half_width": 0.1, "max_rounds": 5} | target
    run = {"episodes_per_env": 1, "episode_length_s": 0.1, "target_precision": target}
    return make_config(run=run, controller={"type": "helpers:Still"}, output={"folder": str(tmp_path)})


def test_rounds_are_added_until_the_result_is_precise_enough(tmp_path, device, monkeypatch):
    folder, summary = runner.run(precise(device, tmp_path), device=device)
    assert summary["target_precision"] == {"metric": "success_rate", "half_width": 0.1, "max_rounds": 5, "rounds": 2, "reached": True}
    assert len(rows(folder)) == summary["episodes"]["planned"] == 16, "8 episodes are known to 0.16, 16 to 0.1"
    config = precise(device, tmp_path, half_width=0.001, max_rounds=3)
    with stop_after(monkeypatch, 0.25):  # in its third round
        folder, part = runner.run(config, device=device)
    assert part["target_precision"]["rounds"] == 3 and part["episodes"]["total"] == 16
    folder, summary = runner.run(config, device=device, folder=folder, resume=True)
    assert summary["target_precision"]["rounds"] == 3 and not summary["target_precision"]["reached"]
    assert len(rows(folder)) == 24 and "not as precise as asked for" in summary["warnings"][0]


def test_extra_episodes_count_only_once_their_round_is_complete(device):
    sim = Simulation(precise(device, half_width=0.001, max_rounds=4), device)
    sim.ended[:] = False
    for _ in range(11):
        sim.step()
    sim.metrics.kept[1][0, :3] = 0  # environment 0 is two rounds ahead
    sim.episode[0] = 3
    assert not sim.done() and sim.metrics.rounds == 2 and sim.metrics.result.shape == (8, 2)
    assert int((sim.metrics.result >= 0).sum()) == 9, "its third episode waits"


def test_different_seeds_agree_within_their_uncertainty(tmp_path, device):
    """Settings under which about half of the episodes run out of time, so that there is something to agree on."""
    found = []
    for seed in (1, 2):
        config = make_config(run={"seed": seed, "num_envs": 64, "episodes_per_env": 4, "episode_length_s": 1.3}, zones={"items": [NEAR]}, output={"folder": str(tmp_path / str(seed))})
        found.append(runner.run(config, device=device)[1]["metrics"])
    assert 0.2 < found[0]["success_rate"]["value"] < 0.8 and found[0]["path_length_m"]["value"] != found[1]["path_length_m"]["value"]
    for name in ("success_rate", "violation_rate", "path_length_m", "effort_n2m2s"):
        (a, b), widths = [m[name]["value"] for m in found], [(m[name]["high"] - m[name]["low"]) / 2 for m in found]
        assert abs(a - b) < 1.5 * torch.tensor(widths).norm(), (name, found[0][name], found[1][name])


def test_the_checkpoint_is_never_half_written(tmp_path):
    from hrisim.runs.folders import replacing

    (tmp_path / "a").write_text("before")
    with pytest.raises(OSError), replacing(tmp_path / "a") as file:
        file.write("half")
        raise OSError("disk full")
    assert (tmp_path / "a").read_text() == "before"
    with replacing(tmp_path / "a") as file:
        json.dump({"whole": True}, file)
    assert read_json(tmp_path / "a") == {"whole": True}
