"""Simulations that are split between processes. To a run they look like a whole one."""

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
from test_live import Watcher, rows
from test_resume import NEAR, same_episodes, stop_after

from hrisim.robot import Controller
from hrisim.runs import runner
from hrisim.runs.checkpoint import FILE
from hrisim.runs.folders import read_json
from hrisim.runs.live import ALL_DONE
from hrisim.runs.split import Split
from hrisim.runs.viewer import Frames
from hrisim.simulator.contact import OPEN, read
from hrisim.simulator.loop import Simulation, SimulationError

PERSON = {"type": "scripted", "motion": "reach", "speed": 1, "height": {"min": 1.5, "max": 1.9}}


@pytest.fixture
def both(device):
    """The same simulation whole, and split into parts of 1, 2 and 2 environments."""
    zones = {"items": [NEAR, {"name": "person", "attach_to": "human"}]}
    config = make_config(run={"num_envs": 5, "episode_length_s": 0.2}, zones=zones, human=PERSON)
    whole, split = Simulation(config, device), Split(config, 3, device)
    yield whole, split
    split.close()


def alike(whole, split):
    for env in range(5):
        a, b = (Frames(sim).pack(env).cpu() for sim in (whole, split))
        assert torch.allclose(a, b, atol=1e-4), env
    same = lambda read, **near: torch.allclose(read(whole).float().cpu(), read(split).float().cpu(), **near)
    for name in ("window", "window_near", "violated", "tick"):
        assert same(lambda sim: sim.metrics.totals[name], atol=1e-4), name
    assert same(lambda sim: sim.task.goal()[0]) and same(lambda sim: sim.episode) and same(lambda sim: sim.metrics.held)
    assert same(lambda sim: sim.physics.body_qd, atol=1e-3)


def test_a_split_simulation_shows_the_same_as_a_whole_one(both):
    """All that the website, the viewer and the recording read, over the end of an episode."""
    for step in range(25):
        for sim in both:
            sim.step()
        if step in (0, 10, 24):
            alike(*both)
    assert (both[1].episode == 1).all() and torch.equal(both[0].metrics.result.cpu(), both[1].metrics.result)
    for sim in both:  # the live view has shown the smallest value, and starts to look for it again
        sim.metrics.totals["window"][3] = 1000.0
        sim.step()
    alike(*both)
    assert both[1].metrics.totals["window"][3] < 1000


def test_contacts_are_noted_for_an_environment_in_any_process(device):
    """Somebody opens an environment in the first part, then one in the last, which must not get what the other one noted."""
    human = {**PERSON, "speed": 1.5, "target": [0.25, 0.1, 0.5], "start_delay_s": 0}
    config = make_config(run={"num_envs": 5, "episode_length_s": 1}, human=human)
    whole, split, found = Simulation(config, device), Split(config, 3, device), []
    try:
        for env in (0, 4, -1):
            for sim in (whole, split):
                sim.noted.watch(OPEN, env)
            a, b = [], []
            for _ in range(100):  # one episode
                for sim, notes in ((whole, a), (split, b)):
                    sim.step()
                    notes.append(read(sim.noted.take(OPEN).cpu().numpy(), "open")[0])
            a, b = np.concatenate(a), np.concatenate(b)
            assert np.allclose(a, b, atol=1e-3, equal_nan=True)
            found.append(len(a))
    finally:
        split.close()
    assert min(found[:2]) > 0 and found[2] == 0


def test_zone_changes_reach_the_right_environments(both):
    added = {"name": "more", "shape": {"type": "sphere", "radius": {"min": 0.1, "max": 0.5}}, "position": [2, 0, 1]}
    whole, split = both
    for sim in both:
        sim.step()
        sim.zones.edit({"action": "set", "zone": "wall", "margin": 0.3, "envs": [0, 3]})
        sim.zones.edit({"action": "set", "zone": "person_head", "on": False})
        sim.step()
    alike(whole, split)
    assert (split.zones.values[:, 0, 6] == 0.3).tolist() == [True, False, False, True, False]
    split.zones.edit({"action": "add", "zone": added, "envs": [2, 4]})
    slot = split.zones.names.index("more")
    assert Frames(split).unpack(Frames(split).pack(4).numpy())["on"][slot] and not Frames(split).unpack(Frames(split).pack(3).numpy())["on"][slot]
    split.zones.edit({"action": "set", "zone": "more", "on": True})
    assert len(split.zones.attached) == len(split.zones.names) == slot + 1
    split.zones.edit({"action": "add", "zone": {**added, "name": "all"}})
    assert len(set(split.zones.values[:, slot + 1, 0].tolist())) == 5, "random sizes differ, also between processes"
    for change, reason in (({"zone": "wall", "margin": 1, "envs": [5]}, "from 0 to 4"), ({"zone": "nothing", "margin": 1}, "no zone 'nothing'")):
        with pytest.raises(ValueError, match=reason):
            split.zones.edit({"action": "set", **change})
    split.step()


def test_a_split_run_is_watched_stopped_and_goes_on_with_other_processes(tmp_path, monkeypatch, device):
    config = make_config(run={"num_envs": 6, "episodes_per_env": 3, "episode_length_s": 1}, zones={"items": [NEAR]}, output={"folder": str(tmp_path / "runs"), "record_env": 4})
    whole, summary = runner.run(config, device=device)
    watcher = Watcher(tmp_path / "split", [{"open": 5}])
    config.output.folder = str(tmp_path / "split")
    with stop_after(monkeypatch, 1.5):
        folder, part = runner.run(config, device=device, processes=3)
    config.output.folder = str(tmp_path / "runs")
    assert read_json(folder / "status.json")["state"] == "stopped" and 6 <= part["episodes"]["total"] < 18 and (folder / FILE).exists()
    assert watcher.messages["env"]["env"] == 5 and len(watcher.messages["grid"]["now"]) == 6 and watcher.messages["zones"]["env"] == 5
    kept = rows(folder)
    config.output.folder = str(tmp_path / "split")
    folder, resumed = runner.run(config, device=device, folder=folder, resume=True, processes=2)
    same_episodes(rows(whole), rows(folder))
    assert all(row in rows(folder) for row in kept) and resumed["episodes"] == summary["episodes"]
    frames = np.load(folder / "replay.npz")["frames"]
    assert sorted(set(frames[:, 1])) == [0, 1, 2]
    assert abs(len(frames) * 0.05 - sum(float(r["duration_s"]) for r in rows(folder) if r["environment"] == "4")) < 0.3


def test_a_run_with_changed_zones_keeps_its_episodes_when_it_goes_on(tmp_path, monkeypatch, device):
    """The changes are made again after the finished episodes were put back."""
    config = make_config(run={"num_envs": 4, "episodes_per_env": 3, "episode_length_s": 0.5}, zones={"items": [WALL]}, output={"folder": str(tmp_path)})
    with stop_after(monkeypatch, 0.8, {"action": "set", "zone": "wall", "margin": 0.02}):
        folder, part = runner.run(config, device=device, processes=2)
    kept = rows(folder)
    assert len(kept) == part["episodes"]["total"] >= 4 and part["changes"] == 1
    simulated = []
    step = Split.step
    monkeypatch.setattr(Split, "step", lambda self: (step(self), simulated.append(int(self.episode.min()))))
    folder, summary = runner.run(config, device=device, folder=folder, resume=True, processes=2)
    assert simulated[0] >= 1, "finished episodes are not simulated again"
    assert summary["episodes"]["total"] == 12 and summary["edited"] and all(row in rows(folder) for row in kept)


def test_a_split_run_goes_on_until_it_is_precise_enough(tmp_path, device):
    target = {"metric": "success_rate", "half_width": 0.1, "max_rounds": 5}
    config = make_config(run={"episodes_per_env": 1, "episode_length_s": 0.1, "target_precision": target}, controller={"type": "helpers:Still"}, output={"folder": str(tmp_path)})
    watcher = Watcher(tmp_path)
    folder, summary = runner.run(config, device=device, processes=2)
    assert summary["target_precision"]["rounds"] == 2 and summary["target_precision"]["reached"] and len(rows(folder)) == 16
    time.sleep(0.3)
    assert watcher.messages["grid"]["now"] == [ALL_DONE] * 8


@pytest.mark.parametrize("person", [{}, {"human": {"type": "scripted", "speed": 1, "behavior": {"type": "sequence", "params": {"activities": [{"walk": [1, 1]}]}}}}], ids=["alone", "person"])
def test_a_process_that_is_killed_ends_the_run_with_a_reason(person, tmp_path, monkeypatch, device):
    step = Split.step

    def losing(self):
        step(self)
        if (self.episode >= 1).all():
            self.parts[1][1].kill()

    monkeypatch.setattr(Split, "step", losing)
    config = make_config(run={"num_envs": 4, "episode_length_s": 0.3}, output={"folder": str(tmp_path), "record_env": 3}, **person)
    with pytest.raises(SimulationError, match="one of the processes ended early"):
        runner.run(config, device=device, processes=2)
    folder = next(tmp_path.glob("test-*"))
    assert len(rows(folder)) == 4 and (folder / FILE).exists(), "what was finished is kept"
    with np.load(folder / "replay.npz") as data:
        assert set(data["frames"][:, 1]) >= {0} and len(data["contacts"]) == 0, "also of the recorded environment, which the lost process had"
    assert read_json(folder / "status.json")["state"] == "failed"
    if person:  # what the other process knows is kept, and the gap is reported
        with np.load(folder / "human.npz") as data:
            assert set(data["environment"]) == {0, 1} and data["lost"] == 1
        assert "entries are missing" in read_json(folder / "summary.json")["warnings"][-1]


def test_an_error_in_your_own_code_is_reported(tmp_path, capfd, device):
    config = make_config(run={"num_envs": 2}, controller={"type": "test_split:Broken"}, output={"folder": str(tmp_path)})
    with pytest.raises(ZeroDivisionError):
        runner.run(config, device=device, processes=2)
    assert "in act" in capfd.readouterr().err, "with the place where it happened"


class Broken(Controller):
    mode = "joint_velocity"

    def act(self, observation):
        return 1 / 0


@pytest.mark.parametrize("how", [signal.SIGINT, signal.SIGKILL])
def test_nothing_is_left_when_a_split_run_is_ended(how, tmp_path, device):
    """Ctrl+C in a terminal reaches all processes at once. The run stops as usual and can go on, with as many processes as before."""
    raw = raw_config(run={"num_envs": 4, "episodes_per_env": 200, "episode_length_s": 0.3}, output={"folder": str(tmp_path / "runs")}, zones={"items": [WALL]})
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(raw))
    command = [sys.executable, "-m", "hrisim.cli", "run", str(tmp_path / "run.yaml"), "--device", device, "--processes", "2"]
    run = subprocess.Popen(command, cwd=tmp_path, stdout=subprocess.DEVNULL, start_new_session=True)
    status = lambda: next((read_json(p) for p in (tmp_path / "runs").glob("*/status.json")), {})
    until(lambda: status().get("state") == "running" and status().get("episodes_done", 0) > 0)
    members = group(run.pid)
    assert len(members) >= 3
    os.killpg(run.pid, how) if how == signal.SIGINT else os.kill(run.pid, how)
    run.wait(30)
    until(lambda: not group(run.pid))
    if how == signal.SIGINT:
        folder = next((tmp_path / "runs").glob("*/status.json")).parent
        assert status()["state"] == "stopped" and status()["processes"] == 2 and len(rows(folder)) > 0 and (folder / FILE).exists()
        assert json.loads((folder / "summary.json").read_text())["episodes"]["total"] == len(rows(folder))


def group(leader):
    """The processes that were started together with this one and still run."""
    found = subprocess.run(["ps", "-eo", "pid,pgid,stat"], capture_output=True, text=True).stdout.splitlines()[1:]
    return [int(pid) for pid, pgid, stat in map(str.split, found) if int(pgid) == leader and not stat.startswith("Z")]


def until(true, seconds=60):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it took too long"
        time.sleep(0.05)
