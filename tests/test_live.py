"""The run's live connection, zone changes during a run, the viewer's recording, status file and MLflow."""

import asyncio
import csv
import json
import threading
import time

import numpy as np
import pytest
import torch
from conftest import WALL, make_config
from websockets.asyncio.client import connect

from hrisim import cli
from hrisim.runs import runner, tracking, viewer
from hrisim.runs.live import ALL_DONE, Channel, Live
from hrisim.simulator.loop import Simulation
from hrisim.simulator.metrics import RESULTS
from hrisim.runs.results import write


class Watcher:
    """Connects to a run as the website server would, keeps the newest message of each kind, and can send requests."""

    def __init__(self, folder, requests=(), when=lambda messages: True, wait_s=0):
        """wait_s: how long to wait before connecting, once the run is ready."""
        self.messages, self.answers, self.requests, self.when = {}, [], list(requests), when
        threading.Thread(target=lambda: asyncio.run(self._watch(folder, wait_s)), daemon=True).start()

    async def _watch(self, folder, wait_s):
        for _ in range(3000):
            found = [s for s in (json.loads(p.read_text()) for p in folder.glob("*/status.json")) if s["state"] == "running"]
            if found:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(wait_s)
        async with connect(f"ws://127.0.0.1:{found[0]['live_port']}") as connection:
            async for text in connection:
                message = json.loads(text)
                self.messages[message["type"]] = message
                if message["type"] == "answer":
                    self.answers.append(message)
                if self.requests and self.when(self.messages):
                    await connection.send(json.dumps(self.requests.pop(0)))


def small(tmp_path, **sections):
    defaults = {"run": {"num_envs": 8, "episodes_per_env": 2, "episode_length_s": 2}, "zones": {"items": [WALL]}, "output": {"folder": str(tmp_path)}}
    return make_config(**defaults | sections)


def rows(folder):
    with open(folder / "episodes.csv") as file:
        return list(csv.DictReader(file))


def test_a_zone_change_applies_at_the_next_control_step(tmp_path, device):
    sim = Simulation(small(tmp_path), device)
    live = Live(sim, Channel(), log=tmp_path / "changes.jsonl")
    sim.step()
    before = sim.zones.clearance[:, :, 0].clone()
    everywhere = {"action": "set", "zone": "wall", "position": [0, 0, 0.5], "size": [3, 3, 3], "envs": [2, 5]}
    live.channel.requests.put({"change": everywhere})
    assert torch.equal(sim.zones.clearance[:, :, 0], before), "nothing changes before the next control step"
    live.handle(0.01)
    sim.step()
    inside = (sim.zones.clearance[:, :, 0] < 0).any(1)
    assert inside.tolist() == [i in (2, 5) for i in range(8)], "and then only in the chosen environments"
    summary = write(tmp_path, sim, {}, len(live.changes))
    assert summary["edited"] and summary["changes"] == 1
    assert json.loads((tmp_path / "changes.jsonl").read_text())["change"] == everywhere


def test_zone_changes_last_beyond_a_reset_and_impossible_ones_are_refused(tmp_path, device):
    random_wall = {**WALL, "position": [0.6, {"min": 0.3, "max": 0.4}, 0.2]}
    person = {"name": "person", "attach_to": "human"}
    config = small(tmp_path, zones={"capacity": 11, "items": [random_wall, person]}, human={"type": "scripted", "motion": "walk_in", "speed": 1})
    sim = Simulation(config, device)
    sim.step()
    sim.zones.edit({"action": "set", "zone": "wall", "position": [0.1, 0.2, 0.3], "margin": 0.05})
    sim.ended[:] = True
    sim.step()  # every environment starts again, and the wall's position is drawn again
    assert torch.allclose(sim.zones.values[:, 0, 3:7], torch.tensor([0.1, 0.2, 0.3, 0.05], device=device))
    refused = {
        "moves with the human": {"action": "set", "zone": "person_head", "position": [0, 0, 0]},
        "all 11 zone slots are used": {"action": "add", "zone": {"name": "more", "shape": {"type": "sphere", "radius": 0.1}}},
        "no zone 'nothing'": {"action": "remove", "zone": "nothing"},
        "size must be 3 numbers": {"action": "set", "zone": "wall", "size": [1]},
        "envs must be a list": {"action": "set", "zone": "wall", "on": False, "envs": [8]},
    }
    for reason, change in refused.items():
        with pytest.raises(ValueError, match=reason):
            sim.zones.edit(change)
    sim.zones.edit({"action": "set", "zone": "person_head", "margin": 0.1, "on": False})


def test_an_added_zone_counts_and_a_removed_one_stops_counting(tmp_path, device):
    sim = Simulation(small(tmp_path, zones={"capacity": 2, "items": [{**WALL, "position": [5, 5, 0]}]}), device)
    sim.step()
    sim.zones.edit({"action": "add", "zone": {"name": "around", "shape": {"type": "sphere", "radius": 2}}, "envs": [1]})
    sim.step()
    assert (sim.zones.clearance[1, :, 1] < 0).any() and (sim.zones.clearance[0, :, 1] >= 1000).all()
    sim.zones.edit({"action": "remove", "zone": "around"})
    sim.step()
    assert (sim.zones.clearance[:, :, 1] >= 1000).all()
    write(tmp_path, sim, {}, 2)
    assert "around" in (tmp_path / "summary.json").read_text(), "its earlier violations keep its name"


def test_the_final_grid_and_totals_match_the_csv(tmp_path, device):
    watcher = Watcher(tmp_path)
    folder, summary = runner.run(small(tmp_path), device=device)
    time.sleep(0.5)
    grid, progress, table = watcher.messages["grid"], watcher.messages["progress"], rows(folder)
    assert all(state == ALL_DONE for state in grid["now"]) and grid["episodes"] == [2] * 8
    last = sorted((int(r["environment"]), RESULTS.index(r["result"]), int(r["violated"])) for r in table if r["episode"] == "1")
    assert list(zip(range(8), grid["last"], grid["violated"])) == last
    assert progress["episodes_done"] == len(table) == 16
    assert {k: progress["counts"][k] for k in RESULTS} == {k: summary["episodes"][k] for k in RESULTS}
    assert progress["success_rate"] == summary["metrics"]["success_rate"]


def test_a_stopped_run_keeps_only_its_finished_episodes(tmp_path, device):
    config = small(tmp_path, run={"num_envs": 8, "episodes_per_env": 20, "episode_length_s": 2})
    watcher = Watcher(tmp_path, [{"stop": True}], when=lambda m: m.get("progress", {}).get("episodes_done", 0) > 0)
    folder, summary = runner.run(config, device=device)
    for _ in range(40):
        if not watcher.answers:
            time.sleep(0.05)
    table = rows(folder)
    assert 0 < len(table) == summary["episodes"]["total"] < summary["episodes"]["planned"] == 160
    assert sum(summary["episodes"][k] for k in RESULTS) == len(table) and summary["episodes"]["invalid"] == 0
    assert json.loads((folder / "status.json").read_text())["state"] == "stopped" and watcher.answers[0]["ok"]


def test_the_status_file_follows_the_run(tmp_path, device):
    folder, _ = runner.run(small(tmp_path), device=device)
    status = json.loads((folder / "status.json").read_text())
    assert status["state"] == "finished" and status["live_port"] and status["viewer_port"] and status["episodes_done"] == 16
    everywhere = {"name": "everywhere", "shape": {"type": "sphere", "radius": 5}}
    with pytest.raises(Exception, match="no fair start"):
        runner.run(make_config(output={"folder": str(tmp_path / "bad")}, zones={"items": [everywhere]}), device=device)
    status = json.loads(next((tmp_path / "bad").glob("*/status.json")).read_text())
    assert status["state"] == "failed" and "no fair start" in status["error"]


def test_the_recorded_environment_covers_its_episodes(tmp_path, device, capsys):
    folder, summary = runner.run(small(tmp_path, output={"folder": str(tmp_path), "record_envs": 4}), device=device)
    data = np.load(folder / "replay.npz")
    frames = data["frames_3"]
    times = frames[:, 0]
    durations = [float(r["duration_s"]) for r in rows(folder) if r["environment"] == "3"]
    assert abs(len(frames) * 0.05 - sum(durations)) < 0.2, "20 frames per simulated second, for its two counted episodes"
    assert (np.diff(times) < 0).sum() == 1, "time starts again once, at the second episode"
    (folder / "config.yaml").unlink()  # it may name classes that are not there any more
    assert cli.main(["replay", str(folder), "--env", "5"]) == 1 and "environment 5 was not recorded, only 0 to 3" in capsys.readouterr().err
    shown = viewer.replay(folder, env=3)
    for _ in range(100):
        if shown.viewer.frame is None:
            time.sleep(0.05)
    assert shown.frames == len(frames)
    shown.viewer.draw(shown.viewer.frame)
    shown.viewer.close()


def drawing(monkeypatch, on):
    """A browser counts as watching only once it has sent where its camera is, so tests pretend instead."""
    monkeypatch.setattr(viewer.Viewer, "watched", property(lambda self: on))


def test_watching_changes_no_results(tmp_path, device, monkeypatch):
    config = small(tmp_path, run={"num_envs": 16, "episodes_per_env": 2, "episode_length_s": 3})
    alone, _ = runner.run(config, device=device)
    watcher = Watcher(tmp_path, [{"open": 3}])
    drawing(monkeypatch, True)
    watched, _ = runner.run(config, device=device)
    assert watcher.messages["env"]["env"] == 3, "somebody did watch"
    first, second = rows(alone), rows(watched)
    assert [r["result"] for r in first] == [r["result"] for r in second]
    for a, b in zip(first, second):
        for key in ("duration_s", "min_clearance_m", "path_length_m", "effort_n2m2s"):
            if a[key]:
                assert abs(float(a[key]) - float(b[key])) <= 1e-3 * max(abs(float(a[key])), 1e-3), (key, a[key], b[key])


@pytest.mark.gpu
def test_watching_costs_less_than_5_percent(tmp_path, monkeypatch):
    """Close other programs that use the GPU first. A browser on the same computer costs more, which this cannot measure."""
    speeds = {True: [], False: []}
    for k, watched in enumerate([False, True, False, True, False]):
        folder = tmp_path / str(k)
        config = make_config(run={"num_envs": 1024, "episodes_per_env": 1000, "episode_length_s": 3}, zones={"items": [WALL]}, output={"folder": str(folder)})
        drawing(monkeypatch, watched)
        if watched:
            Watcher(folder, [{"open": 7}, {"stop": True}], when=lambda m: m.get("progress", {}).get("simulated_s", 0) > 20)
        else:  # nobody listens until the end
            Watcher(folder, [{"stop": True}], wait_s=10)
        speeds[watched].append(runner.run(config)[1]["speed"]["times_real_time"])
    cost = 1 - np.mean(speeds[True]) / np.mean(speeds[False])
    assert cost < 0.05, speeds


def test_mlflow_keeps_the_run_and_its_failure_stops_nothing(tmp_path, device, monkeypatch):
    import mlflow

    runner.run(small(tmp_path), device=device)
    mlflow.set_tracking_uri(tracking.store(tmp_path))
    found = mlflow.search_runs(experiment_names=["test"])
    assert len(found) == 1 and found.iloc[0]["status"] == "FINISHED" and found.iloc[0]["metrics.episodes_total"] == 16
    monkeypatch.setattr(tracking, "store", lambda folder: "sqlite:////nonexistent/folder/mlflow.db")
    said = []
    folder, summary = runner.run(small(tmp_path / "other"), device=device, report=said.append)
    assert summary["episodes"]["total"] == 16 and any("MLflow does not log this run" in text for text in said)
