"""Whole runs, from a config to the result files."""

import csv
import json
import sys
from pathlib import Path

import pytest
import torch
from conftest import WALL, make_config, raw_config

from hrisim import cli
from hrisim import config as configs
from hrisim.robot import controllers
from hrisim.runs import results, runner
from hrisim.runs.folders import read_json
from hrisim.simulator import statistics
from hrisim.simulator.loop import Simulation, SimulationError
from hrisim.simulator.metrics import VALUES
from hrisim.runs.runner import run


def start(config, device, steps=1):
    sim = Simulation(config, device)
    for _ in range(steps):
        sim.step()
    return sim


def read(folder):
    with open(folder / "episodes.csv") as file:
        return list(csv.DictReader(file)), json.loads((folder / "summary.json").read_text())


def test_result_files(tmp_path, device):
    config = make_config(output={"folder": str(tmp_path)}, zones={"items": [WALL]})
    folder, summary = run(config, device=device)
    rows, stored = read(folder)
    assert [(int(r["environment"]), int(r["episode"])) for r in rows] == [(e, k) for e in range(8) for k in range(2)]
    assert stored == summary and summary["episodes"]["total"] == 16 and summary["episodes"]["success"] >= 15
    assert summary["metrics"]["success_rate"]["episodes"] == 16 and set(summary["zones"]) == {"wall"}
    for row in rows:
        assert 0.5 <= float(row["duration_s"]) <= 3 and float(row["path_length_m"]) > 0 and float(row["effort_n2m2s"]) > 0
        assert (row["violated"] == "1") == (float(row["min_clearance_m"]) < 0) == (row["violated_zones"] == "wall") == bool(row["speed_in_violation_mps"])
    assert (folder / "config.resolved.yaml").exists()


def test_same_starts_whether_there_are_8_or_64_environments(device):
    """Environment 3 must not change when others are added, also in later episodes."""
    sims = [start(make_config(run={"num_envs": n}, zones={"items": [{**WALL, "margin": {"min": 0, "max": 0.05}}]}), device) for n in (8, 64)]
    for _ in range(3):
        small, large = ([t[3].clone() for t in (s.start_q, s.task.position, s.zones.values)] for s in map(remember, sims))
        assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(small, large))


def remember(sim):
    """End every episode, draw the next starts, and keep the joint positions."""
    sim.episode += 1
    sim.ended[:] = True
    sim.reset()
    sim.start_q = sim.physics.q.clone()
    return sim


def test_adding_a_zone_does_not_change_the_goals(device):
    far = {**WALL, "position": [3, 3, 0.2]}
    without, with_zone = (start(make_config(**z), device) for z in ({}, {"zones": {"items": [far]}}))
    assert torch.equal(without.task.position, with_zone.task.position)


def test_a_command_that_is_not_a_number_fails_only_its_own_episode(tmp_path, device):
    config = make_config(controller={"type": "helpers:BreaksInEnvironmentTwo"}, output={"folder": str(tmp_path)})
    rows, summary = read(run(config, device=device)[0])
    failed = {int(r["environment"]) for r in rows if r["result"] == "failure"}
    assert failed == {2} and summary["episodes"]["failure"] == 2 and summary["episodes"]["invalid"] == 0


def test_a_command_that_is_not_a_number_never_reaches_the_physics(device):
    sim = start(make_config(controller={"type": "helpers:BreaksInEnvironmentTwo"}), device)
    assert (sim.physics.target_velocity[2] == 0).all() and sim.physics.target_velocity.isfinite().all()
    assert (sim.physics.target_velocity[3] != 0).any()


def test_invalid_episodes_keep_their_row_but_not_their_influence(device, tmp_path):
    sim = start(make_config(run={"episode_length_s": 0.2}), device)
    sim.physics.qd[5, 0] = float("nan")
    while not sim.done():
        sim.step()
    summary = results.write(tmp_path, sim, {})
    rows, _ = read(tmp_path)
    assert [r["result"] for r in rows if r["environment"] == "5"] == ["invalid", "timeout"] and len(rows) == 16
    assert summary["metrics"]["success_rate"]["episodes"] == 15 and "6.2%" in summary["warnings"][0]


def test_extra_episodes_are_not_counted(device):
    sim = start(make_config(run={"episodes_per_env": 1, "episode_length_s": 0.1}), device, 10)
    first = sim.metrics.values.clone()
    for _ in range(25):
        sim.step()
    assert (sim.episode == 3).all() and torch.equal(first.nan_to_num(), sim.metrics.values.nan_to_num())


def test_timeouts_come_at_the_right_time(device):
    sim = start(make_config(controller={"type": "helpers:Still"}, run={"episode_length_s": 0.5}), device, 49)
    assert (sim.episode == 0).all()
    sim.step()
    assert (sim.episode == 1).all() and (sim.metrics.values[:, 0, VALUES.index("duration_s")] - 0.5).abs().max() < 1e-5


def test_an_impossible_start_stops_the_run_and_names_the_zone(device):
    around_the_robot = {"name": "trap", "shape": {"type": "sphere", "radius": 2}}
    with pytest.raises(SimulationError, match="no fair start in 100 random draws.*'trap'"):
        sim = start(make_config(zones={"items": [around_the_robot]}), device, 100)
        sim.done()


def test_an_unfair_start_waits_and_is_drawn_again(device):
    """A wall close to the arm makes some random starts unfair."""
    near = {"name": "near", "shape": {"type": "box", "size": [0.2, 0.2, 0.2]}, "position": [0.45, {"min": -0.3, "max": 0.3}, 0.45]}
    sim = start(make_config(run={"num_envs": 128}, robot={"start_noise": 0.4}, zones={"items": [near]}), device)
    waiting = sim.metrics.held.clone()
    assert 0 < waiting.sum() < 128
    assert (sim.physics.target_velocity[waiting] == 0).all() and (sim.physics.target_velocity[~waiting] != 0).any()
    assert (sim.metrics.totals["tick"][waiting] == 0).all() and (sim.metrics.totals["tick"][~waiting] == 5).all()
    for _ in range(60):
        sim.step()
        fresh = sim.metrics.steps == 1
        assert (sim.zones.blocked[fresh] < 0).all()
    assert not sim.metrics.held.any() and sim.rejected.sum() >= waiting.sum()


def test_confidence_intervals():
    assert statistics.rate(0, 100)["low"] == 0 and 0.03 < statistics.rate(0, 100)["high"] < 0.04
    half = statistics.rate(50, 100)
    assert abs(half["low"] - 0.4038) < 1e-3 and abs(half["high"] - 0.5962) < 1e-3
    mean = statistics.average(torch.tensor([1.0, 2.0, 3.0, float("nan")]))
    assert mean["episodes"] == 3 and mean["value"] == 2 and abs(mean["high"] - 2 - 1.96 / 3**0.5) < 1e-6
    assert statistics.rate(0, 0)["value"] is None and statistics.average(torch.tensor([float("nan")]))["value"] is None


def test_command_line(tmp_path, capsys, device):
    import yaml

    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text(yaml.safe_dump(raw_config(run={"num_envs": 2, "episodes_per_env": 1}, output={"folder": str(tmp_path / "runs")})))
    bad.write_text(yaml.safe_dump(raw_config(run={"num_envs": 0}, robot={"colour": "red"})))
    assert cli.main(["check", str(good)]) == 0 and cli.main(["check", str(bad)]) == 1
    assert "2 problems" in capsys.readouterr().err
    assert cli.main(["run", str(tmp_path / "missing.yaml")]) == 1
    assert cli.main(["run", str(good), "--device", device]) == 0
    assert "Success rate" in capsys.readouterr().out and len(list((tmp_path / "runs").glob("test-*/episodes.csv"))) == 1


def test_the_gpu_is_used_if_there_is_one(tmp_path, capsys, monkeypatch):
    """The website gives no device either."""
    import warp
    import yaml

    file, used = tmp_path / "run.yaml", []
    file.write_text(yaml.safe_dump(raw_config()))

    def fake(config, source, device, *rest):
        used.append(device)
        raise SimulationError("enough")

    monkeypatch.setattr(runner, "run", fake)
    for gpu in (True, False):
        monkeypatch.setattr(warp, "is_cuda_available", lambda: gpu)
        for given in ([], ["--device", "cpu"], ["--device", "cuda:0"]):
            assert cli.main(["run", str(file), *given]) == 1
    assert used == ["cuda:0", "cpu", "cuda:0", "cpu", "cpu"], "a GPU that was asked for but is not there is an error"
    said = capsys.readouterr()
    assert said.out.count("so this runs on the CPU") == 1 and said.err.count("Use --device cpu") == 1
    monkeypatch.setattr(warp, "is_cuda_available", lambda: True)
    assert cli.main(["run", str(file), "--processes", "2"]) == 1 and "more than 1 needs --device cpu" in capsys.readouterr().err


def test_a_run_split_between_processes_has_the_same_episodes(tmp_path, monkeypatch):
    """Also with a controller of your own, known by its short name, and with parts of different size."""
    monkeypatch.setattr(controllers, "BUILT_IN", dict(controllers.BUILT_IN))
    monkeypatch.setattr(configs, "allowed", [])
    configs.allow("helpers:Homes")
    near = {**WALL, "position": [0.6, {"min": 0.3, "max": 0.4}, 0.2]}
    config = make_config(run={"num_envs": 5, "episode_length_s": 0.5}, controller={"type": "Homes"}, zones={"items": [near]}, output={"folder": str(tmp_path)})
    runs = [run(config, device="cpu", processes=processes)[0] for processes in (1, 2)]
    (whole, one), (split, two) = map(read, runs)
    assert [(r["environment"], r["episode"], r["result"], r["draws"]) for r in whole] == [(r["environment"], r["episode"], r["result"], r["draws"]) for r in split]
    assert len({r["min_clearance_m"] for r in split}) == len(split) == 10, "every environment has its own starts"
    for a, b in zip(whole, split):
        assert float(a["min_clearance_m"]) == pytest.approx(float(b["min_clearance_m"]), abs=1e-3)
    assert one["episodes"] == two["episodes"] and one["zones"] == two["zones"] and read_json(runs[1] / "status.json")["state"] == "finished"


def test_an_error_in_one_process_ends_the_whole_run(tmp_path):
    trap = {"name": "trap", "shape": {"type": "sphere", "radius": 2}}
    config = make_config(run={"num_envs": 2}, zones={"items": [trap]}, output={"folder": str(tmp_path)})
    with pytest.raises(SimulationError, match="environment [01]: no fair start.*'trap'"):
        run(config, device="cpu", processes=2)
    assert read_json(next(tmp_path.glob("test-*")) / "status.json")["state"] == "failed"
    with pytest.raises(ValueError, match="only a run on the CPU"):
        run(config, device="cuda:0", processes=2)


@pytest.mark.gpu
def test_a_thousand_environments_run_in_real_time():
    """Arms with every zone slot in use, carts, drones and robots with legs. Close other programs that use the GPU."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))
    from speed import in_own_process

    for kind in ("", "--safety", "--cart", "--drone", "--walker"):
        result = in_own_process(1024, kind)
        assert result["times_real_time"] > 1 and result["memory_gb"] < 8 and result["stable"], result
