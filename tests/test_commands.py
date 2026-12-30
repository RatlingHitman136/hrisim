"""Commands that say where to go: joint positions and end-effector poses."""

import dataclasses

import pytest
import torch
from conftest import WALL, make_config, raw_config

from hrisim.config import check
from hrisim.robot import FR3, Controller
from hrisim.simulator.loop import Simulation, SimulationError
from hrisim.simulator.metrics import RESULTS, VALUES
from hrisim.simulator.monitor import STOPPED

BOTH = ["helpers:ReachesByJoints", "helpers:ReachesByPose"]
FILTERS = [[], [{"type": "cbf"}]]
LIMP = dataclasses.replace(FR3, velocity_gain=(0.0,) * 7)
FAR_AWAY = {**WALL, "position": [-1.5, 0, 0.2]}


class Telepathic(Controller):
    mode = "telepathy"

    def act(self, observation):
        return None


def value(sim, name):
    return sim.metrics.values[:, 0, VALUES.index(name)]


def finish(sim):
    while not sim.done():
        sim.step()
    return sim


def test_a_joint_position_is_a_spring_with_a_damper(device):
    """The torque of the motors is stiffness * error - damping * speed, at every physics step."""
    sim = Simulation(make_config(controller={"type": "helpers:JointsTo", "params": {"by": 0.02}, "rate_hz": 500}), device)
    stiffness, damping = (torch.tensor(v, device=device) for v in (FR3.position_gain, FR3.velocity_gain))
    sim.step()
    for step in range(200):
        before = sim.physics.q[:, :7].clone()
        sim.step()
        expected = stiffness * (sim.controller.goal - before) - damping * sim.physics.qd[:, :7]
        given = sim.physics.torque - sim.physics.gravity[:, :7]  # the robot holds up its own weight in addition
        assert torch.allclose(given, expected, atol=0.05), step
    assert (sim.physics.q[:, :7] - sim.controller.goal).abs().max() < 0.005


def test_a_far_joint_position_respects_the_top_speed_and_does_not_overshoot(device):
    sim, most = Simulation(make_config(controller={"type": "helpers:JointsTo", "params": {"by": 1.5}}), device), 0
    for _ in range(200):
        sim.step()
        assert sim.physics.qd[:, 0].max() < 1.05 * FR3.max_velocity[0]
        most = max(most, (sim.physics.q[:, 0] - sim.controller.goal[:, 0]).max().item())
    assert most < 0.02 and (sim.physics.q[:, 0] - sim.controller.goal[:, 0]).abs().max() < 0.01


def test_the_gains_can_be_set(device):
    def after(**robot):
        sim = Simulation(make_config(controller={"type": "helpers:JointsTo"}, robot=robot), device)
        for _ in range(12):
            sim.step()
        return (sim.controller.goal - sim.physics.q[:, :7])[:, 0].mean().item()

    normal, soft, stiff = after(), after(position_gain=200), after(position_gain=[3000.0] * 4 + [900.0] * 3)
    assert 0 < stiff < normal < soft
    assert after(position_gain=2000, velocity_gain=200) == pytest.approx(normal, abs=0.02), "with their ratio unchanged, only the force differs"


@pytest.mark.parametrize("filters", FILTERS, ids=["alone", "filtered"])
@pytest.mark.parametrize("controller", BOTH)
def test_both_reach_every_goal(controller, filters, device):
    sim = finish(Simulation(make_config(controller={"type": controller}, filters=filters, zones={"items": [FAR_AWAY]}, run={"episodes_per_env": 1, "episode_length_s": 5}), device))
    assert (sim.metrics.result == RESULTS.index("success")).all()
    assert (value(sim, "clamped_steps") == 0).all() and (value(sim, "missed_pose_steps") < 40).all(), "only until the inverse kinematics has settled"


def test_poses_are_enough_to_pick_and_place(device):
    sim = finish(Simulation(make_config(controller={"type": "helpers:ReachesByPose"}, task={"type": "pick_and_place"}, run={"episodes_per_env": 1, "episode_length_s": 15}), device))
    assert (sim.metrics.result == RESULTS.index("success")).all()


@pytest.mark.parametrize("controller", BOTH)
def test_the_filter_prevents_every_violation_of_fixed_zones(controller, device):
    zones = {"items": [{"name": "machine", "shape": {"type": "box", "size": [0.3, 0.2, 0.5]}, "position": [0.55, {"min": 0.2, "max": 0.4}, 0.25]},
                       {"name": "shelf", "shape": {"type": "sphere", "radius": {"min": 0.05, "max": 0.15}}, "position": [0.45, -0.3, 0.45]}]}  # fmt: skip
    share = []
    for filters in FILTERS:
        config = make_config(run={"num_envs": 48, "episodes_per_env": 1, "episode_length_s": 3}, robot={"start_noise": 0.05}, controller={"type": controller}, filters=filters, zones=zones)
        sim, start = Simulation(config, device), torch.full((48,), 9.0, device=device)
        while not sim.done():
            sim.step()
            start = torch.where((sim.metrics.steps == 1) & (sim.episode == 0), sim.zones.clearance.amin((1, 2)), start)
        promised = start > 0.005
        assert promised.float().mean() > 0.7
        share.append((value(sim, "min_clearance_m")[promised] < 0).float().mean().item())
    assert share[0] > 0.05 and share[1] == 0, share


@pytest.mark.parametrize("controller", ["helpers:JointsTo", "helpers:PoseOf"])
def test_a_protective_stop_brakes_and_then_goes_on(controller, device):
    appears = {"name": "everywhere", "shape": {"type": "sphere", "radius": 3}, "active": [[0.1, 0.8]]}
    params = {"by": 1.0} if controller.endswith("JointsTo") else {"x": 0.7}
    sim = Simulation(make_config(run={"episode_length_s": 5}, controller={"type": controller, "params": params}, zones={"items": [appears]}, monitor={"mode": "stop", "reaction_time_s": 0}), device)
    for _ in range(70):
        sim.step()
    there = sim.physics.q[:, :7].clone()
    assert (sim.monitor.phase == STOPPED).all() and sim.physics.qd[:, :7].abs().max() < 0.02
    for _ in range(50):
        sim.step()
    assert ((sim.physics.q[:, :7] - there).abs().amax(1) > 0.1).all() and (sim.monitor.stops == 1).all()


def test_positions_beyond_the_joint_limits_are_clamped_and_counted(device):
    sim = Simulation(make_config(controller={"type": "helpers:JointsTo", "params": {"by": 9.0}}), device)
    for _ in range(200):
        sim.step()
    assert (sim.metrics.clamped == 200).all() and (sim.physics.q[:, 0] - FR3.upper[0]).abs().max() < 0.02


def test_a_pose_out_of_reach_is_counted_and_harmless(device):
    count = lambda x: [sim := Simulation(make_config(controller={"type": "helpers:PoseOf", "params": {"x": x}}), device), [sim.step() for _ in range(150)]][0]
    near, far = count(0.5), count(2.0)
    assert (near.metrics.missed < 40).all() and (far.metrics.missed == 150).all()
    assert torch.isfinite(far.physics.q).all() and far.physics.qd[:, :7].abs().max() < 0.2, "the arm stretches out and rests"


def test_a_pose_that_is_not_a_number_fails_only_its_own_episode(device):
    sim = finish(Simulation(make_config(controller={"type": "helpers:PoseOf", "params": {"broken": True}}, run={"episode_length_s": 0.5}), device))
    failed = sim.metrics.result == RESULTS.index("failure")
    assert failed[1, 0] and failed.sum() == 1, "the next episode there is a normal one"


def test_a_pose_of_the_wrong_shape_is_an_error(device, monkeypatch):
    sim = Simulation(make_config(controller={"type": "helpers:PoseOf"}), device)
    monkeypatch.setattr(sim.controller, "act", lambda observation: torch.zeros(8, 6, device=device))
    with pytest.raises(SimulationError, match=r"\(8, 6\), expected \(8, 7\)"):
        sim.step()


def test_mistakes_are_said_before_the_run():
    problems = lambda **sections: "\n".join(check(raw_config(**sections))[1])
    assert "robot.position_gain: has no effect here, because the controller commands joint_velocity" in problems(robot={"position_gain": 5})
    assert "robot.position_gain: needs one value, or 7, has 2" in problems(robot={"position_gain": [1, 2]}, controller={"type": "helpers:JointsTo"})
    assert "robot.velocity_gain" in problems(robot={"velocity_gain": -1})
    cart = dict(robot={"type": "cart", "start_noise": 0}, task={"type": "go_to"})
    assert "commands joint_position. That needs an arm with a fixed base" in problems(**cart, controller={"type": "helpers:JointsTo"})
    assert "robot.velocity_gain: only for arms with a fixed base" in problems(robot={**cart["robot"], "velocity_gain": 5}, task=cart["task"], controller={"type": "drive_to"})
    limp = "test_commands:LIMP"
    assert "a velocity_gain above 0" in problems(robot={"type": limp}, controller={"type": "helpers:JointsTo"}) and not problems(robot={"type": limp})
    assert "unknown command mode 'telepathy'. Known: joint_velocity" in problems(controller={"type": "test_commands:Telepathic"})
    with pytest.raises(ValueError, match="needs one position_gain for each of its 7 joints"):
        dataclasses.replace(FR3, position_gain=(1.0,))
