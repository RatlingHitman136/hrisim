"""Robots with legs: the built-in robot dog, the policy that lets it walk, and the filter for all that."""

import dataclasses
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
import yaml
from conftest import raw_config
from test_driving import drive, steps, value

from hrisim.config import check
from hrisim.robot import GO2, Controller
from hrisim.robot.drive import read_policy
from hrisim.robot.fit import outside, surface_points
from hrisim.simulator.loop import Simulation
from hrisim.simulator.physics import build_scene

DOG = {"type": "unitree_go2", "start_noise": 0}
WAYS = [(0.8, 0, 0), (0.4, 0, 0), (-0.6, 0, 0), (0, 0.4, 0), (0, -0.4, 0), (0, 0, 1.0), (0, 0, -1.0), (0.6, 0.2, 0.5), (0, 0, 0)]


def walk(device, *speed, **sections):
    """A simulation of robots with legs that always want this body velocity. The place to go to is far away."""
    return drive(device, *speed, **{"robot": DOG} | sections)


def saved(network, path):
    """Save a network like the policies that others train."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.jit.script(network).save(str(path))
    return path


class EveryWay(Controller):
    """Every environment walks another way, and then all of them stop."""

    mode = "body_velocity"

    def act(self, observation):
        x, y, turning = torch.tensor(WAYS, device=self.context.device).T * float(observation.meta.step[0] < 250)
        return torch.stack([x, y, 0 * x, turning], 1)


# Walking


def test_it_walks_every_way_and_then_stands_still(device):
    sim = walk(device, run={"num_envs": len(WAYS), "episode_length_s": 100}, controller={"type": "test_walking:EveryWay"})
    seen, stood = [], []
    for step in range(420):
        sim.step()
        stood.append(wp.to_torch(sim.drive.standing).clone())
        q, v = sim.robot_view.base_orientation, sim.robot_view.base_linear_velocity
        heading = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        c, s = heading.cos(), heading.sin()
        seen.append(torch.stack([c * v[:, 0] + s * v[:, 1], c * v[:, 1] - s * v[:, 0], sim.robot_view.base_angular_velocity[:, 2]], 1))
        assert (sim.robot_view.base_position[:, 2] > 0.25).all(), f"one fell at step {step}"
    walked = torch.stack(seen[100:250]).mean(0)
    off = (walked - torch.tensor(WAYS, device=device)).abs().max(0).values.tolist()
    assert off[0] < 0.27 and off[1] < 0.15 and off[2] < 0.25, f"forward it is up to a quarter faster than told: {walked}"
    assert v.norm(dim=1).max() < 0.05 and stood[-1].all()
    assert not torch.stack(stood[20:250])[:, :-1].any(), "turning on the spot is not standing, although it gets nowhere"


def test_a_protective_stop_ends_on_four_legs(device):
    zone = {"name": "ahead", "shape": {"type": "box", "size": [2, 1, 3]}, "position": [1.8, 0, 1], "active": [[0, 3.0]]}
    sim = walk(device, 0.8, run={"num_envs": 4, "episode_length_s": 100}, zones={"items": [zone]}, monitor={"mode": "stop", "reaction_time_s": 0.05})
    steps(sim, 280)
    at = sim.robot_view.base_position.clone()
    assert (sim.monitor.stops == 1).all() and sim.robot_view.base_linear_velocity.norm(dim=1).max() < 0.05 and (at[:, 2] > 0.3).all()
    assert ((-sim.zones.clearance[:, :, 0].amin(1)) < 0.5).all(), "it needs about 30 cm to stop from top speed"
    steps(sim, 100)
    assert (sim.robot_view.base_position[:, 0] - at[:, 0] > 0.2).all(), "it goes on when the zone is gone"


def test_every_episode_begins_alike(device):
    """The speed, the step it was taking and the clock of the policy are forgotten."""
    sim, seen = walk(device, 0.8, run={"num_envs": 2, "episodes_per_env": 2, "episode_length_s": 0.63}), {}
    while not sim.done():
        episode = int(sim.episode[0])
        sim.step()
        seen.setdefault(episode, []).append(sim.robot_view.base_position[0].clone())
    first, second = (torch.stack(seen[episode][:40]) for episode in (0, 1))
    assert torch.allclose(first, second, atol=2e-3) and first[-1, 0] > 0.05


def test_the_motors_are_no_stronger_than_the_real_ones(device):
    sim = walk(device, 0.8)
    steps(sim, 30)
    sim.physics.q[:, 7:] += 3.0  # the spring alone would pull with 150 Nm
    sim.drive.tick(sim.monitor.stopping)
    motors, first = sim.drive.motors, sim.drive.motors.first
    torque = wp.to_torch(motors.force)[:, first : first + 12] - wp.to_torch(motors.speed) * torch.tensor(GO2.velocity_gain, device=device)
    assert torch.allclose(-torque, torch.tensor(GO2.max_torque, device=device).expand_as(torque), atol=1e-3)


def test_lying_down_is_a_failure(device):
    sim = walk(device, run={"num_envs": 4, "episodes_per_env": 1, "episode_length_s": 0.3})
    sim.step()
    sim.physics.q[1, 2] = 0.12
    sim.physics.q[2, 3:7] = torch.tensor([0.70710678, 0, 0, 0.70710678], device=device)
    sim.task.place[3] = sim.physics.q[3, :3]
    while not sim.done():
        sim.step()
    assert sim.metrics.result[:, 0].tolist() == [3, 1, 1, 0], "timeout, two failures, success"
    assert value(sim, "energy_j").isfinite().all() and value(sim, "effort_n2m2s").min() > 0
    height = torch.tensor([0.12, 0.25], device=device)  # flat on the floor, and with bent knees
    robot = SimpleNamespace(base_position=height[:, None].expand(2, 3), base_orientation=torch.tensor([[0.0, 0, 0, 1]] * 2, device=device))
    sim.task.place = sim.task.place[:2] + 9
    assert sim.task.status(SimpleNamespace(robot=robot))[1].tolist() == [True, False]


# The policy


def test_the_policy_decides_what_its_network_says(device):
    """The network runs in Warp here. PyTorch has to come to the same result."""
    sim = walk(device, 0.6, 0.2, 0, 0.5)
    steps(sim, 60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        network = torch.jit.load(str(GO2.walking.policy()), map_location=device)
    seen, decided = (wp.to_torch(sim.drive.values[i]) for i in (0, -1))
    with torch.no_grad():
        assert decided.abs().max() > 0.5 and torch.allclose(network(seen), decided, atol=1e-4)


def test_the_policy_decides_at_its_own_rate(device):
    """50 times per second, however often the controller runs."""
    for rate in (100, 250):
        sim = walk(device, controller={"type": "drive_to", "params": {}, "rate_hz": rate}, run={"num_envs": 2})
        sim.step()
        decisions = 0
        for _ in range(50):
            sim.drive.tick(sim.monitor.stopping)
            decisions += int(wp.to_torch(sim.drive.decides)[0])
        assert decisions == 5


def test_a_policy_that_does_not_fit_is_refused(tmp_path):
    linear, elu = torch.nn.Linear, torch.nn.ELU
    good = saved(torch.nn.Sequential(linear(48, 8), elu(), linear(8, 12)), tmp_path / "good.pt")
    assert [weights.shape for weights, _ in read_policy(good, 48, 12)] == [(8, 48), (12, 8)]
    with pytest.raises(ValueError, match="sees 48 numbers and decides on 12, but the robot's joints need 30 and 6"):
        read_policy(good, 30, 6)
    with pytest.raises(ValueError, match="Linear, Tanh, Linear, but only linear ones with ELU"):
        read_policy(saved(torch.nn.Sequential(linear(48, 8), torch.nn.Tanh(), linear(8, 12)), tmp_path / "other.pt"), 48, 12)


# The filter


@pytest.mark.parametrize("filtered", [True, False])
def test_the_filter_keeps_legs_out_of_a_fixed_zone(filtered, device):
    """From many directions, while it turns. The zone is low, so that the feet matter."""
    zone = {"name": "around", "shape": {"type": "box", "size": [0.6, 0.6, 0.4]}, "position": [0, 0, 0.2]}
    robot = {**DOG, "start_position": [{"min": -1.6, "max": -1}, {"min": -0.6, "max": 0.6}], "start_heading": {"min": -0.5, "max": 0.5}}
    filters = [{"type": "cbf", "params": {"approach_rate": 1.5, "buffer": 0.12}}] if filtered else []
    sim = walk(device, 0.8, 0, 0, 0.3, zones={"items": [zone]}, filters=filters, robot=robot, run={"num_envs": 48, "episodes_per_env": 1, "episode_length_s": 3.0})
    while not sim.done():
        sim.step()
    low = value(sim, "min_clearance_m")
    if filtered:
        assert low.min() > 0 and (low < 0.12).float().mean() > 0.2, f"it uses the room that there is: {low.sort().values}"
    else:
        assert (low < 0).float().mean() > 0.4


@pytest.mark.parametrize("name", ["walker", "walker_filter"])
def test_walking_past_people_and_shelves(name, device):
    """With the filter it never enters the shelf's zone, hits nothing and does not fall."""
    raw = yaml.safe_load(open(f"examples/{name}.yaml"))
    raw["run"] |= {"num_envs": 96, "episodes_per_env": 1, "episode_length_s": 6}
    sim = Simulation(check(raw)[0], device)
    while not sim.done():
        sim.step()
    zone, result = sim.metrics.kept[2][:, 0, : len(sim.zones.names)].bool(), sim.metrics.result[:, 0]
    met, shelf, hits = int(zone[:, :-1].any(1).sum()), int(zone[:, -1].sum()), int((value(sim, "collision_s") > 0).sum())
    assert (result == 0).float().mean() > 0.4
    if name == "walker":
        assert met > 6 and shelf > 10 and hits > 10, (met, shelf, hits)
    else:
        assert met < 12 and shelf == hits == 0 and not (result == 1).any(), (met, shelf, hits, result)


# Descriptions, configs and capsules


def test_capsules_cover_the_whole_robot():
    """Also the head and the feet, which are bodies of their own in the file, but not links."""
    model, layout = build_scene(GO2, 1, 0.002, "cpu")
    state, names = model.state(), layout.body_names
    import newton

    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    poses = state.body_q.numpy()
    place = lambda body, points: np.array([wp.transform_point(wp.transform(*np.split(poses[names.index(body)], [3])), wp.vec3(*p)) for p in np.asarray(points, dtype=float)])
    capsules = [(*place(link.body, capsule[:2]), capsule[2]) for link in GO2.links for capsule in link.capsules]
    for body, points in surface_points(GO2, names, 300).items():
        assert np.min([outside(place(body, points), c) for c in capsules], axis=0).max() <= 1e-4, f"{body} is not covered"


def test_what_does_not_fit_a_robot_with_legs_is_refused():
    for changes in ({"fixed_base": True}, {"driving": None}, {"driving": dataclasses.replace(GO2.driving, wheels=((0,) * 4,) * 12)}):
        with pytest.raises(ValueError, match="walks, so it needs"):
            dataclasses.replace(GO2, **changes)
    with pytest.raises(ValueError, match="12 joints, but walking.stiffness has 3 values"):
        dataclasses.replace(GO2, walking=dataclasses.replace(GO2.walking, stiffness=(50.0,) * 3))
    found = lambda **sections: check(raw_config(**{"robot": DOG, "task": {"type": "go_to"}, "controller": {"type": "drive_to"}} | sections))[1]
    assert found() == []
    assert found(physics={"rate_hz": 480}, controller={"type": "drive_to", "rate_hz": 60}) == ["physics.rate_hz: 480 is not a whole multiple of 50, which is how often the policy of 'unitree_go2' decides"]
    assert "a robot that does not fly starts on the floor" in found(robot={**DOG, "start_position": [0, 0, 1]})[0]


def test_loading_it_is_quiet(capfd):
    """USD would print hundreds of warnings about materials."""
    build_scene(GO2, 1, 0.002, "cpu")
    out, err = capfd.readouterr()
    assert "BindingsAtPrim" not in out + err
