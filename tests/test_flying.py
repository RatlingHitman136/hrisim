"""Robots that fly: the built-in drone, its flight controller, its rotors, and the filter for all that."""

import dataclasses

import numpy as np
import pytest
import torch
import warp as wp
import yaml
from conftest import raw_config
from test_driving import Constant, drive, steps, value

from hrisim.config import check
from hrisim.robot import CRAZYFLIE, Controller, Rotors
from hrisim.robot.drive import FlightDrive
from hrisim.runs import viewer
from hrisim.simulator.loop import Simulation
from hrisim.simulator.observe import DrivingModel
from hrisim.simulator.statistics import measure

DRONE = {"type": "crazyflie_2", "start_noise": 0}
SETUP = {"robot": DRONE, "task": {"type": "go_to"}, "controller": {"type": "drive_to"}}
TURNING = (0.0, 0.5, 2.0, -2.0)


def fly(device, *speed, **sections):
    """A simulation of drones that always want this body velocity. The place to go to is far away."""
    return drive(device, *speed, **{"robot": DRONE} | sections)


class OneWay(Constant):
    """Flies one way through the room and then stops, while every environment turns at a different rate."""

    def act(self, observation):
        x, y, z, w = observation.robot.base_orientation.unbind(1)
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        ahead, left, up, _ = self.params.speed if observation.meta.step[0] < 150 else (0.0,) * 4
        c, s = heading.cos(), heading.sin()
        turning = torch.tensor(TURNING, device=heading.device)
        return torch.stack([c * ahead + s * left, c * left - s * ahead, torch.full_like(c, up), turning], 1)


# The flight controller


def test_a_drone_flies_smoothly_also_while_it_turns(device):
    sim = fly(device, run={"num_envs": 4, "episode_length_s": 100}, controller={"type": "test_flying:OneWay", "params": {"speed": (1.6, 1.0, 0.0, 0.0)}})
    fastest, wanted, off = 0.0, float(np.hypot(1.6, 1.0)), 0.0
    for step in range(300):
        sim.step()
        speed, place = sim.robot_view.base_linear_velocity, sim.robot_view.base_position
        fastest, off = max(fastest, float(speed[:, :2].norm(dim=1).max())), max(off, float((place[:, 2] - 1).abs().max()))
        if step == 70:
            before = place[:, :2].clone()
        if step == 145:
            along = place[:, :2] - before
            assert torch.allclose(speed[:, :2], torch.tensor([[1.6, 1.0]], device=device).expand(4, 2), atol=0.06), "in the room, whatever way it looks"
            assert torch.allclose(sim.robot_view.base_angular_velocity[:, 2], torch.tensor(TURNING, device=device), atol=0.05)
    assert fastest < wanted + 0.05 and off < 0.01, f"{fastest} m/s and {off} m up or down"
    assert (along @ torch.tensor([1.0, -1.6], device=device) / wanted).abs().max() < 0.03 and along[:, 0].min() > 1.1, "a straight line"
    assert sim.robot_view.base_linear_velocity.norm(dim=1).max() < 0.03, "and then it hovers"


def test_the_filter_knows_how_a_drone_moves(device):
    """The model of the links' motion agrees with the physics in every direction, also upward."""
    told = (1.0, -0.5, 0.4, 0.2)  # turning slowly, because the speed follows 0.12 s late and so points to where it looked before
    sim = fly(device, *told, robot={**DRONE, "start_heading": {"min": -3, "max": 3}})
    steps(sim, 150)
    expected = DrivingModel(sim.physics, sim.robot).link_jacobian[:, 0, :3] @ torch.tensor(told, device=device)
    assert torch.allclose(sim.robot_view.base_linear_velocity, expected, atol=0.06)


def test_a_protective_stop_brakes_a_drone_and_then_it_hovers(device):
    zone = {"name": "ahead", "shape": {"type": "box", "size": [2, 1, 3]}, "position": [2, 0, 1], "active": [[0, 2.5]]}
    sim = fly(device, 2.0, zones={"items": [zone]}, monitor={"mode": "stop", "reaction_time_s": 0.05})
    steps(sim, 220)
    at = sim.robot_view.base_position.clone()
    assert (sim.monitor.stops == 1).all() and sim.robot_view.base_linear_velocity.norm(dim=1).max() < 0.02
    into = -sim.zones.clearance[:, 0, 0]
    assert ((into > 0.1) & (into < 0.6)).all() and (at[:, 2] - 1).abs().max() < 0.01, f"0.5 m to brake from 2 m/s with 4 m/s²: {into}, {at}"
    steps(sim, 130)
    assert (sim.robot_view.base_position[:, 0] - at[:, 0] > 0.3).all(), "it goes on when the zone is gone"


# The rotors


def test_rotors_need_time_and_have_a_limit(device):
    sim = fly(device)
    steps(sim, 2)
    rotors, weight = sim.physics.rotors, 0.027 * 9.81
    assert torch.allclose(rotors.now.sum(1), torch.full((8,), weight, device=device), rtol=0.01), "they hold it up from the start"
    before, ticks = rotors.now.clone(), round(CRAZYFLIE.rotors.lag / sim.dt)
    wanted = torch.tensor([-1.0, 1.0, 0.1, 0.1], device=device)
    wp.to_torch(rotors.wanted)[:] = wanted
    for _ in range(ticks):
        rotors.push()
    after = before + (wanted.clamp(0, CRAZYFLIE.rotors.max_thrust) - before) * (1 - (1 - 1 / ticks) ** ticks)
    assert torch.allclose(rotors.now, after, atol=1e-5), "they cannot pull, and have done two thirds of the change after the lag"


def test_every_episode_begins_alike(device):
    """The speed, the tilt and the thrust of the last one are forgotten."""
    sim, seen = fly(device, 2.0, run={"num_envs": 2, "episodes_per_env": 2, "episode_length_s": 0.6}), {}
    while not sim.done():
        episode = int(sim.episode[0])  # it already counts up at the end of its last step
        sim.step()
        seen.setdefault(episode, []).append(sim.robot_view.base_linear_velocity[0].clone())
    first, second = (torch.stack(seen[episode][:40]) for episode in (0, 1))
    assert torch.allclose(first, second, atol=1e-3) and first[-1, 0] > 1


def test_shares_undo_effects():
    rotors, center = Rotors(((0.2, 0.1), (-0.2, 0.1), (-0.1, -0.1), (0.1, -0.1), (0.0, 0.3)), (0.01, -0.01, 0.01, -0.01, 0.02), 1.0, 0.02), (0.01, -0.02)
    assert rotors.effects(center) @ rotors.shares(center) == pytest.approx(np.eye(4), abs=1e-9)
    levers = np.column_stack([np.array(rotors.places) - center, np.zeros(5)])
    assert rotors.effects(center)[1:3].T == pytest.approx(np.cross(levers, [0, 0, 1])[:, :2]), "a push beside the middle tilts it"


# Going to places


def test_starts_and_places_are_at_different_heights(device):
    robot = {**DRONE, "start_position": [0, 0, {"min": 0.6, "max": 1.4}]}
    sim = fly(device, robot=robot, task={"type": "go_to", "params": {"area": (8, 9, 0, 1), "height": (0.8, 1.2)}}, run={"num_envs": 64, "episode_length_s": 100})
    sim.step()
    start, goal = sim.robot_view.base_position[:, 2].clone(), sim.task.place[:, 2]
    assert start.min() > 0.59 and start.max() < 1.41 and start.std() > 0.15 and goal.min() >= 0.8 and goal.max() <= 1.2 and goal.std() > 0.08
    steps(sim, 25)
    assert torch.allclose(sim.robot_view.base_position[:, 2], start, atol=0.003), "it hovers from the first moment"


def test_falling_down_is_a_failure_and_the_height_counts(device):
    sim = fly(device, run={"num_envs": 5, "episodes_per_env": 1, "episode_length_s": 0.3})
    sim.step()
    q = sim.physics.q
    q[1, 2] = 0.05  # on the floor
    q[2, 3:7] = torch.tensor([0.70710678, 0, 0, 0.70710678], device=device)  # on its side
    sim.task.place[3] = q[3, :3]
    sim.task.place[4] = q[4, :3] + torch.tensor([0, 0, 0.4], device=device)
    while not sim.done():
        sim.step()
    assert sim.metrics.result[:, 0].tolist() == [3, 1, 1, 0, 3], "timeout, two failures, success, and too low is not there"
    assert value(sim, "energy_j").isnan().all() and value(sim, "effort_n2m2s").isnan().all(), "nothing measures the work of rotors"
    assert measure(sim.metrics)["energy_j"]["value"] is None


@pytest.mark.parametrize("turning", [0.0, 2.0])
def test_the_filter_keeps_a_fast_drone_out_of_a_fixed_zone(turning, device):
    """From many directions, at top speed. It may also fly over or under the zone."""
    zone = {"name": "around", "shape": {"type": "box", "size": [0.6, 0.6, 0.6]}, "position": [0, 0, 1.2]}
    robot = {**DRONE, "start_position": [{"min": -2, "max": -1}, {"min": -0.4, "max": 0.4}, {"min": 0.8, "max": 1.6}]}
    inside = []
    for filters in ([{"type": "cbf", "params": {"buffer": 0.06}}], []):
        sim = fly(device, 2.0, 0, 0, turning, zones={"items": [zone]}, filters=filters, robot=robot, run={"num_envs": 64, "episodes_per_env": 1, "episode_length_s": 2.0})
        while not sim.done():
            sim.step()
        inside.append(int((value(sim, "min_clearance_m") < 0).sum()))
    assert inside[0] == 0 and inside[1] > (30 if not turning else 0), inside


@pytest.mark.parametrize("name", ["drone", "drone_filter"])
def test_flying_past_people_and_shelves(name, device):
    """Drones arrive. With the filter they never enter the shelf's zone and hit nothing."""
    raw = yaml.safe_load(open(f"examples/{name}.yaml"))
    raw["run"] |= {"num_envs": 128, "episodes_per_env": 1, "episode_length_s": 6, "seed": 2}  # with seed 1, one starts closer to the zone than the buffer
    sim = Simulation(check(raw)[0], device)
    while not sim.done():
        sim.step()
    zone, result = sim.metrics.kept[2][:, 0, : len(sim.zones.names)].bool(), sim.metrics.result[:, 0]
    met, shelf, hits = int(zone[:, :-1].any(1).sum()), int(zone[:, -1].sum()), int((value(sim, "collision_s") > 0).sum())
    assert (result == 0).float().mean() > 0.8
    if name == "drone":
        assert met > 6 and shelf > 10 and hits > 5 and (result == 1).any(), (met, shelf, hits)
    else:
        assert met < 6 and shelf == hits == 0 and not (result == 1).any(), (met, shelf, hits)


# Descriptions, configs and the viewer


def test_descriptions_that_cannot_fly_are_refused(device):
    square = CRAZYFLIE.rotors.places
    for places, twists, message in (
        (square, (0.006,) * 3, "4 places, but 3 twists"),
        (square, (0.006,) * 4, "cannot tilt and turn"),
        (((0.1, 0), (0.2, 0), (-0.1, 0), (-0.2, 0)), (0.006, -0.006, 0.006, -0.006), "cannot tilt and turn"),
    ):
        with pytest.raises(ValueError, match=message):
            Rotors(places, twists, 0.15, 0.02)
    for changes, message in (
        ({"fixed_base": True}, "has rotors, so it needs"),
        ({"driving": None}, "has rotors, so it needs"),
        ({"joints": ("a",)}, "has 1 joints, but lower has 0 values"),
    ):
        with pytest.raises(ValueError, match=message):
            dataclasses.replace(CRAZYFLIE, **changes)
    with pytest.raises(ValueError, match="push with 0.32 N at most, but it takes 0.41 N"):
        weak = dataclasses.replace(CRAZYFLIE, rotors=dataclasses.replace(CRAZYFLIE.rotors, max_thrust=0.08))
        FlightDrive(weak, fly(device).physics.motors, 0.002)


def test_what_a_drone_cannot_do_is_said_before_the_run():
    found = lambda **sections: check(raw_config(**SETUP | sections))[1]
    assert found() == [] == found(robot={**DRONE, "start_position": [0, 0, 1.2]})
    cart = found(robot={"type": "cart", "start_noise": 0, "start_position": [0, 0, 1.2]})
    assert cart == ["robot.start_position: only x and y, because a robot that does not fly starts on the floor"]
    assert found(robot={**DRONE, "start_position": [0]})[0].startswith("robot.start_position")
    assert "commands the joints, and 'crazyflie_2' has none" in found(controller={"type": "test_flying:Joints"})[0]


class Joints(Controller):
    mode = "joint_velocity"


def test_the_view_starts_close_to_a_drone():
    shown = viewer.Viewer(CRAZYFLIE, [], 1)
    try:
        start = shown.viewer.server.initial_camera
        assert start.look_at == pytest.approx((0, 0, 1), abs=0.02) and 2 < np.linalg.norm(np.subtract(start.position, start.look_at)) < 2.8
    finally:
        shown.close()
