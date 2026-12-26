"""The physics and the two loops. Most of these checks come from the first prototype."""

import dataclasses

import newton
import pytest
import torch
import warp as wp
from conftest import WALL, make_config

from hrisim.config import Solver
from hrisim.simulator.loop import Simulation
from hrisim.simulator.physics import Physics
from hrisim.robot import FR3
from hrisim.robot.drive import JointDrive


@pytest.fixture(scope="module")
def sim(device):
    return Simulation(make_config(run={"episode_length_s": 100}, zones={"items": [WALL]}), device)


def without_motors(device, **changes):
    """How far the arm moves in one second when its motors follow no speed. changes: to the robot description."""
    robot = dataclasses.replace(FR3, velocity_gain=(0.0,) * 7, **changes)
    physics = Physics(robot, 2, 0.002, Solver(), device)
    drive, go_on = JointDrive(robot, physics.motors, 0.02, torque=False), wp.zeros(2, dtype=int, device=device)
    home = torch.tensor(FR3.home, device=device).repeat(2, 1)
    physics.reset(torch.ones(2, dtype=torch.bool, device=device), home)
    for _ in range(500):
        physics.weigh()
        drive.tick(go_on)
        physics.tick()
        physics.advance()
    return torch.rad2deg((physics.q[:, :7] - home).abs().max()).item()


def test_gravity_compensation_holds_the_arm(device):
    assert without_motors(device) < 1


def test_the_arm_falls_without_gravity_compensation(device):
    assert without_motors(device, compensated=()) > 45


def test_a_joint_that_is_not_there_cannot_compensate_gravity(device):
    with pytest.raises(ValueError, match="no joint elbow that could compensate gravity"):
        without_motors(device, compensated=("elbow",))


def test_goals_are_reachable_and_kinematics_agree(device):
    """Forward and inverse kinematics, on goals drawn the way the reach task draws them."""
    simulation = Simulation(make_config(run={"num_envs": 256}), device)
    everyone = torch.ones(256, dtype=torch.bool, device=device)
    simulation.reset()
    position, orientation = simulation.task.goal()
    robot, kinematics = simulation.robot_view, simulation.controller.kinematics
    where, turned = simulation.task.context.forward_kinematics(robot.joint_position)
    assert torch.allclose(where, robot.ee_position, atol=1e-5) and torch.allclose(turned, robot.ee_orientation, atol=1e-5), "the robot's own model agrees with the simulator"
    assert robot.ee_position.std(0).min() > 0.02, "and not only because all arms stand alike"
    kinematics.restart(everyone, simulation.robot_view.joint_position)
    for _ in range(30):
        joints = kinematics.improve(position, orientation)
    reached, turned = simulation.task.context.forward_kinematics(joints)
    solved = ((reached - position).norm(dim=1) < 0.005) & ((turned * orientation).sum(1).abs() > 0.9999)
    assert solved.float().mean() > 0.99


def test_end_effector_velocity_is_the_change_in_position(sim):
    for _ in range(20):
        sim.step()
    robot = sim.robot_view
    before, start = robot.ee_position.clone(), robot.ee_linear_velocity.clone()
    sim.physics.tick()
    sim.physics.advance()
    measured = (robot.ee_position - before) / sim.dt
    assert start.norm(dim=1).max() > 0.05, "the arms should be moving"
    assert torch.allclose(measured, 0.5 * (start + robot.ee_linear_velocity), atol=0.01)


def test_a_still_arm_needs_exactly_the_torque_against_gravity(device):
    sim = Simulation(make_config(controller={"type": "helpers:Still"}), device)
    for _ in range(100):
        sim.step()
    assert torch.allclose(sim.robot_view.joint_torque, sim.physics.gravity[:, :7], atol=0.05)
    assert sim.physics.gravity[:, :7].abs().amax(1).min() > 5, "the arm is not weightless"


def test_the_recorded_loop_does_the_same_as_the_normal_one(device):
    """Values that Python froze while recording would show up here."""
    sims = [Simulation(make_config(zones={"items": [WALL]}), device) for _ in range(2)]
    sims[1].play = sims[1].ticks
    for _ in range(150):
        for sim in sims:
            sim.step()
    assert torch.allclose(sims[0].physics.q, sims[1].physics.q, atol=1e-3)
    assert torch.equal(sims[0].episode, sims[1].episode)
    assert torch.allclose(sims[0].zones.clearance, sims[1].zones.clearance, atol=1e-3)


def test_a_reset_touches_only_its_own_environments(sim):
    for _ in range(10):
        sim.step()
    some = torch.zeros(8, dtype=torch.bool, device=sim.device)
    some[[3, 6]] = True
    before = [t.clone() for t in (sim.physics.q, sim.physics.qd, sim.physics.body_q, *sim.metrics.totals.values(), *sim.task.goal())]
    sim.ended[:] = some
    sim.episode += some
    sim.reset()
    after = (sim.physics.q, sim.physics.qd, sim.physics.body_q, *sim.metrics.totals.values(), *sim.task.goal())
    assert all(torch.equal(a[~some], b[~some]) for a, b in zip(after, before))
    assert not torch.isclose(after[0][some][:, :7], before[0][some][:, :7]).all(1).any()
    assert (sim.physics.qd[some] == 0).all() and (sim.metrics.totals["tick"][some] == 0).all()
    fresh = sim.physics.model.state()
    newton.eval_fk(sim.physics.model, sim.physics.state.joint_q, sim.physics.state.joint_qd, fresh)
    assert torch.allclose(wp.to_torch(fresh.body_q).view_as(sim.physics.body_q), sim.physics.body_q, atol=1e-5)
    assert (sim.zones.clearance[some] < 1000).any(), "clearance is measured again right after a reset"


def test_commands_beyond_the_limits_are_clamped_and_counted(device):
    sim = Simulation(make_config(controller={"type": "helpers:TooFast"}), device)
    for _ in range(5):
        sim.step()
    assert torch.allclose(sim.physics.target_velocity[0], torch.tensor(FR3.max_velocity, device=device))
    assert (sim.metrics.clamped == 5).all()


def test_the_zones_group_is_complete_and_only_there_when_asked_for(device):
    sim = Simulation(make_config(controller={"type": "helpers:ReadsZones"}, zones={"items": [WALL]}), device)
    sim.step()
    zones = sim.controller.seen.zones
    assert zones.valid.shape == zones.clearance.shape == (8, 12, 16) and zones.direction.shape == zones.link_point.shape == (8, 12, 16, 3)
    assert zones.valid[:, 1:11, 0].all() and not zones.valid[:, :, 1:].any()
    sneaky = Simulation(make_config(controller={"type": "helpers:Sneaky"}, zones={"items": [WALL]}), device)
    with pytest.raises(AttributeError, match="Sneaky reads the observation group 'zones' without asking"):
        sneaky.step()


def test_physics_that_breaks_down_is_noticed(sim):
    sim.step()
    assert not sim.physics.broken.any()
    sim.physics.qd[4, 2] = float("nan")
    sim.play()
    assert sim.physics.broken.tolist() == [False] * 4 + [True] + [False] * 3
