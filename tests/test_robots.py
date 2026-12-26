"""Robots of your own: the cart from the docs, moved wheel by wheel, and an arm with six joints. Driving is in test_driving.py."""

import dataclasses
import re
import sys
from pathlib import Path

import pytest
import torch
from conftest import WALL, make_config, raw_config

from hrisim import cli
from hrisim.runs import runner, viewer
from hrisim.config import check
from hrisim.simulator.loop import Simulation
from hrisim.simulator.metrics import VALUES
from hrisim.robot import CART, FR3, Controller, Link, Robot

PAGE = (Path(__file__).parent.parent / "docs/interfaces/robot.md").read_text()
ARM = """
<mujoco><worldbody><body name="foot"><geom type="cylinder" size="0.08 0.05" pos="0 0 0.05" mass="1"/>
  <body name="a" pos="0 0 0.1"><joint name="j1" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.05" mass="2"/>
  <body name="b" pos="0 0 0.2"><joint name="j2" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 0.35" size="0.04" mass="2"/>
  <body name="c" pos="0 0 0.35"><joint name="j3" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.04" mass="1"/>
  <body name="d" pos="0 0 0.3"><joint name="j4" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.03" mass="0.5"/>
  <body name="e" pos="0 0 0.1"><joint name="j5" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 0 0 0.05" size="0.03" mass="0.3"/>
  <body name="tip" pos="0 0 0.05"><joint name="j6" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 0.05" size="0.02" mass="0.2"/>
  </body></body></body></body></body></body></body></worldbody></mujoco>
"""


@pytest.fixture(scope="module")
def cart(tmp_path_factory):
    """The three files from the docs, next to each other. Returns the module."""
    folder = tmp_path_factory.mktemp("cart")
    for name, language in (("cart.xml", "xml"), ("my_cart.py", "python"), ("my_cart.yaml", "yaml")):
        (folder / name).write_text(re.search(rf"```{language}\n(.*?)```", PAGE, re.S)[1])
    (folder / "arm.xml").write_text(ARM)
    sys.path.insert(0, str(folder))
    import my_cart

    yield my_cart
    sys.path.remove(str(folder))


def drive(cart, device, speeds=(0.0, 0.0), **sections):
    """A simulation of the cart whose wheels always turn at these speeds."""
    cart.Fixed = type("Fixed", (Controller,), {"act": lambda self, see: torch.tensor([speeds], device=device).expand(self.context.num_envs, 2).float()})
    parts = {"robot": {"type": "my_cart:CART", "start_noise": 0}, "task": {"type": "go_to"}, "controller": {"type": "my_cart:Fixed"}}
    return Simulation(make_config(**parts | sections), device)


def test_a_free_robot_carries_its_own_weight(cart, device):
    sim = drive(cart, device)
    sim.step()
    sim.physics.q[:4, 2] += 0.3
    for _ in range(100):
        sim.step()
    base = sim.robot_view
    assert torch.allclose(base.base_position[:, 2], torch.full((8,), 0.08, device=device), atol=2e-3), "lifted ones fell down, the others stayed"
    assert base.base_linear_velocity.abs().max() < 0.01 and not sim.physics.gravity.any()
    assert sim.zones.names == [] and not sim.physics.broken.any()


def test_the_base_moves_as_the_wheels_turn(cart, device):
    sim = drive(cart, device, (5.0, 7.5), run={"episode_length_s": 100})
    for _ in range(100):
        sim.step()
    base = sim.robot_view
    assert abs(float(base.base_linear_velocity.norm(dim=1).mean()) - 0.5) < 0.02, "the mean of 0.4 and 0.6 m/s"
    assert abs(float(base.base_angular_velocity[:, 2].mean()) - 0.5) < 0.08, "0.2 m/s over 0.4 m, a little less because wide wheels rub when they turn"
    assert torch.allclose(base.joint_velocity, torch.tensor([5.0, 7.5], device=device), atol=0.1)


def test_the_base_speed_is_that_of_its_origin(cart, device):
    """Newton gives the speed of the center of mass, which is somewhere else when the load is not in the middle."""
    heavy = Path(cart.__file__).with_name("heavy.xml")
    heavy.write_text((heavy.with_name("cart.xml")).read_text().replace('pos="0 0 0.06" mass="20"', 'pos="0.1 0.05 0.06" mass="20"'))
    cart.HEAVY = dataclasses.replace(cart.CART, file=lambda: heavy)
    sim = drive(cart, device, (5.0, 7.5), robot={"type": "my_cart:HEAVY", "start_noise": 0}, run={"episode_length_s": 100})
    for _ in range(50):
        sim.step()
    base = sim.robot_view
    before = base.base_position.clone()
    sim.physics.tick()
    sim.physics.advance()
    moved = (base.base_position - before) / sim.dt
    assert torch.allclose(moved, base.base_linear_velocity, atol=1e-3) and (moved - sim.physics.body_qd[:, 0, :3]).norm(dim=1).min() > 0.02


def test_a_new_episode_starts_at_the_origin(cart, device):
    sim = drive(cart, device, (5.0, 5.0), run={"episode_length_s": 100})
    for _ in range(80):
        sim.step()
    sim.ended[::2] = True
    away = sim.physics.q[1::2].clone()
    sim.reset()
    start = torch.tensor([0, 0, 0.08, 0, 0, 0, 1, 0, 0], device=device)
    assert torch.allclose(sim.physics.q[::2, :9], start.expand(4, 9)) and (sim.physics.qd[::2] == 0).all()
    assert torch.equal(sim.physics.q[1::2], away) and (away[:, 0] > 0.3).all()


def test_zones_and_people_see_a_free_robot(cart, device):
    """Its whole body counts, and people walk on the same floor."""
    wall = {"name": "wall", "shape": {"type": "sphere", "radius": 0.2}, "position": [1, 0, 0.13]}
    sim = drive(cart, device, zones={"items": [wall]}, human={"type": "scripted", "motion": "walk_in", "speed": 1, "target": [1.0, 0, 0]})
    sim.step()
    expected = 1 - 0.13 - 0.2 - 0.23  # from the capsule's end, minus both radii
    assert torch.allclose(sim.zones.clearance[:, 0, 0], torch.tensor(expected, device=device), atol=2e-3)
    assert (sim.zones.clearance[:, 1:, 0] < 10).all(), "the wheels count too"
    assert (sim.human.values[:, 5] == 0).all() and 0 < float(sim.human.separation.max()) < 3


def test_a_protective_stop_brakes_the_wheels(cart, device):
    ahead = {"name": "ahead", "shape": {"type": "box", "size": [1, 2, 1]}, "position": [1.3, 0, 0.5]}
    sim = drive(cart, device, (10.0, 10.0), zones={"items": [ahead]}, monitor={"mode": "stop", "reaction_time_s": 0.05}, run={"episode_length_s": 100})
    for _ in range(200):
        sim.step()
    assert (sim.monitor.stops == 1).all() and sim.robot_view.base_linear_velocity.norm(dim=1).max() < 0.02
    assert (sim.zones.clearance[:, 0, 0] < 0).all() and (sim.physics.q[:, 0] < 0.8).all()


def test_the_guide_shows_the_built_in_cart(cart):
    """So that a change to one of them does not leave the other behind."""
    assert dataclasses.replace(cart.CART, file=CART.file) == CART and cart.CART.file().read_text() == CART.file().read_text()


def test_the_guide_works_as_written(cart, tmp_path, monkeypatch, capsys, device):
    """From the files in the docs to results and a recording that can be played."""
    monkeypatch.chdir(tmp_path)
    folder = Path(cart.__file__).parent
    assert cli.main(["run", str(folder / "my_cart.yaml"), "--device", device]) == 0
    shown = capsys.readouterr().out
    assert "Episodes        128: 128 success" in shown and "Violation rate" in shown
    made = next((tmp_path / "runs").glob("cart-*"))
    play = viewer.replay(made)
    assert play.frames > 50
    play.viewer.close()


def test_metrics_follow_the_base(cart, tmp_path, device):
    goal = {"run": {"num_envs": 8, "episodes_per_env": 1, "episode_length_s": 2}, "output": {"folder": str(tmp_path)}}
    # A curve, on which the left wheel covers less ground than the base.
    cart.Ahead = type("Ahead", (Controller,), {"act": lambda self, see: torch.tensor([[5.0, 10.0]], device=device).expand(self.context.num_envs, 2)})
    config = make_config(robot={"type": "my_cart:CART", "start_noise": 0}, task={"type": "go_to"}, controller={"type": "my_cart:Ahead"}, **goal)
    sim = Simulation(config, device)
    sim.step()
    sim.task.place[:, 0] = 50  # never reached
    while not sim.done():
        sim.step()
    value = lambda name: sim.metrics.values[:, 0, VALUES.index(name)]
    assert torch.allclose(value("path_length_m"), sim.metrics.values.new_full((8,), 1.17), atol=0.1) and (value("effort_n2m2s") > 0).all()
    runner.run(config, device=device)  # with the live view, which reads the same body


def test_what_a_robot_lacks_is_said_before_the_run(cart):
    found = lambda **sections: check(raw_config(**{"robot": {"type": "my_cart:CART"}} | sections))[1]
    assert found() == [
        "task.type: needs a robot with an end effector, which 'my_cart:CART' does not have", "task.type: needs a robot with a fixed base, which 'my_cart:CART' does not have",
        "controller.type: needs a robot with an end effector, which 'my_cart:CART' does not have", "controller.type: needs a robot with a fixed base, which 'my_cart:CART' does not have",
    ]  # fmt: skip
    mine, filtered = {"task": {"type": "go_to"}, "controller": {"type": "drive_to"}}, {"filters": [{"type": "cbf"}], "zones": {"items": [WALL]}}
    assert found(**mine) == [] == found(**mine, **filtered)
    cart.Wheel = type("Wheel", (Controller,), {})
    assert "filters[0].type: needs to know how a command moves the robot" in found(**mine | {"controller": {"type": "my_cart:Wheel"}}, **filtered)[0]
    assert "unknown robot 'r2d2'. Known: franka_fr3, cart" in found(robot={"type": "r2d2"}, **mine)[0]
    assert "is not a hrisim.robot.models.Robot" in found(robot={"type": "my_cart:Wheel"}, **mine)[0]
    assert "--allow" in check(raw_config(robot={"type": "my_cart:CART"}, **mine), imports=False)[1][0], "the website never imports it"


def test_a_missing_part_is_named_when_somebody_reads_it(cart, device):
    sim = drive(cart, device)
    for name in ("ee_position", "gripper_opening"):
        with pytest.raises(AttributeError, match=f"the robot 'cart' has no '{name}'"):
            getattr(sim.robot_view, name)


def test_joints_that_are_not_in_a_row_are_refused(cart, device):
    cart.TANGLED = dataclasses.replace(cart.CART, joints=("right", "left"))
    with pytest.raises(ValueError, match="right, left do not follow one another"):
        drive(cart, device, robot={"type": "my_cart:TANGLED"})


def test_an_arm_on_the_cart_holds_itself_up_but_not_the_cart(cart, device):
    """Gravity compensation belongs to the robot, joint by joint."""
    file = Path(cart.__file__).with_name("mobile.xml")
    cart_xml, end = file.with_name("cart.xml").read_text(), "    </body>\n  </worldbody>"
    arm = """<body name="upper" pos="0 0 0.14"><joint name="shoulder" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.03" mass="1"/>
             <body name="lower" pos="0 0 0.3"><joint name="elbow" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 0.25" size="0.025" mass="0.6"/></body></body>"""
    file.write_text(cart_xml.replace(end, arm + end))
    pair = lambda wheel, joint: (wheel, wheel, joint, joint)
    links = tuple(Link(name, name, (((0, 0, 0), (0, 0, 0.25), 0.05),)) for name in ("upper", "lower"))
    mobile = dataclasses.replace(
        cart.CART, name="mobile", file=lambda: file, joints=("left", "right", "shoulder", "elbow"), lower=pair(-1e9, -3.0), upper=pair(1e9, 3.0), max_velocity=pair(20.0, 3.0),
        max_torque=pair(20.0, 40.0), motor_inertia=pair(0.02, 0.05), velocity_gain=pair(10.0, 20.0), home=(0, 0, 0.8, 0.6), end_effector="lower", links=cart.CART.links + links,
    )  # fmt: skip
    cart.HOLDS, cart.SINKS = dataclasses.replace(mobile, compensated=("shoulder", "elbow")), mobile
    cart.Wheels = type("Wheels", (Controller,), {"act": lambda self, see: torch.tensor([[5.0, 5.0, 0.0, 0.0]], device=device).expand(self.context.num_envs, 4)})
    moved = {}
    for name in ("HOLDS", "SINKS"):
        sim = drive(cart, device, robot={"type": f"my_cart:{name}", "start_noise": 0}, controller={"type": "my_cart:Wheels"}, run={"episode_length_s": 100})
        for _ in range(100):
            sim.step()
        moved[name] = (sim.robot_view.joint_position[:, 2:] - torch.tensor([0.8, 0.6], device=device)).abs().max()
        assert torch.allclose(sim.robot_view.base_position[:, 2], torch.full((8,), 0.08, device=device), atol=3e-3), "the cart still rests on its wheels"
        assert (sim.robot_view.base_position[:, 0] > 0.3).all()
    assert moved["HOLDS"] < 0.03 and moved["SINKS"] > 0.1, moved


def test_a_torque_controller_carries_what_the_robot_does_not(cart, device):
    cart.LIMP = dataclasses.replace(FR3, compensated=())
    sim = Simulation(make_config(robot={"type": "my_cart:LIMP"}, controller={"type": "osc"}, run={"episodes_per_env": 1, "episode_length_s": 6}), device)
    while not sim.done():
        sim.step()
    assert (sim.metrics.result == 0).all()


@pytest.mark.parametrize("controller, filters", [("joint_pd", []), ("osc", []), ("joint_pd", [{"type": "cbf"}])])
def test_an_arm_with_six_joints_works_with_everything_built_in(cart, controller, filters, device):
    stick = lambda length, radius: (((0, 0, 0), (0, 0, length), radius),)
    links = (Link("foot", "foot", stick(0.1, 0.09), still=True), *(Link(n, n, stick(a, r)) for n, a, r in (("a", 0.2, 0.05), ("b", 0.35, 0.04), ("c", 0.3, 0.04), ("d", 0.1, 0.03), ("e", 0.05, 0.03), ("tip", 0.05, 0.02))))
    cart.SIX = Robot(
        name="six", file=lambda: Path(cart.__file__).with_name("arm.xml"), joints=tuple(f"j{i}" for i in range(1, 7)), lower=(-3.0,) * 6, upper=(3.0,) * 6,
        max_velocity=(3.0,) * 6, max_torque=(80.0, 80.0, 60.0, 20.0, 20.0, 20.0), deceleration=10.0, motor_inertia=(0.1,) * 6, velocity_gain=(50.0,) * 6,
        home=(0.0, 0.5, 1.2, 0.8, 0.0, 0.5), end_effector="tip", links=links,
    )  # fmt: skip
    wall = {**WALL, "shape": {"type": "box", "size": [0.2, 0.2, 0.2]}, "position": [0.0, 0.75, 0.5]}
    run = {"num_envs": 16, "episodes_per_env": 1, "episode_length_s": 6}
    sim = Simulation(make_config(robot={"type": "my_cart:SIX", "start_noise": 0.05}, controller={"type": controller}, filters=filters, zones={"items": [wall]}, run=run, task={"type": "reach", "params": {"spread": 0.4}}), device)
    while not sim.done():
        sim.step()
    result = sim.metrics.result.cpu().numpy()
    assert (result == 0).mean() > 0.9, result.ravel()
