"""Robots that follow a body velocity: the built-in cart, obstacles, people who cross the way, and the filter for all that."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from conftest import make_config, raw_config

from hrisim.config import HUMAN_LINKS, check
from hrisim.config import Human as HumanSection
from hrisim.interface import Motors
from hrisim.robot import CART, Controller
from hrisim.robot.drive import BodyDrive
from hrisim.runs import viewer
from hrisim.simulator.human import Human
from hrisim.simulator.loop import Simulation, SimulationError
from hrisim.simulator.statistics import measure
from hrisim.simulator.zones import BOX as BOX_ZONE

FORWARD, SIDEWAYS, UP, TURNING = range(4)
BOX = {"name": "box", "size": [0.4, 1.0, 0.5], "position": [1.2, 0]}
AROUND = {"name": "around", "shape": {"type": "box", "size": [0.4, 1.0, 0.5]}, "position": [1.2, 0, 0.25], "margin": 0.05}
PERSON = {"name": "person", "attach_to": "human", "margin": 0.1}


class Constant(Controller):
    """Always the same body velocity."""

    mode = "body_velocity"

    class Params(Controller.Params):
        speed: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def act(self, observation):
        return torch.tensor([self.params.speed], device=self.context.device).expand(self.context.num_envs, 4)


def drive(device, *speed, **sections):
    """A simulation of carts that always want this body velocity. The place to go to is far away."""
    parts = {"run": {"episode_length_s": 100}, "robot": {"type": "cart", "start_noise": 0}, "task": {"type": "go_to", "params": {"area": [90, 91, 0, 1]}}}
    parts["controller"] = {"type": "test_driving:Constant", "params": {"speed": (*speed, 0, 0, 0, 0)[:4]}}
    return Simulation(make_config(**parts | sections), device)


def steps(sim, count):
    for _ in range(count):
        sim.step()


def value(sim, name):
    return sim.metrics.values[:, 0, sim.metrics.names.index(name)]


# The firmware


def test_a_sudden_command_becomes_a_smooth_one(device):
    zeros = lambda: wp.zeros((2, 2), dtype=float, device=device)
    motors = Motors(zeros(), zeros(), zeros(), zeros(), ["left", "right"], 0)
    unit = BodyDrive(CART, motors, dt=0.1)  # 0.15 m/s faster and 0.3 m/s slower per step
    stopping, seen = wp.array([0, 1], dtype=int, device=device), []
    for wanted in [1.0] * 8 + [-1.0] * 5:
        unit.command[:, FORWARD] = wanted
        unit.tick(stopping)
        seen.append(float(unit.now[0, FORWARD]))
    assert seen == pytest.approx([0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0, 1.0, 0.7, 0.4, 0.1, 0.0, -0.15], abs=1e-5), "it stands before it goes back"
    assert (unit.now[1] == 0).all() and wp.to_torch(unit.standing).tolist() == [False, True], "whoever has to stop does not start"
    assert wp.to_torch(motors.target)[0].tolist() == pytest.approx([-0.15 / 0.08] * 2, abs=1e-4)
    unit.start(torch.tensor([True, False], device=device))
    assert (unit.now == 0).all(), "a new episode does not begin with the old speed"


def test_a_drive_that_does_not_fit_the_robot_is_refused(device):
    zeros = lambda: wp.zeros((2, 2), dtype=float, device=device)
    for changes, message in (
        ({"top_speed": (3.0, 0.0, 0.0, 0.0)}, "'left' at 37.5 rad/s, but it reaches only 20.0"),
        ({"top_speed": (1.0, 0.0, 2.0)}, "needs four numbers each"),
        ({"braking": (0.0, 0.0, 0.0, 8.0)}, "needs an acceleration and braking above 0"),
        ({"wheels": CART.driving.wheels[:1]}, "has 2 joints, but wheels has 1 rows"),
    ):
        with pytest.raises(ValueError, match=message):
            wrong = dataclasses.replace(CART, driving=dataclasses.replace(CART.driving, **changes))
            BodyDrive(wrong, Motors(zeros(), zeros(), zeros(), zeros(), ["left", "right"], 0), 0.1)


# The cart


def test_the_cart_does_what_it_is_told_in_every_direction(device):
    """Also that the filter's model of the links' motion agrees with the physics."""
    from hrisim.simulator.observe import DrivingModel

    sim = drive(device, 0.6, 0.5, 0.0, 0.8, robot={"type": "cart", "start_noise": 0, "start_position": [{"min": -2, "max": 2}, 1], "start_heading": {"min": -3, "max": 3}})
    sim.step()
    start = sim.physics.q[:, :7].clone()
    assert (start[:, 1] - 1).abs().max() < 0.01 and start[:, 0].std() > 0.5 and start[:, 5].std() > 0.3, "random places and headings"
    steps(sim, 79)
    view = sim.robot_view
    model = DrivingModel(sim.physics, sim.robot)
    ahead = model.link_jacobian[:, 0, :3, FORWARD]
    assert torch.allclose((view.base_linear_velocity * ahead).sum(1), torch.full((8,), 0.6, device=device), atol=0.02)
    assert torch.allclose(view.base_angular_velocity[:, 2], torch.full((8,), 0.8, device=device), atol=0.08), "wide wheels rub a little when they turn"
    told = torch.tensor([0.6, 0.5, 0.0, float(view.base_angular_velocity[:, 2].mean())], device=device)
    before = model.link_position.clone()
    sim.physics.tick()
    sim.physics.advance()
    moved = (model.link_position - before) / sim.dt
    assert torch.allclose(moved, model.link_jacobian[:, :, :3] @ told, atol=0.03), "sideways is not possible, so the model does not count on it"
    assert (sim.metrics.totals["tick"] > 0).all() and (sim.metrics.clamped > 0).all()


def test_energy_and_effort_are_what_it_takes_to_get_going(device):
    sim = drive(device, 1.0, run={"num_envs": 4, "episodes_per_env": 1, "episode_length_s": 0.8})
    while not sim.done():
        sim.step()
    motion = 0.5 * 22.2 * 1.0**2 + 2 * 0.5 * (0.02 + 0.0032) * (1 / 0.08) ** 2  # the whole cart moves, and both motors and wheels turn
    assert torch.allclose(value(sim, "energy_j"), torch.full((4,), motion, device=device), rtol=0.03), f"{value(sim, 'energy_j')}, expected {motion}"
    torque = (22.2 + 2 * (0.02 + 0.0032) / 0.08**2) * 1.5 * 0.08 / 2  # of each motor, while the cart gets faster by 1.5 m/s²
    expected = 2 * torque**2 * 1.0 / 1.5
    assert torch.allclose(value(sim, "effort_n2m2s"), torch.full((4,), expected, device=device), rtol=0.03), f"{value(sim, 'effort_n2m2s')}, expected {expected}"
    assert value(sim, "collision_s").isnan().all() and measure(sim.metrics)["collision_rate"]["value"] is None, "no obstacles, so no such value"


def test_a_controller_sees_the_torque_that_the_motors_give(device):
    """While the cart gets faster, MuJoCo's own number is a fifth too high."""
    sim = drive(device, 1.0)
    steps(sim, 30)
    torque = (22.2 + 2 * (0.02 + 0.0032) / 0.08**2) * 1.5 * 0.08 / 2
    seen = sim.robot_view.joint_torque
    assert seen.shape == (8, 2) and torch.allclose(seen, torch.full((8, 2), torque, device=device), rtol=0.03), f"{seen}, expected {torque}"
    sim.ended[0] = True
    sim.reset()
    assert (seen[0] == 0).all() and (seen[1:] != 0).all(), "a new episode does not begin with the old torque"


def test_tipping_over_is_a_failure(device):
    sim = drive(device, run={"num_envs": 4, "episodes_per_env": 1, "episode_length_s": 0.3})
    sim.step()
    sim.physics.q[1, 2], sim.physics.q[1, 3:7] = 0.3, torch.tensor([0.70710678, 0, 0, 0.70710678], device=device)
    sim.task.place[2] = sim.physics.q[2, :3]
    while not sim.done():
        sim.step()
    assert sim.metrics.result[:, 0].tolist() == [3, 1, 0, 3], "timeout, failure, success, timeout"
    upright = torch.tensor([[0.0, 0, 0, 1]] * 4, device=device)
    sunk = SimpleNamespace(base_position=torch.full((4, 3), -0.01, device=device), base_orientation=upright)
    assert not sim.task.status(SimpleNamespace(robot=sunk))[1].any(), "the origin of your own robot may be at the floor, and then sinks in a little"


def test_a_protective_stop_brakes_the_cart(device):
    sim = drive(device, 1.0, zones={"items": [AROUND]}, monitor={"mode": "stop", "reaction_time_s": 0.05})
    steps(sim, 80)
    assert (sim.monitor.stops == 0).all() and torch.allclose(sim.robot_view.base_linear_velocity[:, 0], torch.ones(8, device=device), atol=0.02)
    steps(sim, 100)
    assert (sim.monitor.stops == 1).all() and sim.robot_view.base_linear_velocity.norm(dim=1).max() < 0.02
    into = -sim.zones.clearance[:, 0, 0]
    assert ((into > 0.12) & (into < 0.26)).all(), f"5 cm until it reacts and 17 cm to brake from 1 m/s with 3 m/s²: {into}"


def test_a_robot_that_can_move_sideways_does_not_turn_first(device):
    """It looks along y and the place lies along x, so to its right."""
    from hrisim.robot import DriveTo

    half = 0.5**0.5
    see = SimpleNamespace(
        robot=SimpleNamespace(base_position=torch.zeros(1, 3, device=device), base_orientation=torch.tensor([[0, 0, half, half]], device=device)),
        task=SimpleNamespace(target_position=torch.tensor([[2.0, 0, 0]], device=device)),
    )
    for sideways, expected in ((0.5, [0, -0.5, 0, -2]), (0.0, [0, 0, 0, -2])):
        robot = dataclasses.replace(CART, driving=dataclasses.replace(CART.driving, top_speed=(1.0, sideways, 0.0, 2.0), acceleration=(1.0,) * 4, braking=(1.0,) * 4))
        command = DriveTo(SimpleNamespace(robot=robot), DriveTo.Params()).act(see)[0].tolist()
        assert command == pytest.approx(expected, abs=1e-6)


# Obstacles


def test_obstacles_are_solid_and_hits_are_counted(device):
    aside = {"name": "aside", "size": [0.3, 0.3, 0.3], "position": [0, 2.0], "heading": 0.5}
    start = {"type": "cart", "start_noise": 0, "start_position": [0, {"min": -2, "max": 2}]}
    sim = drive(device, 1.0, obstacles=[BOX, aside], robot=start, run={"num_envs": 24, "episodes_per_env": 1, "episode_length_s": 2.0})
    sim.step()
    while bool(sim.metrics.held.any()):
        sim.step()
    side = sim.physics.q[:, 1].clone()
    assert (sim.solid.clearance > 0).all(), "nobody starts inside of one"
    while not sim.done():
        sim.step()
    hit, free = side.abs() < 0.6, side.abs() > 0.8
    assert hit.sum() > 3 and free.sum() > 3
    assert (value(sim, "collision_s")[hit] > 0.5).all() and (value(sim, "collision_s")[free] == 0).all()
    rate = measure(sim.metrics)["collision_rate"]
    assert rate["value"] == pytest.approx(float((value(sim, "collision_s") > 0).float().mean())) and rate["episodes"] == 24


def test_a_near_miss_is_no_collision(device):
    sim = drive(device, obstacles=[BOX])
    sim.step()
    sim.physics.q[:4, 0], sim.physics.q[4:, 0] = 1.0 - 0.25 - 0.004, 1.0 - 0.25  # its front is 4 mm away, or touches
    steps(sim, 5)
    assert wp.to_torch(sim.collisions.touching).tolist() == [0] * 4 + [1] * 4


def test_holding_something_is_no_collision(device):
    """The gripper touches the cube all the time, but only the obstacle counts."""
    sim = Simulation(make_config(task={"type": "pick_and_place"}, obstacles=[{**BOX, "position": [3, 0]}], controller={"type": "helpers:Squeezes"}, run={"num_envs": 2, "episode_length_s": 9}), device)
    sim.step()
    for _ in range(40):  # until the fingers have closed around it
        sim.physics.objects[:, 0, :3], sim.physics.object_speed[:] = sim.robot_view.ee_position, 0
        sim.step()
    assert sim.grasp.held.all() and not wp.to_torch(sim.metrics.wp.touched).any()


def test_impossible_starts_name_the_obstacle(device):
    here = {**BOX, "position": [0, 0]}
    for sections, message in (
        ({"obstacles": [here]}, "The robot starts inside the obstacle 'box'"),
        ({"obstacles": [{**BOX, "position": [5, 0]}], "task": {"type": "go_to", "params": {"area": [5, 5, 0, 0]}}}, "The goal or an object lies inside the obstacle 'box'"),
    ):
        sim = drive(device, **sections, run={"num_envs": 2, "episodes_per_env": 1, "episode_length_s": 1})
        sim.reset()
        sim.draw[:] = 100
        with pytest.raises(SimulationError, match=message):
            sim.done()


# People


@pytest.mark.parametrize("motion", ["walk_across", "walk_in"])
def test_people_walk_on_two_legs(motion, device):
    """Without jumps, on the floor, and with one foot that hardly moves while the other swings."""
    dt, n = 0.01, 900
    section = HumanSection.model_validate({"type": "scripted", "motion": motion, "speed": 1.2, "start_delay_s": 0.3})
    human = Human(section, n, dt, device)  # every environment is one moment
    human.move(wp.array(np.arange(n), dtype=int, device=device), 0)
    body = {name: wp.to_torch(getattr(human.body, name)).cpu().numpy() for name in ("position", "orientation", "linear")}
    x, y, z, w = np.moveaxis(body["orientation"], -1, 0)
    along = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1) * human.length[0].cpu().numpy()[:, None] / 2
    lowest = np.minimum((body["position"] - along)[..., 2], (body["position"] + along)[..., 2]) - human.radius[0].cpu().numpy()
    assert lowest.min() == pytest.approx(0, abs=1e-3), "the feet stand on the floor and never go below it"
    legs = [HUMAN_LINKS.index("left_leg"), HUMAN_LINKS.index("right_leg")]
    feet = (body["position"] + along)[:, legs]
    walks = np.linalg.norm(body["linear"][1:, HUMAN_LINKS.index("torso")], axis=1) > 1
    foot_speed = np.linalg.norm(np.diff(feet, axis=0), axis=2)[walks] / dt
    assert np.median(foot_speed.min(1)) < 0.6 and foot_speed.max() < 2.6 and np.linalg.norm(feet[:, 0] - feet[:, 1], axis=1).max() > 0.4
    assert np.linalg.norm(np.diff(body["position"], axis=0), axis=2).max() < 2.6 * dt, "no jumps"
    side = body["position"][:, HUMAN_LINKS.index("torso"), 1]
    if motion == "walk_across":
        assert side[0] == -2.5 and side.max() == pytest.approx(2.5) and side.argmax() * dt == pytest.approx(0.3 + 5 / 1.2, abs=0.02) and side[-1] < -1, "there and back"


def test_a_low_robot_meets_the_legs(device):
    """Before people had legs, a cart could drive through below them."""
    sim = drive(device, human={"type": "scripted", "motion": "walk_in", "speed": 1.0, "position": [0.5, 0, 0], "target": [0.5, 0, 0]}, zones={"items": [PERSON]})
    sim.step()
    gap = np.hypot(0.5 - 0.13, 0.055 * 1.75) - 0.23 - 0.045 * 1.75  # from the front of the cart to a leg beside its middle
    assert torch.allclose(sim.human.separation, torch.full((8,), gap, device=device).float(), atol=2e-3), f"{sim.human.separation}, expected {gap}"


# The filter


def test_the_filter_keeps_a_fast_cart_out_of_a_fixed_zone(device):
    """From many directions, at top speed, also while it turns."""
    ring = {"start_position": [{"min": -1, "max": 0}, {"min": -1, "max": 1}], "start_heading": {"min": -0.6, "max": 0.6}}
    for turning, filters, violated in ((0.4, [{"type": "cbf"}], False), (0.0, [], True)):
        sim = drive(device, 1.0, 0, 0, turning, zones={"items": [AROUND]}, filters=filters, robot={"type": "cart", "start_noise": 0, **ring}, run={"num_envs": 48, "episodes_per_env": 1, "episode_length_s": 2.5})
        while not sim.done():
            sim.step()
        low = value(sim, "min_clearance_m")
        if violated:
            assert (low < 0).float().mean() > 0.5
        else:
            assert low.min() > 0 and (low < 0.05).float().mean() > 0.3, "it uses the room that there is"


def test_the_filter_gets_out_of_the_way_but_not_into_another_zone(device):
    """Somebody walks at a cart that wants to stay. It drives back, unless there is a wall behind it."""
    towards = {"type": "scripted", "motion": "walk_in", "speed": 0.7, "position": [2.0, 0, 0], "target": [-1.0, 0, 0]}
    wall = {"name": "wall", "shape": {"type": "box", "size": [0.2, 3, 1]}, "position": [-0.8, 0, 0.5]}
    low = {}
    for name, items, filters in (("alone", [PERSON], [{"type": "cbf"}]), ("wall", [PERSON, wall], [{"type": "cbf"}]), ("none", [PERSON], [])):
        sim = drive(device, human=towards, zones={"items": items}, filters=filters, run={"num_envs": 4, "episodes_per_env": 1, "episode_length_s": 3.5})
        least = torch.full((4, len(sim.zones.names)), 9.0, device=device)
        while not sim.done():
            sim.step()
            least = torch.minimum(least, sim.zones.clearance.amin(1)[:, : least.shape[1]]) if not sim.ended.any() else least
        low[name] = least.amin(0)
        assert (value(sim, "no_safe_command_steps") > 50).all() or name != "wall", "it says so when it cannot do both"
    people = lambda name: float(low[name][: len(HUMAN_LINKS)].min())
    assert people("none") < -0.1 and people("alone") > 0 and people("wall") < 0
    assert float(low["wall"][-1]) > 0, "nobody can push it through the wall"


def test_going_to_places_past_people_and_shelves(device):
    """The example with the filter: carts arrive, never enter the shelf's zone, and meet the person less often than without it."""
    import yaml

    met = {}
    for name in ("cart", "cart_filter"):
        raw = yaml.safe_load(open(f"examples/{name}.yaml"))
        raw["run"] |= {"num_envs": 128, "episodes_per_env": 1, "episode_length_s": 6}
        sim = Simulation(check(raw)[0], device)
        while not sim.done():
            sim.step()
        zone = sim.metrics.kept[2][:, 0, : len(sim.zones.names)].bool()
        met[name] = int(zone[:, :-1].any(1).sum()), int(zone[:, -1].sum()), int((value(sim, "collision_s") > 0).sum())
        assert (sim.metrics.result[:, 0] == 0).float().mean() > 0.4 and not (sim.metrics.result[:, 0] == 1).any()
    assert met["cart_filter"][1:] == (0, 0) and met["cart"][1] > 10 and met["cart"][2] > 10, met
    assert met["cart_filter"][0] < 0.6 * met["cart"][0], met


# The config and the viewer


def test_what_does_not_fit_together_is_said_before_the_run():
    cart = {"robot": {"type": "cart", "start_noise": 0}, "task": {"type": "go_to"}, "controller": {"type": "drive_to"}}
    found = lambda **sections: check(raw_config(**cart | sections))[1]
    assert found() == [] == found(obstacles=[BOX], filters=[{"type": "cbf"}], zones={"items": [AROUND]})
    arm = {"type": "franka_fr3", "start_position": [1, 0]}
    assert [p.split(":")[0] for p in found(robot=arm)] == ["robot.start_position, robot.start_heading", "task.type", "controller.type", "controller.type"]
    assert "commands a body velocity" in found(robot={"type": "franka_fr3"})[-1]
    assert "needs a robot with an end effector" in found(controller={"type": "joint_pd"})[0]
    assert "monitor.joint_deceleration: has no effect" in found(monitor={"joint_deceleration": 5})[0]
    assert found(obstacles=[BOX, BOX]) == ["obstacles: two of them have the same name"]
    assert found(obstacles=[{**BOX, "size": [1, 1]}])[0].startswith("obstacles[0].size:") and found(obstacles={"a": 1}) == ["obstacles: must be a list"]


def test_the_view_keeps_the_robot_in_the_middle_and_shows_the_obstacles():
    """Everything else is shifted. Moving the camera would undo what somebody does with the mouse."""
    from hrisim.config import Obstacle

    shown = viewer.Viewer(CART, [], 3, obstacles=[Obstacle(**BOX)])
    try:
        assert shown.model.shape_count == viewer.Viewer.__init__.__globals__["build_scene"](CART, 1, 0.002, "cpu")[0].shape_count + 1
        start = shown.viewer.server.initial_camera
        assert start.look_at == pytest.approx((0, 0, 0.3), abs=0.02) and 3 < np.linalg.norm(np.subtract(start.position, start.look_at)) < 4
        drawn = {}
        keep = lambda name, mesh, poses, *a, **k: drawn.update({name: np.asarray(poses)[:, :3]})
        shown.viewer.log_instances, shown.viewer.log_shapes = keep, lambda name, kind, size, poses, *a, **k: keep(name, None, poses)
        for x in (0.5, -7.0):
            bodies = np.array([[x, 1, 0.08, 0, 0, 0, 1]] * 3 + [[x + 1, 3, 1.5, 0, 0, 0, 1]])
            zone = dict(kind=[BOX_ZONE], on=[True], follows=[-1], rule=[0], clearance=[1.0], margin=[0.1], size=np.ones((1, 3)))
            place = dict(position=np.array([[4.0, 2.0, 0.5]]), orientation=np.array([[0.0, 0, 0, 1]]))
            shown.draw({"time": 0.0, "body_q": bodies, "radius": [0.1], "length": [0.3], **zone, **place})
            everything = np.concatenate(list(drawn.values()))
            for expected in ((0, 0, 0.14), (-x, -1, 0), (1.2 - x, -1, 0.25), (1, 2, 1.5), (4 - x, 1, 0.5)):  # cart, floor, obstacle, person, zone
                assert np.abs(everything - expected).max(axis=1).min() < 1e-3, (expected, everything)
    finally:
        shown.close()
