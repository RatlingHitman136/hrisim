"""Zones around a person whose margin also covers the distance that the robot needs to stop."""

import pytest
import torch
import warp as wp
from conftest import WALL, make_config, raw_config

from hrisim.config import check
from hrisim.runs.split import Split
from hrisim.simulator.loop import Simulation
from hrisim.simulator.metrics import VALUES
from hrisim.simulator.separation import Brakes, _find_joints, to_stop

FAR = {"area": (30, 31, 0, 1)}  # so that nobody arrives
CART = dict(robot={"type": "cart"}, task={"type": "go_to", "params": FAR})
ROBOTS = {
    "arm": dict(controller={"type": "helpers:Spins", "rate_hz": 500}),
    "arm with torques": dict(controller={"type": "helpers:SpinsWithTorque", "rate_hz": 500}),
    "cart": dict(**CART, controller={"type": "helpers:Drives", "rate_hz": 500}),
    "drone": dict(robot={"type": "crazyflie_2", "start_position": [0, 0, 9]}, task={"type": "go_to", "params": FAR}, controller={"type": "helpers:Drives", "rate_hz": 500}),
}
STANDING = {"type": "scripted", "motion": "walk_in", "speed": 1.0, "start_delay_s": 99, "position": [4, 0, 0], "target": [1, 0, 0]}


def person(**separation):
    return {"name": "person", "attach_to": "human", "margin": 0.05, "separation": separation}


def value(sim, name):
    return sim.metrics.values[:, 0, VALUES.index(name)]


@wp.kernel
def ask(
    body_q: wp.array2d(dtype=wp.transform), body_qd: wp.array2d(dtype=wp.spatial_vector), brakes: Brakes, point: wp.array2d(dtype=wp.vec3),
    toward: wp.array(dtype=wp.vec3), found: wp.array3d(dtype=wp.vec2),
):  # fmt: skip
    env, link, k = wp.tid()
    found[env, link, k] = to_stop(body_q, body_qd, brakes, env, link, point[env, link], toward[k])


def calculated(sim, point, toward):
    """Distance and time to stop, for a point of every link and every direction."""
    found = wp.zeros((*point.shape[:2], len(toward)), dtype=wp.vec2, device=sim.zones.device)
    wp.launch(_find_joints, sim.separation.brakes.stops.shape, inputs=[sim.physics.body_q_wp, sim.physics.body_qd_wp, sim.separation.brakes], device=sim.zones.device)
    given = [sim.physics.body_q_wp, sim.physics.body_qd_wp, sim.separation.brakes, wp.from_torch(point.contiguous(), dtype=wp.vec3), wp.from_torch(toward, dtype=wp.vec3)]
    wp.launch(ask, found.shape, inputs=given, outputs=[found], device=sim.zones.device)
    return wp.to_torch(found).unbind(-1)


def ends(sim):
    """An end of the first capsule of every link, in the room. The link's origin for one without capsules."""
    pose = sim.physics.body_q[:, [sim.physics.body_names.index(link.body) for link in sim.robot.links]]
    local = torch.tensor([link.capsules[0][1] if link.capsules else (0, 0, 0) for link in sim.robot.links], dtype=torch.float32, device=pose.device)
    local, u, w = local.expand(pose.shape[0], -1, -1), pose[..., 3:6], pose[..., 6:]
    return pose[..., :3] + local + 2 * torch.linalg.cross(u, torch.linalg.cross(u, local) + w * local)


@pytest.mark.parametrize("robot", ROBOTS)
def test_no_robot_needs_more_than_the_calculated_distance(robot, device):
    """Real protective stops from many speeds, seen from many directions."""
    start = {"arm": 0.3, "arm with torques": 0.3, "cart": 1.5, "drone": 2.0}[robot]
    everywhere = {"name": "everywhere", "shape": {"type": "sphere", "radius": 50}, "active": [[start, 99]]}
    sim = Simulation(make_config(run={"num_envs": 32, "episode_length_s": 9}, monitor={"mode": "stop"}, zones={"items": [everywhere]}, **ROBOTS[robot]), device)
    for _ in range(round(start / sim.period)):
        sim.step()
    assert (sim.metrics.totals["violated"] == 1).all(), "this is the moment in which the monitor notices it"
    toward = torch.nn.functional.normalize(torch.randn(40, 3, generator=torch.Generator().manual_seed(0)), dim=1).to(device)
    before = ends(sim)
    way, _ = calculated(sim, before, toward)
    moved = torch.zeros_like(way)
    for _ in range(round(1.2 / sim.period)):
        sim.step()
        moved = torch.maximum(moved, (ends(sim) - before) @ toward.T)
    assert (sim.monitor.stops == 1).all() and (sim.episode == 0).all() and moved.max() > 0.2
    assert (moved - way).max() < 0.005, "never too small"
    far = moved > 0.1
    assert (way / moved)[far].median() < 3, "but not far too large either"


def test_an_arm_that_turns_one_joint_matches_the_calculation_by_hand(device):
    """It turns at 0.5 rad/s and brakes with 10 rad/s²: after 0.1 s and one physics step it needs 0.05 s more."""
    sim = Simulation(make_config(controller={"type": "helpers:Turns"}), device)
    for _ in range(30):
        sim.step()
    point = ends(sim)
    hand = sim.robot.link_names.index("hand")
    x, y = point[0, hand, :2].tolist()
    lever = (x * x + y * y) ** 0.5
    toward = torch.tensor([[-y / lever, x / lever, 0], [y / lever, -x / lever, 0]], device=device)
    way, time = (v[0, hand].tolist() for v in calculated(sim, point, toward))
    turned = 0.5 * 0.102 + 0.5**2 / (2 * 10)
    bend = turned**2 * lever / 2
    assert way == pytest.approx([turned * lever + bend, bend], abs=5e-4) and time == pytest.approx([0.152] * 2, abs=1e-3)


@pytest.mark.parametrize("speed, robot, lasts", [(0.0, 0.0, 0.102), (1.0, 0.102 + 1 / 6, 0.102 + 1 / 3), (-1.0, 0.0, 0.102 + 1 / 3)])
def test_clearance_matches_the_calculation_by_hand(speed, robot, lasts, device):
    """A cart that stands, drives to a person and drives away. It brakes with 3 m/s²."""
    lowest = []
    for zone in (person(person_speed=1.6), person(), {**person(), "separation": None}):
        sim = Simulation(make_config(**CART, human=STANDING, controller={"type": "helpers:Ahead", "params": {"speed": speed}}, zones={"items": [zone]}), device)
        for _ in range(100):
            sim.step()
        lowest.append(sim.zones.clearance.amin((1, 2)))
    assumed, measured, fixed = lowest
    nearest = divmod(int(sim.zones.clearance[0].argmin()), sim.zones.shape[2])
    straight = -sim.zones.details(sim.physics.body_q_wp)[0][0, nearest[0], nearest[1], 0].item()  # the nearest hand is a bit to the side and higher up
    assert 0.9 < straight < 1
    assert torch.allclose(fixed - measured, torch.tensor(robot * straight, device=device), atol=4e-3), "the person stands"
    assert torch.allclose(measured - assumed, torch.tensor(1.6 * lasts, device=device), atol=4e-3)


def test_the_speed_of_the_person_counts_when_it_is_measured(device):
    walking = {**STANDING, "start_delay_s": 0}
    sims = [Simulation(make_config(**CART, human=walking, controller={"type": "helpers:Ahead", "params": {"speed": 0}}, zones={"items": [zone]}), device) for zone in (person(), {**person(), "separation": None})]
    for _ in range(50):
        for sim in sims:
            sim.step()
    torso = sims[0].zones.names.index("person_torso")
    needed = (sims[1].zones.clearance - sims[0].zones.clearance)[:, 0, torso]
    assert torch.allclose(needed, torch.tensor(1.0 * 0.102, device=device), atol=5e-3), "they come at 1 m/s"


def test_a_slow_robot_may_come_closer_and_neither_touches(device):
    closest = []
    for speed in (0.3, 1.0):
        config = make_config(**CART, run={"episodes_per_env": 1, "episode_length_s": 14}, human=STANDING, controller={"type": "helpers:Ahead", "params": {"speed": speed}},
                             monitor={"mode": "stop"}, zones={"items": [person()]})  # fmt: skip
        sim = Simulation(config, device)
        while not (sim.monitor.stopping.numpy() == 1).all():
            sim.step()
            assert sim.metrics.steps.max() < 1390, "it should have stopped"
        closest.append(sim.human.separation.clone())
        for _ in range(1405 - int(sim.metrics.steps.max())):
            sim.step()
        assert (value(sim, "min_separation_m") > 0.03).all(), "it stops before contact"
        assert (value(sim, "stopped_s") > 0.5).all() and (value(sim, "violated_share") > 0).all()
    assert (closest[0] < closest[1] - 0.1).all(), closest


def test_a_sweeping_arm_stands_before_a_reaching_person_is_within_the_margin(device):
    human = {"type": "scripted", "motion": "reach", "height": {"min": 1.6, "max": 1.9}, "speed": {"min": 0.5, "max": 1.0}, "start_delay_s": {"min": 0, "max": 0.5},
             "position": [1.0, {"min": -0.2, "max": 0.2}, -0.75], "target": [{"min": 0.4, "max": 0.6}, {"min": -0.2, "max": 0.2}, {"min": 0.3, "max": 0.6}]}  # fmt: skip
    fastest = []
    for zone in (person(), {**person(), "separation": None}):
        config = make_config(run={"num_envs": 64, "episodes_per_env": 1, "episode_length_s": 3}, robot={"start_joints": [-1.5, -0.785, 0, -2.0, 0, 1.57, 0.785]}, human=human,
                             controller={"type": "helpers:Turns", "params": {"speed": 1.0}}, monitor={"mode": "stop", "near_distance": 0.05}, zones={"items": [zone]})  # fmt: skip
        sim = Simulation(config, device)
        for _ in range(305):
            sim.step()
        fastest.append(value(sim, "speed_near_human_mps").nan_to_num(0.0).max())
    assert fastest[0] < 0.1 and fastest[1] > 0.25, fastest


def test_more_room_for_going_on_means_longer_but_not_more_stops(device):
    """A person reaches toward an arm again and again."""
    human, found = {"type": "scripted", "motion": "reach", "speed": 0.6, "target": [0.5, 0, 0.5]}, []
    for more in (0.0, 0.3):
        config = make_config(run={"episodes_per_env": 1, "episode_length_s": 6}, human=human, controller={"type": "helpers:Still"}, monitor={"mode": "stop"}, zones={"items": [person(resume_distance=more)]})
        sim = Simulation(config, device)
        for _ in range(605):
            sim.step()
        found.append((value(sim, "stopped_s"), value(sim, "protective_stops")))
    (short, many), (long, few) = found
    near = many > 0  # the others are never in the way
    assert near.any() and (few <= many)[near].all() and (few < many).any() and (long > short + 0.2)[near].all(), found


def test_other_zones_stay_as_they_are(device):
    human = {"type": "scripted", "motion": "reach", "speed": 0.8}
    sims = [Simulation(make_config(human=human, controller={"type": "helpers:ReadsTurning"}, zones={"items": [WALL, zone]}), device) for zone in (person(), {**person(), "separation": None})]
    for _ in range(33):  # the last step has just seen the person
        for sim in sims:
            sim.step()
    new, old = sims
    assert torch.equal(new.zones.clearance[..., 0], old.zones.clearance[..., 0])
    assert (new.zones.clearance[:, 5, 1:11] < old.zones.clearance[:, 5, 1:11] - 1e-3).any()
    # A controller gets the same number, with the person as they were last seen.
    new.measure_now()
    new.sensing.look(torch.zeros_like(new.metrics.steps))
    new.measure_seen()
    assert torch.allclose(new.controller.seen.zones.clearance, new.zones.clearance, atol=1e-6)


def test_a_split_run_has_the_same_results(device):
    config = make_config(run={"num_envs": 4, "episodes_per_env": 1, "episode_length_s": 1}, human={"type": "scripted", "motion": "reach", "speed": 1.0, "target": [0.5, 0, 0.5]},
                         monitor={"mode": "stop"}, zones={"items": [person()]})  # fmt: skip
    whole, split = Simulation(config, "cpu"), Split(config, 2)
    try:
        for _ in range(105):
            whole.step()
            split.step()
        assert torch.allclose(whole.metrics.values, split.metrics.values, atol=1e-4, rtol=1e-3, equal_nan=True)
        assert (value(whole, "stopped_s") > 0).any()
    finally:
        split.close()


def test_what_cannot_work_is_refused(device):
    human = {"type": "scripted", "motion": "reach", "speed": 0.5}
    problems = lambda **sections: " ".join(check(raw_config(**{"human": human, "zones": {"items": [person()]}} | sections))[1])
    assert not problems()
    assert "filters[0].type: knows only fixed margins" in problems(filters=[{"type": "cbf"}])
    assert not problems(filters=[{"type": "helpers:Halves"}])
    assert "follow the human" in problems(zones={"items": [{**WALL, "separation": {}}]})
    assert "which walks" in problems(robot={"type": "unitree_go2", "start_noise": 0}, task={"type": "go_to"}, controller={"type": "drive_to"})
    sim = Simulation(make_config(human=human, zones={"items": [person()]}), device)
    with pytest.raises(ValueError):
        sim.zones.edit({"action": "add", "zone": {**WALL, "name": "new", "separation": {}}})
