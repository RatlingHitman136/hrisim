"""How fast and how hard the robot touches the person."""

import csv
import json
import math

import pytest
import torch
import warp as wp
from conftest import make_config, raw_config

from hrisim.config import HUMAN_LINKS, check
from hrisim.runs import results
from hrisim.runs.split import Split
from hrisim.simulator.contact import impact
from hrisim.simulator.loop import Simulation
from hrisim.simulator.metrics import VALUES
from hrisim.simulator.statistics import measure

HAND = {"mass": 0.6, "stiffness": 75000, "limit": 280, "source": "arXiv 2203.02706"}
SOFT = {"mass": 40, "stiffness": 1000, "source": "made up for this test"}
ALL = {part: SOFT for part in ("head", "torso", "upper_arm", "lower_arm", "leg")}
REACHING = {"type": "scripted", "motion": "reach", "speed": 0.8, "target": [0.4, 0, 0.5]}
STANDING = {"type": "scripted", "motion": "walk_in", "speed": 1.0, "start_delay_s": 99, "position": [0.8, 0.3, -0.75], "target": [0, 0.3, -0.75]}
STILL, TURNS = {"type": "helpers:Still", "rate_hz": 500}, {"type": "helpers:Turns", "rate_hz": 500, "params": {"speed": 1.0}}
OUTSTRETCHED = {"start_joints": [-1.2, 0.3, 0, -1.5, 0, 1.8, 0.785], "start_noise": 0.05}
CART = dict(robot={"type": "cart", "start_noise": 0}, task={"type": "go_to", "params": {"area": (30, 31, 0, 1)}}, controller={"type": "helpers:Ahead", "rate_hz": 500, "params": {"speed": 1.0}})
SCENES = {
    "person": dict(human={**REACHING, "target": [0.25, 0.1, 0.5]}, controller=STILL),
    "arm": dict(human=STANDING, robot=OUTSTRETCHED, controller=TURNS),
    "both": dict(human={**REACHING, "position": [0.9, 0.2, -0.75], "target": [0.3, 0.2, 0.5]}, robot=OUTSTRETCHED, controller=TURNS),
    "cart": dict(CART, human={"type": "scripted", "motion": "walk_in", "speed": 1.0, "position": [2, 0.1, 0], "target": [0, 0.1, 0]}),
}


def value(sim, name):
    return sim.metrics.values[:, 0, VALUES.index(name)]


def until_contact(sim, steps=1500):
    """Runs until every environment had a contact, or for so many steps. Returns how fast the distance shrank in the step of the contact, and the speed known after it."""
    shrank, before = torch.full((sim.physics.n,), float("nan"), device=sim.device), None
    speed = shrank.clone()
    for _ in range(steps):
        sim.step()
        now = sim.human.separation.clone()
        if before is not None:
            new = shrank.isnan() & (now <= 0)
            shrank, speed = torch.where(new, (before - now) / sim.dt, shrank), torch.where(new, sim.contact.columns()[0], speed)
        before = now
        if not shrank.isnan().any():
            break
    return shrank, speed


def contact(sim):
    return [column.clone() for column in sim.contact.columns()]


@pytest.mark.parametrize("scene", SCENES)
def test_the_speed_is_how_fast_the_distance_shrinks(scene, device):
    sim = Simulation(make_config(run={"episode_length_s": 5}, **SCENES[scene]), device)
    shrank, speed = until_contact(sim, 1000)
    met = ~shrank.isnan()
    highest, force, part, over = contact(sim)
    assert (highest[met] >= speed[met]).all(), "a later contact can be faster"
    assert met.sum() >= 3 and torch.equal(met, ~speed.isnan()) and torch.equal(met, ~part.isnan())
    first = torch.allclose(speed[met], shrank[met], atol=0.005, rtol=0.01)
    assert first and speed[met].max() > 0.1, (speed, shrank)
    assert force.isnan().all() and over.isnan().all(), "no values, so only speed and body part are known"


@wp.kernel
def ask(given: wp.array(dtype=wp.vec4), found: wp.array(dtype=float)):
    i = wp.tid()
    found[i] = impact(given[i][0], given[i][1], given[i][2], given[i][3])


def test_the_force_matches_published_examples(device):
    """From arXiv 2009.01036: robots of 30 and 20 kg, of which half counts, and a hand that cannot give way."""
    given = [(0.13, 15, 1e9, 75000), (0.26, 15, 1e9, 75000), (0.16, 10, 1e9, 75000), (0.32, 10, 1e9, 75000), (0.5, 2, 2, 400)]
    found = wp.zeros(len(given), dtype=float, device=device)
    wp.launch(ask, len(given), inputs=[wp.array(given, dtype=wp.vec4, device=device)], outputs=[found], device=device)
    assert found.numpy() == pytest.approx([140, 280, 140, 280, 10], rel=0.03)


def test_half_the_speed_gives_half_the_force(device):
    """The moving parts of the arm weigh 16.2 kg, and half of that counts."""
    forces = []
    for speed in (0.4, 0.8):
        sim = Simulation(make_config(run={"episode_length_s": 9}, human={**REACHING, "speed": speed, "body_parts": {"hand": HAND, **ALL}}, robot={"start_noise": 0}, controller=STILL), device)
        until_contact(sim, 3000)
        fast, force, part, over = contact(sim)
        assert HUMAN_LINKS[int(part[0])] == "right_hand"
        assert torch.allclose(force, fast * math.sqrt(75000 / (1 / 8.104 + 1 / 0.6)), rtol=1e-3)
        assert torch.equal(over, (force > 280).float())
        forces.append(force)
    assert torch.allclose(2 * forces[0], forces[1], rtol=0.02)


def test_a_held_object_adds_its_mass(device):
    config = make_config(task={"type": "pick_and_place"}, human={**REACHING, "body_parts": {"hand": SOFT, **ALL}}, controller={"type": "helpers:Still"})
    sim, forces = Simulation(config, device), []
    sim.contact.values[-1] = 5.0  # kg, so that it shows
    sim.step()
    wp.to_torch(sim.human.body.position)[:] = sim.robot_view.ee_position[:, None] + torch.tensor([0.05, 0, 0], device=device)
    wp.to_torch(sim.human.body.linear)[:] = torch.tensor([-1.0, 0, 0], device=device)
    sim.human.separation[:] = -0.01  # as if they had just met
    for held in (False, True):
        sim.grasp.held[:] = held
        sim.contact.start(torch.ones(8, dtype=torch.bool, device=device))
        sim.contact.look(sim.metrics.held_wp)
        forces.append(contact(sim)[1])
    more = math.sqrt((1 / 8.104 + 1 / 40) / (1 / 13.104 + 1 / 40))
    assert (forces[0] > 1).all() and torch.allclose(forces[1] / forces[0], torch.tensor(more, device=device), rtol=1e-3)


def test_passing_through_the_person_is_one_contact(device):
    sim = Simulation(make_config(run={"episode_length_s": 5}, **SCENES["person"]), device)
    while not (sim.human.separation <= 0).any():
        sim.step()
    inside, steps = sim.human.separation <= 0, 0
    sim.contact.found["speed"][:] = 0.0
    while inside.any():
        assert (sim.contact.found["speed"][inside] == 0).all(), "nothing new as long as they overlap"
        sim.step()
        inside &= sim.human.separation <= 0
        steps += 1
    assert steps > 100


@pytest.mark.parametrize("limits, expected", [({}, None), ({"hand": 1e6}, 0), ({"hand": 1e-3}, 1)])
def test_what_is_over_the_limit(limits, expected, device):
    parts = {"hand": {**HAND, "limit": limits.get("hand")}}
    sim = Simulation(make_config(human={**REACHING, "body_parts": parts}, robot={"start_noise": 0}, controller=STILL), device)
    until_contact(sim)
    over = sim.contact.columns()[3]
    assert over.isnan().all() if expected is None else (over == expected).all()
    # One contact that cannot be judged: what was over stays over, but nothing is called below the limit any more.
    sim.contact.found["unjudged"][:] = 1
    over = sim.contact.columns()[3]
    assert (over == 1).all() if expected == 1 else over.isnan().all()


def finished(device, **human):
    """Six short episodes: in the first three the hand meets the arm, in the others nobody comes near."""
    config = make_config(run={"num_envs": 6, "episodes_per_env": 1, "episode_length_s": 3}, human={**REACHING, **human}, robot={"start_noise": 0}, controller={"type": "helpers:Still"})
    sim = Simulation(config, device)
    sim.step()
    sim.human.values[3:, 2] = 99.0  # the delay
    for _ in range(305):
        sim.step()
    return sim


def test_the_results_name_the_part_and_count_only_what_could_be_judged(tmp_path, device):
    sim = finished(device, body_parts={"hand": {**HAND, "limit": 1.0}})
    summary = results.write(tmp_path, sim, {})
    rows = list(csv.DictReader(open(tmp_path / "episodes.csv")))
    assert [row["contact_part"] for row in rows] == ["right_hand"] * 3 + [""] * 3 and [row["contact_over_limit"] for row in rows] == ["1"] * 3 + [""] * 3
    assert all(float(row["contact_force_n"]) > 1 for row in rows[:3]) and all(row["contact_force_n"] == row["contact_speed_mps"] == "" for row in rows[3:])
    rate = summary["metrics"]["over_limit_rate"]
    assert (rate["value"], rate["episodes"]) == (0.5, 6) and rate["low"] < 0.5 < rate["high"], "episodes without contact count as not over"
    assert not {"contact_part", "contact_over_limit"} & set(summary["metrics"]) and not summary["warnings"]
    json.dumps(summary)

    other = finished(device, body_parts={"torso": {**HAND}})
    summary = results.write(tmp_path, other, {})
    assert summary["metrics"]["over_limit_rate"]["episodes"] == 3 and "in 3 episodes" in summary["warnings"][0]
    assert measure(finished(device).metrics)["over_limit_rate"]["value"] is None, "no limits at all, so no rate"


def test_a_split_run_has_the_same_contacts(device):
    config = make_config(run={"num_envs": 4, "episodes_per_env": 1, "episode_length_s": 2}, human={**REACHING, "body_parts": {"hand": HAND}}, controller={"type": "helpers:Still"})
    whole, split = Simulation(config, "cpu"), Split(config, 2)
    try:
        for _ in range(205):
            whole.step()
            split.step()
        assert not value(whole, "contact_force_n").isnan().all()
        assert torch.allclose(whole.metrics.values, split.metrics.values, atol=1e-4, rtol=1e-3, equal_nan=True)
        assert measure(whole.metrics)["over_limit_rate"] == measure(split.metrics)["over_limit_rate"]
    finally:
        split.close()


def test_values_need_a_source_and_an_arm():
    problems = lambda parts, **sections: " ".join(check(raw_config(human={**REACHING, "body_parts": parts}, **sections))[1])
    assert not problems({"hand": HAND})
    assert "source: is required" in problems({"hand": {"mass": 0.6, "stiffness": 75000}})
    assert "human.body_parts" in problems({"tail": HAND})
    assert "arms with a fixed base" in problems({"hand": HAND}, **CART)
