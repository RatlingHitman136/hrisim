"""The simulated person, and what the robot knows about them."""

import numpy as np
import pytest
import torch
import warp as wp
from conftest import make_config
from test_zones import rotate

from hrisim.config import HUMAN_LINKS
from hrisim.simulator.human import HAND, LOWER_ARM, UPPER_ARM, Human
from hrisim.simulator.loop import Simulation
from hrisim.robot import FR3

REACHING = {"type": "scripted", "motion": "reach", "speed": 0.6, "target": [0.5, 0.1, 0.4]}
PERSON = {"name": "person", "attach_to": "human"}
right_hand = HUMAN_LINKS.index("right_hand")


def path(settings, device, seconds, dt=0.002, envs=1):
    """Position, orientation and velocities of every capsule at every tick."""
    human = Human(make_config(human={**REACHING, **settings}).human, envs, dt, device)
    human.reset(torch.ones(envs, dtype=torch.bool, device=device), type("R", (), {"uniform": lambda self, n: torch.full((envs, n), 0.5, device=device)})())
    out = []
    for tick in range(round(seconds / dt)):
        human.move(wp.full(envs, tick, dtype=int, device=device), 0)
        out.append([wp.to_torch(getattr(human.body, name))[0].cpu().numpy().copy() for name in ("position", "orientation", "linear", "angular")])
    return human, *(np.array(v) for v in zip(*out))


def test_the_hand_reaches_the_target_at_the_given_speed(device):
    _, position, _, velocity, _ = path({"start_delay_s": 0.5}, device, 8)
    hand, speed = position[:, right_hand], np.linalg.norm(velocity[:, right_hand], axis=1)
    distance = np.linalg.norm(hand - [0.5, 0.1, 0.4], axis=1)
    assert distance.min() < 1e-3, "the middle of the hand touches the target"
    assert abs(speed.max() - 0.6) < 0.01, "the highest speed on the way is the configured one"
    assert speed[:250].max() < 1e-4 and distance[:250].std() < 1e-6, "nothing moves during the delay"
    assert (np.diff((distance < 1e-3).astype(int)) == 1).sum() >= 2, "the person reaches out again and again"


def test_a_target_out_of_reach_stretches_the_arm_toward_it(device):
    _, position, *_ = path({"target": [-2, 0, 0.7]}, device, 4)
    shoulder = np.array([1.0, 0.13 * 1.75, 0.818 * 1.75 - 0.75])
    reach = np.linalg.norm(position[:, right_hand] - shoulder, axis=1).max()
    assert abs(reach - 0.98 * (UPPER_ARM + LOWER_ARM + HAND / 2) * 1.75) < 1e-3


def test_walking_in_ends_at_the_target(device):
    _, position, _, velocity, _ = path({"motion": "walk_in", "speed": 1.0, "position": [2.5, 0.5, -0.75], "target": [0.8, 0.0, 0]}, device, 3)
    torso = HUMAN_LINKS.index("torso")
    assert np.allclose(position[0, torso, :2], [2.5, 0.5]) and np.allclose(position[-1, torso, :2], [0.8, 0.0], atol=1e-4)
    legs = HUMAN_LINKS.index("left_leg")  # they swing, and come last
    assert np.allclose(np.linalg.norm(velocity[100:800, :legs], axis=2), 1.0, atol=0.01), "the body moves at walking speed"


def test_bones_keep_their_length_and_scale_with_height(device):
    for height in (1.5, 1.9):
        human, position, turn, *_ = path({"height": height}, device, 4)
        half = rotate(turn, np.array([0, 0, 1.0]) * human.length[0].cpu().numpy()[None, :, None] / 2)
        elbow, wrist = [HUMAN_LINKS.index(n) for n in ("right_upper_arm", "right_lower_arm")], [HUMAN_LINKS.index(n) for n in ("right_lower_arm", "right_hand")]
        assert np.allclose((position - half)[:, elbow[0]], (position - half)[:, elbow[1]], atol=1e-4), "the arm is connected at the elbow"
        assert np.allclose((position + half)[:, wrist[0]], (position - half)[:, wrist[1]], atol=1e-4), "and at the wrist"
        assert np.isclose(human.length[0, right_hand].item(), HAND * height) and position[0, 0, 2] == pytest.approx(0.93 * height - 0.75, abs=1e-4)


def test_velocities_describe_the_motion(device):
    dt = 0.002
    _, position, turn, linear, angular = path({}, device, 4)
    assert np.allclose(np.diff(position, axis=0) / dt, linear[1:], atol=2e-3)
    axis = rotate(turn, np.broadcast_to([0, 0, 1.0], position.shape))
    assert np.allclose(np.diff(axis, axis=0) / dt, np.cross(angular[1:], axis[:-1]), atol=5e-3)
    assert np.abs(angular).max() > 0.3


def test_separation_matches_a_slow_exact_version(device):
    sim = Simulation(make_config(human={**REACHING, "height": {"min": 1.5, "max": 1.9}}, controller={"type": "helpers:Turns"}), device)
    fr3, t = FR3, np.linspace(0, 1, 60)[:, None]
    for _ in range(3):
        for _ in range(40):
            sim.step()
        robot, body = (a.cpu().numpy().astype(float) for a in (sim.physics.body_q, wp.to_torch(sim.human.body.position)))
        turn, radius, length = (a.cpu().numpy().astype(float) for a in (wp.to_torch(sim.human.body.orientation), sim.human.radius, sim.human.length))
        for env in range(8):
            low = np.inf
            for link in fr3.links:
                pose = robot[env, sim.physics.body_names.index(link.body)]
                for a, b, r in link.capsules:
                    p = rotate(pose[3:][None], np.array(a) * (1 - t) + np.array(b) * t) + pose[:3]
                    for i in range(len(HUMAN_LINKS)):
                        q = body[env, i] + rotate(turn[env, i][None], np.array([[0, 0, 1.0]]) * (t - 0.5) * length[env, i])
                        low = min(low, np.linalg.norm(p[:, None] - q[None], axis=2).min() - r - radius[env, i])
            assert abs(low - sim.human.separation[env].item()) < 1e-3


def test_newton_sees_the_same_person(device):
    """The copies in the Newton model are what the viewer and the cameras will show."""
    sim = Simulation(make_config(human={**REACHING, "height": {"min": 1.5, "max": 1.9}}), device)
    for _ in range(30):
        sim.step()
    bodies = sim.physics.body_q[:, len(sim.physics.body_names) :]
    assert torch.allclose(bodies[:, :, :3], wp.to_torch(sim.human.body.position), atol=1e-5)
    assert torch.allclose(bodies[:, :, 3:].abs(), wp.to_torch(sim.human.body.orientation).abs(), atol=1e-4)
    scale = wp.to_torch(sim.physics.model.shape_scale)[sim.physics.human_shapes]
    assert torch.allclose(scale[..., 0], sim.human.radius) and torch.allclose(scale[..., 1], sim.human.length / 2)
    assert sim.human.length[:, 0].std() > 0, "everyone has a different height"


def test_a_zone_around_the_human_is_their_body_plus_the_margin(device):
    """Two separate calculations, of separation and of clearance, have to agree."""
    sim = Simulation(make_config(human={**REACHING, "height": {"min": 1.5, "max": 1.9}}, zones={"items": [{**PERSON, "margin": 0.05}]}), device)
    for _ in range(60):
        sim.step()
    without_base = sim.zones.clearance.amin((1, 2))
    assert torch.allclose(without_base, sim.human.separation - 0.05, atol=1e-4)
    assert sim.zones.names[7] == "person_right_hand"


def test_the_controller_sees_the_human_late_but_the_metrics_do_not(device):
    sim = Simulation(make_config(human={**REACHING, "speed": 1.0}, controller={"type": "helpers:ReadsEverything"}, zones={"items": [PERSON]}), device)
    true, ages = [], []
    for step in range(60):
        sim.step()
        # `true` now holds the positions at the start of every control step, the first being step 0.
        sim.human.move(wp.full(8, step * 5, dtype=int, device=device), 0)
        true.append(wp.to_torch(sim.human.body.position).clone())
        seen = sim.controller.seen.human.link_position
        ages.append(next(age for age in range(step + 1) if torch.allclose(seen, true[step - age], atol=1e-6)) if step > 25 else step % 4)
        assert torch.allclose(seen, true[step - step % 4], atol=1e-6)
    assert max(ages) == 3, "never older than 30 ms"


def test_clearance_reacts_to_the_robot_even_when_the_human_was_not_seen_again(device):
    sim = Simulation(make_config(human={**REACHING, "start_delay_s": 100}, controller={"type": "helpers:ReadsEverything"}, zones={"items": [PERSON]}), device)
    for _ in range(3):
        sim.step()
    zones = sim.controller.seen.zones
    assert torch.allclose(zones.clearance, sim.zones.seen) and zones.valid[:, 1:11, : len(HUMAN_LINKS)].all()
    sim.physics.q[:, 0] += 0.3
    sim.ended[:] = False
    import newton

    newton.eval_fk(sim.physics.model, sim.physics.state.joint_q, sim.physics.state.joint_qd, sim.physics.state)
    before = sim.zones.seen.clone()
    sim.measure_seen()
    assert not torch.allclose(before, sim.zones.seen, atol=1e-3)


def test_zone_velocity_at_a_point_on_the_moving_arm(device):
    sim = Simulation(make_config(human={**REACHING, "speed": 1.0}, controller={"type": "helpers:ReadsEverything"}, zones={"items": [PERSON]}), device)
    for _ in range(45):
        sim.step()
    zones, body = sim.controller.seen.zones, sim.controller.seen.human
    arm = zones.zone_point[:, 5, : len(HUMAN_LINKS)] - body.link_position
    expected = body.link_linear_velocity + torch.linalg.cross(body.link_angular_velocity, arm)
    assert torch.allclose(zones.zone_point_velocity[:, 5, : len(HUMAN_LINKS)], expected, atol=1e-5) and expected.norm(dim=-1).max() > 0.3


def test_the_human_does_not_change_the_robot(device):
    """They have no contact, so the arm moves the same with and without a person in the way."""
    alone = Simulation(make_config(), device)
    together = Simulation(make_config(human={**REACHING, "target": [0.4, 0, 0.5]}), device)
    for _ in range(100):
        alone.step()
        together.step()
    assert torch.allclose(alone.physics.q, together.physics.q, atol=1e-4)
