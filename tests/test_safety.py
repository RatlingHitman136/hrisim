"""The safety monitor, the filters and zones that move by themselves."""

import numpy as np
import pytest
import torch
import warp as wp
from conftest import WALL, make_config
from scipy.optimize import nnls

from hrisim.robot.filters.solver import Solver, speeds
from hrisim.simulator.observe import Dynamics
from hrisim.simulator.loop import Simulation
from hrisim.simulator.metrics import RESULTS, VALUES
from hrisim.simulator.monitor import FREE, STOPPED

EVERYWHERE = {"name": "everywhere", "shape": {"type": "sphere", "radius": 3}}
PERSON = {"name": "person", "attach_to": "human"}


def value(sim, name):
    return sim.metrics.values[:, 0, VALUES.index(name)]


# --- solver ------------------------------------------------------------------
def exact(rows, floor, wanted, low, high):
    """The same problem solved by a trusted method in 64-bit (Lawson and Hanson). None if it is impossible."""
    n = len(wanted)
    g, h = np.concatenate([rows, np.eye(n), -np.eye(n)]), np.concatenate([floor, low, -high])
    h = h - g @ wanted
    e = np.vstack([g.T, h])
    last = np.eye(n + 1)[n]
    u, left = nnls(e, last, maxiter=10000)
    r = e @ u - last
    return None if left < 1e-6 else wanted - r[:n] / r[n]


@pytest.mark.parametrize("limits, joints", [(1, 7), (5, 7), (40, 7), (160, 7), (40, 6), (40, 2)])
def test_solver_matches_a_trusted_one(limits, joints, device):
    rng, n = np.random.default_rng(limits), 300
    rows, wanted = rng.normal(size=(n, limits, joints)), rng.uniform(-3, 3, (n, joints))
    rows /= np.linalg.norm(rows, axis=2, keepdims=True)
    low, high = -rng.uniform(0, 3, (n, joints)), rng.uniform(0, 3, (n, joints))
    floor = rng.uniform(-2, 0.3 if limits < 40 else 0.02, (n, limits))
    tensor = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
    given = wp.from_torch(tensor(rows), dtype=speeds(joints)), wp.from_torch(tensor(floor))
    speed, solved = (t.cpu().numpy() for t in Solver(n, limits, joints, device)(*given, *(tensor(v) for v in (wanted, low, high))))
    expected = [exact(*problem) for problem in zip(rows, floor, wanted, low, high)]
    possible = np.array([e is not None for e in expected])
    assert (solved == possible).mean() > 0.995 and possible.any(), "it knows what is impossible"
    assert max(np.abs(speed[i] - expected[i]).max() for i in np.flatnonzero(possible & solved)) < 1e-3


# --- filter ------------------------------------------------------------------
def test_predicted_clearance_change_is_the_real_one(device):
    """The filter relies on this: how each clearance changes when the joints move a little."""
    import newton

    items = [WALL, {"name": "ball", "shape": {"type": "sphere", "radius": 0.2}, "position": [0.6, -0.4, 0.5]}]
    sim = Simulation(make_config(controller={"type": "helpers:ReadsZones"}, filters=[{"type": "cbf"}], zones={"items": items}), device)
    sim.step()
    groups = sim.observe(sim.ended)
    zones, model = groups["zones"], groups["model"]
    before = sim.zones.clearance.clone()
    rows = zones.direction @ model.link_jacobian[:, :, :3] + torch.linalg.cross(zones.link_point - model.link_position[:, :, None], zones.direction) @ model.link_jacobian[:, :, 3:]
    for joint in range(7):
        sim.physics.q[:, joint] += 1e-3
        newton.eval_fk(sim.physics.model, sim.physics.state.joint_q, sim.physics.state.joint_qd, sim.physics.state)
        sim.measure_now()
        change = (sim.zones.clearance - before)[zones.valid] / 1e-3
        assert (change - rows[..., joint][zones.valid]).abs().max() < 0.01, f"joint {joint + 1}"
        sim.physics.q[:, joint] -= 1e-3


TURN_INTO_WALL = dict(
    run={"episodes_per_env": 1, "episode_length_s": 5},
    robot={"start_noise": 0.1},
    zones={"items": [{**WALL, "shape": {"type": "box", "size": [0.2, 0.2, 1.2]}, "position": [0.2, 0.35, 0.5]}]},
    controller={"type": "helpers:Turns"},
)


def test_the_filter_keeps_an_arm_out_of_a_wall_that_it_would_enter(device):
    def lowest(**more):
        sim = Simulation(make_config(**TURN_INTO_WALL, **more), device)
        for _ in range(510):
            sim.step()
        return sim, value(sim, "min_clearance_m")

    _, without = lowest()
    sim, filtered = lowest(filters=[{"type": "cbf"}])
    assert (without < -0.05).all()
    assert (filtered >= 0).all() and (filtered < 0.02).all(), "it gets close but never enters"
    assert (value(sim, "filtered_steps") > 100).all() and (value(sim, "no_safe_command_steps") == 0).all()


@pytest.mark.parametrize("rule", ["keep_out", "keep_in"])
def test_the_filter_prevents_every_violation_of_fixed_zones(rule, device):
    """Random goals, many of them behind a zone. Episodes that start within the buffer are not promised anything."""
    inside = [{"name": "tight", "shape": {"type": "box", "size": [0.9, 0.5, 1.1]}, "rule": "keep_in", "position": [0.2, 0, 0.45]}]
    around = [
        {"name": "machine", "shape": {"type": "box", "size": [0.3, 0.2, 0.5]}, "position": [0.55, {"min": 0.2, "max": 0.4}, 0.25]},
        {"name": "shelf", "shape": {"type": "sphere", "radius": {"min": 0.05, "max": 0.15}}, "position": [0.45, -0.3, 0.45]},
    ]
    share, envs = [], 256 if device != "cpu" else 48
    for filters in ([], [{"type": "cbf"}]):
        config = make_config(
            run={"num_envs": envs, "episodes_per_env": 1, "episode_length_s": 3}, robot={"start_noise": 0.05}, filters=filters,
            controller={"params": {"max_speed": 2.6, "gain": 8}}, zones={"items": inside if rule == "keep_in" else around},
        )  # fmt: skip
        sim, start = Simulation(config, device), torch.full((envs,), 9.0, device=device)
        for _ in range(310):
            sim.step()
            first = (sim.metrics.steps == 1) & (sim.episode == 0)
            start = torch.where(first, sim.zones.clearance.amin((1, 2)), start)
        low, promised = value(sim, "min_clearance_m"), start > 0.005
        assert promised.float().mean() > 0.7
        share.append((low[promised] < 0).float().mean().item())
    assert share[0] > 0.05 and share[1] == 0, share


def test_flat_limits_agree_with_the_clearance(device):
    """Filters see several limits for each link. The tightest one is the link's clearance."""
    tight = {"name": "tight", "shape": {"type": "box", "size": [1.2, 1.2, 1.5]}, "rule": "keep_in", "position": [0.1, 0, 0.6], "margin": 0.01}
    ball = {"name": "ball", "shape": {"type": "sphere", "radius": 0.2}, "position": [0.6, -0.4, 0.5]}
    sim = Simulation(make_config(controller={"type": "helpers:ReadsZones"}, zones={"items": [{**WALL, "margin": 0.02}, tight, ball]}, robot={"start_noise": 0.3}), device)
    sim.step()
    zones = sim.observe(sim.ended)["zones"]
    planes = zones.planes
    for link in range(1, 11):
        lowest = planes.clearance[:, planes.link == link].amin(1)
        assert torch.allclose(lowest[:, :3], zones.clearance[:, link, :3], atol=1e-5), link
    assert torch.allclose(planes.direction.norm(dim=-1), torch.tensor(1.0, device=device), atol=1e-4)
    assert (planes.valid.sum(1)[:, 1] > planes.valid.sum(1)[:, 0]).all(), "inside a box, more walls can be near"
    # Around the ball, every capsule has a limit for its nearest point and one for each end, none of them too generous.
    one = planes.link == 1
    assert (planes.valid[:, one, 2].sum(1) == 3).all()
    end = planes.link_point[:, one, 2] + 0.078 * planes.direction[:, one, 2]
    really = (end - torch.tensor([0.6, -0.4, 0.5], device=device)).norm(dim=-1) - 0.2 - 0.078
    assert (planes.clearance[:, one, 2] <= really + 1e-4)[planes.valid[:, one, 2]].all()


def test_the_filter_leaves_harmless_commands_alone(device):
    far = {**WALL, "position": [5, 5, 0.2]}
    sims = [Simulation(make_config(zones={"items": [far]}, filters=f), device) for f in ([], [{"type": "cbf"}])]
    for _ in range(100):
        for sim in sims:
            sim.step()
    assert torch.allclose(sims[0].physics.q, sims[1].physics.q, atol=1e-5) and not sims[1].metrics.filtered.any()


def test_no_safe_speed_means_standing_still_and_saying_so(device):
    """Two zones that close in from below and above leave no way out."""
    squeeze = [
        {"name": "below", "shape": {"type": "half_space"}, "position": [0, 0, 1.5], "active": [[0.1, 9]]},
        {"name": "above", "shape": {"type": "half_space"}, "orientation": [1, 0, 0, 0], "active": [[0.1, 9]]},
    ]
    sim = Simulation(make_config(controller={"type": "helpers:Turns"}, filters=[{"type": "cbf"}], zones={"items": squeeze}), device)
    for _ in range(10):
        sim.step()
    assert (sim.drive.command[:, 0] == 0.5).all() and not sim.metrics.no_safe.any()
    for _ in range(20):
        sim.step()
    assert (sim.drive.command == 0).all() and (sim.metrics.no_safe == 20).all()


def test_filters_run_in_order_and_see_each_others_result(device):
    sim = Simulation(make_config(controller={"type": "helpers:Turns"}, filters=[{"type": "helpers:Halves"}] * 2), device)
    sim.step()
    assert torch.allclose(sim.drive.command[:, 0], torch.tensor(0.125, device=device)) and (sim.metrics.filtered == 1).all()


# --- monitor -----------------------------------------------------------------
def test_a_violation_of_one_physics_step_is_recorded(device):
    blink = {**EVERYWHERE, "active": [[0.1035, 0.1045]]}  # only the step at 0.104 s, which no control step sees
    sim = Simulation(make_config(run={"episode_length_s": 0.5, "episodes_per_env": 1}, zones={"items": [blink]}), device)
    for _ in range(50):
        sim.step()
    assert torch.allclose(value(sim, "violated_share"), torch.tensor(1 / 250, device=device))
    assert (value(sim, "min_clearance_m") < -1).all() and (value(sim, "protective_stops") == 0).all()


def follow_a_stop(device, until=1.0, **monitor):
    """Joint speed and monitor phase at every physics step, with a violation from 0.2 seconds on."""
    appears = {**EVERYWHERE, "active": [[0.2, until]]}
    config = make_config(
        run={"episode_length_s": 2, "episodes_per_env": 1}, controller={"type": "helpers:Turns", "rate_hz": 500}, zones={"items": [appears]},
        monitor={"mode": "stop", **monitor},
    )  # fmt: skip
    sim, speed, phase = Simulation(config, device), [], []
    for _ in range(999):
        sim.step()
        speed.append(sim.physics.target_velocity[:, 0].clone())
        phase.append(sim.monitor.phase.clone())
    return sim, torch.stack(speed)[:, 0].cpu().numpy(), torch.stack(phase)[:, 0].cpu().numpy()


def test_a_stop_brakes_after_the_reaction_time_and_resumes_when_clear(device):
    sim, target, phase = follow_a_stop(device)
    stopped = np.flatnonzero(phase == STOPPED)
    # The violation shows at the end of the step that reaches 0.2 s. Braking starts 0.1 s later.
    assert abs((stopped[0]) * sim.dt - 0.3) <= sim.dt + 1e-9
    assert np.allclose(target[: stopped[0]], 0.5), "until then the controller still moves the robot"
    braking = target[stopped[0] : stopped[0] + 20]
    assert np.allclose(np.diff(braking), -10 * sim.dt, atol=1e-4), "every joint slows down at 10 rad/s²"
    assert (target[stopped[0] + 30 : stopped[-1]] == 0).all()
    assert abs(stopped[-1] * sim.dt - 1.0) <= 2 * sim.dt, "it stands still until the zone is clear"
    assert np.allclose(target[stopped[-1] + 2 :], 0.5) and phase[-1] == FREE and (sim.monitor.stops == 1).all()


def test_reaction_time_and_deceleration_can_be_set(device):
    sim, target, phase = follow_a_stop(device, reaction_time_s=0.0, joint_deceleration=2.0)
    first = np.flatnonzero(phase == STOPPED)[0]
    assert abs(first * sim.dt - 0.2) <= sim.dt + 1e-9 and np.allclose(np.diff(target[first : first + 50]), -2 * sim.dt, atol=1e-4)


def test_it_comes_to_a_stand_even_if_the_zone_is_clear_again(device):
    """The violation lasts 0.05 s, braking takes 0.25 s."""
    _, target, phase = follow_a_stop(device, until=0.25, reaction_time_s=0.0, joint_deceleration=2.0)
    stopped = np.flatnonzero(phase == STOPPED)
    assert abs(len(stopped) * 0.002 - 0.25) <= 0.006 and target[stopped[-1]] <= 0.004 + 1e-6
    assert np.allclose(target[stopped[-1] + 1 :], 0.5), "and then it goes on"


def test_the_monitor_overrules_the_filter(device):
    """A still command after a stop, although controller and filter want to move."""
    appears = {**EVERYWHERE, "active": [[0.1, 9]]}
    sim = Simulation(make_config(controller={"type": "helpers:Turns"}, filters=[{"type": "helpers:Halves"}], monitor={"mode": "stop"}, zones={"items": [appears]}), device)
    for _ in range(60):
        sim.step()
    assert (sim.drive.command[:, 0] == 0.25).all() and (sim.physics.target_velocity == 0).all()
    assert sim.physics.qd[:, :7].abs().max() < 1e-2


def test_reset_mode_ends_the_episode(device):
    appears = {**EVERYWHERE, "active": [[0.2, 9]]}
    sim = Simulation(make_config(run={"episodes_per_env": 1}, controller={"type": "helpers:Still"}, monitor={"mode": "reset"}, zones={"items": [appears]}), device)
    for _ in range(30):
        sim.step()
    assert (sim.metrics.result[:, 0] == RESULTS.index("violation")).all()
    assert torch.allclose(value(sim, "duration_s"), torch.tensor(0.2, device=device), atol=0.011)


def test_speed_near_the_human_and_smallest_separation(device):
    human = {"type": "scripted", "motion": "reach", "speed": 0.8, "target": [0.5, 0, 0.5]}
    base = dict(run={"episodes_per_env": 1, "episode_length_s": 3}, controller={"type": "helpers:Turns"}, human=human)
    sims = [Simulation(make_config(**base, monitor={"near_distance": d}), device) for d in (0.001, 5.0)]
    for _ in range(305):
        for sim in sims:
            sim.step()
    assert value(sims[0], "min_separation_m").isfinite().all() and (value(sims[1], "speed_near_human_mps") > 0.1).all()
    never = value(sims[0], "min_separation_m") >= 0.001
    assert torch.equal(value(sims[0], "speed_near_human_mps").isnan(), never)


# --- zone behaviors ----------------------------------------------------------
def moving(**params):
    return {**WALL, "position": [0.6, 0.6, 0.3], "behavior": {"type": "back_and_forth", "params": {"travel": [0, -0.4, 0], "speed": 0.2, **params}}}


def test_a_moving_zone_is_smooth_at_every_physics_step(device):
    sim = Simulation(make_config(run={"episode_length_s": 9}, controller={"type": "helpers:Still"}, zones={"items": [moving()]}), device)
    at = []
    original = sim.physics.advance
    sim.physics.advance = lambda: (original(), at.append(sim.zones.values[:, 0, 4].clone()))
    sim.play = sim.ticks  # run without the recording, so that every step can be looked at
    for _ in range(250):
        sim.step()
    path = torch.stack(at)[:, 0].cpu().numpy()
    times = np.arange(1, len(path) + 1) * sim.dt
    expected = 0.6 - 0.2 * np.where(times < 2, times, 4 - times)
    assert np.abs(path - expected).max() < 0.2 * 0.01 + 1e-5, "it may overshoot the turning point by one control step"
    assert np.abs(np.abs(np.diff(path[:990])) - 0.2 * sim.dt).max() < 1e-5


def test_a_moving_zone_starts_again_with_each_episode(device):
    start = {**moving(), "position": [0.6, {"min": 0.6, "max": 0.8}, 0.3]}
    sim = Simulation(make_config(run={"episode_length_s": 0.5}, controller={"type": "helpers:Still"}, zones={"items": [start]}), device)
    firsts = []
    for step in range(101):
        sim.step()
        if step % 50 == 0:
            firsts.append(sim.zones.values[:, 0, 4] + 0.2 * 0.01)
    assert all(((f >= 0.6 - 1e-5) & (f <= 0.8 + 1e-5)).all() for f in firsts) and not torch.isclose(firsts[0], firsts[1]).any()


def test_the_filter_moves_the_arm_out_of_the_way_of_a_moving_zone(device):
    pushing = {**moving(travel=[0, -0.9, 0], speed=0.15), "shape": {"type": "sphere", "radius": 0.15}, "position": [0.3, 0.6, 0.5]}
    base = dict(run={"episodes_per_env": 1, "episode_length_s": 5}, robot={"start_noise": 0.1}, controller={"type": "helpers:Still"}, zones={"items": [pushing]})
    lowest = []
    for filters in ([], [{"type": "cbf"}]):
        sim = Simulation(make_config(**base, filters=filters), device)
        for _ in range(505):
            sim.step()
        lowest.append(value(sim, "min_clearance_m"))
    assert (lowest[0] < -0.05).all() and (lowest[1] > -1e-3).all(), lowest


def test_your_own_behavior_can_change_margin_and_switch_off(device):
    grows = {**WALL, "position": [0.6, 0.9, 0.2], "behavior": {"type": "helpers:Grows"}}
    sim = Simulation(make_config(run={"episode_length_s": 9}, controller={"type": "helpers:Still"}, zones={"items": [grows]}), device)
    sim.step()
    first = sim.zones.clearance[:, 9, 0].clone()
    for _ in range(50):
        sim.step()
    assert torch.allclose(first - sim.zones.clearance[:, 9, 0], torch.tensor(0.05, device=device), atol=2e-3)
    for _ in range(60):
        sim.step()
    assert (sim.zones.clearance == 1000).all()


# --- model group -------------------------------------------------------------
def test_the_model_group_describes_the_robot(device):
    human = {"type": "scripted", "motion": "reach", "speed": 0.5}
    sim = Simulation(make_config(human=human, zones={"items": [PERSON]}, controller={"type": "helpers:ReadsEverything"}, robot={"start_noise": 0.3}), device)
    sim.step()
    model, robot, forward = sim.controller.seen.model, sim.robot_view, sim.task.context.forward_kinematics
    assert model.link_jacobian.shape == (8, 12, 6, 7) and model.link_position.shape == (8, 12, 3) and model.link_orientation.shape == (8, 12, 4)
    dynamics = Dynamics(sim.physics, sim.robot)
    dynamics.run_jacobian()
    jacobian, joints = dynamics.at_origins([dynamics.ee])[:, 0], robot.joint_position.clone()
    for j in range(7):
        step = torch.zeros(7, device=device)
        step[j] = 1e-3
        change = (forward(joints + step)[0] - forward(joints - step)[0]) / 2e-3
        assert torch.allclose(change, jacobian[:, :3, j], atol=2e-3)
    assert torch.allclose(model.link_jacobian[:, -1], model.ee_jacobian)
    mass = model.mass_matrix
    assert torch.allclose(mass, mass.transpose(1, 2), atol=1e-4) and (torch.linalg.eigvalsh(mass) > 0).all()
    assert model.gravity_torque.abs().amax(1).min() > 5 and model.coriolis_torque.abs().max() < 0.1, "nothing moves, so nothing but gravity"
