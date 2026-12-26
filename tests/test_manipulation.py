"""Objects, the gripper, torque commands and the pick_and_place task."""

import math

import torch
import warp as wp
from conftest import make_config, raw_config

from hrisim.config import check
from hrisim.simulator.grasp import _decide
from hrisim.simulator.loop import Simulation
from hrisim.simulator.metrics import RESULTS
from hrisim.scenario.tasks.pick_and_place import CARRY, CLOSE, LIFT, OPEN, multiply
from hrisim.simulator.zones import NOT_VALID

PICK = {"type": "pick_and_place"}


def in_hand(sim):
    """Where the cube is, seen from the end effector."""
    hand = sim.physics.body_q[:, sim.physics.body_names.index(sim.robot.end_effector)]
    turn = torch.cat([-hand[:, 3:6], hand[:, 6:]], 1)
    offset = torch.cat([sim.objects.position[:, 0] - hand[:, :3], torch.zeros_like(hand[:, :1])], 1)
    return multiply(multiply(turn, offset), hand[:, 3:])[:, :3]


# --- torque commands ---------------------------------------------------------
def test_a_zero_torque_command_holds_the_arm_still(device):
    sim = Simulation(make_config(controller={"type": "helpers:NoTorque"}, robot={"start_noise": 0.3}), device)
    sim.step()
    first = sim.physics.q[:, :7].clone()
    for _ in range(200):
        sim.step()
    assert (sim.physics.q[:, :7] - first).abs().max() < 0.01, "gravity compensation alone keeps it in place"
    assert sim.physics.qd[:, :7].abs().max() < 0.01


def test_osc_reaches_a_pose_within_5_mm(device):
    reach = {"type": "reach", "params": {"position_tolerance": 0.005, "orientation_tolerance": 0.05, "hold_s": 0.3}}
    sim = Simulation(make_config(controller={"type": "osc"}, task=reach, run={"episodes_per_env": 2, "episode_length_s": 4}), device)
    while not sim.done():
        sim.step()
    assert (sim.metrics.result == RESULTS.index("success")).all()


def test_the_monitor_brakes_a_torque_controller(device):
    everywhere = {"name": "everywhere", "shape": {"type": "sphere", "radius": 3}, "active": [[0.3, 9]]}
    config = make_config(controller={"type": "helpers:Twists"}, monitor={"mode": "stop", "reaction_time_s": 0}, zones={"items": [everywhere]})
    sim = Simulation(config, device)
    for _ in range(30):
        sim.step()
    assert sim.physics.qd[:, 0].min() > 0.5, "the torque turns the arm until the zone appears"
    for _ in range(70):
        sim.step()
    assert sim.physics.qd[:, :7].abs().max() < 0.05 and (sim.monitor.stops == 1).all()


def test_osc_and_the_cbf_filter_do_not_go_together():
    wall = {"name": "wall", "shape": {"type": "sphere", "radius": 0.1}}
    found = check(raw_config(controller={"type": "osc"}, filters=[{"type": "cbf"}], zones={"items": [wall]}))[1]
    assert found == ["filters[0].type: accepts joint_velocity or body_velocity, but gets joint_torque"]


# --- objects and the gripper -------------------------------------------------
def test_a_cube_rests_on_the_table(device):
    sim = Simulation(make_config(task=PICK, controller={"type": "helpers:Still"}), device)
    sim.step()
    first = sim.objects.position[:, 0].clone()
    for _ in range(200):
        sim.step()
    assert (sim.objects.position[:, 0] - first).abs().max() < 1e-3 and (first[:, 2] - 0.025).abs().max() < 1e-3


def test_closing_on_nothing_is_not_holding(device):
    sim = Simulation(make_config(task=PICK, controller={"type": "helpers:Squeezes"}), device)
    for _ in range(50):
        sim.step()
    assert sim.robot_view.gripper_opening.max() < 0.05 and not sim.grasp.held.any()


def test_holding_needs_both_fingers(device):
    touch = wp.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=int, device=device)
    held = wp.zeros(4, dtype=bool, device=device)
    wp.launch(_decide, 4, inputs=[touch], outputs=[held], device=device)
    assert held.numpy().tolist() == [False, False, True, False] and not touch.numpy().any(), "and it starts afresh each time"


def test_a_gripper_value_that_is_not_a_number_fails_its_episode(device):
    sim = Simulation(make_config(task=PICK, controller={"type": "helpers:GripperBreaksInEnvironmentTwo"}, run={"episodes_per_env": 1}), device)
    sim.step()
    assert sim.metrics.result[2, 0] == RESULTS.index("failure") and (sim.metrics.result[[0, 1, 3], 0] == -1).all()


def test_a_held_cube_slips_less_than_5_mm(device):
    sim = Simulation(make_config(task=PICK, controller={"type": "helpers:CarriesAround"}, run={"episode_length_s": 10}), device)
    held_from, first, worst = None, None, torch.zeros(8, device=device)
    for step in range(800):
        sim.step()
        if held_from is None and (sim.task.step >= LIFT).all():
            held_from = step
        if held_from is not None and step == held_from + 20:  # once the fingers have settled
            first = in_hand(sim)
        if first is not None:
            worst = torch.maximum(worst, (in_hand(sim) - first).norm(dim=1))
        if held_from is not None and step > held_from + 520:
            break
    assert first is not None and sim.grasp.held.all(), "it carries the cube the whole time"
    assert worst.max() < 0.005, worst


# --- pick_and_place ----------------------------------------------------------
def test_goals_and_cubes_are_where_the_settings_say(device):
    sim = Simulation(make_config(task=PICK, run={"num_envs": 256}, controller={"type": "helpers:Still"}), device)
    sim.step()
    cube, goal = sim.objects.position[:, 0, :2], sim.task.goal()[0][:, :2]
    for points in (cube, goal):
        assert ((points[:, 0] >= 0.35 - 1e-4) & (points[:, 0] <= 0.65 + 1e-4) & (points[:, 1].abs() <= 0.3 + 1e-4)).all()
    assert (cube - goal).norm(dim=1).min() >= 0.15 - 1e-4


def test_each_target_step_ends_when_the_robot_gets_there(device):
    def follow(speed):
        sim = Simulation(make_config(task=PICK, controller={"params": {"max_speed": speed}}, run={"episodes_per_env": 1, "episode_length_s": 15}), device)
        lifted = torch.full((8,), -1, device=device)
        for k in range(1500):
            step, target, restarts = sim.task.step.clone(), sim.task.target()[0].clone(), sim.ended.clone()
            sim.step()
            moved = (sim.task.step != step) & ~sim.ended & ~restarts & (step != CLOSE)
            gap = (sim.robot_view.ee_position - target).norm(dim=1)
            assert (gap[moved] < 0.01).all(), "it moves on only where the target was reached"
            changed = (sim.task.step == LIFT) & (step == CLOSE) & ~restarts
            assert sim.grasp.held[changed].all(), "and lifts only what it holds"
            lifted = torch.where(changed, k, lifted)
            if sim.done():
                return sim, lifted
        return sim, lifted

    fast, at_fast = follow(1.5)
    slow, at_slow = follow(0.5)
    assert (at_fast > 0).all() and (at_slow > at_fast).all(), "a slower robot takes longer for the same steps"
    assert (fast.metrics.result == RESULTS.index("success")).all()
    assert (slow.metrics.result != RESULTS.index("timeout")).all(), "letting go away from the goal ends the episode too"


def test_a_dropped_cube_is_a_failure(device):
    sim = Simulation(make_config(task=PICK, controller={"type": "helpers:Drops"}, run={"episodes_per_env": 1, "episode_length_s": 15}), device)
    while not sim.done():
        sim.step()
    assert (sim.metrics.result == RESULTS.index("failure")).all()
    assert (sim.metrics.values[:, 0, sim.metrics.names.index("target_step_reached")] == CARRY).all()
    assert (sim.metrics.values[:, 0, sim.metrics.names.index("duration_s")] < 10).all()


def test_letting_go_away_from_the_goal_is_a_failure(device):
    exact = {**PICK, "params": {"tolerance": 0.0001}}  # tighter than the robot can place it
    sim = Simulation(make_config(task=exact, run={"episodes_per_env": 1, "episode_length_s": 15}), device)
    while not sim.done():
        sim.step()
    assert (sim.metrics.result == RESULTS.index("failure")).all()
    assert (sim.metrics.values[:, 0, sim.metrics.names.index("target_step_reached")] == OPEN).all()


def test_a_held_cube_is_checked_against_zones_only_while_held(device):
    ball = {"name": "ball", "shape": {"type": "sphere", "radius": 0.05}, "position": [0.0, 0.8, 0.3], "links": ["payload"]}
    sim = Simulation(make_config(task=PICK, zones={"items": [ball]}, run={"episodes_per_env": 1, "episode_length_s": 15}), device)
    held_before, seen, checked = torch.zeros(8, dtype=torch.bool, device=device), [], []
    for _ in range(1500):
        sim.step()
        valid = sim.zones.clearance[:, -1, 0] < NOT_VALID
        going = ~sim.ended & (sim.metrics.steps > 1)
        assert torch.equal(valid[going], held_before[going]), "the payload counts exactly while the cube was held"
        if valid.any():
            # The capsule around the cube lies along its x axis.
            cube, turn = sim.objects.position[valid, 0], sim.objects.orientation[valid, 0]
            axis = multiply(multiply(turn, torch.tensor([1.0, 0, 0, 0], device=device).expand_as(turn)), torch.cat([-turn[:, :3], turn[:, 3:]], 1))[:, :3]
            share = torch.linspace(-0.025, 0.025, 101, device=device)
            points = cube[:, None] + share[None, :, None] * axis[:, None]
            nearest = (torch.tensor([0.0, 0.8, 0.3], device=device) - points).norm(dim=-1).min(1).values
            checked.append((sim.zones.clearance[valid, -1, 0] - (nearest - 0.05 - 0.025 * math.sqrt(2))).abs().max().item())
        seen.append(valid.clone())
        held_before = sim.grasp.held.clone()
        if sim.done():
            break
    seen = torch.stack(seen)
    assert seen.any(0).all() and not seen[-1].any(), "checked while carried, not after it was let go"
    assert max(checked) < 1e-4


def test_the_task_adds_its_own_observations_and_metrics(device, tmp_path):
    from hrisim.runs.results import write

    sim = Simulation(make_config(task=PICK, controller={"type": "helpers:ReadsEverything"}, human={"type": "scripted", "motion": "walk_in", "speed": 1}, zones={"items": [{"name": "p", "attach_to": "human"}]}), device)
    sim.step()
    assert torch.equal(sim.controller.seen.task.target_step, sim.task.step) and sim.controller.seen.task.object_position.shape == (8, 1, 3)
    write(tmp_path, sim, {})
    assert (tmp_path / "episodes.csv").read_text().splitlines()[0].endswith(",target_step_reached")


def test_objects_never_start_in_a_zone_that_is_always_there(device):
    block = {"name": "block", "shape": {"type": "box", "size": [0.15, 0.6, 0.2]}, "position": [0.425, 0, 0]}
    sim = Simulation(make_config(task=PICK, run={"num_envs": 64}, zones={"items": [block]}, controller={"type": "helpers:Still"}), device)
    for _ in range(3):
        sim.step()
    started = ~sim.metrics.held
    assert (sim.objects.position[started, 0, 0] > 0.5 - 1e-4).all() and (sim.task.goal()[0][started, 0] > 0.5 - 1e-4).all()
    assert sim.rejected.sum() > 0 and started.sum() > 32
