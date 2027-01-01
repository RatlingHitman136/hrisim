"""A person with a state, and the base for everything else that moves by itself."""

from dataclasses import replace
from types import SimpleNamespace

import newton
import numpy as np
import pytest
import torch
import warp as wp
from conftest import WALL, make_config, raw_config
from test_resume import stop_after

from hrisim.config import HUMAN_LINKS, check
from hrisim.runs import results, runner
from hrisim.runs.split import Split
from hrisim.scenario import Behavior
from hrisim.simulator.loop import Simulation
from hrisim.simulator.objects import RAMP, SHORTEST, Movement, SceneObject, Tracks

TORSO = HUMAN_LINKS.index("torso")
WALKS = [{"walk": [1, 1]}, {"wait": 0.5}, {"walk": [{"min": 1.5, "max": 2.5}, -1], "speed": {"min": 0.5, "max": 1.5}}, {"wait": {"min": 0.1, "max": 1}}, {"walk": [2, {"min": -1, "max": 0}]}]


def person(activities=WALKS, repeat=True, **settings):
    return {"type": "scripted", "speed": 1.0, "position": [2, 0, -0.75], "behavior": {"type": "sequence", "params": {"activities": activities, "repeat": repeat}}, **settings}


def start(device, human, rate=500, **sections):
    return Simulation(make_config(**{"human": human, "run": {"episode_length_s": 30}, "controller": {"type": "helpers:Still", "rate_hz": rate}, **sections}), device)


def follow(sim, seconds):
    """Position and velocity of every part in every environment, after each control step."""
    out = []
    for _ in range(round(seconds / sim.period)):
        sim.step()
        out.append([wp.to_torch(getattr(sim.human.body, name)).cpu().clone() for name in ("position", "linear", "angular")])
    return [torch.stack(v) for v in zip(*out)]


class Pauses(Behavior):
    """Goes back and forth, and stops for a while: in a turn, while speeding up, and on the way."""

    times = ((0.5, 1.0), (1.6, 2.2), (3.0, 3.1), (4.0, 5.0))

    def update(self, actor, time):
        side = torch.where(actor.number() % 2 == 0, 1.5, -1.5)
        actor.start(actor.free(), "walk", torch.stack([torch.full_like(side, 1.0), side], 1))
        paused = torch.zeros_like(time, dtype=torch.bool)
        for begin, end in self.times:
            paused |= (time >= begin) & (time < end)
        actor.pace[:, 0] = torch.where(paused, 0.0, 1.0)


def test_walks_arrive_at_the_calculated_time(device):
    """From (2, 0) straight to (2, 3), already facing it, and then a quarter turn to the left and to (0, 3)."""
    sim = start(device, person([{"walk": [2, 3]}, {"wait": 1}, {"walk": [0, 3]}], repeat=False))
    position, velocity, _ = follow(sim, 9)
    torso, speed = position[:, 0, TORSO, :2], velocity[:, 0, TORSO, :2].norm(dim=1)
    at = lambda seconds: torso[round(seconds * 500) - 1]
    first, second = 3 / 1 + 0.5, np.sqrt(0.5) + 2 / 1 + 0.5  # way / speed, half a second for speeding up and slowing down, and the turn
    assert torch.allclose(at(first), torch.tensor([2.0, 3.0]), atol=1e-4) and torch.allclose(at(first / 2), torch.tensor([2.0, 1.5]), atol=2e-3)
    assert torch.allclose(at(first + 1 + np.sqrt(0.5)), torch.tensor([2.0, 3.0]), atol=1e-4), "turning does not move them"
    assert torch.allclose(at(first + 1 + second), torch.tensor([0.0, 3.0]), atol=1e-4) and not torch.allclose(at(first + 1 + second - 0.1), at(8.9), atol=1e-3)
    assert speed.max() == pytest.approx(1.0, abs=2e-3) and speed[-500:].max() == 0
    assert sim.human.object.actor.idle().all() and (sim.human.object.actor.number() == 3).all()


def test_the_slowest_controller_meets_the_same_person(device):
    """Activities of 0.1 s, one after the other, are the hardest for it: the next one must be there in time."""
    human = person([{"walk": [{"min": 1.5, "max": 1.9}, 1]}, *[{"wait": 0.1}] * 9], sensing_rate_hz=1)
    logs = []
    for rate in (12, 500):
        sim = start(device, human, rate=rate, run={"num_envs": 4, "episode_length_s": 30}, physics={"rate_hz": 1500})
        follow(sim, 8)
        logs.append(sorted(map(tuple, sim.new_transitions()[0][0].tolist())))
    assert logs[0] == logs[1] and len(logs[0]) > 100


@pytest.mark.parametrize("human, hardest", [(person(), 25), (person(None, behavior={"type": "test_behaviors:Pauses"}), 25)], ids=["walks", "pauses"])
def test_nothing_ever_jumps(human, hardest, device):
    """No part moves further in a step than its speed says, and no speed changes faster than `hardest`, in m/s²."""
    position, velocity, angular = follow(start(device, human), 8)
    assert torch.allclose(position[1:] - position[:-1], velocity[1:] * 0.002, atol=2e-6)
    assert (velocity[1:] - velocity[:-1]).norm(dim=-1).max() / 0.002 < hardest and angular.norm(dim=-1).max() < 10
    assert velocity[0].norm(dim=-1).max() < 0.05, "an episode starts from standing"


def test_a_pause_only_delays(device):
    """The clock loses the pause, and what it takes to slow down and speed up again. The way stays the same."""
    paused = follow(start(device, person(None, behavior={"type": "test_behaviors:Pauses"})), 9)[0][:, 0]
    still = (paused[1:] - paused[:-1]).abs().amax((1, 2)) == 0
    assert still[round(4.0 * 500) + round(RAMP * 500) + 2 : 5 * 500 - 2].all(), "nothing moves, in the middle of a walk"
    Free = type("Free", (Pauses,), {"times": ()})
    sim = start(device, person(None, behavior={"type": "test_behaviors:Pauses"}))
    sim.human.behavior = Free(Free.Params())
    free = follow(sim, 9)[0][:, 0]
    lost = sum(end - begin for begin, end in Pauses.times if end - begin > RAMP)  # slowing down loses as much as speeding up again
    short = 0.1 * 0.1 / RAMP  # a pause of 0.1 s does not even get to standing still
    gap = (free[round((8 - lost - short) * 500)] - paused[8 * 500]).abs().max()
    assert gap < 0.01, gap


def test_every_controller_meets_the_same_person(device):
    """At 50 and at 500 decisions per second, and with a robot that moves or not. With very short waits and a walk to where they already are."""
    human = person([*WALKS, {"wait": 0.1}, {"walk": [2, {"min": -1e-4, "max": 0}]}, {"walk": [2, 0]}, {"wait": 0.1}, {"wait": 0.1}])
    slow = follow(start(device, human, rate=50, run={"episode_length_s": 30, "num_envs": 4}), 20)
    sims = start(device, human, run={"episode_length_s": 30, "num_envs": 4}, controller={"type": "helpers:Turns", "rate_hz": 500})
    fast = follow(sims, 20)
    for a, b in zip(slow, fast):
        assert torch.equal(a, b[9::10])
    assert (sims.human.object.actor.number() > 10).all()
    other = follow(start(device, human, run={"episode_length_s": 30, "num_envs": 4, "seed": 2}), 5)
    assert not torch.allclose(other[0][-1], fast[0][2499], atol=1e-2)


def test_an_episode_starts_afresh(device):
    """Also if the last one ended in the middle of a walk, and in the same way whatever came before."""
    sim = start(device, person(), rate=100, run={"episode_length_s": 1.3, "num_envs": 3, "episodes_per_env": 3})
    for _ in range(131):
        sim.step()
    assert (sim.episode == 1).all()
    at = wp.to_torch(sim.human.body.position)[:, TORSO]
    assert torch.allclose(at[:, :2], torch.tensor([[2.0, 0.0]] * 3, device=at.device), atol=1e-3) and (sim.human.object.all["number"] == 1).all()
    assert wp.to_torch(sim.human.body.linear).norm(dim=-1).max() < 0.05


def test_waiting_first_is_standing_and_looking_ahead(device):
    """Also where a list only waits. Then they look at the robot."""
    for activities, facing in (([{"wait": 1}, {"walk": [2, 2]}], [0, 1, 0]), ([{"wait": 1}], [-1, 0, 0])):
        sim = start(device, person(activities, repeat=False))
        position, velocity, _ = follow(sim, 0.9)
        assert (velocity == 0).all() and torch.allclose(position[-1, 0, TORSO, :2], torch.tensor([2.0, 0.0]), atol=1e-6)
        hand, shoulder = (position[-1, 0, HUMAN_LINKS.index(part)] for part in ("left_hand", "left_upper_arm"))
        assert (hand - shoulder) @ torch.tensor(facing, dtype=torch.float32) > 0.1, "the hands hang in front"


def read(folder):
    with np.load(folder / "human.npz") as data:
        return dict(data)


def test_the_log_matches_the_motion_and_survives_a_break(tmp_path, device, monkeypatch):
    sections = dict(human=person(), run={"num_envs": 6, "episodes_per_env": 2, "episode_length_s": 4}, controller={"type": "helpers:Still"}, output={"folder": str(tmp_path)})
    config = make_config(**sections)
    whole, _ = runner.run(config, device=device)
    log = read(whole)
    assert log["lost"] == 0 and set(log["activity"]) == {"walk", "wait"} and sorted(set(zip(log["environment"], log["episode"]))) == [(e, k) for e in range(6) for k in range(2)]

    # Each walk starts where the one before ended, and takes as long as the log says.
    sim = start(device, person(), run={"num_envs": 6, "episodes_per_env": 2, "episode_length_s": 4})
    position = follow(sim, 3.9)[0]
    walks = 0
    for env in range(6):
        mine = (log["environment"] == env) & (log["episode"] == 0)
        assert log["number"][mine].tolist() == list(range(mine.sum())) and log["step"][mine][0] == 0
        for target, activity, step in zip(log["target"][mine], log["activity"][mine], log["step"][mine][1:]):
            if activity == "walk" and step < 1900:
                assert np.allclose(position[step, env, TORSO, :2], target[:2], atol=1e-3)
                walks += 1
    assert walks >= 6

    with stop_after(monkeypatch, 5):
        folder, _ = runner.run(config, device=device)
    assert set(read(folder)["episode"]) == {0}, "only finished episodes"
    runner.run(config, device=device, folder=folder, resume=True)
    parts, _ = runner.run(config, device="cpu", processes=2)
    for other in (read(folder), read(parts)):
        for name in ("environment", "episode", "step", "number", "activity"):
            assert np.array_equal(log[name], other[name]), name
        assert np.allclose(log["target"], other["target"]) and np.allclose(log["amount"], other["amount"])


def test_split_runs_have_the_same_person(device):
    config = make_config(human=person(), run={"num_envs": 4}, zones={"items": [{"name": "person", "attach_to": "human", "margin": 0.1}]})
    whole, split = Simulation(config, "cpu"), Split(config, 2)
    try:
        for _ in range(150):
            whole.step()
            split.step()
        people = slice(len(whole.physics.body_names), len(whole.physics.body_names) + len(HUMAN_LINKS))
        assert torch.allclose(whole.physics.body_q[:, people], split.physics.body_q[:, people], atol=1e-6)
    finally:
        split.close()


def test_a_full_log_says_so(device):
    sim = start(device, person(None, behavior={"type": "test_behaviors:Nervous"}), run={"num_envs": 2, "episode_length_s": 30})
    for _ in range(120):
        sim.step()
    whole, real, lost = sim.new_transitions()[0]
    assert len(whole) == len(real) == 200 and lost == 2 * 121 - 200
    assert sim.new_transitions()[0][2] == 0


def test_a_run_never_loses_entries(tmp_path, device):
    """Even with a change in every control step. The parts of a split run are asked as often as a single one."""
    config = make_config(human=person(None, behavior={"type": "test_behaviors:Nervous"}), run={"num_envs": 2, "episodes_per_env": 1, "episode_length_s": 0.6}, controller={"type": "helpers:Still", "rate_hz": 500}, output={"folder": str(tmp_path)})
    for processes in (1, 2):
        log = read(runner.run(config, device="cpu", processes=processes)[0])
        assert log["lost"] == 0 and np.bincount(log["environment"]).tolist() == [301, 301], "one wait, and 300 changes"


def test_starts_that_are_drawn_again_leave_nothing_in_the_log(device):
    human = person([{"walk": [{"min": 1, "max": 2}, 1]}], repeat=False, position=[{"min": 0.2, "max": 1.6}, 0, -0.75])
    sim = start(device, human, rate=100, run={"num_envs": 16, "episode_length_s": 30}, zones={"items": [{"name": "person", "attach_to": "human", "margin": 0.1}]})
    draws = 0
    while (sim.metrics.totals["tick"] < 2000).any():
        sim.step()
        draws = max(draws, sim.draw.max().item())
    whole, real, _ = sim.new_transitions()[0]
    assert draws > 1 and sorted(whole[:, 0].tolist()) == list(range(16)), "one walk each"
    place = wp.to_torch(sim.human.body.position)[:, TORSO, :2].cpu()
    assert torch.allclose(place[whole[:, 0].long()], real[:, :2], atol=1e-3), "the walk of the draw that counts"


class Nervous(Behavior):
    def update(self, actor, time):
        actor.wait(actor.free(), 100)
        actor.pace[:, 0] = 0.5 + 0.1 * (time * 500 % 2 > 0.5)


class Lost(Behavior):
    """Something is not a number in environment 1."""

    class Params(Behavior.Params):
        what: str

    def update(self, actor, time):
        value = lambda name: torch.where((torch.arange(len(time), device=time.device) == 1) & (self.params.what == name), torch.nan, 1.0)
        if self.params.what == "seconds":
            return actor.wait(actor.free(), value("seconds"))
        actor.start(actor.free(), "walk", torch.stack([value("target"), value("nothing")], 1), value("speed"))
        actor.pace[:, 0] = value("pace")


@pytest.mark.parametrize("what", ["target", "speed", "seconds", "pace"])
def test_what_is_not_a_number_is_reported(what, tmp_path, device):
    """The person stays where they are, which must not look like a robot that kept its distance."""
    sim = start(device, person(None, behavior={"type": "test_behaviors:Lost", "params": {"what": what}}), rate=100, run={"num_envs": 3, "episodes_per_env": 2, "episode_length_s": 1})
    while not sim.done():
        sim.step()
        assert wp.to_torch(sim.human.body.position).isfinite().all()
    (warning,) = results.write(tmp_path, sim, {})["warnings"]
    log = read(tmp_path)
    assert f"gave {2 if what == 'pace' else 20} orders" in warning and set(log["environment"][~np.isfinite(log["amount"] + log["target"].sum(1))]) == {1}, "one every 0.1 s, for two seconds. A pace is noted once per episode"


def test_what_cannot_work_is_refused():
    problems = lambda human, **sections: " ".join(check(raw_config(human=human, **sections))[1])
    assert not problems(person())
    assert "needs either motion or behavior" in problems(person(motion="reach")) and "needs either motion or behavior" in problems({"type": "scripted", "speed": 1})
    assert "only for motion" in problems(person(start_delay_s=1)) and "only for motion" in problems(person(target=[1, 0, 0]))
    assert "needs either walk or wait" in problems(person([{"walk": [1, 1], "wait": 1}])) and "speed is only for walk" in problems(person([{"wait": 1, "speed": 1}]))
    assert "at least 0.1" in problems(person([{"wait": 0}])) and "activities" in problems(person([]))
    assert "at least 12" in problems(person(sensing_rate_hz=5), controller={"type": "joint_pd", "rate_hz": 10})
    assert "unknown person behavior" in problems(person(None, behavior={"type": "dance"}))
    config = make_config(human=person())
    again, found = check(config.resolved())
    assert not found and again.resolved() == config.resolved(), "a split or resumed run reads the full config again"


# A second object, which has nothing to do with a person: a box that slides along x, with a round arm on a track of its own.


@wp.kernel
def _slide(t: Tracks, track: int, kind: int, part: int, pose: wp.array2d(dtype=wp.transform)):
    env = wp.tid()
    start, target, speed = t.start[env, track], t.target[env, track], t.amount[env, track]
    if t.began[env, track] == 1:
        t.end[env, track] = wp.vec4(target[0], target[1], target[2], 0.0)
        t.until[env, track] = wp.abs(target[0] - start[0]) / speed
    at = start[0] + wp.sign(target[0] - start[0]) * wp.min(speed * t.clock[env, track], wp.abs(target[0] - start[0]))
    if part == 0:
        pose[env, 0] = wp.transform(wp.vec3(at, 0.0, 0.11), wp.quat_identity())
    else:  # goes around the box, wherever that is
        pose[env, 1] = pose[env, 0] * wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), at))


class Slide(Movement):
    def __init__(self, name, part):
        self.name, self.part = name, part

    def place(self, tracks, track, kind, pose):
        wp.launch(_slide, pose.shape[0], inputs=[tracks, track, kind, self.part, pose], device=pose.device)


class Pushes(Behavior):
    def update(self, actor, time):
        once = lambda track: actor.free(track) & (actor.number(track) == 0)
        actor.start(once(0), "slide", torch.tensor([[1.0, 0, 0]], device=time.device).expand(len(time), 3), 0.5)
        actor.start(once(1), "turn", torch.tensor([[6.0, 0, 0]], device=time.device).expand(len(time), 3), 3.0)


def test_another_object_works_on_the_same_base_and_pushes_a_free_box(device):
    """With its own movements, two tracks and its own behavior. Nothing in `src` knows about it."""
    dt, n = 0.002, 2
    zeros = torch.zeros(n, dtype=torch.int32, device=device)
    cart = SceneObject([True, True], [[Slide("slide", 0)], [Slide("turn", 1)]], n, dt, device, SimpleNamespace(seed=1, first=0, episode=wp.from_torch(zeros), draw=wp.from_torch(zeros)))
    env, scene = newton.ModelBuilder(), newton.ModelBuilder()
    firm = replace(env.default_shape_cfg, kd=1 / dt, ke=1 / (4 * dt * dt))
    env.default_shape_cfg = scene.default_shape_cfg = firm
    newton.solvers.SolverMuJoCo.register_custom_attributes(env)
    env.add_shape_box(env.add_body(is_kinematic=True), hx=0.1, hy=0.1, hz=0.1)
    env.add_shape_capsule(env.add_body(is_kinematic=True), radius=0.02, half_height=0.05)
    env.add_shape_box(env.add_body(xform=wp.transform(wp.vec3(0.5, 0, 0.05), wp.quat_identity())), hx=0.05, hy=0.05, hz=0.05)
    scene.replicate(env, n)
    scene.add_ground_plane()
    model = scene.finalize(device=device)
    solver, now, after = newton.solvers.SolverMuJoCo(model), model.state(), model.state()

    behavior, tick = Pushes(Pushes.Params()), torch.zeros(n, dtype=torch.int32, device=device)
    nobody, places = wp.zeros(n, dtype=bool, device=device), torch.zeros(n, 2, 4, device=device)
    for step in range(900):
        if step % 5 == 0:
            cart.decide(behavior, tick == 0, places, tick * dt)
            cart.place(wp.from_torch(tick))
        cart.advance(wp.from_torch(tick), nobody)
        q, qd = (wp.to_torch(a).view(n, -1) for a in (now.joint_q, now.joint_qd))
        for part in range(2):
            for values, width, fields in ((q, 7, ("position", "orientation")), (qd, 6, ("linear", "angular"))):
                values[:, width * part : width * (part + 1)] = torch.cat([wp.to_torch(getattr(cart.body, name))[:, part] for name in fields], 1)
        solver.step(now, after, model.control(), None, dt)
        now, after = after, now
        tick += 1
    place, free = wp.to_torch(cart.body.position), wp.to_torch(now.joint_q).view(n, -1)[:, 14:17]
    assert torch.allclose(place[:, 0, 0], torch.full((n,), 0.9, device=place.device), atol=2e-3), "0.5 m/s for 1.8 s"
    assert ((free[:, 0] - place[:, 0, 0] - 0.15).abs() < 0.01).all() and (free[:, 1].abs() < 0.01).all(), "the free box is right in front of it"
    assert torch.allclose(place[:, 1], place[:, 0] + torch.tensor([0, 0, 0.2], device=place.device), atol=1e-5), "the second part stays on the first"
    assert torch.allclose(wp.to_torch(cart.body.angular)[:, 1, 2], torch.full((n,), 3.0, device=place.device), atol=0.01), "and turns by itself"
    whole, _, _ = cart.transitions()
    assert sorted(whole[:, 3].tolist()) == [0, 0, 1, 1] and SHORTEST == 0.1
