"""Single contacts with the person: noted in the simulation, and shown in the live view and in recordings."""

import csv
import queue
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from conftest import make_config
from test_contact import CART, HAND, REACHING, SCENES, Scene
from test_resume import stop_after

from hrisim.config import HUMAN_LINKS
from hrisim.robot.models.cart import CART as CART_MODEL
from hrisim.runs import runner
from hrisim.runs.folders import recorded as environments
from hrisim.runs.live import Live
from hrisim.runs.viewer import SHOWN_S, Frames, Player, Recording, Viewer
from hrisim.simulator.contact import NOTED, ROOM, read
from hrisim.simulator.loop import Simulation

MEETS = {**REACHING, "target": [0.25, 0.1, 0.5], "speed": {"min": 0.8, "max": 1.6}, "body_parts": {"hand": HAND}}
STILL = {"type": "helpers:Still"}
column = {name: i for i, name in enumerate(NOTED)}


def noted(sim):
    """What the live view gets."""
    return read(sim.noted.take().cpu().numpy())


def logged(sim):
    """What the recording gets, from the one environment that is recorded."""
    [(contacts, lost)] = sim.new_contacts()
    assert lost == 0 and len(set(contacts[:, 0])) <= 1
    return contacts[:, 1:]


@pytest.mark.parametrize("scene", ["person", "cart"])
def test_point_direction_and_speed_are_right(scene, device):
    """The point lies on the surface of the body part, the arrow points straight to its axis, and the speed is what both have along it."""
    sections = {**SCENES[scene], "human": {**SCENES[scene]["human"], "start_delay_s": 0}}
    if scene == "cart":  # drives straight at somebody who stands there
        sections = dict(CART, human={"type": "scripted", "motion": "walk_in", "speed": 1, "start_delay_s": 99, "position": [1, 0.1, 0], "target": [0, 0.1, 0]})
    sim = Simulation(make_config(run={"episode_length_s": 5}, **sections), device)
    sim.record([3])
    found = 0
    for step in range(1, 1200):
        sim.step()
        for hit in logged(sim):
            body, part = sim.human.body, int(hit[column["part"]])
            get = lambda name: wp.to_torch(getattr(body, name))[3, part].cpu().numpy()
            point, toward = hit[4:7], hit[7:10]
            turn = np.array(wp.quat_to_matrix(wp.quat(*map(float, get("orientation"))))).reshape(3, 3)
            inside = turn.T @ (point + toward * sim.human.radius[3, part].item() - get("position"))  # seen from the body part, whose axis is z
            assert np.abs(inside[:2]).max() < 2e-4 and abs(inside[2]) < sim.human.length[3, part].item() / 2 + 2e-4
            bodies = wp.to_torch(sim.physics.body_q_wp)[3, :, :3].cpu().numpy()
            near = [np.linalg.norm(bodies[sim.physics.body_names.index(link.body)] - point) for link in sim.robot.links]
            assert near[int(hit[column["link"]])] < min(near) + 0.15, "the number is that of a link right there"
            person = get("linear") + np.cross(get("angular"), point - get("position"))
            robot = sim.physics.body_qd[3, sim.metrics.main, :3].cpu().numpy() if scene == "cart" else 0
            assert hit[column["speed_mps"]] == pytest.approx(max((robot - person) @ toward, 0), abs=2e-3)
            assert (hit[column["episode"]], hit[column["step"]]) == (0, step) and np.isnan(hit[11:]).all(), "no values, so no force"
            found += 1
        if found:
            break
    assert found and (scene != "cart" or hit[column["speed_mps"]] > 0.3 and HUMAN_LINKS[part].endswith("leg"))


def test_who_stands_still_before_a_fair_start_notes_nothing(device):
    scene = Scene(device)
    hand = scene.sim.robot_view.ee_position
    scene.sim.noted.watch(2)
    scene.sim.metrics.held[2] = True
    scene.put("right_hand", hand, 0.5)
    scene.look()
    assert len(noted(scene.sim)[0]) == 0
    scene.sim.metrics.held[2] = False
    scene.look()
    assert len(noted(scene.sim)[0]) >= 1


def test_contacts_without_room_are_counted(device, capsys):
    scene = Scene(device)
    scene.sim.noted.watch(2)
    scene.sim.noted.count[0] = ROOM  # full
    scene.sim.record([2])
    log = scene.sim.contact.notes.log
    wp.to_torch(scene.sim.contact.notes.log_count)[0] = len(log)
    scene.put("right_hand", scene.sim.robot_view.ee_position, 0.5)
    scene.look()
    contacts, lost = noted(scene.sim)
    assert len(contacts) == ROOM and lost >= 1 and f"{lost} contact" in capsys.readouterr().out
    [(contacts, more)] = scene.sim.new_contacts()
    assert len(contacts) == len(log) and more == lost
    assert len(scene.sim.new_contacts()[0][0]) == 0, "the next look begins again"


@pytest.fixture
def clock(monkeypatch):
    """The time that the live view sees, so that a slow computer changes nothing."""
    now = SimpleNamespace(s=100.0)
    monkeypatch.setattr("hrisim.runs.live.time", SimpleNamespace(perf_counter=lambda: now.s))
    return now


def watch(sim, env):
    """A live view of this environment that somebody watches, and the frames that it shows."""
    frames = []
    channel = SimpleNamespace(watched=True, requests=queue.Queue(), send=lambda kind, message: None, answer=lambda message: None)
    live = Live(sim, channel, SimpleNamespace(watched=False, show=frames.append))
    live.open = env
    return live, frames


def test_the_live_view_shows_each_contact_of_the_open_environment_only(clock, device):
    """Frames come every 50 ms and a contact lasts 2 ms. The recorder watches the same environment and takes nothing away."""
    config = make_config(run={"num_envs": 4, "episodes_per_env": 99, "episode_length_s": 3}, human=MEETS, controller={**STILL, "rate_hz": 500})
    sim = Simulation(config, device)
    live, frames = watch(sim, 1)
    sim.record([1])

    def go(until, most=3000):
        del frames[:]
        for _ in range(most):
            live.handle(0)
            sim.step()
            clock.s += sim.period
            live.update(0, 1)
            if until():
                return
        raise AssertionError("it never happened")

    seen = lambda: len(frames) > 0 and len(frames[-1]["contacts"]) > 0
    go(seen)
    shown, kept = frames[-1]["contacts"], logged(sim)
    assert np.array_equal(shown, kept) and shown[:, column["force_n"]].max() > 1
    go(lambda: shown[0].tolist() not in frames[-1]["contacts"].tolist() if frames else False)
    assert len(frames) == pytest.approx(20, abs=1), "visible for one second"

    live.channel.requests.put({"open": 3})
    sim.record([3])
    logged(sim)
    go(lambda: len(frames) > 0)
    assert len(frames[0]["contacts"]) == 0, "nothing of the environment that was open before"
    go(seen)
    shown, kept = frames[-1]["contacts"], logged(sim)
    assert np.array_equal(shown, kept[-len(shown) :])

    live.channel.watched = False
    go(lambda: len(logged(sim)) > 0)
    live.channel.watched = True
    go(lambda: len(frames) > 0)
    assert len(frames[0]["contacts"]) == 0, "nothing from the time in which nobody watched"


@pytest.fixture(scope="module")
def recorded(device, tmp_path_factory):
    """Episodes that end with the first contact, so it always comes after the last frame. All environments are recorded."""
    config = make_config(
        run={"num_envs": 4, "episodes_per_env": 4, "episode_length_s": 2}, human=MEETS, controller=STILL, monitor={"mode": "reset"},
        zones={"items": [{"name": "person", "attach_to": "human"}]}, output={"folder": str(tmp_path_factory.mktemp("runs"))},
    )  # fmt: skip
    return config, runner.run(config, device=device)[0]


def test_a_recording_has_every_contact_and_shows_it(recorded):
    config, folder = recorded
    assert sum(contacts_of(folder, env) for env in range(4)) >= 4


def contacts_of(folder, env):
    """Compares the recording of an environment with the results. Returns in how many episodes there was a contact."""
    recording = Recording(folder, env)
    rows = [row for row in csv.DictReader(open(folder / "episodes.csv")) if row["environment"] == str(env)]
    assert abs(len(recording) * 0.05 - sum(float(row["duration_s"]) for row in rows)) < 0.4
    touched = 0
    for row in rows:
        here = recording.contacts[recording.contacts[:, 0] == int(row["episode"])]
        assert bool(len(here)) == bool(row["contact_speed_mps"])
        if len(here):
            touched += 1
            assert here[:, column["speed_mps"]].max() == pytest.approx(float(row["contact_speed_mps"]), rel=1e-5)
            assert np.nanmax(here[:, column["force_n"]]) == pytest.approx(float(row["contact_force_n"]), rel=1e-5)
            last = np.flatnonzero(recording.episodes == int(row["episode"]))[-1]
            assert np.array_equal(recording.frame(last)["contacts"], here), "it came after the last frame, and is shown there"
            assert len(recording.frame(last - 3)["contacts"]) == 0 and len(recording.frame((last + 1) % len(recording))["contacts"]) == 0
    assert all((np.diff(recording.rows[recording.episodes == e, 0]) >= 0).all() for e in range(4)), "every frame belongs to the episode that it shows"
    return touched


def test_the_player_shows_the_contact_at_the_end_of_an_episode_long_enough(recorded):
    """Its episodes are those of the contacts, although the last frame of each is stored with the number of the next one."""
    sent, recording = {}, Recording(recorded[1], 3)
    player = Player(lambda env: recording, [3], None, SimpleNamespace(requests=None, send=sent.__setitem__))
    for episode in sent["recording"]["episodes"]:
        player.handle({"seek": episode["first"]})
        assert len(recording.frame(player.frame)["contacts"]) == 0
        player.advance(episode["duration_s"] - recording.rows[episode["first"], 0] + SHOWN_S / 2)
        assert player.frame == episode["first"] + episode["frames"] - 1
        contacts = recording.contacts[recording.contacts[:, 0] == episode["episode"]]
        assert np.array_equal(recording.frame(player.frame)["contacts"], contacts)
    assert len(recording.contacts) >= 2


def test_the_live_view_shows_a_contact_that_ends_the_episode(recorded, clock, device):
    """The simulation counts the next episode already, while the picture still shows the old one."""
    sim = Simulation(recorded[0], device)
    live, frames = watch(sim, 3)

    def step():
        sim.step()
        clock.s += 0.06  # so that there is a frame after each step
        live.update(0, 1)
        return frames[-1]["contacts"]

    assert any(len(step()) for _ in range(600)) and sim.ended[3]
    assert len(step()) == 0, "a new episode begins without any"


def test_split_and_resumed_runs_have_the_same_contacts(recorded, device, monkeypatch):
    config, whole = recorded
    with stop_after(monkeypatch, 2.0):
        folder, part = runner.run(config, device=device, processes=2)
    assert 4 <= part["episodes"]["total"] < 16
    runner.run(config, device=device, folder=folder, resume=True, processes=2)
    a, b = (np.load(path / "replay.npz") for path in (whole, folder))
    assert a["environments"].tolist() == b["environments"].tolist() == [0, 1, 2, 3] and b["contacts_lost"] == 0
    for env in range(4):
        assert np.allclose(a[f"contacts_{env}"], b[f"contacts_{env}"], atol=1e-3, rtol=1e-3, equal_nan=True), env
        assert abs(len(a[f"frames_{env}"]) - len(b[f"frames_{env}"])) <= 2, "an episode that started again can have its frames a bit earlier or later"
    assert sum(len(a[f"contacts_{env}"]) for env in range(4)) >= 4 and a["contact_columns"].tolist() == list(NOTED)


def test_an_older_recording_still_plays(recorded, tmp_path):
    with np.load(recorded[1] / "replay.npz") as data:
        kept = ("robot", "objects", "obstacles", "robot_bodies", "bodies", "people", "slots")
        np.savez(tmp_path / "replay.npz", frames=data["frames_3"], **{name: data[name] for name in kept})
    (tmp_path / "config.resolved.yaml").write_text("output: {record_env: 3}")
    assert environments(tmp_path) == [3]
    old, new = Recording(tmp_path, 3), Recording(recorded[1], 3)
    assert len(old) == len(new) and all(len(old.frame(i)["contacts"]) == 0 for i in range(len(old)))


def test_what_is_drawn(device):
    """In the middle stands a robot that moves around, so everything else is shifted."""
    sim = Simulation(make_config(**SCENES["cart"]), device)
    sim.step()
    frames = Frames(sim)
    frame = frames.unpack(frames.pack(0).cpu().numpy())
    people = frames.robot_bodies
    shown = Viewer(CART_MODEL, [], people)
    nodes = lambda: sorted(name for name in shown.viewer.server.scene._handle_from_node_name if name.startswith("/contacts/") and name.count("/") == 3)
    try:
        base, hand = frame["body_q"][0, :2], HUMAN_LINKS.index("right_hand")
        hit = lambda part, speed, force, over: [0, 1, 0, part, 2, 1, 0.5, 1, 0, 0, speed, force, over]
        shown.draw({**frame, "contacts": np.array([hit(hand, 0.3, 120, 0), hit(hand, 0.9, 300, 1), hit(9, 0.5, np.nan, np.nan)])})
        assert len(nodes()) == 3 + 3 + 2 + 2, "a ball and an arrow for each, and a frame and a text for each body part"
        texts = [mark.text for mark, *_ in shown.marks if hasattr(mark, "text")]
        assert texts == ["right hand ≈ 300 N, 0.90 m/s, over the limit", "right leg 0.50 m/s, not judged"]
        balls = [mark.position for mark, *_ in shown.marks if "ball" in mark.name]
        assert np.allclose(balls, [2 - base[0], 1 - base[1], 0.5], atol=1e-5)
        long = [np.linalg.norm(mark.points[0, 1] - mark.points[0, 0]) for mark, *_ in shown.marks if "arrow" in mark.name]
        assert np.allclose(long, [0.12, 0.3, 0.06]), "1 mm per newton, and the shortest one without a force"
        cage = next(mark for mark, *_ in shown.marks if mark.name.endswith(f"part/{hand}"))
        frame["body_q"][people + hand, :3] += 0.1
        shown.draw({**frame, "contacts": np.array([hit(hand, 0.9, 300, 1)])})
        assert len(nodes()) == 4 and not any(mark is cage for mark, *_ in shown.marks), "nothing piles up"
        cage = next(mark for mark, *_ in shown.marks if "part" in mark.name)
        assert np.allclose(cage.position[2], frame["body_q"][people + hand, 2])
        shown.draw(frame)
        assert nodes() == [] and shown.marks == []
    finally:
        shown.close()
