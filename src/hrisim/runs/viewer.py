"""Newton's browser viewer, showing one environment.

The viewer gets its own copy of that environment on the CPU and draws it in its own thread. Nothing done in it can
reach the simulation, and the simulation never waits for it. The same frames are recorded for replay.
"""

import contextlib
import csv
import json
import queue
import threading
import time
from dataclasses import asdict
from types import SimpleNamespace

import newton
import numpy as np
import torch
import trimesh
import warp as wp
import yaml

from hrisim.config import HUMAN_LINKS
from hrisim.runs.folders import free_port, replacing
from hrisim.simulator.contact import NOTED, RECORDED, read
from hrisim.simulator.physics import build_scene
from hrisim.simulator.zones import BOX, CAPSULE, FREE, HALF_SPACE, KEEP_IN, SPHERE

UPDATES_PER_SECOND = 20
RECORD_EVERY_S = 0.05  # 20 frames per simulated second
SPEEDS = (0.25, 0.5, 1, 2, 4)  # of a replay, times normal
COLUMNS = 16  # numbers per zone slot in a frame
COLORS = {"free": (0.95, 0.6, 0.2), "violated": (0.85, 0.1, 0.1), "inside": (0.3, 0.5, 0.9), "human": (0.55, 0.65, 0.75)}
HITS = {1.0: ((0.8, 0.0, 0.5), "over the limit"), 0.0: ((0.1, 0.45, 0.9), "below the limit")}  # by `over_limit` of a contact
UNJUDGED = ((0.25, 0.25, 0.25), "not judged")
SHOWN_S = 1.0  # how long a contact stays visible


class Frames:
    """Packs what the viewer needs about one environment into a single row of numbers, so it costs one copy."""

    def __init__(self, simulation):
        sim = self.sim = simulation
        zones = sim.zones
        self.robot_bodies, self.slots = len(sim.physics.body_names), zones.shape[2]
        self.people = sim.human.radius.shape[1] if sim.human else 0
        self.bodies = sim.physics.body_q.shape[1]
        self.size = 2 + 7 * self.bodies + 2 * self.people + self.slots * COLUMNS

    def pack(self, env):
        """A GPU tensor. Zone columns: kind, rule, follows, on, clearance, size (3), position (3), margin, orientation (4)."""
        sim, zones, env = self.sim, self.sim.zones, int(env)
        time = torch.cat([sim.metrics.totals["tick"][env : env + 1] * sim.dt, sim.episode[env : env + 1]]).float()
        people = [sim.human.radius[env], sim.human.length[env]] if sim.human else []
        rules = [wp.to_torch(a).float() for a in (zones.set.kind, zones.set.rule, zones.set.follows)]
        slots = torch.cat([
            *(r[:, None] for r in rules), wp.to_torch(zones.set.on)[env].float()[:, None], zones.clearance[env].amin(0)[:, None],
            zones.values[env], wp.to_torch(zones.set.turn)[env],
        ], dim=1)  # fmt: skip
        return torch.cat([time, sim.physics.body_q[env].flatten(), *people, slots.flatten()])

    def unpack(self, row):
        """A dictionary of NumPy arrays."""
        b, p = 2 + 7 * self.bodies, self.people
        slots = row[b + 2 * p :].reshape(self.slots, COLUMNS)
        return {
            "time": float(row[0]), "episode": int(row[1]), "body_q": row[2:b].reshape(self.bodies, 7), "radius": row[b : b + p], "length": row[b + p : b + 2 * p],
            "kind": slots[:, 0].astype(int), "rule": slots[:, 1].astype(int), "follows": slots[:, 2].astype(int), "on": slots[:, 3] > 0.5,
            "clearance": slots[:, 4], "size": slots[:, 5:8], "position": slots[:, 8:11], "margin": slots[:, 11], "orientation": slots[:, 12:16],
        }  # fmt: skip


class Viewer:
    """Draws frames of one environment. Give it frames with `show`; it draws the newest one about 20 times per second."""

    def __init__(self, robot, objects, robot_bodies, port=None, obstacles=()):
        """robot: its description. obstacles: from the config. robot_bodies: how many bodies of a frame belong to it. The human's follow, then the objects."""
        # The human is drawn as plain capsules, so the copy needs only the robot and the objects. It never moves by
        # itself, so the physics rate does not matter.
        self.model, _ = build_scene(robot, 1, 0.002, "cpu", None, objects, obstacles=obstacles)
        self.state = self.model.state()
        self.robot_bodies = robot_bodies
        self.port = port or free_port()
        self.viewer = newton.viewer.ViewerViser(host="127.0.0.1", port=self.port, verbose=False)
        self.viewer.picking_enabled = False  # pulling on bodies with the mouse would change nothing, which would confuse
        self.viewer.set_model(self.model)
        self.moves = not robot.fixed_base  # then it is always drawn in the middle, see `draw`
        if self.moves:  # set_camera cannot say what the mouse turns the view around
            height, away = (robot.start_height, 0.75) if robot.rotors else (0.3, 1.0)  # closer to a drone, because it is small
            at = np.array([0, 0, height])
            self.viewer._set_camera_request(at + away * np.array([2.0, -2.2, 1.6]), at, np.array([0.0, 0, 1]))  # from where, at what, up
        else:
            self.viewer.set_camera(wp.vec3(1.9, -1.7, 1.3), pitch=-22.0, yaw=135.0)
        self.viewer.server.gui.configure_theme(show_logo=False, show_share_button=False)
        self.viewer.server.gui.main_panel.minimize()  # its buttons are for Newton's own examples, and it hides half of a small view
        self.frame, self.drawn, self.closed = None, None, False
        self.hits, self.marks = b"", []  # which contacts are drawn now, and with what
        threading.Thread(target=self._draw, daemon=True, name="viewer").start()

    def close(self):
        self.closed = True
        self.viewer.close()

    @property
    def watched(self):
        return bool(self.viewer.server.get_clients())

    def show(self, frame):
        self.frame = frame

    def _draw(self):
        while not self.closed:
            time.sleep(1 / UPDATES_PER_SECOND)
            frame = self.frame
            if frame is None or frame is self.drawn or self.closed or not self.watched:
                continue
            self.drawn = frame
            try:
                self.draw(frame)
            except Exception as error:  # a drawing problem must never end the run
                print(f"The viewer could not draw: {error}", flush=True)

    def draw(self, frame):
        """Draws only what the frame says and remembers nothing, so that a recording can jump to any moment."""
        q, r, people = frame["body_q"], self.robot_bodies, len(frame["radius"])
        self.state.body_q.assign(np.concatenate([q[:r], q[r + people :]]).astype(np.float32))
        # A robot that moves around stays in the middle, and everything else is shifted instead. Moving the camera would
        # undo most of what somebody does with the mouse at that moment.
        shift = np.zeros(7, dtype=np.float32)
        if self.moves:
            shift[:2] = -q[0][:2]
            self.viewer.set_layer_transform(self.viewer.layer.layer_id, shift[:3].tolist())
        self.viewer.begin_frame(frame["time"])
        self.viewer.log_state(self.state)
        one = lambda pose: wp.array([pose + shift], dtype=wp.transform, device="cpu")
        paint = lambda rgb: wp.array([rgb], dtype=wp.vec3, device="cpu")
        see_through = lambda value: wp.array([value], dtype=float, device="cpu")
        hits = frame.get("contacts", np.zeros((0, len(NOTED))))
        for i in range(people):
            pose = q[r + i]
            self.viewer.log_shapes(f"/human/{i}", newton.GeoType.CAPSULE, (float(frame["radius"][i]), float(frame["length"][i]) / 2),
                                   one(pose), paint(COLORS["human"]), hidden=i in hits[:, 3])  # fmt: skip
        for slot in range(len(frame["kind"])):
            kind, size, margin = frame["kind"][slot], frame["size"][slot], float(frame["margin"][slot])
            hidden = kind in (FREE, HALF_SPACE) or not frame["on"][slot]  # a floor would hide everything else
            pose = np.concatenate([frame["position"][slot], frame["orientation"][slot]])
            link = frame["follows"][slot]
            if link >= 0:
                pose = np.array(wp.transform(*np.split(q[r + link], [3])) * wp.transform(*np.split(pose, [3])), dtype=np.float32)
            inside = frame["rule"][slot] == KEEP_IN
            color = COLORS["inside"] if inside else COLORS["violated"] if frame["clearance"][slot] < 0 else COLORS["free"]
            shape, scale = {
                SPHERE: (newton.GeoType.SPHERE, (size[0] + margin,)),
                CAPSULE: (newton.GeoType.CAPSULE, (size[0] + margin, size[1] / 2)),
                BOX: (newton.GeoType.BOX, tuple(size / 2 + margin)),
            }.get(kind, (newton.GeoType.SPHERE, (0.01,)))
            self.viewer.log_shapes(f"/zone/{slot}", shape, scale, one(pose), paint(color), opacities=see_through(0.08 if inside else 0.35),
                                   hidden=bool(hidden))  # fmt: skip
        self.mark(hits, frame["radius"], frame["length"])
        for mark, part, place in self.marks:
            mark.position = place + shift[:3] if part is None else (q[r + part] + shift)[:3]
            if part is not None:
                mark.wxyz = q[r + part][[6, 3, 4, 5]]
        self.viewer.end_frame()

    def mark(self, hits, radius, length):
        """A ball and an arrow for every contact, a wire frame in place of each body part that was hit, and a text for the hardest contact of each.

        Made with viser, the library below Newton's viewer, whose own arrows have no head in the browser. The body part is no see-through shape,
        because those hide each other, and it would vanish inside a zone. `marks` holds these things, and either the body part they follow or their place.
        """
        if hits.tobytes() == self.hits:
            return
        for mark, *_ in self.marks:
            mark.remove()
        scene, self.hits, self.marks = self.viewer.server.scene, hits.tobytes(), []
        # 1 mm per newton, between 6 and 30 cm. Without a force all have the shortest length.
        arrows = hits[:, 7:10] * np.clip(np.nan_to_num(hits[:, 11:12]) / 1000, 0.06, 0.3)
        for i, (hit, arrow) in enumerate(zip(hits, arrows)):
            color = judge(hit[None])[0]
            self.marks.append((scene.add_icosphere(f"/contacts/ball/{i}", 0.015, color), None, hit[4:7]))
            self.marks.append((scene.add_arrows(f"/contacts/arrow/{i}", np.array([[np.zeros(3), arrow]], dtype=np.float32), color, shaft_radius=0.007, head_radius=0.018, head_length=0.04), None, hit[4:7]))
        for row, part in enumerate(np.unique(hits[:, 3]).astype(int)):
            here = hits[hits[:, 3] == part]
            (color, words), hardest = judge(here), here[np.lexsort((here[:, 10], np.nan_to_num(here[:, 11])))[-1]]
            shape = trimesh.creation.capsule(length[part], radius[part], count=(8, 8))
            self.marks.append((scene.add_mesh_simple(f"/contacts/part/{part}", shape.vertices, shape.faces, color=color, wireframe=True), part, None))
            strength = f"{hardest[10]:.2f} m/s" if np.isnan(hardest[11]) else f"≈ {hardest[11]:.0f} N, {hardest[10]:.2f} m/s"
            text = f"{HUMAN_LINKS[part].replace('_', ' ')} {strength}, {words}"
            above = np.array([0, 0, 0.08 + 0.06 * row])  # so that the texts of neighbors don't cover each other
            self.marks.append((scene.add_label(f"/contacts/text/{part}", text, anchor="bottom-left"), None, hardest[4:7] + above))


def judge(hits):
    """Color and words for contacts. The worst one counts, and one that was not judged is worse than one below the limit."""
    over = hits[:, 12]
    return HITS[1.0] if (over == 1).any() else UNJUDGED if np.isnan(over).any() else HITS[0.0]


class Recorder:
    """Keeps frames of one environment for replay. They stay on the GPU until `keep` is called, so recording never waits."""

    def __init__(self, simulation, env):
        self.frames, self.env, self.waiting, self.kept = Frames(simulation), env, [], []
        self.noted, self.hits, self.contacts, self.lost = simulation.noted, [], [np.zeros((0, len(NOTED)), dtype=np.float32)], 0
        if self.noted:
            self.noted.watch(RECORDED, env)
        self.every = max(1, round(RECORD_EVERY_S / simulation.period))

    def load(self, path):
        """Go on from an earlier recording of the same run. The episode that was not finished starts again."""
        with np.load(path) as data:
            rows, contacts = data["frames"], data["contacts"] if "contacts" in data else self.contacts[0]
            self.lost = int(data["contacts_lost"]) if "contacts" in data else 0
        episode = int(self.frames.sim.episode[self.env])
        self.kept, self.contacts = [rows[rows[:, 1] < episode]], [contacts[contacts[:, 0] < episode]]

    def record(self, step):
        if step % self.every == 0 and self.env is not None:
            self.waiting.append(self.frames.pack(self.env))
            if self.noted:
                self.hits.append(self.noted.take(RECORDED))

    def keep(self):
        """Move the frames to the CPU. Call it when the simulation waits anyway."""
        sim = self.frames.sim
        if self.waiting:
            self.kept.append(torch.stack(self.waiting).cpu().numpy())
            self.waiting = []
        if self.noted and self.env is not None:
            self.hits.append(self.noted.take(RECORDED))
            for taken in torch.stack(self.hits).cpu().numpy():
                contacts, lost = read(taken, "recorded")
                self.contacts.append(contacts)
                self.lost += lost
            self.hits = []
        if self.env is not None and int(sim.episode[self.env]) >= sim.metrics.kept[1].shape[1]:
            self.env = None  # its episodes that can count are over
            if self.noted:
                self.noted.watch(RECORDED, -1)

    def save(self, path):
        self.keep()
        rows = np.concatenate(self.kept) if self.kept else np.zeros((0, self.frames.size), dtype=np.float32)
        rows = rows[rows[:, 1] < self.frames.sim.metrics.rounds]  # only its counted episodes
        contacts = np.concatenate(self.contacts)
        contacts = contacts[contacts[:, 0] < self.frames.sim.metrics.rounds]
        layout = dict(contacts=contacts, contact_columns=NOTED, contacts_lost=self.lost, step_s=self.frames.sim.dt)
        layout |= dict(robot_bodies=self.frames.robot_bodies, bodies=self.frames.bodies, people=self.frames.people, slots=self.frames.slots)
        # With the robot's name and the objects in it, playing it back needs neither the config nor your own classes.
        config = self.frames.sim.config
        objects = json.dumps([asdict(o) for o in config.task_class.objects(config.task_params)])
        obstacles = json.dumps([o.model_dump(mode="json") for o in config.obstacles])
        with replacing(path, "wb") as file:
            np.savez_compressed(file, frames=rows, robot=config.robot.type, objects=objects, obstacles=obstacles, **layout)


class Recording:
    """The recorded environment of a finished run, frame by frame."""

    def __init__(self, folder):
        from hrisim.config import Obstacle, find_class
        from hrisim.scenario.tasks import Object

        data = np.load(folder / "replay.npz")
        self.rows, self.layout = data["frames"], Frames.__new__(Frames)
        self.layout.bodies, self.layout.people, self.layout.slots = int(data["bodies"]), int(data["people"]), int(data["slots"])
        objects = [Object(**o) for o in json.loads(str(data["objects"]))]
        obstacles = [Obstacle(**o) for o in json.loads(str(data["obstacles"]))] if "obstacles" in data else []  # older recordings have none
        self.contacts = data["contacts"] if "contacts" in data else np.zeros((0, len(NOTED)))  # also missing in older ones
        self.contact_times = self.contacts[:, 1] * float(data["step_s"]) if "contacts" in data else np.zeros(0)
        # A frame from the very last step of an episode has the number of the next one already, but still the old time.
        time, self.episodes = self.rows[:, 0], self.rows[:, 1].astype(int)
        self.episodes[:-1] -= (self.episodes[1:] == self.episodes[:-1]) & (time[1:] < time[:-1])
        self.scene = dict(robot=find_class("robot", str(data["robot"])), objects=objects, robot_bodies=int(data["robot_bodies"]), obstacles=obstacles)

    def __len__(self):
        return len(self.rows)

    def frame(self, i):
        """Everything to draw at this moment, whatever was shown before."""
        frame = self.layout.unpack(self.rows[i])
        frame["episode"] = episode = int(self.episodes[i])
        last = i + 1 == len(self) or self.episodes[i + 1] != episode  # it also shows what came after it
        ago = frame["time"] - self.contact_times
        frame["contacts"] = self.contacts[(self.contacts[:, 0] == episode) & (ago < SHOWN_S) & ((ago > -1e-4) | last)]
        return frame


class Player:
    """Plays a recording over and over, stops, and jumps to any moment. A moment is the number of its frame, because several can have the time 0."""

    def __init__(self, recording, viewer, channel=None, results=None):
        """channel: where requests come from and the position goes to, if anybody can control it. results: how each episode ended."""
        self.recording, self.viewer, self.channel = recording, viewer, channel
        self.requests = channel.requests if channel else queue.Queue()
        times, episodes = recording.rows[:, 0].astype(float), recording.episodes
        new = np.append(True, np.diff(episodes) != 0)[: len(recording)]
        gaps = np.full(len(recording), SHOWN_S)  # until the next frame. The last one of an episode stays longer, so that a contact in it can be read
        gaps[:-1] = np.where(new[1:], SHOWN_S, np.diff(times).clip(min=0))
        self.starts = np.append(0, np.cumsum(gaps))  # when each frame begins, if all episodes are played in a row
        self.frame, self.clock, self.playing, self.speed, self.sought = 0, 0.0, True, 1, None
        if channel:
            firsts = np.flatnonzero(new).tolist()
            channel.send("recording", {"frames": len(recording), "speeds": SPEEDS, "episodes": [
                {"episode": int(episodes[a]), "first": a, "frames": b - a, "duration_s": round(times[b - 1], 3), "result": (results or {}).get(int(episodes[a]))}
                for a, b in zip(firsts, [*firsts[1:], len(recording)])
            ]})  # fmt: skip

    def run(self):
        last = time.perf_counter()
        while len(self.recording):
            self.viewer.show(self.recording.frame(self.frame))
            if self.channel:
                when = round(float(self.recording.rows[self.frame, 0]), 3)
                self.channel.send("player", {"frame": self.frame, "time_s": when, "playing": self.playing, "speed": self.speed, "sought": self.sought})
            requests = []
            try:  # until the next frame, or for as long as it takes if nothing is playing
                requests.append(self.requests.get(timeout=max(0, self.starts[self.frame + 1] - self.clock) / self.speed if self.playing else None))
                while True:  # somebody who drags the bar sends many, and only the last position is worth drawing
                    requests.append(self.requests.get_nowait())
            except queue.Empty:
                pass
            now = time.perf_counter()
            self.advance(now - last)
            last = now
            for request in requests:
                if problem := self.handle(request):
                    self.channel.answer({"ok": False, "message": problem, "request": request})

    def advance(self, seconds):
        """Go on as far as this much real time takes it."""
        if self.playing:
            self.clock = (self.clock + seconds * self.speed) % self.starts[-1]
            self.frame = int(np.searchsorted(self.starts, self.clock, side="right")) - 1

    def handle(self, request):
        """Do what was asked for. Returns what is wrong with it, or None."""
        if "seek" in request:
            frame = request["seek"]
            if type(frame) is not int or not 0 <= frame < len(self.recording):
                return f"seek takes the number of a frame, from 0 to {len(self.recording) - 1}"
            self.frame, self.clock, self.sought = frame, self.starts[frame], frame
        elif "play" in request:
            if type(request["play"]) is not bool:
                return "play takes true or false"
            self.playing = request["play"]
        elif "speed" in request:
            if type(request["speed"]) not in (int, float) or request["speed"] not in SPEEDS:
                return f"speed takes one of {', '.join(map(str, SPEEDS))}"
            self.speed = request["speed"]
        else:
            return "unknown request; send seek, play or speed"


def _results(folder):
    """How each episode of the recorded environment ended, by its number."""
    with contextlib.suppress(FileNotFoundError):
        env = yaml.safe_load((folder / "config.resolved.yaml").read_text())["output"]["record_env"]
        with open(folder / "episodes.csv") as file:
            return {int(row["episode"]): row["result"] for row in csv.DictReader(file) if int(row["environment"]) == env}


def replay(folder, port=None, live_port=None):
    """Plays a recorded environment in the viewer, at normal speed and over and over. Returns the viewer.

    live_port: where the website controls it, see docs/interfaces/http-api.md. Otherwise nobody can.
    """
    from hrisim.runs.live import Channel  # which needs this module

    recording = Recording(folder)
    shown = Viewer(**recording.scene, port=port)
    player = Player(recording, shown, Channel(live_port) if live_port else None, _results(folder))
    threading.Thread(target=player.run, daemon=True, name="replay").start()
    return SimpleNamespace(viewer=shown, frames=len(recording))
