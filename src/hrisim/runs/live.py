"""The run's live connection: progress, the environment grid and the open environment go out, requests come in.

The run listens on this machine only, and the website server passes the connection on. Nothing in the simulation
waits for it: messages replace older ones of the same kind, so a slow listener only skips some. Requests wait in a
queue until the start of the next control step. The messages are described in docs/interfaces/http-api.md.
"""

import asyncio
import json
import queue
import threading
import time

import numpy as np
import torch
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from hrisim.simulator.contact import NOTED, OPEN, read
from hrisim.simulator.metrics import RESULTS
from hrisim.simulator.statistics import rate
from hrisim.runs.viewer import SHOWN_S, Frames
from hrisim.simulator.zones import NOT_VALID

UPDATES_PER_SECOND = 20
RUNNING, VIOLATED, ALL_DONE, WAITING = range(4)  # what a grid tile shows about now
SHAPES = {-1: "free", 0: "sphere", 1: "capsule", 2: "box", 3: "half_space"}


class Channel:
    """A websocket server in its own thread. `requests` holds what came in.

    `send` replaces the latest message of its kind, so a slow listener skips some. Answers to requests are never skipped.
    """

    def __init__(self, port=0):
        """port: 0 takes any that is free."""
        self.port = port
        self.requests, self.latest, self.version, self.clients = queue.Queue(), {}, 0, 0
        self.answers = []  # (number, text), the last 100
        ready = threading.Event()
        threading.Thread(target=lambda: asyncio.run(self._serve(ready)), daemon=True, name="live").start()
        if not ready.wait(30):
            raise RuntimeError("the live connection did not start")

    async def _serve(self, ready):
        # Browsers always say where a page came from, so `None` lets in only programs such as the website server.
        async with serve(self._client, "127.0.0.1", self.port, origins=[None], max_size=2**20) as server:
            self.port, self.loop = server.sockets[0].getsockname()[1], asyncio.get_running_loop()
            self.done = self.loop.create_future()
            ready.set()
            await self.done

    def close(self):
        if self.clients:
            time.sleep(3 / UPDATES_PER_SECOND)  # so that listeners get the last messages, such as the final grid
        self.loop.call_soon_threadsafe(lambda: self.done.done() or self.done.set_result(None))

    async def _client(self, connection):
        self.clients += 1
        sent, answered = {}, self.answers[-1][0] if self.answers else 0  # answers to earlier listeners are not theirs

        async def read():
            async for message in connection:
                try:
                    request = json.loads(message)
                    if not isinstance(request, dict):
                        raise ValueError
                    json.dumps(request, allow_nan=False)  # the answer repeats it, and browsers cannot read NaN or Infinity
                    self.requests.put(request)
                except ValueError:
                    self.answer({"ok": False, "message": "a request must be a JSON object, without NaN or Infinity"})

        reading = asyncio.ensure_future(read())
        try:
            while not reading.done():
                for number, text in list(self.answers):
                    if number > answered:
                        answered = number
                        await connection.send(text)
                for kind, (version, text) in list(self.latest.items()):
                    if sent.get(kind) != version:
                        sent[kind] = version
                        await connection.send(text)
                await asyncio.sleep(1 / UPDATES_PER_SECOND)
        except ConnectionClosed:
            pass
        finally:
            reading.cancel()
            self.clients -= 1

    @property
    def watched(self):
        return self.clients > 0

    def send(self, kind, message):
        self.version += 1
        self.latest[kind] = (self.version, json.dumps({"type": kind, **message}))

    def answer(self, message):
        self.version += 1
        self.answers = self.answers[-99:] + [(self.version, json.dumps({"type": "answer", **message}))]


def short(values):
    return [round(float(v), 4) for v in values]


def worst(value):
    return None if value >= NOT_VALID else round(float(value), 5)


class Live:
    """What the run tells the live connection and the viewer, and the requests it takes from them."""

    def __init__(self, simulation, channel, viewer=None, log=None):
        """log: a file to which every zone change is added, with its time."""
        self.sim, self.channel, self.viewer, self.log = simulation, channel, viewer, log
        self.frames, self.open, self.changes = Frames(simulation), 0, []
        self.shown = self.counted = 0.0
        self.noting, self.hits = -1, []  # the environment whose contacts are noted, and when each was first seen
        self.has_objects = simulation.objects.position.shape[1] > 0

    def handle(self, simulated_s):
        """Apply the requests that came in. Returns True if the run should stop."""
        stop = False
        while True:
            try:
                request = self.channel.requests.get_nowait()
            except queue.Empty:
                return stop
            if request.get("stop") is True:
                stop = True
                self.answer(request, "stopping after this control step")
            elif "open" in request:
                env = request["open"]
                if not isinstance(env, int) or not 0 <= env < self.sim.config.run.num_envs:
                    self.answer(request, f"open takes an environment from 0 to {self.sim.config.run.num_envs - 1}", ok=False)
                    continue
                self.open = env
                self.sim.metrics.totals["window"][env] = NOT_VALID
                self.sim.metrics.totals["window_near"][env] = NOT_VALID
                self.send_zones()
            elif "change" in request:
                try:
                    self.sim.zones.edit(request["change"])
                except ValueError as error:
                    self.answer(request, str(error), ok=False)
                    continue
                self.changes.append({"time_s": round(simulated_s, 3), "change": request["change"]})
                if self.log:
                    with open(self.log, "a") as file:
                        file.write(json.dumps(self.changes[-1]) + "\n")
                self.answer(request, "applied at the start of this control step")
                self.send_zones()
            else:
                self.answer(request, "unknown request; send stop, open or change", ok=False)

    def answer(self, request, message, ok=True):
        self.channel.answer({"ok": ok, "message": message, "request": request})

    def update(self, simulated_s, real_s, force=False):
        """Send what is due. The grid once per second, the open environment 20 times per second while someone watches."""
        now = time.perf_counter()
        if force or now - self.counted >= 1:
            self.counted = now
            self.channel.send("progress", self.progress(simulated_s, real_s))
            self.channel.send("grid", self.grid())
        watched = self.channel.watched or (self.viewer is not None and self.viewer.watched)
        env = self.open if watched else -1
        if self.sim.noted and env != self.noting:  # so nothing from before, or from another environment, is ever shown
            self.noting, self.hits = env, []
            self.sim.noted.watch(OPEN, env)
        if watched and now - self.shown >= 1 / UPDATES_PER_SECOND:
            self.shown = now
            self.send_env()

    def progress(self, simulated_s, real_s):
        sim = self.sim
        result, violated = sim.metrics.result.cpu(), sim.metrics.zone.any(2).cpu()
        valid = (result >= 0) & (result != RESULTS.index("invalid"))
        touched = sim.metrics.values[:, :, sim.metrics.names.index("collision_s")].cpu()[valid]
        counts = {name: int((result == i).sum()) for i, name in enumerate(RESULTS)}
        return {
            "episodes_done": int((result >= 0).sum()), "episodes_total": result.numel(), "counts": counts,
            "success_rate": rate(counts["success"], int(valid.sum())), "violation_rate": rate(int(violated[valid].sum()), int(valid.sum())),
            "collision_rate": rate(int((touched > 0).sum()), int((~torch.isnan(touched)).sum())),
            "simulated_s": round(simulated_s, 2), "times_real_time": round(simulated_s / max(real_s, 1e-9), 3), "changes": len(self.changes),
        }  # fmt: skip

    def grid(self):
        """Per environment: what is happening now, the result of its last counted episode (-1 if none), whether that one
        violated a zone, and how many are done."""
        sim, per_env = self.sim, self.sim.metrics.rounds
        done = sim.episode.long().clamp(max=per_env)
        newest = (done - 1).clamp(min=0)[:, None]
        last = torch.where(done > 0, sim.metrics.result.gather(1, newest)[:, 0], -1)
        had = (done > 0) & sim.metrics.zone.any(2).gather(1, newest)[:, 0]
        violated = sim.metrics.totals["violated"] > 0
        now = torch.where(done >= per_env, ALL_DONE, torch.where(sim.metrics.held, WAITING, torch.where(violated, VIOLATED, RUNNING)))
        now, last, had, done = torch.stack([now, last, had, done]).cpu().tolist()
        return {"now": now, "last": last, "violated": had, "episodes": done}

    def send_env(self):
        sim, env = self.sim, self.open
        totals, main = sim.metrics.totals, sim.metrics.main
        target = sim.objects.position[env, 0] if self.has_objects else sim.physics.body_q[env, main, :3]
        numbers = torch.stack([
            totals["window"][env], totals["window_near"][env], sim.physics.body_qd[env, main, :3].norm(), (target - sim.task.goal()[0][env]).norm(),
            sim.episode[env].float(), (totals["violated"][env] > 0).float(), sim.ended[env].float(),
        ])  # fmt: skip
        hits = [sim.noted.take(OPEN)] if sim.noted else []
        row = torch.cat([numbers, self.frames.pack(env), *hits]).cpu().numpy()
        totals["window"][env] = NOT_VALID
        totals["window_near"][env] = NOT_VALID
        frame = self.frames.unpack(row[7 : 7 + self.frames.size])
        if hits:
            episode = row[4] - row[6]  # once an episode ended, `sim.episode` is the next one, while the frame still shows the old one
            self.hits += [(self.shown, hit) for hit in read(row[7 + self.frames.size :], "open")[0]]
            self.hits = [(seen, hit) for seen, hit in self.hits if self.shown - seen < SHOWN_S and hit[0] == episode]
            frame["contacts"] = np.array([hit for _, hit in self.hits]).reshape(-1, len(NOTED))
        if self.viewer is not None:
            self.viewer.show(frame)
        self.channel.send("env", {
            "env": env, "episode": int(row[4]), "time_s": round(frame["time"], 3), "clearance_m": worst(row[0]), "separation_m": worst(row[1]),
            "speed_mps": round(float(row[2]), 4), "goal_distance_m": round(float(row[3]), 4), "violated": bool(row[5]),
        })  # fmt: skip

    def send_zones(self):
        zones, env = self.sim.zones, self.open
        frame = self.frames.unpack(self.frames.pack(env).cpu().numpy())
        items = []
        for slot, name in enumerate(zones.names):
            kind = SHAPES[int(frame["kind"][slot])]
            width = {"sphere": 1, "capsule": 2, "box": 3}.get(kind, 0)
            items.append({
                "name": name, "shape": kind, "rule": "keep_in" if frame["rule"][slot] else "keep_out", "movable": not zones.attached[slot],
                "on": bool(frame["on"][slot]), "size": short(frame["size"][slot][:width]), "position": short(frame["position"][slot]),
                "orientation": short(frame["orientation"][slot]), "margin": round(float(frame["margin"][slot]), 4),
            })  # fmt: skip
        self.channel.send("zones", {"env": env, "items": items, "free_slots": zones.values.shape[1] - len(zones.names)})
