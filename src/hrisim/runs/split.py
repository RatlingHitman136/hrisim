"""Splits a simulation between processes. Each one simulates some of the environments. On the CPU, where Warp uses only one core, that is much faster."""

import multiprocessing
import pickle
import signal
import traceback
from multiprocessing.connection import wait
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from hrisim import config as configs
from hrisim.simulator.contact import NOTED, Noted
from hrisim.simulator.loop import Simulation, SimulationError
from hrisim.simulator.metrics import Metrics
from hrisim.simulator.zones import check_envs

BOTH_WAYS = ("episode", "rejected", "values", "result", "kept_zone", "window", "window_near")  # a run also writes these, between two steps
PER_SLOT = ("kind", "rule", "follows")  # of a zone, the same in every environment
NOTES = ("noted_count", "noted_rows")  # of single contacts in the open environment. Only the process that has it writes them
WHOLE = ("noted_env", *NOTES, *PER_SLOT)  # everything that does not have one row per environment


def state(sim):
    """What a run reads from a simulation, one row per environment, except for WHOLE."""
    metrics, zones, physics = sim.metrics, sim.zones, sim.physics
    people = {"radius": sim.human.radius, "length": sim.human.length} if sim.human else {}
    if sim.noted:
        people |= {"noted_env": sim.noted.env, **dict(zip(NOTES, (sim.noted.count, sim.noted.rows)))}
    return people | {
        "episode": sim.episode, "ended": sim.ended, "rejected": sim.rejected, **dict(zip(("values", "result", "kept_zone"), metrics.kept)), "held": metrics.held,
        **{name: metrics.totals[name] for name in ("tick", "violated", "window", "window_near")},
        "body_q": physics.body_q, "body_qd": physics.body_qd, "objects": sim.objects.position, "goal": sim.task.goal()[0],
        "clearance": zones.clearance, "sizes": zones.values, **{name: wp.to_torch(getattr(zones.set, name)) for name in ("on", "turn", *PER_SLOT)},
    }  # fmt: skip


class Split:
    """Looks like one `Simulation` to a run and everything that shows or saves it. The state is in memory that all processes share, on the CPU also when they simulate on a GPU.

    They take every step together. So between two steps nothing changes, and zone changes reach all environments at the same time.
    """

    done = Simulation.done

    def __init__(self, config, processes, device="cpu"):
        wp.init()  # no simulation does it here
        self.config, n, self.transitions = config, config.run.num_envs, []
        self.dt, self.period = 1 / config.physics.rate_hz, 1 / config.controller.rate_hz
        processes = min(processes, n)
        self.firsts, self.parts, self.waiting = [i * n // processes for i in range(processes + 1)], [], {}
        spawn = multiprocessing.get_context("spawn")
        try:
            for first, end in zip(self.firsts, self.firsts[1:]):
                raw = config.resolved()
                raw["run"]["num_envs"] = end - first
                ours, theirs = spawn.Pipe()
                process = spawn.Process(target=_part, args=(theirs, raw, first, device, list(configs.allowed)), daemon=True)
                process.start()
                theirs.close()  # so that `ours` notices when the process is gone
                self.parts.append((ours, process))
                self.waiting[ours] = len(self.waiting)
            known = self._answers()[0]
            shared = {name: torch.zeros(shape if name in WHOLE else (n, *shape[1:]), dtype=dtype).share_memory_() for name, (shape, dtype) in known.pop("state").items()}
            self._ask("share", shared)
        except BaseException:
            self.close()
            raise
        s = SimpleNamespace(**shared)
        self.episode, self.ended, self.rejected = s.episode, s.ended, s.rejected
        self.physics = SimpleNamespace(body_names=known["body_names"], body_q=s.body_q, body_qd=s.body_qd)
        self.objects, self.task = SimpleNamespace(position=s.objects), SimpleNamespace(goal=lambda: (s.goal, None))
        self.human = SimpleNamespace(radius=s.radius, length=s.length) if config.human else None
        self.noted = Noted(s.noted_env, s.noted_count, s.noted_rows) if config.human else None
        if self.noted:
            self.noted.env[:] = -1
        self.missing = []  # what `new_contacts` could not get
        self.zones = SimpleNamespace(names=known["names"], attached=known["attached"], shape=s.clearance.shape, clearance=s.clearance, values=s.sizes, edit=self._edit,
                                     set=SimpleNamespace(**{name: wp.from_torch(shared[name]) for name in ("on", "turn", *PER_SLOT)}))  # fmt: skip
        self.metrics = _Metrics(names=known["metrics"], main=known["main"], held=s.held, judges_contact=config.judges_contact, kept=(s.values, s.result, s.kept_zone),
                                totals={name: shared[name] for name in ("tick", "violated", "window", "window_near")})  # fmt: skip
        self.metrics.count_rounds(config.run.episodes_per_env)

    def step(self):
        self._ask("step")

    def check_starts(self):
        self._ask("check_starts")

    def new_transitions(self):
        """As in a `Simulation`. What is finished must be saved even if a process is gone, so that only leaves a gap, which the results report."""
        gap = (np.empty((0, 6), dtype=np.int32), np.empty((0, 4), dtype=np.float32), 1)
        return self._collect("transitions", gap, self.transitions) if self.config.person_behavior else []

    def record(self, envs):
        self._ask("record", envs)

    def new_contacts(self):
        """As in a `Simulation`, and also if a process is gone."""
        if not self.noted:
            return []
        found = self._collect("contacts", (np.empty((0, 1 + len(NOTED)), dtype=np.float32), 1), self.missing)
        found, self.missing = self.missing + found, []
        return found

    def _collect(self, what, gap, kept):
        """A list from every process, all in one. gap: what stands for a process that is gone, and is added to `kept` if this is interrupted."""
        try:
            answers = self._ask(what, strict=False)
        except KeyboardInterrupt:  # the answers are lost
            kept.append(gap)
            raise
        return [part for answer in answers for part in ([gap] if isinstance(answer, Exception) else answer)]

    def _edit(self, change):
        envs = change.get("envs")
        check_envs(envs, self.config.run.num_envs)
        parts = zip(self.firsts, self.firsts[1:])
        changes = [change if envs is None else change | {"envs": [env - first for env in envs if first <= env < end]} for first, end in parts]
        self.zones.names, self.zones.attached = self._ask("edit", *changes)[0]

    def _ask(self, what, *values, strict=True):
        """Have every process do something, with a value of its own or the same for all. Returns their answers."""
        for i, (pipe, _) in enumerate(self.parts):
            self.waiting[pipe] = i
            try:
                pipe.send((what, values[i] if len(values) > 1 else values[0] if values else None))
            except BrokenPipeError:
                pass  # it is gone, which `_answers` notices
        return self._answers(strict)

    def _answers(self, strict=True):
        """One per process. strict: raise the first error, instead of returning it in its place."""
        answers = [None] * len(self.parts)

        def collect():
            while self.waiting:
                for pipe in wait(list(self.waiting)):
                    i = self.waiting.pop(pipe)
                    try:
                        answers[i] = pipe.recv()
                    except (EOFError, ConnectionResetError):
                        answers[i] = SimulationError("one of the processes ended early. What it printed says why. If it was killed, there may be too little memory for so many")

        try:
            collect()
        except KeyboardInterrupt:
            collect()  # what is saved next must not be from the middle of a step
            raise
        for answer in answers:
            if strict and isinstance(answer, Exception):
                raise answer
        return answers

    def close(self):
        for pipe, process in self.parts:
            process.terminate()
            process.join()
            pipe.close()


class _Metrics(SimpleNamespace):
    count_rounds = Metrics.count_rounds


def _part(pipe, raw, first, device, allowed):
    """One process. first: the number of its first environment in the whole run."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches every process, but the run decides what happens then
    wp.config.log_level = wp.LOG_WARNING
    torch.set_num_threads(1)  # the other cores have parts of their own
    torch.manual_seed(first)  # otherwise your own classes would draw the same random numbers in every process
    try:
        try:
            for name in allowed:
                configs.allow(name)
            config, problems = configs.check(raw)
            if problems:
                raise configs.ConfigError(problems)
            sim, shared = Simulation(config, device, first), {}
            pipe.send({"state": {name: (tuple(t.shape), t.dtype) for name, t in state(sim).items()}, "body_names": sim.physics.body_names, "names": sim.zones.names,
                       "attached": sim.zones.attached, "metrics": sim.metrics.names, "main": sim.metrics.main})  # fmt: skip
        except Exception as error:
            _send_error(pipe, error)
            return

        def publish():
            own = state(sim)
            for name in own.keys() - {"noted_env", *NOTES}:
                shared[name][:] = own[name]
            if sim.noted and own["noted_env"] >= 0:
                for name in NOTES:
                    shared[name][:] = own[name]

        def take():
            own = state(sim)
            for name in BOTH_WAYS:
                own[name][:] = shared[name]
            if sim.noted:
                env = shared["noted_env"] - first  # as numbered here
                own["noted_env"][:] = torch.where((env >= 0) & (env < config.run.num_envs), env, -1)
                own["noted_count"][:] = shared["noted_count"]

        while True:
            what, value = pipe.recv()
            answer = None
            try:
                if what == "share":
                    rows = slice(first, first + config.run.num_envs)
                    shared = {name: tensor if name in WHOLE else tensor[rows] for name, tensor in value.items()}
                    publish()
                elif what == "step":
                    take()
                    sim.step()
                    publish()
                elif what == "check_starts":
                    sim.check_starts()
                elif what == "transitions":
                    answer = [(whole.numpy(), real.numpy(), lost) for whole, real, lost in sim.new_transitions()]
                elif what == "record":
                    sim.record(value)
                elif what == "contacts":
                    answer = sim.new_contacts()
                elif what == "edit":
                    take()  # `publish` would undo what the run wrote since the last step
                    sim.zones.edit(value)
                    publish()
                    answer = sim.zones.names, sim.zones.attached
            except Exception as error:
                _send_error(pipe, error)
            else:
                pipe.send(answer)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass  # the run is gone, so this process ends too


def _send_error(pipe, error):
    if not isinstance(error, (SimulationError, ValueError)):
        traceback.print_exc()  # it comes from your own code or is a bug, and the run only sees its last line
    try:
        pickle.loads(pickle.dumps(error))
    except Exception:
        error = SimulationError(f"{type(error).__name__}: {error}")
    pipe.send(error)
