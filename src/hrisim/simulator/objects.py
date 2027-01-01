"""Things in a scene that move by themselves: what every one of them shares. See docs/interfaces/behavior.md.

An object is a group of parts. Three pieces move it:
- a behavior (scenario/behaviors.py) decides what comes next, once per control step
- the player in this file starts and ends activities and moves the clock, at every physics step
- a movement, such as `Walk` in human.py, says where the parts are at a moment of an activity
"""

from types import SimpleNamespace

import torch
import warp as wp

from hrisim.simulator.randomness import BEHAVIOR

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

WAIT = -1  # the only activity that the player knows by itself: stay as you are. All others are numbers of movements
PACE = -2  # in the log: the behavior asked for another speed of the clock
SHORTEST = 0.1  # seconds. Shorter activities take this long, so that the next one is always there in time, see `take`
RAMP = 0.3  # seconds for the clock to go from standing still to its normal speed
DRAWS = 8  # random numbers that one activity can use
LOG = 100  # transitions per environment and track between two looks of the CPU: 50 control steps, each with at most one activity and one change of pace


@wp.struct
class Body:
    """Where every part is. One row per environment."""

    position: wp.array2d(dtype=wp.vec3)
    orientation: wp.array2d(dtype=wp.quat)
    linear: wp.array2d(dtype=wp.vec3)
    angular: wp.array2d(dtype=wp.vec3)


@wp.struct
class Tracks:
    """What an object does. One row per environment, one column per track. Tracks run side by side, such as legs and hands."""

    # Written by the behavior, except that the player takes the waiting activity.
    waiting: wp.array2d(dtype=int)
    next_kind: wp.array2d(dtype=int)
    next_target: wp.array2d(dtype=wp.vec3)
    next_amount: wp.array2d(dtype=float)  # speed in m/s, or the seconds to wait
    pace: wp.array2d(dtype=float)  # wanted speed of the clock: 1 is normal, 0 a pause
    # Written by the player.
    number: wp.array2d(dtype=int)  # activities started in this episode
    began: wp.array2d(dtype=int)  # whether that happened in this physics step
    kind: wp.array2d(dtype=int)  # the last movement. It also says how the object stands while it waits
    target: wp.array2d(dtype=wp.vec3)
    amount: wp.array2d(dtype=float)
    start: wp.array2d(dtype=wp.vec4)  # where the movement began, in whatever way it describes that
    clock: wp.array2d(dtype=float)  # seconds since then, by the object's own clock
    rate: wp.array2d(dtype=float)  # its speed right now
    asked: wp.array2d(dtype=float)  # the last `pace` in the log
    # Written by the movement when an activity begins. The player already filled in values for one that takes no time.
    end: wp.array2d(dtype=wp.vec4)
    until: wp.array2d(dtype=float)  # clock at which it is over


@wp.struct
class Log:
    count: wp.array(dtype=int)
    whole: wp.array2d(dtype=int)  # environment, episode, physics step, track, number, kind
    real: wp.array2d(dtype=float)  # target (3), amount


@wp.func
def write(log: Log, env: int, episode: int, tick: int, track: int, number: int, kind: int, target: wp.vec3, amount: float):
    row = wp.atomic_add(log.count, 0, 1)
    if row >= log.whole.shape[0]:
        return  # `transitions` reports it
    log.whole[row, 0] = env
    log.whole[row, 1] = episode
    log.whole[row, 2] = tick
    log.whole[row, 3] = track
    log.whole[row, 4] = number
    log.whole[row, 5] = kind
    for i in range(3):
        log.real[row, i] = target[i]
    log.real[row, 3] = amount


@wp.kernel
def _advance(held: wp.array(dtype=bool), tick: wp.array(dtype=int), episode: wp.array(dtype=int), first: int, dt: float, t: Tracks, log: Log):
    """Move the clock, and start the waiting activity at the exact moment in which the last one is over, even between two physics steps."""
    env, track = wp.tid()
    t.began[env, track] = 0
    if held[env]:
        return
    pace, wanted = wp.clamp(t.pace[env, track], 0.0, 1.0), t.pace[env, track]
    if not wp.isfinite(wanted):  # a mistake in the behavior, which the results report. The clock goes on as before
        pace = -1.0
    if pace != t.asked[env, track]:
        t.asked[env, track] = pace
        write(log, first + env, episode[env], tick[env], track, t.number[env, track], PACE, wp.vec3(), wp.where(pace < 0.0, wp.nan, pace))
    if pace < 0.0:
        pace = 1.0 * t.rate[env, track]
    most = dt / RAMP
    t.rate[env, track] += wp.clamp(pace - t.rate[env, track], -most, most)
    before = 1.0 * t.clock[env, track]
    now = before + t.rate[env, track] * dt
    t.clock[env, track] = now
    until = wp.max(t.until[env, track], before)  # one that had nothing to do starts now, not when it became idle
    if t.waiting[env, track] == 0 or now < until:
        return
    kind, amount = t.next_kind[env, track], t.next_amount[env, track]
    write(log, first + env, episode[env], tick[env], track, t.number[env, track], kind, t.next_target[env, track], amount)
    t.number[env, track] += 1
    t.waiting[env, track] = 0
    if not (wp.isfinite(amount) and wp.isfinite(t.next_target[env, track])):  # a mistake in the behavior, which the results report
        t.until[env, track] = until + SHORTEST
        return
    if kind == WAIT:
        t.until[env, track] = until + wp.max(amount, SHORTEST)
        return
    t.kind[env, track] = kind
    t.target[env, track] = t.next_target[env, track]
    t.amount[env, track] = amount
    t.start[env, track] = t.end[env, track]
    t.clock[env, track] = now - until
    t.until[env, track] = SHORTEST
    t.began[env, track] = 1


@wp.kernel
def _follow(
    held: wp.array(dtype=bool), tick: wp.array(dtype=int), ahead: int, dt: float, pose: wp.array2d(dtype=wp.transform), turns: wp.array(dtype=int),
    before: wp.array2d(dtype=wp.transform), body: Body,
):  # fmt: skip
    """Velocities from where the parts were one physics step earlier."""
    env, i = wp.tid()
    if ahead == 0 and tick[env] > 0:
        return  # nothing moved since the last physics step
    if ahead == 0 or held[env]:
        before[env, i] = pose[env, i]  # an episode begins, and everything stands still
    now, last = pose[env, i], before[env, i]
    q, r = wp.transform_get_rotation(now), wp.transform_get_rotation(last)
    body.position[env, i] = wp.transform_get_translation(now)
    body.orientation[env, i] = q
    body.linear[env, i] = (wp.transform_get_translation(now) - wp.transform_get_translation(last)) / dt
    if turns[i] == 1:
        axis, angle = wp.vec3(), float(0.0)
        wp.quat_to_axis_angle(wp.normalize(q * wp.quat_inverse(r)), axis, angle)
        if angle > wp.pi:
            angle -= wp.tau
        body.angular[env, i] = axis * angle / dt
    else:  # round around its z axis, so nobody can see it spin
        z = wp.vec3(0.0, 0.0, 1.0)
        body.angular[env, i] = wp.cross(wp.quat_rotate(r, z), wp.quat_rotate(q, z)) / dt
    before[env, i] = now


@wp.kernel
def _draw(seed: int, first: int, offset: int, episode: wp.array(dtype=int), draw: wp.array(dtype=int), number: wp.array(dtype=int), out: wp.array2d(dtype=float)):
    """As in randomness.py, but every environment can be at another activity."""
    env, column = wp.tid()
    state = wp.rand_init(seed, first + env)
    state = wp.rand_init(int(state), episode[env])
    state = wp.rand_init(int(state), draw[env])
    state = wp.rand_init(int(state), offset + DRAWS * number[env] + column)
    out[env, column] = wp.randf(state)


def new_body(num_envs, device, parts):
    body = Body()
    for name, kind in (("position", wp.vec3), ("orientation", wp.quat), ("linear", wp.vec3), ("angular", wp.vec3)):
        setattr(body, name, wp.zeros((num_envs, parts), dtype=kind, device=device))
    return body


class Movement:
    """One way to move. It can control some parts of an object and leave the others to the movements of earlier tracks."""

    name = None

    def place(self, tracks, track, kind, pose):
        """Launch a kernel over the environments. Where `tracks.kind` is `kind`, it has two things to do:

        Before the first activity, the start is also the target.

        - where `tracks.began` is 1, write `end`, and `until` if the activity takes longer than SHORTEST. The start, the target and the amount are known
        - write the `pose` of its parts at the time `clock`. Beyond the end of the movement, they stay where they are
        """
        raise NotImplementedError


class SceneObject:
    """The parts of one object in every environment, and what moves them. All of it stays on the GPU."""

    def __init__(self, turns, movements, num_envs, dt, device, draws, body=None):
        """turns: for each part, whether it looks different after turning around its z axis, as a box does and a capsule does not.

        movements: for each track, those that it can do. They are placed in this order, so later ones build on earlier ones.
        draws: the random numbers of the simulation.
        """
        self.n, self.dt, self.device, self.movements, self.draws = num_envs, dt, device, movements, draws
        self.turns = wp.array([int(t) for t in turns], dtype=int, device=device)
        self.body = body or new_body(num_envs, device, len(turns))
        self.pose, self.before = (wp.zeros((num_envs, len(turns)), dtype=wp.transform, device=device) for _ in range(2))
        self.still = wp.zeros(num_envs, dtype=bool, device=device)
        self.tracks, self.log, self.all = Tracks(), Log(), {}
        for name, field in Tracks.vars.items():
            setattr(self.tracks, name, wp.zeros((num_envs, len(movements)), dtype=field.type.dtype, device=device))
            self.all[name] = wp.to_torch(getattr(self.tracks, name))
        self.log.count = wp.zeros(1, dtype=int, device=device)
        self.log.whole, self.log.real = wp.zeros((num_envs * len(movements) * LOG, 6), dtype=int, device=device), wp.zeros((num_envs * len(movements) * LOG, 4), dtype=float, device=device)
        self.names = {movement.name: (track, kind) for track, several in enumerate(movements) for kind, movement in enumerate(several)}
        self.actor = Actor(self)

    def decide(self, behavior, starting, places, time):
        """Once per control step: put the object back where `starting` is true, and ask the behavior what comes next. places: N x tracks x 4, where it begins."""
        where = starting[:, None]
        for name, values in self.all.items():
            values.masked_fill_(where if values.dim() == 2 else where[..., None], 1.0 if name in ("pace", "rate", "asked") else 0)
        end = self.all["end"]
        end[:] = torch.where(where[..., None], places, end)
        behavior.reset(starting, self.actor)
        for name in ("start", "target"):  # until something begins, it is at the end of a movement from here to here
            self.all[name][:] = torch.where(where[..., None], end[..., : self.all[name].shape[2]], self.all[name])
        behavior.update(self.actor, time)

    def advance(self, tick, held):
        """One physics step."""
        inputs = [held, tick, self.draws.episode, self.draws.first, self.dt]
        wp.launch(_advance, (self.n, len(self.movements)), inputs=inputs, outputs=[self.tracks, self.log], device=self.device)
        self.place(tick, 1, held)

    def place(self, tick, ahead=0, held=None):
        """Put every part where it belongs. ahead: 1 inside a physics step, whose tick is counted afterwards."""
        for track, several in enumerate(self.movements):
            for kind, movement in enumerate(several):
                movement.place(self.tracks, track, kind, self.pose)
        inputs = [self.still if held is None else held, tick, ahead, self.dt, self.pose, self.turns]
        wp.launch(_follow, self.pose.shape, inputs=inputs, outputs=[self.before, self.body], device=self.device)

    def transitions(self):
        """Everything that was logged since the last call: a tensor of whole numbers, one of others, and how many were lost. This waits for the GPU."""
        count = int(self.log.count.numpy()[0])
        kept = min(count, self.log.whole.shape[0])
        rows = tuple(wp.to_torch(part)[:kept].cpu().clone() for part in (self.log.whole, self.log.real))
        self.log.count.zero_()
        return *rows, count - kept


class Actor:
    """What a behavior sees of its object, and how it gives orders. One row per environment, and nothing here waits for the GPU."""

    def __init__(self, owner):
        self._owner, self._all = owner, owner.all
        self.num_envs, self.device = owner.n, owner.all["pace"].device
        self.tracks = len(owner.movements)
        self.speed = torch.ones(owner.n, device=self.device)  # m/s, the usual one in this episode

    @property
    def pace(self):
        """N x tracks. Write to it in place: 1 is the normal speed of the object's own clock, 0 a pause. It changes gradually."""
        return self._all["pace"]

    @property
    def place(self):
        """N x tracks x 4: where each track ends up with what it does now. For a person: x, y, height of the floor, heading. Read it, and write to it only in `reset`."""
        return self._all["end"]

    def free(self, track=0):
        """Where the next activity can be given. It should be given soon, so that there is no gap when the present one is over."""
        return self._all["waiting"][:, track] == 0

    def idle(self, track=0):
        """Where there is nothing to do any more."""
        return self.free(track) & (self._all["clock"][:, track] >= self._all["until"][:, track])

    def number(self, track=0):
        """How many activities were given in this episode, which is also the number of the next one."""
        return self._all["number"][:, track] + self._all["waiting"][:, track]

    def random(self, count, number=None, track=0):
        """`count` values from 0 to 1, always the same ones for the same activity of the same episode. number: of the activity, the next one if left out."""
        if count > DRAWS:
            raise ValueError(f"one activity can use {DRAWS} random numbers, not {count}")
        draws = self._owner.draws
        number = (self.number(track) if number is None else number).to(torch.int32).contiguous()
        out = torch.empty(self.num_envs, count, device=self.device)
        offset = BEHAVIOR * 100_000 + track * 1_000_000  # far from the streams in randomness.py
        inputs = [draws.seed, draws.first, offset, draws.episode, draws.draw, wp.from_torch(number)]
        wp.launch(_draw, out.shape, inputs=inputs, outputs=[wp.from_torch(out)], device=self._owner.device)
        return out

    def start(self, where, name, target, speed=None):
        """Give the next activity where `where` is true and there is room for it. target: N x 2 or N x 3. speed: m/s, the usual one if left out."""
        if name not in self._owner.names:
            raise ValueError(f"unknown movement '{name}'. Known: {', '.join(self._owner.names)}")
        track, kind = self._owner.names[name]
        if target.shape[1] == 2:
            target = torch.cat([target, torch.zeros_like(target[:, :1])], 1)
        self._give(where, track, kind, target, self.speed if speed is None else speed)

    def wait(self, where, seconds, track=0):
        """Stay as it is for some time. seconds: N, or one number."""
        self._give(where, track, WAIT, torch.zeros(self.num_envs, 3, device=self.device), seconds)

    def _give(self, where, track, kind, target, amount):
        where = where & self.free(track)
        new = SimpleNamespace(next_kind=kind, next_target=target, next_amount=amount, waiting=1)
        for name, value in vars(new).items():
            old = self._all[name][:, track]
            value = torch.as_tensor(value, dtype=old.dtype, device=self.device)
            old[:] = torch.where(where[:, None] if old.dim() == 2 else where, value, old)
