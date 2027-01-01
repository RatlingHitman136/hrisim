"""A simulated person made of ten capsules, and their distance to the robot. See docs/interfaces/run-config.md#human."""

import torch
import warp as wp

from hrisim.config import HUMAN_LINKS
from hrisim.simulator.objects import Body, Movement, SceneObject, Tracks, new_body

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

REACH, WALK_IN, WALK_ACROSS = MOTIONS = range(3)
FAR = 1000.0
PAUSE = 0.5  # seconds between reaching out and pulling back
TURN = 1.0  # seconds to turn around at the end of the way
SPEED_UP = 0.5  # seconds from standing to walking, and back. Only for `Walk`
UPPER_ARM, LOWER_ARM, HAND = 0.186, 0.146, 0.083
LEG, LEG_RADIUS, STRIDE = 0.485, 0.045, 0.8  # shortcut: straight legs without feet, so keep a margin of 15 cm on the floor; add feet if robots have to come closer
RADII = (0.05, 0.085, 0.028, 0.024, 0.025, 0.028, 0.024, 0.025, LEG_RADIUS, LEG_RADIUS)  # all body sizes are shares of the body height
Ends = wp.types.matrix((2 * len(HUMAN_LINKS), 3), float)  # both ends of every capsule


@wp.struct
class Settings:
    height: wp.array(dtype=float)
    speed: wp.array(dtype=float)
    delay: wp.array(dtype=float)
    position: wp.array(dtype=wp.vec3)
    target: wp.array(dtype=wp.vec3)


@wp.func
def reach_share(time: float, distance: float, speed: float) -> float:
    """How far out the hand is, from 0 to 1. People move smoothly, so `speed` is the highest speed on the way."""
    duration = wp.max(1.875 * distance / speed, 1.0e-3)
    t = wp.mod(wp.max(time, 0.0), 2.0 * (duration + PAUSE))
    if t > duration + PAUSE:
        t = 2.0 * duration + PAUSE - t
    s = wp.clamp(t / duration, 0.0, 1.0)
    return s * s * s * (10.0 + s * (6.0 * s - 15.0))


@wp.func
def set_arm(ends: Ends, first: int, shoulder: wp.vec3, hand: wp.vec3, outward: wp.vec3, height: float) -> Ends:
    """Bend the elbow so that the middle of the hand is at `hand`. The hand continues straight from the lower arm."""
    upper, lower = UPPER_ARM * height, (LOWER_ARM + 0.5 * HAND) * height
    away = hand - shoulder
    distance = wp.clamp(wp.length(away), wp.abs(upper - lower) + 1.0e-3, 0.999 * (upper + lower))
    along = wp.normalize(away)
    side = outward * 0.3 - wp.vec3(0.0, 0.0, 1.0)  # elbows point down and slightly out
    side = wp.normalize(side - wp.dot(side, along) * along)
    share = (upper * upper - lower * lower + distance * distance) / (2.0 * distance)
    elbow = shoulder + share * along + wp.sqrt(wp.max(upper * upper - share * share, 0.0)) * side
    forward = wp.normalize(shoulder + distance * along - elbow)
    wrist = elbow + LOWER_ARM * height * forward
    points = wp.matrix_from_rows(elbow, shoulder, elbow, wrist, wrist, wrist + HAND * height * forward)
    for i in range(6):
        for k in range(3):
            ends[2 * first + i, k] = points[i, k]
    return ends


@wp.func
def set_trunk(ends: Ends, stand: wp.vec3, h: float) -> Ends:
    spine = wp.vec4(0.905, 0.955, 0.56, 0.76)  # head and torso
    for i in range(4):
        for k in range(3):
            ends[i, k] = stand[k] + spine[i] * h * wp.vec3(0.0, 0.0, 1.0)[k]
    return ends


@wp.func
def set_leg(ends: Ends, side: int, stand: wp.vec3, facing: wp.vec3, outward: wp.vec3, h: float, done: float, calm: float) -> Ends:
    """done: the way walked so far. calm: how far the legs swing, from 0 to 1."""
    up = wp.vec3(0.0, 0.0, 1.0)
    swing = calm * STRIDE / wp.tau * wp.sin(wp.tau * done / (STRIDE * h) + wp.pi * float(side)) / LEG
    hip = stand + (LEG + LEG_RADIUS) * h * up + 0.055 * h * outward
    foot = hip + LEG * h * (swing * facing - wp.sqrt(1.0 - swing * swing) * up)
    for k in range(3):
        ends[16 + 2 * side, k] = hip[k]
        ends[17 + 2 * side, k] = foot[k]
    return ends


@wp.func
def skeleton(motion: int, s: Settings, env: int, time: float) -> Ends:
    """Both ends of every capsule at a moment in time."""
    h, up, stand, target = 1.0 * s.height[env], wp.vec3(0.0, 0.0, 1.0), 1.0 * s.position[env], 1.0 * s.target[env]
    level = wp.vec3(target[0] - stand[0], target[1] - stand[1], 0.0)
    facing = wp.vec3(-1.0, 0.0, 0.0)
    if wp.length(level) > 1.0e-3:
        facing = wp.normalize(level)
    since = time - s.delay[env]
    done, turned = float(0.0), float(0.0)  # the way walked in this direction, and the turn at its end, from 0 to 2 half turns
    if motion == WALK_IN:
        done = wp.clamp(s.speed[env] * since, 0.0, wp.length(level))
        stand = stand + done * facing
    if motion == WALK_ACROSS and since > 0.0 and wp.length(level) > 1.0e-3:
        # There, turn around, back, and turn around again.
        walk = wp.length(level) / s.speed[env]
        at = wp.mod(since, 2.0 * (walk + TURN))
        if at >= walk + TURN:
            at, turned = at - walk - TURN, 1.0
        done = s.speed[env] * wp.min(at, walk)
        stand = stand + wp.where(turned > 0.0, wp.length(level) - done, done) * facing
        turned += wp.smoothstep(0.0, 1.0, (at - walk) / TURN)
        facing = wp.cos(wp.pi * turned) * facing + wp.sin(wp.pi * turned) * wp.cross(up, facing)
    right = wp.cross(facing, up)
    ends = set_trunk(Ends(), stand, h)
    for arm in range(2):
        outward = right
        if arm == 0:
            outward = -right
        shoulder = stand + 0.818 * h * up + 0.13 * h * outward
        hand = shoulder + 0.17 * h * facing - 0.24 * h * up
        if motion == REACH and arm == 1:
            longest = 0.98 * (UPPER_ARM + LOWER_ARM + 0.5 * HAND) * h
            out = target - shoulder
            if wp.length(out) > longest:
                out = longest * wp.normalize(out)
            way = shoulder + out - hand
            hand = hand + reach_share(since, wp.length(way), s.speed[env]) * way
        ends = set_arm(ends, 2 + 3 * arm, shoulder, hand, outward, h)
        # Each leg swings so far that its foot stands still while it is below the body. At both ends of the way they come together.
        calm = wp.clamp(4.0 * wp.min(done, wp.length(level) - done) / (STRIDE * h), 0.0, 1.0)
        ends = set_leg(ends, arm, stand, facing, outward, h, done, calm)
    return ends


@wp.func
def turn_to(axis: wp.vec3) -> wp.quat:
    """The shortest turn from the z axis to this axis."""
    if axis[2] < -0.99999:
        return wp.quat(1.0, 0.0, 0.0, 0.0)
    return wp.normalize(wp.quat(-axis[1], axis[0], 0.0, 1.0 + axis[2]))


@wp.kernel
def _move(motion: int, settings: Settings, tick: wp.array(dtype=int), ahead: int, dt: float, body: Body):
    env = wp.tid()
    time = float(tick[env] + ahead) * dt
    now, before = skeleton(motion, settings, env, time), skeleton(motion, settings, env, time - dt)
    for i in range(body.position.shape[1]):
        a, b = wp.vec3(now[2 * i, 0], now[2 * i, 1], now[2 * i, 2]), wp.vec3(now[2 * i + 1, 0], now[2 * i + 1, 1], now[2 * i + 1, 2])
        c, d = wp.vec3(before[2 * i, 0], before[2 * i, 1], before[2 * i, 2]), wp.vec3(before[2 * i + 1, 0], before[2 * i + 1, 1], before[2 * i + 1, 2])
        axis = wp.normalize(b - a)
        body.position[env, i] = 0.5 * (a + b)
        body.orientation[env, i] = turn_to(axis)
        body.linear[env, i] = 0.5 * ((a + b) - (c + d)) / dt
        body.angular[env, i] = wp.cross(wp.normalize(d - c), axis) / dt


@wp.kernel
def _walk(t: Tracks, track: int, kind: int, height: wp.array(dtype=float), pose: wp.array2d(dtype=wp.transform)):
    """Turn toward the target, speed up, walk, slow down and stand. Places are x, y, height of the floor and heading."""
    env = wp.tid()
    if t.kind[env, track] != kind:
        return
    h, start, target = 1.0 * height[env], t.start[env, track], t.target[env, track]
    way = wp.vec2(target[0] - start[0], target[1] - start[1])
    speed, far, turn = wp.max(t.amount[env, track], 1.0e-3), wp.length(way), float(0.0)
    if far > 1.0e-3:
        turn = wp.atan2(way[1], way[0]) - start[3]
        turn -= wp.tau * wp.round(turn / wp.tau)  # the shorter way around
    else:
        far = 0.0
    turning = TURN * wp.sqrt(wp.abs(turn) / wp.pi)  # so that small turns don't start with a jerk
    push = speed / SPEED_UP
    rise = wp.min(SPEED_UP, wp.sqrt(far / push))  # seconds. A short way ends before the full speed is reached
    top = push * rise
    walking = rise + far / wp.max(top, 1.0e-6)
    if t.began[env, track] == 1:
        t.until[env, track] = wp.max(t.until[env, track], turning + walking)
        if far > 0.0:
            t.end[env, track] = wp.vec4(target[0], target[1], start[2], start[3] + turn)

    time = t.clock[env, track]
    heading = start[3]
    if turning > 0.0:
        heading += turn * wp.smoothstep(0.0, 1.0, time / turning)
    time = wp.clamp(time - turning, 0.0, walking)
    done = top * (time - 0.5 * rise)
    if time < rise:
        done = 0.5 * push * time * time
    elif time > walking - rise:
        done = far - 0.5 * push * (walking - time) * (walking - time)
    facing = wp.vec3(wp.cos(heading), wp.sin(heading), 0.0)
    stand = wp.vec3(start[0], start[1], start[2])
    if far > 0.0:
        stand += done / far * wp.vec3(way[0], way[1], 0.0)
    right = wp.cross(facing, wp.vec3(0.0, 0.0, 1.0))
    ends = set_trunk(Ends(), stand, h)
    near = 4.0 / (STRIDE * h)
    calm = wp.smoothstep(0.0, 1.0, near * done) * wp.smoothstep(0.0, 1.0, near * (far - done))  # legs together at both ends
    for side in range(2):
        outward = right
        if side == 0:
            outward = -right
        shoulder = stand + wp.vec3(0.0, 0.0, 0.818 * h) + 0.13 * h * outward
        ends = set_arm(ends, 2 + 3 * side, shoulder, shoulder + 0.17 * h * facing - wp.vec3(0.0, 0.0, 0.24 * h), outward, h)
        ends = set_leg(ends, side, stand, facing, outward, h, done, calm)
    for i in range(pose.shape[1]):
        a, b = wp.vec3(ends[2 * i, 0], ends[2 * i, 1], ends[2 * i, 2]), wp.vec3(ends[2 * i + 1, 0], ends[2 * i + 1, 1], ends[2 * i + 1, 2])
        pose[env, i] = wp.transform(0.5 * (a + b), turn_to(wp.normalize(b - a)))


class Walk(Movement):
    name = "walk"

    def __init__(self, height, num_envs, device):
        self.height, self.n, self.device = height, num_envs, device

    def place(self, tracks, track, kind, pose):
        wp.launch(_walk, self.n, inputs=[tracks, track, kind, self.height, pose], device=self.device)


@wp.kernel
def _separate(
    body_q: wp.array2d(dtype=wp.transform), link_body: wp.array(dtype=int), first: wp.array(dtype=int), link_a: wp.array(dtype=wp.vec3),
    link_b: wp.array(dtype=wp.vec3), link_radius: wp.array(dtype=float), payload: int, held: wp.array(dtype=bool), body: Body,
    radius: wp.array2d(dtype=float), length: wp.array2d(dtype=float), separation: wp.array(dtype=float),
):  # fmt: skip
    """Smallest distance between the surfaces of the robot and the body. Zero or less means contact."""
    env = wp.tid()
    low = float(FAR)
    for link in range(link_body.shape[0]):
        if link == payload and not held[env]:
            continue
        for c in range(first[link], first[link + 1]):
            a = wp.transform_point(body_q[env, link_body[link]], link_a[c])
            b = wp.transform_point(body_q[env, link_body[link]], link_b[c])
            for i in range(radius.shape[1]):
                half = wp.quat_rotate(body.orientation[env, i], wp.vec3(0.0, 0.0, 0.5 * length[env, i]))
                p, q = body.position[env, i] - half, body.position[env, i] + half
                low = wp.min(low, wp.closest_point_edge_edge(a, b, p, q, 1.0e-6)[2] - link_radius[c] - radius[env, i])
    separation[env] = low


class Human:
    """The person. Either a `motion`, which depends only on time, or an object of the scene with a behavior."""

    def __init__(self, section, num_envs, dt, device, behavior=None, draws=None):
        """behavior: its class and settings, or None. draws: the random numbers of the simulation, for a behavior."""
        self.n, self.dt, self.device = num_envs, dt, device
        settings = [section.height, section.speed, section.start_delay_s, *section.position, *(section.target or section.position)]
        self.low = torch.tensor([s.min for s in settings], device=device)
        self.span = torch.tensor([s.max for s in settings], device=device) - self.low
        self.values = self.low.repeat(num_envs, 1)
        self.settings = Settings()
        for i, name in enumerate(("height", "speed", "delay")):
            setattr(self.settings, name, wp.from_torch(self.values[:, i]))
        self.settings.position, self.settings.target = (wp.from_torch(self.values[:, i : i + 3], dtype=wp.vec3) for i in (3, 6))
        self.shares = torch.tensor(RADII, device=device), torch.tensor([0.05, 0.20, *(UPPER_ARM, LOWER_ARM, HAND) * 2, LEG, LEG], device=device)
        self.radius, self.length = (self.values[:, :1] * share for share in self.shares)
        self.body, self.object = new_body(num_envs, device, len(HUMAN_LINKS)), None
        if behavior:
            self.object = SceneObject([False] * len(HUMAN_LINKS), [[Walk(self.settings.height, num_envs, device)]], num_envs, dt, device, draws, self.body)
            self.behavior = behavior[0](behavior[1])
        else:
            self.motion = MOTIONS[("reach", "walk_in", "walk_across").index(section.motion)]
        self.separation_wp = wp.full(num_envs, FAR, dtype=float, device=device)
        self.separation = wp.to_torch(self.separation_wp)

    def reset(self, starting, random):
        drawn = self.low + random.uniform(len(self.low)) * self.span
        self.values[:] = torch.where(starting[:, None], drawn, self.values)
        for size, share in zip((self.radius, self.length), self.shares):
            size[:] = self.values[:, :1] * share

    def decide(self, starting, time):
        """Once per control step: let the behavior say what comes next."""
        if not self.object:
            return
        at = self.values[:, 3:6]
        self.object.actor.speed[:] = self.values[:, 1]
        facing = torch.atan2(-at[:, 1:2], -at[:, :1])  # the robot, unless the behavior changes it
        self.object.decide(self.behavior, starting, torch.cat([at, facing], 1)[:, None], time)

    def move(self, tick, ahead, held=None):
        """Put every capsule where it belongs at this tick. `ahead` is 1 inside a physics step, whose tick is counted afterwards. held: who stands still."""
        if self.object:
            return self.object.advance(tick, held) if ahead else self.object.place(tick)
        wp.launch(_move, self.n, inputs=[self.motion, self.settings, tick, ahead, self.dt], outputs=[self.body], device=self.device)

    def separate(self, body_q, links):
        shapes = [links.body, links.first, links.a, links.b, links.radius, links.payload, links.held]
        wp.launch(_separate, self.n, inputs=[body_q, *shapes, self.body, wp.from_torch(self.radius), wp.from_torch(self.length)], outputs=[self.separation_wp], device=self.device)
