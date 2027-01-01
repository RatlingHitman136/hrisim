"""Restriction zones: where they are and how far each robot link is from violating them. See docs/interfaces/zones.md."""

import newton
import numpy as np
import torch
import warp as wp
from newton.geometry import sdf_box, sdf_capsule

from hrisim.config import HUMAN_LINKS, Range
from hrisim.simulator.objects import Body, new_body

FREE, SPHERE, CAPSULE, BOX, HALF_SPACE = -1, 0, 1, 2, 3
KINDS = {"sphere": SPHERE, "capsule": CAPSULE, "box": BOX, "half_space": HALF_SPACE}
KEEP_OUT, KEEP_IN = 0, 1
NOT_VALID = 1000.0
Z_AXIS = int(newton.Axis.Z)
wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster


@wp.func
def zone_distance(kind: int, size: wp.vec3, p: wp.vec3) -> float:
    """Signed distance to a zone in its own frame. Newton's functions take half lengths, the docs use full ones."""
    if kind == SPHERE:
        return wp.length(p) - size[0]
    if kind == CAPSULE:
        return sdf_capsule(p, size[0], 0.5 * size[1], Z_AXIS)
    if kind == BOX:
        return sdf_box(p, 0.5 * size[0], 0.5 * size[1], 0.5 * size[2])
    return p[2]


@wp.func
def zone_outward(kind: int, size: wp.vec3, p: wp.vec3) -> wp.vec3:
    """Unit vector along which the distance grows fastest. Where that is undefined, such as at a center, a fixed one."""
    if kind == HALF_SPACE:
        return wp.vec3(0.0, 0.0, 1.0)
    core = wp.vec3()  # the nearest point of the center, the center line, or the box
    if kind == CAPSULE:
        core = wp.vec3(0.0, 0.0, wp.clamp(p[2], -0.5 * size[1], 0.5 * size[1]))
    if kind == BOX:
        half = 0.5 * size
        core = wp.vec3(wp.clamp(p[0], -half[0], half[0]), wp.clamp(p[1], -half[1], half[1]), wp.clamp(p[2], -half[2], half[2]))
        if wp.length(p - core) < 1.0e-6:  # inside: the nearest side
            gap = wp.vec3(half[0] - wp.abs(p[0]), half[1] - wp.abs(p[1]), half[2] - wp.abs(p[2]))
            axis = wp.argmin(gap)
            away = wp.vec3()
            away[axis] = 1.0
            if p[axis] < 0.0:
                away[axis] = -1.0
            return away
    if wp.length(p - core) < 1.0e-6:
        return wp.vec3(1.0, 0.0, 0.0)
    return wp.normalize(p - core)


@wp.func
def critical_share(kind: int, rule: int, size: wp.vec3, a: wp.vec3, b: wp.vec3) -> float:
    """How far along the line from a to b, from 0 to 1, the point lies that is closest to a violation."""
    if rule == KEEP_IN:
        # The distance to a convex shape is largest at one of the two ends.
        if zone_distance(kind, size, a) > zone_distance(kind, size, b):
            return 0.0
        return 1.0
    # It has a single minimum along a line, so narrowing down always finds it.
    lo, hi = float(0.0), float(1.0)
    for _ in range(30):
        third = (hi - lo) / 3.0
        if zone_distance(kind, size, a + (lo + third) * (b - a)) < zone_distance(kind, size, a + (hi - third) * (b - a)):
            hi = hi - third
        else:
            lo = lo + third
    return 0.5 * (lo + hi)


@wp.func
def steepest(kind: int, size: wp.vec3, a: wp.vec3, b: wp.vec3, share: float) -> wp.vec3:
    """Direction in which moving the whole line gains distance fastest.

    When the line runs through a box, two sides can be equally close. Moving away from only one of them gains
    nothing, so the sides just before and just after the point are mixed until neither gets worse.
    """
    along = b - a
    before = zone_outward(kind, size, a + (share - 1.0e-3) * along)
    after = zone_outward(kind, size, a + (share + 1.0e-3) * along)
    down, up = wp.dot(before, along), wp.dot(after, along)
    if share > 2.0e-3 and share < 1.0 - 2.0e-3 and down < 0.0 and up > 0.0:
        mixed = (up * before - down * after) / (up - down)
        if wp.length(mixed) > 1.0e-3:
            return wp.normalize(mixed)
    return zone_outward(kind, size, a + share * along)


@wp.struct
class LinkShapes:
    body: wp.array(dtype=int)  # per link, within one environment
    first: wp.array(dtype=int)  # first capsule of each link, plus the end
    a: wp.array(dtype=wp.vec3)
    b: wp.array(dtype=wp.vec3)
    radius: wp.array(dtype=float)
    payload: int  # the link that stands for a held object, or -1
    held: wp.array(dtype=bool)  # per environment: whether something is held, so that the payload counts


@wp.func
def unheld(links: LinkShapes, env: int, link: int) -> bool:
    return link == links.payload and not links.held[env]


@wp.struct
class ZoneSet:
    kind: wp.array(dtype=int)
    rule: wp.array(dtype=int)
    follows: wp.array(dtype=int)  # body link that the zone moves with, or -1
    applies: wp.array2d(dtype=int)  # slot, link
    window: wp.array2d(dtype=wp.vec2)  # slot, window: active from, until
    size: wp.array2d(dtype=wp.vec3)  # environment, slot
    position: wp.array2d(dtype=wp.vec3)
    turn: wp.array2d(dtype=wp.quat)
    margin: wp.array2d(dtype=float)
    velocity: wp.array2d(dtype=wp.vec3)  # only zones with a behavior move by themselves
    spin: wp.array2d(dtype=wp.vec3)
    on: wp.array2d(dtype=bool)


@wp.func
def zone_pose(zones: ZoneSet, body: Body, env: int, slot: int) -> wp.transform:
    pose, link = wp.transform(zones.position[env, slot], zones.turn[env, slot]), zones.follows[slot]
    if link >= 0:
        return wp.transform(body.position[env, link], body.orientation[env, link]) * pose
    return pose


@wp.func
def zone_velocity(zones: ZoneSet, body: Body, env: int, slot: int, point: wp.vec3) -> wp.vec3:
    """Velocity of the part of the zone that is at this point."""
    link = zones.follows[slot]
    if link >= 0:
        return body.linear[env, link] + wp.cross(body.angular[env, link], point - body.position[env, link])
    return zones.velocity[env, slot] + wp.cross(zones.spin[env, slot], point - zones.position[env, slot])


@wp.kernel
def carry_on(zones: ZoneSet, moves: wp.array(dtype=int), held: wp.array(dtype=bool), dt: float):
    """Zones with a behavior keep moving at the velocity it set, so they stay smooth between two control steps."""
    env, k = wp.tid()
    if held[env]:
        return
    slot = moves[k]
    zones.position[env, slot] += zones.velocity[env, slot] * dt
    q, w = zones.turn[env, slot], zones.spin[env, slot]
    zones.turn[env, slot] = wp.normalize(q + 0.5 * dt * wp.quat(w, 0.0) * q)


@wp.func
def active(zones: ZoneSet, slot: int, time: float) -> bool:
    for w in range(zones.window.shape[1]):
        if time >= zones.window[slot, w][0] and time < zones.window[slot, w][1]:
            return True
    return False


@wp.kernel
def measure_clearance(
    body_q: wp.array2d(dtype=wp.transform), links: LinkShapes, zones: ZoneSet, body: Body, tick: wp.array(dtype=int), ahead: int, dt: float,
    clearance: wp.array3d(dtype=float),
):  # fmt: skip
    env, link, slot = wp.tid()
    clearance[env, link, slot] = NOT_VALID
    if zones.kind[slot] == FREE or zones.applies[slot, link] == 0 or not zones.on[env, slot] or not active(zones, slot, float(tick[env] + ahead) * dt):
        return
    if unheld(links, env, link):
        return
    to_zone = wp.transform_inverse(zone_pose(zones, body, env, slot)) * body_q[env, links.body[link]]
    kind, rule, size = zones.kind[slot], zones.rule[slot], zones.size[env, slot]
    low = float(NOT_VALID)
    for c in range(links.first[link], links.first[link + 1]):
        a, b = wp.transform_point(to_zone, links.a[c]), wp.transform_point(to_zone, links.b[c])
        d = zone_distance(kind, size, a + critical_share(kind, rule, size, a, b) * (b - a))
        if rule == KEEP_IN:
            d = -d
        low = wp.min(low, d - links.radius[c])
    clearance[env, link, slot] = low - zones.margin[env, slot]


@wp.kernel
def measure_details(
    body_q: wp.array2d(dtype=wp.transform), links: LinkShapes, zones: ZoneSet, body: Body, clearance: wp.array3d(dtype=float),
    direction: wp.array3d(dtype=wp.vec3), link_point: wp.array3d(dtype=wp.vec3), zone_point: wp.array3d(dtype=wp.vec3),
    velocity: wp.array3d(dtype=wp.vec3),
):  # fmt: skip
    """Direction and closest points, which only controllers need."""
    env, link, slot = wp.tid()
    direction[env, link, slot] = wp.vec3(0.0, 0.0, 1.0)
    link_pose = body_q[env, links.body[link]]
    link_point[env, link, slot] = wp.transform_get_translation(link_pose)
    zone_point[env, link, slot] = wp.transform_get_translation(link_pose)
    velocity[env, link, slot] = wp.vec3()
    if clearance[env, link, slot] >= NOT_VALID:
        return
    pose = zone_pose(zones, body, env, slot)
    to_zone = wp.transform_inverse(pose) * link_pose
    kind, rule, size = zones.kind[slot], zones.rule[slot], zones.size[env, slot]
    best, at, radius, fastest, sign = float(1.0e9), wp.vec3(), float(0.0), wp.vec3(), 1.0
    if rule == KEEP_IN:
        sign = -1.0
    for c in range(links.first[link], links.first[link + 1]):
        a, b = wp.transform_point(to_zone, links.a[c]), wp.transform_point(to_zone, links.b[c])
        share = critical_share(kind, rule, size, a, b)
        p = a + share * (b - a)
        d = sign * zone_distance(kind, size, p) - links.radius[c]
        if d < best:
            best, at, radius, fastest = d, p, float(links.radius[c]), sign * steepest(kind, size, a, b, share)
    direction[env, link, slot] = wp.transform_vector(pose, fastest)
    away = sign * zone_outward(kind, size, at)
    link_point[env, link, slot] = wp.transform_point(pose, at - away * radius)
    there = wp.transform_point(pose, at - away * (best + radius))
    zone_point[env, link, slot] = there
    velocity[env, link, slot] = zone_velocity(zones, body, env, slot, there)


@wp.kernel
def find_planes(
    body_q: wp.array2d(dtype=wp.transform), links: LinkShapes, owner: wp.array(dtype=int), zones: ZoneSet, body: Body,
    tick: wp.array(dtype=int), dt: float, per_capsule: int, clearance: wp.array3d(dtype=float), direction: wp.array3d(dtype=wp.vec3),
    link_point: wp.array3d(dtype=wp.vec3), velocity: wp.array3d(dtype=wp.vec3),
):  # fmt: skip
    """Every flat limit around each capsule, not only the nearest one. Several can matter at once, such as in a corner."""
    env, capsule, slot = wp.tid()
    for k in range(per_capsule):
        clearance[env, per_capsule * capsule + k, slot] = NOT_VALID
        direction[env, per_capsule * capsule + k, slot] = wp.vec3(0.0, 0.0, 1.0)
        link_point[env, per_capsule * capsule + k, slot] = wp.vec3()
        velocity[env, per_capsule * capsule + k, slot] = wp.vec3()
    link = owner[capsule]
    if zones.kind[slot] == FREE or zones.applies[slot, link] == 0 or not zones.on[env, slot] or not active(zones, slot, float(tick[env]) * dt):
        return
    if unheld(links, env, link):
        return
    pose = zone_pose(zones, body, env, slot)
    to_zone = wp.transform_inverse(pose) * body_q[env, links.body[link]]
    a, b = wp.transform_point(to_zone, links.a[capsule]), wp.transform_point(to_zone, links.b[capsule])
    kind, size, radius = zones.kind[slot], 1.0 * zones.size[env, slot], 1.0 * links.radius[capsule]
    taken = radius + zones.margin[env, slot]
    first = per_capsule * capsule
    if zones.rule[slot] == KEEP_IN:
        for e in range(2):  # inside a convex shape only the two ends can touch it
            p = 1.0 * a
            if e == 1:
                p = 1.0 * b
            for axis in range(3):  # for a box, the nearer wall along every axis
                inward = -zone_outward(kind, size, p)
                room = -zone_distance(kind, size, p)
                if kind == BOX:
                    side = 1.0
                    if p[axis] < 0.0:
                        side = -1.0
                    inward = wp.vec3()
                    inward[axis] = -side
                    room = 0.5 * size[axis] - side * p[axis]
                elif axis > 0:
                    continue
                at = first + 3 * e + axis
                clearance[env, at, slot] = room - taken
                direction[env, at, slot] = wp.transform_vector(pose, inward)
                link_point[env, at, slot] = wp.transform_point(pose, p - radius * inward)
                velocity[env, at, slot] = zone_velocity(zones, body, env, slot, wp.transform_point(pose, p - room * inward))
        return
    share = critical_share(kind, KEEP_OUT, size, a, b)
    nearest, away = a + share * (b - a), steepest(kind, size, a, b, share)
    room = zone_distance(kind, size, nearest)
    moving = zone_velocity(zones, body, env, slot, wp.transform_point(pose, nearest - room * zone_outward(kind, size, nearest)))
    for k in range(3):  # the nearest point and both ends, which a capsule lying flat against a surface needs
        p = 1.0 * nearest
        if k == 1:
            p = 1.0 * a
        if k == 2:
            p = 1.0 * b
        # The shape lies entirely behind the plane at its nearest point, so an end is at least this far away.
        clearance[env, first + k, slot] = room - taken + wp.max(wp.dot(p - nearest, away), 0.0)
        direction[env, first + k, slot] = wp.transform_vector(pose, away)
        link_point[env, first + k, slot] = wp.transform_point(pose, p - radius * away)
        velocity[env, first + k, slot] = moving


@wp.kernel
def find_blocked(point: wp.array(dtype=wp.vec3), zones: ZoneSet, always: wp.array(dtype=int), blocked: wp.array(dtype=int)):
    """Which zone, if any, makes a point unreachable: a keep-out zone that stands still and is always active. -1 if none."""
    env = wp.tid()
    blocked[env] = -1
    for slot in range(zones.kind.shape[0]):
        if always[slot] == 1:
            pose = wp.transform(zones.position[env, slot], zones.turn[env, slot])
            p = wp.transform_point(wp.transform_inverse(pose), point[env])
            if zone_distance(zones.kind[slot], zones.size[env, slot], p) < zones.margin[env, slot]:
                blocked[env] = slot


def link_shapes(capsules, bodies, device, held=None):
    """Capsules as arrays, in one group per link. `bodies` is the index of each link's body within one environment.

    held: per environment, whether the last link, the payload, holds something. None if there is never a payload.
    """
    shapes = LinkShapes()
    shapes.payload = len(capsules) - 1 if held is not None else -1
    shapes.held = held if held is not None else wp.zeros(1, dtype=bool, device=device)
    flat = [c for group in capsules for c in group]
    shapes.body = wp.array(bodies, dtype=int, device=device)
    shapes.first = wp.array(np.cumsum([0] + [len(group) for group in capsules]), dtype=int, device=device)
    shapes.a, shapes.b = (wp.array(np.array([c[i] for c in flat], dtype=np.float32), dtype=wp.vec3, device=device) for i in (0, 1))
    shapes.radius = wp.array([c[2] for c in flat], dtype=float, device=device)
    return shapes


def check_envs(envs, n):
    if envs is not None and (not isinstance(envs, list) or not all(isinstance(e, int) and 0 <= e < n for e in envs)):
        raise ValueError(f"envs must be a list of environments from 0 to {n - 1}, or left out for all")


class Zones:
    def __init__(self, section, behaviors, human, robot, bodies, num_envs, device, payload=None):
        """human: the simulated person or None. behaviors: for each zone its class and settings, or None.

        payload: the capsules of an object that can be held, and per environment whether it is, or None.
        The last entry of `bodies` is then that object's body.
        """
        slots = section.capacity
        self.names, self.device, self.human = [name for zone in section.items for name in zone.names], device, human
        # A zone around the whole human becomes one capsule zone per body link.
        items = [(zone, link) for zone in section.items for link in (HUMAN_LINKS if zone.attach_to == "human" else [zone.attach_to])]
        self.whole = [(slot, HUMAN_LINKS.index(link)) for slot, (zone, link) in enumerate(items) if zone.attach_to == "human"]
        groups = [link.capsules for link in robot.links[:-1]] + [payload[0] if payload else robot.links[-1].capsules]
        self.links = link_shapes(groups, bodies, device, payload[1] if payload else None)
        pad = lambda values, empty: values + [empty] * (slots - len(values))
        ints = lambda values: wp.array(np.array(values, dtype=np.int32), dtype=int, device=device)
        moving = [link.name for link in robot.links if not link.still]
        windows = pad([zone.active if zone.active is not None else [(0, 1e9)] for zone, _ in items], [])
        widest = max(1, *(len(w) for w in windows))

        self.set = ZoneSet()
        self.set.kind = ints(pad([KINDS[zone.shape.type] if zone.shape else CAPSULE for zone, _ in items], FREE))
        self.set.rule = ints(pad([KEEP_IN if zone.rule == "keep_in" else KEEP_OUT for zone, _ in items], 0))
        self.set.follows = ints(pad([HUMAN_LINKS.index(link) if link in HUMAN_LINKS else -1 for _, link in items], -1))
        applies = [[link.name in (zone.links or moving) and bool(group) for link, group in zip(robot.links, groups)] for zone, _ in items]
        self.set.applies = ints(pad(applies, [False] * len(robot.links)))
        self.set.window = wp.array(np.array([list(w) + [(-1, -1)] * (widest - len(w)) for w in windows], dtype=np.float32), dtype=wp.vec2, device=device)
        self.set.on = wp.full((num_envs, slots), True, dtype=bool, device=device)
        behaving = {slot: behaviors[section.items.index(zone)] for slot, (zone, _) in enumerate(items) if zone.behavior}
        always = [zone.rule == "keep_out" and zone.active is None and zone.attach_to == "environment" and not zone.behavior for zone, _ in items]
        self.always = ints(pad(always, False))

        # Sizes, positions and margins may be random, so they are kept for each environment.
        settings = [self._sizes(zone.shape) + zone.position + [zone.margin] for zone, _ in items]
        bounds = np.zeros((2, slots, 7), dtype=np.float32)
        for i, row in enumerate(settings):
            bounds[:, i] = [[s.min for s in row], [s.max for s in row]]
        low, high = (torch.tensor(b, device=device) for b in bounds)
        self.random = bool((bounds[0] != bounds[1]).any())
        # Kept for each environment, so that a change during the run outlasts the next reset.
        self.low, self.span = low.repeat(num_envs, 1, 1), (high - low).repeat(num_envs, 1, 1)
        self.values = self.low.clone()
        self.robot_links, self.moving_links, self.widest = [link.name for link in robot.links], moving, widest
        self.attached = [zone.attach_to != "environment" or zone.behavior is not None for zone, _ in items]
        self.set.size, self.set.position = (wp.from_torch(self.values[:, :, i : i + 3], dtype=wp.vec3) for i in (0, 3))
        self.set.margin = wp.from_torch(self.values[:, :, 6])
        turns = pad([np.array(zone.orientation) / np.linalg.norm(zone.orientation) for zone, _ in items], [0, 0, 0, 1])
        self.first_turn = torch.tensor(np.array(turns, dtype=np.float32), device=device)
        self.set.turn = wp.zeros((num_envs, slots), dtype=wp.quat, device=device)
        wp.to_torch(self.set.turn)[:] = self.first_turn
        self.set.velocity, self.set.spin = (wp.zeros((num_envs, slots), dtype=wp.vec3, device=device) for _ in range(2))
        self.moves = ints(list(behaving) or [0])
        self.behaviors = []
        for slot, (found, params) in behaving.items():
            zone = ZoneView(self, slot)
            self.behaviors.append((found(params), zone))

        self.shape = (num_envs, len(robot.links), slots)
        self.body = human.body if human else new_body(1, device, 1)  # never read if no zone follows the human
        self.follow_human = any(zone.attach_to != "environment" for zone in section.items)
        self.clearance_wp, self.seen_wp = (wp.full(self.shape, NOT_VALID, dtype=float, device=device) for _ in range(2))
        self.clearance, self.seen = wp.to_torch(self.clearance_wp), wp.to_torch(self.seen_wp)
        owner = [i for i, group in enumerate(groups) for _ in group]
        self.owner, self.per_capsule = ints(owner), 6 if any(zone.rule == "keep_in" for zone, _ in items) else 3
        self.plane_link = torch.tensor(owner, device=device).repeat_interleave(self.per_capsule)
        self.blocked_wp = wp.full(num_envs, -1, dtype=int, device=device)
        self.blocked = wp.to_torch(self.blocked_wp)

    @staticmethod
    def _sizes(shape):
        zero = Range(min=0, max=0)
        if shape is None or shape.type == "half_space":
            return [zero] * 3
        return {"sphere": lambda: [shape.radius, zero, zero], "capsule": lambda: [shape.radius, shape.length, zero], "box": lambda: list(shape.size)}[shape.type]()

    def reset(self, starting, random, time):
        if self.random or self.behaviors:
            drawn = self.low + random.uniform(self.low[0].numel()).view(self.low.shape) * self.span
            self.values[:] = torch.where(starting[:, None, None], drawn, self.values)
        for slot, link in self.whole:
            self.values[:, slot, 0], self.values[:, slot, 1] = self.human.radius[:, link], self.human.length[:, link]
        for behavior, zone in self.behaviors:
            zone.orientation[:] = torch.where(starting[:, None], self.first_turn[zone.slot], zone.orientation)
            behavior.reset(starting, zone)
            behavior.update(zone, time)

    def edit(self, change):
        """Change zones during a run. Raises ValueError, with a reason for people, if the change is not possible.

        change: {"action": "set", "add" or "remove", "zone": a name, or for "add" a zone as in the config, "envs": a list or None for all}
        "set" takes any of position, orientation, size, margin and on. See docs/interfaces/zones.md.
        """
        from hrisim.config import Zone

        action, envs = change.get("action"), change.get("envs")
        n = self.values.shape[0]
        check_envs(envs, n)
        rows = torch.arange(n, device=self.values.device) if envs is None else torch.tensor(envs, dtype=torch.long, device=self.values.device)
        if action == "add":
            try:
                zone = Zone.model_validate(change.get("zone"))
            except Exception as error:
                raise ValueError(f"not a valid zone: {error}") from None
            if zone.attach_to != "environment" or zone.behavior or zone.rule != "keep_out" or zone.shape.type == "half_space":
                raise ValueError("only keep-out zones that stay in the environment can be added during a run, without a behavior or a half space")
            if zone.name in self.names:
                raise ValueError(f"there is already a zone '{zone.name}'")
            if zone.links and set(zone.links) - set(self.robot_links):
                raise ValueError(f"unknown link in {zone.links}; links are {', '.join(self.robot_links)}")
            if len(zone.active or []) > self.widest:
                raise ValueError(f"at most {self.widest} active windows here")
            slot = len(self.names)  # removed zones keep their slot, so that their earlier violations keep their name
            if slot >= self.values.shape[1]:
                raise ValueError(f"all {slot} zone slots are used; raise zones.capacity before the run")
            low = [s.min for s in self._sizes(zone.shape) + zone.position + [zone.margin]]
            high = [s.max for s in self._sizes(zone.shape) + zone.position + [zone.margin]]
            low, high = (torch.tensor(v, device=self.values.device) for v in (low, high))
            for array, value in ((self.set.kind, KINDS[zone.shape.type]), (self.set.rule, KEEP_OUT), (self.set.follows, -1), (self.always, int(zone.active is None))):
                wp.to_torch(array)[slot] = value
            wp.to_torch(self.set.applies)[slot] = torch.tensor([name in (zone.links or self.moving_links) for name in self.robot_links], dtype=torch.int32)
            windows = list(zone.active or [(0, 1e9)])
            wp.to_torch(self.set.window)[slot] = torch.tensor(windows + [(-1, -1)] * (self.widest - len(windows)), dtype=torch.float32)
            self.low[rows, slot], self.span[rows, slot] = low, high - low
            self.values[rows, slot] = low + torch.rand(len(rows), 7, device=low.device) * (high - low)  # shortcut: drawn outside the seeded streams, until the next reset
            self.random |= bool((high != low).any())
            turn = torch.tensor(zone.orientation, dtype=torch.float32)
            wp.to_torch(self.set.turn)[rows, slot] = (turn / turn.norm()).to(low.device)
            on = wp.to_torch(self.set.on)
            on[:, slot] = False
            on[rows, slot] = True
            self.names.append(zone.name)
            self.attached.append(False)
            return
        if change.get("zone") not in self.names:
            raise ValueError(f"no zone '{change.get('zone')}'; zones are {', '.join(self.names)}")
        slot = self.names.index(change["zone"])
        if action == "remove":
            wp.to_torch(self.set.on)[rows, slot] = False
            return
        if action != "set":
            raise ValueError("action must be set, add or remove")
        given = {key: change[key] for key in ("position", "orientation", "size", "margin", "on") if key in change}
        if not given:
            raise ValueError("give at least one of position, orientation, size, margin and on")
        if self.attached[slot] and set(given) - {"margin", "on"}:
            raise ValueError(f"'{change['zone']}' moves with the human or a behavior, so only its margin and on can change")
        kind = int(wp.to_torch(self.set.kind)[slot])
        widths = {SPHERE: 1, CAPSULE: 2, BOX: 3, HALF_SPACE: 0}[kind]
        columns = {"position": (3, 6), "size": (0, widths), "margin": (6, 7)}
        for key, (first, end) in columns.items():
            if key not in given:
                continue
            value = given[key] if isinstance(given[key], list) else [given[key]]
            if len(value) != end - first or not all(isinstance(v, (int, float)) for v in value) or (key != "position" and min(value) < 0):
                raise ValueError(f"{key} must be {end - first} number{'s' * (end - first > 1)}" + ("" if key == "position" else ", none negative"))
            value = torch.tensor(value, dtype=torch.float32, device=self.values.device)
            self.values[rows, slot, first:end] = self.low[rows, slot, first:end] = value
            self.span[rows, slot, first:end] = 0
        if "orientation" in given:
            turn = given["orientation"]
            if not isinstance(turn, list) or len(turn) != 4 or sum(v * v for v in turn) < 1e-6:
                raise ValueError("orientation must be 4 numbers, x y z w, not all zero")
            turn = torch.tensor(turn, dtype=torch.float32, device=self.values.device)
            wp.to_torch(self.set.turn)[rows, slot] = turn / turn.norm()
        if "on" in given:
            if not isinstance(given["on"], bool):
                raise ValueError("on must be true or false")
            wp.to_torch(self.set.on)[rows, slot] = given["on"]

    def move(self, held, dt):
        if self.behaviors:
            wp.launch(carry_on, (self.shape[0], len(self.moves)), inputs=[self.set, self.moves, held, dt], device=self.device)

    def measure(self, body_q, tick, ahead, dt, body=None, out=None):
        """Clearance of every link and zone. `ahead` is 1 inside a physics step, whose tick is counted afterwards.

        `body` is where the human is thought to be, if that is not where they are.
        """
        wp.launch(measure_clearance, self.shape, inputs=[body_q, self.links, self.set, self.body if body is None else body, tick, ahead, dt], outputs=[self.clearance_wp if out is None else out], device=self.device)

    def details(self, body_q, body=None, clearance=None):
        """Direction, point on the link, point on the zone, and the zone's velocity there, for every link."""
        out = [wp.empty(self.shape, dtype=wp.vec3, device=self.device) for _ in range(4)]
        shown, clearance = self.body if body is None else body, self.clearance_wp if clearance is None else clearance
        wp.launch(measure_details, self.shape, inputs=[body_q, self.links, self.set, shown, clearance], outputs=out, device=self.device)
        return [wp.to_torch(v) for v in out]

    def planes(self, body_q, tick, dt, body=None):
        """Clearance, direction, point on the link and velocity of every flat limit."""
        shape = (self.shape[0], len(self.plane_link), self.shape[2])
        out = [wp.empty(shape, dtype=kind, device=self.device) for kind in (float, wp.vec3, wp.vec3, wp.vec3)]
        inputs = [body_q, self.links, self.owner, self.set, self.body if body is None else body, tick, dt, self.per_capsule]
        wp.launch(find_planes, (shape[0], len(self.owner), shape[2]), inputs=inputs, outputs=out, device=self.device)
        return [wp.to_torch(v) for v in out]

    def find_blocked(self, points):
        wp.launch(find_blocked, len(points), inputs=[wp.from_torch(points, dtype=wp.vec3), self.set, self.always], outputs=[self.blocked_wp], device=self.device)
        return self.blocked >= 0


class ZoneView:
    """What a zone behavior can read and change. One row per environment."""

    def __init__(self, zones, slot):
        self.slot = slot
        view = lambda array: wp.to_torch(array)[:, slot]
        self.position, self.margin = zones.values[:, slot, 3:6], zones.values[:, slot, 6]
        self.orientation, self.velocity, self.spin, self.on = (view(a) for a in (zones.set.turn, zones.set.velocity, zones.set.spin, zones.set.on))
