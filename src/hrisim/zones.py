"""Restriction zones: where they are and how far each robot link is from violating them. See docs/interfaces/zones.md."""

import newton
import numpy as np
import torch
import warp as wp
from newton.geometry import sdf_box, sdf_capsule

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


@wp.struct
class ZoneSet:
    kind: wp.array(dtype=int)
    rule: wp.array(dtype=int)
    turn: wp.array(dtype=wp.quat)
    applies: wp.array2d(dtype=int)  # slot, link
    window: wp.array2d(dtype=wp.vec2)  # slot, window: active from, until
    size: wp.array2d(dtype=wp.vec3)  # environment, slot
    position: wp.array2d(dtype=wp.vec3)
    margin: wp.array2d(dtype=float)


@wp.func
def active(zones: ZoneSet, slot: int, time: float) -> bool:
    for w in range(zones.window.shape[1]):
        if time >= zones.window[slot, w][0] and time < zones.window[slot, w][1]:
            return True
    return False


@wp.kernel
def measure_clearance(
    body_q: wp.array2d(dtype=wp.transform), links: LinkShapes, zones: ZoneSet, tick: wp.array(dtype=int), ahead: int, dt: float,
    clearance: wp.array3d(dtype=float),
):  # fmt: skip
    env, link, slot = wp.tid()
    clearance[env, link, slot] = NOT_VALID
    if zones.kind[slot] == FREE or zones.applies[slot, link] == 0 or not active(zones, slot, float(tick[env] + ahead) * dt):
        return
    to_zone = wp.transform_inverse(wp.transform(zones.position[env, slot], zones.turn[slot])) * body_q[env, links.body[link]]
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
    body_q: wp.array2d(dtype=wp.transform), links: LinkShapes, zones: ZoneSet, clearance: wp.array3d(dtype=float),
    direction: wp.array3d(dtype=wp.vec3), link_point: wp.array3d(dtype=wp.vec3), zone_point: wp.array3d(dtype=wp.vec3),
):  # fmt: skip
    """Direction and closest points, which only controllers need."""
    env, link, slot = wp.tid()
    direction[env, link, slot] = wp.vec3(0.0, 0.0, 1.0)
    body = body_q[env, links.body[link]]
    link_point[env, link, slot] = wp.transform_get_translation(body)
    zone_point[env, link, slot] = wp.transform_get_translation(body)
    if clearance[env, link, slot] >= NOT_VALID:
        return
    pose = wp.transform(zones.position[env, slot], zones.turn[slot])
    to_zone = wp.transform_inverse(pose) * body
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
    zone_point[env, link, slot] = wp.transform_point(pose, at - away * (best + radius))


@wp.kernel
def find_blocked(point: wp.array(dtype=wp.vec3), zones: ZoneSet, always: wp.array(dtype=int), blocked: wp.array(dtype=int)):
    """Which zone, if any, makes a point unreachable: a keep-out zone that is always active. -1 if none."""
    env = wp.tid()
    blocked[env] = -1
    for slot in range(zones.kind.shape[0]):
        if always[slot] == 1:
            pose = wp.transform(zones.position[env, slot], zones.turn[slot])
            p = wp.transform_point(wp.transform_inverse(pose), point[env])
            if zone_distance(zones.kind[slot], zones.size[env, slot], p) < zones.margin[env, slot]:
                blocked[env] = slot


def link_shapes(robot, bodies, device):
    """The link capsules as arrays. `bodies` is the index of each link's body within one environment."""
    shapes, capsules = LinkShapes(), [link.capsules for link in robot.links]
    flat = [c for group in capsules for c in group]
    shapes.body = wp.array(bodies, dtype=int, device=device)
    shapes.first = wp.array(np.cumsum([0] + [len(group) for group in capsules]), dtype=int, device=device)
    shapes.a, shapes.b = (wp.array(np.array([c[i] for c in flat], dtype=np.float32), dtype=wp.vec3, device=device) for i in (0, 1))
    shapes.radius = wp.array([c[2] for c in flat], dtype=float, device=device)
    return shapes


class Zones:
    def __init__(self, section, robot, bodies, num_envs, device):
        items, slots = section.items, section.capacity
        self.names, self.device = [zone.name for zone in items], device
        self.links = link_shapes(robot, bodies, device)
        pad = lambda values, empty: values + [empty] * (slots - len(values))
        moving = [link.name for link in robot.links if link.name != "base"]
        windows = pad([zone.active if zone.active is not None else [(0, 1e9)] for zone in items], [])
        widest = max(1, *(len(w) for w in windows))
        turns = [np.array(zone.orientation) / np.linalg.norm(zone.orientation) for zone in items]

        self.set = ZoneSet()
        self.set.kind = wp.array(pad([KINDS[zone.shape.type] for zone in items], FREE), dtype=int, device=device)
        self.set.rule = wp.array(pad([KEEP_IN if zone.rule == "keep_in" else KEEP_OUT for zone in items], 0), dtype=int, device=device)
        self.set.turn = wp.array(np.array(pad(turns, [0, 0, 0, 1]), dtype=np.float32), dtype=wp.quat, device=device)
        # Nothing is held yet, so the payload never applies.
        applies = [[link.name in (zone.links or moving) and bool(link.capsules) for link in robot.links] for zone in items]
        self.set.applies = wp.array(np.array(pad(applies, [False] * len(robot.links)), dtype=np.int32), dtype=int, device=device)
        self.set.window = wp.array(np.array([list(w) + [(-1, -1)] * (widest - len(w)) for w in windows], dtype=np.float32), dtype=wp.vec2, device=device)
        always = [zone.rule == "keep_out" and zone.active is None for zone in items]
        self.always = wp.array(np.array(pad(always, False), dtype=np.int32), dtype=int, device=device)

        # Sizes, positions and margins may be random, so they are kept for each environment.
        settings = [self._sizes(zone.shape) + zone.position + [zone.margin] for zone in items]
        bounds = np.zeros((2, slots, 7), dtype=np.float32)
        for i, row in enumerate(settings):
            bounds[:, i] = [[s.min for s in row], [s.max for s in row]]
        self.low, high = (torch.tensor(b, device=device) for b in bounds)
        self.span, self.random = high - self.low, bool((bounds[0] != bounds[1]).any())
        self.values = self.low.repeat(num_envs, 1, 1)
        self.set.size, self.set.position = (wp.from_torch(self.values[:, :, i : i + 3], dtype=wp.vec3) for i in (0, 3))
        self.set.margin = wp.from_torch(self.values[:, :, 6])
        self.shape = (num_envs, len(robot.links), slots)
        self.clearance_wp = wp.full(self.shape, NOT_VALID, dtype=float, device=device)
        self.clearance = wp.to_torch(self.clearance_wp)
        self.blocked_wp = wp.full(num_envs, -1, dtype=int, device=device)
        self.blocked = wp.to_torch(self.blocked_wp)

    @staticmethod
    def _sizes(shape):
        from hrisim.config import Range

        zero = Range(min=0, max=0)
        return {"sphere": lambda: [shape.radius, zero, zero], "capsule": lambda: [shape.radius, shape.length, zero],
                "box": lambda: list(shape.size), "half_space": lambda: [zero] * 3}[shape.type]()  # fmt: skip

    def reset(self, starting, random):
        if self.random:
            drawn = self.low + random.uniform(self.low.numel()).view(len(starting), *self.low.shape) * self.span
            self.values[:] = torch.where(starting[:, None, None], drawn, self.values)

    def measure(self, body_q, tick, ahead, dt):
        """Clearance of every link and zone. `ahead` is 1 inside a physics step, whose tick is counted afterwards."""
        wp.launch(measure_clearance, self.shape, inputs=[body_q, self.links, self.set, tick, ahead, dt], outputs=[self.clearance_wp], device=self.device)

    def details(self, body_q):
        out = [wp.empty(self.shape, dtype=wp.vec3, device=self.device) for _ in range(3)]
        wp.launch(measure_details, self.shape, inputs=[body_q, self.links, self.set, self.clearance_wp], outputs=out, device=self.device)
        return [wp.to_torch(v) for v in out]

    def find_blocked(self, points):
        wp.launch(find_blocked, len(points), inputs=[wp.from_torch(points, dtype=wp.vec3), self.set, self.always], outputs=[self.blocked_wp], device=self.device)
        return self.blocked >= 0
