"""The distance that a robot needs to stop before it reaches a person. See docs/interfaces/zones.md."""

import warp as wp

from hrisim.simulator.objects import Body
from hrisim.simulator.zones import KEEP_OUT, NOT_VALID, LinkShapes, ZoneSet, critical_share, zone_distance, zone_outward, zone_pose, zone_velocity

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

MEASURED = -1.0  # instead of a speed that the person is assumed to have: their real one counts


@wp.struct
class Brakes:
    chain: wp.array2d(dtype=int)  # link, step on the way to the base: the body that the next joint moves, -1 after the last
    parent: wp.array(dtype=int)  # for each body: the one on the other side of that joint, or -1
    center: wp.array(dtype=wp.vec3)  # of mass, for each body
    deceleration: float  # of every joint, in rad/s²
    drives: bool  # then only the base counts, which brakes in four directions
    braking: wp.vec4
    reaction: float  # seconds until it brakes
    # What each joint adds to the motion of everything further out, per environment and body, written at every step:
    turning: wp.array2d(dtype=wp.vec3)
    shift: wp.array2d(dtype=wp.vec3)  # the velocity where the room has its origin
    stops: wp.array2d(dtype=float)  # seconds to brake


@wp.func
def velocity(body_q: wp.array2d(dtype=wp.transform), body_qd: wp.array2d(dtype=wp.spatial_vector), center: wp.array(dtype=wp.vec3), env: int, body: int, point: wp.vec3) -> wp.vec3:
    """Of a point that moves along with a body. Newton gives the velocity of the body's center of mass."""
    if body < 0:
        return wp.vec3()
    lever = point - wp.transform_point(body_q[env, body], center[body])
    return wp.spatial_top(body_qd[env, body]) + wp.cross(wp.spatial_bottom(body_qd[env, body]), lever)


@wp.func
def base_to_stop(
    body_q: wp.array2d(dtype=wp.transform), body_qd: wp.array2d(dtype=wp.spatial_vector), brakes: Brakes, env: int, point: wp.vec3, toward: wp.vec3,
) -> wp.vec2:  # fmt: skip
    """For robots that follow a body velocity. shortcut: nothing else moves on them, add their joints when one carries an arm. They brake in four directions: forward, sideways, up and turning."""
    up, origin = wp.vec3(0.0, 0.0, 1.0), wp.transform_get_translation(body_q[env, 0])
    ahead = wp.quat_rotate(wp.transform_get_rotation(body_q[env, 0]), wp.vec3(1.0, 0.0, 0.0))
    ahead = wp.normalize(wp.vec3(ahead[0], ahead[1], 0.0))  # level, whatever the tilt
    moving, around = velocity(body_q, body_qd, brakes.center, env, 0, origin), wp.cross(up, point - origin)
    axes = wp.matrix_from_rows(ahead, wp.cross(up, ahead), up, around)
    way, time, travelled, turned = float(0.0), float(0.0), float(0.0), float(0.0)
    for k in range(4):
        if brakes.braking[k] <= 0.0:
            continue  # it cannot move that way, apart from shaking
        speed = wp.dot(moving, axes[k])
        if k == 3:
            speed = wp.spatial_bottom(body_qd[env, 0])[2]
        stops = wp.abs(speed) / brakes.braking[k]
        lasts = brakes.reaction + 0.5 * stops
        way += wp.max(wp.dot(axes[k], toward) * speed, 0.0) * lasts
        time = wp.max(time, stops)
        if k == 3:
            turned = wp.abs(speed) * lasts
        else:
            travelled += wp.abs(speed) * lasts
    return wp.vec2(way + turned * (travelled + 0.5 * turned * wp.length(around)), brakes.reaction + time)


@wp.kernel
def _find_joints(body_q: wp.array2d(dtype=wp.transform), body_qd: wp.array2d(dtype=wp.spatial_vector), brakes: Brakes):
    """What one joint adds to the motion is the difference between the bodies on its two sides."""
    env, body = wp.tid()
    parent, here = brakes.parent[body], wp.transform_get_translation(body_q[env, body])
    adds = velocity(body_q, body_qd, brakes.center, env, body, here) - velocity(body_q, body_qd, brakes.center, env, parent, here)  # above 0 only if it slides
    turning = wp.spatial_bottom(body_qd[env, body])
    if parent >= 0:
        turning -= wp.spatial_bottom(body_qd[env, parent])
    brakes.turning[env, body] = turning
    brakes.shift[env, body] = adds - wp.cross(turning, here)
    brakes.stops[env, body] = wp.max(wp.length(turning), wp.length(adds)) / brakes.deceleration


@wp.func
def joints_to_stop(brakes: Brakes, env: int, link: int, point: wp.vec3, toward: wp.vec3) -> wp.vec2:
    """For arms. Goes from the link to the base, joint by joint."""
    way, time, bend, beyond = float(0.0), float(0.0), float(0.0), float(0.0)
    for i in range(brakes.chain.shape[1]):
        body = brakes.chain[link, i]
        if body < 0:
            break
        turning, stops = brakes.turning[env, body], brakes.stops[env, body]
        adds = brakes.shift[env, body] + wp.cross(turning, point)
        lasts = brakes.reaction + 0.5 * stops
        way += wp.max(wp.dot(adds, toward), 0.0) * lasts
        time = wp.max(time, stops)
        # This joint turns its own path, and those of all joints further out, which came before it here.
        path = wp.length(adds) * lasts
        bend += wp.length(turning) * lasts * (beyond + 0.5 * path)
        beyond += path
    return wp.vec2(way + bend, brakes.reaction + time)


@wp.func
def to_stop(
    body_q: wp.array2d(dtype=wp.transform), body_qd: wp.array2d(dtype=wp.spatial_vector), brakes: Brakes, env: int, link: int, point: wp.vec3,
    toward: wp.vec3,
) -> wp.vec2:  # fmt: skip
    """How far this point of a link may still move toward something, and the seconds until the robot stands.

    Joints, or directions, stop at different times. One that brings the link closer can outlast one that takes it away,
    so only the first kind counts. The point moves on a curve and may turn toward the person on it. The last part of
    each distance is the most that this can add.
    """
    if brakes.drives:
        return base_to_stop(body_q, body_qd, brakes, env, point, toward)
    return joints_to_stop(brakes, env, link, point, toward)


@wp.kernel
def _take_off(
    body_q: wp.array2d(dtype=wp.transform), body_qd: wp.array2d(dtype=wp.spatial_vector), links: LinkShapes, zones: ZoneSet, body: Body,
    brakes: Brakes, slots: wp.array(dtype=int), person: wp.array(dtype=float), clearance: wp.array3d(dtype=float),
):  # fmt: skip
    """Replace the clearance by what is left after the distance needed to stop.

    Both ends of a link count too: they can be further away than its nearest point, but faster.
    """
    env, link, k = wp.tid()
    slot = slots[k]
    if clearance[env, link, slot] >= NOT_VALID:
        return
    pose = zone_pose(zones, body, env, slot)
    link_pose = body_q[env, links.body[link]]
    to_zone = wp.transform_inverse(pose) * link_pose
    kind, size = zones.kind[slot], zones.size[env, slot]
    low = float(NOT_VALID)
    for c in range(links.first[link], links.first[link + 1]):
        a, b = wp.transform_point(to_zone, links.a[c]), wp.transform_point(to_zone, links.b[c])
        share = critical_share(kind, KEEP_OUT, size, a, b)
        for i in range(3):
            at = a + share * (b - a)
            if i == 1:
                at = 1.0 * a
            if i == 2:
                at = 1.0 * b
            away, room = zone_outward(kind, size, at), zone_distance(kind, size, at)
            outward = wp.transform_vector(pose, away)
            robot = to_stop(body_q, body_qd, brakes, env, link, wp.transform_point(pose, at - links.radius[c] * away), -outward)
            speed = person[k]
            if speed == MEASURED:
                speed = wp.max(wp.dot(zone_velocity(zones, body, env, slot, wp.transform_point(pose, at - room * away)), outward), 0.0)
            low = wp.min(low, room - links.radius[c] - robot[0] - speed * robot[1])
    clearance[env, link, slot] = low - zones.margin[env, slot]


class Separation:
    """Makes the margin of some zones depend on how fast the robot and the person are. All other zones stay as they are."""

    def __init__(self, section, zones, physics, robot, reaction, deceleration, device):
        """section: the zones of the config. reaction: seconds. deceleration: of the joints."""
        asked = [zone.separation for zone in section.items for _ in zone.names]  # one for each slot in use
        ints, floats = (lambda values, kind=kind: wp.array(values, dtype=kind, device=device) for kind in (int, float))
        chosen = [slot for slot, wish in enumerate(asked) if wish]
        self.zones, self.device, self.slots = zones, device, ints(chosen or [0])
        self.person = floats([MEASURED if asked[slot].person_speed is None else asked[slot].person_speed for slot in chosen] or [0.0])
        self.resume = floats([wish.resume_distance if wish else 0.0 for wish in asked] + [0.0] * (section.capacity - len(asked)))
        self.used = bool(chosen)
        before = dict(zip(physics.model.joint_child.numpy().tolist(), physics.model.joint_parent.numpy().tolist()))
        chains = []
        for link in robot.links:
            chain, body = [], physics.body_names.index(link.body)
            while body >= 0:
                chain.append(body)
                body = before[body]
            chains.append(chain)
        longest = max(len(chain) for chain in chains)
        bodies, n = len(physics.body_names), physics.n
        self.brakes = Brakes()
        self.brakes.chain = ints([chain + [-1] * (longest - len(chain)) for chain in chains])
        self.brakes.parent = ints([before[body] for body in range(bodies)])
        self.brakes.turning, self.brakes.shift = (wp.zeros((n, bodies), dtype=wp.vec3, device=device) for _ in range(2))
        self.brakes.stops = wp.zeros((n, bodies), dtype=float, device=device)
        self.brakes.center = wp.clone(physics.model.body_com[:bodies])
        self.brakes.deceleration, self.brakes.drives = deceleration, robot.driving is not None
        self.brakes.braking = wp.vec4(*(robot.driving.braking if robot.driving else [0.0] * 4))
        self.brakes.reaction = reaction + physics.dt + robot.lag  # the monitor sees what happens in a step only after it

    def take_off(self, body_q, body_qd, body, clearance):
        """Call it after `zones.measure`, with the same arrays. body: where the person is, or was last seen."""
        if self.used:
            if not self.brakes.drives:
                wp.launch(_find_joints, self.brakes.stops.shape, inputs=[body_q, body_qd, self.brakes], device=self.device)
            size = self.zones.shape[0], self.zones.shape[1], len(self.slots)
            inputs = [body_q, body_qd, self.zones.links, self.zones.set, body, self.brakes, self.slots, self.person]
            wp.launch(_take_off, size, inputs=inputs, outputs=[clearance], device=self.device)
