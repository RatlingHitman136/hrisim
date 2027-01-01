"""How hard the robot hits the person: an estimate for the moment in which they meet. See docs/interfaces/metrics.md#contact-with-the-person."""

import torch
import warp as wp

from hrisim.config import HUMAN_LINKS
from hrisim.simulator.objects import Body
from hrisim.simulator.separation import velocity
from hrisim.simulator.zones import LinkShapes, unheld

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

UNKNOWN = -1.0
FIRST = {"touching": 0, "any": 0, "holds": 0, "speed": UNKNOWN, "force": UNKNOWN, "part": -1, "over": 0, "unjudged": 0}  # at the start of an episode


@wp.struct
class Hits:
    """The contacts of an episode so far. One row per environment."""

    touching: wp.array3d(dtype=int)  # N x links x body parts: which pairs touched after the last step
    any: wp.array(dtype=int)  # whether any of them did
    holds: wp.array(dtype=int)  # whether the robot held an object after the last step
    speed: wp.array(dtype=float)  # the highest one, UNKNOWN without contact
    force: wp.array(dtype=float)  # the highest one, UNKNOWN if none could be calculated
    part: wp.array(dtype=int)  # that had the highest force, or else was touched first
    over: wp.array(dtype=int)  # whether any contact was over the limit
    unjudged: wp.array(dtype=int)  # whether the limit of any contact is not known


@wp.func
def impact(speed: float, robot: float, person: float, stiffness: float) -> float:
    """The highest force while two masses (kg) meet with a spring (N/m) between them."""
    return speed * wp.sqrt(stiffness / (1.0 / robot + 1.0 / person))


@wp.kernel
def _look(
    held: wp.array(dtype=bool), separation: wp.array(dtype=float), body_q: wp.array2d(dtype=wp.transform), body_qd: wp.array2d(dtype=wp.spatial_vector),
    center: wp.array(dtype=wp.vec3), links: LinkShapes, body: Body, radius: wp.array2d(dtype=float), length: wp.array2d(dtype=float),
    mass: wp.array(dtype=float), stiffness: wp.array(dtype=float), limit: wp.array(dtype=float), robot: float, carried: float, hits: Hits,
):  # fmt: skip
    """Every pair of robot link and body part counts when it meets, and again only after it was apart."""
    env = wp.tid()
    if held[env]:
        return
    holds = int(links.payload >= 0 and links.held[env])
    gripped = holds == 1 and hits.holds[env] == 0
    hits.holds[env] = holds
    if separation[env] > 0.0 and hits.any[env] == 0:
        return  # nearly always, so the search below costs nothing
    hits.any[env] = int(separation[env] <= 0.0)
    moving = robot + float(holds) * carried
    for link in range(links.body.shape[0]):
        of = links.body[link]
        for i in range(radius.shape[1]):
            low, speed = float(0.0), float(UNKNOWN)
            half = wp.quat_rotate(body.orientation[env, i], wp.vec3(0.0, 0.0, 0.5 * length[env, i]))
            p, q = body.position[env, i] - half, body.position[env, i] + half
            for c in range(links.first[link], links.first[link + 1]):
                if unheld(links, env, link):
                    continue
                a, b = wp.transform_point(body_q[env, of], links.a[c]), wp.transform_point(body_q[env, of], links.b[c])
                found = wp.closest_point_edge_edge(a, b, p, q, 1.0e-6)
                gap = found[2] - links.radius[c] - radius[env, i]
                if gap > low:
                    continue
                low = gap
                here, there = a + found[0] * (b - a), p + found[1] * (q - p)
                toward = wp.normalize(there - here)  # the person
                touch = there - radius[env, i] * toward
                person = body.linear[env, i] + wp.cross(body.angular[env, i], touch - body.position[env, i])
                speed = wp.max(wp.dot(velocity(body_q, body_qd, center, env, of, touch) - person, toward), 0.0)
            before = hits.touching[env, link, i]
            hits.touching[env, link, i] = int(speed >= 0.0)
            if speed < 0.0 or before == 1:
                continue
            if gripped and link == links.payload:
                continue  # it touched the person already before it belonged to the robot
            hits.speed[env] = wp.max(hits.speed[env], speed)
            force = float(UNKNOWN)
            if stiffness[i] > 0.0:
                force = impact(speed, moving, mass[i], stiffness[i])
            if hits.part[env] < 0 or force > hits.force[env]:
                hits.part[env] = i
            hits.force[env] = wp.max(hits.force[env], force)
            if limit[i] <= 0.0:
                hits.unjudged[env] = 1
            elif force > limit[i]:
                hits.over[env] = 1


class Contact:
    """Watches where and how fast the robot touches the person."""

    def __init__(self, parts, human, links, physics, robot, carried, device):
        """parts: the `body_parts` of the config. links: the robot's shapes. carried: mass of the object that can be held, in kg."""
        self.human, self.links, self.physics, self.device = human, links, physics, device
        known = [parts.get(name.removeprefix("left_").removeprefix("right_")) for name in HUMAN_LINKS]
        floats = lambda values: wp.array([float(v) for v in values], dtype=float, device=device)
        mass, stiffness = floats([part.mass if part else 0 for part in known]), floats([part.stiffness if part else 0 for part in known])
        limit = floats([part.limit or 0 if part else 0 for part in known])
        bodies = physics.model.body_count // physics.n
        still = {link.body for link in robot.links if link.still}
        moving = sum(m for name, m in zip(physics.body_names, physics.model.body_mass.numpy()) if name not in still)
        self.values = [mass, stiffness, limit, float(moving) / 2, carried]  # half of the moving mass counts, as in ISO/TS 15066
        self.center = wp.clone(physics.model.body_com[:bodies])
        self.hits = Hits()
        for name in FIRST:
            shape = (physics.n, links.body.shape[0], len(HUMAN_LINKS)) if name == "touching" else physics.n
            setattr(self.hits, name, wp.zeros(shape, dtype=float if name in ("speed", "force") else int, device=device))
        self.found = {name: wp.to_torch(getattr(self.hits, name)) for name in FIRST}

    def start(self, starting):
        for name, first in FIRST.items():
            self.found[name].masked_fill_(starting[:, None, None] if name == "touching" else starting, first)

    def look(self, held):
        """After every physics step, inside the recorded loop, once the separation is known."""
        h, p = self.human, self.physics
        shapes = [wp.from_torch(h.radius), wp.from_torch(h.length)]
        inputs = [held, h.separation_wp, p.next_body_q_wp, p.next_body_qd_wp, self.center, self.links, h.body, *shapes, *self.values]
        wp.launch(_look, p.n, inputs=inputs, outputs=[self.hits], device=self.device)

    def columns(self):
        """Speed, force, body part, and 1 or 0 for over the limit or not. NaN where it is not known."""
        f, nothing = self.found, torch.full_like(self.found["speed"], float("nan"))
        known = lambda name: torch.where(f[name] < 0, nothing, f[name].float())
        # One that was over the limit is enough. That none was is only known if all could be judged.
        judged = (f["part"] >= 0) & ((f["over"] > 0) | (f["unjudged"] == 0))
        return [known("speed"), known("force"), known("part"), torch.where(judged, f["over"].float(), nothing)]
