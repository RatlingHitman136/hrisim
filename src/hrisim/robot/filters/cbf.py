from functools import cache

import torch
import warp as wp
from pydantic import Field

from hrisim.config import Params
from hrisim.robot.filters.base import Filter, Filtered
from hrisim.robot.filters.solver import Solver, speeds

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster


@cache
def limits_kernel(joints):
    Speeds = speeds(joints)

    @wp.kernel(enable_backward=False, module="unique")
    def _limits(
        link: wp.array(dtype=int), valid: wp.array3d(dtype=bool), clearance: wp.array3d(dtype=float), direction: wp.array3d(dtype=wp.vec3),
        point: wp.array3d(dtype=wp.vec3), velocity: wp.array3d(dtype=wp.vec3), origin: wp.array2d(dtype=wp.vec3),
        jacobian: wp.array4d(dtype=float), rate: float, buffer: float, rows: wp.array2d(dtype=Speeds), least: wp.array2d(dtype=float),
    ):  # fmt: skip
        """For every flat limit: how fast its clearance grows with each joint's speed, and how fast it has to grow at least."""
        env, p, slot = wp.tid()
        at = p * clearance.shape[2] + slot
        least[env, at] = -1.0e9
        if not valid[env, p, slot]:
            return
        away = direction[env, p, slot]
        turn = wp.cross(point[env, p, slot] - origin[env, link[p]], away)
        row = Speeds()
        for j in range(joints):
            for k in range(3):
                row[j] += away[k] * jacobian[env, link[p], k, j] + turn[k] * jacobian[env, link[p], 3 + k, j]
        size = wp.max(wp.length(row), 1.0e-6)
        rows[env, at] = row / size
        least[env, at] = (wp.dot(away, velocity[env, p, slot]) - rate * (clearance[env, p, slot] - buffer)) / size

    return _limits


class CBF(Filter):
    """A control barrier function filter: the closer a link is to a zone, the slower it may approach.

    Clearance may shrink by at most `approach_rate` times what is left, per second. The filter returns the joint speeds
    closest to the wanted ones that respect this for every link and zone. It counts the zone's own motion.
    """

    groups = ("zones", "model")

    class Params(Params):
        approach_rate: float = Field(5.0, gt=0)  # 1/s. Low is cautious, high allows closer and faster motion
        buffer: float = Field(0.005, ge=0)  # meters kept free in addition, because motors follow a command slightly late

    def __init__(self, context, params):
        super().__init__(context, params)
        robot, self.solver = context.robot, None
        self.fastest, self.lower, self.upper = (torch.tensor(v, device=context.device) for v in (robot.max_velocity, robot.lower, robot.upper))

    def apply(self, observation, command):
        # All flat limits count, not only the nearest one of each link. Otherwise the command would jump when that changes.
        planes, model = observation.zones.planes, observation.model
        if self.solver is None:
            (envs, joints), limits = command.shape, planes.clearance[0].numel()
            self.solver, self.limits = Solver(envs, limits, joints, command.device), limits_kernel(joints)
            self.rows = wp.zeros((envs, limits), dtype=speeds(joints), device=self.solver.device)
            self.least = wp.zeros((envs, limits), dtype=float, device=self.solver.device)
        vectors = [wp.from_torch(v.contiguous(), dtype=wp.vec3) for v in (planes.direction, planes.link_point, planes.velocity, model.link_position)]
        values = [wp.from_torch(v.contiguous()) for v in (planes.link.int(), planes.valid, planes.clearance)]
        inputs = [*values, *vectors, wp.from_torch(model.link_jacobian.contiguous()), self.params.approach_rate, self.params.buffer]
        wp.launch(self.limits, planes.clearance.shape, inputs=inputs, outputs=[self.rows, self.least], device=self.solver.device)
        # A joint at its end stop cannot move further, so the filter must not count on it.
        joints, rate = observation.robot.joint_position, self.params.approach_rate
        low = (rate * (self.lower - joints)).clamp(-self.fastest, self.fastest)
        high = (rate * (self.upper - joints)).clamp(-self.fastest, self.fastest)
        speed, possible = self.solver(self.rows, self.least, command, low, high)
        safe = torch.where(possible[:, None], speed, 0.0)
        return Filtered(safe, ((safe - command).abs() > 1e-4).any(1), ~possible)
