from functools import cache

import torch
import warp as wp
from pydantic import Field

from hrisim.config import Params
from hrisim.robot.filters.base import Filter, Filtered
from hrisim.robot.filters.solver import Solver, speeds

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster


# How far the limits of zones that move, and of those that stand still, give way per unit of effort. Small, so only in need,
# and so different that nobody who walks at a robot can push it into a zone that stands still.
YIELDS, HARDLY = 0.01, 0.0001


@cache
def limits_kernel(joints, yielding=False):
    """yielding: whether the command gets two more values at its end, the efforts to make both kinds of limits give way."""
    Speeds = speeds(joints + 2 * int(yielding))

    @wp.kernel(enable_backward=False, module="unique")
    def _limits(
        link: wp.array(dtype=int), valid: wp.array3d(dtype=bool), clearance: wp.array3d(dtype=float), direction: wp.array3d(dtype=wp.vec3),
        point: wp.array3d(dtype=wp.vec3), velocity: wp.array3d(dtype=wp.vec3), origin: wp.array2d(dtype=wp.vec3),
        jacobian: wp.array4d(dtype=float), rate: float, buffer: float, rows: wp.array2d(dtype=Speeds), least: wp.array2d(dtype=float),
    ):  # fmt: skip
        """For every flat limit: how fast its clearance grows with each part of the command, and how fast it has to grow at least."""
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
        if yielding:
            if wp.length(velocity[env, p, slot]) > 1.0e-3:
                row[joints] = YIELDS
            else:
                row[joints + 1] = HARDLY
        size = wp.max(wp.length(row), 1.0e-6)
        rows[env, at] = row / size
        least[env, at] = (wp.dot(away, velocity[env, p, slot]) - rate * (clearance[env, p, slot] - buffer)) / size

    return _limits


class CBF(Filter):
    """A control barrier function filter: the closer a link is to a zone, the slower it may approach.

    Clearance may shrink by at most `approach_rate` times what is left, per second. The filter returns the command closest
    to the wanted one that respects this for every link and zone. It counts the zone's own motion.

    For robots that drive, the rate is limited by how fast they can change their speed. Where no command is safe, an arm stands
    still, but a robot that drives gets out of the way as well as it can.
    """

    accepts = ("joint_velocity", "body_velocity")
    returns = None  # the kind that it got
    groups = ("zones", "model")
    fixed_margins = True

    class Params(Params):
        approach_rate: float = Field(5.0, gt=0)  # 1/s. Low is cautious, high allows closer and faster motion
        buffer: float = Field(0.005, ge=0)  # meters kept free in addition, because motors follow a command slightly late

    def __init__(self, context, params):
        super().__init__(context, params)
        robot, self.solver, self.rate = context.robot, None, params.approach_rate
        self.fastest, self.lower, self.upper = (torch.tensor(v, device=context.device) for v in (robot.max_velocity, robot.lower, robot.upper))
        self.driving = robot.driving if not robot.fixed_base else None
        if self.driving:
            # At this rate, neither slowing down before a zone nor getting away from one takes more than the robot can do.
            self.rate = min(self.rate, 1 / self.driving.change_time)
            self.fastest, self.giving = (torch.tensor(v, dtype=torch.float32, device=context.device) for v in (self.driving.top_speed, (YIELDS, HARDLY)))

    def apply(self, observation, command):
        # All flat limits count, not only the nearest one of each link. Otherwise the command would jump when that changes.
        planes, model = observation.zones.planes, observation.model
        if self.solver is None:
            (envs, joints), limits, yielding = command.shape, planes.clearance[0].numel(), self.driving is not None
            self.solver, self.limits = Solver(envs, limits, joints + 2 * yielding, command.device), limits_kernel(joints, yielding)
            self.rows = wp.zeros((envs, limits), dtype=self.solver.kind, device=self.solver.device)
            self.least = wp.zeros((envs, limits), dtype=float, device=self.solver.device)
        vectors = [wp.from_torch(v.contiguous(), dtype=wp.vec3) for v in (planes.direction, planes.link_point, planes.velocity, model.link_position)]
        values = [wp.from_torch(v.contiguous()) for v in (planes.link.int(), planes.valid, planes.clearance)]
        inputs = [*values, *vectors, wp.from_torch(model.link_jacobian.contiguous()), self.rate, self.params.buffer]
        wp.launch(self.limits, planes.clearance.shape, inputs=inputs, outputs=[self.rows, self.least], device=self.solver.device)
        if self.driving:
            efforts = lambda most: command.new_full((len(command), 2), most)
            low, high = (torch.cat([sign * self.fastest.expand(command.shape), efforts(most)], 1) for sign, most in ((-1, 0.0), (1, 1e6)))
            speed, _ = self.solver(self.rows, self.least, torch.cat([command, efforts(0.0)], 1), low, high)
            safe, possible = speed[:, :-2], (speed[:, -2:] * self.giving < 0.005).all(1)  # m/s
        else:  # a joint at its end stop cannot move further, so the filter must not count on it
            joints = observation.robot.joint_position
            low = (self.rate * (self.lower - joints)).clamp(-self.fastest, self.fastest)
            high = (self.rate * (self.upper - joints)).clamp(-self.fastest, self.fastest)
            speed, possible = self.solver(self.rows, self.least, command, low, high)
            safe = torch.where(possible[:, None], speed, 0.0)
        return Filtered(safe, ((safe - command).abs() > 1e-4).any(1), ~possible)
