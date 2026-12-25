import math

import torch
from pydantic import Field

from hrisim.config import Params
from hrisim.scenario.tasks.base import Object, Task

# The target steps, see docs/interfaces/task.md
ABOVE, DOWN, CLOSE, LIFT, CARRY, LOWER, OPEN = range(7)
GRIPPER = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
CANDIDATES = 16  # goals drawn at once. With the default area, all 16 are too close in fewer than 1 in a million draws


def turn_around_z(angle):
    return torch.stack([torch.zeros_like(angle), torch.zeros_like(angle), torch.sin(angle / 2), torch.cos(angle / 2)], -1)


def multiply(a, b):
    """Product of two quaternions (x, y, z, w)."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)  # fmt: skip


class PickAndPlace(Task):
    """Move a cube from one random place on the table to another."""

    needs = ("end_effector", "fixed_base", "gripper")

    class Params(Params):
        size: float = Field(0.05, gt=0.01, lt=0.07)  # side of the cube in meters. It has to fit between the fingers
        mass: float = Field(0.1, gt=0)  # kg
        friction: float = Field(1.0, gt=0)
        area: tuple[float, float, float, float] = (0.35, 0.65, -0.3, 0.3)  # where cube and goal can be: x from, to, y from, to
        min_distance: float = Field(0.15, ge=0)  # between the cube and the goal, in meters
        tolerance: float = Field(0.02, gt=0)  # how close to the goal the cube must end up, in meters
        step_tolerance: float = Field(0.01, gt=0)  # how close the end effector must get before the next target step
        lift: float = Field(0.15, gt=0)  # height above the table while moving, in meters
        grip_s: float = Field(0.2, ge=0)  # how long to keep squeezing before lifting
        drop_s: float = Field(0.1, gt=0)  # losing the cube for this long while carrying it is a failure

    @classmethod
    def objects(cls, params):
        return [Object("cube", (params.size,) * 3, params.mass, params.friction)]

    def __init__(self, context, params):
        super().__init__(context, params)
        n, device = context.num_envs, context.device
        home = torch.tensor(context.robot.home, device=device)[None]
        self.down = context.forward_kinematics(home)[1][0]  # the end effector's orientation at home, pointing down
        self.gripper = GRIPPER.to(device)
        self.goal_position, self.start = torch.zeros(n, 3, device=device), torch.zeros(n, 3, device=device)
        self.orientation = torch.zeros(n, 4, device=device)
        self.step, self.waited, self.lost = (torch.zeros(n, dtype=torch.long, device=device) for _ in range(3))
        self.grip_steps, self.drop_steps = (max(1, math.ceil(s / context.period - 1e-6)) for s in (params.grip_s, params.drop_s))

    def reset(self, starting, random):
        p = self.params
        values = random.uniform(3 + 2 * CANDIDATES)
        low, span = torch.tensor(p.area[::2], device=values.device), torch.tensor([p.area[1] - p.area[0], p.area[3] - p.area[2]], device=values.device)
        start, goals = low + values[:, :2] * span, low + values[:, 3:].view(-1, CANDIDATES, 2) * span
        # The first goal that is far enough from the cube, or the farthest if none is.
        distance = (goals - start[:, None]).norm(dim=2)
        far = distance >= p.min_distance
        pick = torch.where(far.any(1), far.float().argmax(1), distance.argmax(1))
        goal = goals.gather(1, pick[:, None, None].expand(-1, 1, 2))[:, 0]
        height = torch.full_like(start[:, :1], p.size / 2)
        yaw = (values[:, 2] - 0.5) * math.pi / 2  # a cube looks the same every quarter turn
        place = starting[:, None]
        self.start[:] = torch.where(place, torch.cat([start, height], 1), self.start)
        self.goal_position[:] = torch.where(place, torch.cat([goal, height], 1), self.goal_position)
        self.orientation[:] = torch.where(place, multiply(turn_around_z(yaw), self.down.expand(len(yaw), 4)), self.orientation)
        self.context.place(self.start[:, None], turn_around_z(yaw)[:, None])
        self.step.masked_fill_(starting, ABOVE)
        self.waited.masked_fill_(starting, 0)
        self.lost.masked_fill_(starting, 0)

    def goal(self):
        return self.goal_position, self.orientation

    def target(self):
        cube = self.context.objects.position[:, 0]
        up = torch.tensor([0.0, 0.0, self.params.lift], device=cube.device)
        above_goal = self.goal_position.clone()
        above_goal[:, 2] = self.params.lift
        lifted = self.start.clone()
        lifted[:, 2] = self.params.lift
        # One row per target step. The cube is followed until it is grasped.
        release = self.goal_position + torch.tensor([0.0, 0.0, 0.005], device=cube.device)  # let go just above the table
        places = torch.stack([cube + up, cube, cube, lifted, above_goal, release, release], 1)
        position = places.gather(1, self.step[:, None, None].expand(-1, 1, 3))[:, 0]
        return position, self.orientation, self.gripper[self.step]

    def status(self, observation):
        p, held, cube = self.params, self.context.held, self.context.objects
        there = (observation.robot.ee_position - self.target()[0]).norm(dim=1) < p.step_tolerance
        # Each step ends when the robot gets there. The grasp ends when it has squeezed the cube for a moment.
        closing = self.step == CLOSE
        self.waited[:] = torch.where(closing & held, self.waited + 1, 0)
        grasped = closing & (self.waited >= self.grip_steps)
        self.start[:] = torch.where(grasped[:, None], cube.position[:, 0], self.start)  # lift straight up from where it was grasped
        self.step += torch.where(closing, grasped, there & (self.step != OPEN)).long()
        carrying = (self.step >= LIFT) & (self.step <= LOWER)
        self.lost[:] = torch.where(carrying & ~held, self.lost + 1, 0)
        resting = cube.linear_velocity[:, 0].norm(dim=1) < 0.01
        placed = (cube.position[:, 0] - self.goal_position).norm(dim=1) < p.tolerance
        let_go = (self.step == OPEN) & ~held & resting
        # Failure: dropped on the way, or let go away from the goal.
        return let_go & placed, (self.lost >= self.drop_steps) | (let_go & ~placed)

    def extra_observations(self):
        return {"target_step": self.step}

    def extra_metrics(self):
        return {"target_step_reached": self.step.float()}
