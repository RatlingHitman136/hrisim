import math

import torch
from pydantic import Field

from hrisim.config import Params
from hrisim.scenario.tasks.base import Task


class GoTo(Task):
    """Drive or fly to a random place."""

    needs = ("driving",)

    class Params(Params):
        area: tuple[float, float, float, float] = (-3.0, 3.0, -3.0, 3.0)  # where the place can be: x from, to, y from, to
        height: tuple[float, float] = (0.5, 1.5)  # from, to. Only robots that fly can choose it
        tolerance: float = Field(0.15, gt=0)  # meters

    def __init__(self, context, params):
        super().__init__(context, params)
        n, device = context.num_envs, context.device
        self.place, robot = torch.zeros(n, 3, device=device), context.robot
        self.place[:, 2] = robot.start_height
        # Its middle is lower than this when a robot that flies touches the floor, or when one with legs lies on it.
        touches = lambda: max(r - min(a[2], b[2]) for link in robot.links for a, b, r in link.capsules)
        self.down = touches() if robot.rotors else robot.start_height / 2 if robot.walking else -math.inf
        self.level = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device).expand(n, 4)
        self.low, high = (torch.tensor(params.area[i::2] + params.height[i : i + 1], device=device) for i in (0, 1))
        self.span, self.free = high - self.low, 3 if robot.rotors else 2  # how many of its coordinates are random

    def reset(self, starting, random):
        k = self.free
        self.place[:, :k] = torch.where(starting[:, None], self.low[:k] + random.uniform(k) * self.span[:k], self.place[:, :k])

    def goal(self):
        return self.place, self.level

    def status(self, observation):
        """It fails when the robot tips over, or falls to the floor."""
        robot = observation.robot
        x, y = robot.base_orientation[:, 0], robot.base_orientation[:, 1]
        fallen = (1 - 2 * (x * x + y * y) < 0.5) | (robot.base_position[:, 2] < self.down)  # leaning by more than 60 degrees, or down
        there = (robot.base_position - self.place)[:, : self.free].norm(dim=1) < self.params.tolerance
        return there & ~fallen, fallen
