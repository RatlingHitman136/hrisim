import torch
from pydantic import Field

from hrisim.config import Params
from hrisim.scenario.tasks.base import Task


class GoTo(Task):
    """Drive to a random place on the floor."""

    needs = ("driving",)

    class Params(Params):
        area: tuple[float, float, float, float] = (-3.0, 3.0, -3.0, 3.0)  # where the place can be: x from, to, y from, to
        tolerance: float = Field(0.15, gt=0)  # meters

    def __init__(self, context, params):
        super().__init__(context, params)
        n, device = context.num_envs, context.device
        self.place = torch.zeros(n, 3, device=device)
        self.place[:, 2] = context.robot.start_height
        self.level = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device).expand(n, 4)
        x, to_x, y, to_y = params.area
        self.low, self.span = torch.tensor([x, y], device=device), torch.tensor([to_x - x, to_y - y], device=device)

    def reset(self, starting, random):
        self.place[:, :2] = torch.where(starting[:, None], self.low + random.uniform(2) * self.span, self.place[:, :2])

    def goal(self):
        return self.place, self.level

    def status(self, observation):
        """It fails when the robot tips over."""
        robot = observation.robot
        x, y = robot.base_orientation[:, 0], robot.base_orientation[:, 1]
        fallen = 1 - 2 * (x * x + y * y) < 0.5  # leaning by more than 60 degrees
        there = (robot.base_position - self.place)[:, :2].norm(dim=1) < self.params.tolerance
        return there & ~fallen, fallen
