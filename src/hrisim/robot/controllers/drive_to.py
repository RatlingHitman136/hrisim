import torch
from pydantic import Field

from hrisim.config import Params
from hrisim.robot.controllers.base import Controller


class DriveTo(Controller):
    """Drives or flies straight to the task's target, turning toward it. It does not plan a way around anything."""

    mode = "body_velocity"
    needs = ("driving",)

    class Params(Params):
        gain: float = Field(1.5, gt=0)  # 1/s. Speed per meter left
        turn_gain: float = Field(3.0, gt=0)  # 1/s. Turning speed per radian that it looks the wrong way

    def __init__(self, context, params):
        super().__init__(context, params)
        self.sideways = context.robot.driving.top_speed[1] > 0
        self.top = context.robot.driving.top_speed

    def act(self, observation):
        robot = observation.robot
        x, y, z, w = robot.base_orientation.unbind(1)
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        away = observation.task.target_position - robot.base_position
        climbing = (self.params.gain * away[:, 2]).clamp(-self.top[2], self.top[2])  # 0 for a robot that cannot
        away = away[:, :2]
        distance, error = away.norm(dim=1), torch.atan2(away[:, 1], away[:, 0]) - heading
        speed = (self.params.gain * distance).clamp(max=self.top[0])
        turning = (self.params.turn_gain * torch.atan2(error.sin(), error.cos())).clamp(-self.top[3], self.top[3])  # the short way round
        nothing = torch.zeros_like(speed)
        # A robot that cannot move sideways first turns, and drives as far as it looks in the right direction.
        forward = speed * error.cos() if self.sideways else speed * error.cos().clamp(min=0) ** 2
        return torch.stack([forward, (speed * error.sin()).clamp(-self.top[1], self.top[1]) if self.sideways else nothing, climbing, turning], 1)
