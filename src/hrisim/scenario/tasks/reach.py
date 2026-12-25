import math

import torch
from pydantic import Field

from hrisim.config import Params
from hrisim.scenario.tasks.base import Task


class Reach(Task):
    """Move the end effector to a random pose and stay there for a moment."""

    needs = ("end_effector", "fixed_base")

    class Params(Params):
        spread: float = Field(0.6, gt=0)  # goals come from joint positions up to this far from home, in radians
        position_tolerance: float = Field(0.01, gt=0)  # meters
        orientation_tolerance: float | None = Field(None, gt=0)  # radians, or None if only the position counts
        hold_s: float = Field(0.5, ge=0)

    def __init__(self, context, params):
        super().__init__(context, params)
        n, device = context.num_envs, context.device
        self.uses_orientation = params.orientation_tolerance is not None
        self.home, self.lower, self.upper = (torch.tensor(v, device=device) for v in (context.robot.home, context.robot.lower, context.robot.upper))
        self.position, self.orientation = torch.zeros(n, 3, device=device), torch.zeros(n, 4, device=device)
        self.held = torch.zeros(n, dtype=torch.long, device=device)
        self.hold_steps = max(1, math.ceil(params.hold_s / context.period - 1e-6))

    def reset(self, starting, random):
        # A goal made from joint positions is always within reach.
        joints = self.home + (2 * random.uniform(len(self.home)) - 1) * self.params.spread
        position, orientation = self.context.forward_kinematics(joints.clamp(self.lower, self.upper))
        self.position[:] = torch.where(starting[:, None], position, self.position)
        self.orientation[:] = torch.where(starting[:, None], orientation, self.orientation)
        self.held.masked_fill_(starting, 0)

    def goal(self):
        return self.position, self.orientation

    def status(self, observation):
        robot = observation.robot
        there = (robot.ee_position - self.position).norm(dim=1) < self.params.position_tolerance
        if self.uses_orientation:
            cosine = (robot.ee_orientation * self.orientation).sum(1).abs().clamp(max=1)
            there &= 2 * torch.acos(cosine) < self.params.orientation_tolerance
        self.held[:] = torch.where(there, self.held + 1, 0)
        return self.held >= self.hold_steps, torch.zeros_like(there)
