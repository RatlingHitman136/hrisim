"""Small controllers used by the tests."""

import torch

from hrisim.controllers import Controller, JointPD


class Still(Controller):
    def act(self, observation):
        return torch.zeros_like(observation.robot.joint_velocity)


class BreaksInEnvironmentTwo(JointPD):
    """Returns something that is not a number in environment 2."""

    def act(self, observation):
        command = super().act(observation).clone()
        command[2, 0] = float("nan")
        return command


class TooFast(Controller):
    def act(self, observation):
        return torch.full_like(observation.robot.joint_velocity, 100.0)


class ReadsZones(Still):
    """Keeps the last observation, so that a test can look at it."""

    groups = ("zones",)

    def act(self, observation):
        self.seen = observation
        return super().act(observation)


class Sneaky(Controller):
    """Reads the zones without asking for them."""

    def act(self, observation):
        return observation.zones.clearance
