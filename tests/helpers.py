"""Small controllers, filters and zone behaviors used by the tests."""

import torch

from hrisim.controllers import Controller, JointPD
from hrisim.filters import Filter, Filtered
from hrisim.zone_behaviors import ZoneBehavior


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


class Turns(Controller):
    """Turns the whole arm around its base at a constant speed."""

    class Params(Controller.Params):
        speed: float = 0.5

    def act(self, observation):
        command = torch.zeros_like(observation.robot.joint_velocity)
        command[:, 0] = self.params.speed
        return command


class ReadsEverything(Still):
    """Keeps the last observation with all groups."""

    groups = ("zones", "human", "model")

    def act(self, observation):
        self.seen = observation
        return super().act(observation)


class Halves(Filter):
    """A filter that only halves the command."""

    def apply(self, observation, command):
        return Filtered(command / 2, command.abs().amax(1) > 0, torch.zeros(len(command), dtype=torch.bool, device=command.device))


class Grows(ZoneBehavior):
    """A zone whose margin grows over time and that switches off after one second."""

    def update(self, zone, time):
        zone.margin[:] = 0.1 * time
        zone.on[:] = time < 1
