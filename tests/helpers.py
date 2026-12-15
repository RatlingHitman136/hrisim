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
        command, gripper = super().act(observation)
        command = command.clone()
        command[2, 0] = float("nan")
        return command, gripper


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


class NoTorque(Controller):
    mode = "joint_torque"

    def act(self, observation):
        return torch.zeros_like(observation.robot.joint_velocity)


class Twists(Controller):
    """A constant torque on the first joint."""

    mode = "joint_torque"

    def act(self, observation):
        command = torch.zeros_like(observation.robot.joint_velocity)
        command[:, 0] = 5.0
        return command


class Squeezes(Still):
    """Closes the gripper and does nothing else."""

    def act(self, observation):
        return super().act(observation), torch.zeros(len(observation.robot.joint_velocity), device=observation.robot.joint_velocity.device)


class CarriesAround(JointPD):
    """Picks the cube up as the task says, then carries it from place to place instead of putting it down."""

    PLACES = ((0.5, 0.0, 0.3), (0.35, 0.3, 0.25), (0.6, -0.3, 0.15), (0.45, 0.1, 0.35))

    def __init__(self, context, params):
        super().__init__(context, params)
        self.since = torch.zeros(context.num_envs, dtype=torch.long, device=context.device)
        self.places = torch.tensor(self.PLACES, device=context.device)

    def act(self, observation):
        task, robot = observation.task, observation.robot
        lifted = task.target_step >= 3
        self.since[:] = torch.where(lifted, self.since + 1, 0)
        where = self.places[(self.since // 125).clamp(max=len(self.PLACES) - 1)]
        target = torch.where(lifted[:, None], where, task.target_position)
        self.kinematics.restart(observation.meta.just_reset, robot.joint_position)
        goal = self.kinematics.improve(target, task.target_orientation)
        speed = (self.params.gain * (goal - robot.joint_position)).clamp(-self.params.max_speed, self.params.max_speed)
        return speed, torch.where(lifted, 0.0, task.target_gripper)


class Drops(JointPD):
    """Opens the gripper on the way to the goal."""

    def act(self, observation):
        speed, gripper = super().act(observation)
        return speed, torch.where(observation.task.target_step == 4, 1.0, gripper)


class GripperBreaksInEnvironmentTwo(JointPD):
    def act(self, observation):
        speed, gripper = super().act(observation)
        gripper = gripper.clone()
        gripper[2] = float("nan")
        return speed, gripper
