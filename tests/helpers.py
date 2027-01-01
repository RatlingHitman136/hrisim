"""Small controllers, filters and zone behaviors used by the tests."""

from types import SimpleNamespace

import numpy as np
import torch

from hrisim.robot.controllers import Controller, JointPD, SingleRobot
from hrisim.robot.filters import Filter, Filtered
from hrisim.scenario.zone_behaviors import ZoneBehavior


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


class Homes(Controller):
    """Moves back to the home pose, gently at first, and closes the gripper after three steps."""

    def __init__(self, context, params):
        super().__init__(context, params)
        self.steps = torch.zeros(context.num_envs, device=context.device)
        self.home = torch.tensor(context.robot.home, device=context.device)

    def reset(self, starting):
        self.steps[starting] = 0

    def act(self, observation):
        self.steps += 1
        command = 2 * (self.home - observation.robot.joint_position) * (self.steps / 10).clamp(max=1)[:, None]
        return command, (self.steps < 3).float()


class OneHomes:
    """The same for one robot, written without knowing this project."""

    def __init__(self, home):
        self.home, self.steps = np.array(home), 0

    def reset(self):
        self.steps = 0

    def act(self, observation):
        self.steps += 1
        command = 2 * (self.home - observation.robot.joint_position) * min(1, self.steps / 10)
        observation.robot.joint_position[:] = 0  # rude, but must not reach the simulation
        return (command, 0.0) if self.steps == 3 else command  # the opening stays until it says otherwise


class WrappedHomes(SingleRobot):
    def create(self):
        return OneHomes(self.context.robot.home)


class WrappedReader(SingleRobot):
    """Remembers what one robot sees of everything."""

    groups = ("zones", "human", "model")

    def create(self):
        return SimpleNamespace(act=self.look)

    def look(self, see):
        zones = see.zones
        self.seen = {
            "clearance": zones.clearance, "direction": zones.direction, "plane": zones.planes.direction, "link": zones.planes.link, "head": see.human.link_position,
            "jacobian": see.model.ee_jacobian, "torque": see.robot.joint_torque, "opening": see.robot.gripper_opening, "time": see.meta.time, "source": see.meta.source,
        }  # fmt: skip
        return np.zeros(7)


class JointsTo(Controller):
    """Commands joint positions: the start, with the first joint moved by `by`."""

    mode = "joint_position"

    class Params(Controller.Params):
        by: float = 0.3

    def __init__(self, context, params):
        super().__init__(context, params)
        self.goal = torch.zeros(context.num_envs, len(context.robot.joints), device=context.device)

    def act(self, observation):
        moved = observation.robot.joint_position.clone()
        moved[:, 0] += self.params.by
        self.goal[:] = torch.where(observation.meta.just_reset[:, None], moved, self.goal)
        return self.goal


class ReachesByJoints(JointPD):
    """Commands the joint positions for the task's target."""

    mode = "joint_position"

    def act(self, observation):
        task = observation.task
        self.kinematics.restart(observation.meta.just_reset, observation.robot.joint_position)
        return self.kinematics.improve(task.target_position, task.target_orientation), task.target_gripper


class ReachesByPose(Controller):
    """Commands the task's target itself."""

    mode = "end_effector_pose"

    def act(self, observation):
        return torch.cat([observation.task.target_position, observation.task.target_orientation], 1), observation.task.target_gripper


class PoseOf(Controller):
    """The same pose for everyone. In environment 1, the first command of the first episode is not a number."""

    mode = "end_effector_pose"

    class Params(Controller.Params):
        x: float = 0.5
        broken: bool = False

    def act(self, observation):
        pose = torch.tensor([self.params.x, 0, 0.4, 1, 0, 0, 0], device=observation.robot.ee_position.device).repeat(len(observation.robot.ee_position), 1)
        if self.params.broken:
            pose[1, 0] = float("nan")
            self.params.broken = False
        return pose


class Spins(Controller):
    """Every environment moves at a speed of its own that never changes, in all directions that the robot has."""

    def __init__(self, context, params):
        super().__init__(context, params)
        driving = context.robot.driving
        top = torch.tensor(driving.top_speed if driving else context.robot.max_velocity, dtype=torch.float32)
        share = 2 * torch.rand(context.num_envs, len(top), generator=torch.Generator().manual_seed(0)) - 1
        self.speed = (share * top * (1.0 if driving else 0.5)).to(context.device)

    def act(self, observation):
        return self.speed


class Drives(Spins):
    mode = "body_velocity"


class SpinsWithTorque(Spins):
    """The same with torques, for an arm."""

    mode = "joint_torque"

    def act(self, observation):
        robot = self.context.robot
        most = torch.tensor(robot.max_torque, device=self.speed.device)
        gain = torch.tensor(robot.velocity_gain, device=self.speed.device)
        return (gain * (self.speed - observation.robot.joint_velocity)).clamp(-most, most)


class Ahead(Controller):
    """Drives straight ahead."""

    mode = "body_velocity"

    class Params(Controller.Params):
        speed: float

    def act(self, observation):
        command = torch.zeros(self.context.num_envs, 4, device=self.context.device)
        command[:, 0] = self.params.speed
        return command


class ReadsTurning(Turns):
    """Turns, and keeps the last observation."""

    groups = ("zones",)

    def act(self, observation):
        self.seen = observation
        return super().act(observation)
