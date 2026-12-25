from pydantic import Field

from hrisim.config import Params
from hrisim.robot.controllers.base import Controller


class JointPD(Controller):
    """Moves to the task's target: inverse kinematics gives joint positions, the remaining error gives joint speeds."""

    needs = ("end_effector", "fixed_base")

    class Params(Params):
        gain: float = Field(4.0, gt=0)  # speed per radian of error
        max_speed: float = Field(1.5, gt=0)  # rad/s

    def __init__(self, context, params):
        super().__init__(context, params)
        self.kinematics = context.inverse_kinematics()

    def act(self, observation):
        robot, task = observation.robot, observation.task
        self.kinematics.restart(observation.meta.just_reset, robot.joint_position)
        goal = self.kinematics.improve(task.target_position, task.target_orientation)
        speed = (self.params.gain * (goal - robot.joint_position)).clamp(-self.params.max_speed, self.params.max_speed)
        return speed, task.target_gripper
