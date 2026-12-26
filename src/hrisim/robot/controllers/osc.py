import math

import torch
import warp as wp
from newton.controllers import ControllerOperationalSpaceModelFree
from pydantic import Field

from hrisim.config import Params
from hrisim.robot.controllers.base import Controller


class OSC(Controller):
    """Operational-space control: pulls the end effector to the task's target like a spring, and returns joint torques.

    It wraps Newton's controller, fed with the `model` group. The elbow is held near the home pose without disturbing
    the end effector. Joints that hold up their own weight get no extra torque for it, the others do.
    """

    mode = "joint_torque"
    groups = ("model",)
    needs = ("end_effector", "fixed_base")

    class Params(Params):
        stiffness: float = Field(100.0, gt=0)  # 1/s². How strongly the end effector is pulled toward the target
        posture_stiffness: float = Field(10.0, ge=0)  # 1/s². How strongly the joints are pulled toward the home pose
        reach: float = Field(0.05, gt=0)  # meters. The pull aims at most this far ahead, which limits the speed

    def __init__(self, context, params):
        super().__init__(context, params)
        n, device = context.num_envs, wp.get_device(str(context.device))
        joints = len(context.robot.joints)
        critical = lambda k: 2 * math.sqrt(k)  # damping without overshoot
        self.spare = joints > 6  # only then can the elbow move while the end effector stays
        self.osc = ControllerOperationalSpaceModelFree(
            controlled_dofs_per_robot=wp.full(n, joints, dtype=wp.int32, device=device), motion_stiffness=params.stiffness,
            motion_damping=critical(params.stiffness), use_gravity_compensation=False, use_null_space_control=self.spare, device=device,
            **(dict(null_space_stiffness=params.posture_stiffness, null_space_damping=critical(params.posture_stiffness)) if self.spare else {}),
        )  # fmt: skip
        self.inputs, self.outputs = self.osc.input(), self.osc.output()
        names = ("tool_pose_world", "tool_twist_world", "jacobian_tool_world", "mass_matrix", "desired_tool_pose_operational")
        names += ("joint_q", "joint_qd", "joint_q_des_null") if self.spare else ()
        self.view = {name: wp.to_torch(getattr(self.inputs, name)) for name in names}
        if self.spare:
            self.view["joint_q_des_null"].view(n, joints)[:] = torch.tensor(context.robot.home, device=context.device)
        self.torque = wp.to_torch(self.outputs.joint_f).view(n, joints)
        self.left = torch.tensor([float(not context.robot.compensates(joint)) for joint in context.robot.joints], device=context.device)

    def act(self, observation):
        robot, task, model = observation.robot, observation.task, observation.model
        v, n = self.view, len(robot.joint_position)
        jacobian = model.ee_jacobian
        v["tool_pose_world"][:] = torch.cat([robot.ee_position, robot.ee_orientation], 1)
        v["tool_twist_world"][:] = (jacobian @ robot.joint_velocity[:, :, None])[..., 0]
        v["jacobian_tool_world"][:] = jacobian
        v["mass_matrix"][:] = model.mass_matrix
        ahead = task.target_position - robot.ee_position
        ahead = ahead * (self.params.reach / ahead.norm(dim=1, keepdim=True).clamp(min=self.params.reach))
        v["desired_tool_pose_operational"][:] = torch.cat([robot.ee_position + ahead, task.target_orientation], 1)
        if self.spare:
            v["joint_q"].view(n, -1)[:] = robot.joint_position
            v["joint_qd"].view(n, -1)[:] = robot.joint_velocity
        self.osc.step(inputs=self.inputs, outputs=self.outputs, dt=self.context.period)
        # What the robot does not hold up by itself is left to the controller.
        return self.torque + self.left * model.gravity_torque, task.target_gripper
