"""From joint positions to end-effector poses and back, for all environments at once."""

import newton
import torch
import warp as wp
from newton import ik

from hrisim.physics import add_robot, places

ROUNDS = 2  # improvements per control step; a new target takes about 10 steps to settle


def recorded(function, device):
    """Record a function's GPU work once, so that repeating it costs a single call. On the CPU it just runs."""
    if not wp.get_device(device).is_cuda:
        return function
    with wp.ScopedCapture(device=device) as capture:
        function()
    replay = lambda: wp.capture_launch(capture.graph)
    replay.keeps = function  # and with it every array it uses. A freed array would be overwritten by later replays
    return replay


class ForwardKinematics:
    def __init__(self, physics, end_effector):
        self.physics, self.body = physics, physics.body_names.index(end_effector)
        self.state = physics.model.state()
        self.q = wp.to_torch(self.state.joint_q).view(physics.n, -1)

    def __call__(self, joint_position):
        """Positions (N x 3) and orientations (N x 4) of the end effector."""
        self.q[:, self.physics.at] = joint_position
        newton.eval_fk(self.physics.model, self.state.joint_q, self.state.joint_qd, self.state, mask=self.physics.robots)
        pose = wp.to_torch(self.state.body_q).view(len(self.q), -1, 7)[:, self.body]
        return pose[:, :3].clone(), pose[:, 3:].clone()


class InverseKinematics:
    """Joint positions for end-effector poses. Each call improves the previous solution."""

    def __init__(self, robot, num_envs, device):
        builder = newton.ModelBuilder()
        body = add_robot(builder, robot).index(robot.end_effector)
        model = builder.finalize(device=device)
        self.at = places(builder, robot.joints)[0]
        self.q_wp = wp.zeros((num_envs, model.joint_coord_count), dtype=float, device=device)
        self.q = wp.to_torch(self.q_wp)
        self.q[:, self.at] = torch.tensor(robot.home, device=self.q.device)
        position, orientation = wp.zeros(num_envs, dtype=wp.vec3, device=device), wp.zeros(num_envs, dtype=wp.vec4, device=device)
        self.position, self.orientation = wp.to_torch(position), wp.to_torch(orientation)
        self.orientation[:, 3] = 1.0
        objectives = [
            ik.IKObjectivePosition(link_index=body, link_offset=wp.vec3(0.0, 0.0, 0.0), target_positions=position),
            ik.IKObjectiveRotation(link_index=body, link_offset_rotation=wp.quat_identity(), target_rotations=orientation),
            ik.IKObjectiveJointLimit(joint_limit_lower=model.joint_limit_lower, joint_limit_upper=model.joint_limit_upper, weight=10.0),
        ]
        self.solver = ik.IKSolver(model, num_envs, objectives, jacobian_mode=ik.IKJacobianType.ANALYTIC)
        work = lambda: self.solver.step(self.q_wp, self.q_wp, iterations=ROUNDS)
        work()  # the first run allocates memory, which must not happen while recording
        self.work = recorded(work, device)

    def restart(self, starting, joint_position):
        """Begin again from these joint positions where `starting` is true."""
        self.q[:, self.at] = torch.where(starting[:, None], joint_position, self.q[:, self.at])

    def improve(self, position, orientation):
        self.position[:], self.orientation[:] = position, orientation
        self.work()
        return self.q[:, self.at]
