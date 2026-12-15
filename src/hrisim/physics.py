"""The robot in Newton. Only this module and kinematics.py know how Newton stores things."""

import newton
import torch
import warp as wp

from hrisim.human import Body

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

UNSTABLE = 10.0  # a joint this many times faster than its limit means that the physics broke down


@wp.kernel
def _find_broken(
    q: wp.array2d(dtype=float), qd: wp.array2d(dtype=float), limit: wp.array(dtype=float), overflow: wp.array(dtype=int),
    broken: wp.array(dtype=bool),
):  # fmt: skip
    env = wp.tid()
    for j in range(limit.shape[0]):
        if not wp.isfinite(q[env, j]) or not wp.abs(qd[env, j]) < limit[j]:
            broken[env] = True
    if overflow[env] != 0:
        broken[env] = True


@wp.kernel
def _place_human(body: Body, first: int, width: int, joint_q: wp.array(dtype=float)):
    env, link = wp.tid()
    at, pose = env * width + first + 7 * link, wp.transform(body.position[env, link], body.orientation[env, link])
    for i in range(7):
        joint_q[at + i] = pose[i]


def add_human(builder, radius, length):
    """Bodies that follow a given path. They touch nothing, so they are only there to be seen by viewers and cameras."""
    unfelt = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
    for r, size in zip(radius, length):
        builder.add_shape_capsule(builder.add_body(is_kinematic=True), radius=r, half_height=size / 2, cfg=unfelt)


def add_robot(builder, robot):
    """Add one arm to a Newton model builder, with the parts that the robot file leaves out."""
    builder.add_urdf(robot.file(), floating=False, enable_self_collisions=False)
    names = [label.split("/")[-1] for label in builder.joint_label]
    for i, joint in enumerate(robot.joints + robot.finger_joints):
        dof, arm = builder.joint_qd_start[names.index(joint)], i < len(robot.joints)
        builder.joint_target_mode[dof] = int(newton.JointTargetMode.VELOCITY if arm else newton.JointTargetMode.POSITION)
        builder.joint_target_ke[dof] = 0.0 if arm else robot.finger_gains[0]
        builder.joint_target_kd[dof] = robot.velocity_gain[i] if arm else robot.finger_gains[1]
        builder.joint_armature[dof] = robot.motor_inertia[i] if arm else robot.finger_inertia
        if arm:
            builder.joint_effort_limit[dof] = robot.max_torque[i]
    return [label.split("/")[-1] for label in builder.body_label]


class Physics:
    def __init__(self, robot, num_envs, dt, solver, device, human=None):
        self.n, self.dt, self.device, self.arm, self.human = num_envs, dt, device, len(robot.joints), human
        env = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(env)
        self.body_names = add_robot(env, robot)
        self.coordinates, self.dofs = env.joint_coord_count, env.joint_dof_count  # of the robot, which comes first
        if human:
            add_human(env, human.radius[0].tolist(), human.length[0].tolist())
        scene = newton.ModelBuilder()
        scene.replicate(env, num_envs)
        scene.add_ground_plane()
        self.model = scene.finalize(device=device)
        self.solver = newton.solvers.SolverMuJoCo(self.model, nconmax=solver.contacts_per_env, njmax=solver.constraints_per_env, kinematic_root_mode="mocap")
        self.observables = self.solver.observables({self.solver.ObservableKind.OVERFLOW})
        self.state, self.next_state, self.control = self.model.state(), self.model.state(), self.model.control()

        # Views of simulator memory, one row per environment.
        view = lambda array: wp.to_torch(array).view(num_envs, -1)
        self.q, self.qd = view(self.state.joint_q)[:, : self.coordinates], view(self.state.joint_qd)[:, : self.dofs]
        self.body_q = wp.to_torch(self.state.body_q).view(num_envs, -1, 7)
        self.body_qd = wp.to_torch(self.state.body_qd).view(num_envs, -1, 6)
        self.target_velocity = view(self.control.joint_target_qd)[:, : self.arm]
        self.gravity = view(self.control.joint_f)
        self.target_velocity_wp, self.qd_wp = (a.reshape((num_envs, -1))[:, : self.arm] for a in (self.control.joint_target_qd, self.state.joint_qd))
        self.drive_torque = wp.to_torch(self.solver.mjw_data.qfrc_actuator)
        self.fingers = slice(self.arm, self.arm + len(robot.finger_joints))
        self.open = robot.finger_travel
        view(self.control.joint_target_q)[:, self.fingers] = self.open

        shape = (num_envs, self.model.body_count // num_envs)
        self.body_q_wp, self.next_body_q_wp = (s.body_q.reshape(shape) for s in (self.state, self.next_state))
        self.next_body_qd_wp = self.next_state.body_qd.reshape(shape)
        self.gravity_wp = self.control.joint_f.reshape((num_envs, -1))
        self.speed_limit = wp.array([UNSTABLE * v for v in robot.max_velocity], dtype=float, device=device)
        self.broken_wp = wp.zeros(num_envs, dtype=bool, device=device)
        self.broken = wp.to_torch(self.broken_wp)
        self.world_mask = wp.zeros(num_envs + 1, dtype=bool, device=device)
        self.articulation_mask = wp.zeros(self.model.articulation_count, dtype=bool, device=device)
        self.articulations = self.model.articulation_count // num_envs
        self.robots = wp.zeros(self.model.articulation_count, dtype=bool, device=device)
        wp.to_torch(self.robots)[:: self.articulations] = True
        if human:
            body = wp.to_torch(self.model.shape_body)  # -1 for the floor
            self.human_shapes = ((body >= 0) & (body % shape[1] >= len(self.body_names))).nonzero().view(num_envs, -1)

    def tick(self):
        """One physics step, from `state` to `next_state`."""
        newton.eval_inverse_dynamics_passive(self.model, self.state, gravity_force=self.control.joint_f, mask=self.robots)
        self.state.clear_forces()
        if self.human:
            width = self.model.joint_coord_count // self.n
            wp.launch(_place_human, self.human.body.position.shape, inputs=[self.human.body, self.coordinates, width], outputs=[self.state.joint_q], device=self.device)
        self.solver.step(self.state, self.next_state, self.control, None, self.dt, observables=self.observables)
        q, qd = (a.reshape((self.n, -1)) for a in (self.next_state.joint_q, self.next_state.joint_qd))
        wp.launch(_find_broken, self.n, inputs=[q, qd, self.speed_limit, self.observables.overflow], outputs=[self.broken_wp], device=self.device)

    def advance(self):
        """Make the result of `tick` the current state. Copying keeps all views and recordings valid."""
        self.state.assign(self.next_state)

    def reset(self, starting, arm_positions):
        wp.to_torch(self.world_mask)[: self.n] = starting
        wp.to_torch(self.articulation_mask).view(self.n, -1)[:] = starting[:, None]
        self.solver.reset(self.state, self.world_mask, flags=0)  # clears what the solver remembers
        q = torch.cat([arm_positions, torch.full((self.n, self.coordinates - self.arm), self.open, device=self.q.device)], dim=1)
        self.q[:] = torch.where(starting[:, None], q, self.q)
        self.qd.masked_fill_(starting[:, None], 0.0)
        self.broken.masked_fill_(starting, False)
        if self.human:  # body height may be random, so the drawn capsules change size
            scale = torch.stack([self.human.radius, self.human.length / 2], dim=2)
            wp.to_torch(self.model.shape_scale)[:, :2].index_copy_(0, self.human_shapes.flatten(), scale.flatten(0, 1))
        # Newton leaves the link poses out of date until the next step, so they are recalculated here.
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state, mask=self.articulation_mask)
