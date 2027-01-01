"""The physics: everything that moves or touches, in Newton."""

from dataclasses import replace
from types import SimpleNamespace

import newton
import torch
import warp as wp

from hrisim.interface import Motors
from hrisim.robot.model import add_robot, joint_columns, places
from hrisim.simulator.objects import Body
from hrisim.simulator.rotors import Rotors

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

UNSTABLE = 10.0  # a joint this many times faster than its limit means that the physics broke down
FASTEST = 1000.0  # m/s or rad/s. The same for everything that has no limit of its own, such as a free base
GAP = 0.01  # meters. Shapes closer than this count as possible contacts. Newton's 0.1 m overflowed the contact limit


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


@wp.kernel
def _find_torque(
    drive: wp.array2d(dtype=float), applied: wp.array2d(dtype=float), before: wp.array2d(dtype=float), after: wp.array2d(dtype=float),
    gain: wp.array(dtype=float), first: int, torque: wp.array2d(dtype=float),
):  # fmt: skip
    """MuJoCo reports the drive's torque for the speed before the step, but the step already counts that the speed changes."""
    env, joint = wp.tid()
    j = first + joint
    torque[env, joint] = drive[env, j] + applied[env, j] - gain[j] * (after[env, j] - before[env, j])


def add_human(builder, radius, length):
    """Bodies that follow a given path. They touch nothing, so they are only there to be seen by viewers and cameras."""
    unfelt = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
    for r, size in zip(radius, length):
        builder.add_shape_capsule(builder.add_body(is_kinematic=True), radius=r, half_height=size / 2, cfg=unfelt)


def add_objects(builder, objects):
    """Boxes that lie free in the scene, each with its own free joint."""
    for item in objects:
        half = [s / 2 for s in item.size]
        felt = replace(builder.default_shape_cfg, density=item.mass / (8 * half[0] * half[1] * half[2]), mu=item.friction)
        builder.add_shape_box(builder.add_body(label=item.name), hx=half[0], hy=half[1], hz=half[2], cfg=felt)


def add_obstacles(builder, obstacles):
    """Solid boxes that stand on the floor and never move."""
    for item in obstacles:
        pose = wp.transform(wp.vec3(*item.position, item.size[2] / 2), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), item.heading))
        builder.add_shape_box(-1, xform=pose, hx=item.size[0] / 2, hy=item.size[1] / 2, hz=item.size[2] / 2, label=item.name)


def build_scene(robot, num_envs, dt, device, human=None, objects=(), torque=False, obstacles=()):
    """The Newton model of `num_envs` environments, and where things are within one of them.

    objects: what the task needs, see tasks/base.py. torque: whether the controller commands joint torques. obstacles: from the config.
    """
    env, scene = newton.ModelBuilder(), newton.ModelBuilder()
    env.rigid_gap = scene.rigid_gap = GAP
    # Contacts as stiff as the step allows. Newton's default lets a held object slide 1 to 2 cm when the arm speeds up.
    firm = replace(env.default_shape_cfg, kd=1 / dt, ke=1 / (4 * dt * dt))
    env.default_shape_cfg = scene.default_shape_cfg = firm
    newton.solvers.SolverMuJoCo.register_custom_attributes(env)
    names = add_robot(env, robot, torque)  # it comes first
    layout = SimpleNamespace(body_names=names, coordinates=env.joint_coord_count, dofs=env.joint_dof_count, joints=places(env, robot.joints),
                             fingers=places(env, robot.finger_joints)[0], columns=joint_columns(env))  # fmt: skip
    if human:
        add_human(env, human.radius[0].tolist(), human.length[0].tolist())
    layout.first_object, layout.first_speed = env.joint_coord_count, env.joint_dof_count
    layout.object_bodies = list(range(env.body_count, env.body_count + len(objects)))
    add_objects(env, objects)
    add_obstacles(env, obstacles)
    scene.replicate(env, num_envs)
    scene.add_ground_plane()
    return scene.finalize(device=device), layout


class Physics:
    def __init__(self, robot, num_envs, dt, solver, device, human=None, objects=(), torque=False, obstacles=()):
        """objects: what the task needs, see tasks/base.py. torque: whether the controller commands joint torques. obstacles: from the config."""
        self.n, self.dt, self.device, self.robot, self.human = num_envs, dt, device, robot, human
        self.model, layout = build_scene(robot, num_envs, dt, device, human, objects, torque, obstacles)
        self.body_names, self.coordinates, self.dofs, self.object_bodies = layout.body_names, layout.coordinates, layout.dofs, layout.object_bodies
        first_object, first_speed = layout.first_object, layout.first_speed
        self.at, self.speeds = layout.joints  # the commanded joints, among all coordinates and speeds
        self.joints = len(robot.joints)
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, nconmax=solver.contacts_per_env, njmax=solver.constraints_per_env, kinematic_root_mode="mocap", cone="elliptic",
            impratio=10.0,
        )  # fmt: skip  # with this cone, a friction ratio of 10 let a held cube slip 1.6 mm instead of 2.0 mm with 1
        self.observables = self.solver.observables({self.solver.ObservableKind.OVERFLOW})
        self.state, self.next_state, self.control = self.model.state(), self.model.state(), self.model.control()

        # Views of simulator memory, one row per environment.
        view = lambda array: wp.to_torch(array).view(num_envs, -1)
        self.q, self.qd = view(self.state.joint_q)[:, : self.coordinates], view(self.state.joint_qd)[:, : self.dofs]
        self.body_q = wp.to_torch(self.state.body_q).view(num_envs, -1, 7)
        self.body_qd = wp.to_torch(self.state.body_qd).view(num_envs, -1, 6)
        self.joint_position, self.joint_velocity = self.q[:, self.at], self.qd[:, self.speeds]
        self.target_velocity = view(self.control.joint_target_qd)[:, self.speeds]
        self.applied = view(self.control.joint_f)  # what the robot's drive adds to the motors
        self.gravity_wp = wp.zeros_like(self.control.joint_f).reshape((num_envs, -1))
        self.gravity = wp.to_torch(self.gravity_wp)
        self.objects = view(self.state.joint_q)[:, first_object : first_object + 7 * len(objects)].view(num_envs, -1, 7)
        self.object_speed = view(self.state.joint_qd)[:, first_speed : first_speed + 6 * len(objects)]
        self.object_start = torch.zeros_like(self.objects)  # where the task puts them at the next reset
        self.object_start[..., 6] = 1.0
        self.target_velocity_wp, self.qd_wp = (a.reshape((num_envs, -1))[:, self.speeds] for a in (self.control.joint_target_qd, self.state.joint_qd))
        self.torque_wp = wp.zeros((num_envs, self.joints), dtype=float, device=device)  # what the motors gave during the last step
        self.torque = wp.to_torch(self.torque_wp)
        self.fingers, self.open = layout.fingers, robot.finger_travel
        self.finger_target = view(self.control.joint_target_q)[:, self.fingers]
        self.finger_target[:] = self.open

        shape = (num_envs, self.model.body_count // num_envs)
        self.body_q_wp, self.next_body_q_wp = (s.body_q.reshape(shape) for s in (self.state, self.next_state))
        self.body_qd_wp, self.next_body_qd_wp = (s.body_qd.reshape(shape) for s in (self.state, self.next_state))
        self.next_qd_wp = self.next_state.joint_qd.reshape((num_envs, -1))
        self.qd_all_wp = self.state.joint_qd.reshape((num_envs, -1))
        self.applied_wp = self.control.joint_f.reshape((num_envs, -1))
        self.rotors = Rotors(self, robot) if robot.rotors else None
        base = self.body_q_wp[:, 0], self.body_qd_wp[:, 0]
        self.motors = Motors(self.qd_wp, self.gravity_wp, self.target_velocity_wp, self.applied_wp, layout.columns, self.speeds.start,
                             *base, self.rotors.wanted if self.rotors else None, self.state.joint_q.reshape((num_envs, -1))[:, self.at])  # fmt: skip
        self.base_center = wp.to_torch(self.model.body_com)[0]  # the base's center of mass, seen from its origin
        self.start = self.q[:1].clone()  # how a robot begins, except for its commanded joints
        self.start[:, self.fingers] = self.open
        if not robot.fixed_base:
            self.start[:, :7] = torch.tensor([0, 0, robot.start_height, 0, 0, 0, 1.0], device=self.q.device)
        limits = [FASTEST] * self.dofs
        limits[self.speeds] = [UNSTABLE * v for v in robot.max_velocity]
        self.speed_limit = wp.array(limits, dtype=float, device=device)
        self.broken_wp = wp.zeros(num_envs, dtype=bool, device=device)
        self.broken = wp.to_torch(self.broken_wp)
        self.world_mask = wp.zeros(num_envs + 1, dtype=bool, device=device)
        self.articulation_mask = wp.zeros(self.model.articulation_count, dtype=bool, device=device)
        self.articulations = self.model.articulation_count // num_envs
        self.robots = wp.zeros(self.model.articulation_count, dtype=bool, device=device)
        wp.to_torch(self.robots)[:: self.articulations] = True
        if human:
            body = wp.to_torch(self.model.shape_body)  # -1 for the floor
            local = body % shape[1]
            people = (body >= 0) & (local >= len(self.body_names)) & (local < len(self.body_names) + human.radius.shape[1])
            self.human_shapes = people.nonzero().view(num_envs, -1)

    def weigh(self):
        """What gravity does to every joint. shortcut: exact, while a real robot only has an estimate; add an error when that matters."""
        if self.robot.fixed_base or self.robot.compensated:
            newton.eval_inverse_dynamics_passive(self.model, self.state, gravity_force=self.gravity_wp.flatten(), mask=self.robots)

    def tick(self):
        """One physics step, from `state` to `next_state`."""
        self.state.clear_forces()
        if self.rotors:
            self.rotors.push()
        if self.human:
            width = self.model.joint_coord_count // self.n
            wp.launch(_place_human, self.human.body.position.shape, inputs=[self.human.body, self.coordinates, width], outputs=[self.state.joint_q], device=self.device)
        self.solver.step(self.state, self.next_state, self.control, None, self.dt, observables=self.observables)
        q, qd = (a.reshape((self.n, -1)) for a in (self.next_state.joint_q, self.next_state.joint_qd))
        wp.launch(_find_broken, self.n, inputs=[q, qd, self.speed_limit, self.observables.overflow], outputs=[self.broken_wp], device=self.device)
        wp.launch(_find_torque, self.torque_wp.shape, inputs=[self.solver.mjw_data.qfrc_actuator, self.applied_wp, self.qd_all_wp, qd, self.model.joint_target_kd,
                  self.speeds.start], outputs=[self.torque_wp], device=self.device)  # fmt: skip

    def advance(self):
        """Make the result of `tick` the current state. Copying keeps all views and recordings valid."""
        self.state.assign(self.next_state)

    @property
    def gripper(self):
        """How far the gripper is told to open, from 0 to 1. Always 0 without one."""
        return self.finger_target.mean(1) / self.open if self.robot.finger_joints else torch.zeros(self.n, device=self.q.device)

    def reset(self, starting, joints, objects=None, base=None):
        """joints: positions of the commanded joints (N x J). base: where a free robot starts, x, y, heading and height (N x 4). objects: position and orientation of every task object (N x K x 7), or None."""
        wp.to_torch(self.world_mask)[: self.n] = starting
        wp.to_torch(self.articulation_mask).view(self.n, -1)[:] = starting[:, None]
        self.solver.reset(self.state, self.world_mask, flags=0)  # clears what the solver remembers
        q = self.start.repeat(self.n, 1)
        q[:, self.at] = joints
        if base is not None:
            q[:, :2], q[:, 2], q[:, 5], q[:, 6] = base[:, :2], base[:, 3], (base[:, 2] / 2).sin(), (base[:, 2] / 2).cos()
        self.q[:] = torch.where(starting[:, None], q, self.q)
        self.qd.masked_fill_(starting[:, None], 0.0)
        self.torque.masked_fill_(starting[:, None], 0.0)
        self.finger_target.masked_fill_(starting[:, None], self.open)
        if objects is not None:
            self.objects[:] = torch.where(starting[:, None, None], objects, self.objects)
            self.object_speed.masked_fill_(starting[:, None], 0.0)
        self.broken.masked_fill_(starting, False)
        if self.rotors:
            self.rotors.start(starting)
        if self.human:  # body height may be random, so the drawn capsules change size
            scale = torch.stack([self.human.radius, self.human.length / 2], dim=2)
            wp.to_torch(self.model.shape_scale)[:, :2].index_copy_(0, self.human_shapes.flatten(), scale.flatten(0, 1))
        # Newton leaves the link poses out of date until the next step, so they are recalculated here.
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state, mask=self.articulation_mask)
