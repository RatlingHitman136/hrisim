"""Fills the observation groups from the simulator's memory. Every field is described in docs/interfaces/observation.md."""

from functools import cached_property
from types import SimpleNamespace

import newton
import torch
import warp as wp

from hrisim.gpu import recorded
from hrisim.simulator.zones import NOT_VALID


def robot_group(physics, robot):
    """Views of simulator memory, so they are always current. A robot without an end effector has no `ee_` fields."""
    pose, speed = physics.body_q, physics.body_qd
    fields = dict(joint_position=physics.joint_position, joint_velocity=physics.joint_velocity, base_position=pose[:, 0, :3],
                  base_orientation=pose[:, 0, 3:], base_angular_velocity=speed[:, 0, 3:])  # fmt: skip
    if robot.end_effector:
        ee = physics.body_names.index(robot.end_effector)
        fields |= dict(ee_position=pose[:, ee, :3], ee_orientation=pose[:, ee, 3:], ee_linear_velocity=speed[:, ee, :3], ee_angular_velocity=speed[:, ee, 3:])
    return RobotGroup(physics, **fields)


class RobotGroup(SimpleNamespace):
    def __init__(self, physics, **fields):
        super().__init__(**fields)
        self._physics = physics

    def __getattr__(self, name):
        raise AttributeError(f"the robot '{self.__dict__['_physics'].robot.name}' has no '{name}'")

    @property
    def base_linear_velocity(self):
        """Newton gives the velocity of a body's center of mass. This is the one of its origin, like the position."""
        p, turning = self._physics, self.base_angular_velocity
        q, center = self.base_orientation, p.base_center.expand(p.n, 3)
        lever = center + 2 * torch.linalg.cross(q[:, :3], torch.linalg.cross(q[:, :3], center) + q[:, 3:] * center)
        return p.body_qd[:, 0, :3] - torch.linalg.cross(turning, lever)

    @property
    def joint_torque(self):
        joints = self._physics.speeds
        return self._physics.drive_torque[:, joints] + self._physics.applied[:, joints]

    @property
    def gripper_opening(self):
        if not self._physics.robot.finger_joints:
            return self.__getattr__("gripper_opening")
        return self._physics.q[:, self._physics.fingers].mean(1) / self._physics.open


class ZonesGroup:
    """Every pair of link and zone. Calculated when something is read for the first time in a control step.

    `body` is where the human was last seen, or None if no zone follows them.
    """

    def __init__(self, zones, physics, tick, dt, body):
        self._zones, self._physics, self._tick, self._dt, self._body = zones, physics, tick, dt, body
        self._clearance_wp = zones.clearance_wp if body is None else zones.seen_wp
        self.clearance = zones.clearance if body is None else zones.seen

    @cached_property
    def valid(self):
        return self.clearance < NOT_VALID

    @cached_property
    def _details(self):
        return self._zones.details(self._physics.body_q_wp, self._body, self._clearance_wp)

    direction = property(lambda self: self._details[0])
    link_point = property(lambda self: self._details[1])
    zone_point = property(lambda self: self._details[2])
    zone_point_velocity = property(lambda self: self._details[3])

    @cached_property
    def planes(self):
        """The zones as flat limits, several per link. A filter needs them all, because more than one can matter at once."""
        values = self._zones.planes(self._physics.body_q_wp, self._tick, self._dt, self._body)
        return SimpleNamespace(link=self._zones.plane_link, valid=values[0] < NOT_VALID, **dict(zip(("clearance", "direction", "link_point", "velocity"), values)))


class Dynamics:
    """Calculates the `model` group. Each part is recorded once and only runs when something asks for it."""

    def __init__(self, physics, robot):
        self.physics, self.n, self.joints = physics, physics.n, physics.speeds
        model, names, device = physics.model, physics.body_names, physics.q.device
        self.bodies = torch.tensor([names.index(link.body) for link in robot.links], device=device)
        self.ee = names.index(robot.end_effector)
        self.center = wp.to_torch(model.body_com).view(self.n, -1, 3)[0]
        size = model.max_dofs_per_articulation
        articulations = model.articulation_count
        zeros = lambda shape: wp.zeros(shape, dtype=float, device=physics.device)
        jacobian, mass, coriolis = newton.eval_jacobian(model, physics.state), zeros((articulations, size, size)), zeros(model.joint_dof_count)
        jacobian.zero_()
        record = lambda work: recorded(work, physics.device)
        self.run_jacobian = record(lambda: newton.eval_jacobian(model, physics.state, jacobian, mask=physics.robots))
        self.run_mass = record(lambda: newton.eval_mass_matrix(model, physics.state, mass, mask=physics.robots))
        self.run_coriolis = record(lambda: newton.eval_inverse_dynamics_passive(model, physics.state, coriolis_force=coriolis, mask=physics.robots))
        self.jacobian = wp.to_torch(jacobian)[:: physics.articulations].view(self.n, -1, 6, size)[..., self.joints]
        self.mass = wp.to_torch(mass)[:: physics.articulations, self.joints, self.joints]
        self.coriolis = wp.to_torch(coriolis).view(self.n, -1)[:, self.joints]

    def at_origins(self, bodies):
        """Newton gives the motion of each body's center of mass. This moves it to the body's origin."""
        pose, jacobian = self.physics.body_q[:, bodies], self.jacobian[:, bodies]
        u, w, center = pose[..., 3:6], pose[..., 6:], self.center[bodies].expand(self.n, -1, -1)
        center = center + 2 * torch.linalg.cross(u, torch.linalg.cross(u, center) + w * center)
        linear = jacobian[:, :, :3] + torch.linalg.cross(center[..., None].expand(-1, -1, -1, self.physics.joints), jacobian[:, :, 3:], dim=2)
        return torch.cat([linear, jacobian[:, :, 3:]], dim=2)


class DrivingModel:
    """How the links of a driving robot move with its body velocity. All of them move along with the base."""

    def __init__(self, physics, robot):
        self._physics, names, device = physics, physics.body_names, physics.q.device
        self._bodies = torch.tensor([names.index(link.body) for link in robot.links], device=device)
        self._able = torch.tensor([float(top > 0) for top in robot.driving.top_speed], device=device)  # it cannot use the other directions

    link_position = property(lambda self: self._physics.body_q[:, self._bodies, :3])
    link_orientation = property(lambda self: self._physics.body_q[:, self._bodies, 3:])

    @property
    def link_jacobian(self):
        """From forward, sideways, up and turning to the velocity of each link (N x L x 6 x 4)."""
        x, y, z, w = self._physics.body_q[:, 0, 3:].unbind(1)
        ahead = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), torch.zeros_like(x)], 1)
        ahead = ahead / ahead.norm(dim=1, keepdim=True).clamp(min=1e-6)  # level, whatever the tilt
        up = torch.zeros_like(ahead)
        up[:, 2] = 1.0
        links = self.link_position - self._physics.body_q[:, :1, :3]
        columns = [axis[:, None].expand(links.shape) for axis in (ahead, torch.linalg.cross(up, ahead), up)]
        columns.append(torch.linalg.cross(up[:, None].expand(links.shape), links))
        linear = torch.stack(columns, 3)
        angular = torch.zeros_like(linear)
        angular[:, :, 2, 3] = 1.0
        return torch.cat([linear, angular], 2) * self._able


class ModelGroup:
    """The robot's motion model at this control step. See docs/interfaces/observation.md."""

    def __init__(self, dynamics):
        self._dynamics = dynamics

    @cached_property
    def _moving(self):
        self._dynamics.run_jacobian()
        return True

    @cached_property
    def link_position(self):
        return self._dynamics.physics.body_q[:, self._dynamics.bodies, :3]

    @cached_property
    def link_orientation(self):
        return self._dynamics.physics.body_q[:, self._dynamics.bodies, 3:]

    @cached_property
    def link_jacobian(self):
        return self._moving and self._dynamics.at_origins(self._dynamics.bodies)

    @cached_property
    def ee_jacobian(self):
        return self._moving and self._dynamics.at_origins([self._dynamics.ee])[:, 0]

    @cached_property
    def mass_matrix(self):
        self._dynamics.run_mass()
        return self._dynamics.mass

    @cached_property
    def gravity_torque(self):
        return self._dynamics.physics.gravity[:, self._dynamics.joints]

    @cached_property
    def coriolis_torque(self):
        self._dynamics.run_coriolis()
        return self._dynamics.coriolis
