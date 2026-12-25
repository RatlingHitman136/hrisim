"""What controllers and tasks can read. Every field is described in docs/interfaces/observation.md."""

from functools import cached_property
from types import SimpleNamespace

import newton
import torch
import warp as wp

from hrisim.kinematics import recorded
from hrisim.zones import NOT_VALID


class Observation:
    """Groups of tensors. Reading a group that was not asked for is an error that names it."""

    def __init__(self, reader, **groups):
        self._reader = reader
        self.__dict__.update(groups)

    def __getattr__(self, name):
        raise AttributeError(f"{self.__dict__.get('_reader')} reads the observation group '{name}' without asking for it. Add it to `groups`")


def robot_group(physics, robot):
    """Views of simulator memory, so they are always current."""
    ee = physics.body_names.index(robot.end_effector)
    return RobotGroup(
        physics,
        joint_position=physics.q[:, : physics.arm],
        joint_velocity=physics.qd[:, : physics.arm],
        ee_position=physics.body_q[:, ee, :3],
        ee_orientation=physics.body_q[:, ee, 3:],
        ee_linear_velocity=physics.body_qd[:, ee, :3],
        ee_angular_velocity=physics.body_qd[:, ee, 3:],
    )


class RobotGroup(SimpleNamespace):
    def __init__(self, physics, **fields):
        super().__init__(**fields)
        self._physics = physics

    @property
    def joint_torque(self):
        arm = slice(self._physics.arm)  # only the arm: a human adds columns to one of the two
        return self._physics.drive_torque[:, arm] + self._physics.applied[:, arm]

    @property
    def gripper_opening(self):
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
        self.physics, self.n, self.arm = physics, physics.n, physics.arm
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
        self.jacobian = wp.to_torch(jacobian)[:: physics.articulations].view(self.n, -1, 6, size)[..., : self.arm]
        self.mass = wp.to_torch(mass)[:: physics.articulations, : self.arm, : self.arm]
        self.coriolis = wp.to_torch(coriolis).view(self.n, -1)[:, : self.arm]

    def at_origins(self, bodies):
        """Newton gives the motion of each body's center of mass. This moves it to the body's origin."""
        pose, jacobian = self.physics.body_q[:, bodies], self.jacobian[:, bodies]
        u, w, center = pose[..., 3:6], pose[..., 6:], self.center[bodies].expand(self.n, -1, -1)
        center = center + 2 * torch.linalg.cross(u, torch.linalg.cross(u, center) + w * center)
        linear = jacobian[:, :, :3] + torch.linalg.cross(center[..., None].expand(-1, -1, -1, self.arm), jacobian[:, :, 3:], dim=2)
        return torch.cat([linear, jacobian[:, :, 3:]], dim=2)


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
        return self._dynamics.physics.gravity[:, : self._dynamics.arm]

    @cached_property
    def coriolis_torque(self):
        self._dynamics.run_coriolis()
        return self._dynamics.coriolis
