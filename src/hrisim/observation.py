"""What controllers and tasks can read. Every field is described in docs/interfaces/observation.md."""

from types import SimpleNamespace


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
        return (self._physics.drive_torque + self._physics.gravity)[:, : self._physics.arm]

    @property
    def gripper_opening(self):
        return self._physics.q[:, self._physics.fingers].mean(1) / self._physics.open
