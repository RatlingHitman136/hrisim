"""What the robot and the simulator exchange, and nothing else.

`robot/` holds what would also exist on a real robot: its description, firmware, controllers and safety filters.
`simulator/` holds what replaces reality. The first never imports the second, which tests/test_layout.py checks.

    simulator --Observation--> controller, filters --command--> drive --Motors--> simulator
"""

from dataclasses import dataclass
from typing import Any

COMMANDS = ("joint_velocity", "joint_position", "end_effector_pose", "joint_torque", "body_velocity")  # what a controller can return
DIRECTIONS = ("forward", "sideways", "up", "turning")  # the columns of a body velocity, as seen from the robot: m/s, and rad/s for turning
GROUPS = ("meta", "robot", "task", "zones", "human", "model")  # what it can read, see docs/interfaces/observation.md


class Observation:
    """Groups of tensors. Reading a group that was not asked for is an error that names it."""

    def __init__(self, reader, **groups):
        self._reader = reader
        self.__dict__.update(groups)

    def __getattr__(self, name):
        raise AttributeError(f"{self.__dict__.get('_reader')} reads the observation group '{name}' without asking for it. Add it to `groups`")


@dataclass
class Motors:
    """The robot's motors and joint sensors, as Warp arrays with one row per environment. The drive works with these alone."""

    speed: Any  # measured speed of the commanded joints
    weight: Any  # what gravity does to every joint of the robot, as the torque that would hold it
    target: Any  # the speed that each commanded joint should have
    force: Any  # extra torque on every joint of the robot
    names: tuple  # the joint behind each column of `weight` and `force`
    first: int  # the column of the first commanded joint in them
    pose: Any = None  # where the base is and how it is turned
    motion: Any = None  # speed of its center of mass, and how fast it turns
    thrust: Any = None  # what each rotor should push with, if there are any
    position: Any = None  # measured position of the commanded joints
