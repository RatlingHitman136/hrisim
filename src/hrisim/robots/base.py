from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Link:
    """One robot link. Capsules are (end, end, radius) in the frame of the body."""

    name: str
    body: str
    capsules: tuple = ()
    still: bool = False  # it never moves, so zones ignore it unless they name it


@dataclass(frozen=True)
class Robot:
    """What the simulator needs to know about a robot beyond its model file. See docs/interfaces/robot.md."""

    name: str
    file: Callable[[], Path]  # URDF, MJCF (.xml) or USD
    joints: tuple  # those that the controller commands. They have to follow one another in the file
    lower: tuple
    upper: tuple
    max_velocity: tuple
    max_torque: tuple
    deceleration: float
    motor_inertia: tuple
    velocity_gain: tuple
    home: tuple
    links: tuple
    fixed_base: bool = True  # bolted down, or free to move
    start_height: float = 0.0  # of a free base, in meters
    floor: float = 0.0  # height of the floor that people walk on
    end_effector: str | None = None
    finger_joints: tuple = ()  # the gripper, if there is one
    finger_travel: float = 0.0
    finger_inertia: float = 0.0
    finger_gains: tuple = (0.0, 0.0)

    @property
    def link_names(self):
        return [link.name for link in self.links]

    @property
    def parts(self):
        """What tasks and controllers can ask for in `needs`."""
        return {name for name in ("fixed_base", "end_effector") if getattr(self, name)} | ({"gripper"} if self.finger_joints else set())
