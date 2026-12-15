"""Robot descriptions. See docs/interfaces/robot.md."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Link:
    """One robot link. Capsules are (end, end, radius) in the frame of the body."""

    name: str
    body: str
    capsules: tuple = ()


@dataclass(frozen=True)
class Robot:
    name: str
    file: Callable[[], Path]
    joints: tuple
    lower: tuple
    upper: tuple
    max_velocity: tuple
    max_torque: tuple
    deceleration: float
    motor_inertia: tuple
    velocity_gain: tuple
    home: tuple
    finger_joints: tuple
    finger_travel: float
    finger_inertia: float
    finger_gains: tuple
    end_effector: str
    links: tuple

    @property
    def link_names(self):
        return [link.name for link in self.links]


def get(name):
    """The robot with this name, or None."""
    from hrisim.robots.franka_fr3 import FR3

    return {FR3.name: FR3}.get(name)
