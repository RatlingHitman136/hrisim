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
class Driving:
    """How a robot follows a body velocity: forward, sideways, up (m/s) and turning (rad/s), as seen from the robot.

    Every tuple has one number for each of these four. A top speed of 0 means that it cannot move that way.
    """

    top_speed: tuple
    acceleration: tuple  # how much faster it can get per second
    braking: tuple  # how much slower it can get per second, also in a protective stop
    wheels: tuple  # for each joint, how fast it turns for a speed of 1 in each of the four directions

    def __post_init__(self):
        if any(len(row) != 4 for row in (self.top_speed, self.acceleration, self.braking, *self.wheels)):
            raise ValueError("driving: needs four numbers each, for forward, sideways, up and turning")
        if any(top > 0 and min(rates) <= 0 for top, *rates in zip(self.top_speed, self.acceleration, self.braking)):
            raise ValueError("driving: every direction with a top speed needs an acceleration and braking above 0")

    @property
    def change_time(self):
        """Seconds between standing still and top speed, for starting or for stopping, whichever takes longer."""
        return max(top / rate for rates in (self.acceleration, self.braking) for top, rate in zip(self.top_speed, rates) if top)


@dataclass(frozen=True)
class Robot:
    """What one needs to know about a robot beyond its model file. See docs/interfaces/robot.md."""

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
    compensated: tuple | None = None  # joints that hold up their own weight. None: all with a fixed base, otherwise none
    floor: float = 0.0  # height of the floor that people walk on
    driving: Driving | None = None  # for robots that follow a body velocity
    end_effector: str | None = None
    finger_joints: tuple = ()  # the gripper, if there is one
    finger_travel: float = 0.0
    finger_inertia: float = 0.0
    finger_gains: tuple = (0.0, 0.0)

    @property
    def link_names(self):
        return [link.name for link in self.links]

    def compensates(self, joint):
        """Whether the robot itself keeps gravity from moving this joint, so that its controller does not have to."""
        return self.fixed_base if self.compensated is None else joint in self.compensated

    @property
    def parts(self):
        """What tasks and controllers can ask for in `needs`."""
        return {name for name in ("fixed_base", "end_effector", "driving") if getattr(self, name)} | ({"gripper"} if self.finger_joints else set())
