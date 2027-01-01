from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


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
    wheels: tuple = ()  # for each joint, how fast it turns for a speed of 1 in each of the four directions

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
class Rotors:
    """The propellers of a robot that flies. All of them push along the up axis of its body."""

    places: tuple  # x and y of each one on the body, in meters
    twists: tuple  # how strongly each one turns the body around the up axis, in newton meters per newton. Positive is to the left
    max_thrust: float  # of each one, in newtons
    lag: float  # seconds that the thrust is behind what is wanted

    def __post_init__(self):
        if len(self.places) != len(self.twists):
            raise ValueError(f"rotors: there are {len(self.places)} places, but {len(self.twists)} twists")
        if np.linalg.matrix_rank(self.effects()) < 4:
            raise ValueError("rotors: they cannot tilt and turn the robot in every direction. It takes four or more, not in one line, and twists both ways")

    def effects(self, center=(0.0, 0.0)):
        """What one newton from each rotor does to the body: a push up, and a twist around x, y and z (4 x R). center: of mass."""
        x, y = np.array(self.places, dtype=float).T
        return np.stack([np.ones(len(x)), y - center[1], center[0] - x, np.array(self.twists)])

    def shares(self, center=(0.0, 0.0)):
        """The other way round: how much of a push and of each twist every rotor has to give (R x 4)."""
        return np.linalg.pinv(self.effects(center))


@dataclass(frozen=True)
class Walking:
    """How a robot with legs walks: a policy, trained elsewhere, tells the joints where to go. See docs/interfaces/robot.md for what it sees."""

    policy: Callable[[], Path]  # a small network, saved with TorchScript
    rate_hz: int  # how often it decides
    action_scale: float  # radians that a joint should be away from `home`, for each 1 that the policy says
    stiffness: tuple  # of each joint, in newton meters per radian that it is away from there. Its damping is `velocity_gain`


@dataclass(frozen=True, kw_only=True)
class Robot:
    """What one needs to know about a robot beyond its model file. See docs/interfaces/robot.md."""

    name: str
    file: Callable[[], Path]  # URDF, MJCF (.xml) or USD
    links: tuple
    joints: tuple = ()  # those that the controller commands. They have to follow one another in the file
    lower: tuple = ()
    upper: tuple = ()
    max_velocity: tuple = ()
    max_torque: tuple = ()
    deceleration: float = 0.0
    motor_inertia: tuple = ()
    velocity_gain: tuple = ()
    position_gain: tuple = ()  # in Nm per radian, only to follow commanded positions. `velocity_gain` is its damping
    home: tuple = ()
    fixed_base: bool = True  # bolted down, or free to move
    start_height: float = 0.0  # of a free base, in meters
    compensated: tuple | None = None  # joints that hold up their own weight. None: all with a fixed base, otherwise none
    floor: float = 0.0  # height of the floor that people walk on
    driving: Driving | None = None  # for robots that follow a body velocity
    rotors: Rotors | None = None  # for robots that fly
    walking: Walking | None = None  # for robots with legs
    end_effector: str | None = None
    finger_joints: tuple = ()  # the gripper, if there is one
    finger_travel: float = 0.0
    finger_inertia: float = 0.0
    finger_gains: tuple = (0.0, 0.0)

    def __post_init__(self):
        for part in ("lower", "upper", "max_velocity", "max_torque", "motor_inertia", "velocity_gain", "home"):
            if len(getattr(self, part)) != len(self.joints):
                raise ValueError(f"the robot '{self.name}' has {len(self.joints)} joints, but {part} has {len(getattr(self, part))} values")
        if self.position_gain and len(self.position_gain) != len(self.joints):
            raise ValueError(f"the robot '{self.name}' needs one position_gain for each of its {len(self.joints)} joints")
        if self.joints and self.deceleration <= 0:
            raise ValueError(f"the robot '{self.name}' needs a deceleration above 0 to stop its joints")
        if self.rotors and (self.fixed_base or not self.driving or self.joints):
            # shortcut: nothing moves on a robot that flies, extend FlightDrive when one has to carry an arm
            raise ValueError(f"the robot '{self.name}' has rotors, so it needs fixed_base=False, a `driving` and no joints")
        if self.walking and (self.fixed_base or not self.driving or not self.joints or self.driving.wheels):
            raise ValueError(f"the robot '{self.name}' walks, so it needs fixed_base=False, joints, and a `driving` without wheels")
        if self.walking and len(self.walking.stiffness) != len(self.joints):
            raise ValueError(f"the robot '{self.name}' has {len(self.joints)} joints, but walking.stiffness has {len(self.walking.stiffness)} values")

    @property
    def link_names(self):
        return [link.name for link in self.links]

    def compensates(self, joint):
        """Whether the robot itself keeps gravity from moving this joint, so that its controller does not have to."""
        return self.fixed_base if self.compensated is None else joint in self.compensated

    @property
    def lag(self):
        """Seconds that the robot is behind a wanted speed: one that flies has to lean first."""
        return 6 * self.rotors.lag if self.rotors else 0.0

    @property
    def parts(self):
        """What tasks and controllers can ask for in `needs`."""
        return {name for name in ("fixed_base", "end_effector", "driving") if getattr(self, name)} | ({"gripper"} if self.finger_joints else set())
