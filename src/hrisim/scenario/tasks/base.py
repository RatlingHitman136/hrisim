from dataclasses import dataclass

from hrisim.config import Params


@dataclass(frozen=True)
class Object:
    """A box that lies free in the scene. shortcut: boxes only, which pick_and_place needs; add shapes when a task asks for them."""

    name: str
    size: tuple  # full lengths in meters
    mass: float = 0.1  # kg
    friction: float = 1.0


class Task:
    """Defines the goal and what counts as success or failure, for all environments at once."""

    Params = Params
    uses_orientation = False
    needs = ()  # what the robot must have: "end_effector", "fixed_base", "driving" or "gripper"

    @classmethod
    def objects(cls, params):
        """The objects that the scene needs. Called once, before the scene is built."""
        return []

    def __init__(self, context, params):
        """context: num_envs, device, period (seconds between control steps), robot, and for arms forward_kinematics.

        With objects also: `objects` (their position, orientation, linear_velocity and angular_velocity, N x K x 3 or 4,
        always current), `place(position, orientation)` to put them somewhere at reset, and `held` (N), whether the
        gripper holds the first object.
        """
        self.context, self.params = context, params

    def reset(self, starting, random):
        """Choose new goals where `starting` is true. All randomness must come from `random.uniform(count)`."""
        raise NotImplementedError

    def goal(self):
        """The final goal: positions (N x 3) and orientations (N x 4)."""
        raise NotImplementedError

    def target(self):
        """Where the end effector should go next, and the gripper opening (N, or None to leave it as it is)."""
        return (*self.goal(), None)

    def status(self, observation):
        """Two true-or-false values per environment: succeeded and failed."""
        raise NotImplementedError

    def extra_observations(self):
        """Named tensors of your own, one row per environment, added to the `task` group."""
        return {}

    def extra_metrics(self):
        """Named values of your own, one per environment, saved for every episode when it ends.

        Called once before the run to learn the names, so it must return the same names every time.
        """
        return {}
