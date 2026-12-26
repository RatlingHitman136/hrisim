from hrisim.config import Params


class Controller:
    """Turns one observation into one command for every environment.

    Set `mode` to the kind of command `act` returns, and `groups` to the observation groups it needs beyond
    `meta`, `robot` and `task`. Subclass `Params` for your own settings.
    """

    mode = "joint_velocity"
    groups = ()
    Params = Params
    needs = ()  # what the robot must have: "end_effector", "fixed_base", "driving" or "gripper"

    def __init__(self, context, params):
        """context: num_envs, device, period (seconds between control steps), robot, and for arms inverse_kinematics."""
        self.context, self.params = context, params

    def reset(self, starting):
        """Called at every control step. `starting` is true for environments that begin a new episode."""

    def act(self, observation):
        """Return the command, one row per environment."""
        raise NotImplementedError
