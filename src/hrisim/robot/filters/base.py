from typing import NamedTuple

import torch

from hrisim.config import Params


class Filtered(NamedTuple):
    command: torch.Tensor
    changed: torch.Tensor  # true where the filter altered the command
    no_safe_command: torch.Tensor  # true where no command could satisfy all zones


class Filter:
    """Takes a command and returns a safer one, for every environment at once.

    `accepts` lists the kinds of command it can handle and `returns` is the kind it gives back, or None for the one it
    got. `groups` and `needs` work as for controllers.
    """

    accepts = ("joint_velocity",)
    returns = "joint_velocity"
    groups = ()
    fixed_margins = False  # whether it relies on margins that do not depend on speed, as `zones.planes` has them
    Params = Params

    def __init__(self, context, params):
        """context: num_envs, device, period (seconds between control steps), robot."""
        self.context, self.params = context, params

    def reset(self, starting):
        """Called at every control step. `starting` is true for environments that begin a new episode."""

    def apply(self, observation, command):
        """Return a Filtered."""
        raise NotImplementedError
