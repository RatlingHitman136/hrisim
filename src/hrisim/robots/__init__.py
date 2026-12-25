"""Robot descriptions. The format is described in docs/interfaces/robot.md."""

from hrisim.robots.base import Link, Robot
from hrisim.robots.franka_fr3 import FR3

BUILT_IN = {FR3.name: FR3}
__all__ = ["BUILT_IN", "FR3", "Link", "Robot"]
