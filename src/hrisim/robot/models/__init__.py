"""The robots that are built in. How to describe one is explained in docs/interfaces/robot.md."""

from hrisim.robot.description import Robot
from hrisim.robot.models.franka_fr3 import FR3

BUILT_IN = {FR3.name: FR3}
__all__ = ["BUILT_IN", "FR3", "Robot"]
