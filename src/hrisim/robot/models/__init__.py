"""The robots that are built in. How to describe one is explained in docs/interfaces/robot.md."""

from hrisim.robot.description import Robot
from hrisim.robot.models.cart import CART
from hrisim.robot.models.crazyflie_2 import CRAZYFLIE
from hrisim.robot.models.franka_fr3 import FR3
from hrisim.robot.models.unitree_go2 import GO2

BUILT_IN = {robot.name: robot for robot in (FR3, CART, CRAZYFLIE, GO2)}
__all__ = ["BUILT_IN", "CART", "CRAZYFLIE", "FR3", "GO2", "Robot"]
