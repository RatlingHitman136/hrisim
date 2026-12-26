"""Controllers. The interface is described in docs/interfaces/controller.md."""

from hrisim.robot.controllers.base import Controller
from hrisim.robot.controllers.drive_to import DriveTo
from hrisim.robot.controllers.joint_pd import JointPD
from hrisim.robot.controllers.osc import OSC
from hrisim.robot.controllers.single import SingleRobot

BUILT_IN = {"joint_pd": JointPD, "osc": OSC, "drive_to": DriveTo}
__all__ = ["BUILT_IN", "OSC", "Controller", "DriveTo", "JointPD", "SingleRobot"]
