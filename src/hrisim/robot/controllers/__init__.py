"""Controllers. The interface is described in docs/interfaces/controller.md."""

from hrisim.robot.controllers.base import Controller
from hrisim.robot.controllers.joint_pd import JointPD
from hrisim.robot.controllers.osc import OSC
from hrisim.robot.controllers.single import SingleRobot

BUILT_IN = {"joint_pd": JointPD, "osc": OSC}
__all__ = ["BUILT_IN", "OSC", "Controller", "JointPD", "SingleRobot"]
