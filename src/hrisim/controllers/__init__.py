"""Controllers. The interface is described in docs/interfaces/controller.md."""

from hrisim.controllers.base import Controller
from hrisim.controllers.joint_pd import JointPD
from hrisim.controllers.osc import OSC
from hrisim.controllers.single import SingleRobot

BUILT_IN = {"joint_pd": JointPD, "osc": OSC}
__all__ = ["BUILT_IN", "OSC", "Controller", "JointPD", "SingleRobot"]
