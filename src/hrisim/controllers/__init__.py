"""Controllers. The interface is described in docs/interfaces/controller.md."""

from hrisim.controllers.base import Controller
from hrisim.controllers.joint_pd import JointPD

BUILT_IN = {"joint_pd": JointPD}
__all__ = ["BUILT_IN", "Controller", "JointPD"]
