"""Tasks. The interface is described in docs/interfaces/task.md."""

from hrisim.tasks.base import Task
from hrisim.tasks.reach import Reach

BUILT_IN = {"reach": Reach}
__all__ = ["BUILT_IN", "Reach", "Task"]
