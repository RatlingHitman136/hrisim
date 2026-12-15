"""Tasks. The interface is described in docs/interfaces/task.md."""

from hrisim.tasks.base import Object, Task
from hrisim.tasks.pick_and_place import PickAndPlace
from hrisim.tasks.reach import Reach

BUILT_IN = {"reach": Reach, "pick_and_place": PickAndPlace}
__all__ = ["BUILT_IN", "Object", "PickAndPlace", "Reach", "Task"]
