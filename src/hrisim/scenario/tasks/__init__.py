"""Tasks. The interface is described in docs/interfaces/task.md."""

from hrisim.scenario.tasks.base import Object, Task
from hrisim.scenario.tasks.go_to import GoTo
from hrisim.scenario.tasks.pick_and_place import PickAndPlace
from hrisim.scenario.tasks.reach import Reach

BUILT_IN = {"reach": Reach, "pick_and_place": PickAndPlace, "go_to": GoTo}
__all__ = ["BUILT_IN", "GoTo", "Object", "PickAndPlace", "Reach", "Task"]
