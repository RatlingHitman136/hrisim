"""What the robot knows about the human: where they were when a sensor last looked, not where they are now."""

import torch
import warp as wp

from hrisim.simulator.objects import new_body

FIELDS = ("position", "orientation", "linear", "angular")


class Sensing:
    def __init__(self, human, every, num_envs, device):
        """every: control steps between two looks."""
        self.every, self.seen = every, new_body(num_envs, device, human.body.position.shape[1])
        self.pairs = [(wp.to_torch(getattr(self.seen, name)), wp.to_torch(getattr(human.body, name))) for name in FIELDS]

    def look(self, steps):
        """Called at every control step. Each environment looks at its first step and then at a fixed rate."""
        due = (steps % self.every == 0)[:, None, None]
        for seen, true in self.pairs:
            seen[:] = torch.where(due, true, seen)
