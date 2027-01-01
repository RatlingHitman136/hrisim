"""What objects do next, such as the person. The interface is described in docs/interfaces/behavior.md."""

from typing import Annotated

import torch
from pydantic import Field, model_validator

from hrisim.config import Length, Params, Setting, at_least


class Behavior:
    """Decides what one object does next, in all environments at once.

    `actor` is that object. Give it an activity wherever it is `free`. It starts when the present one is over, so what
    happens does not depend on how often a controller decides. Don't use `if` or `.item()` on tensors: that would wait for the GPU.
    """

    Params = Params

    def __init__(self, params):
        self.params = params

    def reset(self, starting, actor):
        """Prepare the environments where `starting` is true. Their object is back at its place from the config."""

    def update(self, actor, time):
        """Called once per control step. `time` is the number of seconds since each episode started."""
        raise NotImplementedError


class Activity(Params):
    """One entry of a sequence: walk somewhere, or wait."""

    walk: Annotated[list[Setting], Field(min_length=2, max_length=2)] | None = None  # x and y
    speed: Length | None = None  # m/s, that of the person if left out
    wait: Annotated[Setting, at_least(0.1)] | None = None  # seconds

    @model_validator(mode="after")
    def one_of_them(self):
        if (self.walk is None) == (self.wait is None):
            raise ValueError("needs either walk or wait")
        if self.speed and not self.walk:
            raise ValueError("speed is only for walk")
        return self


class Sequence(Behavior):
    """Goes through a list, once or again and again. It never looks at the robot, so every controller meets the same person."""

    class Params(Params):
        activities: Annotated[list[Activity], Field(min_length=1)]
        repeat: bool = False

    def reset(self, starting, actor):
        if not hasattr(self, "walks"):
            # Per activity: x and y, or the seconds and nothing, then the speed.
            ranges = [[*(a.walk or (a.wait, a.wait)), a.speed or a.walk and a.walk[0] or a.wait] for a in self.params.activities]
            number = lambda pick: torch.tensor([[float(pick(r)) for r in row] for row in ranges], device=actor.device)
            self.low, self.span = number(lambda r: r.min), number(lambda r: r.max - r.min)
            self.walks = torch.tensor([a.walk is not None for a in self.params.activities], device=actor.device)
            self.fast = torch.tensor([a.speed is not None for a in self.params.activities], device=actor.device)
            self.first = next((i for i, a in enumerate(self.params.activities) if a.walk), None)
        if self.first is not None:  # they already look where they will go
            target, _, _ = self.draw(actor, torch.full((actor.num_envs,), self.first, device=actor.device))
            way = target - actor.place[:, 0, :2]
            turn = starting & (way.norm(dim=1) > 1e-3)
            actor.place[:, 0, 3] = torch.where(turn, torch.atan2(way[:, 1], way[:, 0]), actor.place[:, 0, 3])

    def draw(self, actor, number):
        """Target or seconds, the speed, and which entry of the list it is, for the activity with this number."""
        entry = (number % len(self.walks)).long()
        values = self.low[entry] + actor.random(3, number) * self.span[entry]
        return values[:, :2], torch.where(self.fast[entry], values[:, 2], actor.speed), entry

    def update(self, actor, time):
        number = actor.number()
        some = actor.free() & (self.params.repeat | (number < len(self.walks)))
        values, speed, entry = self.draw(actor, number)
        actor.start(some & self.walks[entry], "walk", values, speed)
        actor.wait(some & ~self.walks[entry], values[:, 0])


BUILT_IN = {"sequence": Sequence}
