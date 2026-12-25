"""Zones that move or change by themselves. The interface is described in docs/interfaces/zones.md."""

from typing import Annotated

import torch
from pydantic import Field

from hrisim.config import Params


class ZoneBehavior:
    """Moves one zone, in all environments at once.

    `zone` has the tensors `position`, `orientation`, `velocity`, `spin`, `margin` and `on`, one row per environment.
    Write to them in place. Between two calls the simulator keeps moving the zone at the velocity you set.
    """

    Params = Params

    def __init__(self, params):
        self.params = params

    def reset(self, starting, zone):
        """Prepare the environments where `starting` is true. Their zone is back at the position from the config."""

    def update(self, zone, time):
        """Called once per control step. `time` is the number of seconds since each episode started."""
        raise NotImplementedError


class BackAndForth(ZoneBehavior):
    """Moves in a straight line to a point and back again, at constant speed."""

    class Params(Params):
        travel: Annotated[list[float], Field(min_length=3, max_length=3)]  # meters in x, y and z
        speed: float = Field(gt=0)  # m/s

    def reset(self, starting, zone):
        if not hasattr(self, "start"):
            self.start = zone.position.clone()
        self.start[:] = torch.where(starting[:, None], zone.position, self.start)

    def update(self, zone, time):
        travel = torch.tensor(self.params.travel, device=time.device)
        duration = travel.norm().clamp(min=1e-6) / self.params.speed
        phase = (time / duration) % 2
        out = phase < 1
        zone.position[:] = self.start + torch.where(out, phase, 2 - phase)[:, None] * travel
        zone.velocity[:] = torch.where(out, 1.0, -1.0)[:, None] * travel / duration


BUILT_IN = {"back_and_forth": BackAndForth}
