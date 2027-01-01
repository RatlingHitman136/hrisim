# Behavior interface

A behavior decides what the person does next: walk somewhere, wait, slow down or pause. How they move is done for you, smoothly and at the physics rate.

Built in is [`sequence`](run-config.md#what-the-person-does), which goes through a list. Write your own if a list is not enough.

## What you provide

| Part | Required | Purpose |
| --- | --- | --- |
| `update(actor, time)` | Yes | Called once per control step. Gives the next activity |
| `reset(starting, actor)` | No | Prepares environments that start a new episode |
| `Params` | No | Settings from the config |

This person walks between two random places, and hesitates again and again on the way:

```python
import torch

from hrisim.scenario import Behavior


class Hesitant(Behavior):
    class Params(Behavior.Params):
        every_s: float = 2.0
        pause_s: float = 0.5

    def update(self, actor, time):
        x, y = actor.random(2).unbind(1)
        left = actor.number() % 2 == 0
        target = torch.stack([1 + x, torch.where(left, 1 + y, -1 - y)], dim=1)
        actor.start(actor.free(), "walk", target)
        actor.pace[:, 0] = torch.where(time % self.params.every_s < self.params.pause_s, 0.0, 1.0)
```

```yaml
  behavior:
    type: my_people:Hesitant
    params: {pause_s: 1}
```

## The actor

`actor` is the person in all environments at once. Every value has one row per environment.

| Name | Shape | Meaning |
| --- | --- | --- |
| `start(where, "walk", target, speed)` | | Gives the next activity where `where` is true and there is room. `target` is N × 2. `speed` in m/s, or left out for the usual one |
| `wait(where, seconds)` | | The next activity is to stay |
| `free()` | N | Where there is room for a next activity |
| `idle()` | N | Where the person has nothing to do any more |
| `number()` | N | Number of the next activity in this episode, from 0 |
| `random(count)` | N × count | Values from 0 to 1 for the next activity, at most 8. Always the same ones for the same activity of the same episode |
| `pace` | N × 1 | Write to it: 1 is the normal speed of the person's own clock, 0 a pause. Values outside are limited |
| `place` | N × 1 × 4 | Where the present activity ends: x, y, height of the floor and heading. In `reset` you can change x, y and heading, to begin elsewhere |
| `speed` | N | The usual walking speed in this episode |

## Good to know

- **Give the next activity early,** as soon as there is room. It starts at the exact moment in which the present one is over. If none is there, the person stands until one comes.
- **Every activity lasts at least 0.1 s.** So the next one is always there in time, and the person does not depend on how often the controller decides. Controllers need at least 12 Hz for that.
- **What depends on `time` or changes `pace`** takes effect at the next control step, so it can differ slightly between controllers with different rates.
- **`pace` changes gradually,** within 0.3 s from standing still to normal. The person slows down on their path, and can also freeze in the middle of a step.
- **Use `actor.random`,** not `torch.rand`. Otherwise the same seed gives another person.
- **Don't use `if` or `.item()` with tensors.** The computer would wait for the GPU at every step. `torch.where` does the same without waiting.
- **A target, speed or time that is not a number** is skipped: the person stays for 0.1 s. Such a `pace` is ignored. The results then have a warning.
- **The robot can't be seen here yet.** People who react to it are planned.
