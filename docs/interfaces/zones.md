# Zones

**Status: draft.** Shared conventions and shape letters are in the [interfaces overview](README.md).

A zone is a region the robot must stay out of, or must stay inside. Zones are data: they are written in the run config and can be changed while a run is going. They never push on anything. They are only measured.

## What defines a zone

| Property | Meaning | Default |
| --- | --- | --- |
| `name` | Unique name, used in logs, metrics and live editing | Required |
| `shape` | Sphere, capsule, box or half-space, with its dimensions | Required |
| `rule` | `keep_out` or `keep_in` | `keep_out` |
| `attach_to` | What the zone moves with | The environment, so it stays still |
| `position`, `orientation` | Pose relative to what it is attached to | Centered, not rotated |
| `margin` | Extra distance to keep from the boundary | 0 |
| `separation` | The margin also covers [the distance needed to stop](#margins-that-depend-on-speed). Only for zones that follow the human | Off |
| `active` | Time windows within the episode when the zone applies | Always |
| `links` | Which robot links it applies to | All moving links and the payload |

In the config, a zone looks like this:

```yaml
- name: shelf
  shape: {type: sphere, radius: {min: 0.05, max: 0.15}}
  position: [0.45, -0.3, 0.45]
  active: [[0.5, 10]]        # from 0.5 to 10 seconds
  links: [hand, left_finger, right_finger]
```

To protect a person, attach a zone to them. `human` covers the whole body, and a body link such as `right_hand` carries any shape:

```yaml
- name: person
  attach_to: human           # shape and position come from the body
  margin: 0.05
- name: bubble
  attach_to: right_hand
  shape: {type: sphere, radius: 0.3}
```

The other shapes are `{type: capsule, radius: …, length: …}`, `{type: box, size: [x, y, z]}` and `{type: half_space}`.

A fixed base is left out by default because it can never move out of a zone. A base that moves always counts. Leaving out further links is useful too, for example when a hand has to reach into an area that the elbow must avoid.

### Shapes

| Shape | Dimensions |
| --- | --- |
| Sphere | Radius |
| Capsule | Radius, and length between the centers of the two end caps, along local z |
| Box | Full side lengths in x, y and z, not half lengths |
| Half-space | None. The boundary is the local x-y plane and the zone fills the side below it |

![The four zone shapes with their dimensions, in the zone's own axes](../images/zone-shapes.svg)

### What a zone can be attached to

- **The environment:** the zone stays still.
- **A human link,** such as `right_hand`: the zone follows it.
- **A task object,** by name: the zone follows it. *Not available yet.*

To protect the whole human, the config accepts `human` as a shortcut. It creates one capsule zone per body link, matching that link's size, so it uses ten slots. In the results they are called `person_head`, `person_right_hand` and so on.

### Margins that depend on speed

A robot that moves fast needs more room to stop than one that creeps. With `separation`, a zone around the person asks for the distance that is needed to stop before contact, at the present speed of both:

```yaml
- name: person
  attach_to: human
  margin: 0.05
  separation: {}
```

| Field | Meaning | Default |
| --- | --- | --- |
| `person_speed` | How fast the person is assumed to come closer, in m/s. Without it, their real speed counts | Measured |
| `resume_distance` | Clearance that must be left before the robot goes on after a protective stop, in meters. More means fewer stops, but longer ones | 0.1 |

The idea is speed and separation monitoring, as in ISO/TS 15066:

`S = vh × (Tr + Ts) + vr × Tr + Ss + C + Z`

| Part | Meaning | Here |
| --- | --- | --- |
| `vh` | Speed of the person toward the robot | That of the body part, or `person_speed` |
| `vr` | Speed of the robot toward the person | That of the link |
| `Tr` | Reaction time | [`monitor.reaction_time_s`](run-config.md#monitor), one physics step until the monitor notices, and for a drone the time it takes to lean |
| `Ts`, `Ss` | Time and distance to stop | From the speed and the brakes: `monitor.joint_deceleration` for an arm, [`braking`](robot.md#driving) for robots that drive or fly |
| `C`, `Z` | How far a person gets before they are noticed, and the error of measured positions | Both are part of `margin` |

Example: a robot at 1 m/s and a person at 1.6 m/s, with 0.1 s to react and brakes of 5 m/s², need 0.68 m plus the margin. Who moves away needs nothing for their own part.

- **It is part of clearance,** so violations, the protective stop and what controllers see all work with it. Controllers get it for the person as last seen, the monitor and the metrics for the true one.
- **Each pair of link and body part counts on its own,** with its own speeds. A link is checked at its nearest point and at both ends, because an end can be further away but faster.
- **An arm's distance is added up joint by joint.** Joints stop at different times, so one that brings the hand closer can outlast one that takes it away. Only the first kind counts, and the curve of the path is included. In real protective stops from random speeds, no link went more than 5 mm further than calculated, but the calculated distance was about twice the real one when all seven joints turn.

**What it does not cover**

- **This is inspired by the standard, and does not make anything compliant with it.** The formula comes from open papers that quote ISO/TS 15066 ([survey](https://arxiv.org/abs/2108.07206), [version with integrals](https://arxiv.org/abs/2103.01818)). Nobody has checked it against the text of the standard, which is now part of ISO 10218-2:2025.
- **A robot or person that speeds up during the reaction time** can need more, because the formula takes the present speeds. Put some room for that into `margin`, or set `person_speed`.
- **A drone slows down gently at the end.** It can take half a second longer than calculated until it hovers. The distance is covered, but not how far a person walks meanwhile.
- **Robots with legs** are refused. While the Go2 stops, its body sways by 3 cm and its legs step up to 9 cm further than calculated, so use a fixed margin.
- **The [CBF filter](controller.md#built-in-cbf-filter)** is refused too, because it knows only fixed margins. `zones.planes` has only the fixed margin as well, and so has the picture in the viewer.

On the CPU, a control step of `examples/reach_human_speed.yaml` takes about twice as long as with a fixed margin. It has not been measured on a GPU yet.

`examples/reach_human_speed.yaml` uses it together with the protective stop. Its arm mostly rests at the goal when the person comes close, so there it changes little. It matters when the robot is fast: an arm that swept past a reaching person at 1 rad/s still moved at up to 0.40 m/s within the margin of 5 cm when that was fixed, and at no more than 0.04 m/s with `separation` (128 episodes each, with protective stops).

Starts that are too close are drawn again, and `separation` counts for that too. So two runs with and without it can have different starts.

## What is measured

One number sums up each pair of robot link and zone: **clearance**, the distance left before a violation, with the margin already subtracted.

| Clearance | Meaning |
| --- | --- |
| Positive | Allowed, with this much room left |
| Zero | On the limit |
| Negative | Violated, by this depth |

![Clearance in three cases: keep-out allowed, keep-out violated and keep-in allowed](../images/clearance.svg)

The sign means the same for both rules. For `keep_in`, clearance is the room left before any part of the link leaves the zone. A controller can therefore treat all zones alike.

Each pair also has the closest points, the direction that increases clearance fastest and the zone's velocity at that point. The fields are listed in [observation.md](observation.md#zones).

**Rules that make these values safe to use**

- Pairs that do not apply are marked as not valid, and their clearance is 1000 m. A large finite value is used because infinity can turn into invalid numbers in later arithmetic.
- The direction is always a unit vector. Where it is undefined, such as at the exact center of a sphere, a fixed one is used.
- The margin is part of clearance, but the closest points lie on the zone's real surface, without the margin.

## When a violation counts

- A violation is a negative clearance on any physics step, not only at control steps.
- Checks happen at separate instants. At 500 steps per second, a link moving at 2 m/s travels 4 mm between checks, so zones thinner than that can be missed.
- Robot speed is recorded with each violation. This separates a robot driving into a zone from a zone moving onto a stopped robot.

**Separation is not clearance.** Separation is the distance between the surfaces of the robot and the human body, without any zone or margin. Because the two do not collide in physics, a separation of zero or less is how contact is recorded. It is measured whenever a run has a human, even if no zone is attached to them.

## Several zones at once

Each zone is checked on its own. With two `keep_in` zones, a link must be inside both. Joining two `keep_in` zones into one larger allowed area is not supported in the first version.

## Changing zones during a run

Zones can be added, moved, resized, switched on or off and removed, from the website, the HTTP API or code.

- Zones are addressed by name.
- A change applies to all environments or to a chosen list.
- It takes effect at the start of the next control step, never in the middle of one.
- A new zone needs a free slot. The number of slots is set by `zones.capacity` and cannot grow during a run, because that would force GPU memory to be rebuilt.
- Every change is written to `changes.jsonl` with its time. The results are marked as edited, since the config alone no longer describes the run.
- Zones that follow the human or have a behavior can only change their margin and whether they are on.
- Removing a zone switches it off for good. Its slot stays used, so earlier violations keep its name.

The exact requests are in [http-api.md](http-api.md#live-connection). In your own code, the same request goes to `simulation.zones.edit(change)`.

## Adding your own zone behavior

A zone behavior controls how one zone moves or changes, for example a zone that follows a conveyor. It provides two parts:

| Part | Required | Purpose |
| --- | --- | --- |
| `update` | Yes | Sets the zone's pose, velocity, margin and on/off state in every environment |
| `reset` | No | Prepares environments that start a new episode |

`update` runs once per control step. Between calls, the simulator keeps moving the zone at the velocity you set, so the zone stays smooth at the physics rate. If the velocity does not match the motion, the zone will jump at each control step and the CBF filter will react to the wrong speed.

This is a complete behavior, a zone that grows for as long as the episode lasts:

```python
from hrisim.scenario import ZoneBehavior


class Grows(ZoneBehavior):
    class Params(ZoneBehavior.Params):
        rate: float = 0.01  # meters per second

    def update(self, zone, time):
        zone.margin[:] = self.params.rate * time
```

`zone` has the tensors `position`, `orientation`, `velocity`, `spin` (angular velocity), `margin` and `on`, one row per environment. Write to them in place. In the config, name your class like a controller:

```yaml
  behavior:
    type: my_zones:Grows
    params: {rate: 0.02}
```

One behavior is built in: `back_and_forth` moves a zone along `travel`, given as `[x, y, z]` in meters, and back again at `speed`. A zone can follow the human or have a behavior, but not both.

New **shapes** are not an extension point yet, since each one needs its own GPU distance calculation.

## Open decisions

| Question | Proposal |
| --- | --- |
| Can one zone differ between environments? | Yes. Position, size and margin accept random ranges, and edits can target chosen environments |
| Do zones check the gripper fingers separately? | Yes. They are links like any other |
