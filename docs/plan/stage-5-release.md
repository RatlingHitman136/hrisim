# Stage 5: Release

**Status: done on 2026-12-20,** except that nobody has tried the container files yet. Part of the [plan for 0.1](README.md).

**Goal:** someone else can install it, trust it and continue a stopped run.

## Code to write

- `checkpoint.py`: saves finished episodes and counters. `hrisim resume <run folder>`, plus a button on the website.
- `controllers/single.py`: the wrapper for controllers written for one robot.
- `runner.py`: the optional `target_precision` rule.
- `Dockerfile` and `compose.yaml`.
- Docs: quick start, and how to add your own controller, task and zone behavior.

Left out on purpose: tests on GitHub, and a guide for adding a robot, because 0.1 supports one robot.

## Automatic tests

- A run stopped halfway and resumed has the same rows and starting conditions as an uninterrupted one. So does one that was ended by force.
- Two runs of the same config with different seeds agree within their uncertainty.
- The example controller from the docs runs exactly as written.

## Check it yourself

Follow the [quick start](../quick-start.md) on a clean machine or in a fresh container.

## Done when

That works without extra help and all tests pass. Publishing to GitHub waits for your explicit OK.

## Result

| Goal | Result |
| --- | --- |
| A run stopped halfway and resumed equals an uninterrupted one | Yes: the same episodes, starts and results. Also after being ended by force, from the last checkpoint, with a controller of your own |
| Different seeds agree within their uncertainty | Yes, for success, violations, path length and effort, with settings under which about half of the episodes succeed |
| The quick start works as written | A test runs its controller and config from the page itself. It was also followed in a fresh copy with empty caches, up to resuming a run |
| Container | Written, but never built: no computer with Docker was at hand |
| Speed | As before: 2.0 times real time with the human, 1.6 with the filter as well |
| Automatic tests | 158 in total. Without a GPU, 156 pass and the two speed tests are skipped. With one, all pass, the speed tests run on their own. Of 24 faults put into the new code on purpose, the tests caught 22; after two more checks they catch all |

Found on the way, and fixed:

- Reading `robot.joint_torque` crashed in every run with a human. Nothing built in reads it, so it had not shown.
- The first example controller for the quick start slowed down near the person, which made violations more frequent, 27% instead of 23%. The one that is there now backs off, and has 2%.
