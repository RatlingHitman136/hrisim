# Stage 5: Release

**Status: not started.** Part of the [plan for 0.1](README.md).

**Goal:** someone else can install it, trust it and continue a stopped run.

## Code to write

- `checkpoint.py`: saves finished episodes, counters and zone edits. `hrisim resume <run folder>`, plus a button on the website.
- `controllers/single.py`: the wrapper for controllers written for one robot.
- `runner.py`: the optional `target_precision` rule.
- `Dockerfile`, `compose.yaml`, and a GitHub workflow that runs the CPU tests.
- Docs: quick start, and how to add your own controller, task, zone behavior and robot.

## Automatic tests

- A run stopped halfway and resumed has the same number of rows and the same starting conditions as an uninterrupted one.
- Two runs of the same config with different seeds agree within their uncertainty.
- The example controller from the docs runs exactly as written.

## Check it yourself

follow the quick start on a clean machine or in a fresh container.

## Done when

That works without extra help and all tests pass. Publishing to GitHub waits for your explicit OK.
