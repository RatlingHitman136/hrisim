# Stage 4: Website

**Status: not started.** Part of the [plan for 0.1](README.md).

**Goal:** start, stop, watch and compare runs in the browser.

**Before coding:** `docs/interfaces/http-api.md` for you to review.

## Code to write

- `server/app.py`: the HTTP API, the access token, and passing Newton's viewer through.
- `server/runs.py`: the run queue, one program per run, and finding running ones again after a restart.
- `live.py`: the change queue, grid data once per second, and the open environment 20 times per second.
- `viewer.py`: draws a copy of one environment in its own thread, with zones in color, and records one environment for replay.
- `web/index.html`, `web/app.js`, `web/style.css`: run list, grid, and the open environment with live metrics and zone editing.
- `tracking.py`: logs settings and metrics to MLflow. If MLflow fails, the run continues.
- Delete `prototype/`, which is fully replaced by now.

## Automatic tests

- Most use a fake run, so they need no GPU.
- Ending a run by force leaves the server up and marks the run as failed. Restarting the server finds a run still going.
- Requests without a token are refused when the server is open to the network. Import paths are always refused.
- Final grid totals match the CSV. A zone edit applies at the next control step and marks the results as edited.
- Watching changes no results, and costs less than 5% of the run's time.

## Check it yourself

`uv run hrisim serve`, then start a run, open an environment, move a zone, stop the run, and find it in MLflow.

## Done when

You can do all of that without using the terminal again.
