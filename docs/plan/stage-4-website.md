# Stage 4: Website

**Status: done on 2026-12-20.** Part of the [plan for 0.1](README.md).

**Goal:** start, stop, watch and compare runs in the browser.

**Reviewed before coding:** [http-api.md](../interfaces/http-api.md).

## Code to write

- `server/app.py`: the HTTP API, the access token, and passing Newton's viewer through.
- `server/runs.py`: the run queue, one program per run, and finding running ones again after a restart.
- `live.py`: the change queue, grid data once per second, and the open environment 20 times per second.
- `viewer.py`: draws a copy of one environment in its own thread, with zones in color, and records one environment for replay.
- `web/index.html`, `web/app.js`, `web/style.css`: run list, grid, and the open environment with live metrics and zone editing.
- `tracking.py`: logs settings and metrics to MLflow. If MLflow fails, the run continues.
- `folders.py`: run folders, `status.json`, and whether a run's program still exists. Shared by the server and the runs.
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

## Result

| Goal | Result |
| --- | --- |
| Start a run, open an environment, move a zone, stop the run, find it in MLflow, without the terminal | Done in Edge with real runs on the GPU, by a script that uses the page like a person |
| Ending a run by force leaves the server up, and a restarted server finds a run still going | Tested, and tried with a real run: it went on while the server was stopped and started again |
| Nothing works without the token, and import paths are refused | Tested for pages, requests and live connections. Of 22 faults put into copies of the server on purpose, the tests caught 19; after three more checks they catch all |
| The final grid matches the CSV, and a zone edit applies at the next control step | Tested |
| Watching costs less than 5% | 3.8% with a wall and 4.3% with the human and the filter. Not measured with a browser drawing on the same computer |
| Size of the grid | 4,096 tiles are drawn in 2 ms |
| Automatic tests | 140 in total. Without a GPU, 138 pass and the two speed tests are skipped. With one, all pass, the speed tests run on their own |

Found while trying it, and fixed:

- The grid showed only successes for a run in which 10% of the episodes violated a zone, because by default a violation does not end an episode. Such tiles are red now.
- Newton's control panel covered half of a small 3D view. It is folded up now.
- A replay needed the config, and with it your own classes. The recording now holds all it needs. Recordings from before 2026-12-20 cannot be played any more.

Known limits: a run that is ended by force stays "running" in MLflow, one replay plays at a time, and the examples are found only when the server starts in the project folder.
