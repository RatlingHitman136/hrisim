# HTTP API

**Status: built.** It may still change before 1.0. Shared conventions are in the [interfaces overview](README.md).

The website server lets a browser, or a script, start, stop, watch and change runs. It never simulates itself: every run is its own program, and the server only passes its live connection and 3D view on.

```sh
uv run hrisim serve                  # http://localhost:8000, for this computer only
uv run hrisim serve --host 0.0.0.0   # open to the network, with a token
uv run hrisim serve --allow my_controller:Brake   # runs may use your own controller, as `type: Brake`
```

## Access

| Started with | Who can use it |
| --- | --- |
| `--host 127.0.0.1`, the default | Only this computer. No token |
| Any other host | Anyone with the token. It is random at each start, unless you set `--token` or `HRISIM_TOKEN`. The server prints a link that contains it |

- **The token** is sent as `Authorization: Bearer <token>`, or once as `?token=` in a link. The link sets a cookie, which the page, its 3D view and its live connections then carry by themselves.
- **Live connections and requests that change something** must come from the server's own page. A page from another website in the same browser is refused.
- **Without a token, the address in each request must be `localhost`** or its number. This stops other websites from reaching the server through a trick with their own domain names.
- **Nothing is encrypted.** In a network that you do not trust, keep the server local and reach it through SSH: `ssh -L 8000:localhost:8000 <computer>`.
- **Runs started through the API can never use import paths** such as `my_controller:Brake`, because those run code. Your own controller, task, filter, zone behavior or robot works once the server was started with `--allow my_controller:Brake`, under the name `Brake`. The module is looked for in the folder where you start the server.
- **They cannot choose `output.folder`** either. The server keeps all runs in `runs`.
- **Each run program listens on this computer without a token,** for the server and for `hrisim` itself. Anyone logged in to this computer can therefore stop its runs or change their zones, but not start code. A browser cannot reach it directly.

## Runs

A run is identified by the name of its folder, such as `reach-zones-20261215-103543`.

| State | Meaning |
| --- | --- |
| `queued` | Waiting for the GPU. Only one run uses it at a time |
| `starting` | Its program is preparing the simulation |
| `running` | Being simulated |
| `stopped` | Ended by a request. Its finished episodes are in its results |
| `finished` | All episodes are done |
| `failed` | Ended by an error, or its program disappeared |

- **Runs started with `hrisim run`** appear in the list too, can be watched, changed and stopped from the page, and count as using the GPU.
- **Stopping a queued run** takes it out of the queue without running it. Nothing of it is kept, unless it had already run before. Then it is as before it was queued.
- **A stopped or failed run can go on** from its last [checkpoint](../architecture.md#starting-stopping-and-resuming). It waits in the queue like a new one. If its config names an import path, it can only go on in a terminal, with `hrisim resume`. The same goes for replaying a run whose robot was named by its import path.
- **Stopping a run that is still starting** ends it at once. It has no results yet.
- **When the server stops, runs go on.** When it starts again, it finds every run through its folder, and the queue continues.
- **A run whose program is gone** without saying how it ended is marked `failed`.
- **One server per runs folder.** A second one refuses to start.

## Endpoints

| Method and path | What it does |
| --- | --- |
| `GET /` | The page |
| `GET /api/runs` | All runs, newest first: id, name, state, episodes done and planned, success rate, start and end time, whether it was edited, whether it `can_resume`, how many `processes` it uses, and the error of a failed run |
| `POST /api/runs` | Starts a run, or queues it. Body: `{"config": "<the config file as text>"}`, and if you like `"processes"`, how many share the work, 1 by default. Answers `201` with the id, or `400` with the list of problems the config check found |
| `GET /api/runs/{id}` | The run as in the list, plus `summary` once there is one, `num_envs`, and `recorded_envs`, a list of those that can be replayed |
| `POST /api/runs/{id}/stop` | Stops a running run after its current control step, or takes a queued one out of the queue. `409` if it is over |
| `POST /api/runs/{id}/resume` | Puts a stopped or failed run into the queue, to go on from its last checkpoint. `409` if it cannot |
| `GET /api/runs/{id}/grid` | The newest grid, see below. For a run that is over, it comes from `episodes.csv` |
| `GET /api/runs/{id}/files/{name}` | `episodes.csv`, `summary.json`, `config.yaml`, `config.resolved.yaml`, `changes.jsonl` or `log.txt` |
| `GET /api/examples` | The examples that ship with the tool and those in your own `examples` folder, to start from |
| `WebSocket /api/runs/{id}/live` | The run's live connection, see below. For a run that is over, the [controls of its recording](#controlling-a-recording), as long as that is open |
| `/api/runs/{id}/viewer/` | The 3D view of the open environment. For a run that is over, this starts a replay of its recorded environments, beginning with the first. One replay plays at a time, so opening another one ends the first |
| `/mlflow/` | The MLflow interface, for looking only |

Errors are JSON: `{"error": "<what went wrong, for people>"}`. A refused config also has `problems`, a list.

## Live connection

Messages arrive as JSON objects with a `type`. A slow browser skips some of them, except answers.

| Type | When | Fields |
| --- | --- | --- |
| `progress` | Once per second | `episodes_done`, `episodes_total`, `counts` per result, `success_rate` and `violation_rate` with their interval, `simulated_s`, `times_real_time`, `changes` |
| `grid` | Once per second | `now`, `last`, `violated` and `episodes`, one entry per environment |
| `env` | 20 times per second while someone watches | `env`, `episode`, `time_s`, `clearance_m`, `separation_m`, `speed_mps`, `goal_distance_m`, `violated` |
| `zones` | When an environment is opened, and after each change | `env`, and per zone its `name`, `shape`, `rule`, `movable`, `on`, `size`, `position`, `orientation` and `margin` there. Also `free_slots` |
| `answer` | After each request | `ok`, `message` for people, and the `request` |

In `env`, clearance and separation are the smallest since the previous message, so a violation of a single physics step still shows. They are `null` when no zone or no human applies.

**Grid codes.** `now` is 0 for running, 1 for violated in this episode, 2 for all episodes done, and 3 for waiting for a fair start. `last` is the result of the last counted episode: 0 success, 1 failure, 2 violation, 3 timeout, 4 invalid, or -1 if there is none yet. `violated` is 1 if that episode violated a zone, which by default does not end it. `episodes` counts the finished ones.

**Requests** take effect at the start of the next control step.

| Request | What it does |
| --- | --- |
| `{"open": 12}` | Shows environment 12 in the 3D view and in `env` |
| `{"stop": true}` | Stops the run |
| `{"change": {"action": "set", "zone": "machine", "position": [0.5, 0.3, 0.2]}}` | Changes a zone. Takes any of `position`, `orientation` (x, y, z, w), `size`, `margin` and `on` |
| `{"change": {"action": "add", "zone": {"name": "box", "shape": {"type": "box", "size": [0.2, 0.2, 0.2]}}}}` | Adds a zone, written as in the config. It needs a free slot |
| `{"change": {"action": "remove", "zone": "box"}}` | Switches a zone off, like `"on": false`. Its slot and name stay taken, so its earlier violations keep their name, and `"on": true` brings it back |

Each change applies to all environments, or only to those listed in `"envs": [0, 5]`.

- `size` is `[radius]` for a sphere, `[radius, length]` for a capsule and `[x, y, z]` for a box.
- A zone around the whole human is ten zones, addressed as `person_head`, `person_right_hand` and so on.
- A zone that follows the human or has a behavior can only change `margin` and `on`, and a behavior may overwrite them.
- Only keep-out zones that stay in the environment can be added: no human, behavior or half space.
- Changes are written to `changes.jsonl` with their simulated time, and the results are marked as edited.

### Controlling a recording

Once the 3D view of a run that is over has been opened, its live connection moves through the recording. Opening only this connection never starts a replay: it is refused until there is one, which takes some seconds.

| Type | When | Fields |
| --- | --- | --- |
| `recording` | After connecting, and when another environment was opened | `env`, the environment. `frames`, how many there are. `speeds` that can be chosen. `episodes`, each with its number `episode`, its `first` frame, its `frames`, `duration_s`, and its `result`, or `null` if it was not finished |
| `player` | When something changes, up to 20 times per second | `env`, `frame`, `time_s` in its episode, `playing`, `speed`, and `sought`, the frame that somebody asked for last |
| `answer` | After a request that makes no sense | As above, with `ok` false |

| Request | What it does |
| --- | --- |
| `{"open": 12}` | Shows this environment from its beginning. Nothing happens if it is open already |
| `{"seek": 120}` | Shows this frame, counted from 0 over all episodes. It goes on from there, or stays if the replay is paused |
| `{"play": false}` | Pauses, and `true` goes on |
| `{"speed": 0.5}` | Plays at half the normal speed |

- **A moment is the number of a frame, not a time,** because several frames have the time 0 while the robot waits for a fair start. Frames are usually 50 ms apart.
- **Everybody who watches shares one replay,** so they move it together, and see the same environment.
- **After the last episode** it starts again with the first.

## Files in a run folder

Next to the [results](metrics.md):

| File | Content |
| --- | --- |
| `status.json` | `state`, the program's `pid` and start time, `live_port` and `viewer_port` on this computer, `episodes_done`, `episodes_total`, start and end time, and the `error` of a failed run |
| `log.txt` | What the program printed, for runs started by the server |
| `changes.jsonl` | One line per zone change: `time_s` and the `change` |
| `checkpoint.npz` | What a run needs to go on. A finished run has none |
| `human.npz` | What the person did, if they have a behavior. See [metrics.md](metrics.md#humannpz) |
| `replay.npz` | The [recorded environments](run-config.md#what-is-recorded). `hrisim replay <folder> --env 12` shows one of them |

`environments` in `replay.npz` lists them, and each has arrays of its own. `frames_12` is what environment 12 did, with one row per frame:

| Numbers | What |
| --- | --- |
| 2 | Time in the episode, and the episode |
| 7 for each of `bodies` | Position and orientation of every body: first the `robot_bodies`, then the body parts of the person, then the objects |
| 2 for each of `people`, the body parts | The radius of each, then the length of each |
| 16 for each of `slots`, the zones | Shape, rule, the body it follows, whether it is on, clearance, size (3), position (3), margin, orientation (4) |

`contacts_12` has one row per contact, and `contact_columns` names its columns: `episode`, `step`, `link`, `part`, the point `x`, `y`, `z` on the surface of the body part, `toward_x`, `toward_y`, `toward_z`, `speed_mps`, `force_n` and `over_limit`. `step` counts the physics steps of the episode, and `step_s` is the length of one in seconds. `link` counts from 0 in the order of the robot's [`links`](robot.md), and `part` from 0 in this order: head, torso, left upper arm, lower arm and hand, the same three on the right, left leg, right leg. Points are in meters, in the same coordinates as the robot and the person. `toward` is where the robot pushes, and has length 1. Speed, force and limit are those of [`episodes.csv`](metrics.md#contact-with-the-person) for this contact alone, and not a number if they are not known. `contacts_lost` is how many had no room, normally 0. Older recordings have a single environment, in `frames`, and no contacts.

## MLflow

Every run is logged to `mlflow.db` in the runs folder. `hrisim serve` also starts MLflow's own interface, and passes it on at `/mlflow/` behind the same token.

- **There you can only look at runs.** MLflow's server can also delete runs, start jobs and run an assistant with access to the computer. Those requests are refused. To change something, start MLflow yourself: `uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db`.
- **A run that ended by force,** or was stopped while it was starting, stays "running" in MLflow until it goes on, because it could not say goodbye. The run list shows it correctly.
