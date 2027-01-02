# Architecture

**Status: draft.** This describes the parts inside the tool and how they work together. What users write code or files against is in the [public interfaces](interfaces/README.md). The reasons behind the choices are in the [decision log](decisions.md).

## The goal

You open a website, start a run, and see all of its environments at once. You open any one of them to watch it live, with its metrics next to it.

![Sketch of the website: a list of runs, a grid with one tile per environment, and one open environment with a live 3D view and metrics](images/website.svg)

The names and numbers in the sketch are examples.

| Word | Meaning |
| --- | --- |
| Run | One config file being simulated. It has many environments |
| Environment, or experiment | One robot cell in the run, with its own random starting conditions |
| Episode | One attempt at the task. Each environment does several, one after another |

## Blocks and layers

![Seven layers of blocks: browser, website server, runner, slow loop, fast loop, Newton and storage. The runner, both loops and Newton form one run program](images/layers.svg)

The orange blocks are where your own code goes. Reset and Evaluate call your [task](interfaces/task.md), Control and Filter run your [controller and filters](interfaces/controller.md), and [zone behaviors](interfaces/zones.md#adding-your-own-zone-behavior) move your zones.

- **The server never simulates.** If a run crashes, the website stays up. If the server restarts, the run carries on and the server finds it again through its run folder.
- **One run uses the GPU at a time** by default. Others wait in a queue.
- **The website is optional.** A run started from the command line works without the server and still appears in the list.

## Two sides: robot and simulator

The code in `src/hrisim/` is split by one question: would this also exist on a real robot?

| Folder | What is in it |
| --- | --- |
| `robot/` | **It would.** Robot descriptions, the robot's firmware (`drive.py`), kinematics, controllers and safety filters |
| `simulator/` | **It replaces reality.** The control loop, physics, what the air does with the rotors, zones, people, sensors, the watching safety system, metrics |
| `interface.py` | What the two exchange: observations one way, commands the other, and the motors underneath |
| `scenario/` | What is being tested: tasks, and zones that move by themselves |
| `runs/` | Running a config, saving results, checkpoints, the live connection and the 3D view |
| `server/`, `web/` | The website |

- **`robot/` never uses anything from `simulator/`.** The simulator may read the robot's description and call its firmware and kinematics, but it does not know which controllers and filters there are. A test checks this.
- **The firmware** stands between the command and the motors, and runs at every physics step. It holds up the joints that compensate gravity, turns a body velocity into smooth wheel speeds, into a thrust for each rotor, or into steps with a walking policy, and brakes. The simulator's safety system only says *that* the robot has to stop, not how.

Two things stay simpler than reality:

- Following a commanded joint speed, and thus also wheel speed, is calculated inside the physics engine, because that is more stable. How strongly each joint does it comes from the robot description.
- What the robot knows about itself, such as its mass matrix and its own weight, is exact. A real robot only has an estimate.

## How information flows

![Information flow from the browser through the server into a run, around the slow and fast loops, and out to the browser, the run folder and MLflow](images/information-flow.svg)

1. **In.** The config file sets up the run once. Later changes wait in the change queue until the next control step.
2. **Around the loop.** The blue path repeats for as long as the run lasts. The fast loop goes round five times for each pass of the slow one. Zone behaviors, not drawn here, tell the zones where to go once per control step.
3. **Out, live.** Copies of the state go to the browser. Nothing in the loop waits for them.
4. **Out, kept.** Finished episodes go to the run folder, and settings and metrics go to MLflow. The server also reads the run folder to show runs that are over.

## Inside a run

A run has two loops. The slow one decides and the fast one moves. The exact order of one step is part of the [public interfaces](interfaces/README.md#one-control-step).

| Section | What it does | What Newton provides |
| --- | --- | --- |
| Physics | Moves the robot and objects, reports unstable environments | Solver, robot import, contact overflow flags* |
| Drive, the robot's firmware | Passes commands to the motors, compensates gravity, brakes when the monitor says so | Joint drives, gravity torques* |
| Human | Calculates the motion of the ten body capsules and their distance to the robot | Nothing |
| Zones | Measures clearance for every link and zone | Some distance functions |
| Safety monitor | Detects violations, then logs, tells the robot to stop, or resets | Nothing |
| Collisions | Finds contact between the robot and obstacles | Contacts |
| Contact | Estimates how hard the robot hits the person, at the moment they meet. Notes every contact of the open and the recorded environments | Nothing |
| Counters | Add up the metrics of each episode on the GPU | Nothing |
| Reset | Draws new starts and checks that they are fair | Reset per environment |
| Observe | Builds the observation groups that were asked for | Jacobian, mass matrix, gravity* |
| Control and filter | Run your controller and filters, or the built-in ones | Inverse kinematics, operational-space control* |
| Evaluate | Asks the task for success or failure, closes episodes | Nothing |
| Zone behaviors | Move zones that follow a path of their own, such as a conveyor | Nothing |
| Runner | Checks the config, holds the change queue, writes results and checkpoints, sends live data | Nothing |
| Viewer | Draws the open environment in 3D | Browser viewer with drag handles |

\* At least partly experimental in Newton 1.9, so it may change between releases.

### Rules

- **The fast loop never waits for the CPU.** Its steps between two decisions can then be recorded once and replayed as a single call, on the GPU and on the CPU.
- **Every value has one owner.** All sections can read the shared state on the GPU, but only one may write each value.
- **Changes from outside wait in a queue.** Zone edits, stop requests and opening another environment take effect at the start of the next control step.
- **Processes can share the work.** `runs/split.py` then looks like one simulation to the live view, the viewer and the results. Each process simulates some of the environments, and they take every control step together.
- **Newton stays inside.** Sections may use Newton, Warp or MuJoCo types between themselves, but never pass them to user code.

### Clocks

| Clock | Default | What it sets |
| --- | --- | --- |
| Physics | 500 Hz | Motion, joint torques, clearance, violations |
| Controller | 100 Hz | How often a new command is chosen |
| Human sensing | 25 Hz | How often the controller gets a fresh view of the human |

A robot knows its own joints at once, but a camera sees a person only a few dozen times per second. Between two sensing updates the controller therefore works with the last seen human and the current robot. This takes one extra clearance calculation per control step. The safety monitor and the metrics always use the true human.

### Reset

- Newton leaves link positions out of date after a reset until the next physics step. They are recalculated straight away, otherwise the first clearances of an episode would be wrong.
- An environment with an unfair start is held still and draws again at the next control step. Its episode clock and metrics start only once the start is fair. Looping until every start is fair would make the GPU wait for the CPU.

### The human

The human section calculates the motion and copies it into the Newton model as bodies that follow a given path, with collisions off. The viewer, and later the cameras, can then see them. Contact can be turned on later without moving the human elsewhere. When body height is random, the capsule sizes in the model have to be updated at each reset.

A person with a `motion` is a function of time. A person with a `behavior` is the first **scene object**: a group of parts that moves by itself. The same base is meant for other things that move, such as a conveyor.

| Piece | Job | Runs |
| --- | --- | --- |
| Behavior, `scenario/behaviors.py` | Decides what comes next | Once per control step, in PyTorch |
| Player, `simulator/objects.py` | Starts and ends activities, moves the object's own clock, and logs it. It knows no movement | At every physics step, in Warp |
| Movement, such as `Walk` in `simulator/human.py` | Says how long an activity takes, and where the parts are at a moment of it | At every physics step, in Warp |

- **The next activity is handed over ahead of time.** The player starts it at the exact moment in which the last one is over, even between two physics steps. Otherwise the person would be later with a controller that decides less often, and controllers could not be compared. For the same reason every activity lasts at least 0.1 s.
- **Each value has one writer.** Behavior and player share GPU memory and take turns. Only the waiting activity is written by one and taken by the other.
- **Tracks** run side by side, each with its own activity and clock. The person has one so far. Hands would be two more, which override some of the parts.
- **Random values** belong to the number of an activity, never to "the next one drawn". So they are the same in split and resumed runs.
- **The log** collects on the GPU, and is read when the run looks at the GPU anyway.

## Live data

| What you see | Updated | How it works |
| --- | --- | --- |
| Run list | When something changes | From the run folders and the running program |
| Totals of the run | About once per second | Episodes done, success rate and violation rate, with their uncertainty |
| Environment grid | About once per second | A few numbers per environment, about 25 KB for 1,024 of them |
| Metrics of the open environment | About 20 times per second | Clearance, distance to the human, robot speed, distance to the goal |
| 3D view of the open environment | About 20 times per second | Newton's browser viewer, placed inside the page |

- **Tile colors** show either what is happening now or the result of the last episode. *Now* is running, violated in this episode, or finished with all episodes. *Last episode* is success, failure, violated a zone, timeout or invalid. A violation counts more than how the episode ended, because by default it does not end it.
- **Short violations still show up.** A violation can last a single physics step of 2 ms. Each live value is therefore the worst one since the previous update, not the latest one.
- **Contacts with the person stay visible for a second.** A contact can begin and end between two updates as well. So the fast loop notes each one, for the open and the recorded environments only. For the live view, the notes travel in the same copy as the picture.

  | What you see | What it means |
  | --- | --- |
  | Ball | The point of contact, on the surface of the body part. It stays there while the person moves on |
  | Arrow | Where the robot pushes. 1 mm per newton, but at least 6 and at most 30 cm. Without an estimated force, all have the shortest length |
  | Body part as a wire frame | It was hit. Its zone and the arrow remain visible through it |
  | Text | The [estimated force and the speed](interfaces/metrics.md#contact-with-the-person) of its hardest contact, and whether any was over the limit |
  | Color | Magenta over the limit, blue below it, dark gray if at least one could not be judged |

  A recording shows every contact. The live view clears them when a new episode begins. So it misses one that comes after the last picture of an episode, and pictures are 50 ms apart. That is more simulated time if the run is faster than real time.
- **Watching should not slow the simulation.** The run copies one environment and the viewer draws it in its own thread, so the simulation never waits for it. Watching cost 3.8% to 4.3% in the tests, without a browser drawing on the same computer. If the browser cannot keep up, updates are skipped. Nothing is sent when nobody is watching.
- **Watching never changes the results.** The viewer gets its own copy of the open environment, so its pause, step and reset buttons and its option to pull on bodies have no effect. Zone editing remains, and [marks the results as edited](interfaces/zones.md#changing-zones-during-a-run).
- **The view runs at simulation speed,** which can be faster or slower than real time. A [recorded](interfaces/run-config.md#what-is-recorded) environment of a run that is over can be paused, rewound and played at another speed. The website shows two grids then: the recorded environments, where a click plays one, and below them the others with their results.
- **A run has one viewer,** so two people watching the same run see the same environment.

## Starting, stopping and resuming

| State | Meaning |
| --- | --- |
| Queued | Waiting for the GPU |
| Starting | Its program is preparing the simulation |
| Running | Being simulated |
| Stopped | Ended by you, can be continued |
| Finished | All episodes are done |
| Failed | Ended by an error, can be continued from the last checkpoint |

Runs started from the website can only use your own controllers and tasks if the server [was started with them](interfaces/http-api.md#access).

Stopping finishes the current control step and keeps the finished episodes. `hrisim resume <run folder>`, or *Continue* on the website, goes on from there.

- **A checkpoint** is written every 10 minutes, and when a run is stopped or fails. It holds the finished episodes and the counters. The result files and the recording are brought up to date with it, so a run ended by force is missing only its last minutes.
- **Unfinished episodes** start again from their beginning with the same starting conditions, so controllers need no code for saving or loading.
- **Zone changes** are made again when the run goes on, in the order in which they are in `changes.jsonl`.
- **The config must be the same.** A run whose config was changed is refused, because its two parts would not fit together.

## Results

Every run writes its own folder. These files are the official result.

| File | Content |
| --- | --- |
| `episodes.csv` | One row per episode |
| `summary.json` | Metrics of the whole run, with their uncertainty |
| `config.yaml`, `config.resolved.yaml` | The config as written, and with every default filled in |

Every run is also logged to [MLflow](https://mlflow.org), for searching and comparing runs. If MLflow fails, the run continues. MLflow uses the word "experiment" for a group of runs, while here it means one environment.

## Access

The server listens only on the machine it runs on, unless configured otherwise. When it is reachable from a network, it requires a token. Newton's viewer has no login of its own, so it listens only on its own machine, and from a network it is reached through the server. The [first test](first-test.md) showed that passing it through works.

## Open decisions

| Question | Proposal |
| --- | --- |
| Can several runs be grouped, for example to compare controllers? | Not in 0.1. Compare them in MLflow |
