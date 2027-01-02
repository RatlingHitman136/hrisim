# Design decisions

What was decided and why. Decisions marked *for now* are expected to be revisited. Questions that are still open are listed at the end of each [interface document](interfaces/README.md) and of [architecture.md](architecture.md).

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-12-13 | This is a tool, not a controller study | Controllers ship as examples that exercise the interface |
| 2026-12-13 | The environment layer is written here, directly on Newton | The author wants to build it. Newton's role was widened later, see below |
| 2026-12-13 | Repeated runs agree statistically, not bit for bit | GPU physics is not deterministic by default; more episodes narrow the uncertainty |
| 2026-12-13 | *For now,* the human triggers zones but does not collide with the robot | Simpler and more stable; contact is measured as zero or negative separation |
| 2026-12-13 | *For now,* the CBF safety filter works on joint velocities | A smaller problem that is easier to batch than torque-level filtering |
| 2026-12-13 | Public project under Apache-2.0 | Same license as Newton |
| 2026-12-13 | A run is one config file with many environments, and an "experiment" is one environment | Keeps one meaning for a run; comparing setups means several runs |
| 2026-12-13 | A website to start, stop and open runs, see all environments and watch one live is part of 0.1 | It is the main way the tool is used |
| 2026-12-13 | A server runs the website, and every run is its own program with the viewer inside | A crash ends one run, not the website; Newton's viewer needs the model in the same program |
| 2026-12-13 | Python throughout: Warp for the fast loop, PyTorch for the slow loop | Both are compiled for the GPU, and users can write controllers in PyTorch |
| 2026-12-13 | Newton is used beyond physics: inverse kinematics, controllers, viewer. Never in a public interface | Less to write; a change in Newton stays inside |
| 2026-12-13 | Newton's joint drives apply commands, with gravity compensation added | Less to write, and the arm does not sag |
| 2026-12-13 | The human is part of the Newton model, with collisions off | The viewer and later cameras can see them, and contact can be added later |
| 2026-12-13 | Resets are passed as one true-or-false value per environment | A list of indices would make the GPU wait for the CPU at every control step |
| 2026-12-13 | Controllers see the human at 25 Hz by default | Real cameras are slower than the controller; the monitor still uses the true values |
| 2026-12-13 | A checkpoint holds finished episodes; unfinished ones start again | Starting conditions depend only on the seed, so controllers need no saving code |
| 2026-12-13 | Results are CSV and JSON files, and an experiment tracker always runs alongside | Files can be read by anything and do not depend on the tracker |
| 2026-12-13 | The tracker is MLflow | It stores and searches runs with their settings and files; TensorBoard mainly shows curves |
| 2026-12-13 | *For now,* the website is plain HTML and JavaScript without a framework | It has only three screens, and there is no build step |
| 2026-12-14 | The first robot is the Franka FR3, not the Panda | Newton includes it, so no extra files are needed |
| 2026-12-14 | The viewer gets a copy of the open environment, and the website server passes it through | [Tested](first-test.md): it works, and nothing done in the viewer can reach the simulation |
| 2026-12-14 | 0.1 is built in [five stages](plan/README.md), each tested on its own | A later stage cannot quietly break an earlier one |
| 2026-12-14 | The task interface has no `reward` in 0.1 | Only training would use it, and it can be added later without breaking anything |
| 2026-12-14 | The website server uses FastAPI | It handles the API, live connections and tokens |
| 2026-12-15 | The CBF filter solves its problem exactly, with the method of Goldfarb and Idnani, in Warp | A simpler method that approaches the answer step by step took 8 ms and was sometimes far off; the exact one takes about 1 ms |
| 2026-12-15 | Filters get several flat limits per link, not only the nearest point | With only the nearest one the command jumped in corners, and the arm ended up to 15 mm inside zones |
| 2026-12-15 | The human's floor is 0.75 m below the robot by default | Robots like this one usually stand on a table |
| 2026-12-15 | Contacts are as stiff as the physics step allows, and possible contacts are looked for only up to 1 cm | With Newton's defaults a held cube slid 15 mm, and contacts overflowed |
| 2026-12-15 | An object counts as held while both fingers touch it, and as dropped after 0.1 s without | It needs no tuning, and no false drops showed up in 6,144 episodes |
| 2026-12-15 | `osc` wraps Newton's operational-space controller | Newton's version is tested; the wrapper only feeds it the `model` group |
| 2026-12-15 | Each run program has its own live connection on this computer, and the server only passes it on | Runs from the command line can then be watched too, and a server restart loses nothing |
| 2026-12-15 | The viewer draws a copy of one environment on the CPU, in its own thread | Nothing in it can reach the simulation or wait for it. Watching cost 3.8% with a wall and 4.3% with the human and the filter, without a browser on the same computer |
| 2026-12-15 | MLflow keeps its runs in a database file, `mlflow.db`, in the runs folder | MLflow 3.18 refuses its plain folder store, and the database needs the full `mlflow` package |
| 2026-12-20 | Your own classes reach the website only through `hrisim serve --allow module:Class` | Import paths run code, and only the person who starts the server may decide that |
| 2026-12-20 | MLflow's interface is passed through the server, for looking only | It is then behind the same token. Its server also has requests that run code, and some of them trust any caller on the same computer |
| 2026-12-20 | Runs from the command line can be watched, changed and stopped on the page like any other | They have the same live connection |
| 2026-12-20 | Stopping a queued run removes it without a trace | It never ran, so there is nothing to keep |
| 2026-12-20 | The grid shows a violation even if the episode then succeeded | By default a violation does not end an episode, so a run with 10% violations looked like a full success |
| 2026-12-20 | Tests run on your own computer only, not on GitHub | They need the GPU to check everything, and one person works on this so far |
| 2026-12-20 | A resumed run makes its zone changes again from `changes.jsonl` | The file is there anyway, and nothing about zones has to be stored twice |
| 2026-12-20 | A run whose config changed cannot be resumed | Its two parts would answer different questions |
| 2026-12-20 | A single-robot controller is wrapped by a class of your own, not named in `params` | An import path in `params` would get past the rule that the website never runs import paths |
| 2026-12-20 | The package is built with Hatchling instead of uv's own builder | It can include the `examples` folder, which the other cannot |
| 2026-12-25 | After arms come wheels, then drones, then legs | Legs follow the same commands as wheels. All three run faster than real time in a [first trial](plan/other-robots.md#step-1-the-trial) |
| 2026-12-25 | One robot per environment, no swarms for now | Several per environment would change nearly every array. New code keeps the row of a robot and its environment apart, so that it stays possible |
| 2026-12-25 | Walking uses trained policies from others, no training here | Training stays out of scope |
| 2026-12-25 | Tasks and controllers say what a robot must have, in `needs` | A wrong combination is refused before the run, with a reason, instead of failing somewhere inside |
| 2026-12-25 | Gravity is compensated only for robots with a fixed base | A free robot would float. Since then a [setting of the robot](interfaces/robot.md#what-it-contains) |
| 2026-12-25 | The commanded joints must follow one another in the robot's file | Controllers then read and write simulator memory directly, without a copy at every step |
| 2026-12-25 | The code is split into `robot/`, what would also exist on a real robot, and `simulator/`, what replaces reality | One can see at a glance what a real robot would run. A test keeps the first from using the second |
| 2026-12-25 | Gravity compensation is a setting of the robot, joint by joint, not of the simulator or the controller | Many real arms do it in their firmware, others do not. A controller tested here must not add it a second time on the real robot |
| 2026-12-25 | The safety system says that a robot has to stop, the robot decides how | An arm brakes its joints, a drone will have to hover |
| 2026-12-26 | A moving robot is commanded by a body velocity with four parts: forward, sideways, up and turning | Wheels, drones and legs can share it, with controllers, filters and tasks |
| 2026-12-26 | *For now,* obstacles are solid boxes that never move, separate from zones | A zone says where a robot must not be, an obstacle is what it hits. Boxes are enough for shelves and walls |
| 2026-12-26 | *For now,* the person stays untouchable, and contact is measured as a distance of zero | A real collision would need a body that yields, and the result to look at is that it happened |
| 2026-12-26 | When no command is safe, a driving robot gets out of the way as well as it can, an arm stands still | It had 21 instead of 58 violations with a walking person in 384 episodes. For arms nothing changes |
| 2026-12-26 | People have legs, so a zone around them takes ten slots | Robots on the floor drove through below them |
| 2026-12-26 | The energy of a run is the mechanical work of the motors, and braking counts too | Few small robots win energy back, and heat depends on the motor |
| 2026-12-26 | The flight controller belongs to the robot and comes with the tool. The simulator only turns the wanted thrust into a push | On a real drone it is firmware too. Its settings follow from how fast the rotors are, so your own drone needs no tuning |
| 2026-12-26 | *For now,* a drone flies in still air, starts hovering, and carries nothing | Enough to test how it behaves around zones and people. Wind, take-off and landing can come when a test needs them |
| 2026-12-26 | A drone's late reaction is covered by a larger `buffer` in the filter, not by a prediction | A prediction in the filter gave almost the same result and needed 25 more lines |
| 2026-12-26 | The walking policy belongs to the robot and runs in its firmware, at its own rate | On a real robot dog it does too. Controllers, filters and tasks then work as for a cart |
| 2026-12-26 | *For now,* policies are read from TorchScript files with linear layers and ELU, and calculated in Warp | The Go2's policy exists in this format, so no new package is needed, and nothing in the fast loop leaves the GPU. PyTorch calls the format outdated, so ONNX may follow |
| 2026-12-26 | That the robot dog walks faster than told is not corrected | A correction made it more exact, but 12 to 18 of 128 fell when they touched the shelf, instead of 4 |
| 2026-12-26 | `effort_n2m2s` counts the torque that the motors really gave, like `energy_j` | It was 5 to 12% too high for the arm. Older runs keep their values |
| 2026-12-30 | A run can be split between processes, not threads | Warp uses only one core on the CPU, and MuJoCo Warp's kernels add up shared counters in a way that is only safe with one thread. Environments do not depend on each other, so each process gets some of them |
| 2026-12-30 | The processes of a split run share memory and take every step together | The live view, zone changes, checkpoints and the recording then work on it as on a whole simulation. Waiting for the slowest process at every step costs little: eight are still 5.2 times as fast as one |
| 2026-12-30 | Without `--device`, a run uses the GPU if there is one and otherwise the CPU, and says so | The website starts runs too, and failed on computers without a GPU. Asking for a GPU that is not there is still an error |
| 2026-12-30 | A commanded joint position pulls like a spring with a damper, at every physics step. Poses become joint positions first | Isaac Lab, ManiSkill and MuJoCo work like this, so policies trained there can be tried here. The first plan, to reach the target in one control step, would have been 5 to 20 times more aggressive than their gains |
| 2026-12-30 | Before a safety filter, the same law gives a joint velocity | The filter works on velocities. This way it needs no change and protects positions and poses as well |
| 2027-01-01 | The CBF filter is an example and a reference, like the built-in controllers. Extending it is optional and separate from the epics | The tool tests controllers, and needs no filter for that. Running a controller with and without one still shows how many violations were avoidable |
| 2027-01-01 | The distance to stop is part of a zone's clearance, and the fixed `margin` stands for the constant parts of the formula | Violations, stops, metrics and controllers work with it as they are. Zones without it run the same code as before and give identical results |
| 2027-01-01 | Each link and body part has its own needed distance, added up joint by joint | The simple `vr × Ts / 2` is too small for an arm, whose joints stop at different times. Real protective stops confirm that the sum is never more than 5 mm too small |
| 2027-01-01 | Robots with legs cannot have margins that depend on speed | No single delay describes how their policy stops. A wrong distance would be worse than none |
| 2027-01-01 | The force of a contact is estimated by a formula, without collision physics | It needs only the speed at which they meet. The person stays untouchable, so nothing else changes |
| 2027-01-01 | Values for body parts come from the config, each with its source, and none are built in | The table of the standard is not free, and a wrong number would look official |
| 2027-01-01 | A contact that cannot be judged is never counted as below the limit | Otherwise a missing value would look like a good result |
| 2027-01-01 | Every pair of robot link and body part that meets is a contact, also while others touch | A soft touch of the hand must not hide a hard hit to the head. Some of these would not happen in reality, because the robot passes through the person |
| 2027-01-01 | One kind of object for everything that moves by itself: a group of parts, a behavior, a shared player and a movement | A person and a conveyor differ only in the movement. Otherwise each new thing would need its own code for timing, random values and logs |
| 2027-01-01 | The person's next activity is handed over ahead of time, and lasts at least 0.1 s | The person must be the same for a controller at 50 Hz and one at 500 Hz |
| 2027-01-01 | `reach`, `walk_in` and `walk_across` keep their own formulas, without the new clock | Their results stay identical, and no config could use the clock with them |
| 2027-01-01 | Users can write behaviors, but not yet movements | The interface of movements may still change with hands and recordings |
| 2027-01-02 | Record the first 32 environments unless the config says another number, instead of a single chosen one | Which one is interesting is known only after the run. All of them would take gigabytes of memory in large runs |
