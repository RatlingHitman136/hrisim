"""The simulation. One `step` is one control step, in the order described in docs/interfaces/README.md."""

from types import SimpleNamespace

import torch
import warp as wp

from hrisim.config import Range
from hrisim.gpu import recorded
from hrisim.interface import Observation
from hrisim.robot.drive import BodyDrive, FlightDrive, JointDrive, WalkDrive, pull
from hrisim.robot.kinematics import ForwardKinematics, InverseKinematics, PoseFollower
from hrisim.simulator import randomness, statistics
from hrisim.simulator.collisions import Collisions
from hrisim.simulator.contact import Contact
from hrisim.simulator.grasp import Grasp, box_capsule
from hrisim.simulator.human import FAR, Human
from hrisim.simulator.metrics import RESULTS, Metrics
from hrisim.simulator.monitor import Monitor
from hrisim.simulator.observe import DrivingModel, Dynamics, ModelGroup, ZonesGroup, robot_group
from hrisim.simulator.physics import Physics
from hrisim.simulator.sensing import Sensing
from hrisim.simulator.separation import Separation
from hrisim.simulator.zones import Zones

MOST_DRAWS = 100
SUCCESS, FAILURE, VIOLATION, TIMEOUT, INVALID = range(len(RESULTS))


class SimulationError(Exception):
    pass


class Simulation:
    def __init__(self, config, device="cuda:0", first=0):
        """first: number of the first environment, if this is only a part of a run."""
        if wp.get_device(device).is_cuda:
            # One stream for both libraries. Otherwise a replay could start before PyTorch has written the command.
            torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(device)))
        self.config, self.device, self.first, n = config, torch.device(device), first, config.run.num_envs
        self.robot = config.robot_description
        self.dt, self.period = 1 / config.physics.rate_hz, 1 / config.controller.rate_hz
        self.episode, self.draw = (torch.zeros(n, device=self.device, dtype=torch.int32) for _ in range(2))
        self.draws = randomness.Draws(config.run.seed, self.episode, self.draw, self.first)
        self.human = Human(config.human, n, self.dt, device, config.person_behavior, self.draws) if config.human else None
        self.transitions = []  # what `new_transitions` returned so far
        objects, torque = config.task_class.objects(config.task_params), config.command == "joint_torque"
        self.physics = Physics(self.robot, n, self.dt, config.physics.solver, device, self.human, objects, torque, config.obstacles)
        self.collisions = Collisions(self.physics) if config.obstacles else None
        bodies, payload = [self.physics.body_names.index(link.body) for link in self.robot.links], None
        self.grasp = Grasp(self.physics, self.robot, n, device) if objects and self.robot.finger_joints else None
        if self.grasp:  # the payload link is the object itself, and counts only while it is held
            bodies[-1], payload = self.physics.object_bodies[0], ((box_capsule(objects[0].size),), self.grasp.held_wp)
        self.zones = Zones(config.zones, config.behaviors, self.human, self.robot, bodies, n, device, payload)
        # Obstacles are measured like zones, but only to see whether an episode can begin like this.
        self.solid = Zones(config.solid, [None] * len(config.obstacles), None, self.robot, bodies, n, device) if config.obstacles else None
        self.monitor = Monitor(config.monitor, self.dt, n, device)
        deceleration = config.monitor.joint_deceleration or self.robot.deceleration
        self.separation = Separation(config.zones, self.zones, self.physics, self.robot, config.monitor.reaction_time_s, deceleration, device)
        if config.command == "body_velocity":
            self.drive = (FlightDrive if self.robot.rotors else WalkDrive if self.robot.walking else BodyDrive)(self.robot, self.physics.motors, self.dt)
        else:
            self.drive = JointDrive(self.robot, self.physics.motors, deceleration * self.dt, torque, config.command == "joint_position")
        self.sensing = Sensing(self.human, config.controller.rate_hz // config.human.sensing_rate_hz, n, device) if self.human else None

        context = dict(num_envs=n, device=self.device, period=self.period, robot=self.robot)
        arm = {"fixed_base", "end_effector"} <= self.robot.parts
        forward = ForwardKinematics(self.robot, n, device) if arm else None
        p, first = self.physics, (self.physics.object_bodies or [0])[0]
        items = slice(first, first + len(objects))
        task_context = dict(
            objects=SimpleNamespace(position=p.body_q[:, items, :3], orientation=p.body_q[:, items, 3:], linear_velocity=p.body_qd[:, items, :3],
                                    angular_velocity=p.body_qd[:, items, 3:]),
            place=self.place, held=self.grasp.held if self.grasp else torch.zeros(n, dtype=torch.bool, device=self.device),
        )  # fmt: skip
        self.task = config.task_class(SimpleNamespace(**context, forward_kinematics=forward, **task_context), config.task_params)
        self.objects = task_context["objects"]
        extra = list(self.task.extra_metrics())
        target = config.run.target_precision
        most = target.max_rounds if target else config.run.episodes_per_env
        self.metrics = Metrics(n, config.run.episodes_per_env, most, config.zones.capacity, self.physics, self.robot, self.human, config.monitor.near_distance, self.dt, self.period, device, extra, self.collisions, config.judges_contact)
        self.contact = Contact(config.human.body_parts, self.human, self.zones.links, self.physics, self.robot, objects[0].mass if objects else 0.0, self.metrics.wp.tick, wp.from_torch(self.episode), device) if self.human else None
        self.noted = self.contact.noted if self.contact else None  # single contacts, for the live view
        inverse = (lambda: InverseKinematics(self.robot, n, device)) if arm else None
        self.controller = config.controller_class(SimpleNamespace(**context, inverse_kinematics=inverse), config.controller_params)
        self.filters = [found(SimpleNamespace(**context), params) for _, found, params in config.filters]

        zeros = lambda dtype: torch.zeros(n, device=self.device, dtype=dtype)
        self.ended = torch.ones(n, device=self.device, dtype=torch.bool)  # the first step starts everyone
        self.rejected = zeros(torch.long)
        self.start_joints = torch.tensor(config.robot.start_joints or self.robot.home, device=self.device)
        self.lower, self.upper = (torch.tensor(v, device=self.device) for v in (self.robot.lower, self.robot.upper))
        if not self.robot.fixed_base:
            still = lambda value: Range(min=value, max=value)
            x, y, height = (*(config.robot.start_position or (still(0), still(0))), still(self.robot.start_height))[:3]
            places = [x, y, config.robot.start_heading, height]
            self.start_low = torch.tensor([float(s.min) for s in places], device=self.device)
            self.start_span = torch.tensor([float(s.max) for s in places], device=self.device) - self.start_low
        self.robot_view = robot_group(self.physics, self.robot)
        kind, self.limits = config.controller_class.mode, (-self.drive.limit, self.drive.limit)
        self.poses = PoseFollower(self.robot, n, device) if kind == "end_effector_pose" else None
        self.positions, self.pull = kind in ("joint_position", "end_effector_pose"), None
        if self.positions and config.filters:  # they work with speeds
            self.pull = torch.tensor(pull(self.robot), device=self.device)
        self.groups = set().union(*(reader.groups for reader in (self.controller, *self.filters)))
        if "model" in self.groups:
            known = (Dynamics if self.robot.fixed_base else DrivingModel)(self.physics, self.robot)
            self.model = (lambda: ModelGroup(known)) if self.robot.fixed_base else (lambda: known)

        self.ticks()  # the first run allocates memory, which must not happen while recording
        self.play = recorded(self.ticks, device)
        self.measure_now = recorded(self.measure, device)
        self.measure_seen = recorded(self.measure_as_seen, device) if self.zones.follow_human else lambda: None

    def ticks(self):
        """Fast loop: several physics steps under one command. Nothing here waits for the CPU."""
        for _ in range(self.config.ticks):
            self.monitor.watch(self.metrics.wp.now, self.metrics.wp.room, self.metrics.held_wp, self.drive.standing)
            self.physics.weigh()
            self.drive.tick(self.monitor.stopping)
            if self.human:
                self.human.move(self.metrics.wp.tick, 1, self.metrics.held_wp)
            self.physics.tick()
            if self.collisions:
                self.collisions.look()
            self.zones.move(self.metrics.held_wp, self.dt)
            self.zones.measure(self.physics.next_body_q_wp, self.metrics.wp.tick, 1, self.dt)
            self.separation.take_off(self.physics.next_body_q_wp, self.physics.next_body_qd_wp, self.zones.body, self.zones.clearance_wp)
            if self.human:
                self.human.separate(self.physics.next_body_q_wp, self.zones.links)
                self.contact.look(self.metrics.held_wp)
            self.metrics.count(self.zones.clearance_wp, self.separation.resume)
            self.physics.advance()

    def measure(self):
        """The same measurements between two control steps, for episodes that just started."""
        if self.human:
            self.human.move(self.metrics.wp.tick, 0)
            self.human.separate(self.physics.body_q_wp, self.zones.links)
        self.zones.measure(self.physics.body_q_wp, self.metrics.wp.tick, 0, self.dt)
        self.separation.take_off(self.physics.body_q_wp, self.physics.body_qd_wp, self.zones.body, self.zones.clearance_wp)
        if self.solid:
            self.solid.measure(self.physics.body_q_wp, self.metrics.wp.tick, 0, self.dt)

    def measure_as_seen(self):
        """Clearance from where the human was last seen to where the robot is now."""
        self.zones.measure(self.physics.body_q_wp, self.metrics.wp.tick, 0, self.dt, self.sensing.seen, self.zones.seen_wp)
        self.separation.take_off(self.physics.body_q_wp, self.physics.body_qd_wp, self.sensing.seen, self.zones.seen_wp)

    def step(self):
        starting = self.reset()
        observation = self.observe(starting)
        self.drive.command[:], gripper, counts = self.decide(observation)
        self.physics.finger_target[:] = gripper[:, None] * self.physics.open
        self.play()
        if self.grasp:
            self.grasp.update()
        self.evaluate(*counts)

    def place(self, position, orientation):
        """For tasks: where their objects go at the next reset. N x K x 3 and N x K x 4."""
        self.physics.object_start[:] = torch.cat([position, orientation], dim=2)

    def reset(self):
        """New starts where an episode ended, and again where the last start was not fair."""
        starting = self.ended | self.metrics.held
        random = self.draws.stream(randomness.ROBOT)
        noise = 2 * random.uniform(len(self.start_joints)) - 1
        joints = (self.start_joints + noise * self.config.robot.start_noise).clamp(self.lower, self.upper)
        base = None if self.robot.fixed_base else self.start_low + random.uniform(4) * self.start_span
        if self.human:
            self.human.reset(starting, self.draws.stream(randomness.HUMAN))
        self.task.reset(starting, self.draws.stream(randomness.TASK))  # places the objects, so it comes before the physics
        self.physics.reset(starting, joints, self.physics.object_start if len(self.physics.object_bodies) else None, base)
        if self.grasp:
            self.grasp.held.masked_fill_(starting, False)
        self.metrics.start(starting)
        self.monitor.start(starting)
        if self.contact:
            self.contact.start(starting)
        self.drive.start(starting)
        self.zones.reset(starting, self.draws.stream(randomness.ZONES), self.metrics.totals["tick"] * self.dt)
        if self.human:
            self.human.decide(starting, self.metrics.totals["tick"] * self.dt)
        for part in (self.controller, *self.filters):
            part.reset(starting)
        self.measure_now()
        unfair = (self.zones.clearance < 0).any(2).any(1)
        for point in (*self.objects.position.unbind(1), self.task.goal()[0]):
            unfair |= self.zones.find_blocked(point.contiguous())
            if self.solid:
                unfair |= self.solid.find_blocked(point.contiguous())
        if self.solid:
            unfair |= (self.solid.clearance < 0).any(2).any(1)
        if self.human:
            unfair |= self.human.separation <= 0
        unfair &= starting
        self.metrics.held[:] = unfair  # held still, with clock and metrics stopped, until a draw is fair
        self.draw += unfair
        self.rejected += unfair
        if self.sensing:
            self.sensing.look(self.metrics.steps)
            self.measure_seen()
        return starting

    def observe(self, starting):
        """Everything that somebody asked for. The controller and each filter get only their own groups of it."""
        metrics = self.metrics
        goal_position, goal_orientation = self.task.goal()
        target_position, target_orientation, target_gripper = self.task.target()
        if target_gripper is None:
            target_gripper = self.physics.gripper
        groups = {
            "meta": SimpleNamespace(time=metrics.totals["tick"] * self.dt, step=metrics.steps, just_reset=starting, source="ground truth"),
            "robot": self.robot_view,
            "task": SimpleNamespace(
                goal_position=goal_position, goal_orientation=goal_orientation, goal_uses_orientation=self.task.uses_orientation,
                target_position=target_position, target_orientation=target_orientation, target_gripper=target_gripper,
                object_position=self.objects.position, object_orientation=self.objects.orientation,
                time_left=(self.config.episode_steps - metrics.steps) * self.period, **self.task.extra_observations(),
            ),
        }  # fmt: skip
        if "zones" in self.groups:
            seen = self.sensing.seen if self.zones.follow_human else None
            groups["zones"] = ZonesGroup(self.zones, self.physics, metrics.wp.tick, self.dt, seen)
        if "model" in self.groups:
            groups["model"] = self.model()
        if "human" in self.groups:
            seen = {name: wp.to_torch(getattr(self.sensing.seen, name)) for name in ("position", "orientation", "linear", "angular")}
            groups["human"] = SimpleNamespace(
                link_position=seen["position"], link_orientation=seen["orientation"], link_linear_velocity=seen["linear"],
                link_angular_velocity=seen["angular"], link_radius=self.human.radius, link_length=self.human.length,
            )  # fmt: skip
        return groups

    def decide(self, groups):
        """The controller's command after all filters, its gripper opening, and what happened to them on the way."""
        allowed = lambda part: {name: group for name, group in groups.items() if name in ("meta", "robot", "task", *part.groups)}
        command = self.controller.act(Observation(type(self.controller).__name__, **allowed(self.controller)))
        command, gripper = command if isinstance(command, tuple) else (command, None)
        unchanged = self.physics.gripper
        gripper = unchanged if gripper is None else gripper.float().expand(len(unchanged))
        lost = missed = torch.zeros_like(self.metrics.held)
        if self.poses:
            if command.shape != (len(unchanged), 7):
                raise SimulationError(f"a pose command has shape {tuple(command.shape)}, expected {(len(unchanged), 7)}")
            command, lost, missed = self.poses(command, groups["meta"].just_reset, self.robot_view)
        if self.positions:
            command, broken, clamped = self.make_safe(command, (self.lower, self.upper), self.robot_view.joint_position)
        else:
            command, broken, clamped = self.make_safe(command, self.limits)
        if self.pull is not None:
            command = (self.pull * (command - self.robot_view.joint_position)).clamp(*self.limits)
        broken |= lost | ~torch.isfinite(gripper)
        gripper = torch.where(broken | self.metrics.held, unchanged, gripper.clamp(0, 1))
        filtered, no_safe = torch.zeros_like(broken), torch.zeros_like(broken)
        for part in self.filters:
            command, changed, impossible = part.apply(Observation(type(part).__name__, **allowed(part)), command)
            command, unusable, _ = self.make_safe(command, self.limits)
            broken, filtered, no_safe = broken | unusable, filtered | changed, no_safe | impossible
        return command, gripper, (broken, clamped, missed, filtered, no_safe)

    def make_safe(self, command, limits, still=0.0):
        """A value that is not a number ends the episode, and commands beyond the limits are clamped. still: the command that moves nothing."""
        if command.shape != self.drive.command.shape:
            raise SimulationError(f"a command has shape {tuple(command.shape)}, expected {tuple(self.drive.command.shape)}")
        broken = ~torch.isfinite(command).all(1)
        command = torch.where((broken | self.metrics.held)[:, None], still, command)
        clamped = command.clamp(*limits)
        return clamped, broken, (clamped != command).any(1)

    def evaluate(self, broken, clamped, missed, filtered, no_safe):
        """Close the episodes that ended. If several reasons apply, the first one here counts."""
        self.metrics.count_step(clamped, missed, filtered, no_safe)
        going = ~self.metrics.held
        succeeded, failed = self.task.status(Observation(type(self.task).__name__, robot=self.robot_view))
        late = self.metrics.steps >= self.config.episode_steps
        violated = (self.metrics.totals["violated"] > 0) & (self.config.monitor.mode == "reset")
        result = torch.full_like(self.draw, TIMEOUT, dtype=torch.long)
        ended = late
        for happened, name in ((succeeded, SUCCESS), (failed | broken, FAILURE), (violated, VIOLATION), (self.physics.broken, INVALID)):
            result, ended = torch.where(happened, name, result), ended | happened
        self.ended = ended & going
        extra = self.task.extra_metrics()
        extra = torch.stack(list(extra.values()), 1) if extra else None
        self.metrics.finish(self.ended, result, self.episode, self.draw, self.monitor.stops, self.monitor.stopped, self.contact.columns() if self.contact else None, extra)
        self.episode += self.ended
        self.draw.masked_fill_(self.ended, 0)

    def done(self):
        """Whether every environment has finished its episodes, and the results are as precise as asked for.

        This waits for the GPU, so call it only now and then.
        """
        self.check_starts()
        self.transitions += self.new_transitions()
        target, metrics = self.config.run.target_precision, self.metrics
        while (self.episode >= metrics.rounds).all():
            if target is None or metrics.rounds >= target.max_rounds or statistics.precise(metrics, target):
                return True
            metrics.count_rounds(metrics.rounds + 1)  # only now, when the last round is complete: quick episodes must not count more
        return False

    def record(self, envs):
        """Note every contact of these environments with the person, numbered as in the whole run."""
        if self.contact:
            self.contact.record([env - self.first for env in envs if 0 <= env - self.first < self.config.run.num_envs])

    def new_contacts(self):
        """Those contacts since the last call, if there is a person: the environment and then `contact.NOTED`, and how many are missing. This waits for the GPU."""
        if not self.contact:
            return []
        contacts, lost = self.contact.logged()
        contacts[:, 0] += self.first
        return [(contacts, lost)]

    def new_transitions(self):
        """What the person did since the last call, if they have a behavior. This waits for the GPU."""
        return [self.human.object.transitions()] if self.human and self.human.object else []

    def check_starts(self):
        if (self.draw >= MOST_DRAWS).any():
            raise SimulationError(self.explain_unfair_start())

    def explain_unfair_start(self):
        env = int(self.draw.argmax())
        where = f"environment {self.first + env}: no fair start in {MOST_DRAWS} random draws. "
        if (slot := int(self.zones.blocked[env])) >= 0:
            return where + f"The goal or an object lies inside the keep-out zone '{self.zones.names[slot]}'"
        if self.solid and int(self.solid.blocked[env]) >= 0:
            return where + f"The goal or an object lies inside the obstacle '{self.solid.names[int(self.solid.blocked[env])]}'"
        if self.solid and float(self.solid.clearance[env].min()) < 0:
            return where + f"The robot starts inside the obstacle '{self.solid.names[int(self.solid.clearance[env].amin(0).argmin())]}'"
        if self.human and float(self.human.separation[env]) <= 0 and float(self.human.separation[env]) < FAR:
            return where + "The robot and the human start in contact"
        link, slot = divmod(int(self.zones.clearance[env].argmin()), self.zones.shape[2])
        return where + f"The robot starts with '{self.robot.links[link].name}' violating the zone '{self.zones.names[slot]}'"
