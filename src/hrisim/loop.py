"""The simulation. One `step` is one control step, in the order described in docs/interfaces/README.md."""

from types import SimpleNamespace

import torch
import warp as wp

from hrisim import randomness, robots
from hrisim.human import FAR, Human
from hrisim.kinematics import ForwardKinematics, InverseKinematics, recorded
from hrisim.metrics import RESULTS, Metrics
from hrisim.monitor import Monitor
from hrisim.observation import Dynamics, ModelGroup, Observation, ZonesGroup, robot_group
from hrisim.physics import Physics
from hrisim.sensing import Sensing
from hrisim.zones import Zones

MOST_DRAWS = 100
SUCCESS, FAILURE, VIOLATION, TIMEOUT, INVALID = range(len(RESULTS))


class SimulationError(Exception):
    pass


class Simulation:
    def __init__(self, config, device="cuda:0"):
        if wp.get_device(device).is_cuda:
            # One stream for both libraries. Otherwise a replay could start before PyTorch has written the command.
            torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(device)))
        self.config, self.device, n = config, torch.device(device), config.run.num_envs
        self.robot = robots.get(config.robot.type)
        self.dt, self.period = 1 / config.physics.rate_hz, 1 / config.controller.rate_hz
        self.human = Human(config.human, n, self.dt, device) if config.human else None
        self.physics = Physics(self.robot, n, self.dt, config.physics.solver, device, self.human)
        bodies = [self.physics.body_names.index(link.body) for link in self.robot.links]
        self.zones = Zones(config.zones, config.behaviors, self.human, self.robot, bodies, n, device)
        self.metrics = Metrics(n, config.run.episodes_per_env, config.zones.capacity, self.physics, self.robot, self.human, config.monitor.near_distance, self.dt, self.period, device)
        self.monitor = Monitor(config.monitor, self.robot, self.physics, self.dt, n, device)
        self.sensing = Sensing(self.human, config.controller.rate_hz // config.human.sensing_rate_hz, n, device) if self.human else None

        context = dict(num_envs=n, device=self.device, period=self.period, robot=self.robot)
        forward = ForwardKinematics(self.physics, self.robot.end_effector)
        self.task = config.task_class(SimpleNamespace(**context, forward_kinematics=forward), config.task_params)
        inverse = lambda: InverseKinematics(self.robot, n, device)
        self.controller = config.controller_class(SimpleNamespace(**context, inverse_kinematics=inverse), config.controller_params)
        self.filters = [found(SimpleNamespace(**context), params) for _, found, params in config.filters]

        zeros = lambda dtype: torch.zeros(n, device=self.device, dtype=dtype)
        self.episode, self.draw = zeros(torch.int32), zeros(torch.int32)
        self.ended = torch.ones(n, device=self.device, dtype=torch.bool)  # the first step starts everyone
        self.rejected = zeros(torch.long)
        self.draws = randomness.Draws(config.run.seed, self.episode, self.draw)
        self.start_joints = torch.tensor(config.robot.start_joints or self.robot.home, device=self.device)
        self.lower, self.upper, self.fastest = (torch.tensor(v, device=self.device) for v in (self.robot.lower, self.robot.upper, self.robot.max_velocity))
        self.robot_view = robot_group(self.physics, self.robot)
        self.groups = set().union(*(reader.groups for reader in (self.controller, *self.filters)))
        self.dynamics = Dynamics(self.physics, self.robot) if "model" in self.groups else None

        self.ticks()  # the first run allocates memory, which must not happen while recording
        self.play = recorded(self.ticks, device)
        self.measure_now = recorded(self.measure, device)
        self.measure_seen = recorded(self.measure_as_seen, device) if self.zones.follow_human else lambda: None

    def ticks(self):
        """Fast loop: several physics steps under one command. Nothing here waits for the CPU."""
        for _ in range(self.config.ticks):
            self.monitor.guard(self.metrics.wp.now, self.metrics.held_wp)
            if self.human:
                self.human.move(self.metrics.wp.tick, 1)
            self.physics.tick()
            self.zones.move(self.metrics.held_wp, self.dt)
            self.zones.measure(self.physics.next_body_q_wp, self.metrics.wp.tick, 1, self.dt)
            if self.human:
                self.human.separate(self.physics.next_body_q_wp, self.zones.links)
            self.metrics.count(self.zones.clearance_wp)
            self.physics.advance()

    def measure(self):
        """The same measurements between two control steps, for episodes that just started."""
        if self.human:
            self.human.move(self.metrics.wp.tick, 0)
            self.human.separate(self.physics.body_q_wp, self.zones.links)
        self.zones.measure(self.physics.body_q_wp, self.metrics.wp.tick, 0, self.dt)

    def measure_as_seen(self):
        """Clearance from where the human was last seen to where the robot is now."""
        self.zones.measure(self.physics.body_q_wp, self.metrics.wp.tick, 0, self.dt, self.sensing.seen, self.zones.seen_wp)

    def step(self):
        starting = self.reset()
        observation = self.observe(starting)
        self.monitor.command[:], counts = self.decide(observation)
        self.play()
        self.evaluate(*counts)

    def reset(self):
        """New starts where an episode ended, and again where the last start was not fair."""
        starting = self.ended | self.metrics.held
        noise = 2 * self.draws.stream(randomness.ROBOT).uniform(len(self.start_joints)) - 1
        joints = (self.start_joints + noise * self.config.robot.start_noise).clamp(self.lower, self.upper)
        if self.human:
            self.human.reset(starting, self.draws.stream(randomness.HUMAN))
        self.physics.reset(starting, joints)
        self.metrics.start(starting)
        self.monitor.start(starting)
        self.zones.reset(starting, self.draws.stream(randomness.ZONES), self.metrics.totals["tick"] * self.dt)
        self.task.reset(starting, self.draws.stream(randomness.TASK))
        for part in (self.controller, *self.filters):
            part.reset(starting)
        self.measure_now()
        unfair = (self.zones.clearance < 0).any(2).any(1) | self.zones.find_blocked(self.task.goal()[0].contiguous())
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
        n, metrics = self.config.run.num_envs, self.metrics
        goal_position, goal_orientation = self.task.goal()
        target_position, target_orientation = self.task.target()
        groups = {
            "meta": SimpleNamespace(time=metrics.totals["tick"] * self.dt, step=metrics.steps, just_reset=starting, source="ground truth"),
            "robot": self.robot_view,
            "task": SimpleNamespace(
                goal_position=goal_position, goal_orientation=goal_orientation, goal_uses_orientation=self.task.uses_orientation,
                target_position=target_position, target_orientation=target_orientation, target_gripper=self.robot_view.gripper_opening,
                object_position=torch.zeros(n, 0, 3, device=self.device), object_orientation=torch.zeros(n, 0, 4, device=self.device),
                time_left=(self.config.episode_steps - metrics.steps) * self.period,
            ),
        }  # fmt: skip
        if "zones" in self.groups:
            seen = self.sensing.seen if self.zones.follow_human else None
            groups["zones"] = ZonesGroup(self.zones, self.physics, metrics.wp.tick, self.dt, seen)
        if "model" in self.groups:
            groups["model"] = ModelGroup(self.dynamics)
        if "human" in self.groups:
            seen = {name: wp.to_torch(getattr(self.sensing.seen, name)) for name in ("position", "orientation", "linear", "angular")}
            groups["human"] = SimpleNamespace(
                link_position=seen["position"], link_orientation=seen["orientation"], link_linear_velocity=seen["linear"],
                link_angular_velocity=seen["angular"], link_radius=self.human.radius, link_length=self.human.length,
            )  # fmt: skip
        return groups

    def decide(self, groups):
        """The controller's command after all filters, and what happened to it on the way."""
        allowed = lambda part: {name: group for name, group in groups.items() if name in ("meta", "robot", "task", *part.groups)}
        command = self.controller.act(Observation(type(self.controller).__name__, **allowed(self.controller)))
        command, broken, clamped = self.make_safe(command)
        filtered, no_safe = torch.zeros_like(broken), torch.zeros_like(broken)
        for part in self.filters:
            command, changed, impossible = part.apply(Observation(type(part).__name__, **allowed(part)), command)
            command, unusable, _ = self.make_safe(command)
            broken, filtered, no_safe = broken | unusable, filtered | changed, no_safe | impossible
        return command, (broken, clamped, filtered, no_safe)

    def make_safe(self, command):
        """A value that is not a number ends the episode, and speeds beyond the limits are clamped."""
        if command.shape != self.physics.target_velocity.shape:
            raise SimulationError(f"a command has shape {tuple(command.shape)}, expected {tuple(self.physics.target_velocity.shape)}")
        broken = ~torch.isfinite(command).all(1)
        command = torch.where((broken | self.metrics.held)[:, None], 0.0, command)
        clamped = command.clamp(-self.fastest, self.fastest)
        return clamped, broken, (clamped != command).any(1)

    def evaluate(self, broken, clamped, filtered, no_safe):
        """Close the episodes that ended. If several reasons apply, the first one here counts."""
        self.metrics.count_step(clamped, filtered, no_safe)
        going = ~self.metrics.held
        succeeded, failed = self.task.status(Observation(type(self.task).__name__, robot=self.robot_view))
        late = self.metrics.steps >= self.config.episode_steps
        violated = (self.metrics.totals["violated"] > 0) & (self.config.monitor.mode == "reset")
        result = torch.full_like(self.draw, TIMEOUT, dtype=torch.long)
        ended = late
        for happened, name in ((succeeded, SUCCESS), (failed | broken, FAILURE), (violated, VIOLATION), (self.physics.broken, INVALID)):
            result, ended = torch.where(happened, name, result), ended | happened
        self.ended = ended & going
        self.metrics.finish(self.ended, result, self.episode, self.draw, self.monitor.stops)
        self.episode += self.ended
        self.draw.masked_fill_(self.ended, 0)

    def done(self):
        """Whether every environment has finished its episodes. This waits for the GPU, so call it only now and then."""
        if (self.draw >= MOST_DRAWS).any():
            raise SimulationError(self.explain_unfair_start())
        return bool((self.episode >= self.config.run.episodes_per_env).all())

    def explain_unfair_start(self):
        env = int(self.draw.argmax())
        where = f"environment {env}: no fair start in {MOST_DRAWS} random draws. "
        if (slot := int(self.zones.blocked[env])) >= 0:
            return where + f"The goal lies inside the keep-out zone '{self.zones.names[slot]}'"
        if self.human and float(self.human.separation[env]) <= 0 and float(self.human.separation[env]) < FAR:
            return where + "The robot and the human start in contact"
        link, slot = divmod(int(self.zones.clearance[env].argmin()), self.zones.shape[2])
        return where + f"The robot starts with '{self.robot.links[link].name}' violating the zone '{self.zones.names[slot]}'"
