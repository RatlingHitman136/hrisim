"""The simulation. One `step` is one control step, in the order described in docs/interfaces/README.md."""

from types import SimpleNamespace

import torch
import warp as wp

from hrisim import randomness, robots
from hrisim.kinematics import ForwardKinematics, InverseKinematics, recorded
from hrisim.metrics import RESULTS, Metrics
from hrisim.observation import Observation, robot_group
from hrisim.physics import Physics
from hrisim.zones import NOT_VALID, Zones

MOST_DRAWS = 100
SUCCESS, FAILURE, TIMEOUT, INVALID = range(len(RESULTS))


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
        self.physics = Physics(self.robot, n, self.dt, config.physics.solver, device)
        bodies = [self.physics.body_names.index(link.body) for link in self.robot.links]
        self.zones = Zones(config.zones, self.robot, bodies, n, device)
        self.metrics = Metrics(n, config.run.episodes_per_env, config.zones.capacity, self.physics, self.robot, self.dt, self.period, device)

        context = dict(num_envs=n, device=self.device, period=self.period, robot=self.robot)
        forward = ForwardKinematics(self.physics, self.robot.end_effector)
        self.task = config.task_class(SimpleNamespace(**context, forward_kinematics=forward), config.task_params)
        inverse = lambda: InverseKinematics(self.robot, n, device)
        self.controller = config.controller_class(SimpleNamespace(**context, inverse_kinematics=inverse), config.controller_params)

        zeros = lambda dtype: torch.zeros(n, device=self.device, dtype=dtype)
        self.episode, self.draw = zeros(torch.int32), zeros(torch.int32)
        self.ended = torch.ones(n, device=self.device, dtype=torch.bool)  # the first step starts everyone
        self.rejected, self.mishap = zeros(torch.long), None
        self.draws = randomness.Draws(config.run.seed, self.episode, self.draw)
        self.start_joints = torch.tensor(config.robot.start_joints or self.robot.home, device=self.device)
        self.lower, self.upper, self.fastest = (torch.tensor(v, device=self.device) for v in (self.robot.lower, self.robot.upper, self.robot.max_velocity))
        self.robot_view = robot_group(self.physics, self.robot)

        self.ticks()  # the first run allocates memory, which must not happen while recording
        self.play = recorded(self.ticks, device)
        self.measure_now = recorded(lambda: self.zones.measure(self.physics.body_q_wp, self.metrics.wp.tick, 0, self.dt), device)

    def ticks(self):
        """Fast loop: several physics steps under one command. Nothing here waits for the CPU."""
        for _ in range(self.config.ticks):
            self.physics.tick()
            self.zones.measure(self.physics.next_body_q_wp, self.metrics.wp.tick, 1, self.dt)
            self.metrics.count(self.zones.clearance_wp)
            self.physics.advance()

    def step(self):
        starting = self.reset()
        command = self.controller.act(self.observe(starting))
        command, broken, clamped = self.make_safe(command)
        self.physics.target_velocity[:] = command
        self.play()
        self.evaluate(broken, clamped)

    def reset(self):
        """New starts where an episode ended, and again where the last start was not fair."""
        starting = self.ended | self.metrics.held
        noise = 2 * self.draws.stream(randomness.ROBOT).uniform(len(self.start_joints)) - 1
        joints = (self.start_joints + noise * self.config.robot.start_noise).clamp(self.lower, self.upper)
        self.physics.reset(starting, joints)
        self.zones.reset(starting, self.draws.stream(randomness.ZONES))
        self.task.reset(starting, self.draws.stream(randomness.TASK))
        self.controller.reset(starting)
        self.metrics.start(starting)
        self.measure_now()
        violated = (self.zones.clearance < 0).any(2).any(1)
        unfair = starting & (violated | self.zones.find_blocked(self.task.goal()[0].contiguous()))
        self.metrics.held[:] = unfair  # held still, with clock and metrics stopped, until a draw is fair
        self.draw += unfair
        self.rejected += unfair
        return starting

    def observe(self, starting):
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
        if "zones" in self.controller.groups:
            direction, link_point, zone_point = self.zones.details(self.physics.body_q_wp)
            groups["zones"] = SimpleNamespace(
                valid=self.zones.clearance < NOT_VALID, clearance=self.zones.clearance, direction=direction, link_point=link_point,
                zone_point=zone_point, zone_point_velocity=torch.zeros_like(zone_point),  # every zone stands still so far
            )  # fmt: skip
        return Observation(type(self.controller).__name__, **groups)

    def make_safe(self, command):
        """A value that is not a number ends the episode, and speeds beyond the limits are clamped."""
        if command.shape != self.physics.target_velocity.shape:
            raise SimulationError(f"the controller returned shape {tuple(command.shape)}, expected {tuple(self.physics.target_velocity.shape)}")
        broken = ~torch.isfinite(command).all(1)
        command = torch.where((broken | self.metrics.held)[:, None], 0.0, command)
        clamped = command.clamp(-self.fastest, self.fastest)
        return clamped, broken, (clamped != command).any(1)

    def evaluate(self, broken, clamped):
        """Close the episodes that ended. If several reasons apply, the first one here counts."""
        self.metrics.count_step(clamped)
        going = ~self.metrics.held
        succeeded, failed = self.task.status(Observation(type(self.task).__name__, robot=self.robot_view))
        late = self.metrics.steps >= self.config.episode_steps
        invalid, failed = self.physics.broken, failed | broken
        result = torch.where(invalid, INVALID, torch.where(failed, FAILURE, torch.where(succeeded, SUCCESS, TIMEOUT)))
        self.ended = (invalid | failed | succeeded | late) & going
        self.metrics.finish(self.ended, result, self.episode, self.draw)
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
        link, slot = divmod(int(self.zones.clearance[env].argmin()), self.zones.shape[2])
        return where + f"The robot starts with '{self.robot.links[link].name}' violating the zone '{self.zones.names[slot]}'"
