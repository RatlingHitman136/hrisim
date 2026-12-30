"""Throwaway trial for step 1: can Newton move wheels, a drone and legs fast and stable enough for this tool?

    uv run --with onnx python prototype/robots.py behavior        # do they get there, fall, stop? 1 to 2 minutes
    uv run --with onnx python prototype/robots.py speed           # how fast is it? Needs a GPU that nobody else uses
    uv run --with onnx python prototype/robots.py drone           # watch wheels, drone or legs in the browser

Every robot does the same: go to one random place after the other. The physics, contacts, zones and the person are set up
as in hrisim, so that the numbers mean something for it.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import newton
import torch
import warp as wp
import yaml

from hrisim import config as C
from hrisim.simulator.human import Human
from hrisim.simulator.randomness import Draws, HUMAN
from hrisim.robot import Link
from hrisim.simulator.zones import Zones

wp.set_module_options({"enable_backward": False})
DEVICE = "cuda:0"
MENAGERIE = "https://github.com/google-deepmind/mujoco_menagerie.git"


def turn(q, v, back=False):
    """Rotate vectors by quaternions (x, y, z, w), or back."""
    u, w = (-q[:, :3] if back else q[:, :3]), q[:, 3:]
    return v + 2 * torch.linalg.cross(u, torch.linalg.cross(u, v) + w * v)


def heading(q):
    x = turn(q, torch.tensor([[1.0, 0.0, 0.0]], device=q.device).expand(len(q), 3))
    return torch.atan2(x[:, 1], x[:, 0])


def shorten(v, longest):
    return v * (longest / v.norm(dim=1, keepdim=True).clamp(min=longest))


@wp.kernel
def count(tick: wp.array(dtype=int)):
    tick[wp.tid()] += 1


class Trial:
    """What all robots share. A robot adds its bodies, turns a wanted body velocity into motor commands, and knows its limits."""

    physics_hz, control_hz, contacts, constraints = 500, 100, 100, 300
    goal_height = (0.0, 0.0)
    start_height, top_speed, tolerance = 0.0, 1.0, 0.15
    change = math.inf  # how much the wanted speeds may change per second
    soft = False  # contacts as in Newton's walking example instead of ours

    def __init__(self, envs, zones=True):
        self.n, self.dt = envs, 1 / self.physics_hz
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(DEVICE)))
        env, scene = newton.ModelBuilder(), newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(env)
        if not self.soft:  # as in physics.py: contacts as stiff as the step allows
            env.rigid_gap = scene.rigid_gap = 0.01
            for builder in (env, scene):
                builder.default_shape_cfg.kd, builder.default_shape_cfg.ke = 1 / self.dt, 1 / (4 * self.dt**2)
        self.build(env)
        self.coordinates, self.dofs = env.joint_coord_count, env.joint_dof_count
        self.names = [label.split("/")[-1] for label in env.body_label]
        self.mass = sum(env.body_mass)
        scene.replicate(env, envs)
        scene.add_ground_plane()
        self.model = scene.finalize(device=DEVICE)
        options = {} if self.soft else dict(cone="elliptic", impratio=10.0)
        self.solver = newton.solvers.SolverMuJoCo(self.model, nconmax=self.contacts, njmax=self.constraints, **options)
        self.observables = self.solver.observables({self.solver.ObservableKind.OVERFLOW})
        self.state, self.next, self.control = self.model.state(), self.model.state(), self.model.control()
        self.q, self.qd = (wp.to_torch(a).view(envs, -1) for a in (self.state.joint_q, self.state.joint_qd))
        self.target_q, self.target_qd = (wp.to_torch(a).view(envs, -1) for a in (self.control.joint_target_q, self.control.joint_target_qd))
        self.first_q = self.q.clone()
        self.first_q[:, 2] = self.start_height
        self.mask = wp.zeros(envs + 1, dtype=bool, device=DEVICE)
        self.tick = wp.zeros(envs, dtype=int, device=DEVICE)
        self.goal, self.wish = torch.zeros(envs, 3, device=DEVICE), torch.zeros(envs, 4, device=DEVICE)
        self.bodies_wp = self.next.body_q.reshape((envs, -1))
        self.zones = self.human = None
        if zones:
            self.add_zones()
        self.prepare()
        self.ticks()  # allocates what it needs, which must not happen while recording
        with wp.ScopedCapture(device=DEVICE) as capture:
            self.ticks()
        self.graph = capture.graph
        self.reset(torch.ones(envs, dtype=torch.bool, device=DEVICE))

    def add_zones(self):
        """16 zone slots in use and a walking person, all from hrisim. Only the capsules are new."""
        section = C.Human(type="scripted", motion="walk_in", speed=1.0, position=[3, 0, 0], target=[1, 0, 0])
        self.human = Human(section, self.n, self.dt, DEVICE)
        still = wp.to_torch(self.tick)
        self.human.reset(still == 0, Draws(1, still.clone(), still.clone()).stream(HUMAN))
        walls = [C.Zone(name=f"wall-{i}", shape={"type": "box", "size": [0.5, 0.5, 1]}, position=[4, i, 0.5]) for i in range(7)]
        ball = C.Zone(name="ball", shape={"type": "sphere", "radius": 0.5}, position=[0, 0, 3])
        items = C.Zones(items=[*walls, ball, C.Zone(name="person", attach_to="human", margin=0.1)])
        links = [Link(name, body, capsules) for name, body, capsules in self.capsules()]
        bodies = [self.names.index(link.body) for link in links]
        self.zones = Zones(items, [None] * len(items.items), self.human, SimpleNamespace(links=links), bodies, self.n, DEVICE)
        for slot, link in self.zones.whole:
            self.zones.values[:, slot, 0], self.zones.values[:, slot, 1] = self.human.radius[:, link], self.human.length[:, link]

    def ticks(self):
        for _ in range(self.physics_hz // self.control_hz):
            self.state.clear_forces()
            self.drive()
            if self.human:
                self.human.move(self.tick, 1)
            self.solver.step(self.state, self.next, self.control, None, self.dt, observables=self.observables)
            if self.zones:
                self.zones.measure(self.bodies_wp, self.tick, 1, self.dt)
                self.human.separate(self.bodies_wp, self.zones.links)
            wp.launch(count, self.n, inputs=[self.tick], device=DEVICE)
            self.state.assign(self.next)

    def reset(self, who):
        wp.to_torch(self.mask)[: self.n] = who
        self.solver.reset(self.state, self.mask, flags=0)
        self.q[:] = torch.where(who[:, None], self.first_q, self.q)
        self.qd.masked_fill_(who[:, None], 0)
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.wish = self.wish.masked_fill(who[:, None], 0)
        self.began(who)

    def step(self, velocity):
        """One control step. velocity: forward, sideways, up (N x 3) and turning speed (N), all as seen from the robot."""
        wanted, most = torch.cat([velocity[0], velocity[1][:, None]], 1), self.change / self.control_hz
        self.wish = self.wish + (wanted - self.wish).clamp(-most, most)
        self.command(self.wish[:, :3], self.wish[:, 3])
        wp.capture_launch(self.graph)

    def towards(self, goal):
        """The body velocity that leads to the goal."""
        away = turn(self.level(), goal - self.q[:, :3], back=True)
        away[:, 2] = away[:, 2] if self.goal_height[1] else 0
        return shorten(1.5 * away, self.top_speed), torch.atan2(away[:, 1], away[:, 0]).clamp(-1, 1) * 1.5

    def level(self):
        """The robot's heading as a rotation, without its tilt."""
        half = heading(self.q[:, 3:7]) / 2
        zero = torch.zeros_like(half)
        return torch.stack([zero, zero, half.sin(), half.cos()], 1)

    def upright(self):
        return turn(self.q[:, 3:7], torch.tensor([[0.0, 0.0, 1.0]], device=DEVICE).expand(self.n, 3))[:, 2]

    # What a robot may change
    def prepare(self):
        pass

    def drive(self):
        """Part of the fast loop, before every physics step."""

    def began(self, who):
        pass

    def fallen(self):
        return self.upright() < 0.5


class Wheels(Trial):
    """A box on two driven wheels, with a slippery ball in front and behind. Our own, so it needs no files."""

    radius, track, start_height, top_speed = 0.08, 0.4, 0.08, 1.0

    def build(self, env):
        solid = lambda **more: newton.ModelBuilder.ShapeConfig(kd=env.default_shape_cfg.kd, ke=env.default_shape_cfg.ke, gap=env.rigid_gap, **more)
        box = env.add_link(label="chassis")
        env.add_shape_box(box, xform=wp.transform(wp.vec3(0, 0, 0.06)), hx=0.25, hy=0.17, hz=0.08, cfg=solid(density=900.0))
        for x in (-0.2, 0.2):
            env.add_shape_sphere(box, xform=wp.transform(wp.vec3(x, 0, -0.05)), radius=0.03, cfg=solid(density=500.0, mu=0.001),
                                 custom_attributes={"mujoco:geom_priority": 1})  # otherwise the larger friction counts, the floor's
        joints = [env.add_joint_free(box)]
        flat = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), wp.pi / 2)
        for side in (1, -1):
            wheel = env.add_link(label="left" if side > 0 else "right")
            env.add_shape_cylinder(wheel, xform=wp.transform(q=flat), radius=self.radius, half_height=0.02, cfg=solid(density=1000.0, mu=1.0))
            joints.append(env.add_joint_revolute(box, wheel, parent_xform=wp.transform(wp.vec3(0, side * self.track / 2, 0)), axis=newton.Axis.Y,
                                                 target_kd=10.0, armature=0.02, effort_limit=20.0, actuator_mode=newton.JointTargetMode.VELOCITY))  # fmt: skip
        env.add_articulation(joints)

    def capsules(self):
        wheel = (((0, -0.01, 0), (0, 0.01, 0), 0.081),)
        return [("box", "chassis", (((-0.13, 0, 0.06), (0.13, 0, 0.06), 0.24),)), ("left", "left", wheel), ("right", "right", wheel)]

    def towards(self, goal):
        velocity, turning = super().towards(goal)
        ahead = (velocity[:, 0]).clamp(min=0) * (velocity[:, 1].abs() < velocity[:, 0].clamp(min=0) + 0.05)
        return torch.stack([ahead, 0 * ahead, 0 * ahead], 1), turning * 1.5

    def command(self, velocity, turning):
        side = turning * self.track / 2
        self.target_qd[:, 6], self.target_qd[:, 7] = (velocity[:, 0] - side) / self.radius, (velocity[:, 0] + side) / self.radius


@wp.kernel
def fly(
    body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector), thrust: wp.array(dtype=float), rates: wp.array(dtype=wp.vec3),
    seen: wp.array(dtype=wp.vec3), slow: int, inertia: wp.vec3, dt: float, rotor: wp.array2d(dtype=float), body_f: wp.array(dtype=wp.spatial_vector),
):  # fmt: skip
    """The flight controller's inner loop and the four rotors: from total thrust and turning rates to a force on the body."""
    env = wp.tid()
    q = wp.transform_get_rotation(body_q[env])
    turning = wp.quat_rotate_inv(q, wp.spatial_bottom(body_qd[env]))
    if slow == 1:
        turning = seen[env]
    torque = wp.cw_mul(inertia, 25.0 * (rates[env] - turning)) + wp.cross(turning, wp.cw_mul(inertia, turning))
    arm, drag = 0.0325, 0.006  # meters from the middle to each rotor along x and y, and torque per thrust
    t, x, y, z = thrust[env] / 4.0, torque[0] / (4.0 * arm), torque[1] / (4.0 * arm), torque[2] / (4.0 * drag)
    wanted = wp.vec4(t + x - y + z, t + x + y - z, t - x + y + z, t - x - y - z)
    f = wp.vec4()
    for i in range(4):  # a rotor cannot pull, has a limit, and needs about 20 ms to change its speed
        rotor[env, i] += (wp.clamp(wanted[i], 0.0, 0.15) - rotor[env, i]) * wp.min(dt / 0.02, 1.0)
        f[i] = rotor[env, i]
    push = wp.vec3(0.0, 0.0, f[0] + f[1] + f[2] + f[3])
    twist = wp.vec3(arm * (f[0] + f[1] - f[2] - f[3]), arm * (f[1] + f[2] - f[0] - f[3]), drag * (f[0] - f[1] + f[2] - f[3]))
    body_f[env] = wp.spatial_vector(wp.quat_rotate(q, push), wp.quat_rotate(q, twist))


class Drone(Trial):
    """Crazyflie 2, 27 grams, from MuJoCo's free model collection (MIT license)."""

    goal_height, start_height, top_speed = (0.5, 1.5), 1.0, 2.0
    slow = False  # True: the inner loop runs only once per control step, as if it were part of the controller

    def build(self, env):
        from newton._src.utils.download_assets import download_git_folder

        cache = newton.utils.download_asset("franka_emika_panda").parent.parent  # next to the robots that are there already
        env.add_mjcf(str(download_git_folder(MENAGERIE, "bitcraze_crazyflie_2", cache_dir=str(cache)) / "cf2.xml"))
        for i in range(env.shape_count):  # 32 collision meshes are far too many for a thing of 10 cm
            env.shape_flags[i] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        env.add_shape_cylinder(0, radius=0.07, half_height=0.015, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, is_visible=False))

    def capsules(self):
        return [("body", self.names[0], (((0, 0, 0), (0, 0, 0), 0.09),))]

    def prepare(self):
        n = self.n
        self.inertia = wp.vec3(*wp.to_torch(self.model.body_inertia)[0].diagonal().tolist())
        self.thrust_wp, self.rotor = wp.zeros(n, dtype=float, device=DEVICE), wp.zeros((n, 4), dtype=float, device=DEVICE)
        self.rates_wp, self.seen_wp = (wp.zeros(n, dtype=wp.vec3, device=DEVICE) for _ in range(2))
        self.thrust, self.rates, self.seen = map(wp.to_torch, (self.thrust_wp, self.rates_wp, self.seen_wp))

    def drive(self):
        s = self.state
        wp.launch(fly, self.n, inputs=[s.body_q, s.body_qd, self.thrust_wp, self.rates_wp, self.seen_wp, int(self.slow), self.inertia, self.dt, self.rotor],
                  outputs=[s.body_f], device=DEVICE)  # fmt: skip

    def began(self, who):
        wp.to_torch(self.rotor).masked_fill_(who[:, None], self.mass * 9.81 / 4)

    def command(self, velocity, turning):
        """The outer loop: a wanted velocity needs a push, a push needs a tilt, and a tilt needs turning rates."""
        q = self.q[:, 3:7]
        push = shorten(4 * (turn(self.level(), velocity) - self.qd[:, :3]), 5.0) + torch.tensor([0, 0, 9.81], device=DEVICE)
        up = turn(q, torch.tensor([[0.0, 0.0, 1.0]], device=DEVICE).expand(self.n, 3))
        tilt = torch.linalg.cross(up, push / push.norm(dim=1, keepdim=True))
        rates = turn(q, 8 * tilt, back=True)
        rates[:, 2] = turning
        self.rates[:], self.thrust[:] = rates.clamp(-6, 6), self.mass * (push * up).sum(1).clamp(min=0)
        self.seen[:] = turn(q, self.qd[:, 3:6], back=True)

    def fallen(self):
        return (self.q[:, 2] < 0.05) | (self.upright() < 0)


class Legs(Trial):
    """Unitree Go2 with the walking policy that ships with Newton's models (Apache 2.0)."""

    control_hz, start_height, top_speed, tolerance = 50, 0.36, 0.8, 0.25
    change = 3.0  # with sudden changes, about 7% fell within 15 seconds, and 1.5% with this

    def build(self, env):
        folder = newton.utils.download_asset("unitree_go2")
        self.how = yaml.safe_load((folder / "rl_policies/go2.yaml").read_text())
        env.default_joint_cfg = newton.ModelBuilder.JointDofConfig(armature=0.1, limit_ke=100.0, limit_kd=1.0)
        if self.soft:  # as in Newton's own example
            env.rigid_gap, env.default_shape_cfg.ke, env.default_shape_cfg.kd, env.default_shape_cfg.mu = 0.0, 5.0e4, 5.0e2, 0.75
        env.add_usd(str(folder / "usd/go2.usda"), collapse_fixed_joints=False, enable_self_collisions=False, joint_ordering="dfs", hide_collision_shapes=True)
        env.joint_q[:7], env.joint_q[7:] = [0, 0, self.start_height, 0, 0, 0, 1], self.how["mjw_joint_pos"]
        for i in range(12):
            env.joint_target_ke[6 + i], env.joint_target_kd[6 + i] = self.how["mjw_joint_stiffness"][i], self.how["mjw_joint_damping"][i]
            env.joint_armature[6 + i], env.joint_target_mode[6 + i] = self.how["mjw_joint_armature"][i], int(newton.JointTargetMode.POSITION)
        self.policy = load_policy(folder / "rl_policies/mjw_go2.onnx")

    def towards(self, goal):
        """The policy learned only moderate sideways and turning speeds, and falls more often beyond them."""
        velocity, turning = super().towards(goal)
        velocity[:, 1].clamp_(-0.4, 0.4)
        return velocity, turning.clamp(-1, 1)

    def capsules(self):
        legs = [(f"{leg}_{part}", f"{leg}_{part}", ((((0, 0, 0), (0, 0, -0.213), 0.05),))) for leg in ("FL", "FR", "RL", "RR") for part in ("thigh", "calf")]
        return [("trunk", "base", (((-0.2, 0, 0), (0.3, 0, 0), 0.13),)), *legs]

    def prepare(self):
        self.stand = torch.tensor(self.how["mjw_joint_pos"], device=DEVICE)
        self.last = torch.zeros(self.n, 12, device=DEVICE)
        self.target_q[:, 7:] = self.stand

    def began(self, who):
        self.last.masked_fill_(who[:, None], 0)

    def command(self, velocity, turning):
        back = lambda v: turn(self.q[:, 3:7], v, back=True)
        down = torch.tensor([[0.0, 0.0, -1.0]], device=DEVICE).expand(self.n, 3)
        wish = torch.stack([velocity[:, 0], velocity[:, 1], turning], 1)
        see = torch.cat([back(self.qd[:, :3]), back(self.qd[:, 3:6]), back(down), wish, self.q[:, 7:] - self.stand, self.qd[:, 6:], self.last], 1)
        self.last[:] = self.policy(see)
        self.target_q[:, 7:] = self.stand + self.how["action_scale"] * self.last

    def fallen(self):
        return (self.q[:, 2] < 0.15) | (self.upright() < 0.5)


def load_policy(path):
    """The few operations that a small ONNX network uses, in PyTorch and for all robots at once."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path)).graph
    weights = {w.name: torch.tensor(numpy_helper.to_array(w), device=DEVICE) for w in graph.initializer}
    simple = {"Elu": torch.nn.functional.elu, "Relu": torch.relu, "Tanh": torch.tanh, "Identity": lambda x: x}

    def run(x):
        values = weights | {graph.input[0].name: x}
        for node in graph.node:
            a = [values[name] for name in node.input]
            if node.op_type == "Gemm":
                transposed = any(at.name == "transB" and at.i for at in node.attribute)
                out = a[0] @ (a[1].T if transposed else a[1]) + a[2]
            elif node.op_type == "MatMul":
                out = a[0] @ a[1]
            elif node.op_type in ("Add", "Sub", "Div", "Mul"):
                out = getattr(torch, node.op_type.lower())(*a)
            else:
                out = simple[node.op_type](a[0])
            values[node.output[0]] = out
        return out

    return run


ROBOTS = {"wheels": Wheels, "drone": Drone, "legs": Legs}


def set_up(robot, envs, zones, variant):
    kind = ROBOTS[robot]
    kind.slow = variant == "slow inner loop"
    if variant == "policy's own physics":
        kind.physics_hz, kind.soft = 200, True
    if variant == "sudden commands":
        kind.change = math.inf
    return kind(envs, zones)


def speed(robot, envs, zones, variant=""):
    free = torch.cuda.mem_get_info()[0]
    trial = set_up(robot, envs, zones, variant)
    trial.goal[:] = torch.tensor([2.0, 1.0, 1.0], device=DEVICE)
    hz = trial.control_hz
    for step in range(4 * hz):
        if step == hz:  # the first second warms up
            torch.cuda.synchronize()
            start = time.perf_counter()
        trial.step(trial.towards(trial.goal))
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / (3 * hz) * 1000
    return {"robot": robot, "envs": envs, "zones and person": zones, "variant": variant, "step_ms": round(ms, 2), "times_real_time": round(1000 / hz / ms, 2),
            "memory_gb": round((free - torch.cuda.mem_get_info()[0]) / 2**30, 2)}  # fmt: skip


def behavior(robot, envs, zones, variant):
    trial = set_up(robot, envs, zones, variant)
    hz, zero = trial.control_hz, torch.zeros(envs, device=DEVICE)
    random = torch.Generator(DEVICE).manual_seed(1)
    out = {"robot": robot, "envs": envs, "variant": variant, "kg": round(trial.mass, 3)}

    def new_goals(who):
        drawn = torch.rand(envs, 3, device=DEVICE, generator=random)
        low, high = trial.goal_height
        place = torch.stack([6 * drawn[:, 0] - 3, 6 * drawn[:, 1] - 3, low + (high - low) * drawn[:, 2]], 1)
        trial.goal[:] = torch.where(who[:, None], place, trial.goal)

    everyone = torch.ones(envs, dtype=torch.bool, device=DEVICE)
    new_goals(everyone)
    lost, reached, overflow = ~everyone, zero.clone(), ~everyone
    for _ in range(15 * hz):  # 15 seconds of going to places
        trial.step(trial.towards(trial.goal))
        off = trial.goal - trial.q[:, :3]
        if not trial.goal_height[1]:
            off = off[:, :2]
        there = off.norm(dim=1) < trial.tolerance
        reached += there & ~lost
        lost |= trial.fallen() | ~trial.q.isfinite().all(1)
        overflow |= wp.to_torch(trial.observables.overflow)[:envs] != 0
        new_goals(there)
    out |= {"fallen": int(lost.sum()), "overflow": int(overflow.sum()), "places_per_minute": round(float(reached[~lost].mean()) * 4, 1)}

    # Start again, but only every second one. The others must not notice, and nothing may be left of the old motion.
    who = torch.arange(envs, device=DEVICE) % 2 == 0
    before = trial.q.clone()
    trial.reset(who)
    out["reset_ok"] = bool(torch.equal(trial.q[~who], before[~who]) and torch.equal(trial.q[who], trial.first_q[who]) and (trial.qd[who] == 0).all())
    trial.reset(everyone)

    # Straight ahead at top speed for 4 seconds, then stop.
    ahead = torch.zeros(envs, 3, device=DEVICE)
    ahead[:, 0] = trial.top_speed
    speeds = []
    for step in range(4 * hz):
        trial.step((ahead, zero))
        if step >= 3 * hz:
            speeds.append(turn(trial.level(), trial.qd[:, :3], back=True))
    mean, ok = torch.stack(speeds).mean(0), ~trial.fallen()
    out |= {"wanted_mps": trial.top_speed, "forward_mps": round(float(mean[ok, 0].mean()), 2), "sideways_mps": round(float(mean[ok, 1].abs().mean()), 2)}
    place, far, last = trial.q[:, :2].clone(), zero.clone(), zero.clone()
    for step in range(3 * hz):
        trial.step((0 * ahead, zero))
        far = torch.maximum(far, (trial.q[:, :2] - place).norm(dim=1))
        last = torch.where(trial.qd[:, :2].norm(dim=1) > 0.1, step / hz, last)
    ok &= ~trial.fallen()
    out |= {"stop_m": round(float(far[ok].mean()), 2), "stop_worst_m": round(float(far[ok].max()), 2), "stop_s": round(float(last[ok].median()), 2), "fallen_later": int((~ok).sum())}
    if robot == "drone":  # it is one sphere for the zones, so its clearance from the spherical zone is known exactly
        exact = (trial.q[:, :3] - torch.tensor([0, 0, 3.0], device=DEVICE)).norm(dim=1) - 0.5 - 0.09
        out["clearance_error_mm"] = round(float((trial.zones.clearance[:, 0, 7] - exact).abs().max()) * 1000, 3)
    return out


def view(robot):
    port = 8021 + list(ROBOTS).index(robot)  # so that all three can be watched at once
    trial = ROBOTS[robot](9, zones=False)
    viewer = newton.viewer.ViewerViser(host="127.0.0.1", port=port, verbose=False)
    viewer.set_model(trial.model)
    size = 0.12 if robot == "drone" else 1.0  # it is only 10 cm wide, so everything is closer together
    viewer.set_world_offsets((7.0 * size, 7.0 * size, 0.0))
    viewer.set_camera(wp.vec3(9.0 * size, -9.0 * size, 7.0 if size == 1 else 2.2), pitch=-32.0, yaw=135.0)
    print(f"Watch 9 robots go to random places at http://localhost:{port}. Ctrl+C ends it.", flush=True)
    start, steps, hz = time.perf_counter(), 0, trial.control_hz
    trial.goal[:, :2] = size * (5 * torch.rand(9, 2, device=DEVICE) - 2.5)
    trial.goal[:, 2] = trial.goal_height[1]
    trial.first_q[:, 2] = max(trial.start_height, trial.goal_height[1])
    while True:
        trial.step(trial.towards(trial.goal))
        steps += 1
        there = (trial.goal - trial.q[:, :3])[:, : 3 if trial.goal_height[1] else 2].norm(dim=1) < trial.tolerance * size
        trial.goal[:, :2] = torch.where(there[:, None], size * (5 * torch.rand(9, 2, device=DEVICE) - 2.5), trial.goal[:, :2])
        if trial.fallen().any():
            trial.reset(trial.fallen())
        if steps % max(1, hz // 25) == 0:
            viewer.begin_frame(steps / hz)
            viewer.log_state(trial.state)
            viewer.end_frame()
        time.sleep(max(0.0, steps / hz - (time.perf_counter() - start)))


BEHAVIOR = [("wheels", 1024, True, ""), ("drone", 1024, True, ""), ("drone", 1024, True, "slow inner loop"), ("legs", 1024, True, ""),
            ("legs", 1024, True, "sudden commands"), ("legs", 1024, True, "policy's own physics")]  # fmt: skip
SPEED = [(robot, envs, zones) for robot in ROBOTS for envs, zones in ((1024, False), (1024, True), (4096, True))]


def own_process(what, run):
    """So that memory starts clean, and one crash does not end the others."""
    done = subprocess.run([sys.executable, __file__, what, "--one", json.dumps(run)], capture_output=True, text=True)
    return done.stdout.splitlines()[-1] if done.returncode == 0 else f"{run} FAILED: {(done.stderr.strip().splitlines() or ['no message'])[-1]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["behavior", "speed", *ROBOTS])
    parser.add_argument("--one", help="used internally: a single measurement as JSON")
    options = parser.parse_args()
    if options.what in ROBOTS or options.one:
        wp.config.log_level = wp.LOG_WARNING
        wp.init()
    if options.what in ROBOTS:
        view(options.what)
    elif options.one:
        print(json.dumps({"behavior": behavior, "speed": speed}[options.what](*json.loads(options.one))))
    elif options.what == "behavior":  # side by side, because a busy GPU does not change what happens
        with ThreadPoolExecutor(3) as pool:
            for line in pool.map(lambda run: own_process("behavior", run), BEHAVIOR):
                print(line, flush=True)
    else:  # one after the other, and the arm as we have it today to compare with
        for run in SPEED:
            print(own_process("speed", run), flush=True)
        sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))
        from speed import in_own_process

        for envs in (1024, 4096):
            arm = in_own_process(envs)
            print(json.dumps({"robot": "arm (hrisim today)", "envs": envs, "zones and person": "zones only", **{k: round(arm[k], 2) for k in ("step_ms", "times_real_time", "memory_gb")}}), flush=True)
