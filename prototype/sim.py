"""First prototype of the simulation loop: FR3 arms, a cube and a moving human capsule, with zones, all batched."""

import math

import newton
import numpy as np
import torch
import warp as wp
from newton.geometry import sdf_box, sdf_capsule
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

PHYSICS_HZ, CONTROL_HZ = 500, 100
DT, TICKS = 1.0 / PHYSICS_HZ, PHYSICS_HZ // CONTROL_HZ
HOME = [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4]
LINKS = [f"fr3_link{i}" for i in range(1, 8)] + ["fr3_hand", "fr3_leftfinger", "fr3_rightfinger"]
FREE, SPHERE, CAPSULE, BOX, HALF_SPACE = -1, 0, 1, 2, 3
KEEP_OUT, KEEP_IN = 0, 1
SLOTS = 16
NOT_VALID = 1000.0
HUMAN_RADIUS, HUMAN_LENGTH = 0.07, 0.35
Z_AXIS = int(newton.Axis.Z)


# --- zones -------------------------------------------------------------------
@wp.func
def zone_distance(kind: int, size: wp.vec3, p: wp.vec3) -> float:
    """Signed distance to a zone in its own frame. Sizes follow docs/interfaces/zones.md: full lengths, local z axis."""
    if kind == SPHERE:
        return wp.length(p) - size[0]
    if kind == CAPSULE:
        return sdf_capsule(p, size[0], 0.5 * size[1], Z_AXIS)
    if kind == BOX:
        return sdf_box(p, 0.5 * size[0], 0.5 * size[1], 0.5 * size[2])
    return p[2]


@wp.kernel
def measure_clearance(
    body_q: wp.array(dtype=wp.transform),
    link_body: wp.array2d(dtype=int),
    link_a: wp.array(dtype=wp.vec3),
    link_b: wp.array(dtype=wp.vec3),
    link_radius: wp.array(dtype=float),
    zone_kind: wp.array2d(dtype=int),
    zone_rule: wp.array2d(dtype=int),
    zone_size: wp.array2d(dtype=wp.vec3),
    zone_margin: wp.array2d(dtype=float),
    zone_body: wp.array2d(dtype=int),
    zone_pose: wp.array2d(dtype=wp.transform),
    clearance: wp.array3d(dtype=float),
):
    env, link, slot = wp.tid()
    kind = zone_kind[env, slot]
    if kind == FREE:
        clearance[env, link, slot] = NOT_VALID
        return
    pose = zone_pose[env, slot]
    if zone_body[env, slot] >= 0:
        pose = body_q[zone_body[env, slot]] * pose
    to_zone = wp.transform_inverse(pose) * body_q[link_body[env, link]]
    a = wp.transform_point(to_zone, link_a[link])
    b = wp.transform_point(to_zone, link_b[link])
    size = zone_size[env, slot]
    if zone_rule[env, slot] == KEEP_IN:
        # The distance to a convex shape is largest at one of the two ends.
        d = -wp.max(zone_distance(kind, size, a), zone_distance(kind, size, b))
    else:
        # The distance to a convex shape has a single minimum along a line, so narrowing down always finds it.
        lo, hi = float(0.0), float(1.0)
        for _ in range(30):
            third = (hi - lo) / 3.0
            if zone_distance(kind, size, a + (lo + third) * (b - a)) < zone_distance(kind, size, a + (hi - third) * (b - a)):
                hi = hi - third
            else:
                lo = lo + third
        d = zone_distance(kind, size, a + 0.5 * (lo + hi) * (b - a))
    clearance[env, link, slot] = d - link_radius[link] - zone_margin[env, slot]


@wp.kernel
def monitor(clearance: wp.array3d(dtype=float), first_tick: int, worst: wp.array(dtype=float), violated_ticks: wp.array(dtype=int)):
    """Worst clearance since the last control step, and how many physics steps had a violation."""
    env = wp.tid()
    low = float(NOT_VALID)
    for link in range(clearance.shape[1]):
        for slot in range(clearance.shape[2]):
            low = wp.min(low, clearance[env, link, slot])
    worst[env] = low if first_tick == 1 else wp.min(worst[env], low)
    if low < 0.0:
        violated_ticks[env] += 1


# --- human -------------------------------------------------------------------
@wp.func
def human_pose(t: float, phase: float) -> wp.transform:
    """A forearm that reaches toward the robot and back, up to about 0.8 m/s."""
    x = 0.85 + 0.25 * wp.cos(math.pi * t + phase)
    return wp.transform(wp.vec3(x, 0.15 * wp.sin(0.5 * math.pi * t + phase), 0.45), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * math.pi))


@wp.kernel
def move_human(tick: wp.array(dtype=int), phase: wp.array(dtype=float), q_start: wp.array(dtype=int), joint_q: wp.array(dtype=float)):
    env = wp.tid()
    pose = human_pose(float(tick[0]) * DT, phase[env])
    for i in range(7):
        joint_q[q_start[env] + i] = pose[i]


@wp.kernel
def advance(tick: wp.array(dtype=int)):
    tick[0] += 1


# --- link capsules -----------------------------------------------------------
def fit_capsule(points):
    """Smallest capsule found that covers all points: two end points and a radius."""
    points = points[ConvexHull(points).vertices]

    def radius(ends):
        a, d = ends[:3], ends[3:] - ends[:3]
        t = np.clip((points - a) @ d / max(d @ d, 1e-12), 0, 1)
        return np.linalg.norm(points - a - t[:, None] * d, axis=1).max()

    def volume(ends):
        r = radius(ends)
        return math.pi * r * r * (np.linalg.norm(ends[3:] - ends[:3]) + 4 / 3 * r) * 1e4

    center = points.mean(0)
    best = None
    for axis in np.linalg.svd(points - center, full_matrices=False)[2]:
        reach = (points - center) @ axis
        guess = np.concatenate([center + 0.5 * reach.min() * axis, center + 0.5 * reach.max() * axis])
        found = minimize(volume, guess, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-6})
        if best is None or found.fun < best.fun:
            best = found
    return best.x[:3], best.x[3:], radius(best.x) + 1e-5


def collision_points(builder, body):
    """Corners of all collision shapes of a body, in the body frame."""
    points = []
    for s, b in enumerate(builder.shape_body):
        if b != body or not builder.shape_flags[s] & newton.ShapeFlags.COLLIDE_SHAPES:
            continue
        scale = np.array(builder.shape_scale[s])
        if builder.shape_type[s] == newton.GeoType.BOX:
            p = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * scale
        else:
            p = np.asarray(builder.shape_source[s].vertices) * scale
        x = np.array(builder.shape_transform[s], dtype=float)
        points.append(rotate(x[3:], p) + x[:3])
    return np.concatenate(points)


def rotate(q, v):
    """Rotate vectors by x, y, z, w quaternions."""
    u, w = q[..., :3], q[..., 3:4]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


# --- simulation --------------------------------------------------------------
class Sim:
    """N environments. `step` runs one control step of five physics ticks."""

    def __init__(self, num_envs, fill_slots=False, gravity_compensation=True, drives=True, seed=0):
        self.n, self.gravity_compensation = num_envs, gravity_compensation
        # One stream for both libraries. Otherwise a replay could start before PyTorch has written the command.
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream("cuda:0")))
        self.device = torch.device("cuda:0")
        self.rng = torch.Generator(self.device).manual_seed(seed)

        env = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(env)
        env.add_urdf(
            newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
            floating=False,
            enable_self_collisions=False,
        )
        for dof in range(9):
            arm = dof < 7
            env.joint_target_mode[dof] = int(newton.JointTargetMode.VELOCITY if arm else newton.JointTargetMode.POSITION)
            env.joint_target_ke[dof] = 0.0 if arm else 1000.0
            env.joint_target_kd[dof] = (100.0 if dof < 4 else 30.0) if drives or not arm else 0.0
            # The robot file leaves out the inertia of the motors, and without it the light wrist joints chatter.
            # Values from Newton's own example_robot_panda_hydro.py.
            env.joint_armature[dof] = 0.3 if dof < 4 else 0.11 if arm else 0.15
        names = [label.split("/")[-1] for label in env.body_label]
        links = [names.index(name) for name in LINKS]
        self.link_points = [collision_points(env, b) for b in links]
        self.capsules = [fit_capsule(p) for p in self.link_points]

        cube = env.add_body(label="cube")
        env.add_shape_box(cube, hx=0.025, hy=0.025, hz=0.025)
        human = env.add_body(label="human", is_kinematic=True)
        no_contact = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        env.add_shape_capsule(human, radius=HUMAN_RADIUS, half_height=HUMAN_LENGTH / 2, cfg=no_contact)

        def build(count):
            scene = newton.ModelBuilder()
            scene.replicate(env, count)
            scene.add_ground_plane()
            return scene.finalize(device="cuda:0")

        self.build = build
        self.model = build(num_envs)
        self.solver = newton.solvers.SolverMuJoCo(self.model, kinematic_root_mode="mocap", nconmax=100, njmax=300)
        self.state_0, self.state_1, self.control = self.model.state(), self.model.state(), self.model.control()

        bodies = env.body_count
        first = np.arange(num_envs)[:, None] * bodies
        self.human_body = wp.array(first[:, 0] + human, dtype=int)
        self.link_body = wp.array(first + np.array(links)[None], dtype=int)
        self.link_a, self.link_b, r = (np.array(v, dtype=np.float32) for v in zip(*self.capsules))
        self.link_radius = wp.array(r, dtype=float)
        self.link_a, self.link_b = wp.array(self.link_a, dtype=wp.vec3), wp.array(self.link_b, dtype=wp.vec3)
        self._make_zones(fill_slots)

        art_world = self.model.articulation_world.numpy()
        self.is_robot = np.zeros(len(art_world), dtype=bool)
        self.is_robot[[np.flatnonzero(art_world == w)[0] for w in range(num_envs)]] = True
        self.robot_mask = wp.array(self.is_robot, dtype=bool)
        self.art_world = torch.as_tensor(art_world, device=self.device, dtype=torch.long)

        # Views of simulator memory, one row per environment: 9 robot, 7 cube and 7 human positions.
        self.q = wp.to_torch(self.state_0.joint_q).view(num_envs, 23)
        self.qd = wp.to_torch(self.state_0.joint_qd).view(num_envs, 21)
        self.target_qd = wp.to_torch(self.control.joint_target_qd).view(num_envs, 21)[:, :7]
        wp.to_torch(self.control.joint_target_q).view(num_envs, -1)[:, 7:9] = 0.04
        self.body_q = wp.to_torch(self.state_0.body_q).view(num_envs, bodies, 7)
        self.human_q_start = wp.array(np.arange(num_envs) * 23 + 16, dtype=int)
        self.phase = wp.from_torch(torch.rand(num_envs, device=self.device, generator=self.rng) * 2 * math.pi)
        # The clock lives on the GPU, because Python values are frozen when the loop is recorded.
        self.tick = wp.zeros(1, dtype=int)

        self.clearance = wp.zeros((num_envs, len(LINKS), SLOTS), dtype=float)
        self.worst_wp, self.violated_wp = wp.zeros(num_envs, dtype=float), wp.zeros(num_envs, dtype=int)
        self.worst, self.violated_ticks = wp.to_torch(self.worst_wp), wp.to_torch(self.violated_wp)
        self.world_mask, self.art_mask = wp.zeros(num_envs + 1, dtype=bool), wp.zeros(len(art_world), dtype=bool)

        self.home = torch.tensor(HOME, device=self.device)
        self.goal = self.home.repeat(num_envs, 1)
        everyone = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.reset(everyone)
        self.ticks()  # first run allocates memory, which must not happen while recording
        self.graph = self.record(self.ticks)
        self.tick.zero_()
        self.violated_wp.zero_()
        self.reset(everyone)

    def _make_zones(self, fill):
        eye = [0, 0, 0, 1]
        zones = [  # kind, rule, size, margin, follows the human, pose
            (BOX, KEEP_IN, (2.2, 2.2, 1.9), 0.0, False, [0, 0, 0.75, *eye]),
            (HALF_SPACE, KEEP_OUT, (0, 0, 0), 0.0, False, [0, 0, 0, *eye]),
            (CAPSULE, KEEP_OUT, (HUMAN_RADIUS, HUMAN_LENGTH, 0), 0.05, True, [0, 0, 0, *eye]),
            (BOX, KEEP_OUT, (0.3, 0.3, 0.6), 0.0, False, [0.35, 0.6, 0.3, *eye]),
        ]
        self.shown_zones = zones
        while fill and len(zones) < SLOTS:  # every slot in use, the most expensive case
            i = len(zones)
            zones.append(((SPHERE, CAPSULE, BOX)[i % 3], KEEP_OUT, (0.1, 0.3, 0.2), 0.0, i % 2 == 0, [0, 0, 1.6, *eye]))
        zones = zones + [(FREE, 0, (0, 0, 0), 0.0, False, [0, 0, 0, *eye])] * (SLOTS - len(zones))
        tile = lambda v, dtype: wp.array(np.tile(np.array(v, dtype=np.float32), (self.n, 1) + (1,) * (np.ndim(v) - 1)), dtype=dtype)
        kind, rule, size, margin, follows, pose = zip(*zones)
        self.zone_kind, self.zone_rule = (wp.array(np.tile(np.array(v), (self.n, 1)), dtype=int) for v in (kind, rule))
        self.zone_size, self.zone_margin, self.zone_pose = tile(size, wp.vec3), tile(margin, float), tile(pose, wp.transform)
        body = np.where(np.array(follows)[None], self.human_body.numpy()[:, None], -1)
        self.zone_body = wp.array(body, dtype=int)

    # Fast loop. Everything here runs on the GPU without waiting for Python.
    def joint_layer(self):
        if self.gravity_compensation:
            newton.eval_inverse_dynamics_passive(self.model, self.state_0, gravity_force=self.control.joint_f, mask=self.robot_mask)

    def human(self):
        wp.launch(advance, 1, inputs=[self.tick])
        wp.launch(move_human, self.n, inputs=[self.tick, self.phase, self.human_q_start, self.state_0.joint_q])

    def physics(self):
        self.state_0.clear_forces()
        self.solver.step(self.state_0, self.state_1, self.control, None, DT)

    def zones(self, state):
        wp.launch(
            measure_clearance,
            self.clearance.shape,
            inputs=[
                state.body_q, self.link_body, self.link_a, self.link_b, self.link_radius, self.zone_kind, self.zone_rule,
                self.zone_size, self.zone_margin, self.zone_body, self.zone_pose,
            ],
            outputs=[self.clearance],
        )  # fmt: skip

    def count(self, first):
        wp.launch(monitor, self.n, inputs=[self.clearance, int(first), self.worst_wp, self.violated_wp])

    def ticks(self):
        for i in range(TICKS):
            self.joint_layer()
            self.human()
            self.physics()
            self.zones(self.state_1)
            self.count(i == 0)
            if i == TICKS - 1:  # an odd number of swaps would leave the recording pointing at the wrong buffer
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    @staticmethod
    def record(function):
        with wp.ScopedCapture(device="cuda:0") as capture:
            function()
        return capture.graph

    # Slow loop
    def step(self, command):
        self.target_qd.copy_(command)
        wp.capture_launch(self.graph)

    def controller(self):
        """Joint velocity toward the goal, limited."""
        return (4.0 * (self.goal - self.q[:, :7])).clamp(-1.5, 1.5)

    def reset(self, mask):
        """Random new start and goal where mask is true. Nothing here waits for the GPU."""
        noise = lambda size, width: (torch.rand(self.n, size, device=self.device, generator=self.rng) - 0.5) * 2 * width
        start_q, start_qd = self.q.clone(), torch.zeros_like(self.qd)
        start_q[:, :7] = self.home + noise(7, 0.2)
        start_q[:, 7:9] = 0.04
        start_q[:, 9:11] = torch.tensor([0.5, -0.25], device=self.device) + noise(2, 0.05)
        start_q[:, 11:16] = torch.tensor([0.025, 0.0, 0.0, 0.0, 1.0], device=self.device)
        wp.to_torch(self.world_mask)[: self.n] = mask
        wp.to_torch(self.art_mask).copy_(mask[self.art_world])
        self.solver.reset(self.state_0, self.world_mask, flags=0)  # clears solver memory only
        self.q.copy_(torch.where(mask[:, None], start_q, self.q))
        self.qd.copy_(torch.where(mask[:, None], start_qd, self.qd))
        self.goal.copy_(torch.where(mask[:, None], self.home + noise(7, 0.6), self.goal))
        # Newton does not update link poses on reset, so the first clearances would be wrong without this.
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0, mask=self.art_mask)
