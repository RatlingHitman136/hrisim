"""The robot's firmware: what happens between a command and the motors, at every physics step."""

import math
import warnings

import newton
import torch
import warp as wp

from hrisim.robot.model import add_file

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

STILL = 0.2  # rad/s. A wheel slower than this stands, and so does a robot that turns more slowly
HOVERING = 0.05  # m/s. A robot in the air or on legs that is slower than this stays where it is
GRAVITY = 9.81  # m/s²
LEAN = 0.8  # how hard a robot in the air may push sideways, as a share of its weight. It then leans by 39 degrees


@wp.kernel
def _run(
    command: wp.array2d(dtype=float), stopping: wp.array(dtype=int), measured: wp.array2d(dtype=float), weight: wp.array2d(dtype=float),
    carried: wp.array(dtype=float), first: int, slowdown: float, gain: wp.array(dtype=float), limit: wp.array(dtype=float), torque: int,
    position: wp.array2d(dtype=float), pull: wp.array(dtype=float), before: wp.array(dtype=int), braking: wp.array2d(dtype=float), standing: wp.array(dtype=bool), target: wp.array2d(dtype=float),
    force: wp.array2d(dtype=float),
):  # fmt: skip
    """Hold the joints up against gravity, and pass the command on or brake.

    With torque commands the motors follow no speed, so the brake is a damper toward the falling speed.
    With positions, `pull` is above 0. The motors give gain * (wanted - speed), so this wanted speed makes them a spring with a damper.
    """
    env = wp.tid()
    for i in range(carried.shape[0]):
        force[env, i] = carried[i] * weight[env, i]
    fastest = float(0.0)
    for j in range(command.shape[1]):
        wanted, speed = float(command[env, j]), float(measured[env, j])
        if pull[j] > 0.0:
            wanted = wp.clamp(pull[j] * (wanted - position[env, j]), -limit[j], limit[j])
        if stopping[env] == 1:
            if before[env] == 0:
                braking[env, j] = measured[env, j]
            braking[env, j] = wp.sign(braking[env, j]) * wp.max(wp.abs(braking[env, j]) - slowdown, 0.0)
            wanted, speed = float(braking[env, j]), float(braking[env, j])
            if torque == 1:
                wanted = wp.clamp(gain[j] * (braking[env, j] - measured[env, j]), -limit[j], limit[j])
        fastest = wp.max(fastest, wp.abs(speed))
        if torque == 1:
            force[env, first + j] += wanted
        else:
            target[env, j] = wanted
    before[env] = stopping[env]
    standing[env] = fastest <= slowdown


@wp.func
def smooth(now: float, wanted: float, faster: float, slower: float) -> float:
    """The next speed on the way to the wanted one."""
    most = faster
    if wp.abs(wanted) < wp.abs(now):
        most = slower
    return now + wp.clamp(wanted - now, -most, most)


@wp.kernel
def _roll(
    command: wp.array2d(dtype=float), stopping: wp.array(dtype=int), measured: wp.array2d(dtype=float), weight: wp.array2d(dtype=float),
    carried: wp.array(dtype=float), faster: wp.array(dtype=float), slower: wp.array(dtype=float), wheels: wp.array2d(dtype=float),
    now: wp.array2d(dtype=float), standing: wp.array(dtype=bool), target: wp.array2d(dtype=float), force: wp.array2d(dtype=float),
):  # fmt: skip
    """Bring the body velocity closer to the wanted one, as fast as the robot can, and turn the wheels for it."""
    env = wp.tid()
    for i in range(carried.shape[0]):
        force[env, i] = carried[i] * weight[env, i]
    rests = True
    for k in range(4):
        wanted = float(command[env, k])
        if stopping[env] == 1 or wanted * now[env, k] < 0.0:  # it has to stand before it can go the other way
            wanted = 0.0
        now[env, k] = smooth(now[env, k], wanted, faster[k], slower[k])
        if now[env, k] != 0.0:
            rests = False
    for j in range(target.shape[1]):
        speed = float(0.0)
        for k in range(4):
            speed += wheels[j, k] * now[env, k]
        target[env, j] = speed
        if wp.abs(measured[env, j]) > STILL:
            rests = False
    standing[env] = rests


@wp.kernel
def _fly(
    command: wp.array2d(dtype=float), stopping: wp.array(dtype=int), pose: wp.array(dtype=wp.transform), motion: wp.array(dtype=wp.spatial_vector),
    faster: wp.array(dtype=float), slower: wp.array(dtype=float), dt: float, mass: float, inertia: wp.mat33, gains: wp.vec3,
    behind: wp.vec3, shares: wp.array2d(dtype=float), most: float, now: wp.array2d(dtype=float), due: wp.array(dtype=wp.vec3),
    standing: wp.array(dtype=bool), thrust: wp.array2d(dtype=float),
):  # fmt: skip
    """The flight controller. A speed needs a push, a push needs a tilt, a tilt needs a turning rate, and that needs a twist."""
    env = wp.tid()
    q, up = wp.transform_get_rotation(pose[env]), wp.vec3(0.0, 0.0, 1.0)
    velocity, turning = wp.spatial_top(motion[env]), wp.quat_rotate_inv(q, wp.spatial_bottom(motion[env]))
    ahead = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    ahead = wp.normalize(wp.vec3(ahead[0], ahead[1], 0.0))  # level, whatever the tilt
    left = wp.cross(up, ahead)
    # The plan is kept in the directions of the room, because a robot in the air can turn without flying a curve.
    before = wp.vec3(now[env, 0], now[env, 1], now[env, 2])
    parts, plan = wp.vec4(wp.dot(before, ahead), wp.dot(before, left), before[2], now[env, 3]), wp.vec4()
    for k in range(4):
        wanted = float(command[env, k])
        if stopping[env] == 1:
            wanted = 0.0
        plan[k] = smooth(parts[k], wanted, faster[k], slower[k])
    after = plan[0] * ahead + plan[1] * left + plan[2] * up
    for k in range(3):
        now[env, k] = after[k]
        # Leaning takes time, so the robot is always a little behind. It corrects only what is not explained by that.
        due[env][k] += (after[k] - due[env][k]) * dt / behind[k]
    now[env, 3] = plan[3]
    standing[env] = wp.length(velocity) < HOVERING and wp.length(turning) < STILL

    push = (after - before) / dt + gains[0] * (due[env] - velocity)
    sideways = wp.vec3(push[0], push[1], 0.0)
    sideways *= wp.min(1.0, LEAN * GRAVITY / wp.max(wp.length(sideways), 1.0e-6))
    push = sideways + wp.max(GRAVITY + push[2], 0.0) * up

    top = wp.quat_rotate(q, up)
    rates = wp.quat_rotate_inv(q, gains[1] * wp.cross(top, wp.normalize(push)))
    rates[2] = now[env, 3]
    twist = inertia * (gains[2] * (rates - turning)) + wp.cross(turning, inertia * turning)
    lift = mass * push[2] / wp.max(top[2], 0.5)  # the height comes first, whatever the tilt is at the moment
    for r in range(thrust.shape[1]):
        # shortcut: a rotor at its limit just stays there, share out what is missing when drones fly close to their limits
        thrust[env, r] = wp.clamp(shares[r, 0] * lift + shares[r, 1] * twist[0] + shares[r, 2] * twist[1] + shares[r, 3] * twist[2], 0.0, most)


@wp.kernel
def _see(
    command: wp.array2d(dtype=float), stopping: wp.array(dtype=int), pose: wp.array(dtype=wp.transform), motion: wp.array(dtype=wp.spatial_vector),
    position: wp.array2d(dtype=float), speed: wp.array2d(dtype=float), home: wp.array(dtype=float), faster: wp.array(dtype=float),
    slower: wp.array(dtype=float), every: int, last: wp.array2d(dtype=float), now: wp.array2d(dtype=float), clock: wp.array(dtype=int),
    decides: wp.array(dtype=bool), seen: wp.array2d(dtype=float),
):  # fmt: skip
    """Bring the wanted speed closer to the command, and show the policy where the robot is, whenever it is its turn."""
    env = wp.tid()
    for k in range(4):
        wanted = float(command[env, k])
        if stopping[env] == 1:
            wanted = 0.0
        now[env, k] = smooth(now[env, k], wanted, faster[k], slower[k])
    decides[env] = clock[env] % every == 0
    clock[env] += 1
    if not decides[env]:
        return
    q = wp.transform_get_rotation(pose[env])
    velocity, turning = wp.quat_rotate_inv(q, wp.spatial_top(motion[env])), wp.quat_rotate_inv(q, wp.spatial_bottom(motion[env]))
    down, wish = wp.quat_rotate_inv(q, wp.vec3(0.0, 0.0, -1.0)), wp.vec3(now[env, 0], now[env, 1], now[env, 3])
    for i in range(3):
        seen[env, i] = velocity[i]
        seen[env, 3 + i] = turning[i]
        seen[env, 6 + i] = down[i]
        seen[env, 9 + i] = wish[i]
    joints = home.shape[0]
    for j in range(joints):
        seen[env, 12 + j] = position[env, j] - home[j]
        seen[env, 12 + joints + j] = speed[env, j]
        seen[env, 12 + 2 * joints + j] = last[env, j]


@wp.kernel
def _layer(
    decides: wp.array(dtype=bool), before: wp.array2d(dtype=float), weights: wp.array2d(dtype=float), bias: wp.array(dtype=float), last: bool,
    after: wp.array2d(dtype=float),
):  # fmt: skip
    """One layer of the policy, with ELU after all but the last."""
    env, i = wp.tid()
    if not decides[env]:
        return
    total = float(bias[i])
    for j in range(before.shape[1]):
        total += weights[i, j] * before[env, j]
    if total < 0.0 and not last:
        total = wp.exp(total) - 1.0
    after[env, i] = total


@wp.kernel
def _step(
    now: wp.array2d(dtype=float), decided: wp.array2d(dtype=float), motion: wp.array(dtype=wp.spatial_vector), position: wp.array2d(dtype=float),
    speed: wp.array2d(dtype=float), home: wp.array(dtype=float), scale: float, stiffness: wp.array(dtype=float), damping: wp.array(dtype=float), most: wp.array(dtype=float), first: int, standing: wp.array(dtype=bool), force: wp.array2d(dtype=float),
):  # fmt: skip
    """Pull every joint like a spring to where the policy wants it. The motors' own speed control, with a target of 0, is the damping."""
    env = wp.tid()
    for j in range(home.shape[0]):
        slows = damping[j] * speed[env, j]
        pull = stiffness[j] * (home[j] + scale * decided[env, j] - position[env, j])
        force[env, first + j] = wp.clamp(pull - slows, -most[j], most[j]) + slows
    rests = now[env, 0] == 0.0 and now[env, 1] == 0.0 and now[env, 3] == 0.0
    standing[env] = rests and wp.length(wp.spatial_top(motion[env])) < HOVERING


def pull(robot):
    """The speed that each joint wants per radian that it is away from its target, in 1/s."""
    return [stiffness / damping for stiffness, damping in zip(robot.position_gain, robot.velocity_gain)]


class JointDrive:
    """For commands to the joints. Follows them, holds up the joints that compensate gravity, and brakes when told to stop."""

    def __init__(self, robot, motors, deceleration, torque, position=False):
        """deceleration: in rad/s per physics step. torque, position: whether the command is one of these instead of joint speeds."""
        self.motors, self.n, self.device = motors, motors.speed.shape[0], motors.speed.device
        self.settings = [motors.speed, motors.weight, carried(robot, motors), motors.first, deceleration, numbers(robot.velocity_gain, self.device),
                         numbers(robot.max_torque if torque else robot.max_velocity, self.device), int(torque), motors.position,
                         numbers(pull(robot) if position else [0.0] * len(robot.joints), self.device)]  # fmt: skip
        self.command_wp, self.braking = (wp.zeros(motors.speed.shape, dtype=float, device=self.device) for _ in range(2))
        self.before, self.standing = wp.zeros(self.n, dtype=int, device=self.device), wp.zeros(self.n, dtype=bool, device=self.device)
        self.command = wp.to_torch(self.command_wp)  # set by the controller, or the last filter
        self.limit = torch.tensor(robot.max_torque if torque else robot.max_velocity, device=self.command.device)

    def start(self, starting):
        """Forget the past where a new episode begins."""

    def tick(self, stopping):
        """stopping: per environment, whether the robot has to stop. `standing` then says whether it is at rest after one more step."""
        inputs, outputs = [self.command_wp, stopping, *self.settings], [self.before, self.braking, self.standing, self.motors.target, self.motors.force]
        wp.launch(_run, self.n, inputs=inputs, outputs=outputs, device=self.device)


class BodyDrive:
    """For body velocities. A sudden command becomes a smooth one, because robots slip or fall otherwise."""

    def __init__(self, robot, motors, dt):
        """dt: seconds between two physics steps."""
        driving, self.motors, self.n, self.device = robot.driving, motors, motors.speed.shape[0], motors.speed.device
        if len(driving.wheels) != len(robot.joints) and not robot.walking:
            raise ValueError(f"driving: the robot '{robot.name}' has {len(robot.joints)} joints, but wheels has {len(driving.wheels)} rows")
        for joint, row, fastest in zip(robot.joints, driving.wheels, robot.max_velocity):
            if (needed := sum(abs(share) * top for share, top in zip(row, driving.top_speed))) > fastest:
                raise ValueError(f"at its top speeds, the robot '{robot.name}' would have to turn '{joint}' at {needed:.1f} rad/s, but it reaches only {fastest:.1f}")
        limits = [numbers([rate * dt for rate in rates], self.device) for rates in (driving.acceleration, driving.braking)]
        self.settings = [motors.speed, motors.weight, carried(robot, motors), *limits, wp.array(driving.wheels, dtype=float, device=self.device)]
        self.command_wp, self.now_wp = (wp.zeros((self.n, 4), dtype=float, device=self.device) for _ in range(2))
        self.standing = wp.zeros(self.n, dtype=bool, device=self.device)
        self.command, self.now = wp.to_torch(self.command_wp), wp.to_torch(self.now_wp)  # what is wanted, and what the wheels turn for
        self.limit = torch.tensor(driving.top_speed, dtype=torch.float32, device=self.command.device)

    def start(self, starting):
        """Forget the past where a new episode begins."""
        self.now.masked_fill_(starting[:, None], 0.0)

    def tick(self, stopping):
        """stopping: per environment, whether the robot has to stop. `standing` then says whether it is at rest."""
        inputs, outputs = [self.command_wp, stopping, *self.settings], [self.now_wp, self.standing, self.motors.target, self.motors.force]
        wp.launch(_roll, self.n, inputs=inputs, outputs=outputs, device=self.device)


class FlightDrive(BodyDrive):
    """For body velocities of a robot that flies. In a protective stop it brakes and then hovers.

    It knows its own mass and inertia from its model file, and where it is and how it moves from its sensors.
    """

    def __init__(self, robot, motors, dt):
        super().__init__(robot, motors, dt)
        builder, rotors, driving = newton.ModelBuilder(), robot.rotors, robot.driving
        if len(add_file(builder, robot)) != 1:
            raise ValueError(f"the robot '{robot.name}' has rotors, so its file must have exactly one body")
        mass, inertia, center = builder.body_mass[0], builder.body_inertia[0], builder.body_com[0]
        needed = mass * math.hypot(GRAVITY + driving.acceleration[2], LEAN * GRAVITY)
        if (lift := rotors.max_thrust * len(rotors.places)) < needed:
            raise ValueError(f"the rotors of '{robot.name}' push with {lift:.2f} N at most, but it takes {needed:.2f} N to climb while it leans")
        # Speed, tilt and turning rate. Each loop is two or three times slower than the next, and all follow from how fast the rotors are.
        leaning = 6 * rotors.lag  # seconds until the robot leans as wanted, so also until a change of its speed has arrived
        gains = wp.vec3(0.5 / leaning, 1 / leaning, 3 / leaning)
        self.due = wp.zeros(self.n, dtype=wp.vec3, device=self.device)  # the speed that it should have by now
        limits = [numbers(rates, self.device) for rates in ([rate * dt for rate in driving.acceleration], [rate * dt for rate in driving.braking])]
        self.settings = [motors.pose, motors.motion, *limits, dt, mass, wp.mat33(inertia), gains,
                         wp.vec3(leaning, leaning, rotors.lag), wp.array(rotors.shares(center), dtype=float, device=self.device), rotors.max_thrust]  # fmt: skip

    def start(self, starting):
        super().start(starting)
        wp.to_torch(self.due).masked_fill_(starting[:, None], 0.0)

    def tick(self, stopping):
        """stopping: per environment, whether the robot has to stop. `standing` then says whether it hovers."""
        outputs = [self.now_wp, self.due, self.standing, self.motors.thrust]
        wp.launch(_fly, self.n, inputs=[self.command_wp, stopping, *self.settings], outputs=outputs, device=self.device)


class WalkDrive(BodyDrive):
    """For body velocities of a robot with legs. A policy decides on every step it takes, also on how it stands still.

    What it knows about its own speed and tilt is exact here. A real robot estimates them.
    """

    def __init__(self, robot, motors, dt):
        super().__init__(robot, motors, dt)
        driving, walking, j = robot.driving, robot.walking, len(robot.joints)
        layers = read_policy(walking.policy(), 12 + 3 * j, j)
        self.layers = [[wp.array(part, dtype=float, device=self.device) for part in layer] for layer in layers]
        zeros = lambda width: wp.zeros((self.n, width), dtype=float, device=self.device)
        self.values = [zeros(12 + 3 * j), *(zeros(len(bias)) for _, bias in layers)]  # what the policy sees, and what each layer makes of it
        self.clock, self.decides = wp.zeros(self.n, dtype=int, device=self.device), wp.zeros(self.n, dtype=bool, device=self.device)
        listed = lambda values: numbers(values, self.device)
        limits = [listed([rate * dt for rate in rates]) for rates in (driving.acceleration, driving.braking)]
        home = listed(robot.home)
        self.sees = [motors.pose, motors.motion, motors.position, motors.speed, home, *limits, round(1 / (dt * walking.rate_hz))]
        self.moves = [motors.motion, motors.position, motors.speed, home, walking.action_scale, listed(walking.stiffness), listed(robot.velocity_gain),
                      listed(robot.max_torque), motors.first]  # fmt: skip

    def start(self, starting):
        super().start(starting)
        wp.to_torch(self.clock).masked_fill_(starting, 0)
        wp.to_torch(self.values[-1]).masked_fill_(starting[:, None], 0.0)

    def tick(self, stopping):
        """stopping: per environment, whether the robot has to stop. `standing` then says whether it stands on its legs."""
        launch = lambda kernel, size, inputs, outputs: wp.launch(kernel, size, inputs=inputs, outputs=outputs, device=self.device)
        launch(_see, self.n, [self.command_wp, stopping, *self.sees, self.values[-1]], [self.now_wp, self.clock, self.decides, self.values[0]])
        for i, (weights, bias) in enumerate(self.layers):
            launch(_layer, self.values[i + 1].shape, [self.decides, self.values[i], weights, bias, i + 1 == len(self.layers)], [self.values[i + 1]])
        launch(_step, self.n, [self.now_wp, self.values[-1], *self.moves], [self.standing, self.motors.force])


def read_policy(path, seen, decided):
    """The weights and the bias of every layer of a network that was saved with TorchScript.

    shortcut: PyTorch calls this format outdated. Read the ONNX file next to it, with one more package, when it stops loading these.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        network = torch.jit.load(str(path), map_location="cpu")
    parts = [part for part in network.modules() if not list(part.children()) and part.original_name != "Identity"]
    kinds = [part.original_name for part in parts]
    if kinds != ["Linear", "ELU"] * (len(kinds) // 2) + ["Linear"]:
        raise ValueError(f"the policy {path} has the layers {', '.join(kinds)}, but only linear ones with ELU between them can be used")
    layers = [(part.weight.detach().numpy(), part.bias.detach().numpy()) for part in parts[::2]]
    if (sizes := (layers[0][0].shape[1], len(layers[-1][1]))) != (seen, decided):
        raise ValueError(f"the policy {path} sees {sizes[0]} numbers and decides on {sizes[1]}, but the robot's joints need {seen} and {decided}")
    return layers


def numbers(values, device):
    return wp.array(values, dtype=float, device=device)


def carried(robot, motors):
    """For every joint of the robot, 1 if it holds up its own weight, otherwise 0."""
    if unknown := set(robot.compensated or ()) - set(motors.names):
        raise ValueError(f"the robot '{robot.name}' has no joint {', '.join(sorted(unknown))} that could compensate gravity")
    return numbers([float(robot.compensates(name)) for name in motors.names], motors.speed.device)
