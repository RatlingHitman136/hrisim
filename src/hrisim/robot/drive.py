"""The robot's firmware: what happens between a command and the motors, at every physics step."""

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

STILL = 0.2  # rad/s. A wheel slower than this stands

@wp.kernel
def _run(
    command: wp.array2d(dtype=float), stopping: wp.array(dtype=int), measured: wp.array2d(dtype=float), weight: wp.array2d(dtype=float),
    carried: wp.array(dtype=float), first: int, slowdown: float, gain: wp.array(dtype=float), limit: wp.array(dtype=float), torque: int,
    before: wp.array(dtype=int), braking: wp.array2d(dtype=float), standing: wp.array(dtype=bool), target: wp.array2d(dtype=float),
    force: wp.array2d(dtype=float),
):  # fmt: skip
    """Hold the joints up against gravity, and pass the command on or brake.

    With torque commands the motors follow no speed, so the brake is a damper toward the falling speed.
    """
    env = wp.tid()
    for i in range(carried.shape[0]):
        force[env, i] = carried[i] * weight[env, i]
    fastest = float(0.0)
    for j in range(command.shape[1]):
        wanted, speed = float(command[env, j]), float(measured[env, j])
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
        most = float(faster[k])
        if wp.abs(wanted) < wp.abs(now[env, k]):
            most = slower[k]
        now[env, k] += wp.clamp(wanted - now[env, k], -most, most)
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


class JointDrive:
    """For commands to the joints. Follows them, holds up the joints that compensate gravity, and brakes when told to stop."""

    def __init__(self, robot, motors, deceleration, torque):
        """deceleration: in rad/s per physics step. torque: whether the command is joint torques instead of joint speeds."""
        self.motors, self.n, self.device = motors, motors.speed.shape[0], motors.speed.device
        self.settings = [motors.speed, motors.weight, carried(robot, motors), motors.first, deceleration, numbers(robot.velocity_gain, self.device),
                         numbers(robot.max_torque, self.device), int(torque)]  # fmt: skip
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
        if len(driving.wheels) != len(robot.joints):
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


def numbers(values, device):
    return wp.array(values, dtype=float, device=device)


def carried(robot, motors):
    """For every joint of the robot, 1 if it holds up its own weight, otherwise 0."""
    if unknown := set(robot.compensated or ()) - set(motors.names):
        raise ValueError(f"the robot '{robot.name}' has no joint {', '.join(sorted(unknown))} that could compensate gravity")
    return numbers([float(robot.compensates(name)) for name in motors.names], motors.speed.device)
