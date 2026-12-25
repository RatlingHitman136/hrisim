"""The robot's firmware: what happens between a command and the motors, at every physics step."""

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster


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


class Drive:
    """Follows the command, holds up the joints that compensate gravity, and brakes when told to stop."""

    def __init__(self, robot, motors, deceleration, torque):
        """deceleration: in rad/s per physics step. torque: whether the command is joint torques instead of joint speeds."""
        self.motors, self.n, self.device = motors, motors.speed.shape[0], motors.speed.device
        if unknown := set(robot.compensated or ()) - set(motors.names):
            raise ValueError(f"the robot '{robot.name}' has no joint {', '.join(sorted(unknown))} that could compensate gravity")
        numbers = lambda values: wp.array(values, dtype=float, device=self.device)
        carried = numbers([float(robot.compensates(name)) for name in motors.names])
        self.settings = [motors.speed, motors.weight, carried, motors.first, deceleration, numbers(robot.velocity_gain), numbers(robot.max_torque), int(torque)]
        self.command_wp, self.braking = (wp.zeros(motors.speed.shape, dtype=float, device=self.device) for _ in range(2))
        self.before, self.standing = wp.zeros(self.n, dtype=int, device=self.device), wp.zeros(self.n, dtype=bool, device=self.device)
        self.command: torch.Tensor = wp.to_torch(self.command_wp)  # set by the controller, or the last filter

    def tick(self, stopping):
        """stopping: per environment, whether the robot has to stop. `standing` then says whether it is at rest after one more step."""
        inputs, outputs = [self.command_wp, stopping, *self.settings], [self.before, self.braking, self.standing, self.motors.target, self.motors.force]
        wp.launch(_run, self.n, inputs=inputs, outputs=outputs, device=self.device)
