"""Adds up the metrics of each episode on the GPU. Their meaning is described in docs/interfaces/metrics.md."""

import torch
import warp as wp

from hrisim.simulator.zones import NOT_VALID

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

RESULTS = ("success", "failure", "violation", "timeout", "invalid")
VALUES = (
    "draws", "duration_s", "violated_share", "min_clearance_m", "speed_in_violation_mps", "min_separation_m", "speed_near_human_mps",
    "collision_s", "path_length_m", "effort_n2m2s", "energy_j", "rms_jerk_mps3", "clamped_steps", "missed_pose_steps", "filtered_steps", "no_safe_command_steps", "protective_stops", "stopped_s",
    "contact_speed_mps", "contact_force_n", "contact_part", "contact_over_limit",
)  # fmt: skip


@wp.struct
class Totals:
    tick: wp.array(dtype=int)
    violated: wp.array(dtype=int)
    now: wp.array(dtype=float)  # smallest clearance at the last physics step, the only one that does not add up
    room: wp.array(dtype=float)  # the same, less what zones want before the robot goes on after a stop
    low: wp.array(dtype=float)
    speed: wp.array(dtype=float)
    near: wp.array(dtype=float)  # smallest separation from the human
    near_speed: wp.array(dtype=float)
    window: wp.array(dtype=float)  # smallest clearance and separation since the live view last looked
    window_near: wp.array(dtype=float)
    path: wp.array(dtype=float)
    effort: wp.array(dtype=float)
    energy: wp.array(dtype=float)
    touched: wp.array(dtype=int)
    last: wp.array(dtype=wp.vec3)
    zone: wp.array2d(dtype=int)


@wp.kernel
def _count(
    held: wp.array(dtype=bool), clearance: wp.array3d(dtype=float), body_q: wp.array2d(dtype=wp.transform),
    body_qd: wp.array2d(dtype=wp.spatial_vector), main: int, torque: wp.array2d(dtype=float),
    before: wp.array2d(dtype=float), after: wp.array2d(dtype=float), touching: wp.array(dtype=int), first: int, joints: int, dt: float, separation: wp.array(dtype=float), near_distance: float, resume: wp.array(dtype=float), totals: Totals,
):  # fmt: skip
    env = wp.tid()
    if held[env]:
        return
    low, room = float(NOT_VALID), float(NOT_VALID)
    for slot in range(clearance.shape[2]):
        for link in range(clearance.shape[1]):
            low, room = wp.min(low, clearance[env, link, slot]), wp.min(room, clearance[env, link, slot] - resume[slot])
            if clearance[env, link, slot] < 0.0:
                totals.zone[env, slot] = 1
    totals.now[env] = low
    totals.room[env] = room
    totals.low[env] = wp.min(totals.low[env], low)
    speed = wp.length(wp.spatial_top(body_qd[env, main]))
    if low < 0.0:
        totals.violated[env] += 1
        totals.speed[env] = wp.max(totals.speed[env], speed)
    totals.near[env] = wp.min(totals.near[env], separation[env])
    totals.window[env] = wp.min(totals.window[env], low)
    totals.window_near[env] = wp.min(totals.window_near[env], separation[env])
    if separation[env] < near_distance:
        totals.near_speed[env] = wp.max(totals.near_speed[env], speed)
    here = wp.transform_get_translation(body_q[env, main])
    totals.path[env] += wp.length(here - totals.last[env])
    totals.last[env] = here
    for j in range(joints):
        totals.effort[env] += torque[env, j] * torque[env, j] * dt
        totals.energy[env] += wp.abs(torque[env, j] * 0.5 * (before[env, first + j] + after[env, first + j])) * dt
    totals.touched[env] += touching[env]
    totals.tick[env] += 1


class Metrics:
    def __init__(self, num_envs, episodes, most, slots, physics, robot, human, near_distance, dt, period, device, extra=(), collisions=None, judges_contact=False):
        """collisions: watches for contact with obstacles, or None without any. episodes: how many count per environment, at first. most: how many could. extra: names of the task's own metrics. judges_contact: whether there are limits for the force of a contact."""
        self.names, self.judges_contact = VALUES + tuple(extra), judges_contact
        self.n, self.dt, self.period, self.physics, self.device, self.near_distance = num_envs, dt, period, physics, device, near_distance
        # The body whose motion counts: the end effector, or the base of a robot without one.
        self.main = physics.body_names.index(robot.end_effector) if robot.end_effector else 0
        self.separation = human.separation_wp if human else wp.full(num_envs, NOT_VALID, dtype=float, device=device)
        self.obstacles, self.touching = collisions is not None, collisions.touching if collisions else wp.zeros(num_envs, dtype=int, device=device)
        self.wp, kinds = Totals(), {name: float for name in ("now", "room", "low", "speed", "near", "near_speed", "path", "effort", "energy", "window", "window_near")}
        kinds |= {"tick": int, "violated": int, "touched": int, "last": wp.vec3}
        for name, kind in kinds.items():
            setattr(self.wp, name, wp.zeros(num_envs, dtype=kind, device=device))
        self.wp.zone = wp.zeros((num_envs, slots), dtype=int, device=device)
        self.totals = {name: wp.to_torch(getattr(self.wp, name)) for name in (*kinds, "zone")}
        self.held_wp = wp.zeros(num_envs, dtype=bool, device=device)
        self.held = wp.to_torch(self.held_wp)
        zeros = lambda *size, dtype=torch.float32: torch.zeros(num_envs, *size, device=self.held.device, dtype=dtype)
        self.steps, self.clamped, self.missed, self.filtered, self.no_safe = (zeros(dtype=torch.long) for _ in range(5))
        self.velocity, self.acceleration, self.jerk = zeros(3), zeros(3), zeros()
        # One place for every episode that can count, filled in as episodes end. Extra episodes have no place.
        self.kept = zeros(most, len(self.names)), torch.full((num_envs, most), -1, dtype=torch.long, device=self.held.device), zeros(most, slots, dtype=torch.bool)
        self.count_rounds(episodes)

    def count_rounds(self, rounds):
        """From now on, the first `rounds` episodes of every environment count. `values`, `result` and `zone` show only these."""
        self.rounds = rounds
        self.values, self.result, self.zone = (kept[:, :rounds] for kept in self.kept)

    def start(self, starting):
        for name, total in self.totals.items():
            mask = starting if total.dim() == 1 else starting[:, None]
            total.masked_fill_(mask, NOT_VALID if name in ("now", "room", "low", "near", "window", "window_near") else 0)
        self.totals["last"][:] = torch.where(starting[:, None], self.physics.body_q[:, self.main, :3], self.totals["last"])
        for value in (self.steps, self.clamped, self.missed, self.filtered, self.no_safe, self.velocity, self.acceleration, self.jerk):
            value.masked_fill_(starting if value.dim() == 1 else starting[:, None], 0)

    def count(self, clearance, resume):
        """After every physics step, inside the recorded loop. resume: for each zone, the clearance before the robot goes on after a stop."""
        p = self.physics
        wp.launch(_count, self.n, inputs=[self.held_wp, clearance, p.next_body_q_wp, p.next_body_qd_wp, self.main, p.torque_wp,
                  p.qd_all_wp, p.next_qd_wp, self.touching, p.speeds.start, p.joints, self.dt, self.separation, self.near_distance, resume], outputs=[self.wp], device=self.device)  # fmt: skip

    def count_step(self, clamped, missed, filtered, no_safe):
        """After every control step."""
        going = ~self.held
        velocity = self.physics.body_qd[:, self.main, :3]
        acceleration = (velocity - self.velocity) / self.period
        jerk = ((acceleration - self.acceleration) / self.period).square().sum(1)
        self.jerk += torch.where(going & (self.steps >= 1), jerk, 0)
        self.velocity[:], self.acceleration[:] = velocity, acceleration
        self.steps += going
        for total, happened in ((self.clamped, clamped), (self.missed, missed), (self.filtered, filtered), (self.no_safe, no_safe)):
            total += happened & going

    def finish(self, finished, result, episode, draws, stops, stopped, contact=None, extra=None):
        """Write down the episodes that just ended, unless they are extra ones. stops, stopped: how often the robot had to stop, and for how many physics steps. contact: the columns about contact with the person, or None without one. extra: the task's own metrics, one column each."""
        t, steps = self.totals, (self.steps - 1).clamp(min=1)
        nothing = torch.full_like(t["low"], float("nan"))
        row = torch.stack([
            draws.float() + 1,
            t["tick"] * self.dt,
            t["violated"] / t["tick"].clamp(min=1),
            torch.where(t["low"] >= NOT_VALID, nothing, t["low"]),
            torch.where(t["violated"] == 0, nothing, t["speed"]),
            torch.where(t["near"] >= NOT_VALID, nothing, t["near"]),
            torch.where(t["near"] >= self.near_distance, nothing, t["near_speed"]),
            t["touched"] * self.dt if self.obstacles else nothing,
            t["path"],
            t["effort"] if self.physics.joints else nothing,  # of a robot that flies, only the rotors do work
            t["energy"] if self.physics.joints else nothing,
            (self.jerk / steps).sqrt(),
            self.clamped.float(),
            self.missed.float(),
            self.filtered.float(),
            self.no_safe.float(),
            stops.float(),
            stopped * self.dt,
            *(contact or [nothing] * 4),
            *([] if extra is None else extra.float().unbind(1)),
        ], dim=1)  # fmt: skip
        values, results, zone = self.kept
        here = (torch.arange(results.shape[1], device=episode.device) == episode[:, None]) & finished[:, None]
        values[:] = torch.where(here[..., None], row[:, None], values)
        zone[:] = torch.where(here[..., None], t["zone"][:, None] > 0, zone)
        results[:] = torch.where(here, result[:, None], results)
