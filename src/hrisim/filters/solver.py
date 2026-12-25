"""Finds, for every robot at once, the joint speeds closest to the wanted ones that respect all limits."""

from functools import cache

import torch
import warp as wp

wp.set_module_options({"enable_backward": False})  # no gradients needed, so it compiles faster

MOST_STEPS = 60
TINY = 1.0e-5


@cache
def speeds(joints):
    """The type of a row of joint speeds. Warp needs to know its length when it compiles."""
    return wp.types.vector(joints, float)


@cache
def solve_kernel(joints):
    """The solver for robots with this many joints."""
    Speeds, Square = speeds(joints), wp.types.matrix((joints, joints), float)

    @wp.func
    def _settle(kept: Square, offset: Speeds, count: int, wanted: Speeds) -> Speeds:
        """The speeds closest to the wanted ones that meet every kept limit exactly. Free of rounding errors from earlier steps."""
        x, basis = 1.0 * wanted, Square()
        for k in range(count):
            v, b = 1.0 * kept[k], float(offset[k])
            first = wp.length(v)
            for _ in range(2):  # twice, because once is not precise enough for limits that are nearly parallel
                for m in range(k):
                    part = wp.dot(basis[m], v)
                    v = v - part * basis[m]
                    b -= part * wp.dot(basis[m], x)
            size = wp.length(v)
            if size > 1.0e-4 * first:
                basis[k] = v / size
                x = x + (b / size - wp.dot(basis[k], x)) * basis[k]
        return x


    @wp.kernel(enable_backward=False, module="unique")
    def _solve(
        rows: wp.array2d(dtype=Speeds), floor: wp.array2d(dtype=float), wanted: wp.array(dtype=Speeds), low: wp.array(dtype=Speeds),
        high: wp.array(dtype=Speeds),    nearby: wp.array2d(dtype=int), speed: wp.array(dtype=Speeds), solved: wp.array(dtype=bool),
    ):  # fmt: skip
        """The method of Goldfarb and Idnani. It starts at the wanted speeds and adds the worst broken limit, one at a time.

        Only limits that currently hold the speeds back are kept, never more than there are joints. Each step moves to the
        best speeds for the kept limits, dropping those that no longer push back. The result is exact, not an approximation.
        """
        env = wp.tid()
        x = 1.0 * wanted[env]  # multiplying makes a copy; a plain assignment would be a second name for the same memory
        kept, offset, push = Square(), Speeds(), Speeds()  # the limits in use, one per row, and how hard each pushes
        count, state, candidates = int(0), int(0), int(0)  # state 0: searching, 1: solved, 2: impossible
        for i in range(floor.shape[1]):  # limits that hold at every allowed speed, such as for distant zones, cannot matter
            smallest = float(0.0)
            for j in range(joints):
                smallest += wp.min(rows[env, i][j] * low[env][j], rows[env, i][j] * high[env][j])
            if smallest < floor[env, i]:
                nearby[env, candidates] = i
                candidates += 1
        for _ in range(MOST_STEPS):
            # The limit that is broken most, counting the slowest and fastest allowed joint speeds as limits too.
            worst, a, b = float(-TINY), Speeds(), float(0.0)
            for n in range(candidates):
                i = nearby[env, n]
                gap = wp.dot(rows[env, i], x) - floor[env, i]
                if gap < worst:
                    worst = gap
                    a = 1.0 * rows[env, i]
                    b = 1.0 * floor[env, i]
            for j in range(joints):
                if high[env][j] - x[j] < worst:
                    worst = high[env][j] - x[j]
                    a = Speeds()
                    a[j] = -1.0
                    b = -high[env][j]
                if x[j] - low[env][j] < worst:
                    worst = x[j] - low[env][j]
                    a = Speeds()
                    a[j] = 1.0
                    b = 1.0 * low[env][j]
            if worst >= -TINY:
                state = 1
                break
            new_push = float(0.0)
            for _ in range(2 * joints):
                # Split the new limit into a part along the kept ones (r) and a part that is free to move (z).
                basis, upper, along, r = Square(), Square(), Speeds(), Speeds()
                z = 1.0 * a
                for k in range(count):
                    v = 1.0 * kept[k]
                    for m in range(k):
                        upper[m, k] = wp.dot(basis[m], v)
                        v = v - upper[m, k] * basis[m]
                    upper[k, k] = wp.length(v)
                    basis[k] = v / upper[k, k]
                    along[k] = wp.dot(basis[k], z)
                    z = z - along[k] * basis[k]
                for back in range(count):
                    k = count - 1 - back
                    value = float(along[k])
                    for m in range(k + 1, count):
                        value -= upper[k, m] * r[m]
                    r[k] = value / upper[k, k]
                # Go until the new limit holds, or until a kept one stops pushing.
                reach, drop = float(1.0e30), int(-1)
                for k in range(count):
                    if r[k] > TINY and push[k] / r[k] < reach:
                        reach, drop = push[k] / r[k], k
                room = wp.dot(z, z)
                full = float(1.0e30)
                if room > TINY * TINY * 100.0:
                    full = (b - wp.dot(a, x)) / room
                step = wp.min(reach, full)
                if step >= 1.0e30:
                    state = 2
                    break
                if full < 1.0e30:
                    x = x + step * z
                push = push - step * r
                new_push += step
                if full <= reach:
                    kept[count] = a
                    offset[count] = b
                    push[count] = new_push
                    count += 1
                    break
                for k in range(drop, count - 1):
                    kept[k] = kept[k + 1]
                    offset[k] = offset[k + 1]
                    push[k] = push[k + 1]
                count -= 1
                push[count] = 0.0
            if state == 2:
                break
        if state == 1:
            x = _settle(kept, offset, count, wanted[env])
        speed[env] = x
        solved[env] = state == 1

    return _solve


class Solver:
    """Minimizes the change to `wanted` so that rows @ speed >= floor and low <= speed <= high."""

    def __init__(self, num_envs, limits, joints, device):
        self.device, self.kind, self.kernel = str(device), speeds(joints), solve_kernel(joints)
        self.nearby = wp.zeros((num_envs, limits), dtype=int, device=self.device)
        self.speed, self.solved = torch.zeros(num_envs, joints, device=device), torch.zeros(num_envs, dtype=torch.bool, device=device)

    def __call__(self, rows, floor, wanted, low, high):
        """Returns the speeds, and whether they respect everything. Every row has length 1, or a floor that it cannot miss."""
        inputs = [rows, floor, *(wp.from_torch(v.contiguous(), dtype=self.kind) for v in (wanted, low, high))]
        wp.launch(self.kernel, len(wanted), inputs=inputs, outputs=[self.nearby, wp.from_torch(self.speed, dtype=self.kind), wp.from_torch(self.solved)], device=self.device)
        return self.speed, self.solved
