"""Checks the prototype and measures its speed. Run: uv run python prototype/first_test.py"""

import json
import subprocess
import sys
import time

import sim as S
from sim import TICKS, Sim, newton, np, rotate, torch, wp

SIZES = (1, 256, 1024, 4096)
results = []


def check(name, passed, detail):
    results.append(bool(passed))
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)


def reference_clearance(kind, rule, size, margin, pose, a, b, r, samples=10001):
    """Slow, independent version in 64-bit: try many points along the link."""
    inverse = pose[:, 3:] * [-1, -1, -1, 1]
    t = np.linspace(0, 1, samples)[None, :, None]
    p = a[:, None] * (1 - t) + b[:, None] * t - pose[:, None, :3]
    p = rotate(np.broadcast_to(inverse[:, None], (*p.shape[:2], 4)), p)
    s = size[:, None]
    round_shape = np.linalg.norm(p - [0, 0, 1] * np.clip(p, -s[..., 1:2] / 2, s[..., 1:2] / 2) * (kind == S.CAPSULE)[:, None, None], axis=2) - s[..., 0]
    q = np.abs(p) - s / 2
    box = np.linalg.norm(np.maximum(q, 0), axis=2) + np.minimum(q.max(2), 0)
    d = np.where((kind == S.BOX)[:, None], box, np.where((kind == S.HALF_SPACE)[:, None], p[..., 2], round_shape))
    return np.where(rule == S.KEEP_IN, -d.max(1), d.min(1)) - r - margin


def check_clearance():
    n, rng = 4000, np.random.default_rng(0)
    quat = rng.normal(size=(2, n, 4))
    quat /= np.linalg.norm(quat, axis=2, keepdims=True)
    link = np.concatenate([rng.uniform(-0.5, 0.5, (n, 3)), quat[0]], 1)
    pose = np.concatenate([rng.uniform(-0.5, 0.5, (n, 3)), quat[1]], 1)
    kind, rule = rng.integers(0, 4, n), rng.integers(0, 2, n)
    size, margin = rng.uniform(0.1, 1.0, (n, 3)), rng.uniform(0, 0.1, n)
    a, b, r = np.array([0.02, 0.0, -0.1]), np.array([-0.01, 0.03, 0.15]), 0.06
    out = wp.zeros((n, 1, 1), dtype=float)
    two = lambda v, dtype: wp.array(v.reshape(n, 1, *v.shape[1:]).astype(np.int32 if dtype is int else np.float32), dtype=dtype)
    wp.launch(S.measure_clearance, out.shape, outputs=[out], inputs=[
        wp.array(link.astype(np.float32), dtype=wp.transform), two(np.arange(n), int), wp.array([a], dtype=wp.vec3), wp.array([b], dtype=wp.vec3),
        wp.array([r], dtype=float), two(kind, int), two(rule, int), two(size, wp.vec3), two(margin, float), two(np.full(n, -1), int), two(pose, wp.transform),
    ])  # fmt: skip
    ends = [rotate(link[:, 3:], np.broadcast_to(e, (n, 3))) + link[:, :3] for e in (a, b)]
    exact = np.concatenate([
        reference_clearance(kind[i], rule[i], size[i], margin[i], pose[i], ends[0][i], ends[1][i], r) for i in np.array_split(np.arange(n), 40)
    ])  # fmt: skip
    error = np.abs(out.numpy()[:, 0, 0] - exact).max() * 1000
    check("Clearance matches the CPU", error < 0.1, f"largest difference {error:.4f} mm over {n} pairs, {(exact < 0).mean():.0%} of them violated")


def check_gravity():
    moved = {}
    for on in (True, False):
        s = Sim(4, drives=False, gravity_compensation=on)
        start = s.q[:, :7].clone()
        for _ in range(100):
            s.step(torch.zeros(4, 7, device=s.device))
        moved[on] = torch.rad2deg((s.q[:, :7] - start).abs().max()).item()
    check("Gravity compensation holds the arm", moved[True] < 1 < moved[False], f"moves {moved[True]:.3f} degrees in 1 s without motors, and {moved[False]:.0f} with it switched off")


def check_capsules(s):
    """Compare how far capsule and real link reach in many directions."""
    d = np.random.default_rng(0).normal(size=(20000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    extra = [(np.maximum(d @ a, d @ b) + r - (p @ d.T).max(0)) * 1000 for p, (a, b, r) in zip(s.link_points, s.capsules)]
    worst = int(np.argmax([e.max() for e in extra]))
    check("Capsules cover the whole link", min(e.min() for e in extra) >= 0, f"they stick out {np.mean([e.mean() for e in extra]):.0f} mm on average, at most {extra[worst].max():.0f} mm ({S.LINKS[worst]})")


def check_simulation():
    s = Sim(64)
    check_capsules(s)
    q0, qd0, goal0 = s.q.clone(), s.qd.clone(), s.goal.clone()
    nobody, everyone = (torch.full((64,), v, device=s.device) for v in (False, True))

    def rollout(reset=None, run=lambda: wp.capture_launch(s.graph)):
        s.q.copy_(q0), s.qd.copy_(qd0), s.goal.copy_(goal0), s.tick.zero_(), s.violated_wp.zero_()
        wp.to_torch(s.world_mask)[:64] = everyone
        s.solver.reset(s.state_0, s.world_mask, flags=0)
        newton.eval_fk(s.model, s.state_0.joint_q, s.state_0.joint_qd, s.state_0)
        for i in range(200):
            s.target_qd.copy_(s.controller())
            run()
            if reset is not None and i == 50:
                s.reset(reset)
        return s.q.clone()

    first, second = rollout(), rollout()
    noise = (first - second).abs().max().item()
    error = (s.goal - s.q[:, :7]).abs().max().item()
    check("Arms reach their goal", error < 0.02, f"largest error {error:.4f} rad after 2 s")
    cube = (s.q[:, 11] - 0.025).abs().max().item() * 1000
    check("Cubes rest on the ground", cube < 1, f"at most {cube:.2f} mm off")
    tick, phase = s.tick.numpy()[0], s.phase.numpy()
    x = 0.85 + 0.25 * np.cos(np.pi * tick * S.DT + phase)
    human = np.abs(s.state_0.body_q.numpy()[s.human_body.numpy(), 0] - x).max() * 1000
    check("The human follows its path", human < 0.1 and tick == 200 * TICKS, f"{human:.4f} mm off after {tick} ticks")
    eager = (rollout(run=s.ticks) - first).abs().max().item()
    check("The recorded loop does the same as the normal one", eager < 1e-3, f"largest difference {eager:.1e} (two identical runs differ by {noise:.1e})")

    some = nobody.clone()
    some[[3, 7, 40]] = True
    before = [t.clone() for t in (s.q, s.qd, s.body_q)]
    s.reset(some)
    same = all(torch.equal(t[~some], b[~some]) for t, b in zip((s.q, s.qd, s.body_q), before))
    fresh = s.model.state()
    newton.eval_fk(s.model, s.state_0.joint_q, s.state_0.joint_qd, fresh)
    stale = (wp.to_torch(fresh.body_q).view_as(s.body_q) - s.body_q).abs().max().item() * 1000
    changed = (before[0][some] - s.q[some]).abs().max().item()
    check("A reset leaves other environments alone", same and changed > 0.01, "their state is bit for bit the same")
    check("Link poses are right after a reset", stale < 0.01, f"largest difference {stale:.4f} mm")
    later = (rollout(reset=some) - first)[~some].abs().max().item()
    check("Others are still the same 1.5 s later", later <= max(10 * noise, 1e-4), f"largest difference {later:.1e}")


def benchmark(n):
    free = torch.cuda.mem_get_info()[0]
    s = Sim(n, fill_slots=True)

    def clock(function, repeat=100):
        function()
        wp.synchronize_device()
        start = time.perf_counter()
        for _ in range(repeat):
            function()
        wp.synchronize_device()
        return (time.perf_counter() - start) / repeat * 1000

    def control_step():
        s.reset(torch.rand(n, device=s.device) < 0.001)
        s.step(s.controller())

    def only(*parts):
        def run():
            for i in range(TICKS):
                for part in parts:
                    part()
        return lambda g=s.record(run): wp.capture_launch(g)

    def physics():
        s.physics()
        s.state_0.assign(s.state_1)

    for _ in range(200):
        control_step()
    out = {"envs": n, "step": clock(control_step, 300)}
    out["fast"] = clock(lambda: wp.capture_launch(s.graph))
    out["fast_python"] = clock(s.ticks, 30)
    out["physics"], out["gravity"] = clock(only(physics)), clock(only(s.joint_layer))
    out["zones"] = clock(only(lambda: s.zones(s.state_0), lambda: s.count(True)))
    out["controller"] = clock(lambda: s.target_qd.copy_(s.controller()))
    nobody = torch.zeros(n, dtype=torch.bool, device=s.device)
    out["reset"] = clock(lambda: s.reset(nobody))
    d = s.solver.mjw_data
    out["contacts"], out["contact_room"] = int(d.nacon.numpy()[0]), int(d.naconmax)
    out["finite"] = bool(torch.isfinite(s.q).all())
    out["memory"] = (free - torch.cuda.mem_get_info()[0]) / 2**30
    print("RESULT" + json.dumps(out))


def report():
    print("\n| Environments | Control step | Real time factor | Physics steps per second | Memory |\n| --- | --- | --- | --- | --- |")
    runs = {}
    for n in SIZES:
        done = subprocess.run([sys.executable, __file__, "--bench", str(n)], capture_output=True, text=True)
        line = [l for l in done.stdout.splitlines() if l.startswith("RESULT")]
        if not line:
            print(f"| {n} | failed: {(done.stderr.strip().splitlines() or ['no message'])[-1][:120]} | | | |", flush=True)
            continue
        r = runs[n] = json.loads(line[0][6:])
        r["overflow"] = "overflow - please increase" in done.stdout + done.stderr
        print(f"| {n:,} | {r['step']:.2f} ms | {10 / r['step']:.1f}× | {n * TICKS / r['step'] * 1000:,.0f} | {r['memory']:.1f} GB |", flush=True)
    blocks = ("physics", "gravity", "zones", "controller", "reset", "fast", "fast_python")
    print("\nMilliseconds per control step\n| Environments | " + " | ".join(blocks) + " |\n|" + " --- |" * (len(blocks) + 1))
    for n, r in runs.items():
        print(f"| {n:,} | " + " | ".join(f"{r[b]:.2f}" for b in blocks) + " |")
    print()
    r = runs.get(1024)
    check("1,024 environments run in real time", r and r["step"] <= 10, f"{10 / r['step']:.1f} times real time" if r else "did not run")
    check("Memory stays under 8 GB", r and r["memory"] < 8, f"{r['memory']:.1f} GB" if r else "did not run")
    check("All values stay finite and contacts fit", runs and all(v["finite"] and not v["overflow"] for v in runs.values()), ", ".join(f"{v['contacts']:,} of {v['contact_room']:,}" for v in runs.values()))


if __name__ == "__main__":
    if "--bench" in sys.argv:
        benchmark(int(sys.argv[-1]))
    else:
        check_clearance()
        check_gravity()
        check_simulation()
        report()
        sys.exit(0 if all(results) else 1)
