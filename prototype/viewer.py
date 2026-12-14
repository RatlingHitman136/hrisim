"""Web page that shows one environment live. Run: uv run python prototype/viewer.py, stop with Ctrl+C."""

import argparse
import asyncio
import json
import multiprocessing
import threading
import time
import urllib.error
import urllib.request

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

UPDATES_PER_SECOND = 20


def simulate(commands, live, envs, port):
    """The run. It only sends copies out, and reads changes between two control steps."""
    import newton
    import numpy as np
    import torch
    import warp as wp

    import sim as S

    s = S.Sim(envs)
    viewer = newton.viewer.ViewerViser(host="127.0.0.1", port=port, verbose=False)
    viewer.picking_enabled = False  # pulling on bodies with the mouse would change the results
    # The viewer gets its own copy of one environment. That is much faster than showing one of many,
    # and nothing done in it, such as its pause button, can reach the simulation.
    model = s.build(1)
    state = model.state()
    viewer.set_model(model)
    viewer.set_camera(wp.vec3(1.9, -1.7, 1.3), pitch=-22.0, yaw=135.0)
    viewer.server.gui.configure_theme(control_layout="collapsible", show_logo=False, show_share_button=False)

    opened, shown, viewer_ms = None, 0.0, 0.0
    worst = torch.full((envs,), S.NOT_VALID, device=s.device)
    one = lambda pose: wp.array([pose], dtype=wp.transform)
    paint = lambda rgb: wp.array([rgb], dtype=wp.vec3)
    clear = lambda value: wp.array([value], dtype=float)

    def draw(env):
        nonlocal shown
        wp.copy(state.body_q, s.state_0.body_q, src_offset=env * model.body_count, count=model.body_count)
        clearance = s.clearance[env].numpy()
        human = state.body_q.numpy()[-1]
        viewer.begin_frame(shown)
        viewer.log_state(state)
        for slot, (kind, rule, size, margin, follows, pose) in enumerate(s.shown_zones):
            if rule == S.KEEP_IN or kind == S.HALF_SPACE:
                continue  # the workspace and the floor would hide everything else
            at = human if follows else np.array(pose, dtype=np.float32)
            color = paint((0.85, 0.1, 0.1) if clearance[:, slot].min() < 0 else (0.95, 0.6, 0.2))
            shape, scale = (newton.GeoType.BOX, np.array(size) / 2) if kind == S.BOX else (newton.GeoType.CAPSULE, (size[0] + margin, size[1] / 2))
            viewer.log_shapes(f"/zone_{slot}", shape, scale, one(at), color, opacities=clear(0.35))
        viewer.end_frame()

    start, steps = time.perf_counter(), 0
    while True:
        while not commands.empty() or opened is None:
            opened = commands.get() if not commands.empty() else 0
            worst.fill_(S.NOT_VALID)
        s.reset(torch.rand(envs, device=s.device) < 1 / 400)  # a new goal every 4 s on average
        s.step(s.controller())
        worst.copy_(torch.minimum(worst, s.worst))
        steps += 1
        now = time.perf_counter()
        if now - shown >= 1 / UPDATES_PER_SECOND:
            shown = now
            wp.synchronize_device()
            begin = time.perf_counter()
            if viewer.server.get_clients():
                draw(opened)
            viewer_ms = 0.9 * viewer_ms + 0.1 * (time.perf_counter() - begin) * 1000
            human = (s.clearance[opened].numpy()[:, 2].min() + s.shown_zones[2][3]).item()
            live.send({"env": opened, "time": steps / S.CONTROL_HZ, "viewer": viewer_ms * UPDATES_PER_SECOND / 10, "clearance": worst[opened].item(), "human": human})
            worst.fill_(S.NOT_VALID)
        ahead = steps / S.CONTROL_HZ - (time.perf_counter() - start)
        if ahead > 0:
            time.sleep(ahead)  # real time, so that it is pleasant to watch
        elif ahead < -1:
            start -= ahead  # too slow to keep up: do not rush afterwards


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>hrisim viewer</title>
<style>
body{margin:0;height:100vh;display:flex;flex-direction:column;font:15px system-ui,sans-serif;color:#1f2328}
header{display:flex;flex-wrap:wrap;gap:8px 28px;align-items:center;padding:10px 16px;border-bottom:1px solid #d0d7de}
input{width:5em;font:inherit;padding:3px 6px} button{font:inherit;padding:3px 10px}
b{display:inline-block;min-width:5em} .bad{color:#b3382c} iframe{flex:1;border:0}
</style>
<header>
<form id="pick"><label>Environment <input id="env" type="number" min="0" max="LAST" value="0" required></label> <button>Open</button> <button type="button" id="next">Next</button></form>
<span>Clearance <b id="clearance">–</b></span><span>Distance to human <b id="human">–</b></span><span>Simulated time <b id="time">–</b></span><span>Viewer cost <b id="viewer">–</b></span><span id="state" role="status">Connecting</span>
</header>
<iframe src="/viewer/" title="Live 3D view"></iframe>
<script>
const $ = id => document.getElementById(id), mm = v => v === undefined || v > 900 ? "–" : (v * 1000).toFixed(0) + " mm"
const live = new WebSocket(`ws://${location.host}/live`)
const choose = env => { document.activeElement.blur(); live.send(JSON.stringify({env})) }
$("pick").onsubmit = e => { e.preventDefault(); choose(+$("env").value) }
$("next").onclick = () => choose((+$("env").value + 1) % (LAST + 1))
live.onmessage = e => {
  const d = JSON.parse(e.data)
  if (d.error) { $("state").textContent = d.error; return }
  if (document.activeElement !== $("env")) $("env").value = d.env
  $("clearance").textContent = mm(d.clearance); $("human").textContent = mm(d.human)
  $("clearance").className = d.clearance < 0 ? "bad" : ""
  $("time").textContent = d.time.toFixed(1) + " s"; $("viewer").textContent = d.viewer.toFixed(1) + " %"
  $("state").textContent = d.clearance < 0 ? "Zone violated" : "Running"
}
live.onclose = () => $("state").textContent = "Server stopped"
</script></html>"""


async def main(envs, port, viewer_port):
    context = multiprocessing.get_context("spawn")
    commands, (receive, send) = context.Queue(), context.Pipe(duplex=False)
    run = context.Process(target=simulate, args=(commands, send, envs, viewer_port), daemon=True)
    run.start()
    send.close()  # so that the server notices when the run ends
    latest = {"error": "Starting the simulation"}

    def listen():
        nonlocal latest
        try:
            while True:
                latest = receive.recv()
        except EOFError:
            latest = {"error": "The simulation has stopped. See the terminal"}

    threading.Thread(target=listen, daemon=True).start()
    page = PAGE.replace("LAST", str(envs - 1)).encode()

    def fetch(path, encoding):
        request = urllib.request.Request(f"http://127.0.0.1:{viewer_port}{path}", headers={"Accept-Encoding": encoding})
        with urllib.request.urlopen(request, timeout=10) as r:
            return Response(r.status, "OK", Headers({k: r.headers[k] for k in ("Content-Type", "Content-Length", "Content-Encoding") if r.headers[k]}), r.read())

    async def files(connection, request):
        """Ordinary page requests. Everything under /viewer/ is passed on to Newton's viewer."""
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        if request.path == "/":
            return Response(200, "OK", Headers({"Content-Type": "text/html; charset=utf-8", "Content-Length": str(len(page))}), page)
        if not request.path.startswith("/viewer/"):
            return connection.respond(404, "Not found\n")
        try:
            return await asyncio.to_thread(fetch, request.path.removeprefix("/viewer"), request.headers.get("Accept-Encoding", ""))
        except urllib.error.HTTPError as e:
            return connection.respond(e.code, "Not found\n")
        except OSError:
            return Response(503, "Starting", Headers({"Content-Type": "text/html", "Refresh": "2"}), b"Starting the simulation. The first start takes about a minute.")

    async def pump(source, target):
        async for message in source:
            await target.send(message)

    async def sockets(browser):
        try:
            if browser.request.path.startswith("/viewer"):
                async with connect(f"ws://127.0.0.1:{viewer_port}", subprotocols=[browser.subprotocol], max_size=None, compression=None) as viewer:
                    both = [asyncio.ensure_future(pump(browser, viewer)), asyncio.ensure_future(pump(viewer, browser))]
                    await asyncio.wait(both, return_when=asyncio.FIRST_COMPLETED)
                    for task in both:
                        task.cancel()
                return

            async def requests():
                async for message in browser:
                    env = json.loads(message).get("env")
                    if isinstance(env, int) and 0 <= env < envs:
                        commands.put(env)

            reading = asyncio.ensure_future(requests())
            while not reading.done():
                await browser.send(json.dumps(latest))
                await asyncio.sleep(1 / UPDATES_PER_SECOND)
        except (ConnectionClosed, OSError):
            pass

    # Only this page may connect, so other websites in the same browser cannot.
    origins = [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]
    first = lambda connection, offered: offered[0] if offered else None
    async with serve(sockets, "127.0.0.1", port, process_request=files, origins=origins, select_subprotocol=first, max_size=None, compression=None):
        print(f"Open http://localhost:{port}", flush=True)
        await asyncio.get_running_loop().create_future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--viewer-port", type=int, default=8081, help="used internally")
    options = parser.parse_args()
    try:
        asyncio.run(main(options.envs, options.port, options.viewer_port))
    except KeyboardInterrupt:
        pass
