"""Stands in for `hrisim run` and `hrisim replay` in tests of the website server, without a simulation.

Its live connection and its 3D view share one port, except in a replay: pages say what was asked for, and bytes come back as they were.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

from websockets.datastructures import Headers
from websockets.http11 import Response
from websockets.sync.server import serve

from hrisim.runs.folders import process_start, write_status

command, target = sys.argv[1], Path(sys.argv[2])
folder = Path(sys.argv[sys.argv.index("--folder") + 1]) if command == "run" else target  # resume and replay name the folder itself
port = int(sys.argv[sys.argv.index("--port") + 1]) if command == "replay" else 0
(folder / "arguments.json").write_text(json.dumps(sys.argv[1:]))
if "name: crash" in (folder / "config.yaml").read_text():
    sys.exit("No NVIDIA GPU found")
status = {"state": "starting", "pid": os.getpid(), "process_start": process_start(), "started": time.time(), "episodes_done": 3, "episodes_total": 16}


def page(connection, request):
    if "Upgrade" in request.headers:
        return None
    body = json.dumps({"from": command, "path": request.path, **{k.lower(): v for k, v in request.headers.raw_items()}}).encode()
    return Response(200, "OK", Headers({"Content-Type": "application/json", "Content-Length": str(len(body))}), body)


def talk(connection):
    if connection.subprotocol:
        for message in connection:
            connection.send(message)
        return
    connection.send(json.dumps({"type": "grid", "now": [0, 1], "last": [-1, 2], "violated": [0, 1], "episodes": [0, 1]}))
    for message in connection:
        request = json.loads(message)
        connection.send(json.dumps({"type": "answer", "ok": True, "message": "stopping after this control step", "request": request}))
        if request.get("stop"):
            (folder / "checkpoint.npz").write_text("")
            (folder / "episodes.csv").write_text("environment,episode,result,violated\n1,0,timeout,0\n1,1,success,1\n")
            write_status(folder, status | {"state": "stopped", "ended": time.time()})
            os._exit(0)


def first(connection, offered):
    return offered[0] if offered else None


if command == "replay":
    controls = serve(talk, "127.0.0.1", int(sys.argv[sys.argv.index("--live-port") + 1]))
    threading.Thread(target=controls.serve_forever, daemon=True).start()
with serve(talk, "127.0.0.1", port, process_request=page, select_subprotocol=first) as server:
    if command != "replay":
        own = server.socket.getsockname()[1]
        write_status(folder, status | {"state": "running", "live_port": own, "viewer_port": own})
    server.serve_forever()
