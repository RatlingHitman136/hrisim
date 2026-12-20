"""Run folders: their names, status.json, and whether a run's program is still there.

The website server imports this too, so it must stay free of PyTorch, Warp and Newton.
"""

import json
import socket
import time
from pathlib import Path


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def new_folder(where, name):
    base = Path(where) / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder, count = base, 2
    while True:
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            folder, count = Path(f"{base}-{count}"), count + 1


def process_start(pid="self"):
    """When a program started, so that a later program that gets the same number is not taken for it. None if it is gone."""
    try:
        state, *rest = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if state == "Z" else rest[18]  # Z: it ended, and only its entry is left
    except (OSError, IndexError):
        return None


def alive(status):
    """Whether the program that wrote this status still runs."""
    started = process_start(status.get("pid"))
    return started is not None and started == status.get("process_start")


def write_status(folder, status):
    """status.json tells others, such as the website server, how the run is doing. Replaced at once, never half written."""
    part = folder / "status.json.part"
    part.write_text(json.dumps(status, indent=2) + "\n")
    part.replace(folder / "status.json")


def read_json(path):
    """What a JSON file of a run says, or nothing if it is missing or broken."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
