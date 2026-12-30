"""The runs of one folder: a queue, one program per run, and what each of them says about itself.

Everything is read from the run folders, so a server that starts again knows as much as the one before it.
"""

import contextlib
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from hrisim.cli import RESULTS
from hrisim.config import ConfigError, check
from hrisim.runs.folders import alive, new_folder, process_start, read_json, write_status

ACTIVE = ("starting", "running")  # these use the GPU
CHECKPOINT = "checkpoint.npz"  # what a run can go on from, see checkpoint.py
ALL_DONE = 2  # see "Grid codes" in docs/interfaces/http-api.md


class NotPossible(Exception):
    """A request that does not fit the state of the run."""


def ask(port, kind, request=None):
    """The first message of this kind from a run, after sending it a request."""
    try:
        with connect(f"ws://127.0.0.1:{port}", max_size=None) as live:
            if request:
                live.send(json.dumps(request))
            while True:
                message = json.loads(live.recv(timeout=30))
                if message["type"] == kind and (request is None or message.get("request") == request):
                    return message
    except (OSError, WebSocketException) as error:  # also when the time is up
        raise NotPossible("the run did not answer. It may have just ended") from error


def last_words(folder):
    """The last line that a run printed, which names the error if it ended with one."""
    try:
        lines = (folder / "log.txt").read_text(errors="replace").split("\n")
    except OSError:
        lines = []
    return next((line.strip() for line in reversed(lines) if line.strip()), "")


class Runs:
    def __init__(self, folder, allow=(), command=(sys.executable, "-m", "hrisim.cli")):
        """allow: your own classes as 'module:Class', passed on to every run. command: what starts a run, replaced in tests."""
        self.folder, self.allow, self.command = Path(folder), allow, command
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def find(self, name):
        """The folder of a run. Raises KeyError."""
        folder = self.folder / name
        if not re.fullmatch(r"[\w-]+", name) or not (folder / "config.yaml").is_file():
            raise KeyError(name)
        return folder

    def status(self, folder):
        """What status.json says, corrected if the run's program is gone without a word."""
        with self.lock:
            status = read_json(folder / "status.json")
            if status.get("state") in ACTIVE and not alive(status):
                status = read_json(folder / "status.json")  # it may have finished just before it was gone
                if status.get("state") in ACTIVE:
                    words = last_words(folder)
                    status |= {"state": "failed", "ended": time.time(), "error": "Its program ended without finishing" + (f": {words}" if words else "")}
                    write_status(folder, status)
            return status

    def describe(self, folder):
        status = self.status(folder)
        summary = {} if status.get("state") in ("queued", *ACTIVE) else read_json(folder / "summary.json")
        episodes, rate = summary.get("episodes", {}), summary.get("metrics", {}).get("success_rate", {})
        state = status.get("state") or ("finished" if summary else "failed")  # runs of older versions have no status.json
        return {
            "id": folder.name, "name": re.sub(r"-\d{8}-\d{6}(-\d+)?$", "", folder.name),
            "state": state, "can_resume": state in ("stopped", "failed") and (folder / CHECKPOINT).exists(),
            "episodes_done": episodes.get("total", status.get("episodes_done")),
            "episodes_total": episodes.get("planned", status.get("episodes_total", episodes.get("total"))),
            "success_rate": rate.get("value", status.get("success_rate")), "edited": summary.get("edited", False),
            "queued": status.get("queued"), "started": status.get("started"), "ended": status.get("ended"),
            "processes": status.get("processes", 1), "error": status.get("error") or (None if status or summary else "It left no results"),
        }  # fmt: skip

    def list(self):
        """All runs, newest first."""
        # shortcut: reads every run again each time, fine for some hundred runs; keep the finished ones in memory beyond that
        folders = [path.parent for path in self.folder.glob("*/config.yaml")]
        runs = []
        for folder in folders:
            try:
                run = self.describe(folder)
                runs.append((run["queued"] or run["started"] or (folder / "config.yaml").stat().st_mtime, run))
            except FileNotFoundError:
                pass  # taken out of the queue just now
        return [run for _, run in sorted(runs, key=lambda pair: pair[0], reverse=True)]

    def detail(self, folder):
        """The run as in the list, with its summary, number of environments and recorded environment."""
        try:
            config = yaml.safe_load((folder / "config.resolved.yaml").read_text())
        except (OSError, yaml.YAMLError):
            config = {}
        recorded = config.get("output", {}).get("record_env") if (folder / "replay.npz").exists() else None
        return self.describe(folder) | {
            "summary": read_json(folder / "summary.json") or None, "num_envs": config.get("run", {}).get("num_envs"), "recorded_env": recorded,
        }  # fmt: skip

    def add(self, text, processes=1):
        """Check a config and put it in the queue. processes: how many share the work on the CPU. Returns the id of the run. Raises ConfigError."""
        try:
            raw = yaml.safe_load(text)
        except (yaml.YAMLError, RecursionError) as error:
            raise ConfigError([f"not valid YAML: {error}"]) from error
        config, problems = check(raw, imports=False)
        if isinstance(raw, dict) and isinstance(raw.get("output"), dict) and "folder" in raw["output"]:
            problems = [*problems, "output.folder: cannot be chosen here"]
        if problems:
            raise ConfigError(problems)
        with self.lock:
            folder = new_folder(self.folder, config.run.name)
            total = config.run.num_envs * config.run.episodes_per_env
            write_status(folder, {"state": "queued", "queued": time.time(), "episodes_done": 0, "episodes_total": total, "processes": processes})
            (folder / "config.yaml").write_text(text)  # last, because it makes the folder a run
        self.start_next()
        return folder.name

    def resume(self, folder):
        """Put a run that ended early back into the queue, to go on from its last checkpoint. Raises NotPossible."""
        with self.lock:
            if not self.describe(folder)["can_resume"]:
                raise NotPossible("only a stopped or failed run with a checkpoint can go on")
            _, problems = check(yaml.safe_load((folder / "config.yaml").read_text()), imports=False)
            if problems:  # it may name your own classes by their import path, which must not run from here
                raise NotPossible(f"not from here, but in a terminal: hrisim resume {folder}. {problems[0]}")
            status = self.status(folder)
            kept = {key: value for key, value in status.items() if key not in ("ended", "error")}
            write_status(folder, kept | {"state": "queued", "queued": time.time(), "earlier": status})
        self.start_next()

    def start_next(self):
        """Start the run that has waited longest, unless another one uses the GPU."""
        with self.lock:
            runs = self.list()
            waiting = [run for run in runs if run["state"] == "queued"]
            if not waiting or any(run["state"] in ACTIVE for run in runs):
                return
            folder = self.folder / waiting[-1]["id"]
            own = [part for name in self.allow for part in ("--allow", name)]
            task = ["resume", folder] if (folder / CHECKPOINT).exists() else ["run", folder / "config.yaml", "--folder", folder]
            if (processes := read_json(folder / "status.json").get("processes", 1)) > 1:
                task += ["--processes", str(processes)]
            with open(folder / "log.txt", "ab") as log:  # a file, so that the run can go on without this server
                program = subprocess.Popen(
                    [*self.command, *task, *own], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    start_new_session=True,  # otherwise Ctrl+C in the server's terminal would reach it too
                )  # fmt: skip
            # The program needs seconds to load before it writes its own status, so this one is never the later of the two.
            status = read_json(folder / "status.json") | {"state": "starting", "started": time.time(), "pid": program.pid, "process_start": process_start(program.pid)}
            write_status(folder, status)

    def stop(self, folder):
        """Stop a run, or take it out of the queue. Returns what happened, for people. Raises NotPossible."""
        with self.lock:
            status = self.status(folder)
            if status.get("state") == "queued" and "earlier" in status:  # it ran before, so everything in it stays
                write_status(folder, status["earlier"])
                return "taken out of the queue"
            if status.get("state") == "queued":
                shutil.rmtree(folder)  # it never ran, so there is nothing in it but the config
                return "taken out of the queue"
            if status.get("state") == "starting":  # it does not listen yet, and has nothing to lose
                with contextlib.suppress(ProcessLookupError):
                    os.kill(status["pid"], signal.SIGTERM)
                until = time.monotonic() + 10
                while alive(status) and time.monotonic() < until:
                    time.sleep(0.02)
                write_status(folder, status | {"state": "stopped", "ended": time.time()})
                return "stopped before it began"
        if status.get("state") != "running":
            raise NotPossible("this run is over")
        return ask(status["live_port"], "answer", {"stop": True})["message"]

    def grid(self, folder):
        """The newest grid of a run. For a run that is over, it comes from episodes.csv."""
        status = self.status(folder)
        if status.get("state") == "running":
            return ask(status["live_port"], "grid")
        if not (folder / "episodes.csv").exists():
            raise NotPossible("this run has no episodes")
        envs = self.detail(folder)["num_envs"] or 0
        with open(folder / "episodes.csv") as file:
            rows = [(int(row["environment"]), RESULTS.index(row["result"]), int(row["violated"])) for row in csv.DictReader(file)]
        envs = max([envs, *(env + 1 for env, _, _ in rows)])
        last, violated, episodes = [-1] * envs, [0] * envs, [0] * envs
        for env, result, hit in rows:  # in the order of the episodes
            last[env], violated[env] = result, hit
            episodes[env] += 1
        return {"type": "grid", "now": [ALL_DONE] * envs, "last": last, "violated": violated, "episodes": episodes}
