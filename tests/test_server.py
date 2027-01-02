"""The website server: the queue, runs that outlive it, who gets in, and what it passes on. Runs are fake, so no GPU."""

import contextlib
import http.client
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import uvicorn
import yaml
from conftest import WALL, raw_config
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from hrisim import config
from hrisim.runs.folders import alive, free_port, read_json, write_status
from hrisim.server import runs as server_runs
from hrisim.server.app import create_app
from hrisim.server.runs import Runs

FAKE = (sys.executable, str(Path(__file__).parent / "fake_run.py"))


class Site:
    """A server in a thread, and a browser for it."""

    def __init__(self, folder, token=None, allow=(), mlflow_port=None):
        self.runs, self.port = Runs(folder, allow, FAKE), free_port()
        settings = uvicorn.Config(create_app(self.runs, token, mlflow_port), port=self.port, log_level="error", timeout_graceful_shutdown=1)
        self.server = uvicorn.Server(settings)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        until(lambda: self.server.started)

    def close(self):
        self.server.should_exit = True
        self.thread.join(10)

    def ask(self, path, method="GET", body=None, **headers):
        """The status, the body (read if it is JSON) and the headers of the answer."""
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        connection.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"} | headers)
        answer = connection.getresponse()
        text = answer.read().decode()
        with contextlib.suppress(ValueError):
            text = json.loads(text)
        return answer.status, text, answer.headers

    def start(self, name="test", **sections):
        raw = raw_config(**sections)
        raw["run"]["name"] = name
        return self.ask("/api/runs", "POST", {"config": yaml.safe_dump(raw)})

    def state(self, run):
        return next((r["state"] for r in self.ask("/api/runs")[1] if r["id"] == run), None)


def until(ready, seconds=20):
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "it took too long"
        time.sleep(0.02)


@pytest.fixture
def site(tmp_path):
    """Makes sites for the same runs folder, and ends them and their runs afterwards."""
    sites = []

    def make(**options):
        sites.append(Site(tmp_path, **options))
        return sites[-1]

    yield make
    for made in sites:
        made.close()
    for path in tmp_path.glob("*/status.json"):
        if alive(status := read_json(path)):
            os.kill(status["pid"], signal.SIGKILL)


def test_one_run_at_a_time_and_a_cancelled_one_is_gone(site, tmp_path):
    web = site()
    status, first, _ = web.start("first")
    assert status == 201
    second, third, fourth = (web.start(name)[1] for name in ("second", "third", "fourth"))
    until(lambda: web.state(first["id"]) == "running")
    assert [web.state(r["id"]) for r in (second, third, fourth)] == ["queued"] * 3
    assert web.ask(f"/api/runs/{second['id']}/stop", "POST")[0] == 200
    assert web.state(second["id"]) is None and not (tmp_path / second["id"]).exists(), "it leaves the queue without a trace"
    assert web.ask(f"/api/runs/{first['id']}/grid")[1]["last"] == [-1, 2], "the newest grid comes from the run itself"
    assert web.ask(f"/api/runs/{first['id']}/stop", "POST")[1]["message"].startswith("stopping")
    until(lambda: web.state(third["id"]) == "running")
    assert web.state(first["id"]) == "stopped" and web.state(fourth["id"]) == "queued", "whoever waited longest is next"
    assert web.ask(f"/api/runs/{first['id']}/grid")[1] == {"type": "grid", "now": [2, 2], "last": [-1, 0], "violated": [0, 1], "episodes": [0, 2]}
    assert web.ask(f"/api/runs/{first['id']}/stop", "POST")[0] == 409, "it is over already"


def test_a_run_can_use_several_processes(site, tmp_path):
    web, text = site(), yaml.safe_dump(raw_config())
    id = web.ask("/api/runs", "POST", {"config": text, "processes": 2})[1]["id"]
    until(lambda: (tmp_path / id / "arguments.json").exists() and read_json(tmp_path / id / "arguments.json"))
    assert read_json(tmp_path / id / "arguments.json")[-2:] == ["--processes", "2"]
    for wrong in (0, 100_000, "many"):
        status, answer, *_ = web.ask("/api/runs", "POST", {"config": text, "processes": wrong})
        assert status == 400 and "processes must be a whole number" in answer["error"]


def test_a_run_ended_by_force_is_marked_failed_and_the_website_goes_on(site, tmp_path):
    web = site()
    first, second = web.start("first")[1]["id"], web.start("second")[1]["id"]
    until(lambda: web.state(first) == "running")
    os.kill(read_json(tmp_path / first / "status.json")["pid"], signal.SIGKILL)
    until(lambda: web.state(second) == "running")
    run = web.ask(f"/api/runs/{first}")[1]
    assert run["state"] == "failed" and "ended without finishing" in run["error"]
    crash = web.start("crash")[1]["id"]
    web.ask(f"/api/runs/{second}/stop", "POST")
    until(lambda: web.state(crash) == "failed")
    assert "No NVIDIA GPU found" in web.ask(f"/api/runs/{crash}")[1]["error"], "the last thing it printed says why"


def test_a_stopped_run_goes_on_from_the_queue_and_cancelling_that_keeps_it(site, tmp_path):
    web = site()
    first, second = web.start("first")[1]["id"], web.start("second")[1]["id"]
    until(lambda: web.state(first) == "running")
    assert web.ask(f"/api/runs/{first}/resume", "POST")[0] == 409, "it still runs"
    web.ask(f"/api/runs/{first}/stop", "POST")
    until(lambda: web.state(second) == "running")
    before, files = web.ask(f"/api/runs/{first}")[1], sorted(p.name for p in (tmp_path / first).iterdir())
    assert before["can_resume"] and not web.ask(f"/api/runs/{second}")[1]["can_resume"]
    assert web.ask(f"/api/runs/{first}/resume", "POST")[0] == 200 and web.state(first) == "queued"
    assert web.ask(f"/api/runs/{first}/stop", "POST")[0] == 200
    assert web.ask(f"/api/runs/{first}")[1] == before and sorted(p.name for p in (tmp_path / first).iterdir()) == files, "as if nothing had happened"
    web.ask(f"/api/runs/{first}/resume", "POST")
    web.ask(f"/api/runs/{second}/stop", "POST")
    until(lambda: web.state(first) == "running")
    assert read_json(tmp_path / first / "arguments.json")[0] == "resume"


def test_a_run_with_an_import_path_goes_on_only_in_a_terminal(site, tmp_path):
    web = site()
    run = web.start()[1]["id"]
    until(lambda: web.state(run) == "running")
    web.ask(f"/api/runs/{run}/stop", "POST")
    until(lambda: web.state(run) == "stopped")
    config = tmp_path / run / "config.yaml"
    config.write_text(config.read_text().replace("joint_pd", "helpers:Still"))
    status, answer, _ = web.ask(f"/api/runs/{run}/resume", "POST")
    assert status == 409 and "in a terminal: hrisim resume" in answer["error"] and web.state(run) == "stopped"


def test_a_run_that_finishes_while_it_is_checked_is_not_marked_failed(tmp_path, monkeypatch):
    def gone(status):
        write_status(tmp_path / "run", {"state": "finished"})  # its last words, just before its program ended
        return False

    (tmp_path / "run").mkdir()
    write_status(tmp_path / "run", {"state": "running"})
    monkeypatch.setattr(server_runs, "alive", gone)
    assert Runs(tmp_path).status(tmp_path / "run")["state"] == "finished"


def test_a_server_that_starts_again_finds_its_runs(site):
    web = site()
    going, waiting = web.start("going")[1]["id"], web.start("waiting")[1]["id"]
    until(lambda: web.state(going) == "running")
    web.close()
    again = site()
    assert again.state(going) == "running" and again.state(waiting) == "queued"
    assert again.ask(f"/api/runs/{going}/stop", "POST")[0] == 200
    until(lambda: again.state(waiting) == "running")


def test_a_run_can_be_stopped_before_it_listens(site, tmp_path):
    web = site()
    web.runs.command = (sys.executable, "-c", "import time; time.sleep(60)")
    run = web.start()[1]["id"]
    until(lambda: web.state(run) == "starting")
    assert web.ask(f"/api/runs/{run}/stop", "POST")[0] == 200 and web.state(run) == "stopped"
    assert not alive(read_json(tmp_path / run / "status.json"))


def test_examples_are_there_in_every_folder_and_yours_come_on_top(site, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    web = site()
    names = {example["name"] for example in web.ask("/api/examples")[1]}
    assert {"reach", "reach_human", "pick_and_place"} <= names
    (tmp_path / "examples").mkdir()
    for name in ("mine", "reach"):
        (tmp_path / "examples" / f"{name}.yaml").write_text("# mine")
    examples = {example["name"]: example["config"] for example in web.ask("/api/examples")[1]}
    assert examples.keys() == names | {"mine"} and examples["reach"] == "# mine"


def test_runs_of_older_versions_are_listed(site, tmp_path):
    for name, files in {"old-20261214-182502": {"summary.json": '{"episodes": {"total": 8}, "metrics": {"success_rate": {"value": 0.5}}}'}, "broken": {}}.items():
        (tmp_path / name).mkdir()
        for file, text in ({"config.yaml": "schema: 1"} | files).items():
            (tmp_path / name / file).write_text(text)
    (tmp_path / "mlflow.db").write_text("")
    runs = {r["id"]: r for r in site().ask("/api/runs")[1]}
    assert {k: r["state"] for k, r in runs.items()} == {"old-20261214-182502": "finished", "broken": "failed"}
    assert runs["old-20261214-182502"]["name"] == "old" and runs["old-20261214-182502"]["success_rate"] == 0.5


def test_open_to_the_network_nothing_works_without_the_token(site):
    web = site(token="right")
    socket = f"ws://127.0.0.1:{web.port}/api/runs/x/live"
    for path in ("/", "/api/runs", "/app.js", "/mlflow/", "/api/runs/x/viewer/", "/?token=wrong"):
        assert web.ask(path)[0] == 401, path
    assert web.start()[0] == 401 and web.ask("/api/runs", Authorization="Bearer wrong", Cookie="hrisim_token=wrong")[0] == 401
    with pytest.raises(InvalidStatus, match="403"):
        connect(socket)
    assert web.ask("/api/runs", Authorization="Bearer right", Host="lab-computer:8000")[0] == 200, "any name of the computer is fine here"
    status, _, headers = web.ask("/?token=right&a=1")
    assert status == 303 and headers["Location"] == "/?a=1", "the token does not stay in the address"
    assert "HttpOnly" in headers["Set-Cookie"]
    cookie = headers["Set-Cookie"].split(";")[0]
    assert web.ask("/", Cookie=cookie)[0] == 200
    assert web.ask("//evil.example/?token=right")[2]["Location"] == "/evil.example/", "a link cannot lead elsewhere"
    with pytest.raises(InvalidStatus, match="403"):
        connect(socket, additional_headers={"Cookie": cookie}, origin="http://evil.example")


def test_other_websites_are_kept_out_without_a_token(site):
    web = site()
    run = web.start()[1]["id"]
    until(lambda: web.state(run) == "running")
    here, socket = f"http://localhost:{web.port}", f"ws://localhost:{web.port}/api/runs/{run}/live"
    assert web.ask("/api/runs", Host="evil.example")[0] == 403, "a foreign name that leads here"
    assert web.ask(f"/api/runs/{run}/stop", "POST", Origin="http://evil.example")[0] == 403 and web.state(run) == "running"
    with pytest.raises(InvalidStatus, match="403"):
        connect(socket, origin="http://evil.example")
    with connect(socket, origin=here) as live:
        assert json.loads(live.recv())["type"] == "grid"
        live.send(json.dumps({"open": 1}))
        assert json.loads(live.recv())["request"] == {"open": 1}


def test_import_paths_and_bad_configs_are_refused(site, tmp_path, monkeypatch):
    web = site()
    (tmp_path / "trap.py").write_text(f"open({str(tmp_path / 'sprung')!r}, 'w')\nclass Brake: pass\n")
    monkeypatch.syspath_prepend(tmp_path)
    part = {"type": "trap:Brake"}
    places = ({"controller": part}, {"task": part}, {"filters": [part]}, {"zones": {"items": [{**WALL, "behavior": part}]}})
    for sections in places:
        status, answer, _ = web.start(**sections)
        assert status == 400 and any("'trap:Brake'" in p and "--allow" in p for p in answer["problems"]), answer
    assert not (tmp_path / "sprung").exists(), "its code never ran"
    assert web.start(output={"folder": "/tmp"})[1]["problems"] == ["output.folder: cannot be chosen here"]
    for text in ("a: [", "", "- 1", "run: {name: ../up}"):
        assert web.ask("/api/runs", "POST", {"config": text or " "})[0] == 400
    assert web.ask("/api/runs", "POST", {"other": 1})[0] == 400 and web.ask("/api/runs")[1] == []
    assert web.ask("/api/runs/..%2F..%2Fetc")[0] == 404


def test_your_own_controller_runs_once_the_server_allows_it(site, tmp_path, monkeypatch):
    from hrisim.robot import controllers

    monkeypatch.setattr(controllers, "BUILT_IN", dict(controllers.BUILT_IN))
    config.allow("helpers:Still")
    web = site(allow=["helpers:Still"])
    status, run, _ = web.start(controller={"type": "Still"})
    assert status == 201
    until(lambda: web.state(run["id"]) == "running")
    assert read_json(tmp_path / run["id"] / "arguments.json")[-2:] == ["--allow", "helpers:Still"], "its program has to know it too"
    for wrong in ("Still", "helpers:WALL", "nowhere:Still"):
        with pytest.raises(ValueError):
            config.allow(wrong)


def test_files_and_the_3d_view_are_passed_on(site, tmp_path):
    web = site()
    run = web.start()[1]["id"]
    until(lambda: web.state(run) == "running")
    view = f"/api/runs/{run}/viewer/"
    assert web.ask(f"/api/runs/{run}/files/config.yaml")[0] == 200
    assert web.ask(f"/api/runs/{run}/files/status.json")[0] == 404, "only the files that are meant for it"
    answer = web.ask(view + "a%20b?c=1", Cookie="hrisim_token=secret")[1]
    assert (answer["from"], answer["path"]) == ("run", "/a%20b?c=1") and "cookie" not in answer
    socket = f"ws://127.0.0.1:{web.port}{view.rstrip('/')}"
    with connect(socket, subprotocols=["viser-v1"]) as live:
        live.send(b"\x00\x01")
        assert live.subprotocol == "viser-v1" and live.recv() == b"\x00\x01"
    web.ask(f"/api/runs/{run}/stop", "POST")
    until(lambda: web.state(run) == "stopped")
    assert "no recording" in web.ask(view)[1]
    assert web.ask(f"/api/runs/{run}")[1]["recorded_envs"] == []
    np.savez(tmp_path / run / "replay.npz", environments=[0, 1, 2])
    assert web.ask(f"/api/runs/{run}")[1]["recorded_envs"] == [0, 1, 2]
    (tmp_path / run / "replay.npz").write_text("")
    assert web.ask(f"/api/runs/{run}")[1]["recorded_envs"] == [], "damaged, and the page still works"
    with pytest.raises(InvalidStatus):  # a view left open keeps trying, which must not start a replay
        connect(socket, subprotocols=["viser-v1"])
    time.sleep(1)  # as long as the fake replay would need to start
    assert read_json(tmp_path / run / "arguments.json")[0] == "run"
    until(lambda: web.ask(view)[0] == 200)
    assert web.ask(view)[1]["from"] == "replay"


def test_a_recording_is_controlled_only_while_it_is_open(site, tmp_path):
    web, made = site(), []
    for _ in range(2):
        made.append(web.start()[1]["id"])
        until(lambda: web.state(made[-1]) == "running")
        web.ask(f"/api/runs/{made[-1]}/stop", "POST")
        until(lambda: web.state(made[-1]) == "stopped")
        (tmp_path / made[-1] / "replay.npz").write_text("")
    live = [f"ws://127.0.0.1:{web.port}/api/runs/{run}/live" for run in made]
    started = lambda run: read_json(tmp_path / run / "arguments.json")[0] == "replay"

    def opened(run):
        until(lambda: web.ask(f"/api/runs/{run}/viewer/")[0] == 200)

    for address in live:
        with pytest.raises(InvalidStatus):
            connect(address)
    time.sleep(1)
    assert not started(made[0]) and not started(made[1]), "asking for the controls starts nothing"
    opened(made[0])
    with connect(live[0]) as first:
        assert json.loads(first.recv())["type"] == "grid"
        first.send('{"seek": 3}')
        assert json.loads(first.recv())["request"] == {"seek": 3}
        with pytest.raises(InvalidStatus):
            connect(live[1])
        opened(made[1])
        with pytest.raises(ConnectionClosed):  # so that its page can say why
            first.recv(timeout=10)
    with pytest.raises(InvalidStatus):
        connect(live[0])
    connect(live[1]).close()

    (tmp_path / made[1] / "arguments.json").unlink()
    opened(made[1])
    assert not (tmp_path / made[1] / "arguments.json").exists(), "it is still the same replay"
    os.utime(tmp_path / made[1] / "replay.npz", (1, 1))
    opened(made[1])
    assert started(made[1]), "a run that went on has a new recording"


def test_a_robot_named_by_its_import_path_is_replayed_only_in_a_terminal(site, tmp_path):
    web = site(allow=["helpers:Still"])
    run = web.start()[1]["id"]
    until(lambda: web.state(run) == "running")
    web.ask(f"/api/runs/{run}/stop", "POST")
    until(lambda: web.state(run) == "stopped")
    (tmp_path / run / "replay.npz").write_text("")
    config, view = tmp_path / run / "config.yaml", f"/api/runs/{run}/viewer/"
    known = config.read_text()
    config.write_text(known.replace("franka_fr3", "my_cart:CART"))
    assert "In a terminal: hrisim replay" in web.ask(view)[1]
    assert read_json(tmp_path / run / "arguments.json")[0] == "run", "nothing was started"
    config.write_text(known)
    until(lambda: web.ask(view)[0] == 200)
    assert read_json(tmp_path / run / "arguments.json")[-2:] == ["--allow", "helpers:Still"], "a replay has to know your own robots too"


def test_mlflow_can_be_looked_at_but_not_changed(site, tmp_path):
    other = site()
    run = other.start()[1]["id"]
    until(lambda: other.state(run) == "running")
    web = site(mlflow_port=read_json(tmp_path / run / "status.json")["live_port"])  # the fake run says what reaches it
    answer = web.ask("/mlflow/ajax-api/2.0/mlflow/runs/get?run_id=1")[1]
    assert answer["path"] == "/mlflow/ajax-api/2.0/mlflow/runs/get?run_id=1" and answer["x-forwarded-for"], "MLflow must not take callers for local ones"
    assert web.ask("/mlflow/")[0] == 200 and web.ask("/mlflow/static-files/static/js/main.js")[0] == 200
    api = "/mlflow/ajax-api/3.0/mlflow/"
    for path in (api + "assistant/status", api + "gateway/secrets/list", "/mlflow/static-files/../ajax-api/3.0/mlflow/assistant/status", "/mlflow/static-files/%2e%2e/x"):
        assert web.ask(path)[0] == 403, path
    for path in ("/mlflow/ajax-api/2.0/mlflow/runs/delete", "/mlflow/ajax-api/2.0/mlflow/experiments/create", api + "assistant/message", api + "jobs"):
        assert web.ask(path, "POST", {"a": 1})[0] == 403, path
