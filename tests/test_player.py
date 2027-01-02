"""Moving through a recording: every frame can be reached, time passes as it should, and requests are checked."""

import csv
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import WALL, make_config
from websockets.sync.client import connect

from hrisim.runs import runner, viewer
from hrisim.runs.folders import free_port
from hrisim.runs.viewer import SPEEDS, Player
from hrisim.simulator.loop import Simulation

# Time and episode. The first episode waits for a fair start for two frames, and the second has longer frames.
ROWS = np.array([[0, 0], [0, 0], [0, 0], [0.05, 0], [0.1, 0], [0, 1], [0.08, 1], [0.16, 1]], dtype=np.float32)


class Recording:
    rows, episodes = ROWS, ROWS[:, 1].astype(int)

    def __len__(self):
        return len(self.rows)


def test_time_passes_as_in_the_recording():
    player = Player(lambda env: Recording(), [0], None)
    seen = []
    for passed in [0.005] + 226 * [0.01]:
        player.advance(passed)
        seen.append(player.frame)
    # A frame is shown until the next one begins, and the last one of an episode for a second. Then it starts again.
    assert seen == 5 * [2] + 5 * [3] + 100 * [4] + 8 * [5] + 8 * [6] + 100 * [7] + [2]
    player.handle({"play": False})
    assert player.advance(1) is None and player.frame == 2, "a pause stands still"


@pytest.mark.parametrize("speed", SPEEDS)
def test_speed(speed):
    player = Player(lambda env: Recording(), [0], None)
    player.handle({"speed": speed})
    player.advance(1.15 / speed)
    assert player.frame == 5 and player.clock == pytest.approx(1.15), "1.15 s of the recording are in the second episode"


def test_every_frame_can_be_reached_also_those_with_the_same_time():
    player = Player(lambda env: Recording(), [0], None)
    player.handle({"play": False})
    for frame in (7, 0, 1, 5, 2):
        assert player.handle({"seek": frame}) is None and player.frame == player.sought == frame


@pytest.mark.parametrize("request_", [
    {"seek": -1}, {"seek": 8}, {"seek": 1.0}, {"seek": True}, {"seek": "1"}, {"seek": None}, {"seek": float("nan")}, {"play": 1}, {"play": None},
    {"speed": 3}, {"speed": 0}, {"speed": True}, {"speed": float("inf")}, {"speed": [1]}, {"stop": True}, {},
])  # fmt: skip
def test_what_makes_no_sense_is_refused(request_):
    player = Player(lambda env: Recording(), [0], None)
    assert isinstance(player.handle(request_), str) and (player.frame, player.playing, player.speed) == (0, True, 1)


def until(connection, kind, when=lambda message: True):
    end = time.monotonic() + 20
    while time.monotonic() < end:
        message = json.loads(connection.recv(timeout=20))
        if message["type"] == kind and when(message):
            return message
    raise AssertionError("it took too long")


def test_a_recording_is_controlled_through_its_connection(tmp_path, device):
    run = {"num_envs": 3, "episodes_per_env": 3, "episode_length_s": 1}
    folder, _ = runner.run(make_config(run=run, zones={"items": [WALL]}, output={"folder": str(tmp_path)}), device=device)
    with open(folder / "episodes.csv") as file:
        table = list(csv.DictReader(file))
    ended = {int(row["episode"]): row["result"] for row in table if row["environment"] == "2"}
    with open(folder / "episodes.csv", "w", newline="") as file:  # as after a run that was stopped in the last episode
        writer = csv.DictWriter(file, table[0])
        writer.writeheader()
        writer.writerows(row for row in table if row["episode"] != "2")
    rows = np.load(folder / "replay.npz")["frames_2"]
    port = free_port()
    shown = viewer.replay(folder, live_port=port, env=2)
    try:
        with connect(f"ws://127.0.0.1:{port}") as one, connect(f"ws://127.0.0.1:{port}") as two:
            recording = until(one, "recording")
            assert recording["frames"] == len(rows) and [e["result"] for e in recording["episodes"]] == [ended[0], ended[1], None]
            assert sum(e["frames"] for e in recording["episodes"]) == len(rows) and recording["episodes"][1]["first"] == np.argmax(viewer.Recording(folder, 2).episodes == 1)
            one.send('{"play": false}')
            for frame in (recording["episodes"][2]["first"] + 3, 1, len(rows) - 1):  # also in another episode
                for passing in range(5):  # as while dragging
                    one.send(json.dumps({"seek": passing}))
                one.send(json.dumps({"seek": frame}))
                seen = [until(c, "player", lambda m: m["sought"] == frame and not m["playing"]) for c in (one, two)]
                assert seen[0] == seen[1] and seen[0]["frame"] == frame and seen[0]["time_s"] == pytest.approx(rows[frame, 0], abs=1e-3)
                assert np.array_equal(shown.viewer.frame["body_q"].flatten(), rows[frame, 2 : 2 + shown.viewer.frame["body_q"].size])
            before = shown.viewer.frame
            time.sleep(0.3)
            assert shown.viewer.frame is before, "nothing is drawn again while it is paused"
            one.send('{"speed": 3}')
            assert "0.25, 0.5, 1, 2, 4" in until(one, "answer")["message"]
            one.send('{"speed": NaN}')
            assert "JSON" in until(one, "answer", lambda m: "request" not in m)["message"]
            one.send('{"open": 1}')
            one.send('{"seek": 7}')
            assert until(two, "recording", lambda m: m["env"] == 1)["frames"] == len(other := np.load(folder / "replay.npz")["frames_1"])
            until(two, "player", lambda m: m["env"] == 1 and m["sought"] == 7)
            size = shown.viewer.frame["body_q"].size
            assert np.array_equal(shown.viewer.frame["body_q"].flatten(), other[7, 2 : 2 + size]) and not np.array_equal(other[7, 2 : 2 + size], rows[7, 2 : 2 + size])
            one.send('{"play": true}')
            until(two, "player", lambda m: m["playing"] and m["frame"] != 7)
    finally:
        shown.viewer.close()


def test_an_empty_recording_says_so():
    sent = {}
    nothing = type("Nothing", (Recording,), {"rows": ROWS[:0], "episodes": ROWS[:0, 1].astype(int)})()
    player = Player(lambda env: Recording() if env == 7 else nothing, [3, 7], None, SimpleNamespace(requests=None, send=sent.__setitem__))
    assert sent["recording"]["env"] == 3 and sent["recording"]["frames"] == 0 and sent["recording"]["episodes"] == []
    player.advance(1)
    assert "there are 0" in player.handle({"seek": 0})
    assert player.handle({"open": 7}) is None and sent["recording"]["env"] == 7 and sent["recording"]["frames"] == len(ROWS), "others may have something"


def test_another_environment_begins_at_its_start():
    sent, loaded = {}, []
    player = Player(lambda env: loaded.append(env) or Recording(), [0, 1, 2], None, SimpleNamespace(requests=None, send=sent.__setitem__), {(1, 0): "success"}, env=2)
    player.handle({"play": False})
    player.handle({"speed": 2})
    player.handle({"seek": 6})
    assert player.handle({"open": 2}) is None and player.frame == 6, "the one that is open already goes on"
    assert player.handle({"open": 1}) is None and (player.env, player.frame, player.sought, player.playing, player.speed) == (1, 0, None, False, 2)
    assert [e["result"] for e in sent["recording"]["episodes"]] == ["success", None] and loaded == [2, 1]
    for wrong in (3, -1, "1", 1.0, True, None):
        assert "was recorded" in player.handle({"open": wrong}) and player.env == 1


def test_how_many_environments_are_recorded(device):
    sim = Simulation(make_config(run={"num_envs": 40}), device)
    recorded = lambda count: viewer.Recorder(sim, count).envs
    assert recorded(sim.config.output.record_envs) == list(range(32)), "unless the config says otherwise"
    assert recorded(3) == [0, 1, 2] and recorded(999) == list(range(40))
