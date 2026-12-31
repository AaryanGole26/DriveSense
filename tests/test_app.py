import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from drivesense import places, server
from drivesense.perception import geometry as g
from drivesense.perception.preprocess import eye_input
from drivesense.store import Store


@pytest.fixture
def client(tmp_path):
    with TestClient(server.create_app(store=Store(tmp_path / "t.db")), base_url="http://localhost") as c:
        yield c


def test_page_and_scenes(client):
    assert "DriveSense" in client.get("/").text
    assert len(client.get("/api/scenes").json()) == 11


def test_other_hosts_and_origins_are_refused(client):
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "http://evil.example", "host": "localhost"}) as ws:
            ws.receive_text()


def test_scene_streams_and_keeps_its_cues(client):
    with client.websocket_connect("/ws", headers={"origin": "http://localhost", "host": "localhost"}) as ws:
        ws.send_text(json.dumps({"cmd": "start", "source": "lanes"}))
        for _ in range(5):
            m = json.loads(ws.receive_text())
            assert m["type"] == "state" and m["state"] == "attentive"
        ws.send_text(json.dumps({"cmd": "stop"}))


def test_numpy_numbers_do_not_stop_the_stream():
    # This is what broke the camera page on NumPy 2.6.
    assert json.loads(server.to_json({"gx": np.float32(0.5), "ok": np.bool_(True), "n": np.int64(3)})) == {"gx": 0.5, "ok": True, "n": 3}
    p = np.random.default_rng(0).random((478, 3)).astype(np.float32)
    values = [*g.iris_offset(p), *g.head_pose(p), g.mouth_ratio(p), g.eye_ratio(p, g.LEFT_EYE)]
    assert all(type(v) is float for v in values)


def test_eye_model_runs_without_litert(monkeypatch):
    # A Python that has TensorFlow but not ai-edge-litert, as on a real laptop.
    pytest.importorskip("tensorflow")
    import sys
    from drivesense.perception.classifiers import TFLiteClassifier
    monkeypatch.setitem(sys.modules, "ai_edge_litert", None)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", None)
    clf = TFLiteClassifier(server.ROOT / "models" / "eye_state_int8.tflite")
    assert 0 <= clf(np.zeros((32, 32), np.uint8)) <= 1


def test_a_taken_port_is_skipped():
    import socket
    from drivesense.__main__ import free_port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); s.listen()
        taken = s.getsockname()[1]
        assert free_port(taken) > taken


def test_songs_cannot_escape_the_folder(client, tmp_path, monkeypatch):
    (tmp_path / "songs").mkdir(); (tmp_path / "songs" / "a.mp3").write_bytes(b"x"); (tmp_path / "secret.mp3").write_bytes(b"no")
    monkeypatch.setattr(server, "SONGS", tmp_path / "songs")
    assert client.get("/api/songs").json() == ["a.mp3"]
    assert client.get("/songs/a.mp3").status_code == 200
    assert client.get("/songs/..%2Fsecret.mp3").status_code == 404


def test_rest_stops_rank_and_validate(client, monkeypatch):
    found = {"elements": [
        {"lat": 19.10, "lon": 72.90, "tags": {"amenity": "cafe", "name": "Near cafe"}},
        {"center": {"lat": 19.12, "lon": 72.90}, "tags": {"highway": "rest_area", "name": "Rest"}},
        {"lat": 19.1, "lon": 72.9, "tags": {"amenity": "bank"}}, {"tags": {"amenity": "fuel"}}]}
    places._cache.clear()
    out = places.rest_stops(19.08, 72.90, fetch=lambda q: found)
    assert [p["name"] for p in out] == ["Rest", "Near cafe"] and out[0]["km"] == pytest.approx(4.4, abs=0.1)
    assert client.post("/api/rest-stops", json={"lat": 999, "lon": 0}).status_code == 422
    assert client.post("/api/rest-stops", json={}).status_code == 422


def test_store_round_trip(tmp_path):
    s = Store(tmp_path / "x.db")
    i = s.save_trip("camera", 60, {"peak": 12}, [dict(t=1, kind="away", level=1, title="a", reason="b")])
    assert s.trips()[0]["peak"] == 12 and s.events(i)[0]["reason"] == "b"
    s.put("styles", {"voice": [3, 1]}); assert s.get("styles") == {"voice": [3, 1]}


def _face(yaw=0.0, pitch=0.0):
    """A flat synthetic head, turned by known angles."""
    p = np.zeros((478, 3), np.float32)
    p[g.CHEEK_R], p[g.CHEEK_L], p[g.FOREHEAD], p[g.CHIN] = (-70, 0, 0), (70, 0, 0), (0, -90, 0), (0, 90, 0)
    y, x = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    return p @ rx.T @ ry.T


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (30, 0), (-40, 0), (0, 20), (0, -25)])
def test_head_pose_recovers_known_angles(yaw, pitch):
    a, b, _ = g.head_pose(_face(yaw, pitch))
    assert abs(a) == pytest.approx(abs(yaw), abs=1) and abs(b) == pytest.approx(abs(pitch), abs=1)


def test_head_pose_signs():
    # Nose (towards the camera) swinging to image-left is the driver's own right.
    right = _face(); right[g.CHEEK_L][2] -= 60; right[g.CHEEK_R][2] += 60
    assert g.head_pose(right)[0] > 10
    down = _face(); down[g.FOREHEAD][2] -= 50; down[g.CHIN][2] += 50   # forehead nearer the camera
    assert g.head_pose(down)[1] < -10


def test_eye_input_ignores_brightness_but_not_noise():
    ramp = np.tile(np.linspace(0, 100, 64, dtype=np.uint8), (64, 1))
    assert np.abs(eye_input(ramp).astype(int) - eye_input(ramp + 90).astype(int)).max() <= 2
    dark = np.random.default_rng(0).integers(5, 9, (64, 64), dtype=np.uint8)
    assert eye_input(dark).max() < 80


def test_website_runs_the_same_engine():
    from drivesense.export_demo import OUT, engine_bundle
    shipped = (OUT.parent / "live" / "engine.json").read_text(encoding="utf-8")
    assert json.loads(shipped) == json.loads(engine_bundle()), "run python -m drivesense.export_demo"


def test_browser_bridge_speaks_json():
    from drivesense.browser import Live, stops
    live = Live("en")
    for i in range(1, 1000):
        shut = 700 < i < 730
        s = json.loads(live.step(json.dumps(dict(t=i / 20, ear=0.1 if shut else 0.29, p_open=0.0 if shut else 0.98, speed=60, hour=12))))
    assert any(e["kind"] == "microsleep" for e in s["log"])
    assert json.loads(live.end())["summary"]["sleeps"] == 1
    places._cache.clear()
    assert json.loads(stops(1.0, 2.0, '{"elements": []}')) == []
