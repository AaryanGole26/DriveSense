"""Local web app: one session at a time, on this machine only.

The camera feed never leaves the process unless the preview is switched on, and then
only to a browser on an allowed host. Host and origin are both checked, because a web
page you happen to visit must not be able to open this socket and watch you.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import places
from .engine import Engine
from .engine.styles import StyleMemory
from .simulate import BY_KEY, HZ, SCENES, run
from .store import Store, TripSummary

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "web"
SONGS = Path(os.environ.get("DRIVESENSE_SONGS", ROOT / "songs"))
HOSTS = ["localhost", "127.0.0.1", "[::1]", *filter(None, os.environ.get("DRIVESENSE_HOSTS", "").split(","))]
CUES = ("say", "sound", "seat")


def to_json(msg) -> str:
    """NumPy numbers become plain ones, so a stray float32 cannot stop the stream."""
    return json.dumps(msg, default=lambda o: o.item() if hasattr(o, "item") else str(o))


class Session(threading.Thread):
    """Runs a scene, the camera or a video file and hands snapshots to `send`."""

    def __init__(self, source: str, lang: str, send, store: Store, capture=0, speed=60.0):
        super().__init__(daemon=True)
        self.source, self.send, self.store, self.capture, self.speed = source, send, store, capture, speed
        self.lang = lang if lang in ("en", "hi") else "en"
        self.engine: Engine | None = None
        self.halt, self.paused = threading.Event(), False
        self.jpeg, self.want_video = None, False
        self._ack = False
        self._held = {}

    def ack(self):
        self._ack = True

    def _emit(self, snap, every, i):
        # Send at half rate, but never lose a spoken line that landed on a skipped frame.
        for k in CUES:
            if snap.get(k):
                self._held[k] = snap[k]
        if i % every == 0:
            self.send({"type": "state", **snap, **{k: self._held.get(k) for k in CUES}})
            self._held = {}

    def run(self):
        try:
            self._scene() if self.source in BY_KEY else self._live()
        except Exception as e:
            self.send({"type": "error", "message": str(e)})

    def _scene(self):
        scene, summary = BY_KEY[self.source], TripSummary()
        self.engine = Engine(lang=self.lang, styles=StyleMemory(seed=scene.seed))
        due, base = time.monotonic(), None
        for i, (snap, eng) in enumerate(run(scene, self.lang, self.engine)):
            if base is None:
                base = len(eng.events) - (1 if snap["level"] and eng.events else 0)   # hide the warm-up
                due = time.monotonic()
            if self._ack:
                self._ack = False
                eng.acknowledge()
            while self.paused and not self.halt.is_set():
                time.sleep(0.05)
                due = time.monotonic()
            if self.halt.is_set():
                return
            summary.add(snap, 1 / HZ)
            self._emit({**snap, "log": self._log(eng, base, scene.warmup)}, 2, i)
            due += 1 / HZ
            time.sleep(max(0, due - time.monotonic()))
        self.send({"type": "end", "summary": summary.result(eng.events[base:])})

    @staticmethod
    def _log(eng, base=0, shift=0.0):
        return [{**e, "t": round(e["t"] - shift, 1)} for e in eng.events[base:]][-30:]

    def _live(self):
        import cv2
        from .perception.pipeline import Perception
        self.send({"type": "note", "message": "Loading models. The first time also downloads them..."})
        see = Perception()
        for n in see.notes:
            self.send({"type": "note", "message": n})
        self.send({"type": "note", "message": "Opening the camera..."})
        cap = cv2.VideoCapture(self.capture)
        if not cap.isOpened():
            raise RuntimeError("No camera found. Close other apps that use it, or pass --camera 1.")
        file_fps = cap.get(cv2.CAP_PROP_FPS) if isinstance(self.capture, str) else 0
        if not file_fps:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # a stale frame is worse than a dropped one
        self.engine = eng = Engine(lang=self.lang, styles=StyleMemory(self.store.get("styles")))
        summary, t0, i, last, snap = TripSummary(), time.monotonic(), 0, 0.0, None
        misses = 0
        try:
            while not self.halt.is_set():
                ok, img = cap.read()
                if not ok:
                    misses += 1
                    if file_fps or misses > 60:
                        break
                    time.sleep(0.03)
                    continue
                misses = 0
                i += 1
                t = i / file_fps if file_fps else time.monotonic() - t0
                if self._ack:
                    self._ack = False
                    eng.acknowledge()
                now = datetime.now()
                snap = eng.step(see(img, t, self.speed, now.hour + now.minute / 60))
                summary.add(snap, t - last)
                last = t
                self._emit({**snap, "sketch": see.sketch, "fps": round(see.fps), "log": self._log(eng)}, 3, i)
                if self.want_video and i % 3 == 0:
                    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (480, 270)), [cv2.IMWRITE_JPEG_QUALITY, 70])
                    self.jpeg = buf.tobytes() if ok else None
                if file_fps:
                    time.sleep(max(0, t0 + t - time.monotonic()))
        finally:
            cap.release()
            see.close()
            self.jpeg = None
            result = summary.result(eng.events)
            if last > 30:
                self.store.save_trip("camera", last, result, eng.events)
                self.store.put("styles", eng.styles.counts)
        self.send({"type": "end", "summary": result})


def create_app(capture=0, store: Store | None = None) -> FastAPI:
    app = FastAPI(title="DriveSense", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS, www_redirect=False)
    app.state.session, app.state.store = None, store or Store()

    def stop():
        s = app.state.session
        if s:
            s.halt.set()
            s.join(timeout=3)
            app.state.session = None

    @app.get("/api/scenes")
    def scenes():
        return [dict(key=s.key, title=s.title, where=s.where, what=s.what, helps=s.helps, seconds=s.seconds, hour=s.hour) for s in SCENES]

    @app.get("/api/songs")
    def songs():
        if not SONGS.is_dir():
            return []
        return sorted(f.name for f in SONGS.iterdir() if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".m4a"))

    @app.get("/songs/{name}")
    def song(name: str):
        if name not in songs():      # exact match against the listing, so no path can escape the folder
            raise HTTPException(404)
        return FileResponse(SONGS / name)

    @app.get("/api/trips")
    def trips():
        return app.state.store.trips()

    @app.get("/api/trips/{trip}")
    def trip(trip: int):
        return app.state.store.events(trip)

    @app.post("/api/rest-stops")          # POST, so the location stays out of URLs and logs
    def rest(body: dict):
        try:
            lat, lon = float(body["lat"]), float(body["lon"])
        except (KeyError, TypeError, ValueError):
            raise HTTPException(422, "lat and lon are required")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise HTTPException(422, "lat or lon is out of range")
        try:
            return places.rest_stops(lat, lon)
        except Exception:
            raise HTTPException(502, "OpenStreetMap did not answer. Try again in a minute.")

    @app.get("/video")
    async def video():
        async def frames():
            while (s := app.state.session) and not s.halt.is_set() and s.want_video:
                if s.jpeg:
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + s.jpeg + b"\r\n"
                await asyncio.sleep(0.1)
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=f")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        origin = sock.headers.get("origin")
        if origin and urlparse(origin).netloc != sock.headers.get("host"):
            await sock.close(code=1008)
            return
        await sock.accept()
        loop, box = asyncio.get_running_loop(), asyncio.Queue()

        def send(msg):
            loop.call_soon_threadsafe(box.put_nowait, msg)

        async def pump():
            while True:
                await sock.send_text(to_json(await box.get()))

        def pump_ended(t):
            # If sending ever fails, close the socket: a dead page is better than a silent one.
            if not t.cancelled() and t.exception():
                print(f"DriveSense stopped sending: {t.exception()!r}")
                loop.create_task(sock.close(code=1011))

        task, mine = asyncio.create_task(pump()), None
        task.add_done_callback(pump_ended)
        try:
            while True:
                m = json.loads(await sock.receive_text())
                cmd, s = m.get("cmd"), app.state.session
                if cmd == "start":
                    source = m.get("source")
                    if source != "camera" and source not in BY_KEY:
                        send({"type": "error", "message": "Unknown source."})
                        continue
                    await asyncio.to_thread(stop)
                    while not box.empty():
                        box.get_nowait()
                    speed = min(200.0, max(0.0, float(m.get("speed", 60))))
                    mine = app.state.session = Session(source, m.get("lang", "en"), send, app.state.store, capture, speed)
                    mine.start()
                elif cmd == "stop":
                    await asyncio.to_thread(stop)
                elif s and cmd == "ack":
                    s.ack()
                elif s and cmd == "pause":
                    s.paused = bool(m.get("on"))
                elif s and cmd == "speed":
                    s.speed = min(200.0, max(0.0, float(m.get("value", 0))))
                elif s and cmd == "video":
                    s.want_video = bool(m.get("on"))
        except (WebSocketDisconnect, ValueError):
            pass
        finally:
            task.cancel()
            if mine is not None and mine is app.state.session:
                await asyncio.to_thread(stop)      # closing the page turns the camera off

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
