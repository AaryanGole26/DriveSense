"""python -m drivesense"""
import argparse
import importlib.util
import socket
import sys
import threading
import webbrowser
from pathlib import Path


NEEDS = {"cv2": "opencv-python", "numpy": "numpy", "mediapipe": "mediapipe", "ai_edge_litert": "ai-edge-litert",
         "fastapi": "fastapi", "uvicorn": "uvicorn[standard]"}


def missing_packages() -> list[str]:
    return [pip for module, pip in NEEDS.items() if importlib.util.find_spec(module) is None]


def check_python():
    """Say so now, in the terminal, rather than when the camera button is pressed."""
    lost = missing_packages()
    if not lost:
        return
    print(f"This Python is missing: {', '.join(lost)}\n  {sys.executable}")
    root = Path(__file__).resolve().parents[1]
    for venv in (root / "venv" / "Scripts" / "python.exe", root / "venv" / "bin" / "python"):
        if venv.exists() and Path(sys.prefix).resolve() != (root / "venv").resolve():
            print(f"You have a venv in this project. Start it with:\n  {venv} -m drivesense")
            break
    else:
        print(f"Install them with:\n  {sys.executable} -m pip install -r requirements.txt")
    if {"fastapi", "uvicorn[standard]"} & set(lost):
        raise SystemExit(1)
    print("Carrying on, but the camera may not start.")


def free_port(want: int) -> int:
    """The first port from `want` up that nothing answers on. Another app may already own 8000."""
    for port in range(want, want + 20):
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit(f"Ports {want} to {want + 19} are all in use. Pick another with --port.")


def main():
    ap = argparse.ArgumentParser(prog="drivesense", description="Driver monitoring that explains itself.")
    ap.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    ap.add_argument("--video", help="use a video file instead of the camera")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--check", action="store_true", help="run every situation through the engine and exit")
    a = ap.parse_args()
    if a.check:
        from .check import main as check
        raise SystemExit(check())
    check_python()
    import uvicorn
    from .server import create_app
    port = free_port(a.port)
    if port != a.port:
        print(f"Port {a.port} is taken by another app, so using {port}.")
    print(f"DriveSense is at http://localhost:{port}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [f"http://localhost:{port}"]).start()
    uvicorn.run(create_app(a.video or a.camera), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
