"""Localhost + LAN Web Dashboard & Canvas HTTP/SSE/MJPEG Server for AirWrite 3D."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, List, Optional

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEPS_DIR = os.path.join(_BASE_DIR, ".deps")
if os.path.isdir(_DEPS_DIR) and _DEPS_DIR not in sys.path:
    sys.path.insert(0, _DEPS_DIR)

import cv2
import numpy as np

import config
from gesture_model import CLASS_TO_IDX
from tracker import Gesture, HandTracker

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
WEB_DIR = os.path.join(_BASE_DIR, "web")


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: object, client_address: object) -> None:
        return  # Suppress noisy client-disconnect reset logs


class ServerBridge:
    """Shared state bridge between main.py (or standalone web mode) and HTTP handlers."""

    def __init__(
        self,
        tracker: HandTracker,
        command_cb: Optional[Callable[[str, dict], dict]] = None,
        state_cb: Optional[Callable[[], dict]] = None,
    ) -> None:
        self.tracker = tracker
        self.command_cb = command_cb
        self.state_cb = state_cb
        self.calib_lock = threading.Lock()
        self.calib_feats: List[np.ndarray] = []
        self.calib_labels: List[int] = []
        self.lan_ip = get_lan_ip()
        self.port = DEFAULT_PORT


def _make_handler(bridge: ServerBridge):
    class AirWriteHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, obj: dict, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, filepath: str, content_type: str) -> None:
            if not os.path.exists(filepath):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            with open(filepath, "rb") as f:
                data = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]

            if path in ("/", "/dashboard", "/dashboard.html"):
                self._send_file(os.path.join(WEB_DIR, "dashboard.html"), "text/html; charset=utf-8")
                return

            if path in ("/canvas", "/index.html"):
                self._send_file(os.path.join(WEB_DIR, "index.html"), "text/html; charset=utf-8")
                return

            if path == "/gesture_model.json":
                self._send_file(os.path.join(WEB_DIR, "gesture_model.json"), "application/json")
                return

            if path == "/api/health":
                t = bridge.tracker
                app_state = bridge.state_cb() if bridge.state_cb else {}
                self._send_json({
                    "ok": True,
                    "camera_ready": t.camera_ready,
                    "camera_index": t.camera_index,
                    "camera_error": t.camera_error,
                    "tracker_fps": round(t.tracker_fps, 1),
                    "cameras": t.get_cameras(),
                    "lan_url": f"http://{bridge.lan_ip}:{bridge.port}",
                    "desktop_active": bridge.command_cb is not None,
                    "app_state": app_state,
                })
                return

            if path == "/api/cameras":
                t = bridge.tracker
                self._send_json({
                    "active_index": t.camera_index,
                    "cameras": t.get_cameras(),
                    "camera_ready": t.camera_ready,
                })
                return

            if path == "/api/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                last_seq = -1
                try:
                    while True:
                        t = bridge.tracker
                        snap, _, seq = t.get_state()
                        if seq != last_seq or not t.camera_ready:
                            last_seq = seq
                            payload = {
                                "detected": snap.detected,
                                "gesture": snap.gesture.value,
                                "conf": round(float(snap.confidence), 3),
                                "nx": round(float(snap.nx), 4),
                                "ny": round(float(snap.ny), 4),
                                "nz": round(float(snap.nz), 4),
                                "cam_ready": t.camera_ready,
                                "cam_index": t.camera_index,
                                "cam_err": t.camera_error,
                                "t_fps": round(t.tracker_fps, 1),
                                "mouth_open": bool(snap.mouth_open),
                                "mouth_nx": round(float(snap.mouth_nx), 4),
                                "mouth_ny": round(float(snap.mouth_ny), 4),
                                "lm": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in snap.landmarks]
                                if snap.landmarks is not None
                                else None,
                            }
                            msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                        time.sleep(0.016)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            if path == "/video_feed":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

                last_seq = -1
                try:
                    while True:
                        _, frame_rgb, seq = bridge.tracker.get_state()
                        if frame_rgb is not None and seq != last_seq:
                            last_seq = seq
                            bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                            ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                            if ok:
                                buf = jpg.tobytes()
                                header = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(buf)}\r\n\r\n".encode("ascii")
                                )
                                self.wfile.write(header + buf + b"\r\n")
                                self.wfile.flush()
                        time.sleep(0.025)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception:
                req = {}

            if path == "/api/camera/select":
                try:
                    idx = int(req.get("index", 0))
                except Exception:
                    self._send_json({"ok": False, "error": "Invalid camera index"}, 400)
                    return
                bridge.tracker.switch_camera(idx)
                self._send_json({"ok": True, "active_index": idx})
                return

            if path == "/api/camera/rescan":
                bridge.tracker.rescan_cameras()
                time.sleep(0.4)
                self._send_json({
                    "ok": True,
                    "active_index": bridge.tracker.camera_index,
                    "cameras": bridge.tracker.get_cameras(),
                })
                return

            if path == "/api/control":
                cmd = str(req.get("cmd", ""))
                if bridge.command_cb is not None:
                    res = bridge.command_cb(cmd, req)
                    self._send_json({"ok": True, **res})
                else:
                    self._send_json({"ok": False, "error": "Desktop overlay not running (use /canvas)"}, 200)
                return

            if path == "/api/train":
                action = req.get("action", "")
                with bridge.calib_lock:
                    if action == "reset":
                        bridge.calib_feats.clear()
                        bridge.calib_labels.clear()
                        self._send_json({"ok": True, "count": 0})
                        return
                    if action == "capture":
                        g_name = req.get("gesture", "CURSOR")
                        try:
                            g_enum = Gesture(g_name)
                        except ValueError:
                            self._send_json({"ok": False, "error": "Invalid gesture"}, 400)
                            return
                        snap, _, _ = bridge.tracker.get_state()
                        if snap.detected and snap.features is not None:
                            bridge.calib_feats.append(snap.features.copy())
                            bridge.calib_labels.append(CLASS_TO_IDX[g_enum])
                            self._send_json({"ok": True, "captured": True, "total": len(bridge.calib_feats)})
                        else:
                            self._send_json({"ok": True, "captured": False, "total": len(bridge.calib_feats)})
                        return
                    if action == "finish":
                        if len(bridge.calib_feats) < 12:
                            self._send_json({"ok": False, "error": "Not enough samples"}, 400)
                            return
                        acc = bridge.tracker.calibrate_from_samples(
                            np.asarray(bridge.calib_feats, dtype=np.float32),
                            np.asarray(bridge.calib_labels, dtype=np.int64),
                        )
                        bridge.calib_feats.clear()
                        bridge.calib_labels.clear()
                        self._send_json({"ok": True, "acc": round(float(acc), 4)})
                        return
                self._send_json({"ok": False, "error": "Unknown action"}, 400)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return AirWriteHandler


def start_web_server(
    tracker: HandTracker,
    command_cb: Optional[Callable[[str, dict], dict]] = None,
    state_cb: Optional[Callable[[], dict]] = None,
    port: int = DEFAULT_PORT,
) -> tuple[ReusableThreadingHTTPServer, threading.Thread, ServerBridge]:
    os.makedirs(WEB_DIR, exist_ok=True)
    bridge = ServerBridge(tracker=tracker, command_cb=command_cb, state_cb=state_cb)
    bridge.port = port
    handler = _make_handler(bridge)
    server = ReusableThreadingHTTPServer((DEFAULT_HOST, port), handler)
    th = threading.Thread(target=server.serve_forever, name="WebDashboardServer", daemon=True)
    th.start()
    return server, th, bridge


def main() -> None:
    tracker = HandTracker(
        gesture_model_path=os.path.join(_BASE_DIR, config.GESTURE_MODEL_PATH),
        gesture_json_path=os.path.join(_BASE_DIR, "web", "gesture_model.json"),
    )
    tracker.start()
    server, _, bridge = start_web_server(tracker=tracker, port=DEFAULT_PORT)
    print(f"AirWrite 3D Dashboard: http://localhost:{DEFAULT_PORT}", flush=True)
    print(f"Phone Front-Cam URL:   http://{bridge.lan_ip}:{DEFAULT_PORT}/canvas?phone=1", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        tracker.stop()


if __name__ == "__main__":
    main()
