"""Threaded webcam + MediaPipe Hands tracker with 24-D GestureMLP, camera selector & hot-swap."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import mediapipe as mp
import numpy as np

import config
from config import Gesture
from gesture_model import CLASSES, GestureMLP, ensure_trained_model, extract_hand_features, fine_tune_with_user_samples


@dataclass
class HandSnapshot:
    detected: bool = False
    gesture: Gesture = Gesture.NONE
    confidence: float = 0.0
    nx: float = 0.5
    ny: float = 0.5
    nz: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    landmarks: Optional[np.ndarray] = None
    features: Optional[np.ndarray] = None
    pinch_ratio: float = 1.0
    mouth_open: bool = False
    mouth_nx: float = 0.5
    mouth_ny: float = 0.5
    mouth_ratio: float = 0.0
    timestamp: float = 0.0


class _LowPass:
    def __init__(self) -> None:
        self.y: Optional[float] = None

    def filter(self, x: float, alpha: float) -> float:
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuroFilter:
    """Adaptive smoothing: zero jitter when still, zero lag when moving fast."""

    def __init__(self, min_cutoff: float = 2.0, beta: float = 0.075, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._last_t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, t: float) -> float:
        if self._last_t is None:
            self._last_t = t
            self._dx.filter(0.0, 1.0)
            return self._x.filter(x, 1.0)
        dt = max(1e-4, min(0.1, t - self._last_t))
        self._last_t = t
        prev_x = self._x.y if self._x.y is not None else x
        dx = (x - prev_x) / dt
        edx = self._dx.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x.filter(x, self._alpha(cutoff, dt))

    def reset(self) -> None:
        self._x.y = None
        self._dx.y = None
        self._last_t = None


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def probe_cameras(max_index: int = 3) -> List[Dict[str, object]]:
    """Detect all working local PC cameras cleanly."""
    found: List[Dict[str, object]] = []
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            cap.release()
            if ok:
                found.append({
                    "index": idx,
                    "label": f"Cam {idx} ({w}x{h})",
                    "width": w,
                    "height": h,
                })
    return found


class HandTracker:
    """Runs webcam capture, camera hot-swapping, and MediaPipe Hands + 24-D GestureMLP."""

    def __init__(
        self,
        gesture_model_path: str = config.GESTURE_MODEL_PATH,
        gesture_json_path: str | None = "web/gesture_model.json",
        camera_index: int | None = None,
        settings_path: str = "assets/settings.json",
    ) -> None:
        self.gesture_model_path = gesture_model_path
        self.gesture_json_path = gesture_json_path
        self.settings_path = settings_path

        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._mlp: GestureMLP = ensure_trained_model(self.gesture_model_path, json_path=self.gesture_json_path)

        self.cameras: List[Dict[str, object]] = []
        saved_idx = self._load_saved_camera()
        self.camera_index = saved_idx if camera_index is None else camera_index
        self._requested_cam_index: Optional[int] = None
        self._rescan_requested = False

        self._frame_rgb: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._snapshot = HandSnapshot()

        self.camera_ready = False
        self.camera_error: Optional[str] = None
        self.tracker_fps = 0.0

        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._fx = OneEuroFilter(min_cutoff=2.8, beta=0.14)
        self._fy = OneEuroFilter(min_cutoff=2.8, beta=0.14)
        self._fz = OneEuroFilter(min_cutoff=1.4, beta=0.025)
        self._palm_size_filter = OneEuroFilter(min_cutoff=1.0, beta=0.02)

        self._prob_ema = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._is_pinching = False
        self._stable_gesture = Gesture.NONE
        self._cand_gesture = Gesture.NONE
        self._cand_frames = 0
        self._prev_nx = 0.5
        self._prev_ny = 0.5
        self._prev_t = 0.0

    def _load_saved_camera(self) -> int:
        try:
            if os.path.exists(self.settings_path):
                with open(self.settings_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return int(data.get("camera_index", config.CAMERA_INDEX))
        except Exception:
            pass
        return config.CAMERA_INDEX

    def _save_camera_choice(self, idx: int) -> None:
        try:
            os.makedirs(os.path.dirname(self.settings_path), exist_ok=True)
            with open(self.settings_path, "w", encoding="utf-8") as f:
                json.dump({"camera_index": idx}, f)
        except Exception:
            pass

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="HandTrackerThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def switch_camera(self, new_index: int) -> None:
        self._requested_cam_index = int(new_index)
        self._save_camera_choice(int(new_index))

    def rescan_cameras(self) -> None:
        self._rescan_requested = True

    def get_cameras(self) -> List[Dict[str, object]]:
        with self._lock:
            return list(self.cameras)

    def get_state(self) -> tuple[HandSnapshot, Optional[np.ndarray], int]:
        with self._lock:
            return self._snapshot, self._frame_rgb, self._frame_seq

    def calibrate_from_samples(self, feats: np.ndarray, labels: np.ndarray) -> float:
        with self._model_lock:
            return fine_tune_with_user_samples(
                self._mlp,
                feats,
                labels,
                self.gesture_model_path,
                json_path=self.gesture_json_path,
            )

    def _classify_gesture(self, pts: np.ndarray) -> tuple[Gesture, float, float, np.ndarray]:
        """Trained 24-D GestureMLP + probability EMA + pinch hysteresis + transition stability."""
        feats = extract_hand_features(pts)
        pinch_ratio = float(feats[12])

        with self._model_lock:
            probs = self._mlp.predict_probs(feats)

        self._prob_ema = 0.68 * probs + 0.32 * self._prob_ema

        pinch_prob = float(self._prob_ema[2])
        # A closed fist can put thumb near curled index; real pinch forms an open O above the palm
        index_above_palm = (feats[21] > 0.46) and (feats[0] > 0.80)
        not_open_palm = not (feats[1] > 1.14 and feats[2] > 1.14 and feats[3] > 1.14 and pinch_ratio > 0.25)
        if self._is_pinching:
            if (pinch_ratio > config.PINCH_EXIT_RATIO and pinch_prob < 0.42) or (not index_above_palm and pinch_prob < 0.6):
                self._is_pinching = False
        else:
            if (pinch_ratio < config.PINCH_ENTER_RATIO or pinch_prob > 0.68) and index_above_palm and not_open_palm:
                self._is_pinching = True

        if self._is_pinching:
            self._stable_gesture = Gesture.PINCH
            self._cand_gesture = Gesture.PINCH
            self._cand_frames = 2
            conf = max(pinch_prob, 0.88)
        else:
            best_idx = int(np.argmax(self._prob_ema))
            best_prob = float(self._prob_ema[best_idx])
            cand = CLASSES[best_idx]
            if cand == Gesture.PINCH:
                masked = self._prob_ema.copy()
                masked[2] = -1.0
                best_idx = int(np.argmax(masked))
                cand = CLASSES[best_idx]
                best_prob = float(masked[best_idx])
            if best_prob >= 0.48:
                if cand == self._cand_gesture:
                    self._cand_frames += 1
                else:
                    self._cand_gesture = cand
                    self._cand_frames = 1
                req = 2 if cand in (Gesture.PALM, Gesture.TWO_FINGER) else 1
                if self._cand_frames >= req:
                    self._stable_gesture = cand
            conf = best_prob

        return self._stable_gesture, conf, pinch_ratio, feats

    def _open_capture(self, idx: int) -> Optional[cv2.VideoCapture]:
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _bg_probe_other_cameras(self, active_idx: int, active_w: int, active_h: int) -> None:
        cams = [{"index": active_idx, "label": f"Cam {active_idx} ({active_w}x{active_h})", "width": active_w, "height": active_h}]
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        for idx in range(3):
            if idx == active_idx or not self._running:
                continue
            c_probe = cv2.VideoCapture(idx, backend)
            if c_probe.isOpened():
                ok_p, _ = c_probe.read()
                pw = int(c_probe.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                ph = int(c_probe.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                c_probe.release()
                if ok_p:
                    cams.append({"index": idx, "label": f"Cam {idx} ({pw}x{ph})", "width": pw, "height": ph})
        cams.sort(key=lambda c: int(c["index"]))
        with self._lock:
            self.cameras = cams

    def _run_loop(self) -> None:
        cap = self._open_capture(self.camera_index)
        if cap is None:
            detected = probe_cameras(max_index=3)
            with self._lock:
                self.cameras = detected
            if detected:
                best = max(detected, key=lambda c: int(c["width"]) * int(c["height"]))
                self.camera_index = int(best["index"])
                cap = self._open_capture(self.camera_index)
        else:
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            with self._lock:
                self.cameras = [{"index": self.camera_index, "label": f"Cam {self.camera_index} ({aw}x{ah})", "width": aw, "height": ah}]
            threading.Thread(
                target=self._bg_probe_other_cameras,
                args=(self.camera_index, aw, ah),
                daemon=True,
            ).start()

        if cap is None:
            self.camera_ready = False
            self.camera_error = "No webcam detected — Mouse & Keyboard controls active"
        else:
            self.camera_ready = True
            self.camera_error = None

        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.65,
        )
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        mouth_open = False
        mouth_nx, mouth_ny, mouth_ratio = 0.5, 0.5, 0.0
        mouth_streak = 0
        frame_counter = 0

        start_monotonic = time.monotonic()
        fps_t0 = start_monotonic
        fps_frames = 0

        try:
            while self._running:
                # Handle camera rescan request
                if self._rescan_requested:
                    self._rescan_requested = False
                    if cap is not None:
                        cap.release()
                        cap = None
                    detected = probe_cameras(max_index=5)
                    with self._lock:
                        self.cameras = detected
                    cap = self._open_capture(self.camera_index)
                    self.camera_ready = cap is not None
                    self.camera_error = None if cap is not None else "Camera unavailable"

                # Handle camera switch request
                if self._requested_cam_index is not None:
                    req_idx = self._requested_cam_index
                    self._requested_cam_index = None
                    if cap is not None:
                        cap.release()
                        cap = None
                    new_cap = self._open_capture(req_idx)
                    if new_cap is not None:
                        self.camera_index = req_idx
                        cap = new_cap
                        self.camera_ready = True
                        self.camera_error = None
                    else:
                        cap = self._open_capture(self.camera_index)
                        self.camera_ready = cap is not None

                if cap is None:
                    time.sleep(0.08)
                    continue

                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    time.sleep(0.006)
                    continue

                frame_bgr = cv2.flip(frame_bgr, 1)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                now = time.monotonic()

                h_src, w_src = frame_rgb.shape[:2]
                if w_src > 640:
                    inf_h = max(240, int(h_src * (640.0 / w_src)))
                    inf_rgb = cv2.resize(frame_rgb, (640, inf_h), interpolation=cv2.INTER_LINEAR)
                else:
                    inf_rgb = frame_rgb

                inf_rgb.flags.writeable = False
                result = hands.process(inf_rgb)
                inf_rgb.flags.writeable = True

                # Run lightweight FaceMesh every 2nd frame for mouth-open breath fog detection
                frame_counter += 1
                if frame_counter % 2 == 1:
                    face_rgb = cv2.resize(inf_rgb, (320, 180), interpolation=cv2.INTER_LINEAR)
                    face_rgb.flags.writeable = False
                    f_res = face_mesh.process(face_rgb)
                    face_rgb.flags.writeable = True
                    if f_res.multi_face_landmarks:
                        flm = f_res.multi_face_landmarks[0].landmark
                        # Lips: 13=upper inner, 14=lower inner, 61=left corner, 291=right corner
                        # Eyes: 33=left outer, 263=right outer
                        mouth_h = math.hypot(flm[13].x - flm[14].x, flm[13].y - flm[14].y)
                        mouth_w = max(0.025, math.hypot(flm[61].x - flm[291].x, flm[61].y - flm[291].y))
                        face_w = max(0.05, math.hypot(flm[33].x - flm[263].x, flm[33].y - flm[263].y))
                        lip_gap = mouth_h / face_w
                        lip_mar = mouth_h / mouth_w
                        mouth_ratio = 0.6 * lip_gap + 0.4 * mouth_ratio
                        mx_raw = 0.5 * (flm[13].x + flm[14].x)
                        my_raw = 0.5 * (flm[13].y + flm[14].y)
                        mouth_nx = 0.5 * mx_raw + 0.5 * mouth_nx
                        mouth_ny = 0.5 * my_raw + 0.5 * mouth_ny

                        if mouth_open:
                            if lip_gap < 0.10 and lip_mar < 0.18:
                                mouth_open = False
                                mouth_streak = 0
                        else:
                            if lip_gap > 0.145 and lip_mar > 0.23:
                                mouth_streak += 1
                                if mouth_streak >= 2:
                                    mouth_open = True
                            else:
                                mouth_streak = 0
                    else:
                        mouth_open = False
                        mouth_streak = 0

                if result.multi_hand_landmarks:
                    lm_list = result.multi_hand_landmarks[0].landmark
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
                    gesture, conf, pinch_ratio, feats = self._classify_gesture(pts)

                    if gesture == Gesture.PINCH:
                        raw_x = float(0.25 * pts[4, 0] + 0.75 * pts[8, 0])
                        raw_y = float(0.25 * pts[4, 1] + 0.75 * pts[8, 1])
                    elif gesture == Gesture.PALM:
                        raw_x = float(pts[9, 0])
                        raw_y = float(pts[9, 1])
                    elif gesture == Gesture.TWO_FINGER:
                        raw_x = float(0.5 * (pts[8, 0] + pts[12, 0]))
                        raw_y = float(0.5 * (pts[8, 1] + pts[12, 1]))
                    else:
                        raw_x = float(pts[8, 0])
                        raw_y = float(pts[8, 1])

                    palm_h = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
                    palm_w = float(np.linalg.norm(pts[5, :2] - pts[17, :2]))
                    palm_scale = max(palm_h, palm_w * 1.15)
                    smooth_palm = self._palm_size_filter.filter(palm_scale, now)
                    raw_z = float(np.clip((smooth_palm - 0.14) * 5.0, -1.0, 1.0))

                    # Remap comfortable inner camera box so bottom dock & corners stay inside camera view
                    rx0, rx1 = config.CAM_REACH_X
                    ry0, ry1 = config.CAM_REACH_Y
                    mapped_x = (raw_x - rx0) / max(1e-4, rx1 - rx0)
                    mapped_y = (raw_y - ry0) / max(1e-4, ry1 - ry0)

                    sx = float(np.clip(self._fx.filter(mapped_x, now), 0.0, 1.0))
                    sy = float(np.clip(self._fy.filter(mapped_y, now), 0.0, 1.0))
                    sz = float(np.clip(self._fz.filter(raw_z, now), -1.0, 1.0))

                    dt = max(1e-3, now - self._prev_t) if self._prev_t > 0 else 0.016
                    vx = (sx - self._prev_nx) / dt
                    vy = (sy - self._prev_ny) / dt
                    self._prev_nx = sx
                    self._prev_ny = sy
                    self._prev_t = now

                    snap = HandSnapshot(
                        detected=True,
                        gesture=gesture,
                        confidence=conf,
                        nx=sx,
                        ny=sy,
                        nz=sz,
                        vx=vx,
                        vy=vy,
                        landmarks=pts,
                        features=feats,
                        pinch_ratio=pinch_ratio,
                        mouth_open=mouth_open,
                        mouth_nx=mouth_nx,
                        mouth_ny=mouth_ny,
                        mouth_ratio=mouth_ratio,
                        timestamp=now,
                    )
                else:
                    self._is_pinching = False
                    self._stable_gesture = Gesture.NONE
                    self._prob_ema = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    self._fx.reset()
                    self._fy.reset()
                    self._fz.reset()
                    snap = HandSnapshot(
                        detected=False,
                        gesture=Gesture.NONE,
                        mouth_open=mouth_open,
                        mouth_nx=mouth_nx,
                        mouth_ny=mouth_ny,
                        mouth_ratio=mouth_ratio,
                        timestamp=now,
                    )

                with self._lock:
                    self._snapshot = snap
                    self._frame_rgb = frame_rgb
                    self._frame_seq += 1

                fps_frames += 1
                if now - fps_t0 >= 0.5:
                    self.tracker_fps = fps_frames / (now - fps_t0)
                    fps_t0 = now
                    fps_frames = 0
        finally:
            face_mesh.close()
            hands.close()
            if cap is not None:
                cap.release()
