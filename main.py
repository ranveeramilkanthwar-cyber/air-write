"""AirWrite 3D — Real-Time 3D Air Writing, 2-Finger Rain Circle & Vectorized Physics."""

from __future__ import annotations

import argparse
import collections
import math
import os
import sys
import threading
import time
from typing import Deque, List, Optional, Tuple

# Ensure local .deps directory is importable regardless of how script is invoked
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEPS_DIR = os.path.join(_BASE_DIR, ".deps")
if os.path.isdir(_DEPS_DIR) and _DEPS_DIR not in sys.path:
    sys.path.insert(0, _DEPS_DIR)

import numpy as np
import pygame

import config
import math3d
from audio import SoundEngine
from gesture_model import CLASS_TO_IDX
from physics import PhysicsWorld, Stroke3D
from renderer import DockItem, Renderer3D
from tracker import Gesture, HandSnapshot, HandTracker


def _rainbow_rgb(t: float) -> np.ndarray:
    r = 0.5 + 0.5 * math.sin(t * 2.6)
    g = 0.5 + 0.5 * math.sin(t * 2.6 + 2.094)
    b = 0.5 + 0.5 * math.sin(t * 2.6 + 4.188)
    return np.array([r, g, b], dtype=np.float32)


class AirWriteApp:
    def __init__(
        self,
        transparent_overlay: bool = True,
        start_dashboard: bool = True,
        port: int = 8000,
        camera_index: Optional[int] = None,
    ) -> None:
        pygame.init()
        self.renderer = Renderer3D(transparent_overlay=transparent_overlay)
        self.physics = PhysicsWorld()
        self.sound = SoundEngine()
        self.tracker = HandTracker(
            gesture_model_path=os.path.join(_BASE_DIR, config.GESTURE_MODEL_PATH),
            gesture_json_path=os.path.join(_BASE_DIR, "web", "gesture_model.json"),
            camera_index=camera_index,
            settings_path=os.path.join(_BASE_DIR, "assets", "settings.json"),
        )
        self.tracker.start()
        self._should_quit = False
        self._cmd_lock = threading.Lock()
        self._cmd_queue: Deque[str] = collections.deque()

        self._web_server = None
        self.dashboard_url = f"http://localhost:{port}"
        if start_dashboard:
            try:
                from web_server import start_web_server
                self._web_server, _, bridge = start_web_server(
                    tracker=self.tracker,
                    command_cb=self._enqueue_web_cmd,
                    state_cb=self._get_public_state,
                    port=port,
                )
                print(f"AirWrite 3D Web Dashboard: http://localhost:{port}", flush=True)
                print(f"Phone Front-Cam URL:       http://{bridge.lan_ip}:{port}/canvas?phone=1", flush=True)
            except Exception as exc:
                print(f"Web dashboard disabled ({exc})", flush=True)

        self.strokes: List[Stroke3D] = []
        self._next_stroke_id = 1
        self._active_stroke: Optional[Stroke3D] = None
        self._active_sym_stroke: Optional[Stroke3D] = None
        self._undo_stack: List[List[Stroke3D]] = []
        self._collider_tick = 0

        # Tool selection
        self.selected_color_idx = 0
        self.selected_size_idx = 1
        self.stroke_radius = config.DEFAULT_STROKE_RADIUS
        self.selected_style_idx = 0  # Translucent GLASS by default!
        self.symmetry_enabled = False

        # Frosted Fog Blur & Breath Blow state
        self.fog_enabled = False
        self._fog_amount = 0.0
        self._breath_radius = 0.0
        self._fog_mask = np.ones((config.FOG_MASK_H, config.FOG_MASK_W), dtype=np.float32)
        self._fog_melt = np.zeros((config.FOG_MASK_H, config.FOG_MASK_W), dtype=np.float32)
        self._fog_u8 = np.full((config.FOG_MASK_H, config.FOG_MASK_W), 255, dtype=np.uint8)
        gx = np.linspace(0.0, 1.0, config.FOG_MASK_W, dtype=np.float32)
        gy = np.linspace(0.0, 1.0, config.FOG_MASK_H, dtype=np.float32)
        self._fog_gx, self._fog_gy = np.meshgrid(gx, gy)

        # Live Hand Calibration Wizard state
        self._calib_active = False
        self._calib_step = 0
        self._calib_feats: List[np.ndarray] = []
        self._calib_labels: List[int] = []
        self._calib_step_count = 0
        self._calib_done_until = 0.0
        self._calib_done_msg = ""

        # Dwell selection tracking on bottom dock
        self._hover_id: Optional[str] = None
        self._hover_t0 = 0.0
        self._hover_cooldown_until = 0.0
        self._pinch_consumed_by_ui = False

        # 2-finger lasso state
        self._lasso_px: List[Tuple[float, float]] = []
        self._lasso_arc = 0.0
        self._lasso_cooldown_until = 0.0

        # Mouse & keyboard fallback state
        self._mouse_active = False
        self._mouse_nx = 0.5
        self._mouse_ny = 0.5
        self._mouse_left = False
        self._mouse_right = False
        self._mouse_orbit = False
        self._last_mouse_px = (0, 0)
        self._dragging_width_item: Optional[DockItem] = None
        self._fullscreen = False

        # Hand previous world pos for velocity
        self._prev_world_pos: Optional[np.ndarray] = None
        self._start_time = time.monotonic()
        self._last_time = self._start_time
        self._fps_smooth = 60.0

    def _clone_strokes(self, src: List[Stroke3D]) -> List[Stroke3D]:
        out = []
        for s in src:
            out.append(
                Stroke3D(
                    stroke_id=s.stroke_id,
                    points=[p.copy() for p in s.points],
                    colors=[c.copy() for c in s.colors],
                    radius=s.radius,
                    alpha=s.alpha,
                    style_name=s.style_name,
                    is_rainbow=s.is_rainbow,
                    mesh_dirty=True,
                )
            )
        return out

    def _push_undo(self) -> None:
        self._undo_stack.append(self._clone_strokes(self.strokes))
        if len(self._undo_stack) > 20:
            self._undo_stack.pop(0)

    def _undo(self) -> None:
        if not self._undo_stack:
            return
        for s in self.strokes:
            self.renderer.release_stroke_gpu(s)
        self.strokes = self._undo_stack.pop()
        self._active_stroke = None
        self.physics.rebuild_colliders(self.strokes)
        self.sound.play_select()

    def _clear_all(self) -> None:
        if self.strokes:
            self._push_undo()
        for s in self.strokes:
            self.renderer.release_stroke_gpu(s)
        self.strokes.clear()
        self._active_stroke = None
        self.physics.clear_all()
        self.sound.play_select()

    def _adjust_width(self, delta: float) -> None:
        self.stroke_radius = float(np.clip(self.stroke_radius + delta, config.MIN_STROKE_RADIUS, config.MAX_STROKE_RADIUS))
        self.sound.play_select()

    def _set_width_from_px(self, item: DockItem, px: float) -> None:
        pad = 10.0
        t = (px - (item.rect.x + pad)) / max(1.0, item.rect.width - pad * 2.0)
        t = max(0.0, min(1.0, t))
        self.stroke_radius = float(config.MIN_STROKE_RADIUS + t * (config.MAX_STROKE_RADIUS - config.MIN_STROKE_RADIUS))

    def _apply_dock_item(self, item: DockItem, cursor_px: Optional[Tuple[float, float]] = None) -> None:
        if item.kind == "color":
            self.selected_color_idx = int(item.value)
            self.sound.play_select()
        elif item.kind == "size":
            self.selected_size_idx = int(item.value)
            self.stroke_radius = config.BRUSH_SIZES[self.selected_size_idx][1]
            self.sound.play_select()
        elif item.kind == "width":
            if item.id == "width_down":
                self._adjust_width(-config.STROKE_RADIUS_STEP)
            else:
                self._adjust_width(config.STROKE_RADIUS_STEP)
        elif item.kind == "width_slider":
            if cursor_px is not None:
                self._set_width_from_px(item, cursor_px[0])
            self.sound.play_select()
        elif item.kind == "action":
            if item.id == "style":
                self.selected_style_idx = (self.selected_style_idx + 1) % len(config.BRUSH_STYLES)
                self.sound.play_select()
            elif item.id == "mode":
                idx = config.PHYSICS_MODES.index(self.physics.physics_mode)
                self.physics.physics_mode = config.PHYSICS_MODES[(idx + 1) % len(config.PHYSICS_MODES)]
                self.sound.play_select()
            elif item.id == "rain_last":
                self._rainify_last()
            elif item.id == "sym":
                self.symmetry_enabled = not self.symmetry_enabled
                self.sound.play_select()
            elif item.id == "fog":
                self._toggle_fog()
            elif item.id == "wind":
                self.physics.wind_enabled = not self.physics.wind_enabled
                self.sound.play_select()
            elif item.id == "endless":
                self.physics.endless_clouds = not self.physics.endless_clouds
                self.sound.play_select()
            elif item.id == "view":
                idx = config.VIEW_MODES.index(self.renderer.view_mode)
                self.renderer.view_mode = config.VIEW_MODES[(idx + 1) % len(config.VIEW_MODES)]
                self.sound.play_select()
            elif item.id == "cam":
                self._cycle_camera()
            elif item.id == "train":
                self._toggle_calibration()
            elif item.id == "undo":
                self._undo()
            elif item.id == "clear":
                self._clear_all()
            elif item.id == "exit":
                self._should_quit = True

    def _cycle_camera(self) -> None:
        cams = self.tracker.get_cameras()
        if not cams:
            self.tracker.rescan_cameras()
            return
        indices = [int(c["index"]) for c in cams]
        cur = self.tracker.camera_index
        next_idx = indices[(indices.index(cur) + 1) % len(indices)] if cur in indices else indices[0]
        self.tracker.switch_camera(next_idx)
        self.sound.play_select()

    def _enqueue_web_cmd(self, cmd: str, req: dict) -> dict:
        with self._cmd_lock:
            self._cmd_queue.append((cmd, req))
        return {"queued": cmd}

    def _get_public_state(self) -> dict:
        return {
            "view_mode": self.renderer.view_mode,
            "style": config.BRUSH_STYLES[self.selected_style_idx].name,
            "stroke_radius": round(self.stroke_radius, 4),
            "physics_mode": self.physics.physics_mode,
            "fog_enabled": self.fog_enabled,
            "symmetry": self.symmetry_enabled,
            "wind": self.physics.wind_enabled,
            "endless": self.physics.endless_clouds,
            "strokes": len(self.strokes),
            "particles": self.physics.count,
        }

    def _process_web_cmds(self) -> None:
        while True:
            with self._cmd_lock:
                if not self._cmd_queue:
                    break
                item = self._cmd_queue.popleft()
            cmd, req = item if isinstance(item, tuple) else (item, {})
            if cmd == "cycle_view":
                idx = config.VIEW_MODES.index(self.renderer.view_mode)
                self.renderer.view_mode = config.VIEW_MODES[(idx + 1) % len(config.VIEW_MODES)]
            elif cmd == "cycle_style":
                self.selected_style_idx = (self.selected_style_idx + 1) % len(config.BRUSH_STYLES)
            elif cmd == "set_width":
                try:
                    val = float(req.get("radius", self.stroke_radius))
                    self.stroke_radius = float(np.clip(val, config.MIN_STROKE_RADIUS, config.MAX_STROKE_RADIUS))
                except Exception:
                    pass
            elif cmd == "width_down":
                self._adjust_width(-config.STROKE_RADIUS_STEP)
            elif cmd == "width_up":
                self._adjust_width(config.STROKE_RADIUS_STEP)
            elif cmd == "cycle_mode":
                idx = config.PHYSICS_MODES.index(self.physics.physics_mode)
                self.physics.physics_mode = config.PHYSICS_MODES[(idx + 1) % len(config.PHYSICS_MODES)]
            elif cmd == "toggle_fog":
                self._toggle_fog()
            elif cmd == "toggle_sym":
                self.symmetry_enabled = not self.symmetry_enabled
            elif cmd == "toggle_wind":
                self.physics.wind_enabled = not self.physics.wind_enabled
            elif cmd == "toggle_endless":
                self.physics.endless_clouds = not self.physics.endless_clouds
            elif cmd == "rain_last":
                self._rainify_last()
            elif cmd == "rain_all":
                self._rainify_all()
            elif cmd == "train":
                self._toggle_calibration()
            elif cmd == "undo":
                self._undo()
            elif cmd == "clear":
                self._clear_all()
            self.sound.play_select()

    def _toggle_fog(self) -> None:
        self.fog_enabled = not self.fog_enabled
        if self.fog_enabled:
            self._fog_mask.fill(1.0)
            self._fog_melt.fill(0.0)
        self.sound.play_select()

    def _toggle_calibration(self) -> None:
        if self._calib_active:
            self._calib_active = False
        else:
            self._calib_active = True
            self._calib_step = 0
            self._calib_feats.clear()
            self._calib_labels.clear()
            self._calib_step_count = 0
        self.sound.play_select()

    def _stamp_fog_clear(self, nx: float, ny: float, radius_norm: float, instant_strength: float, melt_strength: float) -> None:
        """Clear & heat a local patch of frosted fog so writing slowly turns transparent."""
        aspect = self.renderer.width / float(max(1, self.renderer.height))
        dx = (self._fog_gx - nx) * aspect
        dy = self._fog_gy - ny
        r2 = (dx * dx + dy * dy) / max(radius_norm * radius_norm, 1e-5)
        falloff = np.exp(-r2 * 2.2).astype(np.float32)
        if instant_strength > 0.0:
            self._fog_mask = np.maximum(0.0, self._fog_mask - falloff * instant_strength)
        if melt_strength > 0.0:
            self._fog_melt = np.minimum(1.0, self._fog_melt + falloff * melt_strength)

    def _apply_breath_fog(self, bx: float, by: float, dt: float) -> None:
        """Open mouth & blow air -> expands frosted condensation fog & erases written text in that fog."""
        if not self.fog_enabled:
            self.fog_enabled = True
            self._fog_mask.fill(0.0)
            self._fog_melt.fill(0.0)
            self._fog_amount = 1.0

        self._breath_radius = min(0.62, max(0.18, self._breath_radius + 0.36 * dt))
        aspect = self.renderer.width / float(max(1, self.renderer.height))
        dx = (self._fog_gx - bx) * aspect
        dy = self._fog_gy - by
        r2 = (dx * dx + dy * dy) / max(self._breath_radius * self._breath_radius, 1e-5)
        cloud = np.exp(-r2 * 1.9).astype(np.float32)

        # Build up frosted fog condensation & cool off any prior melt
        self._fog_mask = np.minimum(1.0, self._fog_mask + cloud * (3.2 * dt))
        self._fog_melt = np.maximum(0.0, self._fog_melt - cloud * (4.0 * dt))

        # Spawn soft misty breath vapor particles billowing in 3D from mouth position
        breath_world = math3d.screen_norm_to_world(bx, by, 0.25, self.renderer.eye, self.renderer.inv_vp)
        mist_col = np.array([0.84, 0.92, 1.0], dtype=np.float32)
        if int(time.monotonic() * 30) % 2 == 0:
            pts = breath_world[None, :] + np.random.normal(0.0, 0.24, (4, 3)).astype(np.float32)
            vels = np.random.normal(0.0, 0.55, (4, 3)).astype(np.float32)
            vels[:, 1] += 0.25
            cols = np.repeat(mist_col[None, :], 4, axis=0)
            life = np.full(4, 0.65, dtype=np.float32)
            sizes = np.full(4, 2.2, dtype=np.float32)
            kinds = np.full(4, 2, dtype=np.int32)
            self.physics.spawn_particles(pts, vels, cols, life, sizes, kinds)

        # Erase written strokes covered by the warm expanding breath fog
        if self.strokes:
            w, h = self.renderer.width, self.renderer.height
            erase_r = self._breath_radius * 0.85
            changed = False
            new_strokes: List[Stroke3D] = []
            for st in self.strokes:
                if not st.points:
                    continue
                pts3 = np.asarray(st.points, dtype=np.float32)
                pts2 = math3d.project_points(pts3, self.renderer.mvp, w, h)
                sx = (pts2[:, 0] / max(1.0, float(w))) - bx
                sy = (pts2[:, 1] / max(1.0, float(h))) - by
                dist_norm = np.sqrt((sx * aspect) ** 2 + sy ** 2)
                keep_mask = dist_norm > erase_r
                if bool(np.all(keep_mask)):
                    new_strokes.append(st)
                    continue

                if not changed:
                    self._push_undo()
                    changed = True

                # Dissolve erased points into misty particles
                erased_idx = np.flatnonzero(~keep_mask)
                for ei in erased_idx[::3]:
                    self.physics.spawn_erase_burst(st.points[int(ei)], mist_col, count=4)

                self.renderer.release_stroke_gpu(st)
                cur_p: List[np.ndarray] = []
                cur_c: List[np.ndarray] = []
                for p, c, k in zip(st.points, st.colors, keep_mask):
                    if k:
                        cur_p.append(p)
                        cur_c.append(c)
                    else:
                        if len(cur_p) >= 2:
                            new_strokes.append(
                                Stroke3D(
                                    stroke_id=self._next_stroke_id,
                                    points=cur_p,
                                    colors=cur_c,
                                    radius=st.radius,
                                    alpha=st.alpha,
                                    style_name=st.style_name,
                                    is_rainbow=st.is_rainbow,
                                    mesh_dirty=True,
                                )
                            )
                            self._next_stroke_id += 1
                        cur_p, cur_c = [], []
                if len(cur_p) >= 2:
                    new_strokes.append(
                        Stroke3D(
                            stroke_id=self._next_stroke_id,
                            points=cur_p,
                            colors=cur_c,
                            radius=st.radius,
                            alpha=st.alpha,
                            style_name=st.style_name,
                            is_rainbow=st.is_rainbow,
                            mesh_dirty=True,
                        )
                    )
                    self._next_stroke_id += 1

            if changed:
                self._active_stroke = None
                self._active_sym_stroke = None
                self.strokes = new_strokes
                self.physics.rebuild_colliders(self.strokes)

    def _step_fog(self, dt: float) -> None:
        target = 1.0 if self.fog_enabled else 0.0
        rate = 2.8 if self.fog_enabled else 4.5
        self._fog_amount += (target - self._fog_amount) * min(1.0, dt * rate)
        if self._fog_amount <= 0.005:
            return

        # Slowly diffuse & melt written regions into smooth transparency
        if np.any(self._fog_melt > 0.01):
            # Soft 4-neighbor diffusion of warmth along written strokes
            pad = np.pad(self._fog_melt, 1, mode="edge")
            diffused = 0.25 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
            self._fog_melt = np.maximum(self._fog_melt, diffused * 0.92)
            self._fog_mask = np.maximum(0.0, self._fog_mask - self._fog_melt * (1.25 * dt))
            self._fog_melt = np.maximum(0.0, self._fog_melt - 0.55 * dt)

        # Let falling raindrops gently carve faint clear streaks through fog
        if self.physics.count > 0:
            rain_idx = np.flatnonzero(self.physics.kind[:self.physics.count] == 0)
            if len(rain_idx) > 0:
                sample = rain_idx[::max(1, len(rain_idx) // 36)][:36]
                pts2 = math3d.project_points(self.physics.pos[sample], self.renderer.mvp, self.renderer.width, self.renderer.height)
                xs = np.clip((pts2[:, 0] / self.renderer.width * config.FOG_MASK_W).astype(np.int32), 1, config.FOG_MASK_W - 2)
                ys = np.clip((pts2[:, 1] / self.renderer.height * config.FOG_MASK_H).astype(np.int32), 1, config.FOG_MASK_H - 2)
                for xi, yi in zip(xs, ys):
                    self._fog_mask[yi - 1:yi + 2, xi - 1:xi + 2] *= 0.86

        np.multiply(np.clip(self._fog_mask, 0.0, 1.0), 255.0, out=self._fog_u8, casting="unsafe")

    def _rainify_last(self) -> None:
        if not self.strokes:
            return
        self._push_undo()
        last = self.strokes.pop()
        if self._active_stroke is last:
            self._active_stroke = None
        self.renderer.release_stroke_gpu(last)
        self.physics.rainify_strokes([last])
        self.physics.rebuild_colliders(self.strokes)
        self.sound.play_rainify()

    def _finish_lasso(self) -> None:
        if len(self._lasso_px) < config.LASSO_MIN_POINTS or self._lasso_arc < config.LASSO_MIN_ARC_PX:
            self._lasso_px.clear()
            self._lasso_arc = 0.0
            return

        poly = np.asarray(self._lasso_px, dtype=np.float32)
        p_min = poly.min(axis=0)
        p_max = poly.max(axis=0)
        poly_center = poly.mean(axis=0)

        captured: List[Stroke3D] = []
        remaining: List[Stroke3D] = []

        w, h = self.renderer.width, self.renderer.height
        last_id = self.strokes[-1].stroke_id if self.strokes else -1

        for st in self.strokes:
            if not st.points:
                continue
            pts3 = np.asarray(st.points, dtype=np.float32)
            pts2 = math3d.project_points(pts3, self.renderer.mvp, w, h)
            inside = math3d.points_in_polygon(pts2, poly)
            frac_in = float(np.mean(inside))

            # Check centroid or bbox overlap with generous tolerance for the last drawn stroke
            centroid2 = pts2.mean(axis=0)
            centroid_in = bool(math3d.points_in_polygon(centroid2[None, :], poly)[0])
            s_min = pts2.min(axis=0)
            s_max = pts2.max(axis=0)
            bbox_overlap = not (s_max[0] < p_min[0] - 24 or s_min[0] > p_max[0] + 24 or s_max[1] < p_min[1] - 24 or s_min[1] > p_max[1] + 24)
            dist_to_center = float(np.linalg.norm(centroid2 - poly_center))

            is_hit = frac_in >= 0.22 or centroid_in
            if (not is_hit) and st.stroke_id == last_id:
                # Extra forgiving capture when circling around the last drawn object
                if bbox_overlap and (frac_in >= 0.08 or dist_to_center < max(p_max[0] - p_min[0], p_max[1] - p_min[1]) * 0.65 + 45.0):
                    is_hit = True

            if is_hit:
                captured.append(st)
            else:
                remaining.append(st)

        self._lasso_px.clear()
        self._lasso_arc = 0.0

        if captured:
            self._push_undo()
            for st in captured:
                if self._active_stroke is st:
                    self._active_stroke = None
                if self._active_sym_stroke is st:
                    self._active_sym_stroke = None
                self.renderer.release_stroke_gpu(st)
            self.strokes = remaining
            self.physics.rainify_strokes(captured)
            self.physics.rebuild_colliders(self.strokes)
            self.sound.play_rainify()
            self._lasso_cooldown_until = time.monotonic() + 0.55

    def _erase_at(self, center_world: np.ndarray, cursor_px: Optional[Tuple[float, float]] = None) -> None:
        if not self.strokes:
            return
        r2 = config.ERASER_WORLD_RADIUS ** 2
        px_r2 = 76.0 ** 2
        w, h = self.renderer.width, self.renderer.height
        changed = False
        new_strokes: List[Stroke3D] = []

        for st in self.strokes:
            pts = st.points
            cols = st.colors
            if cursor_px is not None and pts:
                pts3 = np.asarray(pts, dtype=np.float32)
                pts2 = math3d.project_points(pts3, self.renderer.mvp, w, h)
                d2_px = (pts2[:, 0] - cursor_px[0]) ** 2 + (pts2[:, 1] - cursor_px[1]) ** 2
                d2_3d = np.sum((pts3 - center_world[None, :]) ** 2, axis=1)
                keep_mask = ((d2_px > px_r2) & (d2_3d > r2)).tolist()
            else:
                keep_mask = [float(np.sum((p - center_world) ** 2)) > r2 for p in pts]
            if all(keep_mask):
                new_strokes.append(st)
                continue

            if not changed:
                self._push_undo()
                changed = True

            # Spawn embers at erased points (sampled)
            erased_pts = [(p, c) for p, c, k in zip(pts, cols, keep_mask) if not k]
            for ep, ec in erased_pts[::3]:
                self.physics.spawn_erase_burst(ep, ec, count=8)

            # Split remaining contiguous segments cleanly
            self.renderer.release_stroke_gpu(st)
            cur_p: List[np.ndarray] = []
            cur_c: List[np.ndarray] = []
            for p, c, k in zip(pts, cols, keep_mask):
                if k:
                    cur_p.append(p)
                    cur_c.append(c)
                else:
                    if len(cur_p) >= 2:
                        new_strokes.append(
                            Stroke3D(
                                stroke_id=self._next_stroke_id,
                                points=cur_p,
                                colors=cur_c,
                                radius=st.radius,
                                alpha=st.alpha,
                                style_name=st.style_name,
                                is_rainbow=st.is_rainbow,
                                mesh_dirty=True,
                            )
                        )
                        self._next_stroke_id += 1
                    cur_p, cur_c = [], []
            if len(cur_p) >= 2:
                new_strokes.append(
                    Stroke3D(
                        stroke_id=self._next_stroke_id,
                        points=cur_p,
                        colors=cur_c,
                        radius=st.radius,
                        alpha=st.alpha,
                        style_name=st.style_name,
                        is_rainbow=st.is_rainbow,
                        mesh_dirty=True,
                    )
                )
                self._next_stroke_id += 1

        if changed:
            self._active_stroke = None
            self._active_sym_stroke = None
            self.strokes = new_strokes
            self.physics.rebuild_colliders(self.strokes)

    def _rainify_all(self) -> None:
        if not self.strokes:
            return
        self._push_undo()
        targets = list(self.strokes)
        for st in targets:
            self.renderer.release_stroke_gpu(st)
        self.strokes.clear()
        self._active_stroke = None
        self._active_sym_stroke = None
        self.physics.rainify_strokes(targets)
        self.physics.rebuild_colliders(self.strokes)
        self.sound.play_rainify()

    def _save_capture(self) -> None:
        try:
            from PIL import Image
            cap_dir = os.path.join(_BASE_DIR, "captures")
            os.makedirs(cap_dir, exist_ok=True)
            w, h = self.renderer.width, self.renderer.height
            raw = self.renderer.ctx.screen.read(components=4)
            img = Image.frombytes("RGBA", (w, h), raw).transpose(Image.FLIP_TOP_BOTTOM)
            out_path = os.path.join(cap_dir, f"airwrite_{int(time.time())}.png")
            img.save(out_path)
            self._calib_done_until = time.monotonic() + 2.0
            self._calib_done_msg = f"Saved PNG: captures/{os.path.basename(out_path)}"
            self.sound.play_select()
        except Exception:
            pass

    def _begin_or_append_stroke(self, world_pos: np.ndarray, elapsed: float) -> None:
        sw = config.PALETTE[self.selected_color_idx]
        style = config.BRUSH_STYLES[self.selected_style_idx]
        col = _rainbow_rgb(elapsed) if sw.is_rainbow else np.array(sw.rgb_norm, dtype=np.float32)

        if self._active_stroke is None:
            radius = self.stroke_radius * style.radius_mul
            st = Stroke3D(
                stroke_id=self._next_stroke_id,
                points=[world_pos.copy()],
                colors=[col],
                radius=radius,
                alpha=style.alpha,
                style_name=style.name,
                is_rainbow=sw.is_rainbow,
                mesh_dirty=True,
            )
            self._next_stroke_id += 1
            self._push_undo()
            self.strokes.append(st)
            self._active_stroke = st
            if self.symmetry_enabled:
                sym_pos = np.array([-world_pos[0], world_pos[1], world_pos[2]], dtype=np.float32)
                st_sym = Stroke3D(
                    stroke_id=self._next_stroke_id,
                    points=[sym_pos],
                    colors=[col.copy()],
                    radius=radius,
                    alpha=style.alpha,
                    style_name=style.name,
                    is_rainbow=sw.is_rainbow,
                    mesh_dirty=True,
                )
                self._next_stroke_id += 1
                self.strokes.append(st_sym)
                self._active_sym_stroke = st_sym
            self.physics.spawn_write_spark(world_pos, col)
            return

        last_p = self._active_stroke.points[-1]
        if float(np.linalg.norm(world_pos - last_p)) >= 0.028:
            self._active_stroke.points.append(world_pos.copy())
            self._active_stroke.colors.append(col)
            self._active_stroke.mesh_dirty = True
            if self._active_sym_stroke is not None:
                sym_pos = np.array([-world_pos[0], world_pos[1], world_pos[2]], dtype=np.float32)
                self._active_sym_stroke.points.append(sym_pos)
                self._active_sym_stroke.colors.append(col.copy())
                self._active_sym_stroke.mesh_dirty = True
            if style.emit_sparks:
                self.physics.spawn_erase_burst(world_pos, col, count=4)
            else:
                self.physics.spawn_write_spark(world_pos, col)
            self._collider_tick += 1
            if self._collider_tick % 3 == 0:
                self.physics.rebuild_colliders(self.strokes)

    def _end_stroke(self) -> None:
        for st in (self._active_stroke, self._active_sym_stroke):
            if st is not None:
                if len(st.points) < 2:
                    p0 = st.points[0]
                    st.points.append(p0 + np.array([0.015, 0.0, 0.0], dtype=np.float32))
                    st.colors.append(st.colors[0].copy())
                    st.mesh_dirty = True
        if self._active_stroke is not None or self._active_sym_stroke is not None:
            self._active_stroke = None
            self._active_sym_stroke = None
            self.physics.rebuild_colliders(self.strokes)

    def run(self) -> None:
        running = True
        clock = pygame.time.Clock()

        try:
            while running and not self._should_quit:
                now = time.monotonic()
                dt = max(1e-4, min(0.05, now - self._last_time))
                self._last_time = now
                elapsed = now - self._start_time
                inst_fps = 1.0 / dt
                self._fps_smooth = 0.92 * self._fps_smooth + 0.08 * inst_fps

                keys = pygame.key.get_pressed()
                space_down = keys[pygame.K_SPACE]
                e_down = keys[pygame.K_e]
                o_down = keys[pygame.K_o]

                # Continuous arrow key 3D camera orbit
                if keys[pygame.K_LEFT]:
                    self.renderer.cam_yaw -= 1.3 * dt
                if keys[pygame.K_RIGHT]:
                    self.renderer.cam_yaw += 1.3 * dt
                if keys[pygame.K_UP]:
                    self.renderer.cam_pitch = min(1.15, self.renderer.cam_pitch + 1.1 * dt)
                if keys[pygame.K_DOWN]:
                    self.renderer.cam_pitch = max(-0.55, self.renderer.cam_pitch - 1.1 * dt)

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.VIDEORESIZE:
                        self.renderer.resize(event.w, event.h)
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_q:
                            running = False
                        elif event.key == pygame.K_ESCAPE:
                            if self._calib_active:
                                self._calib_active = False
                            elif abs(self.renderer.cam_yaw) > 0.02 or abs(self.renderer.cam_pitch - config.CAM_DEFAULT_PITCH) > 0.02:
                                self.renderer.cam_yaw = config.CAM_DEFAULT_YAW
                                self.renderer.cam_pitch = config.CAM_DEFAULT_PITCH
                                self.renderer.cam_dist = config.CAM_DEFAULT_DIST
                            else:
                                running = False
                        elif event.key == pygame.K_f:
                            self._toggle_fog()
                        elif event.key == pygame.K_t:
                            self._toggle_calibration()
                        elif event.key == pygame.K_F11:
                            self._fullscreen = not self._fullscreen
                            flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.FULLSCREEN if self._fullscreen else pygame.RESIZABLE)
                            if self._fullscreen:
                                info = pygame.display.Info()
                                pygame.display.set_mode((info.current_w, info.current_h), flags)
                                self.renderer.resize(info.current_w, info.current_h)
                            else:
                                pygame.display.set_mode((config.WINDOW_WIDTH, config.WINDOW_HEIGHT), flags)
                                self.renderer.resize(config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
                        elif event.key == pygame.K_z:
                            self._undo()
                        elif event.key == pygame.K_c:
                            self._clear_all()
                        elif event.key == pygame.K_r:
                            if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                                self._rainify_all()
                            else:
                                self._rainify_last()
                        elif event.key == pygame.K_b:
                            self.selected_style_idx = (self.selected_style_idx + 1) % len(config.BRUSH_STYLES)
                            self.sound.play_select()
                        elif event.key == pygame.K_s:
                            self.symmetry_enabled = not self.symmetry_enabled
                            self.sound.play_select()
                        elif event.key == pygame.K_k:
                            self._cycle_camera()
                        elif event.key == pygame.K_p:
                            self._save_capture()
                        elif event.key == pygame.K_v:
                            idx = config.VIEW_MODES.index(self.renderer.view_mode)
                            self.renderer.view_mode = config.VIEW_MODES[(idx + 1) % len(config.VIEW_MODES)]
                            self.sound.play_select()
                        elif event.key == pygame.K_g:
                            self.renderer.set_topmost(not self.renderer.topmost)
                            self.sound.play_select()
                        elif event.key == pygame.K_w:
                            self.physics.wind_enabled = not self.physics.wind_enabled
                        elif event.key == pygame.K_h:
                            self.renderer.show_guide = not self.renderer.show_guide
                        elif event.key == pygame.K_m:
                            idx = config.PHYSICS_MODES.index(self.physics.physics_mode)
                            self.physics.physics_mode = config.PHYSICS_MODES[(idx + 1) % len(config.PHYSICS_MODES)]
                        elif event.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                            self._adjust_width(-config.STROKE_RADIUS_STEP)
                        elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS):
                            self._adjust_width(config.STROKE_RADIUS_STEP)
                        elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6, pygame.K_7, pygame.K_8):
                            self.selected_color_idx = event.key - pygame.K_1
                            self.sound.play_select()

                    elif event.type == pygame.MOUSEWHEEL:
                        self.renderer.cam_dist = float(np.clip(self.renderer.cam_dist - event.y * 0.55, 4.2, 16.0))

                    elif event.type == pygame.MOUSEMOTION:
                        mx, my = event.pos
                        self._mouse_nx = mx / max(1.0, float(self.renderer.width))
                        self._mouse_ny = my / max(1.0, float(self.renderer.height))
                        self._mouse_active = True
                        if self._dragging_width_item is not None:
                            self._set_width_from_px(self._dragging_width_item, mx)
                        if self._mouse_orbit:
                            dx = mx - self._last_mouse_px[0]
                            dy = my - self._last_mouse_px[1]
                            self.renderer.cam_yaw += dx * 0.0065
                            self.renderer.cam_pitch = float(np.clip(self.renderer.cam_pitch + dy * 0.0055, -0.55, 1.2))
                        self._last_mouse_px = (mx, my)

                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        mx, my = event.pos
                        self._last_mouse_px = (mx, my)
                        self._mouse_active = True
                        if event.button == 2 or (event.button == 1 and space_down):
                            self._mouse_orbit = True
                        elif event.button == 1:
                            hit_item = self.renderer.dock_hit_test(mx, my)
                            if hit_item is not None:
                                self._apply_dock_item(hit_item, (mx, my))
                                if hit_item.kind == "width_slider":
                                    self._dragging_width_item = hit_item
                                self._pinch_consumed_by_ui = True
                            else:
                                self._mouse_left = True
                        elif event.button == 3:
                            self._mouse_right = True

                    elif event.type == pygame.MOUSEBUTTONUP:
                        if event.button in (1, 2):
                            self._mouse_orbit = False
                        if event.button == 1:
                            self._mouse_left = False
                            self._pinch_consumed_by_ui = False
                            self._dragging_width_item = None
                        elif event.button == 3:
                            self._mouse_right = False

                # Process remote commands from Web Dashboard
                self._process_web_cmds()

                # Poll latest hand snapshot
                snap, frame_rgb, frame_seq = self.tracker.get_state()

                # Determine unified input state (Webcam Hand takes priority when detected; Mouse fallback otherwise)
                using_mouse = not snap.detected
                if snap.detected:
                    nx, ny, nz = snap.nx, snap.ny, snap.nz
                    active_gesture = snap.gesture
                elif self._mouse_active:
                    nx, ny, nz = self._mouse_nx, self._mouse_ny, 0.0
                    if e_down:
                        active_gesture = Gesture.PALM
                    elif self._mouse_right:
                        active_gesture = Gesture.TWO_FINGER
                    elif self._mouse_left:
                        active_gesture = Gesture.PINCH
                    else:
                        active_gesture = Gesture.CURSOR
                else:
                    nx, ny, nz = 0.5, 0.5, 0.0
                    active_gesture = Gesture.NONE

                cpx = (nx * self.renderer.width, ny * self.renderer.height)
                hovered_dock = self.renderer.dock_hit_test(cpx[0], cpx[1]) if active_gesture != Gesture.NONE else None

                # Project cursor into 3D world space
                cursor_world = None
                if active_gesture != Gesture.NONE:
                    cursor_world = math3d.screen_norm_to_world(
                        nx,
                        ny,
                        nz * config.DEPTH_SCALE,
                        self.renderer.eye,
                        self.renderer.inv_vp,
                    )

                # Hand velocity in 3D world space for fluid rain interaction
                hand_vel = None
                if cursor_world is not None and self._prev_world_pos is not None:
                    hand_vel = (cursor_world - self._prev_world_pos) / dt
                    # Clamp spikes
                    sp = float(np.linalg.norm(hand_vel))
                    if sp > 18.0:
                        hand_vel = hand_vel * (18.0 / sp)
                self._prev_world_pos = cursor_world.copy() if cursor_world is not None else None

                # Bottom Dock Selection: 1-Finger Dwell OR Pinch-on-Dock
                dwell_progress = 0.0
                if hovered_dock is not None and active_gesture in (Gesture.CURSOR, Gesture.PINCH):
                    if active_gesture == Gesture.PINCH:
                        if hovered_dock.kind == "width_slider" and not self._mouse_left:
                            self._set_width_from_px(hovered_dock, cpx[0])
                        elif not self._pinch_consumed_by_ui and now >= self._hover_cooldown_until:
                            self._apply_dock_item(hovered_dock, cpx)
                            self._pinch_consumed_by_ui = True
                            self._hover_cooldown_until = now + 0.45
                    else:
                        if self._hover_id != hovered_dock.id:
                            self._hover_id = hovered_dock.id
                            self._hover_t0 = now
                        elif now >= self._hover_cooldown_until:
                            dwell_progress = (now - self._hover_t0) / config.DWELL_SELECT_SECONDS
                            if dwell_progress >= 1.0:
                                self._apply_dock_item(hovered_dock, cpx)
                                self._hover_cooldown_until = now + 0.65
                                self._hover_t0 = now + 0.65
                                dwell_progress = 0.0
                else:
                    self._hover_id = None

                if active_gesture != Gesture.PINCH:
                    self._pinch_consumed_by_ui = False

                # Live Hand Calibration Wizard
                calib_status: Optional[Tuple[str, float, str]] = None
                if self._calib_active:
                    calib_poses = (
                        (Gesture.CURSOR, "Step 1/4: Hold 1 FINGER (Index Up)"),
                        (Gesture.PINCH, "Step 2/4: Hold PINCH (Thumb + Index)"),
                        (Gesture.TWO_FINGER, "Step 3/4: Hold 2 FINGERS (Peace)"),
                        (Gesture.PALM, "Step 4/4: Hold OPEN PALM (All Open)"),
                    )
                    target_g, prompt_t = calib_poses[self._calib_step]
                    need_n = 24
                    if snap.detected and snap.features is not None:
                        self._calib_feats.append(snap.features.copy())
                        self._calib_labels.append(CLASS_TO_IDX[target_g])
                        self._calib_step_count += 1
                        sub_s = f"Capturing your hand... {self._calib_step_count}/{need_n}"
                    else:
                        sub_s = "Show your hand clearly to the camera (Esc to cancel)"
                    calib_status = (prompt_t, self._calib_step_count / float(need_n), sub_s)

                    if self._calib_step_count >= need_n:
                        self._calib_step += 1
                        self._calib_step_count = 0
                        self.sound.play_select()
                        if self._calib_step >= len(calib_poses):
                            acc = self.tracker.calibrate_from_samples(
                                np.asarray(self._calib_feats, dtype=np.float32),
                                np.asarray(self._calib_labels, dtype=np.int64),
                            )
                            self._calib_active = False
                            self._calib_done_until = now + 2.4
                            self._calib_done_msg = f"Hand Model Trained! ({acc * 100:.1f}% fit)"
                            self.sound.play_rainify()
                elif now < self._calib_done_until:
                    calib_status = (self._calib_done_msg, 1.0, "Personalized hand recognition saved & active")

                # Gesture Action Execution (paused while calibrating)
                if (not self._calib_active) and active_gesture == Gesture.PINCH and (not self._pinch_consumed_by_ui) and hovered_dock is None and cursor_world is not None:
                    if self._lasso_px:
                        self._finish_lasso()
                    if self.fog_enabled:
                        # In Fog Mode: write directly by erasing the fog (NO colored line!)
                        self._end_stroke()
                        carve_rad = max(0.016, min(0.15, 0.046 * (self.stroke_radius / config.DEFAULT_STROKE_RADIUS)))
                        self._stamp_fog_clear(nx, ny, radius_norm=carve_rad, instant_strength=0.62, melt_strength=0.95)
                        if self.symmetry_enabled:
                            self._stamp_fog_clear(1.0 - nx, ny, radius_norm=carve_rad, instant_strength=0.62, melt_strength=0.95)
                    else:
                        self._begin_or_append_stroke(cursor_world, elapsed)
                else:
                    self._end_stroke()

                if (not self._calib_active) and active_gesture == Gesture.PALM and cursor_world is not None:
                    if self._lasso_px:
                        self._lasso_px.clear()
                        self._lasso_arc = 0.0
                    self._erase_at(cursor_world, cpx)
                    if self.fog_enabled:
                        self._stamp_fog_clear(nx, ny, radius_norm=0.11, instant_strength=0.68, melt_strength=0.95)

                if (not self._calib_active) and active_gesture == Gesture.TWO_FINGER and now >= self._lasso_cooldown_until:
                    if not self._lasso_px:
                        self._lasso_px.append(cpx)
                        self._lasso_arc = 0.0
                    else:
                        lx, ly = self._lasso_px[-1]
                        seg_d = math.hypot(cpx[0] - lx, cpx[1] - ly)
                        if seg_d >= 5.0:
                            self._lasso_px.append(cpx)
                            self._lasso_arc += seg_d
                            # Auto-trigger when circle closes back near start
                            sx, sy = self._lasso_px[0]
                            if (
                                len(self._lasso_px) >= config.LASSO_MIN_POINTS
                                and self._lasso_arc >= config.LASSO_MIN_ARC_PX
                                and math.hypot(cpx[0] - sx, cpx[1] - sy) <= config.LASSO_CLOSE_DIST_PX
                            ):
                                self._finish_lasso()
                elif self._lasso_px:
                    # Released 2-finger gesture after drawing circle/arc -> evaluate!
                    self._finish_lasso()

                # Breath-to-Fog & Erase (open mouth detected by FaceMesh, or hold 'O' key)
                is_blowing = (not self._calib_active) and (snap.mouth_open or o_down)
                breath_nx = snap.mouth_nx if snap.mouth_open else nx
                breath_ny = snap.mouth_ny if snap.mouth_open else ny
                if is_blowing:
                    self._end_stroke()
                    self._apply_breath_fog(breath_nx, breath_ny, dt)
                else:
                    self._breath_radius = max(0.0, self._breath_radius - 0.6 * dt)

                # Step 3D Vectorized Physics Engine & Frosted Fog simulation
                hits = self.physics.step(dt, cursor_world, hand_vel, active_gesture.value)
                if hits > 0:
                    self.sound.play_plink(pygame.time.get_ticks())
                self._step_fog(dt)

                # Render Frame
                self.renderer.render(
                    strokes=self.strokes,
                    physics=self.physics,
                    snap=snap,
                    frame_rgb=frame_rgb,
                    frame_seq=frame_seq,
                    cursor_world=cursor_world,
                    cursor_px=cpx,
                    active_gesture=active_gesture,
                    lasso_px=self._lasso_px,
                    selected_color_idx=self.selected_color_idx,
                    selected_size_idx=self.selected_size_idx,
                    hovered_dock=hovered_dock,
                    dwell_progress=dwell_progress,
                    fps=self._fps_smooth,
                    mouse_mode=using_mouse,
                    elapsed=elapsed,
                    fog_enabled=self.fog_enabled,
                    fog_amount=self._fog_amount,
                    fog_mask_u8=self._fog_u8,
                    calib_status=calib_status,
                    style_idx=self.selected_style_idx,
                    symmetry_enabled=self.symmetry_enabled,
                    cam_index=self.tracker.camera_index,
                    is_blowing=is_blowing,
                    breath_px=(breath_nx * self.renderer.width, breath_ny * self.renderer.height) if is_blowing else None,
                    stroke_radius=self.stroke_radius,
                )

                clock.tick(120)
        finally:
            if self._web_server is not None:
                self._web_server.shutdown()
            self.tracker.stop()
            for st in self.strokes:
                self.renderer.release_stroke_gpu(st)
            pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="AirWrite 3D — Spatial Air Writing & Physics")
    parser.add_argument("--web", action="store_true", help="Run only the Web Dashboard & Browser Canvas server")
    parser.add_argument("--no-web", action="store_true", help="Disable the embedded Web Dashboard server")
    parser.add_argument("--port", type=int, default=8000, help="Web Dashboard HTTP port (default: 8000)")
    parser.add_argument("--camera", type=int, default=None, help="Initial PC camera index")
    args = parser.parse_args()

    if args.web:
        from web_server import main as web_main
        web_main()
        return

    app = AirWriteApp(
        transparent_overlay=True,
        start_dashboard=not args.no_web,
        port=args.port,
        camera_index=args.camera,
    )
    app.run()


if __name__ == "__main__":
    main()
