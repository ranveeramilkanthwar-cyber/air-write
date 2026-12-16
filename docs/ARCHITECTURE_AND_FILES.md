# AirWrite 3D — Folder Structure & Module Reference

This reference documents every folder, subfolder, file, and web endpoint in **AirWrite 3D**.

---

## 1. Folder Tree

```text
air-write/
├── .gitignore                 # Excludes local virtualenvs, .deps caches, captures, settings
├── README.md                  # Primary GitHub showcase, quickstart, hotkeys & visuals
├── requirements.txt           # Core Python dependencies
├── run.bat / run.ps1          # One-click launcher (Desktop Transparent Overlay + Web UI)
├── run_web.bat / run_web.ps1  # Web-only launcher (Dashboard + Phone Front-Cam Server)
│
├── main.py                    # Application loop, gesture state machine & CLI entrypoint
├── config.py                  # Enums, palette swatches, ink styles, camera-reach constants
├── tracker.py                 # Multi-camera threaded MediaPipe Hands + FaceMesh tracker
├── gesture_model.py           # 24-D geometric feature extractor & MLP train/inference engine
├── physics.py                 # Vectorized NumPy 3D physics engine & swept stroke collisions
├── renderer.py                # OpenGL 3.3 Core renderer, Win32 DWM transparency & HUD dock
├── web_server.py              # HTTP + Server-Sent Events (SSE) + MJPEG server
├── math3d.py                  # Perspective/look-at matrices, ray unprojection & polygon test
├── audio.py                   # Synthesized water plinks, chimes & rainify shimmer audio
│
├── assets/
│   └── gesture_model.npz      # Pretrained 24-D MLP NumPy weights & feature normalizer
│
├── web/
│   ├── dashboard.html         # Remote Web Dashboard (camera switcher, telemetry, sliders)
│   ├── index.html             # Zero-install Browser & Phone Front-Cam AirWrite Canvas
│   └── gesture_model.json     # Browser-compatible exported 24-D GestureMLP weights
│
└── docs/
    ├── PROJECT_GUIDE.md       # Deep technical overview of vision, glass shaders & physics
    ├── ARCHITECTURE_AND_FILES.md # This complete file/folder & API reference
    └── images/
        ├── dashboard_live.png          # Live screenshot of Web Dashboard
        ├── web_canvas_live.png         # Live screenshot of Web/Phone Canvas & 2-row dock
        ├── desktop_renderer_preview.png# OpenGL 3D stroke + rain + dock framebuffer render
        └── gestures_and_pipeline.png   # Visual guide to gestures & processing stages
```

---

## 2. Core Python Modules

| File | Responsibility |
|---|---|
| [`main.py`](../main.py) | Parses CLI flags (`--web`, `--no-web`, `--port`, `--camera`), runs the desktop `AirWriteApp` loop, coordinates stroke anchoring, fog carving, palm erasing (2D + 3D), width slider dragging, breath-to-fog blending, and bridges remote HTTP commands. |
| [`config.py`](../config.py) | Centralizes `Gesture` enum, `PALETTE` swatches (Cyan, Pink, Gold, Mint, Violet, Coral, White, Rainbow), `BRUSH_STYLES`, `MIN_STROKE_RADIUS`/`MAX_STROKE_RADIUS` (`0.008`–`0.380`), `VIEW_MODES` (`GLASS`, `AR`, `3D`), `PHYSICS_MODES`, and `CAM_REACH_X`/`CAM_REACH_Y`. |
| [`tracker.py`](../tracker.py) | Scans DirectShow cameras (`0..N`), runs background webcam capture (`640x360`), executes MediaPipe `Hands` + `FaceMesh`, applies gesture hysteresis & `GestureMLP`, computes mouth-open breath detection, remaps coordinates into `CAM_REACH_X`/`CAM_REACH_Y`, and smooths cursor motion via a One-Euro adaptive filter. |
| [`gesture_model.py`](../gesture_model.py) | Defines `extract_hand_features()` (24 rotation/scale/handedness-invariant features), generates synthetic labeled skeletons, trains `GestureMLP`, runs fine-tuning from calibration samples, and exports weights to `.npz` and `.json`. |
| [`physics.py`](../physics.py) | Manages `Stroke3D`, `RainEmitter`, and `PhysicsWorld` with vectorized NumPy arrays for up to `MAX_PARTICLES` particles, swept stroke segment collision detection, floor splash ripple ring geometry, and open-palm repulsion fields. |
| [`renderer.py`](../renderer.py) | Manages OpenGL 3.3 VAOs/VBOs/FBOs, Win32 `DwmExtendFrameIntoClientArea` glass transparency, dual-pass Gaussian fog blur (`BLUR_FRAG`, `FOG_COMP_FRAG`), stroke glow/glass/neon/frost/plasma/star shaders, and the centered 2-row Air Dock HUD (`_rebuild_dock_layout`, `dock_hit_test`). |
| [`web_server.py`](../web_server.py) | Serves `dashboard.html`, `/canvas`, and `/gesture_model.json`, streams MJPEG webcam video (`/video_feed`) and 60 Hz JSON telemetry over SSE (`/api/events`), and handles remote control/camera/training `POST` endpoints. |
| [`math3d.py`](../math3d.py) | Implements `perspective()`, `look_at()`, `orbit_eye()`, `project_points()`, `screen_norm_to_world()`, and vectorized `points_in_polygon()`. |
| [`audio.py`](../audio.py) | Synthesizes pentatonic droplet plinks, UI select ticks, and Rainify chord shimmers at runtime via NumPy + `pygame.mixer` with zero external audio asset dependencies. |

---

## 3. Embedded Assets, Web UI & Launchers

- **`assets/gesture_model.npz`**: Compact (~31 KB) pretrained weights (`mean`, `std`, `W1`, `b1`, `W2`, `b2`, `W3`, `b3`) loaded instantaneously on startup.
- **`web/dashboard.html`**: Single-page control center displaying connected PC cameras, live webcam preview, tracker FPS, gesture confidence, Air Stencil Width slider, and direct LAN URLs for mobile phones.
- **`web/index.html`**: Client-side MediaPipe + HTML5 Canvas implementation matching the desktop palette, 2-row camera-reach dock, fog erasing, width slider, and physics rain; switches automatically to `facingMode: "user"` front camera on phones (`?phone=1`).
- **`web/gesture_model.json`**: JSON mirror of `GestureMLP` weights consumed directly in JavaScript for mobile/browser inference.
- **`run.bat` / `run.ps1` / `run_web.bat` / `run_web.ps1`**: Portable launchers using dynamic environment discovery (`%APPDATA%\uv\python`, `.venv`, or `python` on `PATH`) with zero machine-specific personal paths.

---

## 4. HTTP & Streaming API (`web_server.py`)

| Method & Route | Purpose |
|---|---|
| `GET /` | Serves the **Web Dashboard** (`web/dashboard.html`) |
| `GET /canvas` | Serves the **Browser & Phone Front-Cam Canvas** (`web/index.html`) |
| `GET /gesture_model.json` | Serves browser ML weights (`web/gesture_model.json`) |
| `GET /api/health` | Returns server status, `camera_ready`, detected PC cameras list, `lan_url`, and current `app_state` |
| `GET /api/events` | Server-Sent Events stream emitting 60 Hz hand landmarks, gesture, confidence, FPS, and mouth-open breath telemetry |
| `GET /video_feed` | Live multipart MJPEG camera stream |
| `POST /api/camera/select` | Hot-switches the active PC camera index (`{"index": 0|1|...}`) |
| `POST /api/camera/rescan` | Re-probes hardware camera indices and refreshes the camera list |
| `POST /api/control` | Remotely updates desktop overlay state (`view`, `style`, `mode`, `fog`, `symmetry`, `wind`, `endless`, `stroke_radius`, `rain_last`, `rain_all`, `undo`, `clear`, `train`) |
| `POST /api/train` | Captures calibration pose frames (`reset`, `capture`, `finish`) and live-updates `GestureMLP` weights |
