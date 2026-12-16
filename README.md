# AirWrite 3D — Translucent Spatial Air-Writing & Interactive 3D Physics

[![Python 3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![OpenGL 3.3](https://img.shields.io/badge/OpenGL-3.3%20Core-5586A4?logo=opengl&logoColor=white)](renderer.py)
[![MediaPipe Vision](https://img.shields.io/badge/MediaPipe-Hands%20%2B%20FaceMesh-0097A7)](tracker.py)
[![Web Dashboard](https://img.shields.io/badge/Web%20Dashboard-Localhost%20%2B%20Phone-10B981)](web_server.py)

Write directly in 3D mid-air over a **per-pixel transparent Windows Desktop Glass Overlay** (`GLASS` mode), **AR Webcam Mirror** (`AR`), or **3D Studio** (`3D`), paired with an embedded **Web Dashboard** and **Phone Front-Camera Mode**.

![AirWrite 3D Desktop Overlay & Physics Preview](docs/images/desktop_renderer_preview.png)

---

## Key Capabilities

- **Transparent Desktop Window (`GLASS` Mode)**: Uses Win32 `DwmExtendFrameIntoClientArea` + OpenGL alpha compositing so translucent 3D strokes, rain particles, and frosted window fog float directly over your desktop workspace.
- **24-D Hand Kinematic ML Classifier (`GestureMLP`)**: Trained on 24,000 left & right synthetic hand skeletons across tilt/scale variations, with live webcam calibration (`T`) to adapt to your exact hand movements.
- **Camera-Reach 2-Row Air Dock**: Color swatches (`8` colors including Rainbow), `W-` / `Width Slide Bar` / `W+` (`0.008` XS to `0.380` XL), and all tool toggles are centered inside the webcam's comfortable tracking zone (`CAM_REACH_X = 0.06–0.94`, `CAM_REACH_Y = 0.06–0.84`) so you can select everything in mid-air without your hand leaving the frame.
- **Interactive 3D Physics & Rainify**: Draw a **2-finger circle** around any glyph to turn it into **Rain**, **Snow**, **Zero-G Orbs**, **Sparks**, **Petals**, or **Fireworks** that collide and bounce off remaining 3D drawings with floor splash ripples.
- **Frosted Window Fog & Breath-to-Fog**: Toggle `Fog` mode (`F`) to frost over the screen, carve crisp transparent lines by pinching (without colored ink lines in Fog mode), wipe wide areas with your Open Palm, and **open your mouth & blow** (`FaceMesh`) to mist frosted fog back over your writing like breathing on cold glass.
- **Multi-Camera PC Selector & Phone Front-Cam Mode**: Automatically detects connected PC cameras (`Cam 0`, `Cam 1`, ...) and opens a live Web Dashboard (`http://localhost:8000`) plus mobile browser front-camera canvas (`http://<LAN-IP>:8000/canvas?phone=1`).

---

## Visual Tour

### Hand Gestures & Real-Time Pipeline
![Gestures & Real-Time Pipeline](docs/images/gestures_and_pipeline.png)

### Live Web Dashboard (`http://localhost:8000`)
Switch PC cameras, inspect live hand tracking & confidence telemetry, adjust air stencil width, or toggle desktop overlay modes remotely:

![Web Dashboard](docs/images/dashboard_live.png)

### Browser & Phone Front-Cam Canvas (`http://localhost:8000/canvas`)
Mirrors the exact 2-row camera-reach dock, color palette, and width slider directly inside any desktop or phone browser:

![Web Canvas](docs/images/web_canvas_live.png)

---

## Real-Time Hand & Face Controls

| Gesture / Input | Action |
|---|---|
| **1 Finger (Index Up)** | Move 3D cursor & hover over bottom dock colors/tools (`0.48s` dwell selects) |
| **Pinch (Thumb + Index)** | Draw translucent 3D strokes anchored in space, drag the width slider, or melt **Frosted Fog** cleanly |
| **2 Fingers (Index + Middle V-Lasso)** | Circle any drawing to convert it into interactive 3D particles (`RAIN`, `SNOW`, `ORBS`, `SPARKS`, `PETALS`, `FIREWORKS`) |
| **Open Palm (All 5 Fingers)** | Erase 3D/2D strokes, clear wide strips of fog, and act as an umbrella/wind deflector against falling physics |
| **Open Mouth (Breath-to-Fog)** | Exhale warm frosted fog back across the screen via `FaceMesh` (or hold `O` keyboard fallback) |

---

## Quick Start

### Windows One-Click Launch
Double-click [`run.bat`](run.bat) to start both the Transparent 3D Desktop Overlay and Web Dashboard (`http://localhost:8000`), or [`run_web.bat`](run_web.bat) for browser-only mode.

### Terminal Launch (Cross-Platform Python 3.10–3.12)
```bash
pip install -r requirements.txt
python main.py
```

| CLI Flag | Description |
|---|---|
| `python main.py` | Default: Transparent Desktop Overlay + Web Dashboard (`http://0.0.0.0:8000`) |
| `python main.py --web` | Standalone Web Dashboard & Browser/Phone Canvas server (no desktop window) |
| `python main.py --no-web` | Desktop 3D Overlay only |
| `python main.py --camera 1` | Start directly with PC camera index `1` |
| `python main.py --port 8080` | Run Web Dashboard on a custom HTTP port |

---

## Keyboard Shortcuts

- `V` — Switch View (`GLASS` / `AR` / `3D`)
- `B` — Cycle Ink Style (`GLASS` / `NEON` / `FROST` / `PLASMA` / `STAR`)
- `M` — Cycle Physics Mode (`RAIN` / `SNOW` / `ORBS` / `SPARKS` / `PETALS` / `FIREWORKS`)
- `F` — Toggle Frosted Window Fog (`Pinch` melts fog into clear glass without colored line)
- `O` — Hold to trigger Breath-to-Fog manually (alongside automatic `FaceMesh` mouth detection)
- `[` / `]` — Decrease / Increase Air Stencil & Fog Eraser width (`0.008` XS to `0.380` XL)
- `S` — Toggle Horizontal Symmetry Mirroring
- `W` / `E` — Toggle Wind Breeze / Endless Cloud Emitters
- `R` / `Shift+R` — Rainify last stroke / all strokes
- `K` — Switch detected PC camera
- `T` — Launch live 4-pose Hand Calibration & fine-tune `GestureMLP`
- `Z` / `C` — Undo last stroke / Clear canvas & particles
- `P` — Save PNG capture to `captures/`
- `Esc` / `Q` — Quit application cleanly

---

## Project Documentation & Structure

- **[Complete Project & Technical Guide](docs/PROJECT_GUIDE.md)** — In-depth explanation of gesture feature math, One-Euro filtering, camera-reach calibration, Win32 transparent glass shaders, and 2-substep 3D physics.
- **[Folder & File-by-File Reference](docs/ARCHITECTURE_AND_FILES.md)** — Detailed breakdown of every file, subfolder, and HTTP/SSE API endpoint in the repository.

```text
├── main.py                  # Unified Desktop Overlay + Web Server orchestrator
├── config.py                # Palette, brush styles, physics modes, camera-reach bounds
├── tracker.py               # Threaded MediaPipe Hands + FaceMesh + multi-camera hot-swap
├── gesture_model.py         # 24-D geometric GestureMLP training, inference & JSON export
├── physics.py               # Vectorized NumPy 3D particle simulation & swept collisions
├── renderer.py              # OpenGL 3.3 Core shaders, Win32 DWM glass & 2-row Air Dock HUD
├── web_server.py            # Threaded HTTP/SSE/MJPEG server for PC & mobile front camera
├── math3d.py                # Camera projection matrices, ray unprojection & 2D lasso test
├── audio.py                 # Procedural pentatonic droplet chimes & rainify shimmer SFX
├── assets/gesture_model.npz # Pretrained 24-D gesture neural weights
├── web/                     # Browser Dashboard, Mobile Front-Cam Canvas & exported JSON model
├── docs/                    # Architecture guides & live screenshots
├── run.bat / run.ps1        # Windows one-click desktop + web launcher
└── run_web.bat / run_web.ps1# Windows browser-only launcher
```
