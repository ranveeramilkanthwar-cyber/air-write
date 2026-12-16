# AirWrite 3D — Complete Project & Engineering Guide

This document explains how **AirWrite 3D** works under the hood: from raw webcam frames to low-latency 3D translucent ink, frosted window fog, breath-to-fog physics, and cross-device web & phone control.

---

## 1. End-to-End Architecture

```text
+--------------------+      +---------------------------+      +-------------------------+
| PC Webcam(s) /     | ---> | HandTracker (tracker.py)  | ---> | 24-D GestureMLP         |
| Phone Front Cam    |      | MediaPipe Hands + Face    |      | (48 -> 48 -> 5 classes) |
+--------------------+      +---------------------------+      +-------------------------+
                                        |                                   |
                                        v                                   v
                            +---------------------------+      +-------------------------+
                            | Camera-Reach Remapping &  | ---> | AirWriteApp State       |
                            | One-Euro Adaptive Filter  |      | (Pinch/Palm/Lasso/Fog)  |
                            +---------------------------+      +-------------------------+
                                        |                                   |
          +-----------------------------+-----------------------------------+
          v                                                                 v
+-------------------------------+                             +---------------------------+
| PhysicsWorld (physics.py)     |                             | Renderer3D (renderer.py)  |
| - 2-substep gravity & drag    | --------------------------> | - OpenGL 3.3 Core Shaders |
| - Swept segment collisions    |                             | - Win32 DWM Alpha Glass   |
| - Floor splash ripples        |                             | - Dual-pass Frosted Fog   |
| - Palm umbrella & wind gusts  |                             | - Centered 2-Row Air Dock |
+-------------------------------+                             +---------------------------+
```

---

## 2. Gesture Recognition & Camera-Reach Mapping

### 24-D Geometric Hand Model (`gesture_model.py`)
Raw pixel landmarks vary with camera distance, hand rotation, and left/right handedness. `extract_hand_features()` normalizes 21 2D hand landmarks by the palm scale (`max(palm_h, palm_w * 1.15)`) and computes **24 scale- and tilt-invariant features**:
- Tip-to-wrist extension ratios (`index`, `middle`, `ring`, `pinky`)
- MCP-to-tip reach distances for all 4 main fingers
- Joint bend straightness (`cos` angle at PIP joints)
- Normalized thumb-tip distances to index/middle/ring/pinky tips & PIP joints
- Thumb opposition spread and adjacent finger spread gaps

The classifier is a 3-layer NumPy MLP (`24 -> 48 -> 48 -> 5`) predicting:
1. `NONE` (neutral/idle)
2. `CURSOR` (1 finger — index extended)
3. `PINCH` (thumb + index pinched)
4. `TWO_FINGER` (index + middle V-pose)
5. `PALM` (open 5-finger hand)

It ships pretrained (`assets/gesture_model.npz` + `web/gesture_model.json`) on 24,000 synthetic L+R poses across tilt angles, and supports instant in-app calibration (`T` key or Web Dashboard) to fine-tune weights to your hand.

### Keeping Controls Inside Camera Ratio (`CAM_REACH_X`, `CAM_REACH_Y`)
Standard screen edge controls force hands out of the webcam frame when trying to reach the bottom corners. To solve this:
1. `config.py` defines the comfortable tracking interior:
   - `CAM_REACH_X = (0.06, 0.94)`
   - `CAM_REACH_Y = (0.06, 0.84)`
2. `tracker.py` (and `startPhoneFrontCam()` in `web/index.html`) remaps raw landmarks linearly through `[lo, hi] -> [0.0, 1.0]` **before** One-Euro smoothing. Raising or lowering your hand within the webcam's frame comfortably spans `0%–100%` of the virtual canvas.
3. `renderer.py` (and `#dock` CSS) places all **8 color swatches**, **Width Slider** (`W-`, slider, `W+`), and **13 action pills** in a compact **centered 2-row dock** (`24%–76%` horizontal, `78%–90%` vertical).

---

## 3. Translucent Desktop Overlay & Ink Styles

In `GLASS` view mode (`main.py` + `renderer.py`):
- Creates a borderless `WS_EX_TOPMOST` OpenGL window sized `screen_w x (screen_h - 1)` (preserving 1px so Windows DWM treats it as an alpha-blended overlay rather than an opaque exclusive fullscreen surface).
- Enables `DwmExtendFrameIntoClientArea(-1)` via `dwmapi.dll` so background pixels with `alpha = 0` let your real desktop, IDE, or browser show directly underneath your mid-air 3D writing.
- Supports 5 distinct volumetric-style ink shaders (`STROKE_FRAG`):
  - `GLASS` (`0.56` alpha) — cool frosted cyan-tinted crystal core with bright rim specular
  - `NEON` (`0.68` alpha) — high-contrast luminous core & soft outer glow
  - `FROST` (`0.60` alpha) — icy translucent ribbon
  - `PLASMA` (`0.64` alpha) — shifting energy hue highlights
  - `STAR` (`0.66` alpha) — sparkling shimmer band

Switch to `AR` view to overlay strokes over your mirrored webcam feed, or `3D` view for a dedicated dark-grid spatial studio (`Space + Drag` to orbit 3D camera, scroll wheel to zoom).

---

## 4. Frosted Window Fog & Breath-to-Fog Mode

Press **`F`** (or click **Fog** in the dock / Web Dashboard) to frost over the viewport:
- **Dual-Pass Mask Pipeline**: An internal `fog_mask` tracks frost density (`0` = transparent clear glass, `255` = dense frosted blur).
- **Fog Carving Mode**: When `fog_enabled` is active, pinching melts transparent holes directly along the brush path **without** adding colored neon/glass lines on top—simulating finger-writing on a steamed-up window.
- **Adjustable Stencil / Wipe Width**: Use `[` / `]`, `W-` / `W+`, or drag the **Width Slide Bar** (`0.008` XS to `0.380` XL) to switch between hairline precision writing and broad palm wiping.
- **Breath-to-Fog (`FaceMesh`)**: When MediaPipe `FaceMesh` detects an open mouth (normalized inner-lip aperture relative to inter-eye distance), virtual warm breath (`breath_px`) sprays soft frosted fog back onto the canvas and gently erases written ink beneath the breath cloud—or hold **`O`** to trigger breath-to-fog manually.

---

## 5. Interactive 3D Physics Engine (`physics.py`)

Draw a loop around any stroke using **2 Fingers** (`TWO_FINGER` lasso) or click **Rain Last** / press **`R`**:
- **Ray-Casting Lasso Selection**: Projects stroke vertices into screen space (`math3d.py`) and isolates curves inside the drawn polygon.
- **Silhouette Emitters (`RainEmitter`)**: Converted strokes spawn glowing particles matching the original stroke colors.
- **2-Substep Vectorized Collision**: Each physics frame runs 2 substeps (`dt / 2`) computing closest-point swept distance (`_seg_a`, `_seg_b`, `_seg_r`) between every active particle and remaining unbroken 3D strokes—so rain splashes cleanly off drawn umbrellas, bowls, or underline ledges without tunneling.
- **6 Physics Modes (`M`)**: `RAIN`, `SNOW`, `ORBS` (zero-G glowing spheres), `SPARKS`, `PETALS` (fluttering blossoms), and `FIREWORKS`.
- **Floor Ripples & Hand Deflection**: Drops hitting `FLOOR_Y` emit animated 3D ripple rings (`build_ripple_lines()`), and showing an **Open Palm** gently deflects particles around your hand.
