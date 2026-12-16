"""Global configuration, gesture enum, color palette, brush styles, and physics constants."""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class Gesture(str, Enum):
    NONE = "NONE"
    CURSOR = "CURSOR"          # 1 finger (index) -> move cursor & hover-select bottom colors
    PINCH = "PINCH"            # thumb + index pinch -> write in 3D / immediate select
    TWO_FINGER = "TWO_FINGER"  # index + middle -> 2-finger rain circle lasso
    PALM = "PALM"              # open palm -> 3D eraser & wind/umbrella shield


@dataclass(frozen=True)
class ColorSwatch:
    name: str
    rgb: Tuple[int, int, int]
    is_rainbow: bool = False

    @property
    def rgb_norm(self) -> Tuple[float, float, float]:
        return (self.rgb[0] / 255.0, self.rgb[1] / 255.0, self.rgb[2] / 255.0)


@dataclass(frozen=True)
class BrushStyle:
    name: str
    alpha: float
    radius_mul: float = 1.0
    emit_sparks: bool = False


WINDOW_WIDTH = 1440
WINDOW_HEIGHT = 900
WINDOW_TITLE = "AirWrite 3D — Translucent Spatial Canvas & Physics"

# World coordinate bounds at z = 0
WORLD_HALF_W = 4.8
WORLD_HALF_H = 3.0
FLOOR_Y = -2.65
DEPTH_SCALE = 2.6

# Camera defaults
CAM_FOV_DEG = 48.0
CAM_DEFAULT_DIST = 8.4
CAM_DEFAULT_YAW = 0.0
CAM_DEFAULT_PITCH = 0.08

# Hand tracker settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
# Map inner comfortable camera frame to full screen so bottom dock stays well inside webcam view
CAM_REACH_X = (0.06, 0.94)
CAM_REACH_Y = (0.06, 0.84)
MODEL_PATH = "assets/hand_landmarker.task"
GESTURE_MODEL_PATH = "assets/gesture_model.npz"

# Frosted fog grid resolution (upscaled smoothly in GPU shader)
FOG_MASK_W = 384
FOG_MASK_H = 240

# Gesture hysteresis thresholds (normalized by palm size)
PINCH_ENTER_RATIO = 0.39
PINCH_EXIT_RATIO = 0.51
GESTURE_STABLE_FRAMES = 2

# Dwell selection timing on bottom dock (seconds)
DWELL_SELECT_SECONDS = 0.48

# Lasso / Rain Circle settings
LASSO_CLOSE_DIST_PX = 72.0
LASSO_MIN_POINTS = 10
LASSO_MIN_ARC_PX = 145.0

# Eraser settings
ERASER_WORLD_RADIUS = 0.72

# Physics defaults
MAX_PARTICLES = 6000
MAX_RIPPLES = 120
MAX_EMITTERS = 48
GRAVITY_RAIN = -7.8
GRAVITY_SNOW = -1.35
GRAVITY_BUBBLE = 1.45

# Bottom color palette
PALETTE: Tuple[ColorSwatch, ...] = (
    ColorSwatch("Cyan", (42, 238, 255)),
    ColorSwatch("Pink", (255, 82, 168)),
    ColorSwatch("Gold", (255, 208, 64)),
    ColorSwatch("Mint", (72, 245, 162)),
    ColorSwatch("Violet", (168, 118, 255)),
    ColorSwatch("Coral", (255, 118, 68)),
    ColorSwatch("White", (245, 248, 255)),
    ColorSwatch("Prism", (255, 140, 220), is_rainbow=True),
)

BRUSH_SIZES = (
    ("S", 0.042),
    ("M", 0.072),
    ("L", 0.115),
)

MIN_STROKE_RADIUS = 0.008
MAX_STROKE_RADIUS = 0.380
DEFAULT_STROKE_RADIUS = 0.068
STROKE_RADIUS_STEP = 0.020

MIN_STROKE_RADIUS = 0.008
MAX_STROKE_RADIUS = 0.380
DEFAULT_STROKE_RADIUS = 0.068
STROKE_RADIUS_STEP = 0.020

# Translucent default ("GLASS") + rich writing styles
BRUSH_STYLES: Tuple[BrushStyle, ...] = (
    BrushStyle("GLASS", alpha=0.56, radius_mul=1.12, emit_sparks=False),
    BrushStyle("NEON", alpha=1.0, radius_mul=0.95, emit_sparks=False),
    BrushStyle("FROST", alpha=0.38, radius_mul=1.28, emit_sparks=False),
    BrushStyle("PLASMA", alpha=0.86, radius_mul=1.05, emit_sparks=True),
    BrushStyle("STAR", alpha=0.68, radius_mul=0.92, emit_sparks=True),
)

PHYSICS_MODES = ("RAIN", "SNOW", "ORBS", "SPARKS", "PETALS", "FIREWORKS")
VIEW_MODES = ("GLASS", "AR", "3D")
