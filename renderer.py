"""Hardware-accelerated ModernGL 3D Renderer with Windows Transparent Overlay, Frosted Fog Blur & HUD."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import moderngl
import numpy as np
import pygame

import config
import math3d
from config import Gesture
from physics import PhysicsWorld, Stroke3D
from tracker import HAND_CONNECTIONS, HandSnapshot


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


@dataclass
class DockItem:
    id: str
    kind: str  # "color", "size", "action"
    rect: pygame.Rect
    label: str
    color: Tuple[int, int, int] = (255, 255, 255)
    is_rainbow: bool = False
    value: object = None


# ---- GLSL Shaders (Premultiplied Alpha Output for Crisp Windows DWM Transparency) ----

QUAD_VERT = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BG_FRAG = """
#version 330
uniform sampler2D u_tex;
uniform int u_has_cam;
uniform int u_view_mode; // 0=GLASS, 1=AR, 2=3D
in vec2 v_uv;
out vec4 f_color;
void main() {
    if (u_view_mode == 0) {
        f_color = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    float dist = length(v_uv - vec2(0.5));
    if (u_has_cam == 1 && u_view_mode == 1) {
        vec3 cam = texture(u_tex, uv).rgb;
        float vig = smoothstep(0.95, 0.25, dist);
        vec3 col = cam * (0.44 + 0.24 * vig);
        col += vec3(0.015, 0.025, 0.05) * (1.0 - vig);
        f_color = vec4(col, 1.0);
    } else {
        vec3 top_c = vec3(0.035, 0.045, 0.095);
        vec3 bot_c = vec3(0.015, 0.018, 0.042);
        vec3 glow = vec3(0.04, 0.09, 0.16) * exp(-dist * 3.2);
        vec3 col = mix(bot_c, top_c, v_uv.y) + glow;
        f_color = vec4(col, 1.0);
    }
}
"""

BLUR_FRAG = """
#version 330
uniform sampler2D u_tex;
uniform vec2 u_dir;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 sum = texture(u_tex, v_uv) * 0.204164;
    vec2 o1 = u_dir * 1.407333;
    vec2 o2 = u_dir * 3.294215;
    vec2 o3 = u_dir * 5.20;
    sum += texture(u_tex, clamp(v_uv + o1, 0.002, 0.998)) * 0.167;
    sum += texture(u_tex, clamp(v_uv - o1, 0.002, 0.998)) * 0.167;
    sum += texture(u_tex, clamp(v_uv + o2, 0.002, 0.998)) * 0.106;
    sum += texture(u_tex, clamp(v_uv - o2, 0.002, 0.998)) * 0.106;
    sum += texture(u_tex, clamp(v_uv + o3, 0.002, 0.998)) * 0.120;
    sum += texture(u_tex, clamp(v_uv - o3, 0.002, 0.998)) * 0.120;
    f_color = sum;
}
"""

FOG_COMP_FRAG = """
#version 330
uniform sampler2D u_sharp;
uniform sampler2D u_blur;
uniform sampler2D u_mask;
uniform float u_fog_global;
uniform float u_time;
uniform int u_view_mode;
in vec2 v_uv;
out vec4 f_color;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    vec4 sharp = texture(u_sharp, v_uv);
    if (u_fog_global <= 0.005) {
        f_color = sharp;
        return;
    }
    vec2 mask_uv = vec2(v_uv.x, 1.0 - v_uv.y);
    float m = clamp(texture(u_mask, mask_uv).r * u_fog_global, 0.0, 1.0);

    float grain = (hash21(v_uv * 240.0 + vec2(sin(u_time * 0.3), cos(u_time * 0.2))) - 0.5) * 0.04;
    vec2 jitter_uv = clamp(v_uv + vec2(grain * 0.25, grain * 0.25) * m, 0.002, 0.998);
    vec4 blur = texture(u_blur, jitter_uv);

    float edge = smoothstep(0.08, 0.35, m) * (1.0 - smoothstep(0.45, 0.85, m));
    vec3 frost_rgb = vec3(0.76, 0.85, 0.94) + vec3(grain * 0.6);

    if (u_view_mode == 0) {
        // Transparent Desktop Glass Fog: translucent milky condensation that melts to alpha=0 where written!
        float fog_a = smoothstep(0.02, 0.95, m) * 0.78;
        vec3 fog_premul = mix(blur.rgb, frost_rgb * fog_a, 0.72);
        vec4 fog_layer = vec4(fog_premul + vec3(0.14, 0.24, 0.32) * edge * 0.25, clamp(max(blur.a, fog_a), 0.0, 1.0));
        // Over-blend sharp strokes gently or soften them behind mist
        float mf = smoothstep(0.02, 0.95, m);
        f_color = mix(sharp, fog_layer, mf);
    } else {
        vec3 foggy = mix(blur.rgb, frost_rgb, 0.34 * m) + vec3(0.06, 0.08, 0.11) * m;
        vec3 out_col = mix(sharp.rgb, foggy, smoothstep(0.02, 0.95, m));
        out_col += vec3(0.14, 0.24, 0.32) * edge * 0.35;
        f_color = vec4(out_col, 1.0);
    }
}
"""

HUD_FRAG = """
#version 330
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec4 c = texture(u_tex, uv);
    // Output premultiplied alpha so straight-alpha pygame HUD composites cleanly on DWM glass
    f_color = vec4(c.rgb * c.a, c.a);
}
"""

LINE_VERT = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in vec4 in_col;
out vec4 v_col;
void main() {
    v_col = in_col;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

LINE_FRAG = """
#version 330
in vec4 v_col;
out vec4 f_color;
void main() {
    f_color = vec4(v_col.rgb * v_col.a, v_col.a);
}
"""

STROKE_VERT = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in vec3 in_nrm;
in vec3 in_col;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
void main() {
    v_pos = in_pos;
    v_nrm = in_nrm;
    v_col = in_col;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

STROKE_FRAG = """
#version 330
uniform vec3 u_eye;
uniform float u_alpha;
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
out vec4 f_color;
void main() {
    vec3 N = normalize(v_nrm);
    vec3 V = normalize(u_eye - v_pos);
    vec3 L1 = normalize(vec3(0.45, 0.85, 0.75));
    vec3 L2 = normalize(vec3(-0.6, -0.3, 0.5));
    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0) * 0.35;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 2.0);
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.55;
    vec3 col = v_col * (0.48 + 0.52 * diff1 + diff2) + v_col * rim * 0.72 + vec3(spec);
    float a = u_alpha >= 0.99 ? 1.0 : clamp(u_alpha + rim * 0.34 + spec * 0.25, 0.0, 0.96);
    f_color = vec4(col * a, a);
}
"""

PARTICLE_VERT = """
#version 330
uniform mat4 u_mvp;
uniform float u_scale;
in vec3 in_pos;
in vec4 in_col;
in float in_size;
out vec4 v_col;
void main() {
    v_col = in_col;
    vec4 clip = u_mvp * vec4(in_pos, 1.0);
    gl_Position = clip;
    float dist = max(clip.w, 0.5);
    gl_PointSize = clamp((in_size * u_scale) / dist, 2.0, 44.0);
}
"""

PARTICLE_FRAG = """
#version 330
in vec4 v_col;
out vec4 f_color;
void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float alpha = exp(-r2 * 3.1) * v_col.a;
    vec3 core = mix(v_col.rgb, vec3(1.0), exp(-r2 * 8.0) * 0.55);
    f_color = vec4(core * alpha, alpha);
}
"""


def _catmull_rom_chain(pts: np.ndarray, cols: np.ndarray, subdiv: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    n = len(pts)
    if n <= 2:
        return pts, cols
    out_p = []
    out_c = []
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        c1 = cols[i]
        c2 = cols[i + 1]
        for s in range(subdiv):
            t = s / float(subdiv)
            t2 = t * t
            t3 = t2 * t
            p = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            c = c1 * (1.0 - t) + c2 * t
            out_p.append(p)
            out_c.append(c)
    out_p.append(pts[-1])
    out_c.append(cols[-1])
    return np.asarray(out_p, dtype=np.float32), np.asarray(out_c, dtype=np.float32)


def build_tube_geometry(stroke: Stroke3D, sides: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """Generate smooth volumetric 3D tube vertices (pos3, nrm3, col3) + triangle indices."""
    raw_pts = np.asarray(stroke.points, dtype=np.float32)
    raw_cols = np.asarray(stroke.colors, dtype=np.float32)
    if len(raw_pts) < 2:
        return np.zeros((0, 9), dtype=np.float32), np.zeros(0, dtype=np.uint32)

    pts, cols = _catmull_rom_chain(raw_pts, raw_cols, subdiv=3 if len(raw_pts) < 160 else 2)
    n = len(pts)
    r = stroke.radius

    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False, dtype=np.float32)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-5)

    t0 = tangents[0]
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(t0, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    normal = np.cross(t0, ref)
    normal /= max(float(np.linalg.norm(normal)), 1e-5)
    binormal = np.cross(t0, normal)

    verts = np.zeros((n * sides + 2, 9), dtype=np.float32)
    for i in range(n):
        ti = tangents[i]
        if i > 0:
            normal = normal - float(np.dot(normal, ti)) * ti
            nl = float(np.linalg.norm(normal))
            if nl < 1e-4:
                ref_i = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(ti[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                normal = np.cross(ti, ref_i)
                nl = max(float(np.linalg.norm(normal)), 1e-5)
            normal /= nl
            binormal = np.cross(ti, normal)

        ring_r = r * (0.72 if (i == 0 or i == n - 1) else 1.0)
        ring_nrm = cos_a[:, None] * normal[None, :] + sin_a[:, None] * binormal[None, :]
        ring_pos = pts[i][None, :] + ring_nrm * ring_r
        s = i * sides
        verts[s:s + sides, 0:3] = ring_pos
        verts[s:s + sides, 3:6] = ring_nrm
        verts[s:s + sides, 6:9] = cols[i][None, :]

    start_cap_idx = n * sides
    end_cap_idx = start_cap_idx + 1
    verts[start_cap_idx, 0:3] = pts[0] - tangents[0] * (r * 0.6)
    verts[start_cap_idx, 3:6] = -tangents[0]
    verts[start_cap_idx, 6:9] = cols[0]

    verts[end_cap_idx, 0:3] = pts[-1] + tangents[-1] * (r * 0.6)
    verts[end_cap_idx, 3:6] = tangents[-1]
    verts[end_cap_idx, 6:9] = cols[-1]

    indices = []
    for i in range(n - 1):
        b0 = i * sides
        b1 = (i + 1) * sides
        for s in range(sides):
            sn = (s + 1) % sides
            indices.extend((b0 + s, b1 + s, b1 + sn, b0 + s, b1 + sn, b0 + sn))
    for s in range(sides):
        sn = (s + 1) % sides
        indices.extend((start_cap_idx, sn, s))
        b_last = (n - 1) * sides
        indices.extend((end_cap_idx, b_last + s, b_last + sn))

    return verts, np.asarray(indices, dtype=np.uint32)


class Renderer3D:
    """Renders Transparent Desktop Overlay / AR / 3D Studio, Strokes, Rain Physics, Frosted Fog & HUD."""

    def __init__(self, width: int | None = None, height: int | None = None, transparent_overlay: bool = True) -> None:
        info = pygame.display.Info()
        if width is None or height is None:
            # 1px shorter than screen height avoids exclusive DXGI flip so DWM alpha transparency always works
            width = max(1024, info.current_w)
            height = max(680, info.current_h - 1)

        self.width = width
        self.height = height
        self.transparent_overlay = transparent_overlay

        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_RED_SIZE, 8)
        pygame.display.gl_set_attribute(pygame.GL_GREEN_SIZE, 8)
        pygame.display.gl_set_attribute(pygame.GL_BLUE_SIZE, 8)
        pygame.display.gl_set_attribute(pygame.GL_ALPHA_SIZE, 8)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)

        flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.NOFRAME if transparent_overlay else pygame.RESIZABLE)
        self.screen = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption(config.WINDOW_TITLE)

        self._hwnd = None
        self.topmost = True
        self.click_through = False
        if transparent_overlay:
            self._init_win32_glass()

        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        self.ctx.enable(moderngl.BLEND)

        self.prog_bg = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=BG_FRAG)
        self.prog_blur = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=BLUR_FRAG)
        self.prog_fog_comp = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=FOG_COMP_FRAG)
        self.prog_hud = self.ctx.program(vertex_shader=QUAD_VERT, fragment_shader=HUD_FRAG)
        self.prog_line = self.ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
        self.prog_stroke = self.ctx.program(vertex_shader=STROKE_VERT, fragment_shader=STROKE_FRAG)
        self.prog_particle = self.ctx.program(vertex_shader=PARTICLE_VERT, fragment_shader=PARTICLE_FRAG)

        quad_verts = np.array([
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ], dtype=np.float32)
        quad_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
        self._quad_vbo = self.ctx.buffer(quad_verts.tobytes())
        self._quad_ibo = self.ctx.buffer(quad_idx.tobytes())
        self._vao_bg = self.ctx.vertex_array(self.prog_bg, [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")], self._quad_ibo)
        self._vao_blur = self.ctx.vertex_array(self.prog_blur, [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")], self._quad_ibo)
        self._vao_fog_comp = self.ctx.vertex_array(self.prog_fog_comp, [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")], self._quad_ibo)
        self._vao_hud = self.ctx.vertex_array(self.prog_hud, [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")], self._quad_ibo)

        self._scene_tex: Optional[moderngl.Texture] = None
        self._scene_depth: Optional[moderngl.Renderbuffer] = None
        self._scene_fbo: Optional[moderngl.Framebuffer] = None
        self._blur_tex_a: Optional[moderngl.Texture] = None
        self._blur_fbo_a: Optional[moderngl.Framebuffer] = None
        self._blur_tex_b: Optional[moderngl.Texture] = None
        self._blur_fbo_b: Optional[moderngl.Framebuffer] = None
        self._allocate_fbos(width, height)

        self._fog_mask_tex = self.ctx.texture((config.FOG_MASK_W, config.FOG_MASK_H), 1)
        self._fog_mask_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._fog_mask_tex.swizzle = "RRRR"

        self._cam_tex: Optional[moderngl.Texture] = None
        self._cam_size = (0, 0)
        self._last_cam_seq = -1

        self._hud_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self._hud_tex = self.ctx.texture((width, height), 4)
        self._hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self._grid_vbo, self._grid_vcount = self._create_floor_grid()
        self._vao_grid = self.ctx.vertex_array(self.prog_line, [(self._grid_vbo, "3f 4f", "in_pos", "in_col")])

        self._dyn_line_vbo = self.ctx.buffer(reserve=768 * 1024)
        self._vao_dyn_line = self.ctx.vertex_array(self.prog_line, [(self._dyn_line_vbo, "3f 4f", "in_pos", "in_col")])

        self._part_vbo = self.ctx.buffer(reserve=config.MAX_PARTICLES * 8 * 4)
        self._vao_part = self.ctx.vertex_array(self.prog_particle, [(self._part_vbo, "3f 4f 1f", "in_pos", "in_col", "in_size")])

        pygame.font.init()
        self.font_xl = pygame.font.SysFont("Segoe UI", 26, bold=True)
        self.font_lg = pygame.font.SysFont("Segoe UI", 20, bold=True)
        self.font_md = pygame.font.SysFont("Segoe UI", 15, bold=True)
        self.font_sm = pygame.font.SysFont("Segoe UI", 13)

        self.cam_yaw = config.CAM_DEFAULT_YAW
        self.cam_pitch = config.CAM_DEFAULT_PITCH
        self.cam_dist = config.CAM_DEFAULT_DIST
        # Default to true transparent GLASS screen overlay!
        self.view_mode = "GLASS" if transparent_overlay else "AR"
        self.show_guide = True

        self.eye = math3d.orbit_eye(self.cam_yaw, self.cam_pitch, self.cam_dist)
        self.mvp = np.eye(4, dtype=np.float32)
        self.inv_vp = np.eye(4, dtype=np.float32)
        self._update_camera()

        self.dock_items: List[DockItem] = []
        self._rebuild_dock_layout()

    def _init_win32_glass(self) -> None:
        try:
            self._hwnd = pygame.display.get_wm_info().get("window")
            if not self._hwnd:
                return
            margins = _MARGINS(-1, -1, -1, -1)
            ctypes.windll.dwmapi.DwmExtendFrameIntoClientArea(ctypes.c_void_p(self._hwnd), ctypes.byref(margins))
            self.set_topmost(True)
        except Exception:
            self._hwnd = None

    def set_topmost(self, enabled: bool) -> None:
        self.topmost = enabled
        if not self._hwnd:
            return
        try:
            hwnd_pos = ctypes.c_void_p(-1 if enabled else -2)
            ctypes.windll.user32.SetWindowPos(
                ctypes.c_void_p(self._hwnd), hwnd_pos, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0040
            )
        except Exception:
            pass

    def set_click_through(self, enabled: bool) -> None:
        self.click_through = enabled
        if not self._hwnd:
            return
        try:
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            ex = ctypes.windll.user32.GetWindowLongW(ctypes.c_void_p(self._hwnd), GWL_EXSTYLE)
            if enabled:
                ex |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            else:
                ex &= ~WS_EX_TRANSPARENT
            ctypes.windll.user32.SetWindowLongW(ctypes.c_void_p(self._hwnd), GWL_EXSTYLE, ex)
        except Exception:
            pass

    def _allocate_fbos(self, width: int, height: int) -> None:
        for obj in (self._scene_fbo, self._scene_tex, self._scene_depth, self._blur_fbo_a, self._blur_tex_a, self._blur_fbo_b, self._blur_tex_b):
            if obj is not None:
                obj.release()
        self._scene_tex = self.ctx.texture((width, height), 4)
        self._scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._scene_depth = self.ctx.depth_renderbuffer((width, height))
        self._scene_fbo = self.ctx.framebuffer(color_attachments=[self._scene_tex], depth_attachment=self._scene_depth)

        bw = max(160, width // 3)
        bh = max(100, height // 3)
        self._blur_tex_a = self.ctx.texture((bw, bh), 4)
        self._blur_tex_a.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._blur_fbo_a = self.ctx.framebuffer(color_attachments=[self._blur_tex_a])

        self._blur_tex_b = self.ctx.texture((bw, bh), 4)
        self._blur_tex_b.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._blur_fbo_b = self.ctx.framebuffer(color_attachments=[self._blur_tex_b])

    def resize(self, width: int, height: int) -> None:
        self.width = max(640, width)
        self.height = max(480, height)
        self.ctx.viewport = (0, 0, self.width, self.height)
        self._allocate_fbos(self.width, self.height)
        self._hud_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self._hud_tex.release()
        self._hud_tex = self.ctx.texture((self.width, self.height), 4)
        self._hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._update_camera()
        self._rebuild_dock_layout()

    def _update_camera(self) -> None:
        self.eye = math3d.orbit_eye(self.cam_yaw, self.cam_pitch, self.cam_dist)
        proj = math3d.perspective(config.CAM_FOV_DEG, self.width / float(self.height), 0.1, 60.0)
        view = math3d.look_at(self.eye, np.array([0.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        self.mvp = proj @ view
        self.inv_vp = np.linalg.inv(self.mvp).astype(np.float32)

    def _rebuild_dock_layout(self) -> None:
        self.dock_items.clear()
        w, h = self.width, self.height

        # Centered inside inner camera reach zone so 1-finger air selection never clips at camera edges
        swatch_r = 19
        swatch_gap = 12
        n_colors = len(config.PALETTE)
        colors_w = n_colors * (swatch_r * 2) + (n_colors - 1) * swatch_gap
        width_ctrl_w = 32 + 6 + 132 + 6 + 32
        row1_w = colors_w + 18 + width_ctrl_w
        row1_cy = int(h * 0.805)

        x = (w - row1_w) // 2
        for i, sw in enumerate(config.PALETTE):
            rect = pygame.Rect(x, row1_cy - swatch_r, swatch_r * 2, swatch_r * 2)
            self.dock_items.append(DockItem(f"color_{i}", "color", rect, sw.name, sw.rgb, sw.is_rainbow, i))
            x += swatch_r * 2 + swatch_gap

        x += 6
        self.dock_items.append(DockItem("width_down", "width", pygame.Rect(x, row1_cy - 17, 32, 34), "W-"))
        x += 38
        self.dock_items.append(DockItem("width_slider", "width_slider", pygame.Rect(x, row1_cy - 17, 132, 34), "Width"))
        x += 138
        self.dock_items.append(DockItem("width_up", "width", pygame.Rect(x, row1_cy - 17, 32, 34), "W+"))

        actions = [
            ("style", "GLASS"),
            ("mode", "RAIN"),
            ("rain_last", "Rain Last"),
            ("sym", "Sym"),
            ("fog", "Fog"),
            ("wind", "Wind"),
            ("endless", "Clouds"),
            ("view", "GLASS"),
            ("cam", "Cam 0"),
            ("train", "Train"),
            ("undo", "Undo"),
            ("clear", "Clear"),
            ("exit", "Exit"),
        ]
        action_w = 56
        action_gap = 6
        row2_w = len(actions) * action_w + (len(actions) - 1) * action_gap
        row2_cy = int(h * 0.885)
        x2 = (w - row2_w) // 2

        for aid, alabel in actions:
            rect = pygame.Rect(x2, row2_cy - 17, action_w, 34)
            self.dock_items.append(DockItem(aid, "action", rect, alabel))
            x2 += action_w + action_gap

    def dock_hit_test(self, px: float, py: float) -> Optional[DockItem]:
        for item in self.dock_items:
            if item.rect.inflate(8, 12).collidepoint(px, py):
                return item
        return None

    def _create_floor_grid(self) -> Tuple[moderngl.Buffer, int]:
        lines = []
        y = config.FLOOR_Y
        half = 7.0
        step = 0.7
        coords = np.arange(-half, half + 0.01, step)
        for v in coords:
            alpha = 0.24 if abs(v) < 0.01 else 0.11
            col = (0.28, 0.78, 1.0, alpha) if abs(v) < 0.01 else (0.35, 0.55, 0.85, alpha)
            lines.extend([(-half, y, v, *col), (half, y, v, *col)])
            lines.extend([(v, y, -half, *col), (v, y, half, *col)])
        arr = np.asarray(lines, dtype=np.float32)
        return self.ctx.buffer(arr.tobytes()), len(arr)

    @staticmethod
    def release_stroke_gpu(stroke: Stroke3D) -> None:
        if stroke.vao_data is not None:
            stroke.vao_data.release()
            stroke.vao_data = None
        if stroke.vbo_data is not None:
            stroke.vbo_data.release()
            stroke.vbo_data = None
        if stroke.ibo_data is not None:
            stroke.ibo_data.release()
            stroke.ibo_data = None
        stroke.index_count = 0

    def _sync_stroke_mesh(self, stroke: Stroke3D) -> None:
        if not stroke.mesh_dirty and stroke.vao_data is not None:
            return
        self.release_stroke_gpu(stroke)
        verts, indices = build_tube_geometry(stroke, sides=8)
        if len(indices) > 0:
            stroke.vbo_data = self.ctx.buffer(verts.tobytes())
            stroke.ibo_data = self.ctx.buffer(indices.tobytes())
            stroke.vao_data = self.ctx.vertex_array(
                self.prog_stroke,
                [(stroke.vbo_data, "3f 3f 3f", "in_pos", "in_nrm", "in_col")],
                stroke.ibo_data,
            )
            stroke.index_count = len(indices)
        stroke.mesh_dirty = False

    def _upload_camera_frame(self, frame_rgb: Optional[np.ndarray], frame_seq: int) -> bool:
        if frame_rgb is None:
            return False
        h, w = frame_rgb.shape[:2]
        if self._cam_tex is None or self._cam_size != (w, h):
            if self._cam_tex is not None:
                self._cam_tex.release()
            self._cam_tex = self.ctx.texture((w, h), 3)
            self._cam_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._cam_size = (w, h)
            self._last_cam_seq = -1
        if frame_seq != self._last_cam_seq:
            self._cam_tex.write(frame_rgb.tobytes())
            self._last_cam_seq = frame_seq
        return True

    def _draw_dynamic_lines(self, verts_rgba: np.ndarray, mode: int = moderngl.LINES, line_width: float = 2.0) -> None:
        if len(verts_rgba) == 0:
            return
        raw = verts_rgba.astype(np.float32).tobytes()
        if len(raw) > self._dyn_line_vbo.size:
            self._dyn_line_vbo.orphan(len(raw) * 2)
        self._dyn_line_vbo.write(raw)
        self.ctx.line_width = line_width
        self._vao_dyn_line.render(mode=mode, vertices=len(verts_rgba))

    def _sphere_wireframe_lines(self, center: np.ndarray, radius: float, rgba: Tuple[float, float, float, float]) -> np.ndarray:
        segs = 28
        ang = np.linspace(0.0, 2.0 * np.pi, segs + 1, dtype=np.float32)
        ca, sa = np.cos(ang) * radius, np.sin(ang) * radius
        pts = []
        for i in range(segs):
            pts.append([center[0] + ca[i], center[1] + sa[i], center[2], *rgba])
            pts.append([center[0] + ca[i + 1], center[1] + sa[i + 1], center[2], *rgba])
            pts.append([center[0] + ca[i], center[1], center[2] + sa[i], *rgba])
            pts.append([center[0] + ca[i + 1], center[1], center[2] + sa[i + 1], *rgba])
            pts.append([center[0], center[1] + ca[i], center[2] + sa[i], *rgba])
            pts.append([center[0], center[1] + ca[i + 1], center[2] + sa[i + 1], *rgba])
        return np.asarray(pts, dtype=np.float32)

    def render(
        self,
        strokes: List[Stroke3D],
        physics: PhysicsWorld,
        snap: HandSnapshot,
        frame_rgb: Optional[np.ndarray],
        frame_seq: int,
        cursor_world: Optional[np.ndarray],
        cursor_px: Tuple[float, float],
        active_gesture: Gesture,
        lasso_px: List[Tuple[float, float]],
        selected_color_idx: int,
        selected_size_idx: int,
        hovered_dock: Optional[DockItem],
        dwell_progress: float,
        fps: float,
        mouse_mode: bool,
        elapsed: float,
        fog_enabled: bool = False,
        fog_amount: float = 0.0,
        fog_mask_u8: Optional[np.ndarray] = None,
        calib_status: Optional[Tuple[str, float, str]] = None,
        style_idx: int = 0,
        symmetry_enabled: bool = False,
        cam_index: int = 0,
        is_blowing: bool = False,
        breath_px: Optional[Tuple[float, float]] = None,
        stroke_radius: float = config.DEFAULT_STROKE_RADIUS,
    ) -> None:
        self._update_camera()
        has_cam = self._upload_camera_frame(frame_rgb, frame_seq)
        view_int = 0 if self.view_mode == "GLASS" else (1 if self.view_mode == "AR" else 2)

        use_fog_pass = fog_amount > 0.005 and self._scene_fbo is not None
        if use_fog_pass:
            self._scene_fbo.use()
            self.ctx.viewport = (0, 0, self.width, self.height)
        else:
            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, self.width, self.height)

        if view_int == 0:
            self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        else:
            self.ctx.clear(0.01, 0.015, 0.035, 1.0, depth=1.0)

        # 1. Background (skipped in GLASS mode so window stays 100% transparent)
        self.ctx.disable(moderngl.DEPTH_TEST)
        if view_int != 0:
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            if has_cam and self._cam_tex is not None:
                self._cam_tex.use(location=0)
            self.prog_bg["u_tex"].value = 0
            self.prog_bg["u_has_cam"].value = 1 if has_cam else 0
            self.prog_bg["u_view_mode"].value = view_int
            self._vao_bg.render()

        mvp_bytes = self.mvp.T.astype(np.float32).tobytes()
        self.prog_line["u_mvp"].write(mvp_bytes)
        self.prog_stroke["u_mvp"].write(mvp_bytes)
        self.prog_stroke["u_eye"].write(self.eye.astype(np.float32).tobytes())
        self.prog_particle["u_mvp"].write(mvp_bytes)
        self.prog_particle["u_scale"].value = float(self.height) * 0.095

        # 2. 3D Floor Grid (premultiplied alpha blend)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self._vao_grid.render(mode=moderngl.LINES, vertices=self._grid_vcount)

        # 3. 3D Volumetric Strokes (Opaque first, then Translucent Glass/Frost strokes)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.depth_mask = True
        for st in strokes:
            self._sync_stroke_mesh(st)
            if st.alpha >= 0.99 and st.vao_data is not None and st.index_count > 0:
                self.prog_stroke["u_alpha"].value = 1.0
                st.vao_data.render()

        self.ctx.depth_mask = False
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        for st in strokes:
            if st.alpha < 0.99 and st.vao_data is not None and st.index_count > 0:
                self.prog_stroke["u_alpha"].value = float(st.alpha)
                st.vao_data.render()

        # 4. Premultiplied Glowing Particles, Rain Streaks, Ripples & Cursor
        self.ctx.depth_mask = False
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA

        rip_lines = physics.build_ripple_lines()
        if len(rip_lines) > 0:
            self._draw_dynamic_lines(rip_lines, mode=moderngl.LINES, line_width=2.0)

        if physics.count > 0:
            n = physics.count
            pos = physics.pos[:n]
            vel = physics.vel[:n]
            col = physics.col[:n]
            life_ratio = np.clip(physics.life[:n] / physics.max_life[:n], 0.0, 1.0)
            size = physics.size[:n]
            kind = physics.kind[:n]

            rain_mask = kind == 0
            if np.any(rain_mask):
                rp = pos[rain_mask]
                rv = vel[rain_mask]
                rc = col[rain_mask]
                ra = np.minimum(1.0, life_ratio[rain_mask] * 1.6)
                tail = rp - rv * 0.036
                nr = len(rp)
                streak_buf = np.empty((nr * 2, 7), dtype=np.float32)
                streak_buf[0::2, 0:3] = rp
                streak_buf[0::2, 3:6] = np.minimum(1.0, rc * 1.15 + 0.2)
                streak_buf[0::2, 6] = ra * 0.95
                streak_buf[1::2, 0:3] = tail
                streak_buf[1::2, 3:6] = rc
                streak_buf[1::2, 6] = ra * 0.15
                self._draw_dynamic_lines(streak_buf, mode=moderngl.LINES, line_width=2.6)

            p_buf = np.empty((n, 8), dtype=np.float32)
            p_buf[:, 0:3] = pos
            p_buf[:, 3:6] = col
            p_buf[:, 6] = np.where(rain_mask, life_ratio * 0.55, life_ratio * 0.95)
            p_buf[:, 7] = np.where(rain_mask, size * 0.65, size * 1.45)
            self._part_vbo.write(p_buf.tobytes())
            self._vao_part.render(mode=moderngl.POINTS, vertices=n)

        if physics.emitters:
            em_pts = []
            for em in physics.emitters:
                fade = 1.0 if physics.endless_clouds else max(0.0, 1.0 - em.age / em.duration)
                step = max(1, len(em.points) // 36)
                pts_s = em.points[::step]
                cols_s = em.colors[::step]
                pulse = 0.42 + 0.18 * math.sin(elapsed * 4.5)
                for p, c in zip(pts_s, cols_s):
                    em_pts.append([p[0], p[1] + 0.04 * math.sin(elapsed * 3.0 + p[0] * 4.0), p[2], c[0], c[1], c[2], fade * pulse, 2.2])
            if em_pts:
                em_arr = np.asarray(em_pts, dtype=np.float32)
                self._part_vbo.write(em_arr.tobytes())
                self._vao_part.render(mode=moderngl.POINTS, vertices=len(em_arr))

        if cursor_world is not None:
            cx, cy, cz = float(cursor_world[0]), float(cursor_world[1]), float(cursor_world[2])
            if active_gesture == Gesture.PALM:
                sph = self._sphere_wireframe_lines(cursor_world, config.ERASER_WORLD_RADIUS, (1.0, 0.38, 0.48, 0.65))
                self._draw_dynamic_lines(sph, mode=moderngl.LINES, line_width=2.0)
            else:
                sw = config.PALETTE[selected_color_idx]
                if sw.is_rainbow:
                    r_c = 0.5 + 0.5 * math.sin(elapsed * 3.0)
                    g_c = 0.5 + 0.5 * math.sin(elapsed * 3.0 + 2.09)
                    b_c = 0.5 + 0.5 * math.sin(elapsed * 3.0 + 4.18)
                else:
                    r_c, g_c, b_c = sw.rgb_norm
                if active_gesture == Gesture.TWO_FINGER:
                    r_c, g_c, b_c = 0.45, 0.95, 1.0

                drop = np.array([
                    [cx, cy, cz, r_c, g_c, b_c, 0.6],
                    [cx, config.FLOOR_Y, cz, r_c, g_c, b_c, 0.14],
                ], dtype=np.float32)
                self._draw_dynamic_lines(drop, mode=moderngl.LINES, line_width=1.6)
                rad = 0.14 if active_gesture == Gesture.PINCH else 0.18
                sph = self._sphere_wireframe_lines(cursor_world, rad, (r_c, g_c, b_c, 0.9))
                self._draw_dynamic_lines(sph, mode=moderngl.LINES, line_width=2.0)

        self.ctx.depth_mask = True

        # 5. Frosted Fog Glass Pass
        if use_fog_pass and fog_mask_u8 is not None:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ctx.disable(moderngl.BLEND)
            bw, bh = self._blur_tex_a.size

            self._blur_fbo_a.use()
            self.ctx.viewport = (0, 0, bw, bh)
            self._scene_tex.use(location=0)
            self.prog_blur["u_tex"].value = 0
            self.prog_blur["u_dir"].value = (1.5 / float(bw), 0.0)
            self._vao_blur.render()

            self._blur_fbo_b.use()
            self._blur_tex_a.use(location=0)
            self.prog_blur["u_dir"].value = (0.0, 1.5 / float(bh))
            self._vao_blur.render()

            self._blur_fbo_a.use()
            self._blur_tex_b.use(location=0)
            self.prog_blur["u_dir"].value = (2.4 / float(bw), 0.0)
            self._vao_blur.render()

            self._blur_fbo_b.use()
            self._blur_tex_a.use(location=0)
            self.prog_blur["u_dir"].value = (0.0, 2.4 / float(bh))
            self._vao_blur.render()

            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, self.width, self.height)
            self._fog_mask_tex.write(fog_mask_u8.tobytes())
            self._scene_tex.use(location=0)
            self._blur_tex_b.use(location=1)
            self._fog_mask_tex.use(location=2)
            self.prog_fog_comp["u_sharp"].value = 0
            self.prog_fog_comp["u_blur"].value = 1
            self.prog_fog_comp["u_mask"].value = 2
            self.prog_fog_comp["u_fog_global"].value = float(fog_amount)
            self.prog_fog_comp["u_time"].value = float(elapsed)
            self.prog_fog_comp["u_view_mode"].value = view_int
            self._vao_fog_comp.render()
            self.ctx.enable(moderngl.BLEND)

        # 6. Glassmorphic HUD Overlay (Premultiplied Alpha Composite)
        self._render_hud(
            snap=snap,
            has_cam=has_cam,
            cursor_px=cursor_px,
            active_gesture=active_gesture,
            lasso_px=lasso_px,
            selected_color_idx=selected_color_idx,
            selected_size_idx=selected_size_idx,
            hovered_dock=hovered_dock,
            dwell_progress=dwell_progress,
            physics=physics,
            stroke_count=len(strokes),
            fps=fps,
            mouse_mode=mouse_mode,
            elapsed=elapsed,
            fog_enabled=fog_enabled,
            calib_status=calib_status,
            style_idx=style_idx,
            symmetry_enabled=symmetry_enabled,
            cam_index=cam_index,
            is_blowing=is_blowing,
            breath_px=breath_px,
            stroke_radius=stroke_radius,
        )

        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        buf_view = self._hud_surface.get_view("0")
        self._hud_tex.write(buf_view)
        self._hud_tex.use(location=0)
        self.prog_hud["u_tex"].value = 0
        self._vao_hud.render()

        pygame.display.flip()

    def _render_hud(
        self,
        snap: HandSnapshot,
        has_cam: bool,
        cursor_px: Tuple[float, float],
        active_gesture: Gesture,
        lasso_px: List[Tuple[float, float]],
        selected_color_idx: int,
        selected_size_idx: int,
        hovered_dock: Optional[DockItem],
        dwell_progress: float,
        physics: PhysicsWorld,
        stroke_count: int,
        fps: float,
        mouse_mode: bool,
        elapsed: float,
        fog_enabled: bool,
        calib_status: Optional[Tuple[str, float, str]],
        style_idx: int = 0,
        symmetry_enabled: bool = False,
        cam_index: int = 0,
        is_blowing: bool = False,
        breath_px: Optional[Tuple[float, float]] = None,
        stroke_radius: float = config.DEFAULT_STROKE_RADIUS,
    ) -> None:
        surf = self._hud_surface
        surf.fill((0, 0, 0, 0))
        w, h = self.width, self.height

        # 1. Lasso Trail
        if len(lasso_px) >= 2:
            pts_i = [(int(p[0]), int(p[1])) for p in lasso_px]
            pygame.draw.lines(surf, (60, 220, 255, 110), False, pts_i, 9)
            pygame.draw.lines(surf, (190, 245, 255, 245), False, pts_i, 3)
            sx, sy = pts_i[0]
            pygame.draw.circle(surf, (100, 245, 255, 160), (sx, sy), 14, 2)
            pygame.draw.circle(surf, (255, 255, 255, 210), (sx, sy), 5)

        # 2. Top-Left Gesture Status Pill
        gesture_meta = {
            Gesture.CURSOR: ("1-FINGER: Move Cursor", (80, 225, 255)),
            Gesture.PINCH: ("PINCH: Writing 3D", (90, 255, 165)),
            Gesture.TWO_FINGER: ("2-FINGER: Circle to Rain!", (185, 145, 255)),
            Gesture.PALM: ("PALM: 3D Eraser & Shield", (255, 110, 125)),
            Gesture.NONE: ("Mouse / Show Hand", (180, 195, 220)),
        }
        g_text, g_col = gesture_meta[active_gesture]
        if is_blowing:
            g_text = "BREATH BLOW: Fogging & Erasing!"
            g_col = (210, 240, 255)
        elif fog_enabled and active_gesture == Gesture.PINCH:
            g_text = "PINCH: Erasing Fog (Writing Clear)"
            g_col = (165, 240, 255)
        elif mouse_mode and active_gesture == Gesture.NONE:
            g_text = "Transparent AirCanvas (Drag=Write, R-Drag=Rain)"
        if fog_enabled and not is_blowing:
            g_text += "  [FOG ON]"

        pill_rect = pygame.Rect(18, 16, 465, 58)
        pygame.draw.rect(surf, (12, 16, 30, 210), pill_rect, border_radius=16)
        pygame.draw.rect(surf, (*g_col, 150), pill_rect, width=1, border_radius=16)
        pygame.draw.circle(surf, g_col, (38, 37), 6)
        lbl = self.font_lg.render(g_text, True, (240, 246, 255))
        surf.blit(lbl, (54, 24))
        style_name = config.BRUSH_STYLES[style_idx].name
        width_mm = int(round((stroke_radius / config.DEFAULT_STROKE_RADIUS) * 10))
        conf_str = f"  |  Conf: {int(snap.confidence * 100)}%" if snap.detected else ""
        sym_str = "  |  SYM" if symmetry_enabled else ""
        stats = self.font_sm.render(
            f"FPS: {fps:.0f}  |  Ink: {style_name} ({width_mm}px)  |  View: {self.view_mode}  |  Strokes: {stroke_count}{sym_str}{conf_str}",
            True,
            (170, 190, 215),
        )
        surf.blit(stats, (30, 50))

        # 3. Top-Right Hand Skeleton & Guide
        if self.show_guide:
            guide_rect = pygame.Rect(w - 295, 16, 277, 158)
            pygame.draw.rect(surf, (12, 16, 30, 210), guide_rect, border_radius=14)
            pygame.draw.rect(surf, (120, 175, 255, 90), guide_rect, width=1, border_radius=14)

            if snap.detected and snap.landmarks is not None:
                box_x, box_y, box_w, box_h = w - 122, 26, 94, 94
                pygame.draw.rect(surf, (20, 28, 48, 200), (box_x, box_y, box_w, box_h), border_radius=10)
                lms = snap.landmarks
                for a, b in HAND_CONNECTIONS:
                    ax = int(box_x + lms[a, 0] * box_w)
                    ay = int(box_y + lms[a, 1] * box_h)
                    bx = int(box_x + lms[b, 0] * box_w)
                    by = int(box_y + lms[b, 1] * box_h)
                    pygame.draw.line(surf, (*g_col, 225), (ax, ay), (bx, by), 2)
                for pt in lms:
                    px_i = int(box_x + pt[0] * box_w)
                    py_i = int(box_y + pt[1] * box_h)
                    pygame.draw.circle(surf, (245, 250, 255), (px_i, py_i), 2)

            lines = [
                ("1 Finger", "Cursor & hover colors"),
                ("Pinch", "Write 3D & clear fog"),
                ("2 Fingers", "Circle -> Rain!"),
                ("Open Palm", "Erase & deflect rain"),
                ("Blow / O", "Create fog & erase text"),
            ]
            ly = 24
            for key_t, desc_t in lines:
                kt = self.font_sm.render(key_t + ":", True, g_col)
                dt_s = self.font_sm.render(desc_t, True, (215, 225, 240))
                surf.blit(kt, (w - 283, ly))
                surf.blit(dt_s, (w - 283 + kt.get_width() + 5, ly))
                ly += 24
            if not has_cam:
                warn = self.font_sm.render("No camera: mouse controls active", True, (255, 200, 110))
                surf.blit(warn, (w - 283, 148))

        # 4. Calibration Wizard Card
        if calib_status is not None:
            title_s, prog_f, sub_s = calib_status
            card = pygame.Rect(w // 2 - 240, 96, 480, 112)
            pygame.draw.rect(surf, (12, 18, 36, 236), card, border_radius=18)
            pygame.draw.rect(surf, (95, 235, 255, 210), card, width=2, border_radius=18)
            t_surf = self.font_xl.render(title_s, True, (245, 252, 255))
            surf.blit(t_surf, t_surf.get_rect(center=(w // 2, 128)))
            s_surf = self.font_md.render(sub_s, True, (175, 225, 255))
            surf.blit(s_surf, s_surf.get_rect(center=(w // 2, 158)))
            bar_bg = pygame.Rect(w // 2 - 190, 182, 380, 12)
            pygame.draw.rect(surf, (35, 48, 76), bar_bg, border_radius=6)
            bar_fg = pygame.Rect(w // 2 - 190, 182, int(380 * max(0.0, min(1.0, prog_f))), 12)
            pygame.draw.rect(surf, (80, 245, 205), bar_fg, border_radius=6)

        # 5. Camera-Safe Centered Color & Tool Dock
        if self.dock_items:
            min_x = min(it.rect.left for it in self.dock_items) - 18
            max_x = max(it.rect.right for it in self.dock_items) + 18
            min_y = min(it.rect.top for it in self.dock_items) - 14
            max_y = max(it.rect.bottom for it in self.dock_items) + 14
            dock_rect = pygame.Rect(min_x, min_y, max_x - min_x, max_y - min_y)
            pygame.draw.rect(surf, (10, 14, 28, 218), dock_rect, border_radius=24)
            pygame.draw.rect(surf, (130, 190, 255, 115), dock_rect, width=1, border_radius=24)

            for item in self.dock_items:
                is_hov = hovered_dock is not None and hovered_dock.id == item.id
                if item.kind == "color":
                    cx, cy = item.rect.center
                    rad = item.rect.width // 2 - 2
                    if item.is_rainbow:
                        for seg in range(6):
                            ang0 = seg * math.pi / 3.0 + elapsed * 1.4
                            rc = int(127 + 127 * math.sin(ang0))
                            gc = int(127 + 127 * math.sin(ang0 + 2.09))
                            bc = int(127 + 127 * math.sin(ang0 + 4.18))
                            pygame.draw.circle(surf, (rc, gc, bc), (cx + int(math.cos(ang0) * 4), cy + int(math.sin(ang0) * 4)), rad - 5)
                        pygame.draw.circle(surf, (255, 255, 255), (cx, cy), rad, 2)
                    else:
                        pygame.draw.circle(surf, item.color, (cx, cy), rad)

                    if item.value == selected_color_idx:
                        pygame.draw.circle(surf, (255, 255, 255), (cx, cy), rad + 4, 3)
                    elif is_hov:
                        pygame.draw.circle(surf, (210, 235, 255), (cx, cy), rad + 3, 2)

                    if is_hov and dwell_progress > 0.02:
                        arc_rect = pygame.Rect(cx - rad - 6, cy - rad - 6, (rad + 6) * 2, (rad + 6) * 2)
                        pygame.draw.arc(surf, (90, 245, 255), arc_rect, math.pi * 0.5, math.pi * 0.5 + 2.0 * math.pi * min(1.0, dwell_progress), 4)

                elif item.kind == "width":
                    bg = (40, 56, 92, 210) if is_hov else (30, 40, 66, 200)
                    pygame.draw.rect(surf, bg, item.rect, border_radius=9)
                    pygame.draw.rect(surf, (165, 225, 255, 220 if is_hov else 80), item.rect, width=2 if is_hov else 1, border_radius=9)
                    txt = self.font_md.render("-" if item.id == "width_down" else "+", True, (250, 252, 255))
                    surf.blit(txt, txt.get_rect(center=item.rect.center))
                    if is_hov and dwell_progress > 0.02:
                        fill_w = int(item.rect.width * min(1.0, dwell_progress))
                        pygame.draw.rect(surf, (90, 245, 255, 195), (item.rect.x, item.rect.bottom - 4, fill_w, 4), border_radius=2)

                elif item.kind == "width_slider":
                    pygame.draw.rect(surf, (24, 34, 58, 210), item.rect, border_radius=10)
                    pygame.draw.rect(surf, (165, 225, 255, 215 if is_hov else 85), item.rect, width=2 if is_hov else 1, border_radius=10)
                    t_norm = (stroke_radius - config.MIN_STROKE_RADIUS) / max(1e-4, config.MAX_STROKE_RADIUS - config.MIN_STROKE_RADIUS)
                    t_norm = max(0.0, min(1.0, t_norm))
                    pad_x = 10
                    track_y = item.rect.centery + 5
                    track_w = item.rect.width - pad_x * 2
                    pygame.draw.line(surf, (70, 95, 135), (item.rect.x + pad_x, track_y), (item.rect.right - pad_x, track_y), 4)
                    knob_x = int(item.rect.x + pad_x + t_norm * track_w)
                    pygame.draw.line(surf, (80, 225, 255), (item.rect.x + pad_x, track_y), (knob_x, track_y), 4)
                    dot_r = int(2 + t_norm * 8)
                    pygame.draw.circle(surf, (240, 250, 255), (knob_x, track_y), max(4, dot_r // 2 + 2))
                    # Top live stencil thickness preview dot + size tier label
                    sw_col = config.PALETTE[selected_color_idx].rgb
                    pygame.draw.circle(surf, sw_col, (item.rect.x + 14, item.rect.y + 9), max(2, min(8, dot_r)))
                    tier = "XS" if t_norm < 0.15 else ("S" if t_norm < 0.35 else ("M" if t_norm < 0.58 else ("L" if t_norm < 0.80 else "XL")))
                    w_txt = self.font_sm.render(f"Size:{tier} ({int(round((stroke_radius / config.DEFAULT_STROKE_RADIUS) * 10))})", True, (220, 235, 255))
                    surf.blit(w_txt, (item.rect.x + 25, item.rect.y + 1))

                elif item.kind == "action":
                    label = item.label
                    is_on = False
                    if item.id == "style":
                        label = config.BRUSH_STYLES[style_idx].name
                        is_on = True
                    elif item.id == "mode":
                        label = physics.physics_mode
                        is_on = True
                    elif item.id == "sym":
                        is_on = symmetry_enabled
                    elif item.id == "fog":
                        is_on = fog_enabled
                    elif item.id == "wind":
                        is_on = physics.wind_enabled
                    elif item.id == "endless":
                        is_on = physics.endless_clouds
                    elif item.id == "view":
                        label = self.view_mode
                        is_on = True
                    elif item.id == "cam":
                        label = f"Cam {cam_index}"
                        is_on = has_cam
                    elif item.id == "train":
                        is_on = calib_status is not None

                    if item.id == "exit":
                        bg = (180, 52, 72, 200)
                    else:
                        bg = (68, 140, 245, 195) if is_on else (32, 42, 68, 200)
                    pygame.draw.rect(surf, bg, item.rect, border_radius=10)
                    pygame.draw.rect(surf, (165, 225, 255, 225 if is_hov else 85), item.rect, width=2 if is_hov else 1, border_radius=10)
                    txt = self.font_sm.render(label, True, (245, 250, 255))
                    surf.blit(txt, txt.get_rect(center=item.rect.center))
                    if is_hov and dwell_progress > 0.02:
                        fill_w = int(item.rect.width * min(1.0, dwell_progress))
                        pygame.draw.rect(surf, (90, 245, 255, 200), (item.rect.x, item.rect.bottom - 4, fill_w, 4), border_radius=2)

        # 6. Crisp 2D Cursor Ring & Breath Ring
        if is_blowing and breath_px is not None:
            bx, by = int(breath_px[0]), int(breath_px[1])
            r_pulse = int(38 + 18 * math.sin(elapsed * 9.0))
            pygame.draw.circle(surf, (220, 242, 255, 110), (bx, by), r_pulse, 2)
        cpx, cpy = int(cursor_px[0]), int(cursor_px[1])
        if 0 <= cpx <= w and 0 <= cpy <= h:
            if active_gesture == Gesture.PALM:
                pygame.draw.circle(surf, (255, 110, 125, 195), (cpx, cpy), 72, 2)
                pygame.draw.circle(surf, (255, 140, 155, 45), (cpx, cpy), 72)
            elif fog_enabled:
                carve_r = int(max(10, min(95, (stroke_radius / config.DEFAULT_STROKE_RADIUS) * 28)))
                pygame.draw.circle(surf, (215, 245, 255, 175), (cpx, cpy), carve_r, 1)
            pygame.draw.circle(surf, (*g_col, 235), (cpx, cpy), 9, 2)
            pygame.draw.circle(surf, (255, 255, 255, 245), (cpx, cpy), 3)
            if hovered_dock is not None and dwell_progress > 0.02:
                arc_r = pygame.Rect(cpx - 16, cpy - 16, 32, 32)
                pygame.draw.arc(surf, (90, 245, 255), arc_r, math.pi * 0.5, math.pi * 0.5 + 2.0 * math.pi * min(1.0, dwell_progress), 3)
