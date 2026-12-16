"""Vectorized NumPy 3D Physics Engine: Rain, Stroke Collisions, Hand Forces, Ripples & Emitters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

import config


@dataclass
class Stroke3D:
    stroke_id: int
    points: List[np.ndarray] = field(default_factory=list)
    colors: List[np.ndarray] = field(default_factory=list)
    radius: float = 0.072
    alpha: float = 0.56
    style_name: str = "GLASS"
    is_rainbow: bool = False
    mesh_dirty: bool = True
    # Cached GPU buffers managed by renderer
    vbo_data: object = None
    ibo_data: object = None
    vao_data: object = None
    index_count: int = 0


@dataclass
class RainEmitter:
    """Floating silhouette emitter left behind when a 2-finger circle turns a drawing into rain."""
    points: np.ndarray   # (M, 3)
    colors: np.ndarray   # (M, 3)
    age: float = 0.0
    duration: float = 8.0
    rate_hz: float = 75.0
    accum: float = 0.0
    mode: str = "RAIN"


class PhysicsWorld:
    """High-speed vectorized 3D particle & collision simulation."""

    def __init__(self, max_particles: int = config.MAX_PARTICLES) -> None:
        self.max_p = max_particles
        self.count = 0

        # Particle arrays (allocated once for zero-GC 60fps performance)
        self.pos = np.zeros((max_particles, 3), dtype=np.float32)
        self.vel = np.zeros((max_particles, 3), dtype=np.float32)
        self.col = np.zeros((max_particles, 3), dtype=np.float32)
        self.life = np.zeros(max_particles, dtype=np.float32)
        self.max_life = np.ones(max_particles, dtype=np.float32)
        self.size = np.ones(max_particles, dtype=np.float32)
        self.kind = np.zeros(max_particles, dtype=np.int32)  # 0=rain, 1=splash, 2=snow, 3=orb, 4=spark

        # Floor ripples: [x, z, age, max_age, r, g, b]
        self.ripples = np.zeros((config.MAX_RIPPLES, 7), dtype=np.float32)
        self.ripple_count = 0

        # Active silhouette emitters
        self.emitters: List[RainEmitter] = []
        self.endless_clouds = False
        self.wind_enabled = False
        self.physics_mode = "RAIN"

        # Packed stroke collision segments
        self._seg_a = np.zeros((0, 3), dtype=np.float32)
        self._seg_b = np.zeros((0, 3), dtype=np.float32)
        self._seg_r = np.zeros(0, dtype=np.float32)
        self._seg_dir = np.zeros((0, 3), dtype=np.float32)

        self._rng = np.random.default_rng(42)
        self._time = 0.0

        # Precomputed unit circle for vectorized floor ripples
        segs = 20
        ang = np.linspace(0.0, 2.0 * np.pi, segs + 1, dtype=np.float32)
        self._rip_ca0 = np.cos(ang[:-1])
        self._rip_sa0 = np.sin(ang[:-1])
        self._rip_ca1 = np.cos(ang[1:])
        self._rip_sa1 = np.sin(ang[1:])

    def build_ripple_lines(self) -> np.ndarray:
        """Vectorized generation of expanding 3D floor ripple rings."""
        rc = self.ripple_count
        if rc == 0:
            return np.zeros((0, 7), dtype=np.float32)
        r = self.ripples[:rc]
        t = r[:, 2:3] / np.maximum(r[:, 3:4], 1e-4)
        rad = 0.06 + t * 0.48
        alpha = (1.0 - t) * 0.78

        rx = r[:, 0:1]
        rz = r[:, 1:2]
        x0 = rx + rad * self._rip_ca0[None, :]
        z0 = rz + rad * self._rip_sa0[None, :]
        x1 = rx + rad * self._rip_ca1[None, :]
        z1 = rz + rad * self._rip_sa1[None, :]

        segs = len(self._rip_ca0)
        y = np.full((rc, segs), config.FLOOR_Y + 0.015, dtype=np.float32)
        cr = np.broadcast_to(r[:, 4:5], (rc, segs))
        cg = np.broadcast_to(r[:, 5:6], (rc, segs))
        cb = np.broadcast_to(r[:, 6:7], (rc, segs))
        ca = np.broadcast_to(alpha, (rc, segs))

        out = np.empty((rc, segs * 2, 7), dtype=np.float32)
        out[:, 0::2, 0] = x0
        out[:, 0::2, 1] = y
        out[:, 0::2, 2] = z0
        out[:, 0::2, 3] = cr
        out[:, 0::2, 4] = cg
        out[:, 0::2, 5] = cb
        out[:, 0::2, 6] = ca
        out[:, 1::2, 0] = x1
        out[:, 1::2, 1] = y
        out[:, 1::2, 2] = z1
        out[:, 1::2, 3] = cr
        out[:, 1::2, 4] = cg
        out[:, 1::2, 5] = cb
        out[:, 1::2, 6] = ca
        return out.reshape(-1, 7)

    def clear_all(self) -> None:
        self.count = 0
        self.ripple_count = 0
        self.emitters.clear()
        self._seg_a = np.zeros((0, 3), dtype=np.float32)
        self._seg_b = np.zeros((0, 3), dtype=np.float32)
        self._seg_r = np.zeros(0, dtype=np.float32)

    def rebuild_colliders(self, strokes: List[Stroke3D]) -> None:
        """Pack all solid 3D stroke segments for fast vectorized collision checks."""
        segs_a = []
        segs_b = []
        segs_r = []
        for st in strokes:
            n = len(st.points)
            if n < 2:
                continue
            pts = np.asarray(st.points, dtype=np.float32)
            # Subsample dense segments slightly for ultra-fast collision
            step = 2 if n > 40 else 1
            pts_sub = pts[::step]
            if len(pts_sub) < 2:
                pts_sub = pts
            segs_a.append(pts_sub[:-1])
            segs_b.append(pts_sub[1:])
            segs_r.append(np.full(len(pts_sub) - 1, st.radius + 0.045, dtype=np.float32))

        if segs_a:
            self._seg_a = np.concatenate(segs_a, axis=0)
            self._seg_b = np.concatenate(segs_b, axis=0)
            self._seg_r = np.concatenate(segs_r, axis=0)
            seg_vec = self._seg_b - self._seg_a
            seg_len = np.maximum(np.linalg.norm(seg_vec, axis=1, keepdims=True), 1e-5)
            self._seg_dir = seg_vec / seg_len
        else:
            self._seg_a = np.zeros((0, 3), dtype=np.float32)
            self._seg_b = np.zeros((0, 3), dtype=np.float32)
            self._seg_r = np.zeros(0, dtype=np.float32)
            self._seg_dir = np.zeros((0, 3), dtype=np.float32)

    def spawn_particles(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        colors: np.ndarray,
        lifetimes: np.ndarray,
        sizes: np.ndarray,
        kinds: np.ndarray,
    ) -> None:
        n_new = len(positions)
        if n_new == 0:
            return
        avail = self.max_p - self.count
        if n_new > avail:
            # Drop oldest particles smoothly if pool is full
            drop = min(self.count, n_new - avail)
            if drop > 0 and self.count > drop:
                keep = self.count - drop
                self.pos[:keep] = self.pos[drop:self.count]
                self.vel[:keep] = self.vel[drop:self.count]
                self.col[:keep] = self.col[drop:self.count]
                self.life[:keep] = self.life[drop:self.count]
                self.max_life[:keep] = self.max_life[drop:self.count]
                self.size[:keep] = self.size[drop:self.count]
                self.kind[:keep] = self.kind[drop:self.count]
                self.count = keep
            avail = self.max_p - self.count
            if n_new > avail:
                n_new = avail
        if n_new <= 0:
            return
        s = self.count
        e = s + n_new
        self.pos[s:e] = positions[:n_new]
        self.vel[s:e] = velocities[:n_new]
        self.col[s:e] = colors[:n_new]
        self.life[s:e] = lifetimes[:n_new]
        self.max_life[s:e] = np.maximum(lifetimes[:n_new], 0.05)
        self.size[s:e] = sizes[:n_new]
        self.kind[s:e] = kinds[:n_new]
        self.count = e

    def spawn_ripple(self, x: float, z: float, rgb: Tuple[float, float, float]) -> None:
        if self.ripple_count >= config.MAX_RIPPLES:
            self.ripples[:-1] = self.ripples[1:]
            self.ripple_count = config.MAX_RIPPLES - 1
        idx = self.ripple_count
        self.ripples[idx] = [x, z, 0.0, 0.72, rgb[0], rgb[1], rgb[2]]
        self.ripple_count += 1

    def rainify_strokes(self, target_strokes: List[Stroke3D], mode: str | None = None) -> int:
        """Turn captured 3D strokes into playful falling rain/particles + lingering silhouette emitter."""
        if not target_strokes:
            return 0
        active_mode = mode or self.physics_mode
        kind_map = {"RAIN": 0, "SNOW": 2, "ORBS": 3, "SPARKS": 4, "PETALS": 5, "FIREWORKS": 6}
        p_kind = kind_map.get(active_mode, 0)

        total_spawned = 0
        for st in target_strokes:
            if not st.points:
                continue
            pts = np.asarray(st.points, dtype=np.float32)
            cols = np.asarray(st.colors, dtype=np.float32)

            # Densify stroke points so the dissolved drawing turns into lush rain
            dense_pts = [pts]
            dense_cols = [cols]
            for _ in range(3):
                jitter = self._rng.normal(0.0, st.radius * 0.85, size=pts.shape).astype(np.float32)
                dense_pts.append(pts + jitter)
                dense_cols.append(cols)
            all_pts = np.concatenate(dense_pts, axis=0)
            all_cols = np.concatenate(dense_cols, axis=0)
            n = len(all_pts)

            if p_kind == 0:  # Rain
                vx = self._rng.normal(0.0, 0.25, size=n).astype(np.float32)
                vy = self._rng.uniform(-1.6, -0.3, size=n).astype(np.float32)
                vz = self._rng.normal(0.0, 0.25, size=n).astype(np.float32)
                life = self._rng.uniform(2.6, 4.4, size=n).astype(np.float32)
                sizes = self._rng.uniform(0.85, 1.55, size=n).astype(np.float32)
            elif p_kind == 2:  # Snow
                vx = self._rng.normal(0.0, 0.45, size=n).astype(np.float32)
                vy = self._rng.uniform(-0.6, 0.2, size=n).astype(np.float32)
                vz = self._rng.normal(0.0, 0.45, size=n).astype(np.float32)
                life = self._rng.uniform(4.0, 6.5, size=n).astype(np.float32)
                sizes = self._rng.uniform(1.0, 1.8, size=n).astype(np.float32)
            elif p_kind == 3:  # Zero-G Orbs
                vx = self._rng.normal(0.0, 0.85, size=n).astype(np.float32)
                vy = self._rng.uniform(0.1, 1.1, size=n).astype(np.float32)
                vz = self._rng.normal(0.0, 0.85, size=n).astype(np.float32)
                life = self._rng.uniform(4.5, 7.5, size=n).astype(np.float32)
                sizes = self._rng.uniform(1.3, 2.3, size=n).astype(np.float32)
            elif p_kind == 5:  # Petals
                vx = self._rng.normal(0.0, 0.75, size=n).astype(np.float32)
                vy = self._rng.uniform(-0.35, 0.45, size=n).astype(np.float32)
                vz = self._rng.normal(0.0, 0.75, size=n).astype(np.float32)
                life = self._rng.uniform(4.2, 6.8, size=n).astype(np.float32)
                sizes = self._rng.uniform(1.2, 2.1, size=n).astype(np.float32)
            elif p_kind == 6:  # Fireworks burst!
                dirs = self._rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
                dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-4)
                spd = self._rng.uniform(1.8, 4.4, size=(n, 1)).astype(np.float32)
                burst = dirs * spd
                vx, vy, vz = burst[:, 0], burst[:, 1] + 1.8, burst[:, 2]
                life = self._rng.uniform(1.4, 2.8, size=n).astype(np.float32)
                sizes = self._rng.uniform(1.0, 1.9, size=n).astype(np.float32)
            else:  # Sparks
                vx = self._rng.normal(0.0, 1.8, size=n).astype(np.float32)
                vy = self._rng.uniform(0.4, 2.4, size=n).astype(np.float32)
                vz = self._rng.normal(0.0, 1.8, size=n).astype(np.float32)
                life = self._rng.uniform(2.2, 4.0, size=n).astype(np.float32)
                sizes = self._rng.uniform(0.9, 1.7, size=n).astype(np.float32)

            vels = np.stack([vx, vy, vz], axis=1)
            kinds = np.full(n, p_kind, dtype=np.int32)
            self.spawn_particles(all_pts, vels, all_cols, life, sizes, kinds)
            total_spawned += n

            # Add lingering rain-cloud silhouette emitter
            if len(self.emitters) >= config.MAX_EMITTERS:
                self.emitters.pop(0)
            self.emitters.append(
                RainEmitter(
                    points=pts.copy(),
                    colors=cols.copy(),
                    duration=8.5,
                    rate_hz=min(110.0, max(35.0, len(pts) * 1.6)),
                    mode=active_mode,
                )
            )

        return total_spawned

    def spawn_erase_burst(self, pos: np.ndarray, color: np.ndarray, count: int = 12) -> None:
        pts = np.repeat(pos[None, :], count, axis=0) + self._rng.normal(0.0, 0.08, (count, 3)).astype(np.float32)
        vels = self._rng.normal(0.0, 1.4, (count, 3)).astype(np.float32)
        vels[:, 1] += 0.6
        cols = np.repeat(color[None, :], count, axis=0)
        life = self._rng.uniform(0.35, 0.75, size=count).astype(np.float32)
        sizes = self._rng.uniform(0.7, 1.3, size=count).astype(np.float32)
        kinds = np.ones(count, dtype=np.int32)
        self.spawn_particles(pts, vels, cols, life, sizes, kinds)

    def spawn_write_spark(self, pos: np.ndarray, color: np.ndarray) -> None:
        pts = pos[None, :] + self._rng.normal(0.0, 0.03, (2, 3)).astype(np.float32)
        vels = self._rng.normal(0.0, 0.45, (2, 3)).astype(np.float32)
        cols = np.repeat(color[None, :], 2, axis=0)
        life = np.array([0.28, 0.38], dtype=np.float32)
        sizes = np.array([0.75, 0.95], dtype=np.float32)
        kinds = np.ones(2, dtype=np.int32)
        self.spawn_particles(pts, vels, cols, life, sizes, kinds)

    def step(
        self,
        dt: float,
        hand_pos: np.ndarray | None,
        hand_vel: np.ndarray | None,
        hand_mode: str,
    ) -> int:
        """Advance all emitters, particles, collisions, hand forces, and floor ripples."""
        dt = min(dt, 0.04)
        self._time += dt
        splash_sound_hits = 0

        # 1. Step lingering silhouette rain emitters
        alive_emitters: List[RainEmitter] = []
        kind_map = {"RAIN": 0, "SNOW": 2, "ORBS": 3, "SPARKS": 4, "PETALS": 5, "FIREWORKS": 6}
        for em in self.emitters:
            em.age += dt
            if (not self.endless_clouds) and em.age >= em.duration:
                continue
            alive_emitters.append(em)
            em.accum += dt * em.rate_hz
            n_emit = int(em.accum)
            if n_emit > 0 and len(em.points) > 0:
                em.accum -= n_emit
                idx = self._rng.integers(0, len(em.points), size=n_emit)
                pts = em.points[idx] + self._rng.normal(0.0, 0.07, (n_emit, 3)).astype(np.float32)
                cols = em.colors[idx]
                k = kind_map.get(em.mode, 0)
                if k == 0:
                    vels = np.column_stack([
                        self._rng.normal(0.0, 0.16, n_emit),
                        self._rng.uniform(-1.4, -0.4, n_emit),
                        self._rng.normal(0.0, 0.16, n_emit),
                    ]).astype(np.float32)
                    life = self._rng.uniform(2.2, 3.6, n_emit).astype(np.float32)
                elif k == 2:
                    vels = np.column_stack([
                        self._rng.normal(0.0, 0.35, n_emit),
                        self._rng.uniform(-0.5, 0.0, n_emit),
                        self._rng.normal(0.0, 0.35, n_emit),
                    ]).astype(np.float32)
                    life = self._rng.uniform(3.5, 5.5, n_emit).astype(np.float32)
                elif k == 3:
                    vels = self._rng.normal(0.0, 0.65, (n_emit, 3)).astype(np.float32)
                    vels[:, 1] += 0.4
                    life = self._rng.uniform(3.5, 5.5, n_emit).astype(np.float32)
                elif k == 5:
                    vels = np.column_stack([
                        self._rng.normal(0.0, 0.55, n_emit),
                        self._rng.uniform(-0.35, 0.25, n_emit),
                        self._rng.normal(0.0, 0.55, n_emit),
                    ]).astype(np.float32)
                    life = self._rng.uniform(3.8, 5.8, n_emit).astype(np.float32)
                elif k == 6:
                    vels = self._rng.normal(0.0, 2.2, (n_emit, 3)).astype(np.float32)
                    vels[:, 1] += 1.5
                    life = self._rng.uniform(1.2, 2.4, n_emit).astype(np.float32)
                else:
                    vels = self._rng.normal(0.0, 1.3, (n_emit, 3)).astype(np.float32)
                    life = self._rng.uniform(1.8, 3.0, n_emit).astype(np.float32)
                sizes = self._rng.uniform(0.85, 1.45, n_emit).astype(np.float32)
                kinds = np.full(n_emit, k, dtype=np.int32)
                self.spawn_particles(pts, vels, cols, life, sizes, kinds)
        self.emitters = alive_emitters

        # 2. Step floor ripples
        if self.ripple_count > 0:
            r_active = self.ripples[:self.ripple_count]
            r_active[:, 2] += dt
            keep_r = r_active[:, 2] < r_active[:, 3]
            kept = r_active[keep_r]
            self.ripple_count = len(kept)
            if self.ripple_count > 0:
                self.ripples[:self.ripple_count] = kept

        if self.count == 0:
            return 0

        # 3. Vectorized particle integration
        n = self.count
        pos = self.pos[:n]
        vel = self.vel[:n]
        col = self.col[:n]
        life = self.life[:n]
        kind = self.kind[:n]

        life -= dt

        # Per-kind acceleration
        is_rain = kind == 0
        is_splash = kind == 1
        is_snow = kind == 2
        is_orb = kind == 3
        is_spark = kind == 4
        is_petal = kind == 5
        is_firework = kind == 6

        if np.any(is_rain):
            turb_x = np.sin(self._time * 2.1 + pos[is_rain, 1] * 1.9 + pos[is_rain, 2] * 1.3) * 0.45
            turb_z = np.cos(self._time * 1.8 + pos[is_rain, 0] * 1.7 + pos[is_rain, 1] * 1.5) * 0.45
            vel[is_rain, 0] += turb_x * dt
            vel[is_rain, 2] += turb_z * dt
            vel[is_rain, 1] += config.GRAVITY_RAIN * dt
            vel[is_rain] *= (1.0 - 0.22 * dt)
        if np.any(is_splash):
            vel[is_splash, 1] += config.GRAVITY_RAIN * 0.85 * dt
            vel[is_splash] *= (1.0 - 1.45 * dt)
        if np.any(is_snow):
            vel[is_snow, 1] += config.GRAVITY_SNOW * dt
            sway_x = np.sin(self._time * 2.7 + pos[is_snow, 1] * 2.2 + pos[is_snow, 2]) * 1.6
            sway_z = np.cos(self._time * 2.2 + pos[is_snow, 0] * 1.9) * 1.2
            vel[is_snow, 0] += sway_x * dt
            vel[is_snow, 2] += sway_z * dt
            vel[is_snow] *= (1.0 - 1.3 * dt)
        if np.any(is_orb):
            vel[is_orb, 1] += np.sin(self._time * 1.8 + pos[is_orb, 0] + pos[is_orb, 2]) * 1.4 * dt
            vel[is_orb, 0] += np.cos(self._time * 1.4 + pos[is_orb, 1] * 1.6) * 0.9 * dt
            vel[is_orb] *= (1.0 - 0.55 * dt)
        if np.any(is_spark):
            vel[is_spark, 0] += -pos[is_spark, 2] * 1.4 * dt
            vel[is_spark, 2] += pos[is_spark, 0] * 1.4 * dt
            vel[is_spark, 1] += np.sin(self._time * 4.2 + pos[is_spark, 0] * 3.0) * 1.8 * dt
            vel[is_spark] *= (1.0 - 0.85 * dt)
        if np.any(is_petal):
            vel[is_petal, 1] += -1.05 * dt + np.sin(self._time * 3.8 + pos[is_petal, 0] * 3.5) * 0.75 * dt
            vel[is_petal, 0] += np.cos(self._time * 2.9 + pos[is_petal, 1] * 2.5) * 2.4 * dt
            vel[is_petal, 2] += np.sin(self._time * 2.4 + pos[is_petal, 0] * 2.1) * 1.8 * dt
            vel[is_petal] *= (1.0 - 1.6 * dt)
        if np.any(is_firework):
            vel[is_firework, 1] += -4.2 * dt
            vel[is_firework] *= (1.0 - 1.15 * dt)

        # Optional global breeze
        if self.wind_enabled:
            gust = 2.6 + 1.4 * np.sin(self._time * 1.4)
            vel[:, 0] += gust * dt

        # 4. Real-time Hand Interaction Forces (Playful!)
        if hand_pos is not None:
            diff = pos - hand_pos[None, :]
            dist_sq = np.sum(diff * diff, axis=1)

            if hand_mode == "PALM":
                # Open palm acts as an invisible 3D Umbrella / Wind Shield!
                shield_r = 1.25
                hit = dist_sq < (shield_r * shield_r)
                if np.any(hit):
                    d = np.sqrt(np.maximum(dist_sq[hit], 1e-5))[:, None]
                    nrm = diff[hit] / d
                    pos[hit] = hand_pos[None, :] + nrm * (shield_r + 0.02)
                    # Bounce + add hand swipe velocity
                    vn = np.sum(vel[hit] * nrm, axis=1, keepdims=True)
                    vel[hit] = vel[hit] - 1.65 * np.minimum(vn, 0.0) * nrm
                    if hand_vel is not None:
                        vel[hit] += hand_vel[None, :] * 0.55
                    vel[hit, 1] += 0.45
            elif hand_mode in ("CURSOR", "TWO_FINGER"):
                # 1 finger / 2 fingers creates playful swirl & splash wake through rain
                wand_r = 0.85
                hit = dist_sq < (wand_r * wand_r)
                if np.any(hit):
                    d = np.sqrt(np.maximum(dist_sq[hit], 1e-4))
                    falloff = (1.0 - d / wand_r)[:, None]
                    nrm = diff[hit] / d[:, None]
                    # Tangential swirl + outward push
                    tang = np.column_stack([-nrm[:, 2], np.full(len(d), 0.35, dtype=np.float32), nrm[:, 0]])
                    vel[hit] += (nrm * 6.5 + tang * 4.5) * falloff * dt
                    if hand_vel is not None:
                        vel[hit] += hand_vel[None, :] * (0.85 * falloff)
            elif hand_mode == "PINCH":
                # Subtle playful attraction near pinch
                mag_r = 1.1
                hit = (dist_sq < (mag_r * mag_r)) & (dist_sq > 0.02)
                if np.any(hit):
                    d = np.sqrt(dist_sq[hit])[:, None]
                    vel[hit] -= (diff[hit] / d) * (3.2 * dt)

        # 2-substep integration & swept stroke collisions so fast drops never tunnel through strokes
        substeps = 2
        dt_sub = dt * 0.5
        pending_splashes: List[tuple] = []

        for _sub in range(substeps):
            pos += vel * dt_sub

            # Zero-G Orbs soft 3D bounds containment
            if np.any(is_orb):
                orb_idx = np.flatnonzero(is_orb)
                ox = pos[orb_idx, 0]
                oy = pos[orb_idx, 1]
                oz = pos[orb_idx, 2]
                vel[orb_idx[ox > 4.6], 0] *= -0.8
                vel[orb_idx[ox < -4.6], 0] *= -0.8
                vel[orb_idx[oy > 3.1], 1] *= -0.8
                vel[orb_idx[oz > 3.0], 2] *= -0.8
                vel[orb_idx[oz < -3.0], 2] *= -0.8
                pos[orb_idx, 0] = np.clip(ox, -4.6, 4.6)
                pos[orb_idx, 1] = np.minimum(oy, 3.1)
                pos[orb_idx, 2] = np.clip(oz, -3.0, 3.0)

            # Solid 3D Stroke Segment Collisions
            if len(self._seg_a) > 0:
                collidable = np.flatnonzero((kind != 1) & (vel[:, 1] < 2.8))
                if len(collidable) > 0:
                    if len(collidable) > 1400:
                        collidable = collidable[:1400]
                    p_sub = pos[collidable]
                    a = self._seg_a
                    ab = self._seg_b - a
                    ab_len_sq = np.maximum(np.sum(ab * ab, axis=1), 1e-6)

                    chunk_s = 128
                    hit_mask = np.zeros(len(collidable), dtype=bool)
                    hit_nrm = np.zeros((len(collidable), 3), dtype=np.float32)

                    for s0 in range(0, len(a), chunk_s):
                        s1 = min(len(a), s0 + chunk_s)
                        ap = p_sub[:, None, :] - a[None, s0:s1, :]
                        t = np.sum(ap * ab[None, s0:s1, :], axis=2) / ab_len_sq[None, s0:s1]
                        t = np.clip(t, 0.0, 1.0)
                        closest = a[None, s0:s1, :] + t[:, :, None] * ab[None, s0:s1, :]
                        delta = p_sub[:, None, :] - closest
                        d2 = np.sum(delta * delta, axis=2)
                        rad = self._seg_r[None, s0:s1]
                        coll = d2 < (rad * rad)
                        if np.any(coll):
                            any_p = np.any(coll, axis=1)
                            p_idx = np.flatnonzero(any_p)
                            for pi in p_idx:
                                si = int(np.argmax(coll[pi]))
                                vec = delta[pi, si]
                                dist = float(np.linalg.norm(vec))
                                nrm = vec / max(dist, 1e-4)
                                hit_mask[pi] = True
                                hit_nrm[pi] = nrm
                                p_sub[pi] = closest[pi, si] + nrm * (rad[0, si] + 0.015)

                    if np.any(hit_mask):
                        hi = collidable[hit_mask]
                        hn = hit_nrm[hit_mask]
                        pos[hi] = p_sub[hit_mask]
                        vn = np.sum(vel[hi] * hn, axis=1, keepdims=True)
                        approaching = (vn < 0.0)[:, 0]
                        if np.any(approaching):
                            ai = hi[approaching]
                            an = hn[approaching]
                            avn = vn[approaching]
                            # Snow clings gently on top surfaces
                            snow_hit = (kind[ai] == 2) & (an[:, 1] > 0.25)
                            trickle = (np.arange(len(ai)) % 3) == 0
                            restit = np.where(snow_hit, 1.02, np.where(trickle, 1.05, 1.54))[:, None]
                            vel[ai] = vel[ai] - restit * avn * an
                            if np.any(snow_hit):
                                vel[ai[snow_hit]] *= 0.35
                            vel[ai, 0] += self._rng.normal(0.0, 0.28, len(ai)).astype(np.float32)
                            vel[ai, 2] += self._rng.normal(0.0, 0.28, len(ai)).astype(np.float32)
                            splash_sound_hits += len(ai)

                            sp_n = min(len(ai), 6)
                            sp_pts = np.repeat(pos[ai[:sp_n]], 2, axis=0)
                            sp_cols = np.repeat(col[ai[:sp_n]], 2, axis=0)
                            sp_vels = self._rng.normal(0.0, 1.45, (sp_n * 2, 3)).astype(np.float32)
                            sp_vels[:, 1] = np.abs(sp_vels[:, 1]) + 0.65
                            sp_life = self._rng.uniform(0.22, 0.45, sp_n * 2).astype(np.float32)
                            sp_size = np.full(sp_n * 2, 0.72, dtype=np.float32)
                            sp_kind = np.ones(sp_n * 2, dtype=np.int32)
                            pending_splashes.append((sp_pts, sp_vels, sp_cols, sp_life, sp_size, sp_kind))

        # Multi-stage Fireworks secondary bursts near apex
        if np.any(is_firework):
            psize = self.size[:n]
            fw_burst = np.flatnonzero(is_firework & (vel[:n, 1] < 0.2) & (psize > 1.42))
            if len(fw_burst) > 0:
                fb = fw_burst[:6]
                psize[fb] = 0.85  # Prevent re-bursting
                b_pts = np.repeat(pos[fb], 6, axis=0)
                b_cols = np.repeat(col[fb], 6, axis=0)
                b_vels = self._rng.normal(0.0, 2.1, (len(fb) * 6, 3)).astype(np.float32)
                b_life = self._rng.uniform(0.45, 0.85, len(fb) * 6).astype(np.float32)
                b_size = np.full(len(fb) * 6, 0.95, dtype=np.float32)
                b_kind = np.ones(len(fb) * 6, dtype=np.int32)
                pending_splashes.append((b_pts, b_vels, b_cols, b_life, b_size, b_kind))

        # 6. Floor Bounce & Ripples
        floor_hit = (pos[:n, 1] <= config.FLOOR_Y) & (vel[:n, 1] < 0.0)
        if np.any(floor_hit):
            fh_idx = np.flatnonzero(floor_hit)
            pos[fh_idx, 1] = config.FLOOR_Y + 0.01
            # Rain bounces gently & becomes short-lived splash; orbs bounce playfully
            is_r = kind[fh_idx] == 0
            if np.any(is_r):
                ri = fh_idx[is_r]
                vel[ri, 1] = np.abs(vel[ri, 1]) * 0.25 + 0.35
                vel[ri, 0] += self._rng.normal(0.0, 0.65, len(ri)).astype(np.float32)
                vel[ri, 2] += self._rng.normal(0.0, 0.65, len(ri)).astype(np.float32)
                kind[ri] = 1
                life[ri] = np.minimum(life[ri], 0.32)
                # Spawn floor ripples for a subset of drops
                for k_rip in ri[::3][:4]:
                    self.spawn_ripple(float(pos[k_rip, 0]), float(pos[k_rip, 2]), tuple(col[k_rip].tolist()))
            is_other = ~is_r
            if np.any(is_other):
                oi = fh_idx[is_other]
                vel[oi, 1] = np.abs(vel[oi, 1]) * 0.65

        # 7. Compact dead particles
        alive = life[:n] > 0.0
        alive_count = int(np.count_nonzero(alive))
        if alive_count < n:
            self.pos[:alive_count] = self.pos[:n][alive]
            self.vel[:alive_count] = self.vel[:n][alive]
            self.col[:alive_count] = self.col[:n][alive]
            self.life[:alive_count] = self.life[:n][alive]
            self.max_life[:alive_count] = self.max_life[:n][alive]
            self.size[:alive_count] = self.size[:n][alive]
            self.kind[:alive_count] = self.kind[:n][alive]
        self.count = alive_count

        for sp_tuple in pending_splashes:
            self.spawn_particles(*sp_tuple)

        return splash_sound_hits
