"""High-Precision 24-Feature Hand Gesture MLP Classifier with Validation & JSON Export."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np

from config import Gesture

CLASSES: Tuple[Gesture, ...] = (
    Gesture.NONE,
    Gesture.CURSOR,
    Gesture.PINCH,
    Gesture.TWO_FINGER,
    Gesture.PALM,
)
CLASS_TO_IDX: Dict[Gesture, int] = {g: i for i, g in enumerate(CLASSES)}
FEATURE_DIM = 24


def extract_hand_features(pts: np.ndarray) -> np.ndarray:
    """Extract 24 rotation-, scale-, and tilt-invariant geometric features from 21 landmarks."""
    p = pts[:, :2].astype(np.float32)
    wrist = p[0]
    palm_center = (p[0] + p[5] + p[9] + p[13] + p[17]) * 0.2
    palm_h = float(np.linalg.norm(p[9] - wrist))
    palm_w = float(np.linalg.norm(p[5] - p[17]))
    palm_scale = max(palm_h, palm_w * 1.15, 0.035)

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(p[a] - p[b])) / palm_scale

    def tip_ratio(pip: int, tip: int) -> float:
        dw_tip = float(np.linalg.norm(p[tip] - wrist))
        dw_pip = max(float(np.linalg.norm(p[pip] - wrist)), 1e-4)
        return dw_tip / dw_pip

    def curl_cos(mcp: int, pip: int, tip: int) -> float:
        v1 = p[pip] - p[mcp]
        v2 = p[tip] - p[pip]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-5 or n2 < 1e-5:
            return 0.0
        return float(np.dot(v1, v2) / (n1 * n2))

    feats = np.array(
        [
            tip_ratio(6, 8),       # 0: index ext ratio
            tip_ratio(10, 12),     # 1: middle ext ratio
            tip_ratio(14, 16),     # 2: ring ext ratio
            tip_ratio(18, 20),     # 3: pinky ext ratio
            dist(5, 8),            # 4: index reach (mcp->tip)
            dist(9, 12),           # 5: middle reach
            dist(13, 16),          # 6: ring reach
            dist(17, 20),          # 7: pinky reach
            curl_cos(5, 6, 8),     # 8: index straightness cos
            curl_cos(9, 10, 12),   # 9: middle straightness cos
            curl_cos(13, 14, 16),  # 10: ring straightness cos
            curl_cos(17, 18, 20),  # 11: pinky straightness cos
            dist(4, 8),            # 12: thumb-index pinch ratio
            dist(4, 12),           # 13: thumb-middle tip ratio
            dist(4, 16),           # 14: thumb-ring tip ratio
            dist(4, 20),           # 15: thumb-pinky tip ratio
            dist(4, 5),            # 16: thumb-index_mcp
            dist(4, 17),           # 17: thumb-pinky_mcp spread
            dist(8, 12),           # 18: index-middle tip gap
            dist(12, 16),          # 19: middle-ring tip gap
            dist(16, 20),          # 20: ring-pinky tip gap
            float(np.linalg.norm(p[8] - palm_center)) / palm_scale,   # 21: index tip to palm
            float(np.linalg.norm(p[12] - palm_center)) / palm_scale,  # 22: middle tip to palm
            float(np.linalg.norm(p[16] - palm_center)) / palm_scale,  # 23: ring tip to palm
        ],
        dtype=np.float32,
    )
    return feats


def _kinematic_hand_21(
    rng: np.random.Generator,
    curls: Tuple[float, float, float, float],  # 0.0=straight, 1.0=curled for index, middle, ring, pinky
    pinch: bool,
    spread: float,
    rot_rad: float,
    tilt_y: float,
    tilt_x: float,
    mirror_x: bool = False,
) -> np.ndarray:
    """Synthesize a physically accurate 21-landmark 2D/3D hand skeleton (left or right)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    palm_len = float(rng.uniform(0.18, 0.32))
    palm_w = palm_len * float(rng.uniform(0.65, 0.88))

    pts[0] = [0.0, 0.0, 0.0]
    mcp_x = np.array([-0.48, -0.16, 0.16, 0.48], dtype=np.float32) * palm_w
    mcp_y = np.array([-0.92, -1.00, -0.96, -0.86], dtype=np.float32) * palm_len

    pts[1] = [-0.36 * palm_w, -0.22 * palm_len, 0.0]
    pts[2] = [-0.58 * palm_w, -0.50 * palm_len, 0.0]
    if pinch:
        t_ip = np.array([-0.44 * palm_w, -0.88 * palm_len, 0.02], dtype=np.float32)
        t_tip = np.array([-0.24 * palm_w, -1.24 * palm_len, 0.03], dtype=np.float32)
    else:
        t_ang = float(rng.uniform(0.28, 1.02))
        t_len = palm_len * float(rng.uniform(0.42, 0.60))
        t_ip = pts[2] + np.array([-np.sin(t_ang) * t_len * 0.55, -np.cos(t_ang) * t_len * 0.55, 0.0], dtype=np.float32)
        t_tip = t_ip + np.array([-np.sin(t_ang * 0.8) * t_len * 0.5, -np.cos(t_ang * 0.8) * t_len * 0.5, 0.0], dtype=np.float32)
    pts[3] = t_ip
    pts[4] = t_tip

    f_len_scale = np.array([0.92, 1.00, 0.94, 0.76], dtype=np.float32) * palm_len
    splay_base = np.array([-1.5, -0.45, 0.55, 1.5], dtype=np.float32) * spread

    for fi, (mcp_i, curl) in enumerate(zip((5, 9, 13, 17), curls)):
        mx, my = float(mcp_x[fi]), float(mcp_y[fi])
        pts[mcp_i] = [mx, my, 0.0]
        bl = float(f_len_scale[fi])

        if fi == 0 and pinch:
            pts[6] = [mx - 0.04 * palm_w, my - bl * 0.42, 0.01]
            pts[7] = [t_tip[0] - 0.02 * palm_w, t_tip[1] - 0.04 * palm_len, 0.02]
            pts[8] = t_tip + rng.normal(0.0, 0.022 * palm_len, 3).astype(np.float32)
            continue

        splay = float(splay_base[fi]) + float(rng.normal(0.0, 0.045))
        dir_x = np.sin(splay)
        pip_dy = -np.cos(splay) * (0.44 - 0.28 * curl) * bl
        pip = np.array([mx + dir_x * bl * 0.36 * (1.0 - 0.5 * curl), my + pip_dy, 0.03 * curl * bl], dtype=np.float32)

        tip_dy = -np.cos(splay) * (0.52 * (1.0 - 2.15 * curl)) * bl
        dip = pip + np.array([dir_x * bl * 0.28 * (1.0 - curl), tip_dy * 0.55, 0.05 * curl * bl], dtype=np.float32)
        tip = pip + np.array([dir_x * bl * 0.50 * (1.0 - curl), tip_dy, 0.06 * curl * bl], dtype=np.float32)

        pts[mcp_i + 1] = pip
        pts[mcp_i + 2] = dip
        pts[mcp_i + 3] = tip

    if mirror_x:
        pts[:, 0] = -pts[:, 0]
    pts[:, 0] *= tilt_x
    pts[:, 1] *= tilt_y
    c, s = np.cos(rot_rad), np.sin(rot_rad)
    rx = pts[:, 0] * c - pts[:, 1] * s
    ry = pts[:, 0] * s + pts[:, 1] * c
    pts[:, 0] = rx + 0.5
    pts[:, 1] = ry + 0.72
    pts[:, :2] += rng.normal(0.0, 0.0045, (21, 2)).astype(np.float32)
    return pts


def generate_synthetic_dataset(samples_per_class: int = 4800, seed: int = 123) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 24,000+ physically consistent 24-D features across left/right hands, tilts & partial curls."""
    rng = np.random.default_rng(seed)
    xs: List[np.ndarray] = []
    ys: List[int] = []

    def gen_cls(cls_idx: int, n: int, mode: str) -> None:
        arr = np.zeros((n, FEATURE_DIM), dtype=np.float32)
        for i in range(n):
            rot = float(rng.uniform(-1.05, 1.05))
            tx = float(rng.uniform(0.65, 1.0))
            ty = float(rng.uniform(0.60, 1.0))
            mir = bool(i % 2 == 1)
            if mode == "CURSOR":
                curls = (float(rng.uniform(0.0, 0.26)), float(rng.uniform(0.45, 1.0)), float(rng.uniform(0.45, 1.0)), float(rng.uniform(0.45, 1.0)))
                pts = _kinematic_hand_21(rng, curls, False, float(rng.uniform(0.04, 0.22)), rot, ty, tx, mir)
            elif mode == "PINCH_CLOSED":
                curls = (0.5, float(rng.uniform(0.45, 1.0)), float(rng.uniform(0.48, 1.0)), float(rng.uniform(0.48, 1.0)))
                pts = _kinematic_hand_21(rng, curls, True, float(rng.uniform(0.04, 0.18)), rot, ty, tx, mir)
            elif mode == "PINCH_OK":
                curls = (0.5, float(rng.uniform(0.0, 0.30)), float(rng.uniform(0.0, 0.30)), float(rng.uniform(0.0, 0.30)))
                pts = _kinematic_hand_21(rng, curls, True, float(rng.uniform(0.08, 0.24)), rot, ty, tx, mir)
            elif mode == "TWO":
                curls = (float(rng.uniform(0.0, 0.26)), float(rng.uniform(0.0, 0.26)), float(rng.uniform(0.45, 1.0)), float(rng.uniform(0.45, 1.0)))
                pts = _kinematic_hand_21(rng, curls, False, float(rng.uniform(0.01, 0.32)), rot, ty, tx, mir)
            elif mode == "PALM":
                curls = tuple(float(rng.uniform(0.0, 0.26)) for _ in range(4))
                pts = _kinematic_hand_21(rng, curls, False, float(rng.uniform(0.04, 0.32)), rot, ty, tx, mir)
            elif mode == "FIST":
                curls = tuple(float(rng.uniform(0.55, 1.0)) for _ in range(4))
                pts = _kinematic_hand_21(rng, curls, False, 0.08, rot, ty, tx, mir)
            elif mode == "THREE":
                curls = (float(rng.uniform(0.0, 0.24)), float(rng.uniform(0.0, 0.24)), float(rng.uniform(0.0, 0.24)), float(rng.uniform(0.55, 1.0)))
                pts = _kinematic_hand_21(rng, curls, False, float(rng.uniform(0.06, 0.22)), rot, ty, tx, mir)
            else:
                curls = (float(rng.uniform(0.55, 1.0)), float(rng.uniform(0.55, 1.0)), float(rng.uniform(0.55, 1.0)), float(rng.uniform(0.0, 0.24)))
                pts = _kinematic_hand_21(rng, curls, False, 0.12, rot, ty, tx, mir)
            arr[i] = extract_hand_features(pts)
        xs.append(arr)
        ys.extend([cls_idx] * n)

    gen_cls(1, samples_per_class, "CURSOR")
    gen_cls(2, samples_per_class // 2, "PINCH_CLOSED")
    gen_cls(2, samples_per_class // 2, "PINCH_OK")
    gen_cls(3, samples_per_class, "TWO")
    gen_cls(4, samples_per_class, "PALM")
    gen_cls(0, samples_per_class // 2, "FIST")
    gen_cls(0, samples_per_class // 4, "THREE")
    gen_cls(0, samples_per_class // 4, "PINKY_ONLY")

    X = np.concatenate(xs, axis=0)
    Y = np.asarray(ys, dtype=np.int64)
    perm = rng.permutation(len(X))
    return X[perm], Y[perm]


class GestureMLP:
    """High-precision 3-layer NumPy MLP (24 -> 96 -> 48 -> 5) with Cosine LR & Label Smoothing."""

    def __init__(self, in_dim: int = FEATURE_DIM, h1: int = 96, h2: int = 48, out_dim: int = 5, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.mean = np.zeros(in_dim, dtype=np.float32)
        self.std = np.ones(in_dim, dtype=np.float32)

        self.W1 = (rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, h1))).astype(np.float32)
        self.b1 = np.zeros(h1, dtype=np.float32)
        self.W2 = (rng.normal(0.0, np.sqrt(2.0 / h1), (h1, h2))).astype(np.float32)
        self.b2 = np.zeros(h2, dtype=np.float32)
        self.W3 = (rng.normal(0.0, np.sqrt(2.0 / h2), (h2, out_dim))).astype(np.float32)
        self.b3 = np.zeros(out_dim, dtype=np.float32)

    def _norm(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / np.maximum(self.std, 1e-4)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    def predict_probs(self, feat: np.ndarray) -> np.ndarray:
        x = self._norm(feat.reshape(1, -1))
        a1 = np.maximum(0.0, x @ self.W1 + self.b1)
        a2 = np.maximum(0.0, a1 @ self.W2 + self.b2)
        logits = a2 @ self.W3 + self.b3
        return self._softmax(logits)[0]

    def evaluate(self, X: np.ndarray, Y: np.ndarray) -> float:
        Xn = self._norm(X)
        a1 = np.maximum(0.0, Xn @ self.W1 + self.b1)
        a2 = np.maximum(0.0, a1 @ self.W2 + self.b2)
        preds = np.argmax(a2 @ self.W3 + self.b3, axis=1)
        return float(np.mean(preds == Y))

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 0.008,
        recompute_norm: bool = True,
        label_smoothing: float = 0.03,
    ) -> float:
        if recompute_norm:
            self.mean = X.mean(axis=0).astype(np.float32)
            self.std = np.maximum(X.std(axis=0), 0.05).astype(np.float32)

        Xn = self._norm(X)
        n = len(Xn)
        out_dim = self.b3.shape[0]
        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        t_step = 0
        rng = np.random.default_rng(99)

        for ep in range(epochs):
            # Cosine annealing schedule
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs))))
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                xb = Xn[idx]
                yb = Y[idx]
                bs = len(xb)

                z1 = xb @ self.W1 + self.b1
                a1 = np.maximum(0.0, z1)
                z2 = a1 @ self.W2 + self.b2
                a2 = np.maximum(0.0, z2)
                logits = a2 @ self.W3 + self.b3
                probs = self._softmax(logits)

                # Smooth target distribution
                target = np.full((bs, out_dim), label_smoothing / out_dim, dtype=np.float32)
                target[np.arange(bs), yb] += 1.0 - label_smoothing

                dlogits = (probs - target) / float(bs)

                dW3 = a2.T @ dlogits + 1e-4 * self.W3
                db3 = dlogits.sum(axis=0)
                da2 = dlogits @ self.W3.T
                dz2 = da2 * (z2 > 0.0)

                dW2 = a1.T @ dz2 + 1e-4 * self.W2
                db2 = dz2.sum(axis=0)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0.0)

                dW1 = xb.T @ dz1 + 1e-4 * self.W1
                db1 = dz1.sum(axis=0)

                grads = [dW1, db1, dW2, db2, dW3, db3]
                t_step += 1
                b1_c = 1.0 - (0.9 ** t_step)
                b2_c = 1.0 - (0.999 ** t_step)
                for i, (p, g) in enumerate(zip(params, grads)):
                    m_adam[i] = 0.9 * m_adam[i] + 0.1 * g
                    v_adam[i] = 0.999 * v_adam[i] + 0.001 * (g * g)
                    m_hat = m_adam[i] / b1_c
                    v_hat = v_adam[i] / b2_c
                    p -= cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        return self.evaluate(X, Y)

    def save(self, path: str, json_path: str | None = None) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            mean=self.mean,
            std=self.std,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W3=self.W3,
            b3=self.b3,
        )
        if json_path is not None:
            os.makedirs(os.path.dirname(json_path), exist_ok=True)
            payload = {
                "classes": [g.value for g in CLASSES],
                "mean": self.mean.tolist(),
                "std": self.std.tolist(),
                "W1": self.W1.tolist(),
                "b1": self.b1.tolist(),
                "W2": self.W2.tolist(),
                "b2": self.b2.tolist(),
                "W3": self.W3.tolist(),
                "b3": self.b3.tolist(),
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path)
        if data["mean"].shape[0] != FEATURE_DIM:
            return False
        self.mean = data["mean"].astype(np.float32)
        self.std = data["std"].astype(np.float32)
        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.W3 = data["W3"].astype(np.float32)
        self.b3 = data["b3"].astype(np.float32)
        return True


def ensure_trained_model(model_path: str, json_path: str | None = None) -> GestureMLP:
    mlp = GestureMLP()
    if mlp.load(model_path):
        if json_path and not os.path.exists(json_path):
            mlp.save(model_path, json_path=json_path)
        return mlp
    X, Y = generate_synthetic_dataset(samples_per_class=4000)
    split = int(len(X) * 0.85)
    mlp.fit(X[:split], Y[:split], epochs=60, batch_size=256, lr=0.008)
    mlp.save(model_path, json_path=json_path)
    return mlp


def fine_tune_with_user_samples(
    mlp: GestureMLP,
    user_feats: np.ndarray,
    user_labels: np.ndarray,
    model_path: str,
    json_path: str | None = None,
) -> float:
    """Fine-tune the trained MLP with real user hand poses mixed with anchor synthetic poses."""
    if len(user_feats) < 10:
        return 0.0
    X_syn, Y_syn = generate_synthetic_dataset(samples_per_class=450, seed=321)
    X_rep = np.repeat(user_feats, 10, axis=0)
    Y_rep = np.repeat(user_labels, 10, axis=0)
    X_mix = np.concatenate([X_syn, X_rep], axis=0)
    Y_mix = np.concatenate([Y_syn, Y_rep], axis=0)
    acc = mlp.fit(X_mix, Y_mix, epochs=28, batch_size=128, lr=0.004, recompute_norm=False)
    mlp.save(model_path, json_path=json_path)
    return acc
