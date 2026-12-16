"""Procedural Web-Audio-style gentle chimes & water plinks using pygame.mixer + numpy."""

from __future__ import annotations

import numpy as np
import pygame


class SoundEngine:
    """Synthesizes soft, non-intrusive rain plinks, lasso whooshes, and UI clicks."""

    def __init__(self) -> None:
        self.enabled = True
        self._ready = False
        self._plinks: list[pygame.mixer.Sound] = []
        self._select_snd: pygame.mixer.Sound | None = None
        self._rain_whoosh: pygame.mixer.Sound | None = None
        self._last_plink_ms = 0

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            pygame.mixer.set_num_channels(16)
            self._build_sounds()
            self._ready = True
        except Exception:
            self._ready = False

    def _make_sound(self, mono_float: np.ndarray) -> pygame.mixer.Sound:
        clipped = np.clip(mono_float, -0.95, 0.95)
        pcm = (clipped * 32767.0).astype(np.int16)
        init_info = pygame.mixer.get_init()
        channels = init_info[2] if init_info else 1
        if channels > 1:
            pcm = np.column_stack([pcm] * channels)
        return pygame.sndarray.make_sound(pcm)

    def _build_sounds(self) -> None:
        sr = 22050
        # Pentatonic water plink notes
        freqs = (523.25, 587.33, 659.25, 783.99, 880.0, 1046.5)
        dur = 0.14
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        for f in freqs:
            env = np.exp(-t * 28.0) * (1.0 - np.exp(-t * 220.0))
            # Subtle pitch rise like a droplet
            phase = 2.0 * np.pi * (f * t + 0.15 * f * (t ** 2) * 4.0)
            wave = 0.16 * np.sin(phase) * env
            self._plinks.append(self._make_sound(wave))

        # Crisp UI tick
        t_ui = np.linspace(0.0, 0.06, int(sr * 0.06), endpoint=False)
        env_ui = np.exp(-t_ui * 55.0)
        wave_ui = 0.18 * np.sin(2.0 * np.pi * 880.0 * t_ui) * env_ui
        self._select_snd = self._make_sound(wave_ui)

        # Magical shimmer for Rainify conversion
        t_sh = np.linspace(0.0, 0.35, int(sr * 0.35), endpoint=False)
        env_sh = np.exp(-t_sh * 8.0) * np.sin(np.pi * np.minimum(1.0, t_sh / 0.08))
        wave_sh = (
            0.11 * np.sin(2.0 * np.pi * 523.25 * t_sh)
            + 0.09 * np.sin(2.0 * np.pi * 659.25 * t_sh)
            + 0.08 * np.sin(2.0 * np.pi * 783.99 * t_sh)
            + 0.07 * np.sin(2.0 * np.pi * 1046.5 * t_sh)
        ) * env_sh
        self._rain_whoosh = self._make_sound(wave_sh)

    def play_select(self) -> None:
        if self.enabled and self._ready and self._select_snd is not None:
            self._select_snd.play()

    def play_rainify(self) -> None:
        if self.enabled and self._ready and self._rain_whoosh is not None:
            self._rain_whoosh.play()

    def play_plink(self, now_ms: int) -> None:
        if not (self.enabled and self._ready and self._plinks):
            return
        if now_ms - self._last_plink_ms < 55:
            return
        self._last_plink_ms = now_ms
        idx = (now_ms // 17) % len(self._plinks)
        self._plinks[idx].play()
