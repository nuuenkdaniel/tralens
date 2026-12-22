"""Deterministic, content-free regressions run before promoting any checkpoint."""

import cv2
import numpy as np

from ..rendering.visual_quality import Paper, Repair


def regression_set():
    """Defend against smooth fills erasing structure and lettering crossing a rim."""
    y, x = np.indices((96, 128))
    mask = ((abs(x - 58) < 12) | (abs(y - 54) < 7)) & (abs(x - 58) < 32) & (abs(y - 54) < 26)
    for i, texture in enumerate(
        (
            np.where((x + y) % 9 < 3, 35, 238),
            np.where(abs(2 * y - x - 44) < 4, 23, 220),
            70 + x + 20 * np.sin(y / 4),
            np.where((x % 6 < 2) & (y % 6 < 2), 18, 250),
        )
    ):
        art = np.repeat(np.uint8(texture)[:, :, None], 3, axis=2)
        if i == 2:
            art[:, :, 0] //= 2
        source = art.copy()
        source[mask] = 0
        view = Repair(source, mask, np.zeros_like(mask))
        for fill in (cv2.GaussianBlur(art, (13, 13), 4), source, np.full_like(art, np.mean(art))):
            bad = art.copy()
            bad[mask] = fill[mask]
            yield _control("repair", i, view.features(art), view.features(bad))
    for color in (0, 255):
        art = np.full((96, 128, 3), color, np.uint8)
        cv2.ellipse(art, (64, 48), (46, 36), 0, 0, 360, (255 - color,) * 3, -1)
        paper = Paper(art, (50, 32, 80, 65))
        tile = np.zeros((24, 52, 4), np.uint8)
        tile[:, :, :3] = color
        tile[3:21, 4:48:5, 3] = 255
        for dx in (22, 36):
            good = [*paper.features(tile, (38, 36), 24, 1), 0.0]
            bad = [*paper.features(tile, (38 + dx, 36), 24, 1), dx / 24]
            yield _control("lettering", color, good, bad)


def _control(kind, page, good, bad):
    return {"kind": kind, "page": str(page), "values": [good, bad], "winner": 0}
