"""Confirm sideways or inverted short print with the page's already loaded recognizer."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _glyphs(strip):
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    paper = np.median(np.concatenate((gray[0], gray[-1])))
    if paper < 200:
        return []
    ink = gray < paper - 50
    cols = np.flatnonzero(ink.any(axis=0))
    if not len(cols):
        return []
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    # An internal gap can split a single CJK glyph. Join fragments that still
    # fit in one square em. Reject cursive writing and ambiguous segmentation.
    spans = []
    height = int(np.ptp(np.flatnonzero(ink.any(axis=1)))) + 1
    for run in runs:
        l, r = int(run[0]), int(run[-1]) + 1
        if spans and r - spans[-1][0] <= height * 1.04 and l - spans[-1][1] < height * 0.14:
            spans[-1][1] = r
        else:
            spans.append([l, r])
    if not 2 <= len(spans) <= 10 or any(not height * 0.44 <= r - l <= height * 1.16 for l, r in spans):
        return []
    return [
        cv2.copyMakeBorder(strip[:, l:r], 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for l, r in spans
    ]


@lru_cache(maxsize=1)
def _font():
    try:
        return ImageFont.truetype("NotoSansCJK-Regular.ttc", 48)
    except OSError:
        return None


def normalized(ink):
    y, x = np.where(ink)
    if not len(x):
        return None
    ink = ink[y.min() : y.max() + 1, x.min() : x.max() + 1].astype("float32")
    resized = cv2.resize(ink, (32, 32), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0.8)
    return blurred / np.linalg.norm(blurred)


@lru_cache(maxsize=512)
def reference(character):
    tile = Image.new("L", (80, 80))
    ImageDraw.Draw(tile).text((4, 0), character, font=_font(), fill=255)
    return normalized(np.asarray(tile) > 60)


def confirms(glyphs, word):
    if len(word) != len(glyphs) or not word.isalnum() or len(set(word)) < 2:
        return False
    votes = set()
    for glyph, letter in zip(glyphs, word):
        target = reference(letter)
        ink = normalized(glyph.min(2) < 165)
        if target is None or ink is None:
            return False
        scores = [float(np.sum(target * np.rot90(ink, k))) for k in range(4)]
        if scores[0] < 0.73 or scores[0] + 0.035 < max(scores):
            return False
        if scores[0] >= 0.80 and scores[0] - max(scores[1:]) >= 0.075:
            votes.add(letter)
    return len(votes) >= 2


def confirm(image, boxes, recognize):
    """Keep orientation only when distinct glyph shapes agree on which way is up."""
    if _font() is None or not callable(recognize):
        return
    pending = []
    for index, box in enumerate(boxes):
        x, y, r, b = box.bbox
        w, h = r - x + 1, b - y + 1
        if min(w, h) < 14 or max(w, h) > 450 or max(w, h) < 1.8 * min(w, h):
            continue
        pts = box.paddle_poly
        if (
            pts.shape != (4, 2)
            or np.any(pts < 0)
            or r >= image.shape[1]
            or b >= image.shape[0]
            or abs(pts[1, 1] - pts[0, 1]) > 0.12 * w
            or abs(pts[0, 0] - pts[3, 0]) > 0.12 * h
        ):
            continue
        native = image[y : b + 1, x : r + 1]
        for k in (1, 3) if h > w else (2,):
            view = np.ascontiguousarray(np.rot90(native, k))
            glyphs = _glyphs(view)
            if not glyphs:
                continue
            angle = {1: -90, 3: 90, 2: 180}[k]
            if confirms(glyphs, box.text):
                box.ocr_metadata["confirmed_print_turn"] = {"degrees": angle, "reading": box.text}
                break
            if box.confidence < 0.85 and len(pending) < 16:
                pending.append((index, angle, view, glyphs))
    if not pending:
        return
    # One bounded batch for uncertain print, using the recognizer already in memory.
    from .types import Text_Box

    try:
        results = list(recognize([item[2] for item in pending]))
    except (RuntimeError, ValueError, OSError):
        return
    verified = {}
    for (index, angle, _, glyphs), row in zip(pending, results):
        word = row["rec_text"].strip()
        if row["rec_score"] >= 0.94 and confirms(glyphs, word):
            verified.setdefault(index, []).append((angle, word, float(row["rec_score"])))
    for index, readings in verified.items():
        old = boxes[index]
        if len(readings) != 1 or "confirmed_print_turn" in old.ocr_metadata:
            continue
        angle, word, confidence = readings[0]
        updated = Text_Box(old.box_id, confidence, old.paddle_poly, word)
        updated.ocr_metadata.update({k: v for k, v in old.ocr_metadata.items() if k != "candidates"})
        updated.ocr_metadata["confirmed_print_turn"] = {
            "degrees": angle,
            "reading": word,
            "original_reading": old.text,
        }
        boxes[index] = updated
