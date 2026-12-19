"""Use the contours of outlined display type to reread a clipped horizontal effect."""

from collections import Counter
import re

import cv2
import numpy as np


def measure(img, own, blocked):
    x, y, w, h = cv2.boundingRect(np.uint8(own))
    scale = min(w, h)
    gray = img.max(2)
    contours, tree = cv2.findContours(np.uint8(gray < 145), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None or len(contours) > 1400:
        return
    seeds = {}
    parts = {}
    compound = set()
    # A complete ring of ink around a white stroke, disconnected from artwork.
    for i, (_, _, child, parent) in enumerate(tree[0]):
        if child == -1 or parent != -1:
            continue
        l, t, a, b = cv2.boundingRect(contours[i])
        if not (
            min(a, b) > 0.18 * scale
            and max(a, b) < 1.35 * max(w, h)
            and min(a, b) > 0.36 * max(a, b)
            and min(l, t, img.shape[0] - t - b, img.shape[1] - l - a) > 3
        ):
            continue
        roi = np.s_[t : t + b, l : l + a]
        if blocked[roi].any():
            continue
        holes = [contours[child]]
        while (child := tree[0, child, 0]) != -1:
            holes.append(contours[child])
        interior = sum(cv2.contourArea(c) for c in holes)
        area = cv2.contourArea(contours[i])
        if not (0.25 * area < interior < 0.80 * area and 0.25 * a * b < area < 0.92 * a * b):
            continue
        if (gray[roi] > 220).mean() < 0.35:
            continue
        parts[i] = (l, t, a, b)
        if sum(cv2.contourArea(hole) > .04*area for hole in holes) >= 2:
            compound.add(i)
        if own[roi].mean() > 0.7:
            seeds[i] = parts[i]
    if not seeds or len(parts) == len(seeds) or len(seeds) > 4:
        return
    # Follow neighboring strokes in either direction, within one text line.
    for _ in range(4):
        for k, (l, t, a, b) in parts.items():
            if k in seeds or abs(t + b / 2 - y - h / 2) > 0.60 * h:
                continue
            if any(
                max(l - u - c, u - l - a) < 0.35 * scale
                and max(t - v - d, v - t - b) < 0.15 * scale
                and abs(t + b / 2 - v - d / 2) < 0.72 * max(b, d)
                for u, v, c, d in seeds.values()
            ):
                seeds[k] = parts[k]
    # Several outlined strokes can touch at their edges. Two contours
    # suffice only if both enclose multiple substantial white interiors.
    if not (3 <= len(seeds) <= 8 or len(seeds) == 2 and seeds.keys() <= compound):
        return
    points = [contours[k] for k in seeds]
    l, t, a, b = cv2.boundingRect(np.concatenate(points))
    if (
        1.22 * w < a < 3.75 * w
        and a > 1.57 * b
        and 0.52 * h < b < 1.6 * h
        and not blocked[t : t + b, l : l + a].any()
    ):
        return points


def recover(image, boxes, recognize):
    """Read a whole outlined kana word where Paddle boxed only one of its characters."""
    from .types import Text_Box

    if not callable(recognize):
        return
    trials = inspected = 0
    for i, box in enumerate(boxes):
        if trials >= 6 or inspected >= 96:
            break
        if len(box.text) > 2:
            continue
        x, y, w, h = cv2.boundingRect(np.int32(box.poly))
        if not (min(w, h) >= 21 and max(w, h) <= 156 and 0.49 <= w / h <= 2):
            continue
        inspected += 1
        margin = min(200, round(2.15 * max(w, h)))
        left, top = max(0, x - margin), max(0, y - margin)
        tile = image[top : y + h + margin, left : x + w + margin]
        own = np.zeros(tile.shape[:2], np.uint8)
        blocked = np.zeros_like(own)
        for other in boxes:
            cv2.fillPoly(own if box is other else blocked, [np.int32(other.poly) - np.int32([left, top])], 1)
        detected = measure(tile, own, blocked)
        if not detected:
            continue
        trials += 1
        l, t, a, b = cv2.boundingRect(np.concatenate(detected))
        # Read both the native and the tighter horizontal presentations; a
        # single high-confidence prediction often mistakes small kana for a digit.
        region = np.s_[t - 3 : t + b + 3, l - 3 : l + a + 3]
        if blocked[region].any():
            continue
        crop = tile[region]
        xx, yy = left + l - 3, top + t - 3
        right, bottom = xx + a + 5, yy + b + 5
        if re.fullmatch('[A-Za-z0-9]', box.text):
            # Keep the detected character intact unless a reader can
            # corroborate the complete run, including its trailing strokes.
            box.ocr_metadata['outlined_candidate'] = [xx, yy, right, bottom]
        try:
            results = list(recognize([crop] + [cv2.resize(crop, None, fx=1.0, fy=z) for z in (0.80, 0.60)]))
            votes = [(r["rec_text"].strip(), float(r["rec_score"])) for r in results]
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, OSError):
            continue
        readings = Counter(s for s, q in votes if 0.70 <= q <= 1 and re.fullmatch("[ぁ-ゖァ-ヺー]{2,8}", s))
        if not readings:
            continue
        word, repeats = readings.most_common(1)[0]
        score = max(q for s, q in votes if s == word and 0.70 <= q <= 1)
        if repeats < 2 or score < 0.8 or len(word) <= len(box.text):
            continue
        replacement = Text_Box(
            box.box_id, score, [(xx, yy), (right, yy), (right, bottom), (xx, bottom)], word
        )
        replacement.reason = "corroborated_outlined_run"
        replacement.ocr_metadata["outlined_run"] = {
            "text": box.text,
            "polygon": box.poly.tolist(),
            "confidence": float(box.confidence),
            "reads": [s for s, q in votes],
        }
        boxes[i] = replacement


def original_anchor(metadata, left, top, shape):
    """Older saved detections may not include the original single-character box."""
    hint = metadata.get("outlined_run") if isinstance(metadata, dict) else None
    if not isinstance(hint, dict):
        return
    try:
        polygon = np.asarray(hint.get("polygon"), dtype=float)
    except (ValueError, TypeError, OverflowError):
        return
    if polygon.shape != (4, 2) or not np.isfinite(polygon).all():
        return
    local = polygon - [left, top]
    height, width = shape
    # The original detection can extend a little beyond the measured ink.
    if (local < -max(width, height)).any() or (local > [2 * width, 2 * height]).any():
        return
    return np.int32(local)


def strokes(crop, own, blocked, anchor):
    """Remeasure the contours so thin lines between the letters remain untouched."""
    if anchor is None:
        return
    seed = np.zeros(own.shape, np.uint8)
    cv2.fillPoly(seed, [anchor], 1)
    shapes = measure(crop, seed, blocked)
    if not shapes:
        return
    ink = np.zeros_like(seed)
    cv2.drawContours(ink, shapes, -1, 1, -1)
    mask = cv2.dilate(ink, np.ones((3, 3), np.uint8)) != 0
    if not (mask & (blocked | ~own)).any():
        return mask
