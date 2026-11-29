"""Identify pale repeated print from its measured spacing and registered source pixels."""

from collections import defaultdict

import cv2
import numpy as np


def repeated_print(gray, detections):
    height, width = gray.shape
    positions = defaultdict(list)
    for _, text, points in detections:
        a, b = points[:2]
        if len(text) > 1 and abs(b[1] - a[1]) > 0.22 * abs(b[0] - a[0]):
            positions[text].append(np.mean(points, axis=0))
    # Measure the nearest horizontal pitch on several rows of identical type.
    intervals = []
    for centers in positions.values():
        if not 6 <= len(centers) <= 256:
            continue
        for x, y in centers:
            right = [u - x for u, v in centers if abs(v - y) < 5 and width * 0.04 < u - x < width * 0.4]
            if right:
                intervals.append((min(right), y))
    if len(intervals) < 4:
        return set()
    pitch = round(float(np.median([step for step, _ in intervals])))
    agreeing = [y for step, y in intervals if abs(step - pitch) <= 3]
    if len(agreeing) < 4 or max(agreeing) - min(agreeing) < pitch * 0.8:
        return set()
    found = set()
    for identity, _, points in detections:
        pts = np.asarray(points)
        l, t = np.maximum(pts.min(0).astype(int), 0)
        r, b = np.minimum(pts.max(0).astype(int) + 1, (width, height))
        if not 0 < r - l <= pitch or not 0 < b - t <= pitch or (r - l) * (b - t) > 60000:
            continue
        copies = [
            gray[t + dy : b + dy, l + dx : r + dx]
            for i, j in ((0, -2), (0, -1), (0, 1), (0, 2), (-1, 0), (1, 0), (-1, -1), (1, 1))
            for dx, dy in [(pitch * i, pitch * j)]
            if 0 <= l + dx and r + dx <= width and 0 <= t + dy and b + dy <= height
        ]
        if len(copies) < 3:
            continue
        patch = gray[t:b, l:r]
        center = pts.mean(0)
        inside = np.zeros_like(patch)
        cv2.fillConvexPoly(inside, np.int32((pts - center) * 0.83 + center - (l, t)), 1)
        ink = (patch < 246) & (inside != 0)
        actual = patch[ink].astype("int16")
        if len(actual) < 8 or np.mean(actual < 166) > 0.13:
            continue
        typical = np.median(copies, axis=0).astype("uint8")
        reference = cv2.erode(typical, np.ones((3, 3), "uint8"))[ink].astype("int16")
        agrees = np.mean((reference < 249) & (actual >= reference - 18))
        if agrees >= 0.87 or (
            agrees >= 0.75 and abs(pts[1, 1] - pts[0, 1]) > 0.22 * abs(pts[1, 0] - pts[0, 0])
        ):
            found.add(identity)
    return found


def join_printed_paragraphs(groups, gray):
    """Reunite physical wraps, including words split at a full-width right margin."""
    from .types import Text_Group

    height, width = gray.shape
    runs = []
    for group in groups:
        ordered = sorted(group.group, key=lambda box: box.bbox[1])
        if all(
            len(box.text.strip()) >= 12
            and box.bbox[2] - box.bbox[0] > width * 0.32
            and box.bbox[2] - box.bbox[0] > 15 * (box.bbox[3] - box.bbox[1])
            for box in ordered
        ):
            runs.append(ordered)
    wide = [b.bbox for run in runs for b in run if b.bbox[2] - b.bbox[0] > 0.65 * width]
    if (
        len(wide) < 6
        or max(b[1] for b in wide) - min(b[1] for b in wide) < 0.25 * height
        or sum(np.mean(gray[t:b, l:r] >= 225) >= 0.48 for l, t, r, b in wide) < 0.8 * len(wide)
    ):
        return groups
    runs.sort(key=lambda run: run[0].bbox[1])
    merged = []
    for run in runs:
        if merged:
            last = merged[-1][-1]
            x, t, r, b = last.bbox
            u, v, s, z = run[0].bbox
            if (
                r - x >= width * 0.72
                and u <= x + (b - t) * 0.5
                and abs(u - x) <= (b - t) * 3
                and 0.7 * (b - t) <= z - v <= 1.4 * (b - t)
                and 0 <= v - b <= 1.15 * (b - t)
                and not np.any((gray[b + 1 : v, min(x, u) : min(r, s)] < 160).mean(axis=1) > 0.30)
                and not last.text.rstrip().endswith(tuple("。！？.!?"))
                and sum(len(box.text) for box in merged[-1] + run) <= 450
            ):
                merged[-1].extend(run)
                continue
        merged.append(run.copy())
    if len(merged) == len(runs):
        return groups
    original = {tuple(box.box_id for box in run) for run in runs}
    combined = [run for run in merged if tuple(box.box_id for box in run) not in original]
    by_id = {b.box_id: run for run in combined for b in run}
    result = []
    for group in groups:
        run = by_id.get(group.group[0].box_id)
        if run is None:
            result.append(group)
        elif any(b.box_id == run[0].box_id for b in group.group):
            result.append(Text_Group(run, method="printed_paragraph_wrap", direction="horizontal"))
    return result


def recover_missing_lines(image, boxes, reader):
    """Look for ink left between full-width lines of dark print on light paper."""
    from .chapter_language import HAN
    from .paddle_profiles import PROFILES
    from .types import Text_Box

    height, width = image.shape[:2]
    wide = [
        b.bbox
        for b in boxes
        if b.confidence >= 0.85
        and len(b.text) >= 20
        and b.bbox[2] - b.bbox[0] >= width * 0.65
        and 0 < b.bbox[3] - b.bbox[1] < height * 0.035
    ]
    if len(wide) < 6 or max(b[1] for b in wide) - min(b[1] for b in wide) < 0.25 * height:
        return
    gray = image.min(2)
    if sum(np.mean(gray[t:b, l:r] >= 225) >= 0.48 for l, t, r, b in wide) < 0.8 * len(wide):
        return
    scale = int(np.median([b - t for _, t, _, b in wide]))
    ink = np.uint8(gray < 172)
    for box in boxes:
        dx, dy = box.paddle_poly[1] - box.paddle_poly[0]
        if abs(dy) <= 0.22 * abs(dx) and len(box.text) >= 2:
            cv2.fillConvexPoly(ink, box.paddle_poly.astype("int32"), 0)
    strokes = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, max(1, round(scale * 0.8))), np.uint8))
    candidates = cv2.connectedComponentsWithStats(strokes)[2][1:]
    pad = max(3, round(scale * 0.28))
    attempts = 0
    for x, y, w, h, _ in candidates:
        if (
            not 1.7 * scale <= w <= 28 * scale
            or not 0.60 * scale <= h <= 1.65 * scale
            or not 0.12 < ink[y : y + h, x : x + w].mean() < 0.7
            or len(boxes) >= 512
        ):
            continue
        l, t, r, b = max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)
        crop = image[t:b, l:r]
        if np.mean(gray[t:b, l:r] >= 225) < 0.55:
            continue
        contrast = np.uint8(np.clip((gray[t:b, l:r].astype("int16") - 125) * 3, 0, 255))
        enhanced = cv2.cvtColor(cv2.resize(contrast, None, fx=2, fy=2), cv2.COLOR_GRAY2BGR)
        recognizer = reader(PROFILES["v6_medium"][1])
        if recognizer is None:
            return
        original, clean = recognizer.predict([crop, enhanced])
        a, c = original["rec_text"].strip(), clean["rec_text"].strip()
        score = min(float(original["rec_score"]), float(clean["rec_score"]))
        if (
            len(HAN.findall(c)) >= 2
            and score >= 0.90
            and (a == c or c == a + "。")
            and not any(
                old.text.strip() == c
                and old.bbox[0] < r
                and old.bbox[2] > l
                and old.bbox[1] < b
                and old.bbox[3] > t
                for old in boxes
            )
        ):
            # Use the supported ink extent, not the recognition padding, for replacement.
            points = [(x - 1, y - 1), (x + w - 1, y - 1), (x + w - 1, y + h - 1), (x - 1, y + h - 1)]
            points = np.clip(points, (0, 0), (width - 1, height - 1))
            found = Text_Box(max(box.box_id for box in boxes) + 1, score, points, c)
            found.ocr_metadata["printed_line_reread"] = dict(original=a, enhanced=c)
            boxes.append(found)
        attempts += 1
        if attempts >= 12:
            break
