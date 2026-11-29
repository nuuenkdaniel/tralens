"""Carry a measured lettering direction through placement without changing the cleanplate."""

import math

import cv2
import numpy as np
from PIL import Image


def source_angle(detections):
    """Read the two long baseline edges. A tall OCR column alone has no directed baseline."""
    angles = []
    for detection in detections:
        metadata = detection.get("ocr_metadata", {})
        turn = metadata.get("confirmed_print_turn", {})
        if turn.get("degrees") in (-90, 90, 180) and turn.get("reading") == detection.get("text"):
            angles.append(turn["degrees"])
            continue
        if metadata.get("painted_effect", {}).get("white_sideways"):
            angles.append(90.0)  # Three clockwise rereads independently produced the same word.
            continue
        points = np.asarray(detection["polygon"], dtype=float)
        if points.shape != (4, 2):
            return None
        top, bottom = points[1] - points[0], points[2] - points[3]
        length = min(np.linalg.norm(top), np.linalg.norm(bottom))
        height = max(np.linalg.norm(points[3] - points[0]), np.linalg.norm(points[2] - points[1]))
        if length < max(12, 1.4 * height) or min(top[0], bottom[0]) <= 0:
            return None
        edges = [-math.degrees(math.atan2(y, x)) for x, y in (top, bottom)]
        if abs(edges[0] - edges[1]) > 10:
            return None
        angles.append(sum(edges) / 2)
    if not angles or max(angles) - min(angles) > 8:
        return None
    angle = round(float(np.median(angles)), 1)
    return angle if abs(angle) >= 6 else None


def extended_baseline(own, angle, size):
    """Allow a longer English effect to extend along the original painted baseline."""
    radius = min(36, max(4, round(size * 0.6)))
    dx = round(radius * math.cos(math.radians(angle)))
    dy = round(-radius * math.sin(math.radians(angle)))
    kernel = np.zeros((radius * 2 + 1, radius * 2 + 1), np.uint8)
    cv2.line(kernel, (radius - dx, radius - dy), (radius + dx, radius + dy), 1, 3)
    return cv2.dilate(own.astype(np.uint8), kernel) != 0


def turn(tile, xy, proof, angle, allowed, *, padding=0, solid=False):
    """Keep type size and center. Return the accepted placement intact when a turn cannot fit."""
    current = proof.get("printed_rotation", proof.get("resolved_style", {}).get("rotation", 0))
    if proof.get("quarter_turn_clockwise"):
        current = -90
    current = proof.get("source_rotation", current)
    if not angle or abs(current - angle) < 2:
        return tile, xy, proof
    box = tile.getchannel("A").getbbox()
    if not box:
        return tile, xy, proof
    glyph = tile.crop(box)
    # Bound both the expanded tile and the small search for a collision-free center.
    if max(glyph.size) > 1024 or glyph.width * glyph.height > 180_000:
        return tile, xy, proof
    turned = glyph.rotate(angle - current, Image.Resampling.BICUBIC, expand=True)
    turned = turned.crop(turned.getchannel("A").getbbox())
    w, h = turned.size
    height, width = allowed.shape
    cx = xy[0] + (box[0] + box[2] - w) // 2
    cy = xy[1] + (box[1] + box[3] - h) // 2
    footprint = np.asarray(turned.getchannel("A")) != 0
    # Try the original center before small displacements. In particular, do not
    # jump across a panel border to obtain the requested angle.
    step = max(2, min(6, round(proof.get("size", 16) / 5)))
    offsets = sorted(
        ((x * step, y * step) for x in range(-4, 5) for y in range(-4, 5)),
        key=lambda d: d[0] ** 2 + d[1] ** 2,
    )
    for dx, dy in offsets:
        x, y = cx + dx, cy + dy
        if x - padding < 0 or y - padding < 0 or x + w + padding > width or y + h + padding > height:
            continue
        if solid:
            if not allowed[y - padding : y + h + padding, x - padding : x + w + padding].all():
                continue
        elif (footprint & ~allowed[y : y + h, x : x + w]).any():
            continue
        result = Image.new("RGBA", (w + 2 * padding, h + 2 * padding))
        result.paste(turned, (padding, padding))
        evidence = dict(
            proof,
            source_rotation=angle,
            origin=None,
            ink_bounds=[x, y, x + w, y + h],
            local_alpha_pixels=int(footprint.sum()),
        )
        return result, (x - padding, y - padding), evidence
    return tile, xy, proof


def within(layer, proof, angle, allowed):
    """Place a single full-frame lettering layer inside its already authorized mask."""
    tile, xy, evidence = turn(layer, (0, 0), proof, angle, allowed)
    if evidence is proof:
        return layer, proof
    result = Image.new("RGBA", layer.size)
    result.paste(tile, xy)
    return result, evidence
