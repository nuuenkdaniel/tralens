"""Small, short-lived renderer evidence for the idle reviewer.

Capture only pixels whose ownership is known while the native layers still
exist. Never turn on full diagnostic retention just to teach the evaluator.
"""

import hashlib
import json
import zlib
from base64 import b64decode, b64encode
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..rendering.balloon_relettering import _owned_tile

MAX_PLAN = 768 * 1024
MAX_AREA = 320_000
FILE = "visual-evidence.json"


def pack(array):
    return b64encode(zlib.compress(array.tobytes(), level=1)).decode("ascii")


def unpack(value, shape):
    n = int(np.prod(shape))
    if not 0 <= n <= MAX_AREA * 4:
        raise ValueError("Invalid review region")
    decoder = zlib.decompressobj()
    data = decoder.decompress(b64decode(value, validate=True), n + 1)
    if len(data) != n or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid review evidence")
    return np.frombuffer(data, np.uint8).reshape(shape)


def _flat_fill(i, row, artifacts, text, clean, overlays, erase):
    """Reconsider a flat fallback when a previous repair lost only its placement.

    The final renderer owns a different layer and a smaller mask. Recover the
    earlier clean plate only where BOTH attempts authorize the same pixels.
    """
    final = row["removal_fallback"]
    prior = row.get("reconstruction") or {}
    if (
        final.get("method") != "local_surface_occlusion"
        or final.get("visual_review")
        or final.get("status") != "removed_and_placed"
        or final.get("protected_source_pixels") != 0
        or prior.get("status") != "cleanup_candidate_only"
        or prior.get("method") not in ("learned_lama", "learned_sdxl")
    ):
        return
    x, y, r, b = box = final["bounds"]
    l, t, u, v = final["outlined_tile_bounds"]
    px, py, pr, pb = prior["bounds"]
    if (
        not (px <= x <= l < u <= r <= pr and py <= y <= t < v <= b <= pb)
        or max(r - x, b - y) > 512
        or overlays[y:b, x:r].any()
    ):
        return
    prefix = f"recovery-final-{i:03d}"
    mask = np.asarray(artifacts[prefix + "-commit-mask.png"]) != 0
    key = f"recovery-{i:03d}-{prior['selected_attempt']}"
    relative = (x - px, y - py, r - px, b - py)
    allowed = np.asarray(artifacts[key + "-commit-mask.png"].crop(relative)) != 0
    protected = np.asarray(artifacts[key + "-protected-mask.png"].crop(relative)) != 0
    if mask.sum() < 64 or (mask & (~allowed | protected)).any():
        return
    if erase is not None and (mask & ~erase[y:b, x:r]).any():
        return
    plate = np.asarray(clean.crop(box))
    if not np.array_equal(plate[mask], np.asarray(artifacts[prefix + "-cleanplate.png"])[mask]):
        return
    tile = artifacts[prefix + "-text.png"]
    if tile.size != (u - l, v - t) or tile.mode != "RGBA":
        return
    ink = np.zeros((*mask.shape, 4), np.uint8)
    ink[t - y : v - y, l - x : u - x] = np.asarray(tile)
    support = ink[:, :, 3] != 0
    published = np.asarray(text.crop(box))
    others = (published[:, :, 3] != 0) & ~support
    if not support.any() or not np.array_equal(ink[support], published[support]) or (others & mask).any():
        return
    replacement = np.asarray(artifacts[key + "-cleanplate.png"].crop(relative))
    flags = np.uint8(support) + 2 * np.uint8(others) + 4 * np.uint8(protected) + 24 * np.uint8(mask)
    return {
        "unit": i,
        "box": box,
        "method": final["method"],
        "flags": pack(flags),
        "ink": pack(ink[support]),
        "under": pack(plate[support]),
        "alternative": pack(replacement[mask]),
    }


def _outside_source(box, members, detections, inference):
    """Bound an optional mask extension by the detected lettering, excluding neighbors."""
    x, y, r, b = box
    own = np.zeros((b - y, r - x), np.uint8)
    other = np.zeros_like(own)
    for detection in detections:
        poly = np.asarray(detection["polygon"], np.int32) - np.int32([x, y])
        if (poly.max(axis=0) < 0).any() or (poly.min(axis=0) >= (r - x, b - y)).any():
            continue
        area = own if detection["source_id"] in members else other
        cv2.fillPoly(area, [poly], 1)
    # A rotated outline can continue into the detector's inference mask
    # outside its raw OCR rectangle. Never cross another detection.
    small = np.ones((5, 5), np.uint8)
    scope = cv2.dilate(own, np.ones((17, 17), np.uint8)) | cv2.dilate(np.uint8(inference), small)
    return (scope == 0) | (cv2.dilate(other, small) != 0)


def _region(i, row, rows, indices, artifacts, text, clean, composite, overlays, erase, detections):
    if row.get("status") == "automatic_composed" and row.get("cleanup_method") == "removal_with_outlined_target":
        return _flat_fill(i, row, artifacts, text, clean, overlays, erase)
    rec = row.get("reconstruction") or {}
    proof = row.get("layout") or {}
    if (
        rec.get("status") != "composed_unverified"
        or row.get("status") != "automatic_composed"
        or row.get("cleanup_method") != rec.get("method")
        or row.get("source_rotation")
        or row.get("effect_style")
        or proof.get("quarter_turn_clockwise")
        or proof.get("printed_rotation")
    ):
        return
    x, y, r, b = box = rec["bounds"]
    if (r - x) * (b - y) > MAX_AREA:
        return
    prefix = f"recovery-{i:03d}"
    key = f"{prefix}-{rec['selected_attempt']}"
    layer = artifacts.get(prefix + "-text.png")
    marker = artifacts.get(prefix + "-lettering-evidence.png")
    if layer is None or marker is None or not (anchor := marker.getbbox()):
        return
    if not _owned_tile(row, rows, artifacts, indices, text):
        return
    support = np.asarray(layer.getchannel("A")) > 0
    overlay = overlays[y:b, x:r]
    if (support & overlay).any():
        return
    protected = np.asarray(artifacts[key + "-protected-mask.png"]) > 0
    commit = np.asarray(artifacts[key + "-commit-mask.png"]) > 0
    if erase is not None:
        # A neighboring repair may extend beyond its own lettering support.
        # No mask extension or lettering shift can cross that repair.
        protected |= erase[y:b, x:r] & ~commit
    inference = np.asarray(artifacts[key + "-inference-mask.png"]) > 0
    others = overlay | ((np.asarray(text.crop(box).getchannel("A")) > 0) & ~support)
    plate = np.asarray(clean.crop(box))
    # All pixels outside our ink must be free of other interventions to
    # participate in the measurement, even in overlapping recovery crops.
    others |= ~support & np.any(plate != np.asarray(composite.crop(box)), axis=2)
    # One byte per pixel. In order: our ink, other layers, protected art,
    # committed removal, model context, source strokes, and (below) areas
    # excluded from any additional removal.
    flags = (
        np.uint8(support)
        + 2 * np.uint8(others)
        + 4 * np.uint8(protected)
        + 8 * np.uint8(commit)
        + 16 * np.uint8(inference)
        + 32 * np.uint8(np.asarray(marker) != 0)
    )
    if rec["method"] in ("learned_lama", "classical_telea_unverified", "learned_sdxl"):
        flags |= 64 * np.uint8(_outside_source(box, row["binding"]["member_ids"], detections, inference))
    return {
        "unit": i,
        "box": box,
        "anchor": anchor,
        "size": proof.get("size", 0),
        "backing": bool(proof.get("contrast_backing")),
        "single_line": bool(proof.get("draw_text"))
        and "\n" not in proof["draw_text"]
        and proof.get("horizontal_scale", 1) == 1,
        "method": rec["method"],
        "flags": pack(flags),
        "ink": pack(np.asarray(layer)[support]),
        "under": pack(plate[support]),
    }


def _whole_word(row, region, fonts):
    """Keep a badly fragmented word intact on a narrow vertical label.

    Use the renderer's verified face and original em size. Only keep a
    raster wholly inside the old ink footprint. No strings or font bytes
    have to be kept for the background worker.
    """
    proof = row["layout"]
    text = row["binding"]["text"]
    lines = proof.get("lines", [])
    face = row.get("font_selection", {})
    l, t, r, b = region["anchor"]
    size = region["size"]
    if (
        len(lines) < 3
        or not 3 <= len(text) <= 24
        or not 12 <= size <= 128
        or "".join(lines) != text
        or text != proof.get("original_text")
        or any(c.isspace() for c in text)
        or not text.isascii()
        or not any(c.isalpha() for c in text)
        or not face.get("exact_target_preserved")
        or face.get("selected_id") not in fonts
        or b - t < 1.4 * (r - l)
    ):
        return
    x, y, right, bottom = region["box"]
    flags = unpack(region["flags"], (bottom - y, right - x))
    support = flags & 1 != 0
    x, y, w, h = cv2.boundingRect(np.uint8(support))
    if h < 2 * w:
        return
    data, coverage = fonts[face["selected_id"]]
    if any(ord(c) not in coverage for c in text):
        return
    font = ImageFont.truetype(BytesIO(data), size)
    stroke = max(2, round(size * 0.08))
    left, top, right, bottom = font.getbbox(text, stroke_width=stroke)
    if not (0 < right - left <= h and 0 < bottom - top <= w):
        return
    old = unpack(region["ink"], (support.sum(), 4))
    backing = old[old[:, 3] == 225]
    if len(backing) < 128:
        return
    fill, rim = ("black", "white") if np.median(backing[:, :3]) > 127 else ("white", "black")
    tile = Image.new("RGBA", (right - left, bottom - top))
    ImageDraw.Draw(tile).text((-left, -top), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=rim)
    tile = tile.transpose(Image.Transpose.ROTATE_270)
    layer = Image.new("RGBA", (support.shape[1], support.shape[0]))
    layer.paste(tile, (x + (w - tile.width) // 2, y + (h - tile.height) // 2))
    ink = np.asarray(layer)
    if np.any((ink[:, :, 3] > 0) & (~support | (flags & 6 != 0))):
        return
    region["whole_word"] = pack(ink[support])


def capture(clean, text, composite, rows, artifacts, overlays, detections, png, *, erase=None, fonts=None):
    indices = {r["unit_id"]: i for i, r in enumerate(rows)}
    regions = []
    size = 0
    order = sorted(enumerate(rows), key=lambda item: not (item[1].get("layout") or {}).get("contrast_backing"))
    for i, row in order:
        if len(regions) >= 16 or size >= MAX_PLAN - 16384:
            break
        try:
            region = _region(i, row, rows, indices, artifacts, text, clean, composite, overlays, erase, detections)
            if region and region.get("backing") and fonts:
                _whole_word(row, region, fonts)
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        if region:
            cost = len(json.dumps(region))
            if size + cost <= MAX_PLAN - 16384:
                regions.append(region)
                size += cost
    avoid = []
    for detection in detections:
        xs, ys = zip(*detection["polygon"])
        avoid.append(list(map(int, (min(xs), min(ys), max(xs) + 1, max(ys) + 1))))
    plan = json.dumps(
        {"regions": regions, "avoid": avoid, "final": hashlib.sha256(png).hexdigest()}, separators=(",", ":")
    ).encode()
    if len(plan) > MAX_PLAN:
        raise ValueError("Review evidence too large")
    return plan
