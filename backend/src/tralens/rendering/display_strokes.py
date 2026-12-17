"""Recover large low-confidence display lettering by measuring its ink, never its wording."""

import subprocess
import time

import cv2
import numpy as np
from PIL import Image

from . import aggressive, outlined_sound_cleanup as sounds, reconstruction as rec


def _grow(mask, radius):
    size = 2 * radius + 1
    return cv2.dilate(np.uint8(mask), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) != 0


def _outlined(gray, own, blocked, width):
    """Look for repeated enclosed white strokes with a dark band of consistent width."""
    paper = np.uint8(gray > 230)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(paper)
    if count > 3000:
        return None
    ink = gray < 120
    distance = cv2.distanceTransform(paper, cv2.DIST_L2, 5)
    scale = max(2, min(4, round(width / 160)))
    pad = 3 * scale
    seeds, accents = [], []
    for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (
            area < 4 * scale**2
            or max(w, h) > width * 0.46
            or min(x, y, gray.shape[0] - y - h, gray.shape[1] - x - w) < pad
        ):
            continue
        roi = np.s_[y - pad : y + h + pad, x - pad : x + w + pad]
        body = labels[roi] == i
        if blocked[roi][body].any() or not scale <= distance[roi][body].max() <= 3.5 * scale:
            continue
        # The second band distinguishes an outline from a highlight in solid hair.
        edge = cv2.distanceTransform(np.uint8(~body), cv2.DIST_L2, 5)
        inside = (edge >= 2) & (edge < scale + 1)
        outside = (edge >= 2.25 * scale) & (edge < pad)
        if ink[roi][inside].mean() > 0.91 and ink[roi][outside].mean() < 0.50:
            if own[roi][body].mean() > 0.70:
                seeds.append(i)
            elif max(w, h) < 10 * scale:
                accents.append(i)
    if len(seeds) < 4:
        return None
    core = np.isin(labels, seeds)
    if core.sum() < own.sum() * 0.055 or cv2.boundingRect(np.uint8(core))[2] < width * 0.55:
        return None
    # Recover a disconnected punctuation dot just outside the detected strip.
    if accents:
        near = np.unique(labels[_grow(core, 6 * scale)])
        core |= np.isin(labels, np.intersect1d(accents, near))
    nearby = _grow(core, 2 * scale)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink))
    keep = np.bincount(labels[nearby], minlength=count) > 0.90 * stats[:, 4]
    keep[0] = False
    return _grow(core | (ink & (nearby | keep[labels])), 2)


def _brush(gray, own, blocked, width):
    """Dry-brush marks have thick cores, textured edges and an unprinted margin."""
    scale = max(3, round(width / 180))
    ink = gray < 150
    distance = cv2.distanceTransform(np.uint8(ink), cv2.DIST_L2, 5)
    thick = distance >= scale
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(_grow(thick, 2)))
    seeds = np.zeros_like(own)
    found = 0
    pad = 3 * scale + 1
    for i, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if max(w, h) < 12 * scale or min(w, h) < 6 * scale or area < 12 * scale:
            continue
        roi = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
        body = (labels[roi] == i) & thick[roi]
        if distance[roi][body].max() > 3.75 * scale or blocked[roi][body].any():
            continue
        zone = _grow(body, 2 * scale)
        dark = zone & ink[roi]
        fringe = _grow(zone, 3) & ~zone
        if (
            fringe.any()
            and own[roi][dark].mean() >= 0.70
            and (gray[roi][dark] > 20).mean() > 0.22
            and (gray[roi][fringe] > 238).mean() > 0.72
        ):
            seeds[roi] |= body
            found += 1
    if found < 3 or not 0.02 * own.sum() <= seeds.sum() <= 0.16 * own.sum():
        return None
    _, _, w, h = cv2.boundingRect(np.uint8(seeds))
    if w < width * 0.65 or h < cv2.boundingRect(np.uint8(own))[3] * 0.40:
        return None
    return _grow(seeds, 3 * scale)


def _painted(pixels, own, blocked):
    """Find a compact, repeated dark pigment even where a painted effect crosses a gutter."""
    _, _, w, h = cv2.boundingRect(np.uint8(own))
    if min(w, h) < 90 or max(w, h) > 640:
        return None
    samples = pixels[own]
    dark = samples[(samples.max(1) < 146) & (np.ptp(samples, 1) > 22)]
    if len(dark) < 0.05 * len(samples):
        return None
    bins = dark.astype(np.int16) // 16
    keys = bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2]
    mode = dark[keys == np.argmax(np.bincount(keys))]
    if len(mode) < 0.035 * len(samples):
        return None
    color = np.median(mode, axis=0).astype(np.int16)
    distance = np.abs(pixels.astype(np.int16) - color).max(2)
    core = distance <= 15
    size = (core & own).sum()
    if not 0.048 * len(samples) <= size <= 0.34 * len(samples) or own.all() or core[~own].mean() > 0.02:
        return None
    # Matching pigment can also occur in the painting. Require well-separated
    # solid components, dominated by that pigment, clustered at the source.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(distance <= 26))
    if count > 4096:
        return None
    margin = min(48, round(min(w, h) * 0.20))
    near = cv2.dilate(np.uint8(own), np.ones((2 * margin + 1,) * 2, np.uint8)) != 0
    selected = []
    for k, (x, y, width, height, area) in enumerate(stats[1:].tolist(), 1):
        if area < max(36, size * 0.003) or min(width, height) < 3:
            continue
        roi = np.s_[y : y + height, x : x + width]
        body = labels[roi] == k
        if core[roi][body].mean() < 0.60 or near[roi][body].mean() < 0.55 or blocked[roi][body].any():
            continue
        if not own[roi][body].any() and height < 1.5 * width:
            continue
        selected.append(k)
    mask = np.isin(labels, selected)
    if (
        len(selected) < 3
        or not 0.93 * size < mask.sum() < 1.65 * size
        or (core & own & ~mask).sum() > 0.12 * size
    ):
        return None
    return _grow(mask, 3) & ~blocked, color.tolist()


def measure(pixels, own, blocked):
    _, _, width, height = cv2.boundingRect(np.uint8(own))
    if width < 200 or height < 70 or np.mean(np.ptp(pixels, axis=2) > 24) > 0.03:
        return None
    gray = pixels.max(2)
    mask = _outlined(gray, own, blocked, width)
    light = mask is not None
    if not light:
        mask = _brush(gray, own, blocked, width)
    if mask is None:
        return None
    # White knockout around lettering can leave a second, pale copy over line art.
    # Only extend through paper, never through the surviving dark lines.
    if light:
        mask |= _grow(mask, 7) & (gray >= 235)
    ink = np.uint8(gray < 120)
    for shape in ((1, max(48, width // 3)), (max(56, height // 2), 1)):
        mask &= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(shape, np.uint8)) == 0
    mask &= ~blocked
    if mask.sum() < 0.08 * own.sum():
        return None
    return mask, light


def finish(rgb, clean, text, layout, erase, raw, rows, source, backend, artifacts, font_resolver, style):
    """Reserve the exact rendition before repairing any stroke. Failure retains the ordinary fallback."""
    pending = [
        (i, row)
        for i, row in enumerate(rows)
        if row.get("status") == "skipped"
        and len(row.get("binding", {}).get("member_ids", [])) == 1
        and row.get("reason_code") in ("uncorroborated_source", "coverage_uncertain_geometry")
        and (row.get("large_display") or row.get("painted_display"))
    ]
    if not pending:
        return clean, text, []
    original = np.asarray(rgb)
    plate = np.asarray(clean).copy()
    geometry = aggressive.Geometry(raw, rgb.size)
    reports = []
    deadline, budget = time.monotonic() + 120, rec.Budget()
    for i, row in pending[:4]:
        if time.monotonic() >= deadline:
            break
        binding = row["binding"]
        ids = binding["member_ids"]
        try:
            reserved = layout | erase | (np.asarray(text.getchannel("A")) != 0)
            zone, own, blocked = geometry.local(ids, reserved, margin=64, maximum_side=896)
            x, y, right, bottom = zone
            roi = np.s_[y:bottom, x:right]
            pixels = original[roi]
            pigment = _painted(pixels, own, blocked) if row.get("painted_display") else None
            color = None
            if pigment is not None:
                mask, color = pigment
                light = False
            elif row.get("large_display"):
                result = measure(pixels, own, blocked)
                if result is None:
                    continue
                mask, light = result
            else:
                continue
            # A trailing accent or an arched effect can extend over a face.
            # Place the English on the dense band, away from protruding tips.
            l, _, w, _ = cv2.boundingRect(np.uint8(mask))
            density = mask.sum(axis=1)
            t, b = map(int, np.flatnonzero(density >= density.max() * 0.5)[[0, -1]])
            if b - t < 40:
                continue
            height = min(b - t - 20, 160000 // max(1, w))
            frame = l + 12, (t + b - height) // 2, l + w - 12, (t + b + height) // 2
            target = dict(
                style,
                fill=[255 if light else 0] * 3,
                outline_fill=[0 if light else 255] * 3,
                outline=3 if light else 4,
                max_size=max(style["max_size"], min(112, round((b - t) * 0.70))),
            )
            line = geometry.raw[(type(ids[0]).__name__, ids[0])]
            angle = row.get("source_rotation")
            if not angle and len(line["polygon"]) == 4:
                a, b, c, d = np.array(line["polygon"], dtype=float)
                dx, dy = b - a + c - d
                if dx > 0 and 0.07 * dx < abs(dy) < 0.50 * dx:
                    angle = float(-np.degrees(np.arctan2(dy, dx)))
            if color is not None:
                target.update(fill=color, outline=2)
                if not angle:
                    yy, xx = np.nonzero(mask)
                    low, high = np.percentile(xx, [30, 70])
                    if high - low > 0.2 * w:
                        rise = np.median(yy[xx <= low]) - np.median(yy[xx >= high])
                        angle = float(np.clip(np.degrees(np.arctan2(rise, 0.7 * w)), -40, 40))
            font = font_resolver(row)
            for inset in (0, w // 10, w // 5):
                room = frame[0] + inset, frame[1], frame[2] - inset, frame[3]
                fit = sounds.source_centered_lettering(
                    binding["text"], *font, room, blocked, target, wrap=True, source_angle=angle
                )
                if fit is not None:
                    break
            if fit is None:
                continue
            layer, (px, py), proof = fit
            selected = rec.region_backend(backend, pixels, mask, prefer_structure=color is not None)
            if selected is None:
                restored = sounds.classical_repair(pixels, mask)
                requests = []
            else:
                reserved[roi] |= blocked
                restored, requests = sounds.tile_repair(
                    original, zone, mask, reserved, source, binding, selected, deadline, budget, backend
                )
        except rec.BindingError:
            raise
        except (ValueError, OSError, MemoryError, RuntimeError, subprocess.SubprocessError, cv2.error):
            continue
        plate[roi][mask] = restored[mask]
        erase[roi] |= mask
        px, py = px + x, py + y
        text.alpha_composite(layer, dest=(px, py))
        layout[py : py + layer.height, px : px + layer.width] |= np.asarray(layer.getchannel("A")) != 0
        gl, gt, _, _ = layer.getchannel("A").getbbox()
        proof.update(page_tile_offset=[px, py], glyph_page_origin=[px + gl, py + gt])
        method = "painted_display" if color is not None else "outlined_display" if light else "brush_display"
        row.update(
            status="automatic_composed",
            reason_code=None,
            reason=None,
            cleanup_method=method,
            render_quality="best_effort",
            layout=proof,
        )
        artifacts[f"display-{i}-commit.png"] = Image.fromarray(np.uint8(mask) * 255)
        artifacts[f"display-{i}-text.png"] = layer
        reports.append(
            dict(
                status="composed",
                method=method,
                bounds=zone,
                source_ids=ids,
                reconstructed_pixels=int(mask.sum()),
                requests=requests,
            )
        )
    return Image.fromarray(plate), text, reports
