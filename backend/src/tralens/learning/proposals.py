"""Generate bounded alternatives to an already published, complete page."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ..rendering import visual_quality as visual
from .capture import MAX_AREA, unpack


@dataclass
class Pair:
    unit: int
    kind: str
    box: tuple
    image: Image.Image
    features: np.ndarray | None
    priority: float
    context: tuple | None = None


def _soften(ink, size):
    # Compact lettering paints a 225-alpha rectangle BEFORE outlining the
    # glyphs. Only attenuate this known color away from the outlines. Never
    # turn the antialiased glyphs themselves into a guessed binary font.
    gray = cv2.cvtColor(ink, cv2.COLOR_RGBA2GRAY)
    alpha = ink[:, :, 3]
    backing = alpha == 225
    if backing.sum() < 128:
        return
    light = np.median(gray[backing]) >= 128
    paper = (gray == (255 if light else 0)) & (alpha >= 218) & (alpha <= 230)
    core = (alpha > 128) & ((gray < 180) if light else (gray > 75))
    if core.sum() < 64:
        return
    distance = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, 5)
    fade = np.clip((distance / max(1, size) - 0.105) / 0.145, 0, 1)
    alt = ink.copy()
    alt[:, :, 3][paper] = np.rint(alpha[paper] * (1 - fade[paper])).astype(np.uint8)
    return alt


def _shift(view, support, blocked, size):
    """Search integer translations on one connected balloon, preserving the exact raster."""
    if not view.valid or view.surface.mean() > 0.90 or view.surface[support].mean() < 0.8:
        return
    x, y, w, h = cv2.boundingRect(np.uint8(support))
    l, t, sw, sh = view.bounds
    if sw < w or sh < h or max(sw, sh) > 4 * max(w, h):
        return
    inside = np.float32(support[y : y + h, x : x + w])
    # Integrate clearance over glyphs, not their bounding box. A larger
    # distance to the rim is useful up to about half an em.
    penalties = np.maximum(0, 0.55 - view.distance / size) ** 2
    penalties[~view.surface | blocked] = 3
    cost = cv2.matchTemplate(penalties, inside, cv2.TM_CCORR) / inside.sum()
    yy, xx = np.indices(cost.shape)
    dx, dy = (xx - x), (yy - y)
    travel = np.hypot(dx, dy) / size
    offset = np.hypot(xx + (w - sw) / 2 - l, yy + (h - sh) / 2 - t) / size
    cost = cost + 0.04 * offset + 0.012 * travel
    cost[travel > 0.85] = np.inf
    b, a = np.unravel_index(cost.argmin(), cost.shape)
    if travel[b, a] < 0.16 or cost[y, x] - cost[b, a] < 0.012:
        return
    moved = np.roll(support, (b - y, a - x), axis=(0, 1))
    if (moved & (blocked | ~view.surface)).any() or view.distance[moved].min() < min(
        view.distance[support].min(), size * 0.20
    ):
        return
    return int(b - y), int(a - x)


def _letters(plate, flags, ink, region, *, teacher_review=False):
    active = flags & 1 != 0
    size = region["size"]
    if not 12 <= size <= 128 or not active.any():
        return
    view = visual.Paper(plate, region["anchor"])
    if not view.valid:
        return
    if teacher_review and "whole_word" in region:
        alt = np.zeros_like(ink)
        alt[active] = unpack(region["whole_word"], (active.sum(), 4))
        importance = 3.0
    elif region["backing"]:
        alt = _soften(ink, size)
        if alt is None:
            return
        importance = 3.0
    else:
        # A nearby line may belong to a second OCR unit in the same bubble.
        # Reserve a reading gap even if the two glyph masks are disjoint.
        gap = visual._dilate(flags & 2 != 0, 2 * max(2, round(size * 0.21)) + 1)
        offset = _shift(view, active, gap | (flags & 4 != 0), size)
        if not offset:
            return
        alt = np.roll(ink, offset, axis=(0, 1))
        importance = float(np.hypot(*offset) / size)
    values = []
    for layer in (ink, alt):
        x, y, w, h = cv2.boundingRect(layer[:, :, 3])
        feature = view.features(layer[y : y + h, x : x + w], (x, y), size, 1)
        if feature is None:
            return
        # Distance to the balloon's center is different from the OCR anchor.
        l, t, sw, sh = view.bounds
        values.append([*feature, np.hypot(x - l + (w - sw) / 2, y - t + (h - sh) / 2) / size])
    return plate, alt, "lettering", np.float32(values), importance


def _enclosed_ink(source, flags):
    """Find whole, neutral source glyphs inside a white balloon.

    A broad inpainting mask can straddle the tips of a burst. Only remove
    strokes completely enclosed by paper. Keep the original art right up to
    the edge, including its antialiasing.
    """
    mask, marker = (flags & bit != 0 for bit in (8, 32))
    if mask.sum() < 250 or (mask & (flags & 6 != 0)).any():
        return
    white = source.min(2) >= 236
    dark = (source.max(2) < 105) & (np.ptp(source, axis=2) < 35) & mask
    if white[mask].mean() < 0.4 or dark.sum() < 128 or marker[dark].mean() < 0.85:
        return
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(~white))
    area = stats[:, cv2.CC_STAT_AREA]

    def count(region):
        return np.bincount(labels[region], minlength=n)

    enclosed = (count(marker) >= area * 0.6) & (count(mask) == area) & (count(dark) >= 3)
    enclosed[0] = False
    enclosed[np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = False
    strokes = enclosed[labels]
    if enclosed.sum() < 3 or not strokes[dark].all():
        return
    # Avoid restoring a second, differently colored line in the same mask.
    if (marker & mask & ~strokes & ~white).sum() > 0.05 * (marker & mask).sum():
        return
    return strokes


def _fit_line(source, plate, flags, ink, region):
    """Fit a single overspilling line without reducing type height."""
    size = region["size"]
    if not region.get("single_line") or region["backing"] or not 16 <= size <= 96:
        return
    x, y, w, h = cv2.boundingRect(ink[:, :, 3])
    if not 0.45 * size <= h <= 1.18 * size or w < 3.5 * size:
        return
    strokes = _enclosed_ink(source, flags)
    if strokes is None:
        return
    mask = flags & 8 != 0
    clean = plate.copy()
    clean[mask] = source[mask]
    clean[strokes] = 255
    view = visual.Paper(clean, region["anchor"])
    if not view.valid or view.dark or view.surface.mean() > 0.55 or not view.surface[strokes].all():
        return

    def core(layer):
        return np.uint8((layer[:, :, 3] >= 128) & (layer[:, :, :3].max(2) < 128))

    old = core(ink)
    if old.sum() < 180 or not 0.62 <= view.surface[old > 0].mean() <= 0.965:
        return
    blocked = visual._dilate(flags & 2 != 0, 9) | (flags & 4 != 0)
    cost = np.float32(np.maximum(0, 0.2 * size - view.distance) ** 2)
    cost[blocked | ~view.surface] += 10 * size
    tile = Image.fromarray(ink[y : y + h, x : x + w])
    count = cv2.connectedComponents(old)[0]
    # Try an integer move first, then the widest legible fit. A lost
    # punctuation dot or two merged strokes invalidate the candidate.
    for ratio in (1.0, 0.94, 0.90, 0.86, 0.82, 0.78, 0.76, 0.74, 0.72):
        tw = round(w * ratio)
        resized = np.asarray(tile.resize((tw, h), Image.Resampling.LANCZOS))
        key = core(resized)
        if cv2.connectedComponents(key)[0] != count or key.sum() < 0.9 * ratio * old.sum():
            continue
        loss = cv2.matchTemplate(cost, np.float32(key), cv2.TM_CCORR) / key.sum()
        yy, xx = np.ogrid[: loss.shape[0], : loss.shape[1]]
        loss += 0.4 * ((xx - x + (tw - w) / 2) ** 2 + (yy - y) ** 2) / size**2
        t, l = np.unravel_index(loss.argmin(), loss.shape)
        if max(abs(t - y), abs(l - x + (tw - w) / 2)) > size * 0.7:
            continue
        area = np.s_[t : t + h, l : l + tw]
        if (blocked[area] & (resized[:, :, 3] > 0)).any() or view.distance[area][key > 0].min() < max(
            2, round(size * 0.06)
        ):
            continue
        layer = np.zeros_like(ink)
        layer[area] = resized
        # A joint edit does not establish which individual change helped.
        return clean, layer, "combined", None, 2.5


def _complete_strokes(source, flags, size):
    """Follow cut tips of high-contrast lettering on a painted background.

    Require several supported components. A line exiting the neighborhood
    (hair, a border or a screentone) is never treated as a clipped glyph.
    """
    mask, marker = flags & 8 != 0, flags & 32 != 0
    if not marker.any() or not (12 <= size <= 128):
        return mask
    # Halftone dots and narrow black balloon rims pass the same contrast
    # test as clipped strokes. Keep their original, separately audited masks.
    ring = visual._dilate(mask, 21) & ~mask
    if ring.sum() < 32 or np.mean(np.ptp(source[ring], axis=1) > 20) < 0.5:
        return mask
    gray = visual._gray(source)
    median = np.median(gray[mask])
    if median < 130 or np.mean(gray[mask] > 244) > 0.80:
        return mask
    margin = min(10, max(3, round(0.22 * size)))
    allowed = visual._dilate(mask, 2 * margin + 1) & (flags & 6 == 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < np.clip(median - 70, 80, 112)))
    known = np.bincount(labels[mask], minlength=n)
    marked = np.bincount(labels[marker], minlength=n)
    total = stats[:, cv2.CC_STAT_AREA]
    supported = (total >= 10) & (known >= total * 0.72) & (marked >= total * 0.32)
    supported[0] = False
    if supported.sum() < 2:
        return mask
    # Painted sound effects often use white lettering inside black contours.
    # Include enclosed highlights only when two independent, mostly supported
    # outlines share that style. This avoids clearing a nearby panel edge.
    outlines = []
    for index in np.flatnonzero(
        (known >= total * 0.48) & (marked >= total * 0.08) & (total >= 48) & (total < mask.sum() * 0.45)
    )[:12]:
        if not index:
            continue
        component = labels == index
        contours, _ = cv2.findContours(np.uint8(component), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = cv2.drawContours(np.zeros_like(gray), contours, -1, 1, -1) != 0
        holes = filled & ~component
        if (
            holes.sum() > total[index] * 0.3
            and np.mean(gray[holes] > 215) > 0.6
            and filled[mask].sum() >= filled.sum() * 0.45
        ):
            outlines.append(filled)
    if len(outlines) >= 2:
        extended = visual._dilate(np.logical_or.reduce(outlines), 5) & ~mask
        reach = visual._dilate(mask, 2 * min(28, round(0.9 * size)) + 1) & (flags & 6 == 0)
        if not (extended & ~reach).any() and extended.sum() < 0.23 * mask.sum():
            return mask | extended
    # A detached dot is admissible only right next to a recognized stroke,
    # with some of its own letter evidence and no connection to outside art.
    nearby = visual._dilate(supported[labels], 2 * max(margin, round(0.30 * size)) + 1)
    dots = (total <= max(16, size**2 * 0.05)) & (marked >= 2) & (known >= total * 0.20)
    dots &= np.bincount(labels[nearby], minlength=n) > 0
    accept = (supported | dots) & (known < total)
    accept[np.unique(labels[~allowed])] = False
    accept[0] = False
    if not accept.any():
        return mask
    extension = visual._dilate(accept[labels], 5) & ~mask
    if (extension & ~allowed).any() or extension.sum() > mask.sum() * 0.08:
        return mask
    return mask | extension


def _outlined_strokes(source, flags, size):
    """Look for repeated bright strokes surrounded by one dominant ink hue.

    Secondary strokes may be visible to the detector but only used as
    context by the first pass. Never promote this wider context directly.
    """
    mask, inference, marker = (flags & bit != 0 for bit in (8, 16, 32))
    room = inference & ~mask
    if not 12 <= size <= 128 or room.sum() < 100 or mask.sum() < 200 or marker.sum() < 100:
        return
    light = source.min(2) > 210
    if (light & marker).sum() < max(60, marker.sum() * 0.05):
        return
    hue, saturation, value = cv2.split(cv2.cvtColor(source, cv2.COLOR_RGB2HSV))
    rim = (saturation > 100) & (value > 120) & visual._dilate(light, 9)
    seed = rim & marker
    if seed.sum() < max(120, marker.sum() * 0.13):
        return
    counts = np.bincount(hue[seed], minlength=180)
    center = np.argmax(sum(np.roll(counts, i) for i in range(-6, 7)))
    d = np.abs(hue.astype(int) - center)
    rim &= np.minimum(d, 180 - d) <= 7
    if rim[seed].mean() < 0.86 or (room & rim).sum() < max(60, seed.sum() * 0.12):
        return
    core = light & visual._dilate(rim, 7)
    if (room & core).sum() < 40:
        return
    radius = int(np.clip(round(size * 0.35), 7, 18))
    near = visual._dilate(inference, 2 * radius + 1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(visual._dilate(core, 3)))

    def pixels(area):
        return np.bincount(labels[area], minlength=count)

    total = stats[:, cv2.CC_STAT_AREA]
    supported = (pixels(core) > 2) & (pixels(rim) > 2) & (pixels(near) > 0.45 * total) & (total < size**2)
    supported[0] = False
    if supported.sum() < 3:
        return
    outlines = visual._dilate(supported[labels], 9)
    if outlines[room].mean() < 0.5:
        return
    extension = (outlines | inference) & ~mask
    if (extension & (flags & (2 | 4 | 64) != 0)).any() or extension.sum() > mask.sum():
        return
    return mask | extension


def _repair(source, plate, flags, ink, region, restore, teacher_review):
    # Local training only compares Telea with LaMa and LaMa with Navier-Stokes.
    if not teacher_review and region["method"] == "learned_sdxl":
        return
    if max(flags.shape) > 512 or region["method"] not in (
        "classical_telea_unverified",
        "learned_lama",
        "learned_sdxl",
        "local_surface_occlusion",
    ):
        return
    mask, inference = flags & 8 != 0, flags & 16 != 0
    protected = flags & 6 != 0
    if mask.sum() < 64 or (mask & (~inference | protected)).any():
        return
    expanded = False
    if teacher_review and "alternative" not in region:
        wider = _outlined_strokes(source, flags, region["size"])
        if wider is None and region["method"] == "classical_telea_unverified":
            wider = _complete_strokes(source, flags, region["size"])
        if wider is not None and (wider & ~mask).any() and not (wider & ~mask & (flags & (2 | 4 | 64) != 0)).any():
            expanded = True
            mask = wider
            inference = inference | mask
    view = visual.Repair(source, mask, protected)
    if not view.valid:
        return
    if region["method"] == "local_surface_occlusion":
        ring = visual._dilate(mask, 13) & ~mask & ~protected
        if not teacher_review or ring.sum() < 128 or visual._gray(source)[ring].std() < 12:
            return
        candidate = plate.copy()
        candidate[mask] = unpack(region["alternative"], (mask.sum(), 3))
    elif region["method"] == "learned_lama" and not expanded:
        candidate = cv2.inpaint(source, np.uint8(inference), 3, cv2.INPAINT_NS)
    elif restore is not None:
        candidate = restore(source, inference)
    else:
        return
    alt = plate.copy()
    alt[mask] = candidate[mask]
    delta = cv2.absdiff(alt, plate).max(2)
    if (delta > 12).sum() < 48:
        return
    # Even a unanimous teacher cannot erase a strong surviving contour.
    from ..rendering import line_continuity

    bridges = line_continuity.bridges(source, inference | protected, mask)
    if bridges and line_continuity.error(alt, bridges) > line_continuity.error(plate, bridges):
        return
    values = np.stack([view.features(image) for image in (plate, alt)])
    importance = 2.0 if "alternative" in region else min(1.0, float(delta[mask].mean() / 48))
    return alt, ink, "repair", values, importance


def _compose(plate, ink):
    return Image.alpha_composite(Image.fromarray(plate).convert("RGBA"), Image.fromarray(ink)).convert("RGB")


def _conflict(page, a, b):
    """Slanted, disjoint removal masks can share a corner of their bounding boxes."""
    x, y, r, d = a.box
    u, v, w, h = b.box
    l, t, right, bottom = max(x, u), max(y, v), min(r, w), min(d, h)
    if l >= right or t >= bottom:
        return False
    if a.kind != "repair" or b.kind != "repair":
        return True
    before = np.asarray(page.crop((l, t, right, bottom)))
    left = np.asarray(a.image.crop((l - x, t - y, right - x, bottom - y)))
    right_image = np.asarray(b.image.crop((l - u, t - v, right - u, bottom - v)))
    return bool((np.any(left != before, 2) & np.any(right_image != before, 2)).any())


def proposals(source, final, regions, restore=None, limit=6, *, teacher_review=False):
    if source.size != final.size or source.mode != "RGB" or final.mode != "RGB":
        raise ValueError("Original and translated pages must be matched RGB images")
    pairs = []
    for region in regions:
        x, y, r, b = box = region["box"]
        h, w = b - y, r - x
        if not (0 <= x < r <= final.width and 0 <= y < b <= final.height and w * h <= MAX_AREA):
            raise ValueError("Invalid region bounds")
        flags = unpack(region["flags"], (h, w))
        support = flags & 1 != 0
        old = np.asarray(final.crop(box))
        ink = np.zeros((h, w, 4), np.uint8)
        ink[support] = unpack(region["ink"], (support.sum(), 4))
        plate = old.copy()
        plate[support] = unpack(region["under"], (support.sum(), 3))
        if np.any(support & (flags & 2 != 0)) or not np.array_equal(np.asarray(_compose(plate, ink)), old):
            continue
        choice = (
            None if "alternative" in region else _letters(plate, flags, ink, region, teacher_review=teacher_review)
        )
        if not choice:
            original = np.asarray(source.crop(box))
            if teacher_review and "alternative" not in region:
                choice = _fit_line(original, plate, flags, ink, region)
            if not choice:
                choice = _repair(original, plate, flags, ink, region, restore, teacher_review)
        if not choice:
            continue
        background, layer, kind, values, importance = choice
        new = _compose(background, layer)
        diff = cv2.absdiff(old, np.asarray(new)).max(2)
        if np.any((diff != 0) & (flags & 2 != 0)) or (diff > 12).sum() < 48:
            continue
        u, v, tw, th = cv2.boundingRect(diff)
        tight = x + u, y + v, x + u + tw, y + v + th
        l, t, rw, rh = cv2.boundingRect(np.uint8((diff > 0) | support))
        context = (x + l, y + t, x + l + rw, y + t + rh)
        pairs.append(
            Pair(region["unit"], kind, tight, new.crop((u, v, u + tw, v + th)), values, importance, context)
        )
    selected = []
    for pair in sorted(pairs, key=lambda p: -p.priority):
        if not any(_conflict(final, pair, q) for q in selected):
            selected.append(pair)
            if len(selected) >= limit:
                break
    return selected
