"""Independent visual checks for ink left behind and damaged balloon outlines."""

import cv2
import numpy as np


def enclosed_paper(source, prior, mask, blocked):
    """Offer the original, unbroken rim around a small, closed oval of paper.

    A repair near a border can pull the black outline inward. Find the light
    interior in the original pixels before evaluating the proposed repair.
    Only take ownership of an oval dominated by this one lettering instance.
    """
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray > 215), connectivity=4)
    if n > 8192:
        return
    votes = np.bincount(labels[mask], minlength=n)
    votes[0] = 0
    k = votes.argmax()
    x, y, w, h, size = map(int, stats[k])
    if (
        votes[k] < 0.2 * mask.sum()
        or min(w, h) < 26
        or max(w, h) > 240
        or not 0.40 < size / (w * h) < 0.78
        or min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) < 3
    ):
        return
    hull = cv2.convexHull(cv2.findNonZero(np.uint8(labels == k)))
    if len(hull) < 8:
        return
    inside = cv2.fillConvexPoly(np.zeros_like(gray), hull, 1) != 0
    ellipse = cv2.ellipse(np.zeros_like(gray), cv2.fitEllipse(hull), 1, -1) != 0
    if (
        (blocked & inside).any()
        or (mask & inside).sum() < 0.82 * mask.sum()
        or (mask & inside).sum() < 0.34 * inside.sum()
        or (ellipse ^ inside).sum() > 0.14 * inside.sum()
    ):
        return
    rim = (cv2.dilate(np.uint8(inside), np.ones((5, 5), np.uint8)) != 0) & ~inside
    ink = inside & (gray < 120)
    if (
        (gray[rim] < 160).mean() < 0.65
        or ink.sum() < 60
        or mask[ink].mean() < 0.72
        or np.ptp(source[inside], axis=1).mean() > 4
    ):
        return
    # A convex hull may include several dark antialiased border pixels. Keep
    # the original boundary and only clean connected ink supported by the mask.
    count, strokes = cv2.connectedComponents(np.uint8(inside & (gray < 215)))
    support = np.bincount(strokes[mask], minlength=count) > 0
    support[0] = False
    additional = support[strokes] & ~mask
    if additional.sum() > 0.12 * inside.sum():
        return
    sample = source[labels == k]
    tone = np.median(sample, axis=0)
    if tone.min() < 245 or np.std(sample, axis=0).mean() > 12:
        return
    trial = prior.copy()
    trial[mask & ~inside] = source[mask & ~inside]
    trial[(mask & inside) | additional] = tone
    # A concave tail or notch can be inside the hull. Never clear more
    # unmasked ink than the damage we can establish in the original edit.
    restored = (cv2.absdiff(prior, trial).max(2) > 32) & mask
    if additional.sum() > restored.sum():
        return

    def error(rgb):
        delta = np.abs(rgb.astype(np.int16) - tone)
        missing = cv2.absdiff(rgb, source)[rim & mask]
        return float(delta[inside].mean() + (missing.mean() if missing.size else 0))

    before, after = error(prior), error(trial)
    if before < after + 6:
        return
    return trial, additional, {'selected': 'enclosed_paper', 'original': round(before, 3), 'best': round(after, 3)}


def detached_ink(source, prior, mask, blocked, probability):
    """Catch a clipped stroke beside a proven removal on uniform light paper."""
    if probability is None or np.mean(probability[mask] > 160) < 0.17:
        return
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    if (prior[mask].min(1) > 240).mean() < 0.98:
        return
    # Search in a narrow band touching the mask. A tiny mark cannot justify
    # widening the deletion to every dark object in this neighborhood.
    x, y, w, h = cv2.boundingRect(np.uint8(mask))
    small = min(w, h)
    if small < 14 or max(w, h) > 340:
        return
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 175))
    if n > 8192:
        return
    hits = np.bincount(labels[mask], minlength=n)
    band = cv2.dilate(np.uint8(mask), np.ones((11, 11), np.uint8)) != 0
    candidates = np.unique(labels[band & ~mask & (probability > 215)])
    if len(candidates) > 8:
        return
    additions = np.zeros_like(mask)
    for k in candidates:
        if not k or hits[k]:
            continue
        left, top, width, height, area = stats[k]
        if (
            min(width, height) < 3
            or max(width, height) > 0.63 * small
            or area < 12
            or area > 0.14 * mask.sum()
            or max(width, height) > 6 * min(width, height)
        ):
            continue
        # Require overlap along the text line, not a mark in the next row.
        if not (
            (x <= left + width / 2 <= x + w and y - height <= top <= y + h)
            or (y <= top + height / 2 <= y + h and x - width <= left <= x + w)
        ):
            continue
        part = labels == k
        if (probability[part] > 190).mean() < 0.85 or gray[part].mean() > 90:
            continue
        # A closed outline (arrows, symbols, speech bubbles) is not an
        # isolated pen stroke, even when the detector considers it text.
        contours, _ = cv2.findContours(np.uint8(part), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1:
            continue
        halo = cv2.dilate(np.uint8(part), np.ones((5, 5), np.uint8)) != 0
        if (halo & blocked).any() or np.any(halo & ~part & ~mask & (gray < 175)):
            continue
        additions |= halo & ~mask
    if not additions.any() or additions.sum() > 0.24 * mask.sum():
        return
    outside = (cv2.dilate(np.uint8(additions), np.ones((5, 5), np.uint8)) != 0) & ~additions & ~mask
    if outside.sum() < 24 or np.min(source[outside], axis=1).mean() < 249 or np.std(source[outside]) > 6:
        return
    trial = prior.copy()
    trial[additions] = np.median(source[outside], axis=0)
    return trial, additions, {'selected': 'detached_ink', 'pixels': int(additions.sum())}


def _pitch(profile):
    """Dominant print spacing from a clear row or column, in pixels."""
    # Partial periods are common at a sign edge. Interpolate the spectrum
    # so a second harmonic at an exact bin does not outrank the fundamental.
    length = 4 * len(profile)
    frequency = np.fft.rfftfreq(length)
    amplitude = np.abs(np.fft.rfft(profile - profile.mean(), n=length)) / len(profile)
    peaks = np.where((frequency > 0.045) & (frequency < 0.225), amplitude, 0)
    index = peaks.argmax()
    if peaks[index] >= 3:
        return 1 / frequency[index]


def screened_label(source, prior, mask):
    """Restore a regularly printed sign when solid occlusion leaves its shadow.

    Demand separate evidence for both axes of a grid and intact dark rules
    above and below. Preserve changes in lighting and use the surviving gaps
    between characters to estimate the texture on each row.
    """
    x, y, w, h = cv2.boundingRect(np.uint8(mask))
    if h < 42 or w < 2 * h or min(x, mask.shape[1] - x - w) < 22 or np.ptp(source[mask], axis=1).max() > 5:
        return
    gray = source[:, :, 0]
    if min((gray[mask] > 222).mean(), (gray[mask] < 50).mean()) < 0.14:
        return
    rules = np.where((gray < 95).mean(1) > 0.62)[0]
    above, below = rules[rules < y], rules[rules > y + h]
    if not len(above) or not len(below) or ((rules >= y) & (rules < y + h)).any():
        return
    top, bottom = above[-1] + 3, below[0] - 3
    if bottom - top > 1.8 * h or min(y - top, bottom - y - h) < 12:
        return
    upper, lower = np.float32(gray[top : y - 3]), np.float32(gray[y + h + 3 : bottom])

    def level(strip):
        return cv2.GaussianBlur(strip.mean(0)[None, :], (0, 0), 10)

    light, dark = level(upper), level(lower)
    dy = _pitch(gray[top:bottom, : round(x * 0.72)].mean(1))
    dx = _pitch(upper.mean(0) - light[0])
    if (
        not dy
        or not dx
        or abs(dy / dx - 1) > 0.14
        or round(dy) > min(len(upper), len(lower))
        or np.abs(light - dark).mean() > 36
    ):
        return
    iy = np.arange(len(gray))
    t = np.clip(np.float32(iy[:, None] - top) / (bottom - top), 0, 1)
    plane = (1 - t) * light + t * dark

    def residual(image):
        return np.abs(cv2.GaussianBlur(np.float32(image), (0, 0), 2) - plane)

    area = np.s_[top:bottom, x : x + w]
    before = residual(prior[:, :, 0])[area]
    if (before > 70).mean() < 0.03:
        return
    # Join only residual components touching the original erase mask.
    holes = cv2.morphologyEx(np.uint8((residual(gray) > 51) | mask), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    holes[:top] = holes[bottom:] = 0
    count, labels = cv2.connectedComponents(holes)
    hits = np.bincount(labels[mask], minlength=count) > 0
    hits[0] = False
    repair = cv2.dilate(np.uint8(hits[labels]), np.ones((11, 11), np.uint8)) != 0
    if (
        repair.sum() > 1.8 * mask.sum()
        or repair[:top].any()
        or repair[bottom:].any()
        or repair[:, : x - 16].any()
        or repair[:, x + w + 16 :].any()
    ):
        return
    period = round(dy)
    a = np.float32(gray[top + ((iy - top) % period)]) - light
    b = np.float32(gray[bottom - period + ((iy - bottom) % period)]) - dark
    # Carry vertical texture from the upper and lower strips. Recover the
    # horizontal pattern in phase with the actual unpainted pixels.
    signal = ((gray - plane) * ~repair).sum(1) / np.maximum(1, (~repair).sum(1))
    rows = signal - cv2.GaussianBlur(signal[:, None], (0, 0), 8).ravel()
    estimate = plane + rows[:, None] + (1 - t) * (a - a.mean(1, keepdims=True)) + t * (b - b.mean(1, keepdims=True))
    distance = cv2.distanceTransform(np.uint8(~repair), cv2.DIST_L2, 5)
    blend = np.clip(1 - distance / min(24, x - 2, mask.shape[1] - x - w - 2), 0, 1)
    blend[:top] = blend[bottom:] = 0
    result = np.uint8(np.clip(np.rint(blend * estimate + (1 - blend) * gray), 0, 255))
    after = residual(result)[area]
    if after.mean() > 0.6 * before.mean() or (after > 70).mean() > 0.01:
        return
    plate = prior.copy()
    plate[blend > 0] = result[blend > 0, None]
    return (
        plate,
        blend > 0,
        {
            'selected': 'screened_label',
            'period': period,
            'original': round(float(before.mean()), 3),
            'best': round(float(after.mean()), 3),
        },
    )
