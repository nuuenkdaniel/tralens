"""Fit a paragraph to a variable-width area of clear paper."""

import re

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _breaks(widths, caps, total, size):
    # Search every legal word boundary. Work backwards, keeping just the
    # lowest-cost continuation from each starting word for each row.
    count = len(caps)
    words = widths.shape[0]
    costs = np.full(words + 1, np.inf)
    costs[-1] = 0
    breaks = []
    # Account for the natural taper at the ends of an oval balloon.
    desired = ((caps + caps.mean()) * 0.5) * (total / caps.sum())
    for line in reversed(range(count)):
        goal = desired[line]
        current = np.where(widths <= caps[line], costs[None, 1:] + ((widths - goal) / size) ** 2, np.inf)
        if line == count - 1:
            current += (widths < 0.42 * total / count) * 4
        breaks.append(current.argmin(axis=1) + 1)
        costs = np.append(np.min(current, axis=1), np.inf)
    if not np.isfinite(costs[0]):
        return
    ends = [0]
    for end in reversed(breaks):
        ends.append(int(end[ends[-1]]))
    return float(costs[0]), ends


def _options(room, anchor, cap_height, size, length, widest, word_count):
    """Offer different centered columns. Each line must fit its entire band."""
    height, width = room.shape
    cx, cy = anchor
    bands = cv2.erode(
        np.uint8(room),
        np.ones((cap_height, 1), np.uint8),
        anchor=(0, 0),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    pitch = cap_height + max(3, round(size * 0.13))
    slots = min(11, word_count, (height - cap_height) // pitch + 1)
    options = []
    for x in dict.fromkeys(round(cx + size * d) for d in (0, -0.4, 0.4, -0.85, 0.85, -1.3, 1.3)):
        if not 2 <= x < width - 2:
            continue
        right = np.argmax(np.pad(bands[:, x:] == 0, ((0, 0), (0, 1)), constant_values=True), axis=1)
        left = np.argmax(np.pad(bands[:, x - 1 :: -1] == 0, ((0, 0), (0, 1)), constant_values=True), axis=1)
        # On lobed or skewed balloons let individual lines shift a little
        # without losing the common center or crossing an intervening edge.
        capacity = np.where(
            np.minimum(left, right) > 0, np.minimum(left + right, 2 * np.minimum(left, right) + 2 * size), 0
        )
        for n in range(2, slots + 1):
            h = cap_height + (n - 1) * pitch
            y = round(cy - h / 2)
            top = max(0, y - 2 * size)
            bottom = min(height - h, y + 2 * size)
            if bottom < top:
                continue
            ys = np.arange(top, bottom + 1, max(1, size // 6))
            widths = capacity[ys[:, None] + np.arange(n) * pitch]
            ok = np.flatnonzero(
                (widths.min(1) > size * 0.85)
                & (widths.max(1) >= 0.73 * widest)
                & (widths.sum(1) >= 0.73 * length)
            )
            for k in ok:
                dy = ys[k] + h / 2 - cy
                shift = ((x - cx) ** 2 + dy**2) / size**2
                widths_here = widths[k]
                ratio = min(1, widths_here.sum() / length, widths_here.max() / widest)
                options.append(
                    (
                        shift + 18 * (1 - ratio) ** 2 + 0.2 * n,
                        shift,
                        x,
                        int(ys[k]),
                        pitch,
                        widths_here,
                        left,
                        right,
                    )
                )
    return sorted(options, key=lambda r: r[0])


def paragraph(clean, blocked, bounds, box, text, font, size, *, broken, prior=None):
    """Try a centered paragraph when a rectangular layout crosses the rim.

    Use only blank paper connected to the original text. Preserve the font
    height and every word. If any stroke would leave the clear space, let
    the caller keep its normal overflow fallback.
    """
    left, top, right, bottom = bounds
    x, y, w, h = box
    margin = max(2, round(size * 0.12))
    rows, cols = blocked.shape
    if (
        not broken
        and clean[max(y - margin, 0) : y + h + margin, max(x - margin, 0) : x + w + margin].min() >= 245
    ):
        return
    if np.mean(clean[top:bottom, left:right].min(axis=2) >= 245) < 0.9:
        return
    if not broken and prior is not None:
        # Transparent corners of a text rectangle can touch an outline
        # even while every letter has room. Keep such layouts intact.
        position, shaped, options = prior
        ink = Image.new("L", (w, h))
        ImageDraw.Draw(ink).multiline_text(position, shaped, fill=255, **options)
        if clean[y : y + h, x : x + w][np.asarray(ink) > 0].min(initial=255) >= 245:
            return
    if "\n" in text or not 7 <= len(text) <= 160 or text.strip() != text:
        return
    words = re.findall(r"[^ ]+ *", text)
    for i in range(len(words) - 1, 0, -1):
        if re.fullmatch(r"[.,;:!?…’”%]+ *", words[i]):
            words[i - 1] += words.pop(i)
    if not 3 <= len(words) <= 28:
        return
    _, ascent, _, end = font.getbbox(text)
    cap = end - ascent
    if cap <= 0:
        return
    pad = 4 * size
    ox, oy = max(0, left - pad), max(0, top - pad)
    region = np.s_[oy : bottom + pad, ox : right + pad]
    white = (clean[region].min(2) >= 245) & ~blocked[region]
    _, labels = cv2.connectedComponents(np.uint8(white), connectivity=4)
    hits = np.bincount(labels[top - oy : bottom - oy, left - ox : right - ox].ravel())
    hits[0] = 0
    if hits.max() < 0.6 * (bottom - top) * (right - left):
        return
    room = (
        cv2.erode(
            np.uint8(labels == hits.argmax()),
            np.ones((2 * margin + 1,) * 2, np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        != 0
    )
    # On caption strips the same white band can continue under several
    # speakers. Leave a half-em gap from neighboring occupied ink.
    if len(room) > 2 * margin and room[margin].mean() > 0.65:
        gap = round(size * 0.52)
        room &= cv2.dilate(np.uint8(blocked[region]), np.ones((5, 2 * gap + 1), np.uint8)) == 0
    # Width is additive across ordinary inter-word spaces. Verify exact
    # bearings and extents again after choosing the word breaks.
    fw = np.array([font.getlength(w) for w in words])
    tails = np.array([font.getlength(w[len(w.rstrip()) :]) for w in words])
    sums = np.cumsum(np.r_[0, fw])
    widths = sums[None, 1:] - sums[:-1, None] - tails
    widths[np.tril_indices(len(fw), -1)] = np.inf
    total = float(sums[-1])
    if np.min(fw - tails) <= 0:
        return
    anchor = ((left + right) * 0.5 - ox, (top + bottom) * 0.5 - oy)
    options = _options(room, anchor, cap, size, total, max(fw - tails), len(words))
    best = None
    counts = {}
    for _, shift, x, y, pitch, caps, lspace, rspace in options:
        n = len(caps)
        if counts.get(n, 0) >= 12:
            continue
        counts[n] = counts.get(n, 0) + 1
        for scale in (1.0, 0.94, 0.88, 0.82, 0.76, 0.73):
            estimate = shift * 1.8 + 35 * (1 - scale) ** 2 + 0.18 * n
            if best and estimate >= best[0]:
                break
            if scale * total > caps.sum():
                continue
            res = _breaks(widths, (caps - 2) / scale, total, size)
            if not res:
                continue
            penalty, ends = res
            lengths = widths[ends[:-1], np.subtract(ends[1:], 1)] * scale
            indices = y + pitch * np.arange(n)
            move = np.maximum(0, lengths / 2 - np.minimum(lspace[indices], rspace[indices]))
            score = estimate + 0.42 * penalty + 2 * float(np.mean((move / size) ** 2))
            if best is None or score < best[0]:
                lines = ["".join(words[i:j]) for i, j in zip(ends, ends[1:])]
                best = score, x, y, pitch, scale, lines, lspace[indices], rspace[indices]
            break
    if best is None:
        return
    _, x, y, pitch, scale, lines, lspace, rspace = best
    layer = Image.new("RGBA", (room.shape[1], room.shape[0]))
    for row, line in enumerate(lines):
        label = line.rstrip()
        l, t, r, b = font.getbbox(label)
        if t < ascent or b > end or r <= l:
            return
        tile = Image.new("L", (r - l, cap))
        ImageDraw.Draw(tile).text((-l, -ascent), label, font=font, fill=255)
        if not tile.getbbox():
            return
        if scale < 1:
            tile = tile.resize((round(tile.width * scale), cap), Image.Resampling.LANCZOS)
        start = min(x + int(rspace[row]) - tile.width, max(x - int(lspace[row]), x - tile.width // 2))
        pos = start, y + row * pitch
        if pos[0] < 0 or pos[0] + tile.width > room.shape[1]:
            return
        ink = Image.new("RGBA", tile.size, "black")
        ink.putalpha(tile)
        layer.paste(ink, pos)
    glyph = np.asarray(layer.getchannel("A")) != 0
    if glyph.any() and not (glyph & ~room).any():
        full = Image.new("RGBA", (cols, rows))
        full.paste(layer, (ox, oy))
        return full, dict(
            original_text=text,
            draw_text="\n".join(s.rstrip() for s in lines),
            lines=lines,
            size=size,
            horizontal_scale=scale,
            ink_bounds=full.getchannel("A").getbbox(),
            placement_policy="source_balloon_paper",
            variable_line_widths=True,
        )
