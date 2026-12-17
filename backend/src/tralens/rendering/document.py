"""Reflow dense single-column print while keeping a coordinate-aligned composite for comparison."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..ocr.printed_page import repeated_print
from .compact_lettering import wrap


def navigation_rail(paper, top, bottom):
    """Extend an emptied solid header bar only if its interior contains vertical rules alone."""
    width, height = paper.size
    sample = np.asarray(paper.crop((0, top, width, bottom)))
    color = np.median(sample.reshape(-1, 3), axis=0).astype("int16")
    if not 175 <= min(color) <= 235:
        return None
    same = np.max(abs(sample.astype("int16") - color), axis=2) <= 6
    columns = np.flatnonzero(same.mean(axis=0) >= 0.9)
    if not len(columns) or len(columns) < width * 0.65:
        return None
    left, right = int(columns[0]), int(columns[-1]) + 1
    if same[:, left:right].mean() < 0.95 or np.any(
        np.ptp(sample[:, left:right].astype("int16"), axis=0) > 12
    ):
        return None
    # Walk only through flat rail rows and their flat border. Leave nearby
    # illustrations and any remaining text untouched if the geometry differs.
    center = (top + bottom) // 2
    row = np.asarray(paper.crop((0, center, width, center + 1)))[0]
    while left and row[left - 1].min() < 240:
        left -= 1
    while right < width and row[right].min() < 240:
        right += 1
    limit = bottom - top
    for direction in (-1, 1):
        for _ in range(limit):
            y = top - 1 if direction < 0 else bottom
            if y < 0 or y >= height:
                return None
            line = np.asarray(paper.crop((left, y, right, y + 1)))[0]
            if np.mean(line.min(axis=1) >= 248) >= 0.70:
                break
            if not (
                np.allclose(line, row[left:right], atol=3) or np.ptp(line.astype("int16"), axis=0).max() <= 3
            ):
                return None
            if direction < 0:
                top -= 1
            else:
                bottom += 1
        else:
            return None
    paper.paste("white", (left, top, right, bottom))
    return left, right, tuple(map(int, color))


def transcript_binding(row):
    """Include forced English in every reader transcript once it appears on the page."""
    reason = row.get('reason_code')
    if reason == 'replacement_unchanged_text':
        return None
    if reason == 'uncorroborated_source' and (row.get('display_fallback') or {}).get('status') != 'displayed':
        return None
    return row.get('binding')


def reader_document(source, raw, rows, font_data, coverage, minimum):
    if not any(row.get("display_status") == "undisplayed" for row in rows):
        return None
    width, height = source.size
    detections = {item["source_id"]: item for item in raw}
    items = []
    for row in rows:
        binding = transcript_binding(row)
        if not binding:
            continue
        parts = []
        for identity in binding["member_ids"]:
            d = detections[identity]
            points = d["polygon"]
            xs, ys = zip(*points)
            box = (
                max(0, int(min(xs))),
                max(0, int(min(ys))),
                min(width, int(max(xs)) + 1),
                min(height, int(max(ys)) + 1),
            )
            if box[0] >= box[2] or box[1] >= box[3]:
                return None
            parts.append((box, d))
        items.append((parts, row))
    # Long, overlapping English and multiple page-wide rows distinguish print
    # from balloons, tables, and multicolumn pages. Do nothing when the text fits.
    wide = [
        box
        for parts, row in items
        if row.get("display_status") == "undisplayed"
        for box, _ in parts
        if box[2] - box[0] >= width * 0.65 and box[3] - box[1] < height * 0.035
    ]
    if len(wide) < 6 or max(b[1] for b in wide) - min(b[1] for b in wide) < height * 0.32:
        return None
    pixels = np.asarray(source)
    if sum(np.mean(pixels[t:b, l:r].min(2) >= 225) >= 0.48 for l, t, r, b in wide) < 0.8 * len(wide):
        return None

    # Pale diagonal lettering tiled across the sheet is a background imprint.
    # Keep it in the artwork and give its fullest reading once. Dark dialogue
    # and isolated pale lettering do not establish a repeated pattern.
    def tilted(d):
        a, b = d["polygon"][:2]
        return abs(b[1] - a[1]) > 0.22 * abs(b[0] - a[0])

    stamps = repeated_print(
        np.asarray(source.convert("L")), [(d["source_id"], d["text"], d["polygon"]) for d in raw]
    )
    # The insertion point must be in a clear gutter, including for text drawn
    # inside a photo. Never split a photo horizontally to insert a caption.
    ink = pixels.min(2) < 175
    clear = ink.mean(axis=1) < 0.012
    groups = {}
    paper = source.copy()
    imprint = None
    for parts, row in items:
        text = row["binding"]["text"]
        if any(ord(char) not in coverage for char in text if char != "\n"):
            return None
        foreground = [(box, d) for box, d in parts if d["source_id"] not in stamps]
        if not foreground:
            if all(tilted(d) for _, d in parts):
                words = {d["text"] for _, d in parts}
                score = (sum(map(len, words)), -len(parts), min(d["confidence"] for _, d in parts))
                if imprint is None or score > imprint[0]:
                    imprint = (score, text, row["unit_id"])
            continue
        bottom = max(box[3] for box, _ in foreground)
        free = np.flatnonzero(clear[bottom:])
        cut = bottom + int(free[0]) if free.size else height
        left = min(box[0] for box, _ in foreground)
        top = min(box[1] for box, _ in foreground)
        groups.setdefault(cut, []).append((top, bottom, left, text, row["unit_id"]))
        for (l, t, r, b), d in foreground:
            patch = pixels[t:b, l:r]
            if tilted(d) or b - t > r - l:
                continue
            # Replace only text printed on a dominant light paper color with
            # matching edges. Retain textured/photo regions as illustrated captions.
            color = np.median(np.concatenate((patch[0], patch[-1])), axis=0).astype("int16")
            close = np.max(abs(patch.astype("int16") - color), axis=2) <= 12
            if (
                color.min() >= 180
                and close.mean() >= 0.45
                and (close[0].mean() + close[-1].mean()) / 2 >= 0.65
            ):
                paper.paste(tuple(map(int, color)), (l, t, r, b))
    if imprint:
        groups.setdefault(height, []).append((height, height, width, imprint[1], imprint[2]))
    if sum(len(entry[3]) for batch in groups.values() for entry in batch) > 24000:
        return None
    size = max(minimum, round(width / 34))
    font = ImageFont.truetype(BytesIO(font_data), size)
    margin, leading = max(5, width // 16), round(size * 1.3)
    sections = []
    order = []
    total = height
    for cut, entries in sorted(groups.items()):
        # Nearby captions can share a gutter at the end of a figure. Only
        # cells on the same baseline form a single row of navigation labels.
        bands = []
        for top, bottom, left, text, identity in sorted(entries):
            if not bands or top >= min(entry[1] for entry in bands[-1]):
                bands.append([])
            bands[-1].append((left, bottom, text, identity))
        rail = None
        if len(bands) == 1 and len(entries) >= 5 and all(len(e[3]) <= 100 for e in entries):
            rail = navigation_rail(paper, min(e[0] for e in entries), max(e[1] for e in entries))
        text_left = rail[0] + size // 2 if rail else margin
        text_right = rail[1] - size // 2 if rail else width - margin
        lines = []
        for band in bands:
            ordered = sorted(band)
            order.extend(entry[3] for entry in ordered)
            texts = [entry[2] for entry in ordered]
            if len(texts) >= 4 and all(len(text) <= 100 for text in texts):
                texts = ["   ·   ".join(texts)]
            for content in texts:
                wrapped = wrap(content, font, text_right - text_left)
                if not wrapped:
                    return None
                if lines:
                    lines.append("")
                lines.extend(wrapped)
        extra = leading * (len(lines) + 1)
        total += extra
        if total > 24000 or total * width > 16_000_000:
            return None
        sections.append((cut, lines, extra, rail, text_left))
    result = Image.new("RGB", (width, total), "white")
    draw = ImageDraw.Draw(result)
    start = offset = 0
    for cut, lines, extra, rail, text_left in sections:
        result.paste(paper.crop((0, start, width, cut)), (0, start + offset))
        if rail:
            draw.rectangle((rail[0], cut + offset, rail[1] - 1, cut + offset + extra - 1), fill=rail[2])
        y = cut + offset + leading // 2
        for line in lines:
            draw.text((text_left, y), line.rstrip(), font=font, fill="#191919", anchor="lt")
            y += leading
        start, offset = cut, offset + extra
    result.paste(paper.crop((0, start, width, height)), (0, start + offset))
    return result, order
