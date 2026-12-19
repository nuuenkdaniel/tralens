"""Pairwise visual quality features. Only pixels available at rendering time are used."""

import itertools
import math
import re
import subprocess
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import quality_weights


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _dilate(mask, size):
    return cv2.dilate(np.uint8(mask), np.ones((size, size), np.uint8)) != 0


def _energy(gray):
    return cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=0.125)
    )


class Repair:
    """Measure shifts in color, texture and edge strength at a fixed repair boundary."""

    def __init__(self, source, mask, protected):
        self.mask = mask
        self.rim = _dilate(mask, 3) & _dilate(~mask, 3) & ~protected
        self.near = _dilate(mask, 17) & ~_dilate(mask, 5) & ~protected
        self.valid = self.rim.sum() >= 16 and self.near.sum() >= 48 and mask.sum() >= 32
        if not self.valid:
            return
        self.original = _gray(source)
        self.edges = _energy(self.original)[mask]
        self.paper = np.float32(source[self.near])
        self.mean = self.paper.mean(0)
        self.spread = self.paper.std(0)
        self.texture = _energy(self.original)[self.near]
        blurred = cv2.GaussianBlur(self.original, (5, 5), 1.2)
        self.noise = cv2.absdiff(self.original, blurred)[self.near].mean()

    def features(self, candidate):
        gray = _gray(candidate)
        paint = np.float32(candidate[self.mask])
        edges = _energy(gray)
        inside, seam = edges[self.mask], edges[self.rim]
        blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
        noise = cv2.absdiff(gray, blur)[self.mask].mean()
        # A surviving outline is most conspicuous at the previous stroke edges.
        affinity = (inside * self.edges).mean() / (1 + self.edges.mean())
        delta = np.abs(paint.mean(0) - self.mean)
        change = np.abs(paint.std(0) - self.spread)
        outliers = np.maximum(0, np.abs(paint - self.mean) - 2 * self.spread).max(1)
        return np.float32(
            [
                self.spread.mean(),
                delta.mean(),
                change.mean(),
                outliers.mean(),
                np.mean(outliers > 30),
                self.texture.mean(),
                self.texture.std(),
                seam.mean(),
                seam.std(),
                inside.mean(),
                inside.std(),
                affinity,
                np.abs(inside.mean() - self.texture.mean()),
                self.noise,
                noise,
                abs(noise - self.noise),
                np.mean(inside > 24),
                np.mean(seam > 24),
                (seam.mean() + 1) / (self.texture.mean() + 1),
                (noise + 1) / (self.noise + 1),
            ]
        )


def interpolate(source, mask):
    """Smooth alternative for shallow repairs, excluding the source from all samples."""
    keep = np.float32(~mask)
    weight = cv2.GaussianBlur(keep, (31, 31), 6)
    if weight[mask].min() < 0.015:
        return
    values = cv2.GaussianBlur(source * keep[:, :, None], (31, 31), 6)
    result = source.copy()
    result[mask] = np.clip(np.rint(values[mask] / weight[mask, None]), 0, 255).astype(np.uint8)
    return result


class Paper:
    """Find the surface belonging to this source, even inside tinted balloons."""

    def __init__(self, clean, bounds):
        x, y, r, b = bounds
        gray = _gray(clean)
        self.center = ((x + r) / 2, (y + b) / 2)
        local = gray[y:b, x:r]
        tone = float(np.median(local))
        self.dark = tone < 128
        close = np.abs(np.float32(gray) - tone) < 38
        count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(close), connectivity=4)
        votes = np.bincount(labels[y:b, x:r].ravel(), minlength=count)
        votes[0] = 0
        owner = votes.argmax()
        self.valid = bool(votes[owner] >= 0.55 * local.size and (tone < 80 or tone > 160))
        if not self.valid:
            return
        self.surface = labels == owner
        self.bounds = tuple(map(int, stats[owner, :4]))
        self.distance = cv2.distanceTransform(np.uint8(self.surface), cv2.DIST_L2, 5)
        self.edges = _energy(cv2.GaussianBlur(gray, (5, 5), 1.1))
        self.gray = gray

    def features(self, rgba, xy, size, scale):
        """Inspect the final anti-aliased glyphs, including any opaque backing."""
        x, y = xy
        h, w = rgba.shape[:2]
        area = np.s_[y : y + h, x : x + w]
        alpha = rgba[:, :, 3]
        active = alpha > 48
        luma = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
        core = (alpha >= 128) & ((luma > 127) if self.dark else (luma < 128))
        if core.sum() < 8:
            return None
        inside = self.surface[area]
        margin = self.distance[area][core] / size
        detail = self.edges[area][active]
        contrast = cv2.absdiff(self.gray[area], luma)[core]
        dx, dy = self.center
        return np.float32(
            [
                1 - inside[core].mean(),
                1 - inside[active].mean(),
                np.mean(margin < 0.10),
                np.mean(margin < 0.25),
                np.minimum(margin, 2).mean(),
                np.mean(detail > 12),
                detail.mean(),
                detail.std(),
                contrast.mean(),
                np.mean(contrast < 95),
                core.mean(),
                active.mean(),
                1 - scale,
                abs(x + w / 2 - dx) / size,
                abs(y + h / 2 - dy) / size,
                w / self.bounds[2],
                h / self.bounds[3],
            ]
        )


class Scorer:
    """Batched 16-unit networks. Optional CUDA shares Paddle with GPU OCR."""

    def __init__(self, cuda=False):
        self.cuda = cuda
        self.weights = {}
        self.fallback = None
        self.batches = 0

    def _accelerated(self, name, features, params):
        import paddle

        if not paddle.is_compiled_with_cuda() or not paddle.device.cuda.device_count():
            raise RuntimeError('CUDA unavailable')
        place = paddle.CUDAPlace(0)
        if name not in self.weights:
            self.weights[name] = [paddle.to_tensor(v, place=place) for v in params]
        weight, bias, out, intercept = self.weights[name]
        z = paddle.to_tensor(features, place=place)
        values = paddle.tanh(z @ weight + bias) @ out + intercept
        scores = values.numpy()
        if not np.isfinite(scores).all():
            raise ValueError('non-finite scores')
        return scores

    def predict(self, name, features):
        params = quality_weights.REPAIR if name == 'repair' else quality_weights.LETTERING
        mean, deviation, weight, bias, out, intercept = (np.float32(a) for a in params)
        z = np.clip((np.float32(features) - mean) / deviation, -4, 4)
        self.batches += 1
        if self.cuda:
            try:
                return self._accelerated(name, z, (weight.T.copy(), bias, out, intercept))
            except Exception as error:  # noqa: BLE001 — Paddle uses driver-specific exceptions.
                # A missing driver, unsupported kernel or allocation failure must
                # not drop already-rendered translations. Retry the same weights.
                self.fallback = type(error).__name__
                self.cuda = False
                self.weights.clear()
        return np.tanh(z @ weight.T + bias) @ out + intercept


def _decision(loss, names, margin):
    best = int(np.argmin(loss))
    selected = best if loss[0] - loss[best] > margin else 0
    return selected, {'scores': {k: round(float(v), 4) for k, v in zip(names, loss)}, 'selected': names[selected]}


def review_repair(source, prior, mask, inference, protected, scorer):
    """Compare repairs inside the same mask. Retain the incumbent on a close call."""
    if mask.size > 512**2 or (mask & protected).any() or mask.sum() < 64:
        return prior, None
    measure = Repair(source, mask, protected)
    if not measure.valid:
        return prior, None
    # Leave line and texture reconstruction to the primary renderer on busy art.
    if measure.texture.mean() > 13 or (measure.texture > 30).mean() > 0.12:
        return prior, None
    surfaces = {'original_choice': prior}
    # Honor inference-only pixels, including outlines just outside the commit.
    fill = interpolate(source, inference)
    if fill is not None:
        surfaces['interpolation'] = fill
    surfaces['navier_stokes'] = cv2.inpaint(source, np.uint8(inference), 3, cv2.INPAINT_NS)
    for plate in surfaces.values():
        if plate is not prior:
            plate[~mask] = source[~mask]
    features = [measure.features(c) for c in surfaces.values()]
    selected, decision = _decision(scorer.predict('repair', features), list(surfaces), 0.4)
    if not selected:
        return prior, decision
    candidate = surfaces[decision['selected']]
    # Texture statistics can reward blurring out a sharp balloon edge.
    # Preserve strong original detail the first pass already kept at the seam.
    seam = mask & _dilate(~mask, 7)
    retained = cv2.absdiff(source, prior).max(2) < 45
    damaged = cv2.absdiff(source, candidate).max(2) > 80
    if (seam & retained & damaged).sum() >= 6:
        decision.update(selected='original_choice', veto='seam_detail')
        return prior, decision
    # Interpolation can remove tone and panel lines along with the text.
    # Keep it to small corrections, except on demonstrably flat paper.
    delta = cv2.absdiff(prior, candidate)[mask].max(1)
    spread = candidate[mask].std(0).mean()
    if spread > prior[mask].std(0).mean() + 2 or (spread > 2 and (np.mean(delta > 18) > 0.05 or delta.max() > 64)):
        decision.update(selected='original_choice', veto='texture_change')
        return prior, decision
    from . import line_continuity

    bridges = line_continuity.bridges(source, inference | protected, mask)
    if bridges and line_continuity.error(candidate, bridges) > line_continuity.error(prior, bridges):
        decision.update(selected='original_choice', veto='line_continuity')
        return prior, decision
    return candidate, decision


def _wraps(text, font, max_lines):
    """Balance full words over different numbers of lines without changing the transcript."""
    from .balloon_paragraph import _breaks

    words = re.findall(r'[^ ]+ *', text)
    if not 1 <= len(words) <= 26:
        return
    lengths = [font.getlength(w) for w in words]
    ends = np.cumsum([0, *lengths])
    widths = ends[None, 1:] - ends[:-1, None] - [font.getlength(w[len(w.rstrip()) :]) for w in words]
    widths[np.tril_indices(len(words), -1)] = np.inf
    for n in range(1, min(max_lines, len(words)) + 1):
        result = _breaks(widths, np.full(n, ends[-1] + 1), ends[-1], font.size)
        if result:
            _, breaks = result
            lines = [''.join(words[i:j]) for i, j in itertools.pairwise(breaks)]
            if all(line.lstrip('.,!?;:…’” ') for line in lines) and not any(
                line.startswith('/ ') for line in lines[1:]
            ):
                yield lines


def _positions(view, blocked, size, gutter):
    """Shortlist nearby rectangles. Final comparison uses the actual rasterized ink."""
    cx, cy = view.center
    forbidden = cv2.integral(np.uint8(blocked))
    cost = cv2.integral(
        np.float32(~view.surface) + 0.3 * np.maximum(0, 1 - view.distance / (size * 0.25)) + 1.5 * np.float32(gutter)
    )

    def place(w, h):
        l, t = max(0, round(cx - w / 2 - size)), max(0, round(cy - h / 2 - size))
        r, b = (
            min(blocked.shape[1] - w, round(cx - w / 2 + size)),
            min(blocked.shape[0] - h, round(cy - h / 2 + size)),
        )
        if r < l or b < t:
            return
        step = max(1, size // 10)
        y, x = np.ogrid[t : b + 1 : step, l : r + 1 : step]

        def area(a):
            return a[y + h, x + w] - a[y + h, x] - a[y, x + w] + a[y, x]

        dy, dx = ((y + h / 2 - cy) / size) ** 2, ((x + w / 2 - cx) / size) ** 2
        loss = np.where(area(forbidden) > 0, np.inf, area(cost) / (w * h) + 0.05 * (dx + dy))
        i, j = np.unravel_index(np.argmin(loss), loss.shape)
        if np.isfinite(loss[i, j]):
            return int(x[0, j]), int(y[i, 0])

    return place


def _panel_edges(clean, bounds):
    # A white balloon can run into the white gutter of a painted panel.
    # A strip has to cross the entire crop, not just the source's scanlines.
    gutter = np.zeros(clean.shape[:2], bool)
    if (np.ptp(clean, axis=2) > 24).mean() < 0.12:
        return gutter
    bright = clean.min(2) > 246
    for axis, profile in enumerate((bright.mean(0), bright.mean(1))):
        breaks = np.flatnonzero(np.diff(np.r_[False, profile > 0.88, False]))
        for start, end in breaks.reshape(-1, 2):
            if end - start >= 6 and (end <= bounds[axis] + 2 or start >= bounds[axis + 2] - 2):
                (gutter.T if axis == 0 else gutter)[max(0, start - 4) : end + 4] = True
    return gutter


def _lettering_obstacles(protected, excluded, neighbors, size):
    # Separate speakers on the same line need more separation than stacked
    # lines. Keep the space above and below available for multi-line text.
    gap = round(0.62 * size)
    side = cv2.dilate(np.uint8(neighbors), np.ones((3, 2 * gap + 1), np.uint8))
    return protected | _dilate(excluded, 5) | (side != 0)


def review_letters(clean, bounds, blocked, text, font_data, layer, proof, scorer, *, closed=False):
    """Reflow a crowded dialogue tile. Keep the original font, text and pixel height."""
    size = proof.get('size', 0)
    if (
        not 12 <= size <= 96
        or not 3 <= len(text) <= 150
        or text != text.strip()
        or proof.get('quarter_turn_clockwise')
        or proof.get('printed_rotation')
        or proof.get('source_rotation')
        or proof.get('resolved_style', {}).get('rotation')
        or '\n' in text
        or blocked.size > 320_000
        or not re.search('[a-zA-Z]{2}', text)
    ):
        return layer, proof, None
    view = Paper(clean, bounds)
    if (
        not view.valid
        or view.surface.mean() > 0.88
        or (view.dark and view.bounds == (0, 0, clean.shape[1], clean.shape[0]))
    ):
        return layer, proof, None
    old = layer.getchannel('A').getbbox()
    if not old:
        return layer, proof, None
    previous = np.asarray(layer.crop(old))
    current = view.features(previous, old[:2], size, proof.get('horizontal_scale', 1))
    if current is None:
        return layer, proof, None
    fits = current[2] < 0.02 and current[1] < 0.03 and current[9] < 0.05
    if fits and current[12] < 0.18:
        return layer, proof, None
    font = ImageFont.truetype(BytesIO(font_data), size)
    gutter = _panel_edges(clean, bounds)
    place = _positions(view, blocked, size, gutter)
    width, height = layer.size
    probe = ImageDraw.Draw(Image.new('L', (1, 1)))
    choices, features = [], [current]
    fill = 'white' if view.dark else 'black'
    # White lettering on a shaded panel still needs its dark keyline over
    # highlights, even when the entire glyph lies on the detected surface.
    stroke = 0
    if view.dark and np.any((previous[:, :, 3] > 127) & (previous[:, :, :3].max(2) < 64)):
        stroke = min(proof.get('outline') or 2, max(1, round(0.07 * size)))
    for lines in _wraps(text, font, min(8, height // size + 1)):
        if fits and len(lines) > len(proof.get('draw_text', text).splitlines()):
            continue
        value = '\n'.join(s.rstrip() for s in lines)
        options = {'font': font, 'align': 'center', 'spacing': max(1, size // 12)}
        l, t, r, b = probe.multiline_textbbox((0, 0), value, **options)
        w, h = math.ceil(r) - math.floor(l), math.ceil(b) - math.floor(t)
        if w > width / 0.72 or not 0 < h <= height:
            continue
        for scale in (1.0, 0.9, 0.8, 0.73):
            if fits and scale < proof.get('horizontal_scale', 1) + 0.08:
                continue
            tw = round(w * scale)
            pos = place(tw + 2 * stroke, h + 2 * stroke)
            if not pos:
                continue
            x, y = pos = (pos[0] + stroke, pos[1] + stroke)
            paper = view.surface[y : y + h, x : x + tw]
            allow_halo = proof.get('contrast_backing')
            if paper.mean() < (0.42 if allow_halo else 0.78):
                continue
            tile = Image.new('RGBA', (w, h))
            ImageDraw.Draw(tile).multiline_text((-l, -t), value, fill=fill, **options)
            if scale < 1:
                tile = tile.resize((tw, h), Image.Resampling.LANCZOS)
            sample = np.asarray(tile)
            spill = np.any((sample[:, :, 3] > 64) & ~paper)
            if spill and not allow_halo:
                continue
            if spill or stroke:
                # Keep a contrasting contour only where it is needed, instead
                # of drawing a solid rectangle over faces and balloon edges.
                pad = max(2, round(0.095 * size)) if spill else stroke
                if x < pad or y < pad or x + tw + pad > width or y + h + pad > height:
                    continue
                padded = np.pad(sample[:, :, 3], pad)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
                halo = Image.new('RGBA', (tw + 2 * pad, h + 2 * pad), 'black' if view.dark else 'white')
                halo.putalpha(Image.fromarray(cv2.dilate(padded, kernel)))
                halo.alpha_composite(tile, (pad, pad))
                tile = halo
                sample = np.asarray(tile)
                x, y = pos = (x - pad, y - pad)
            if np.any((sample[:, :, 3] > 0) & blocked[y : y + tile.height, x : x + tile.width]):
                continue
            row = view.features(sample, pos, size, scale)
            if row is None or row[2] > current[2] + 0.02 or row[9] > (0.36 if spill or stroke else 0.01):
                continue
            if spill and (row[1] > current[1] - 0.04 or row[0] > 0.35 or row[5] > current[5] + 0.06):
                continue
            if fits and (row[2] > 0.001 or row[3] > current[3] + 0.025):
                continue
            if (
                fits
                and (view.distance[y : y + tile.height, x : x + tile.width][sample[:, :, 3] > 48] < size * 0.24).any()
            ):
                continue
            overlap = gutter[y : y + tile.height, x : x + tile.width][sample[:, :, 3] > 48].mean()
            choices.append((tile, pos, lines, value, scale, False, spill, overlap))
            features.append(row)
            if row[3] < 0.025:
                break
    # A short vertical effect in a narrow, fully enclosed oval may have
    # no horizontal fit. Match its top-to-bottom reading direction.
    if (
        closed
        and not choices
        and re.fullmatch(r'[A-Za-z]{2,8}(?:-[A-Za-z]+)?[!?]*', text)
        and view.bounds[3] > view.bounds[2] * 1.5
    ):
        l, t, r, b = font.getbbox(text)
        w, h = r - l, b - t
        left, top, sw, sh = view.bounds
        if 0 < h < sw and 0 < w < 2 * sh:
            tile = Image.new('RGBA', (w, h))
            ImageDraw.Draw(tile).text((-l, -t), text, font=font, fill=fill)
            for scale in (1.0, 0.9, 0.8, 0.74, 0.68, 0.62, 0.60):
                length = round(w * scale)
                if length > sh:
                    continue
                x, y = left + (sw - h) // 2, top + (sh - length) // 2
                turned = tile.resize((length, h), Image.Resampling.LANCZOS).transpose(Image.Transpose.ROTATE_270)
                sample = np.asarray(turned)
                area = np.s_[y : y + length, x : x + h]
                if blocked[area].any() or np.any((sample[:, :, 3] > 48) & ~view.surface[area]):
                    continue
                row = view.features(sample, (x, y), size, scale)
                if row is not None and row[9] <= 0.01:
                    choices.append((turned, (x, y), [text], text, scale, True, False, 0.0))
                    features.append(row)
    if not choices:
        return layer, proof, None
    scores = scorer.predict('lettering', features)
    # An outline is insurance for overflow. Prefer natural balloon lettering
    # when the two designs are otherwise close.
    scores[0] += 3 * gutter[np.asarray(layer.getchannel('A')) > 48].mean()
    scores[1:] += [0.15 * choice[-2] + 3 * choice[-1] for choice in choices]
    best = int(np.argmin(scores))
    selected = best if scores[0] - scores[best] > 0.10 else 0
    decision = {
        'original': float(scores[0]),
        'best': float(scores[best]),
        'candidates': len(scores),
        'selected': 'reflow' if selected else 'original_choice',
    }
    if not selected:
        return layer, proof, decision
    tile, pos, lines, value, scale, turned, halo, _ = choices[selected - 1]
    result = Image.new('RGBA', layer.size)
    result.paste(tile, pos)
    metrics = {
        'size': size,
        'original_text': text,
        'draw_text': value,
        'lines': lines,
        'horizontal_scale': scale,
        'ink_bounds': result.getchannel('A').getbbox(),
        'placement_policy': 'visual_balloon_fit',
    }
    if turned:
        metrics['quarter_turn_clockwise'] = True
    if halo or (stroke and not turned):
        metrics['outline'] = max(2, round(0.095 * size)) if halo else stroke
    return result, metrics, decision


def _review_sign(row, i, raw, clean, erase, layout, overlays, artifacts):
    from .visual_surfaces import screened_label

    label = row['removal_fallback']
    if (
        label.get('method') != 'local_surface_occlusion'
        or label.get('status') != 'removed_and_placed'
        or 'outlined_tile_bounds' not in label
        or label.get('protected_source_pixels') != 0
    ):
        return
    x, y, r, b = bounds = label['bounds']
    area = np.s_[y:b, x:r]
    if (r - x) * (b - y) > 600_000 or overlays[area].any():
        return
    members = set(row['binding']['member_ids'])
    for d in raw:
        if d['source_id'] in members:
            continue
        xy = np.asarray(d['polygon'])
        if xy[:, 0].min() < r and xy[:, 0].max() >= x and xy[:, 1].min() < b and xy[:, 1].max() >= y:
            return
    prefix = f'recovery-final-{i:03d}'
    source = np.asarray(artifacts[prefix + '-original.png'])
    mask = np.asarray(artifacts[prefix + '-commit-mask.png']) != 0
    prior = np.asarray(clean.crop(bounds))
    if not np.array_equal(prior[mask], np.asarray(artifacts[prefix + '-cleanplate.png'])[mask]):
        return
    result = screened_label(source, prior, mask)
    if result is None:
        return
    plate, support, decision = result
    blocked = layout[area].copy()
    l, t, u, v = label['outlined_tile_bounds']
    blocked[max(0, t - y) : max(0, v - y), max(0, l - x) : max(0, u - x)] = False
    if (support & (blocked | (erase[area] & ~mask))).any():
        return
    decision['additional_pixels'] = int((support & ~mask).sum())
    label['visual_review'] = decision
    artifacts[prefix + '-review-mask.png'] = Image.fromarray(np.uint8(support) * 255)
    artifacts[prefix + '-review-plate.png'] = Image.fromarray(plate)
    erase[area] |= support
    clean.paste(artifacts[prefix + '-review-plate.png'], bounds)
    return True


def finish(
    clean,
    text,
    erase,
    layout,
    overlays,
    rows,
    artifacts,
    resolve_font,
    probability=None,
    *,
    raw=None,
    cuda=False,
    expected_alpha=None,
):
    """Rank alternatives to committed tiles only. The existing render is always eligible."""
    from . import balloon_relettering, natural, reconstruction, visual_surfaces

    scorer = Scorer(cuda)
    stats = {'policy': 'paired_review_v1', 'reviewed': 0, 'repairs': 0, 'reflows': 0, 'changed': 0, 'failed': 0}
    indices = {row['unit_id']: i for i, row in enumerate(rows)}
    for i, row in enumerate(rows):
        if raw and row.get('cleanup_method') == 'removal_with_outlined_target':
            try:
                if _review_sign(row, i, raw, clean, erase, layout, overlays, artifacts):
                    stats['reviewed'] += 1
                    stats['changed'] += 1
                    stats['repairs'] += 1
            except (ValueError, OSError, cv2.error, KeyError):
                stats['failed'] += 1
            continue
        entry = row.get('reconstruction', {})
        if (
            entry.get('status') != 'composed_unverified'
            or row.get('status') != 'automatic_composed'
            or row.get('cleanup_method') != entry.get('method')
            or row.get('source_rotation')
            or row.get('effect_style')
            or row.get('lettering_role') == 'shout'
            or entry.get('placement_frame') not in (None, 'readable_overflow', 'restored_dialogue_surface')
        ):
            continue
        chosen = entry['selected_attempt']
        attempt = entry['attempts'][chosen]
        if attempt.get('outlined_tip_blend_pixels') or entry.get('retained_neighbor_cleanup_pixels'):
            continue
        x, y, r, b = bounds = entry['bounds']
        if (r - x) * (b - y) > 320_000:
            continue
        area = np.s_[y:b, x:r]
        prefix = f'recovery-{i:03d}'
        frame = f'{prefix}-{chosen}'
        try:
            layer = artifacts[prefix + '-text.png']
            evidence = artifacts[prefix + '-lettering-evidence.png'].getbbox()
            if not evidence or not balloon_relettering._owned_tile(row, rows, artifacts, indices, text):
                continue
            protected = np.asarray(artifacts[frame + '-protected-mask.png']) != 0
            mask = np.asarray(artifacts[frame + '-commit-mask.png']) != 0
            prior = np.asarray(clean.crop(bounds))
            active = np.asarray(layer.getchannel('A')) != 0
            if (
                (mask & ~erase[area]).any()
                or ((mask | active) & overlays[area]).any()
                or not np.array_equal(prior[mask], np.asarray(artifacts[frame + '-cleanplate.png'])[mask])
            ):
                continue
            existing = text.crop(bounds)
            other = (np.asarray(existing.getchannel('A')) != 0) & ~active
            excluded = other | overlays[area] | (erase[area] & ~mask)
            forbidden = excluded | protected
            if (mask & forbidden).any():
                continue
            candidate, repair = prior, None
            source = np.asarray(artifacts[prefix + '-original.png'])
            addition = None
            surface = None
            if max(mask.shape) <= 512 and entry['mask_evidence'].get('polarity') != 'light_ink':
                local = probability[area] if probability is not None else None
                surface = visual_surfaces.enclosed_paper(source, prior, mask, forbidden)
                if surface is None:
                    surface = visual_surfaces.detached_ink(source, prior, mask, forbidden, local)
            if surface is not None:
                candidate, addition, repair = surface
                if (addition & forbidden).any():
                    continue
                mask = mask | addition
                repair['additional_pixels'] = int(addition.sum())
            elif entry['method'] in ('learned_lama', 'learned_sdxl', 'classical_telea_unverified'):
                inference = np.asarray(artifacts[frame + '-inference-mask.png']) != 0
                candidate, repair = review_repair(source, prior, mask, inference, forbidden, scorer)
            plate = prior
            if candidate is not prior:
                plate = prior.copy()
                plate[mask] = candidate[mask]
            blocked = _lettering_obstacles(protected, excluded, other | overlays[area], row['layout']['size'])
            font, _ = resolve_font(row)
            tile, proof, letters = review_letters(
                plate,
                evidence,
                blocked,
                row['binding']['text'],
                font,
                layer,
                row['layout'],
                scorer,
                closed=bool(repair and repair['selected'] == 'enclosed_paper'),
            )
            if tile is not layer:
                new_ink = np.asarray(tile.getchannel('A')) != 0
                if (
                    not new_ink.any()
                    or (new_ink & blocked).any()
                    or ''.join(proof['lines']) != row['binding']['text']
                ):
                    continue
                existing.paste((0, 0, 0, 0), (0, 0, *layer.size), Image.fromarray(active))
                existing.alpha_composite(tile)
        except (reconstruction.BindingError, natural.ResourceLimit):
            raise
        except (ValueError, OSError, cv2.error, KeyError):
            stats['failed'] += 1
            continue
        if not (letters or repair):
            continue
        stats['reviewed'] += 1
        entry['visual_review'] = {'repair': repair, 'lettering': letters}
        if candidate is not prior:
            clean.paste(Image.fromarray(plate), bounds)
            if addition is not None:
                erase[area] |= addition
                artifacts[prefix + '-review-mask.png'] = Image.fromarray(np.uint8(mask) * 255)
            artifacts[prefix + '-review-plate.png'] = Image.fromarray(plate)
            stats['repairs'] += 1
        if tile is not layer:
            text.paste(existing, bounds)
            layout[area][active] = False
            layout[area] |= new_ink
            if expected_alpha is not None:
                expected_alpha[area][active] = False
                expected_alpha[area] |= new_ink
            artifacts[prefix + '-text.png'] = tile
            entry['layout'] = proof
            row['layout'] = {**proof, 'crop_origin': [x, y]}
            stats['reflows'] += 1
        stats['changed'] += int(tile is not layer or candidate is not prior)
    stats.update(
        batches=scorer.batches,
        device=('cuda' if scorer.cuda else 'cpu') if scorer.batches else None,
        fallback=scorer.fallback,
    )
    return stats


def _texture(gray, area):
    # First differences across and along the text column. A long streak has
    # almost no lateral detail despite considerable variation from top to bottom.
    return np.array([cv2.absdiff(gray, np.roll(gray, 1, axis=k))[area].mean() for k in (1, 0)])


def _restore_texture(original, before, mask, check, ring, bounds, source, row, backend, budget):
    from . import reconstruction

    if check.sum() < 256 or ring.sum() < 512:
        return
    target = _texture(_gray(original), ring)
    old = _texture(before, check)
    if target.min() < 10 or old[0] > 0.28 * target[0]:
        return
    if before[check].std() > 1 and (old[1] < 1.35 * old[0] or before[check].std() < 32):
        return
    result = reconstruction.wide_lama(
        backend,
        source,
        row['binding'],
        list(bounds),
        original,
        _dilate(mask, 7),
        mask,
        ~mask,
        budget,
        long_strip=True,
    )
    if result is None:
        return
    candidate, revisions = result
    new = _texture(_gray(candidate), check)
    # Reject both a similarly blurred plate and one with excessive invented detail.
    if np.linalg.norm(new - target) > 0.8 * np.linalg.norm(old - target) or (new > target * 1.6).any():
        return
    return candidate, {
        'selected': 'tiled_lama',
        'pixels': int(mask.sum()),
        'tile_revisions': revisions,
        'texture_before': old.tolist(),
        'texture_after': new.tolist(),
        'texture_target': target.tolist(),
    }


def _strip_candidate(rgb, source, row, patch, letters, offset, background, reserved, backend, budget):
    record = row['display_fallback']
    left, top, right, bottom = record['source_bounds']
    h, w = bottom - top, right - left
    if not (36 <= w <= 200 and max(550, 5 * w) <= h <= 1668):
        return
    side = (512 - w) // 2
    x, y, r, b = bounds = (
        max(0, left - side),
        max(0, top - 28),
        min(rgb.width, right + side),
        min(rgb.height, bottom + 28),
    )
    original = np.asarray(rgb.crop(bounds))
    px, py = offset
    local = (x - px, y - py, r - px, b - py)
    tile = np.asarray(patch.crop(local))
    prior = np.asarray(background.crop(bounds))
    # Require full ownership in both the saved tile and the final overlay.
    # No change to alpha, anyone else's work, or the original cleanup footprint.
    mask = (tile[:, :, 3] == 255) & np.all(tile == prior, axis=2) & ~reserved[y:b, x:r]
    mask[:, : max(0, left - x - 4)] = False
    mask[:, right - x + 4 :] = False
    if mask.sum() < 0.72 * w * h:
        return
    ink = np.asarray(letters.crop(local))
    check = cv2.erode(np.uint8(mask), np.ones((11, 11), np.uint8)) != 0
    check &= ~_dilate(ink[:, :, 3] != 0, 7)
    ring = _dilate(mask, 31) & ~mask & ~reserved[y:b, x:r]
    if check.sum() < w * h * 0.25:
        return
    result = _restore_texture(
        original, _gray(tile[:, :, :3]), mask, check, ring, bounds, source, row, backend, budget
    )
    if result is None:
        return
    candidate, decision = result
    # Keep existing stroke contrast over textured art. Do not alter the
    # foreground, its geometry or the placement of any subsequent fallback.
    alpha = ink[:, :, 3]
    edge = (alpha > 96) & _dilate(alpha <= 96, 3)
    if edge.any() and (edge & mask).any():
        tone = 255 if np.median(ink[edge, 0]) > 127 else 0
        # The English may span a much wider area than the repaired strip.
        # A hard backing on only part of a word makes it look half bold.
        # Taper it at the edge and reduce it for partially covered lettering.
        coverage = mask[edge].mean()
        rim = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        softness = cv2.GaussianBlur(rim, (5, 5), 0.8)
        outline = (softness > 0) & mask & (alpha < 255)
        inset = cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 3)
        weight = np.minimum(1, inset[outline] / 6) * (softness[outline] / 255) * coverage**2
        candidate[outline] = np.rint(candidate[outline] * (1 - weight[:, None]) + tone * weight[:, None])
    updated = tile.copy()
    updated[mask, :3] = candidate[mask]
    plate = Image.fromarray(updated)
    support = Image.fromarray(mask)
    patch.paste(plate, local, support)
    background.paste(plate, bounds, support)
    return decision


def _flat_columns(source, row, index, clean, artifacts, reserved, background, backend, budget):
    """A single flat fill across adjacent columns can leave paper-shaped holes over art."""
    record = row['removal_fallback']
    x, y, r, b = record['bounds']
    if (
        b - y < 550
        or b - y > 1724
        or r - x > 1024
        or record.get('protected_source_pixels') != 0
        or record.get('visual_review')
        or record.get('method') != 'local_surface_occlusion'
    ):
        return
    prefix = f'recovery-final-{index:03d}'
    source_ink = np.asarray(artifacts[prefix + '-commit-mask.png']) != 0
    original = np.asarray(artifacts[prefix + '-original.png'])
    prior = np.asarray(clean.crop((x, y, r, b)))
    if (source_ink & ~reserved[y:b, x:r]).any() or not np.array_equal(
        prior[source_ink], np.asarray(artifacts[prefix + '-cleanplate.png'])[source_ink]
    ):
        return
    busy = np.asarray(background.crop((x, y, r, b)).getchannel('A')) != 0
    l, t, u, v = record['outlined_tile_bounds']
    busy[max(0, t - y) : max(0, v - y), max(0, l - x) : max(0, u - x)] = True
    spans = np.flatnonzero(np.diff(np.r_[False, source_ink.any(0), False])).reshape(-1, 2)
    if not 2 <= len(spans) <= 8:
        return
    restore = np.zeros_like(source_ink)
    for left, right in spans:
        part = source_ink[:, left:right]
        _, _, w, h = cv2.boundingRect(np.uint8(part))
        if not 36 <= w <= 200 or h < max(525, 4 * w) or busy[:, left:right][part].any():
            continue
        band = np.zeros_like(source_ink)
        band[:, left:right] = part
        collar = _dilate(band, 15) & ~source_ink
        if collar.sum() >= 512 and _texture(_gray(original), collar).min() > 10:
            restore |= band
    if not restore.any():
        return
    left, _, width, _ = cv2.boundingRect(np.uint8(restore))
    if width > 480 or prior[restore].std() > 1:
        return
    start = max(0, min(r - x - 512, left - (512 - width) // 2))
    end = min(start + 512, r - x)
    area = np.s_[:, start:end]
    mask = restore[area]
    check = cv2.erode(np.uint8(mask), np.ones((5, 5), np.uint8)) != 0
    ring = _dilate(mask, 15) & ~source_ink[area]
    bounds = [x + start, y, x + end, b]
    result = _restore_texture(
        original[area], _gray(prior[area]), mask, check, ring, bounds, source, row, backend, budget
    )
    if result is None:
        return
    candidate, decision = result
    updated = prior.copy()
    updated[area][mask] = candidate[mask]
    artifacts[prefix + '-review-plate.png'] = Image.fromarray(updated)
    clean.paste(artifacts[prefix + '-review-plate.png'], (x, y, r, b))
    return decision


def review_columns(rgb, source, backend, rows, background, tiles, reserved, stats, *, clean=None, artifacts=None):
    """Retry visibly streaked classical display patches inside their original support."""
    from . import reconstruction

    if backend is None or not backend.config.get('models', {}).get('lama'):
        return
    budget = reconstruction.Budget(maximum_calls=16, maximum_seconds=100)
    for i, row in enumerate(rows):
        if not budget.available():
            break
        record = row.get('display_fallback', {})
        try:
            if (
                i in tiles
                and record.get('kind') == 'aggressive'
                and any(k.get('cleanup') == 'classical_telea_unverified' for k in record.get('routes', []))
            ):
                decision = _strip_candidate(rgb, source, row, *tiles[i], background, reserved, backend, budget)
            elif clean is not None and row.get('cleanup_method') == 'removal_with_outlined_target':
                record = row['removal_fallback']
                decision = _flat_columns(source, row, i, clean, artifacts, reserved, background, backend, budget)
            else:
                continue
        except reconstruction.BindingError:
            raise
        except (ValueError, OSError, RuntimeError, cv2.error, subprocess.SubprocessError, KeyError):
            stats['failed'] += 1
            break
        if decision:
            record['visual_review'] = decision
            stats['reviewed'] += 1
            stats['changed'] += 1
            stats['repairs'] += 1
    if budget.calls:
        stats['strip_calls'] = budget.calls
