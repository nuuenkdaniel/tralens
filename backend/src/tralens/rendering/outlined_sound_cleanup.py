"""Reconstruct overlapping outlined sounds from the original painted panel."""
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..ocr import crop_readings, outlined_sounds, sound_readings
from . import reconstruction as rec


def outlined_parts(pixels):
    """Find bounded light strokes with a dark rim in native coordinates."""
    white = (pixels.min(2) > 157) & (np.ptp(pixels, axis=2) < 55)
    gray = pixels.max(2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    items = []
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for i, (xx, yy, w, h, area) in enumerate(stats[1:], 1):
        if (not 5 <= area <= 1800 or not 7 <= max(w,h) <= 90 or min(w,h) < 2
                or min(xx,yy) < 2 or xx+w+2 > pixels.shape[1] or yy+h+2 > pixels.shape[0]):
            continue
        local = np.s_[yy-2:yy+h+2, xx-2:xx+w+2]
        body = (labels[local] == i).astype(np.uint8)
        ring = (cv2.dilate(body, ellipse) != 0) & (body == 0)
        if np.mean(gray[local][ring] < 112) < .73:
            continue
        glyph = body[2:-2, 2:-2]
        shape = cv2.resize(glyph.astype(np.float32), (18,18), interpolation=cv2.INTER_AREA)
        items.append((xx, yy, w, h, glyph, shape))
        if len(items) > 768:
            return []
    return items


def same_stroke(w, h, shape, sw, sh, exemplar):
    return (.52 < h/sh < 1.9 and .65 < (w/h)/(sw/sh) < 1.55 and
            np.minimum(shape,exemplar).sum() > .66*np.maximum(shape,exemplar).sum())


def joint_mask(rgb, owned, protected, zone, *, extend=False, seed_origins=None):
    x, y, right, bottom = zone
    roi = np.s_[y:bottom, x:right]
    pixels, support, other = rgb[roi], owned[roi], protected[roi]
    gray = pixels.max(2)
    items = []
    for xx,yy,w,h,glyph,shape in outlined_parts(pixels):
        local = np.s_[yy:yy+h,xx:xx+w]
        body = glyph != 0
        if other[local][body].any():
            continue
        inside = support[local][body].mean() > .5 and (seed_origins is None or (x+xx,y+yy) in seed_origins)
        items.append((xx,yy,w,h,glyph,inside,shape))
    seeds = [item for item in items if item[5]]
    if len(seeds) < 8:
        return np.zeros_like(support)
    core = np.zeros(support.shape, np.uint8)
    matches = []
    for xx, yy, w, h, glyph, inside, shape in items:
        if inside:
            core[yy:yy+h, xx:xx+w] |= glyph
        elif any((extend or (abs(xx-sx)<150 and abs(yy-sy)<95)) and same_stroke(w,h,shape,sw,sh,exemplar)
                 for sx, sy, sw, sh, _, _, exemplar in seeds):
            matches.append((xx, yy, w, h, glyph))
    # Without supplemental boxes, bridge adjacent copies only. Every shape
    # must still match an original seed, including on the second hop.
    for _ in range(2 if extend else 1):
        reach = cv2.dilate(core, np.ones((189, 299), np.uint8)) if extend else None
        for xx, yy, w, h, glyph in matches:
            if reach is None or reach[yy, xx]:
                core[yy:yy+h, xx:xx+w] |= glyph
    nearby = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19))) != 0
    dark = (gray < 90).astype(np.uint8)
    _, components, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    nearby &= dark != 0
    hits = np.bincount(components[nearby], minlength=len(stats))
    keep = (hits > .70*stats[:,-1]) & (stats[:,-1] < 6000) & (hits >= 6)
    if extend:
        # Touching outlines can form one large dark component. Complete a
        # small leftover tip only when the detected strokes explain almost all
        # of that component; a long panel line stays outside this allowance.
        keep |= (hits >= .90 * stats[:, -1]) & (stats[:, -1] - hits <= 512) & (stats[:, 2:4].max(1) <= 220)
    keep[0] = False
    ink = (core != 0) | nearby | keep[components]
    mask = (cv2.dilate(ink.astype(np.uint8), np.ones((5,5),np.uint8)) != 0) & ~other
    return complete_rims(pixels, mask, other)


def complete_rims(pixels, mask, protected):
    # A softer dark threshold joins neighboring rims. Check their near-black
    # cores separately for small slivers left inside an otherwise removed stroke.
    gray = pixels.max(2)
    core = (gray < 55) & (np.ptp(pixels, axis=2) < 20)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), 8)
    total = stats[:, cv2.CC_STAT_AREA]
    remainder = total - np.bincount(labels[mask & core], minlength=len(stats))
    complete = ((total >= 32) & (total <= 2400) & (remainder > 0) & (remainder <= 48)
                & (remainder <= .05 * total) & (stats[:, 2:4].max(1) <= 150))
    complete[0] = False
    complete[np.unique(labels[protected & core])] = False
    if complete.any():
        # Include the antialiased edge but never cross a neighboring text mask.
        nearby = cv2.dilate(mask.astype(np.uint8), np.ones((7,7), np.uint8)) != 0
        slivers = complete[labels] & nearby & ~mask
        fringe = cv2.dilate(slivers.astype(np.uint8), np.ones((3,3), np.uint8)) != 0
        mask |= fringe & (gray < 160) & (np.ptp(pixels, axis=2) < 34) & ~protected
    return mask


def clipped_rims(pixels, mask, owned, protected):
    """Recover black letter edges whose white center opens into a balloon or gutter."""
    if np.mean(np.ptp(pixels,axis=2)>24)<.12:
        return mask
    paper = (pixels.min(2)>245) & (np.ptp(pixels,axis=2)<10)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(paper.astype(np.uint8))
    broad = stats[:,-1]>3000
    broad[0] = False
    if not broad.any():
        return mask
    near_paper = cv2.dilate(broad[labels].astype(np.uint8), np.ones((9,9),np.uint8)) != 0
    near_letters = cv2.dilate(mask.astype(np.uint8), np.ones((25,135),np.uint8)) != 0
    dark = pixels.max(2)<85
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    rims = np.zeros_like(dark,dtype=np.uint8)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (35<=area<=2200 and 7<=max(w,h)<=115 and min(w,h)<=50):
            continue
        roi = np.s_[y:y+h,x:x+w]
        body = labels[roi]==i
        if (not near_letters[roi][body].any() or not owned[roi][body].all()
                or protected[roi][body].any() or mask[roi][body].mean()>.75
                or near_paper[roi][body].mean()<.08):
            continue
        ink = pixels[roi][body]
        if np.median(ink.max(1))<=17 and np.median(np.ptp(ink,axis=1))<=9:
            rims[roi][body] = 1
    return mask | ((cv2.dilate(rims,np.ones((5,5),np.uint8))!=0) & owned & ~protected)


def repair_gutter(pixels, plate, mask, protected):
    """Remove small connected glyph tips hanging into a wide band of bare paper."""
    paper = (pixels.min(2)>=245) & (np.ptp(pixels,axis=2)<6)
    fraction = paper.mean(1)
    band = cv2.dilate((fraction>=.90).astype(np.uint8)[:,None],np.ones((51,1),np.uint8))[:,0]!=0
    band &= (fraction>.68) & ((plate.min(2)>235).mean(1)>.82)
    if not band.any():
        return np.zeros_like(mask)
    near = cv2.dilate(mask.astype(np.uint8),np.ones((57,57),np.uint8))!=0
    ink = (pixels.min(2)<198) & near & ~protected
    kernel = np.ones((3,3),np.uint8)
    connected = cv2.dilate(mask.astype(np.uint8),np.ones((7,7),np.uint8))
    for _ in range(28):
        connected = cv2.dilate(connected,kernel) & (ink|mask).astype(np.uint8)
    eligible = ink & band[:,None]
    _,labels,stats,_ = cv2.connectedComponentsWithStats(eligible.astype(np.uint8),8)
    touched = np.zeros(len(stats),bool)
    touched[np.unique(labels[eligible & (connected!=0)])] = True
    touched &= (stats[:,2]<32) & (stats[:,3]<45) & (stats[:,3]>=5)
    touched[0] = False
    tails = (cv2.dilate(touched[labels].astype(np.uint8),kernel)!=0) & band[:,None] & ~mask & ~protected
    for row in np.flatnonzero(tails.any(1)):
        plate[row,tails[row]] = np.median(pixels[row,paper[row]],axis=0)
    return tails


def classical_repair(pixels, mask):
    """Diffuse the available colors through a cluster without borrowing gutter white."""
    inference = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    known = inference == 0
    paper = (pixels.min(2) >= 247) & (np.ptp(pixels, axis=2) < 8)
    donors = known.sum(1)
    bands = (donors >= 24) & ((paper & known).sum(1) >= .93 * donors)
    bands = cv2.morphologyEx(bands.astype(np.uint8)[:, None], cv2.MORPH_OPEN,
                             np.ones((5, 1), np.uint8))[:, 0]
    edges = np.r_[0, np.flatnonzero(np.diff(bands)) + 1, len(bands)]
    restored = pixels.copy()
    for top, bottom in zip(edges, edges[1:]):
        commit = mask[top:bottom]
        if not commit.any():
            continue
        crop = pixels[top:bottom]
        available = known[top:bottom]
        if bands[top]:
            restored[top:bottom][commit] = np.median(crop[available & paper[top:bottom]], axis=0)
            continue
        if not available.any():
            # At least one sampled row exists in every detected paper band.
            # Preserve the previous cleanup if this isolated strip has no donor.
            raise ValueError('outlined sound strip has no visible background')
        weights = available.astype(np.float32)
        colors = crop * weights[:, :, None]
        # Coarse levels carry color across wide strokes. At every level
        # the original visible pixels constrain the estimate again.
        estimate = np.median(crop[available], axis=0).astype(np.float32).reshape(1, 1, 3)
        for factor in (16, 8, 4, 2, 1):
            size = max(1, crop.shape[1] // factor), max(1, crop.shape[0] // factor)
            fixed = cv2.resize(colors, size, interpolation=cv2.INTER_AREA)
            free = 1 - cv2.resize(weights, size, interpolation=cv2.INTER_AREA)[:, :, None]
            estimate = cv2.resize(estimate, size)
            for _ in range(20):
                estimate = fixed + free * cv2.blur(estimate, (3, 3))
        restored[top:bottom][commit] = estimate[commit].round().clip(0, 255).astype(np.uint8)
    return restored


def tile_repair(rgb, zone, mask, protected, source, binding, backend, deadline, budget, router):
    x, y, right, bottom = zone
    page_mask = np.zeros(rgb.shape[:2], np.uint8)
    page_mask[y:bottom,x:right] = mask
    infer = cv2.dilate(page_mask, np.ones((7,7),np.uint8)) != 0
    restored = rgb[y:bottom,x:right].copy()
    requests = []
    for yy in range(y, bottom, 320):
        for xx in range(x, right, 320):
            ex, ey = min(xx+320,right), min(yy+320,bottom)
            if not page_mask[yy:ey,xx:ex].any():
                continue
            l, t = max(0,xx-96), max(0,yy-96)
            r, b = min(rgb.shape[1],ex+96), min(rgb.shape[0],ey+96)
            tile = np.s_[t:b,l:r]
            center = np.s_[yy-t:ey-t,xx-l:ex-l]
            commit = np.zeros((b-t,r-l), bool)
            commit[center] = page_mask[yy:ey,xx:ex]
            crop, inference, obstacle = rgb[tile], infer[tile], protected[tile]
            failure = None
            while True:
                remaining = deadline-time.monotonic()
                if remaining <= 0 or not budget.available():
                    raise TimeoutError('joint reconstruction budget exhausted')
                budget.calls += 1
                req = rec.request(source,binding,[l,t,r,b],crop,inference,commit,obstacle,
                                  attempt=int(failure is not None),model=rec.model_identity(backend.config))
                try:
                    answer = backend.reconstruct(req,crop,inference,commit,obstacle,timeout=min(req['limits']['seconds'],remaining))
                    break
                except (RuntimeError,OSError,MemoryError,subprocess.SubprocessError) as error:
                    if (router.config.get('backend') != 'auto' or backend.config['backend'] != 'sdxl-inpaint'
                            or 'lama' not in router.config['models']):
                        raise
                    # Keep this tile's exact source and guards, and keep using the
                    # available backend for the remaining tiles in this group.
                    failure = dict(model=backend.config['backend'],revision=req['revision'],error=type(error).__name__)
                    backend = rec.LocalReconstruction(router.config['models']['lama'],router.worker)
            req,inference,answer = rec.review_outline(router,req,answer,crop,inference,commit,obstacle,budget,deadline)
            result = rec.compose(req,crop,inference,commit,obstacle,answer)
            restored[yy-y:ey-y,xx-x:ex-x][commit[center]] = result[center][commit[center]]
            requests.append(dict(request=req, output_pixels_sha256=rec.pixels_hash(result)))
            if failure is not None:
                requests[-1]['worker_fallback'] = failure
            if 'outline_review' in answer:
                requests[-1]['outline_review'] = answer['outline_review']
    return restored, requests


def source_centered_lettering(text, font, coverage, frame, blocked, style, *, wrap=False, source_angle=None):
    """Let parallel diagonal effects interleave where their actual strokes leave room."""
    from . import natural
    l,t,r,b = map(int,frame)
    width,height = r-l,b-t
    if min(width,height)<8 or max(width,height)>1024 or width*height>160000 or len(text)>96:
        return None
    if source_angle:
        # Work in the word's own coordinates. A long English sound can fit along
        # a diagonal even when it cannot fit in the source's horizontal extent.
        if not wrap:
            width = min(640,max(width,round(style['min_size']*len(text)*.92)))
        height = max(height,2*style['min_size'])
        style = {**style,'rotation':0}
    canvas = Image.new('L',(width+24,height+20),255)
    try:
        layer,proof = natural.layout(text,font,coverage,canvas,style,fixed_breaks=None if wrap else ())
    except natural.ResourceLimit:
        raise
    except ValueError:
        return None
    ink = layer.getchannel('A').getbbox()
    glyph = layer.crop(ink)
    if source_angle:
        glyph = glyph.rotate(source_angle, Image.Resampling.BICUBIC, expand=True)
        glyph = glyph.crop(glyph.getchannel('A').getbbox())
        proof.update(source_rotation=source_angle,origin=None)
    tile = Image.new('RGBA',(glyph.width+12,glyph.height+12))
    tile.paste(glyph,(6,6))
    footprint = cv2.dilate(np.asarray(tile.getchannel('A')),np.ones((5,5),np.uint8)) != 0
    cx,cy = (l+r-tile.width)//2,(t+b-tile.height)//2
    offsets = range(-12,13,3)
    for dx,dy in sorted(((dx,dy) for dx in offsets for dy in offsets),key=lambda p:p[0]**2+p[1]**2):
        x,y = cx+dx,cy+dy
        if x<0 or y<0 or x+tile.width>blocked.shape[1] or y+tile.height>blocked.shape[0]:
            continue
        if not (blocked[y:y+tile.height,x:x+tile.width] & footprint).any():
            proof.update(original_layout_crop_bounds=list(ink),placement_policy='source_centered_outlined_sound')
            return tile,(x,y),proof
    return None


def _pack_nearby(choices, shape):
    """Place the most constrained sound first. Backtrack only within the work budget."""
    reserved = np.zeros(shape, bool)
    placed = {}
    searches = 0
    pixel_budget = 500_000_000

    def place(remaining):
        nonlocal searches, pixel_budget
        if not remaining:
            return True
        if searches >= 80 or pixel_budget <= 0:
            return False
        searches += 1
        best = None
        for key in remaining:
            variants, positions = choices[key]
            free = []
            for _, variant, x, y in positions:
                if any(v == variant and abs(x - px) < 9 and abs(y - py) < 9 for v, px, py in free):
                    continue
                footprint = variants[variant][2]
                height, width = footprint.shape
                pixel_budget -= footprint.size
                if pixel_budget <= 0:
                    return False
                if not (reserved[y:y+height, x:x+width] & footprint).any():
                    free.append((variant, x, y))
                    if len(free) == 8:
                        break
            if not free:
                return False
            if best is None or len(free) < len(best[1]):
                best = key, free

        key, free = best
        rest = [other for other in remaining if other != key]
        for variant, x, y in free:
            tile, proof, footprint = choices[key][0][variant]
            area = reserved[y:y+tile.height, x:x+tile.width]
            area[footprint] = True
            if place(rest):
                placed[key] = tile, (x, y), proof
                return True
            area[footprint] = False
        return False

    order = sorted(choices, key=lambda key: len(choices[key][1]))
    return placed if place(order) else None


def pack_parallel_sounds(original, raw, active, rows, blocked, zone, font_resolver, style, group_angle, *, scale):
    """Set a crowded run across its baseline while retaining the full letter height."""
    from . import natural, replacement

    x, y, right, bottom = zone
    pixels = original[y:bottom, x:right]
    members = set().union(*(ids for _, _, _, ids in active))
    polygons = {d['source_id']: np.asarray(d['polygon'], np.int32) - np.int32([x, y])
                for d in raw if d['source_id'] in members}
    if polygons.keys() != members:
        return None
    owned = np.zeros(blocked.shape, np.uint8)
    for polygon in polygons.values():
        cv2.fillPoly(owned, [polygon], 1)
    ink = joint_mask(pixels, owned != 0, blocked, (0, 0, right-x, bottom-y))
    if not ink.any():
        return None
    size = style['min_size']
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    forbidden = (blocked | (distance > .9 * size)).astype(np.float32)
    lettering = {**style, 'max_size': size, 'rotation': 0, 'leading': 0., 'outline': 2,
                 'fill': [255]*3, 'outline_fill': [0]*3}
    choices = {}
    for i, binding, _, ids in active:
        points = np.vstack([polygons[key] for key in ids])
        left, top = points.min(0).clip(0, None)
        right, bottom = np.minimum(points.max(0), pixels.shape[1::-1])
        text = binding['text']
        if right <= left or bottom <= top or len(text) > 96:
            return None
        cx, cy = (left+right)//2, (top+bottom)//2
        angle = rows[i].get('source_rotation') or group_angle
        panel = replacement.painted_panel_limits(pixels, (left, top, right, bottom))
        font, coverage = font_resolver(rows[i])
        variants, positions = [], []
        # Try one line and two widths for wrapping longer renditions on their baseline.
        widths = (size*len(text), (right-left)/scale, (right-left)*.88)
        for width in dict.fromkeys(min(720, max(68, round(w))) for w in widths):
            canvas = Image.new('L', (width, min(512, 5*size)), 255)
            try:
                layer, proof = natural.layout(text, font, coverage, canvas, lettering)
            except natural.ResourceLimit:
                raise
            except ValueError:
                continue
            if any(p['draw_text'] == proof['draw_text'] for _, p, _ in variants):
                continue
            glyph = layer.crop(layer.getchannel('A').getbbox())
            if scale < 1:
                glyph = glyph.resize((max(1, round(glyph.width*scale)), glyph.height), Image.Resampling.LANCZOS)
            glyph = glyph.rotate(angle, Image.Resampling.BICUBIC, expand=True)
            glyph = glyph.crop(glyph.getchannel('A').getbbox())
            tile = Image.new('RGBA', (glyph.width+4, glyph.height+4))
            tile.paste(glyph, (2, 2))
            footprint = cv2.dilate(np.asarray(tile.getchannel('A')), np.ones((3, 3), np.uint8)) != 0
            h, w = footprint.shape
            reach = min(36, size)
            x0, y0 = max(panel[0], cx-w//2-reach), max(panel[1], cy-h//2-reach)
            x1, y1 = min(panel[2]-w, cx-w//2+reach), min(panel[3]-h, cy-h//2+reach)
            if x1 < x0 or y1 < y0:
                continue
            # Only the rotated strokes need free space. Adjacent labels can
            # share the empty corners of their bounding boxes.
            collisions = cv2.matchTemplate(forbidden[y0:y1+h, x0:x1+w], footprint.astype(np.float32), cv2.TM_CCORR)
            yy, xx = np.where(collisions[::3, ::3] < .5)
            xx, yy = x0+3*xx, y0+3*yy
            scores = (xx+w/2-cx)**2 + (yy+h/2-cy)**2
            positions.extend((float(score), len(variants), int(px), int(py)) for score, px, py in zip(scores, xx, yy))
            proof.update(horizontal_scale=scale, source_rotation=angle, origin=None,
                         ink_bounds=tile.getchannel('A').getbbox(),
                         local_alpha_pixels=int(np.count_nonzero(tile.getchannel('A'))),
                         placement_policy='source_centered_outlined_sound')
            variants.append((tile, proof, footprint))
        if not positions:
            return None
        choices[i] = variants, sorted(positions)
    return _pack_nearby(choices, blocked.shape)


def plan_lettering(original, text, layout, raw, active, rows, artifacts, zone, protected, font_resolver, style, *, force=False):
    """Pack the verified targets together, keeping every other existing glyph fixed."""
    from . import natural, replacement, orientation
    x,y,right,bottom = zone
    base = np.asarray(text).copy()
    occupied = layout.copy()
    backings = np.zeros(layout.shape,bool)
    for i, _, _, _ in active:
        row = rows[i]
        if row['status'] != 'automatic_composed':
            continue  # This verified sound has no existing tile to lift.
        final = row.get('removal_fallback') or {}
        bounds = final.get('backing_bounds') or final.get('outlined_tile_bounds')
        if bounds:
            key = f'recovery-final-{i:03d}-text.png'
        else:
            key = f'recovery-{i:03d}-text.png'
            bounds = (row.get('reconstruction') or {}).get('bounds')
        layer = artifacts.get(key)
        if layer is None or not bounds:
            return None
        l,t,r,b = bounds
        alpha = np.asarray(layer.getchannel('A')) != 0
        if (alpha.shape != (b-t,r-l) or not np.array_equal(base[t:b,l:r][alpha],np.asarray(layer)[alpha])):
            return None
        base[t:b,l:r][alpha] = 0
        if final.get('backing_bounds') or final.get('outlined_tile_bounds'):
            occupied[t:b,l:r] = False
        else:
            occupied[t:b,l:r][alpha] = False
        if final.get('backing_bounds'):
            backings[t:b,l:r] = True
    fixed = occupied | (base[:,:,3]!=0)
    blocked = (fixed | protected)[y:bottom,x:right].copy()
    stage = Image.fromarray(base)
    placements = []
    # Give long lines first choice. Each subsequent label can still use any
    # free part of the verified source group inside its painted panel.
    member_ids = set().union(*(ids for _,_,_,ids in active))
    slopes = []
    for d in raw:
        if d['source_id'] in member_ids:
            p = np.asarray(d['polygon'])
            dx,dy = (p[1]-p[0]) + (p[2]-p[3])
            if dx>0 and .2*dx<abs(dy)<dx:
                slopes.append(float(-np.degrees(np.arctan2(dy,dx))))
    group_angle = float(np.median(slopes)) if len(slopes)>=3 and np.ptp(slopes)<16 else 0.
    packed = None
    if len(active) >= 3 and (group_angle or all(rows[i].get('source_rotation') for i, *_ in active)):
        for scale in (1., .70):
            packed = pack_parallel_sounds(original, raw, active, rows, blocked, zone, font_resolver,
                                          style, group_angle, scale=scale)
            if packed:
                break
    for i,binding,_,ids in sorted(active,key=lambda entry:-len(entry[1]['text'])):
        polygons = np.vstack([d['polygon'] for d in raw if d['source_id'] in ids])
        l,t = np.floor(polygons.min(0)).astype(int)
        r,b = np.ceil(polygons.max(0)).astype(int)
        frame = (max(0,l-x),max(0,t-y),min(right-x,r-x),min(bottom-y,b-y))
        l,t,r,b = replacement.painted_panel_limits(original[y:bottom,x:right],frame)
        confined = np.ones_like(blocked)
        confined[t:b,l:r] = blocked[t:b,l:r]
        font, coverage = font_resolver(rows[i])
        # Only tallied, corroborated sound effects enter this pass. Their source
        # quadrilaterals supply a baseline even when the English is wider.
        angle = group_angle
        if len(ids) == 1 and polygons.shape == (4,2):
            dx, dy = (polygons[1]-polygons[0]) + (polygons[2]-polygons[3])
            if dx > 0 and abs(dy) <= dx and (dy or not group_angle):
                angle = float(np.clip(-np.degrees(np.arctan2(dy,dx)), -20,20))
        # joint_mask only commits these placements on finding pale letter bodies
        # enclosed by dark rims in the source. Match that measured polarity.
        physical_angle = rows[i].get('source_rotation') or group_angle or None
        lettering_style = {**style,'rotation':float(np.clip(angle,-20,20)),'max_size':style['min_size'],
                           'fill':[255]*3,'outline_fill':[0]*3,'outline':2}
        fit = packed[i] if packed else source_centered_lettering(binding['text'],font,coverage,frame,confined,lettering_style,source_angle=physical_angle)
        if fit is None:
            # The uppercase rendition can be wider than its source. Try a
            # compact wrapped version on the same footprint before moving it.
            fit = source_centered_lettering(binding['text'],font,coverage,frame,confined,
                {**lettering_style,'min_size':min(style['min_size'],max(14,round(style['min_size']*.78)))},wrap=True,source_angle=physical_angle)
        if fit is None:
            for rotation in dict.fromkeys((lettering_style['rotation'],0)):
                try:
                    fit = replacement.patch_layout(binding['text'],font,coverage,frame,confined,
                        {**lettering_style,'rotation':rotation},outline=2)
                    break
                except natural.ResourceLimit:
                    raise
                except ValueError:
                    pass
        if fit is None and force:
            # One oversized rendition used to veto the reconstruction of
            # every neighboring copy of the same independently read effect.
            from . import compact_lettering
            try:
                pos,size,origin,shaped,options,proof = compact_lettering.fit(binding['text'],font,frame,confined,
                    lettering_style,original[y:bottom,x:right])
            except ValueError:
                return None
            layer = Image.new('RGBA',size)
            ImageDraw.Draw(layer).multiline_text(origin,shaped,fill='white',stroke_fill='black',**options)
            fit = layer,pos,proof
        if fit is None:
            return None
        layer,(px,py),proof = fit
        if rows[i].get('source_rotation'):
            layer,(px,py),proof = orientation.turn(layer,(px,py),proof,rows[i]['source_rotation'],
                ~confined,padding=6)
        h,w = layer.height,layer.width
        alpha = np.asarray(layer.getchannel('A'))
        blocked[py:py+h,px:px+w] |= cv2.dilate(alpha,np.ones((5,5),np.uint8)) != 0
        px,py = px+x,py+y
        occupied[py:py+h,px:px+w] |= alpha != 0
        stage.alpha_composite(layer,dest=(px,py))
        gl,gt,_,_ = layer.getchannel('A').getbbox()
        proof.update(page_tile_offset=[px,py],glyph_page_origin=[px+gl,py+gt])
        placements.append((i,proof,[px,py,px+w,py+h],layer))
    return stage,occupied,backings,placements



def bound_refrains(raw, rows, preview_units, units):
    """Bind repeated source text to the unit, selected reading and English rendition."""
    polygons = {d['source_id']: np.int32(d['polygon']) for d in raw}
    groups = {}
    for i, (row, record) in enumerate(zip(rows, preview_units)):
        binding = row.get('binding') or {}
        ids = binding.get('member_ids', [])
        decision = record.get('luna_decision') or {}
        if (len(ids) != 1 or ids[0] not in polygons or not binding.get('text')
                or record.get('unit_revision') != binding.get('unit_revision')
                or record.get('unit',{}).get('unit_id') != binding.get('unit_id')):
            continue
        if decision:
            if decision.get('category') != 'translation' or decision.get('english') != binding['text']:
                continue
            source = decision.get('source')
        else:
            unit = units[i]
            selected = binding.get('reread_selected_revision') or unit.selected_revision
            source = next((r.text for r in unit.readings if r.revision == selected), None)
        if not isinstance(source,str):
            continue
        motif = sound_readings.repeat(''.join(source.split()))
        if motif:
            groups.setdefault(motif, []).append((i, polygons[ids[0]]))
    return {motif: items for motif,items in groups.items() if 2 <= len(items) <= 32}


def visually_repeated(pixels, probability, entries, origin):
    """Associate actual outlined strokes in distinct impressions of the same refrain."""
    parts = outlined_parts(pixels)
    if not 8 <= len(parts) <= 384:
        return {}
    footprints = {}
    extents = {}
    support = [float((probability[y:y+h,x:x+w][glyph != 0] >= 64).mean())
               for x,y,w,h,glyph,_ in parts]
    confident = {k for k,score in enumerate(support) if score >= .20}
    for i, polygon in entries:
        local = polygon - origin
        left,top,w,h = cv2.boundingRect(local)
        extents[i] = (left,top,left+w,top+h)
        inside = []
        for k,(x,y,pw,ph,glyph,shape) in enumerate(parts):
            if cv2.pointPolygonTest(local,(float(x+pw/2),float(y+ph/2)),False) < 0:
                continue
            inside.append(k)
        if 2 <= len(inside) <= 128:
            footprints[i] = inside
    matched = {}
    for i,inside in footprints.items():
        left,top,right,bottom = extents[i]
        # Two overlapping OCR proposals can describe the very same strokes.
        # Only learn a shape from a physically separate, text-supported copy.
        exemplars = set()
        for j,other in footprints.items():
            l,t,r,b = extents[j]
            if r <= left or right <= l or b <= top or bottom <= t:
                exemplars.update(confident.intersection(other))
        seeds = set()
        for k in inside:
            x,y,w,h,_,shape = parts[k]
            if any(same_stroke(w,h,shape,*parts[e][2:4],parts[e][-1]) for e in exemplars):
                seeds.add(k)
        if len(seeds) < 2:
            continue
        if right-left >= 220 and right-left > 2.2*(bottom-top):
            # A different impression can lose an entire tiny accent or stroke
            # to paper. Complete strongly text-supported rims directly next to
            # verified strokes. Never use these additions as new anchors.
            neighboring = np.zeros(pixels.shape[:2], np.uint8)
            for k in seeds:
                x,y,w,h = parts[k][:4]
                cv2.rectangle(neighboring,(x-7,y-7),(x+w+7,y+h+7),1,-1)
            for k in inside:
                x,y,w,h = parts[k][:4]
                if support[k] >= .88 and neighboring[y:y+h,x:x+w].any():
                    seeds.add(k)
        matched[i] = {(int(parts[k][0]+origin[0]),int(parts[k][1]+origin[1])) for k in seeds}
    return matched


def finish(rgb, clean, text, layout, erase, raw, units, rows, source, backend, artifacts, font_resolver, style, *, force=False, preview_units=(), text_mask=None):
    extra = {d['source_id']: d for d in raw if d.get('reason') == 'supplemental_rotated_sound_region'
             and d.get('ocr_metadata',{}).get(outlined_sounds.POLICY)}
    discovered = {d['source_id']:d['text'] for d in raw if d.get('reason')=='frontier_discovery'
                  and d.get('ocr_metadata',{}).get('frontier_discovery',{}).get('proposal',{}).get('source')==d['text']}
    candidates = []
    single_beats = set()
    corroborated = set()
    long_runs = {}
    original = np.asarray(rgb)
    groups = bound_refrains(raw, rows, preview_units, units) if text_mask is not None else {}
    zones = None
    visual = {}
    native_corroborated = set()
    if groups:
        zones = outlined_sounds.zones(original,[d['polygon'] for d in raw if d['source_id'] not in extra])
        # A detector sometimes bounds the whole refrain. The generic discovery
        # zones deliberately exclude regions with no uncovered lettering. Two
        # independently bound wide runs may still corroborate each other, but
        # get repaired separately so the mask cannot bridge a panel gutter.
        visual_zones = list(zones)
        for items in groups.values():
            wide = []
            for i,poly in items:
                x,y,w,h = cv2.boundingRect(poly)
                if (220<=w<=1024 and w>2.2*h and w*h<=160000 and not
                        any(l<=x+w/2<r and t<=y+h/2<b for l,t,r,b in zones)):
                    wide.append((i,x,y,w,h))
            for k,(i,x,y,w,h) in enumerate(wide):
                for j,xx,yy,ww,hh in wide[k+1:]:
                    if abs((yy+hh/2)-(y+h/2)) > .6*max(h,hh) or not (x+w<=xx or xx+ww<=x):
                        continue
                    frame=(max(0,min(x,xx)-16),max(0,min(y,yy)-16),
                           min(rgb.width,max(x+w,xx+ww)+16),min(rgb.height,max(y+h,yy+hh)+16))
                    if len(visual_zones)<4 and frame not in visual_zones and (frame[2]-frame[0])*(frame[3]-frame[1])<=450000:
                        visual_zones.append(frame)
                        long_runs[i]=(x,y,x+w,y+h)
                        long_runs[j]=(xx,yy,xx+ww,yy+hh)
        for x,y,r,b in visual_zones[:4]:
            # A second local view costs one forward per qualifying panel.
            entries = [(motif, [(i,p) for i,p in items
                                if x <= p[:,0].mean() < r and y <= p[:,1].mean() < b])
                       for motif,items in groups.items()]
            entries = [(motif,items) for motif,items in entries if len(items) >= 2]
            if not entries or (r-x)*(b-y)>900000:
                continue
            pixels = original[y:b,x:r]
            try:
                probability = np.maximum(text_mask.raw[y:b,x:r], text_mask.zoom(pixels))
            except (ValueError, MemoryError, cv2.error):
                probability = text_mask.raw[y:b,x:r]
            for motif,items in entries:
                matches = visually_repeated(pixels,probability,items,np.int32([x,y]))
                if len(matches) >= 2:
                    visual.update({i:(motif,seeds) for i,seeds in matches.items()})
    long_runs = {i:box for i,box in long_runs.items() if i in visual}
    for i, (unit, row) in enumerate(zip(units, rows)):
        placed = row['status'] == 'automatic_composed'
        weak_source = not placed and row.get('reason_code') == 'uncorroborated_source'
        if not placed and (not row.get('binding') or
                (not weak_source and row.get('reason_code') not in ('coverage_uncertain_geometry','component_spill'))):
            continue
        binding = row['binding']
        selected = binding.get('reread_selected_revision') or unit.selected_revision
        reading = next((r for r in unit.readings if r.revision == selected), None)
        if reading is None:
            continue
        ids = binding['member_ids']
        discovery = [discovered.get(key) for key in ids]
        beat = discovery[0] if discovery and all(v==discovery[0] for v in discovery) else None
        # A vision model may report one beat per box instead of a repeated
        # string. Group these only alongside independent readings of the same
        # motif and only if their outlined ink is present in every footprint.
        single = beat and sound_readings.repeat(beat*2)==beat and reading.text in (
            beat,beat*len(ids),beat*2,beat[-1]+beat*len(ids))
        discovered_repeat = len(ids)==1 and beat==reading.text and sound_readings.repeat(reading.text)
        if row.get('reason_code')=='component_spill' and not single and i not in visual:
            continue
        if not placed and reading.origin != crop_readings.ENGINE and not (discovered_repeat or single or i in visual):
            continue
        motif = beat if single else sound_readings.repeat(reading.text) or sound_readings.clipped_motif(reading.text)
        if i in visual:
            motif = visual[i][0]
            corroborated.update(ids)
            single = False
        if motif:
            ids = set(binding['member_ids'])
            centers = [np.mean(d['polygon'], axis=0) for d in raw if d['source_id'] in ids]
            if centers:
                if reading.origin == crop_readings.ENGINE and len(ids) == 1:
                    if not weak_source and not single:
                        native_corroborated.update(ids)
                        corroborated.update(ids)
                    if reading.text.count(motif)>=4:
                        poly=next(d['polygon'] for d in raw if d['source_id'] in ids)
                        l,t=np.floor(np.min(poly,axis=0)).astype(int)
                        r,b=np.ceil(np.max(poly,axis=0)).astype(int)
                        if 220<=r-l<=1024 and 2.2*(b-t)<r-l and (r-l)*(b-t)<=160000:
                            long_runs[i]=(int(l),int(t),int(r),int(b))
                if not weak_source or i in long_runs:
                    candidates.append(((i, binding, motif, ids), centers))
                    if single:
                        single_beats.add(i)
    if not extra and not corroborated:
        return clean, text, []
    plate = np.asarray(clean).copy()
    if zones is None:
        zones = outlined_sounds.zones(original,[d['polygon'] for d in raw if d['source_id'] not in extra])
    # Discovery zones look for glyphs outside detector boxes. A correctly
    # localized long refrain may already cover every glyph in its strip.
    regions=[(zone,None) for zone in zones]
    for item,centers in candidates:
        i,_,motif,ids=item
        if i not in long_runs or (ids & corroborated and any(
                l<=centers[0][0]<r and t<=centers[0][1]<b for l,t,r,b in zones)):
            continue
        if any(other[0]!=i and other[2]==motif and other[3]&corroborated for other,_ in candidates):
            regions.append((long_runs[i],i))
            if len(regions)>=len(zones)+4:
                break
    reports = []
    deadline, budget = time.monotonic()+180, rec.Budget(maximum_calls=16)
    for index,(bounds,run_index) in enumerate(regions):
        active = [item for item, centers in candidates
                  if ((run_index is None and rows[item[0]].get('reason_code')!='uncorroborated_source')
                      or item[0]==run_index) and all(bounds[0]<=x<bounds[2] and bounds[1]<=y<bounds[3] for x,y in centers)]
        l,t,r,b = bounds
        group_motifs = {item[2] for item in active if item[0] not in single_beats and item[3] & corroborated}
        active = [item for item in active if item[0] not in single_beats or item[2] in group_motifs]
        zone = [max(0,l-36),max(0,t-36),min(rgb.width,r+36),min(rgb.height,b+36)]
        x,y,right,bottom = zone
        roi = np.s_[y:bottom,x:right]
        def lettering_for(group, obstacle):
            if not group or len(group)>18 or (right-x)*(bottom-y)>900000:
                return None
            preferred = max(style['min_size'],round(.70*style['max_size']))
            for size in dict.fromkeys((preferred,style['min_size'])):
                lettering = plan_lettering(original,text,layout,raw,group,rows,artifacts,zone,obstacle,
                                           font_resolver,{**style,'min_size':size},force=force)
                if lettering is not None:
                    return lettering
        pending = [item for item in active if rows[item[0]]['status'] != 'automatic_composed']
        lettering = None
        if pending and len(active) <= 18 and len({item[2] for item in active}) == 1:
            # Drifting OCR polygons can overlap adjacent copies of the same effect.
            # Reserve and place the entire group before opening any new source.
            members = set().union(*(item[3] for item in active))
            if run_index is not None or len(members & corroborated) >= 2:
                neighbors = np.zeros(erase.shape,np.uint8)
                for d in raw:
                    if d['source_id'] not in members:
                        cv2.fillPoly(neighbors,[np.asarray(d['polygon'],np.int32)],1)
                lettering = lettering_for(active,cv2.dilate(neighbors,np.ones((5,5),np.uint8)) != 0)
        if lettering is None:
            active = [item for item in active if rows[item[0]]['status'] == 'automatic_composed']
            pending = []
        all_ids = set().union(*(item[3] for item in active))
        if not all_ids.difference(extra) or len({item[2] for item in active}) != 1:
            continue
        motif = active[0][2]
        added = all_ids.intersection(extra)
        if added:
            if not any(any(a[0] in all_ids.difference(extra) for a in extra[k]['ocr_metadata'][outlined_sounds.POLICY]['anchors'])
                       and sound_readings.repeat(outlined_sounds.confirmed_text(extra[k]['ocr_metadata'][outlined_sounds.POLICY]['readings']) or '') == motif
                       for k in added):
                continue
        elif run_index is None and len(all_ids & corroborated) < 2:
            continue
        owned = np.zeros(erase.shape,np.uint8)
        protected = np.zeros_like(owned)
        for d in raw:
            cv2.fillPoly(owned if d['source_id'] in all_ids else protected,[np.asarray(d['polygon'],np.int32)],1)
        obstacle = cv2.dilate(protected,np.ones((5,5),np.uint8)) != 0
        eligible = np.zeros_like(erase)
        for i, _, _, _ in active:
            for key, prefix in [('reconstruction',f'recovery-{i:03d}'),('removal_fallback',f'recovery-final-{i:03d}')]:
                detail = rows[i].get(key) or {}
                if key == 'reconstruction':
                    if detail.get('status') != 'composed_unverified':
                        continue
                    prefix += f"-{detail.get('selected_attempt')}"
                mask = artifacts.get(prefix+'-commit-mask.png')
                if mask is not None and detail.get('bounds'):
                    l,t,r,b = detail['bounds']
                    eligible[t:b,l:r] |= np.asarray(mask) != 0
        prior_other = obstacle
        if lettering is None:
            lettering = lettering_for(active,prior_other)
        if run_index is not None and lettering is None:
            continue
        backings = np.zeros_like(erase) if lettering is None else lettering[2]
        obstacle = prior_other | (erase & ~eligible & ~backings)
        for row in rows:
            backing = (row.get('removal_fallback') or {}).get('backing_bounds')
            if backing:
                l,t,r,b = backing
                obstacle[t:b,l:r] |= ~backings[t:b,l:r]
        seeds = None
        if not added and not all_ids.intersection(native_corroborated) and all(i in visual for i,_,_,_ in active):
            seeds = set().union(*(visual[i][1] for i,_,_,_ in active))
        mask = joint_mask(original,owned!=0,obstacle,zone,extend=not added and run_index is None,seed_origins=seeds)
        if not mask.any():
            continue
        # Every newly placed target must have visible outlined ink in its own footprint.
        def supported(ids):
            footprint = np.zeros(mask.shape,np.uint8)
            for d in raw:
                if d['source_id'] in ids:
                    cv2.fillPoly(footprint,[np.asarray(d['polygon'],np.int32)-[x,y]],1)
            return np.count_nonzero(mask & (footprint != 0)) >= max(20,.06*footprint.sum())
        tested = active if run_index is not None else pending
        if (any(not supported(ids) for _,_,_,ids in tested) or
                any(not supported({key}) for i,_,_,ids in active if i in single_beats for key in ids)):
            continue
        pixels = original[roi]
        if run_index is not None:
            mask = clipped_rims(pixels,mask,owned[roi]!=0,obstacle[roi])
        selected = rec.region_backend(backend,pixels,mask)
        # The broad first cleanup may include an entire dark costume or shadow.
        # Only add antialiased tips next to confirmed strokes. Return the rest of
        # the original paint from these exact members, including dark details.
        earlier = eligible[roi] & erase[roi] & ~obstacle[roi]
        near = cv2.dilate(mask.astype(np.uint8), np.ones((7,7),np.uint8)) != 0
        black = pixels.max(2) < 65
        white = (pixels.min(2) > 200) & (np.ptp(pixels,axis=2) < 32)
        mask |= earlier & near & (black | white)
        known = earlier & ~mask
        binding = dict(active[0][1], related_bindings=[item[1] for item in active[1:]])
        report = dict(bounds=zone,source_ids=sorted(all_ids))
        if seeds is not None:
            report['matched_native_strokes'] = len(seeds)
        reports.append(report)
        try:
            if selected is None:
                restored = classical_repair(pixels, mask)
                requests = []
                report['method'] = 'classical_diffusion'
            else:
                restored, requests = tile_repair(original,zone,mask,obstacle,source,binding,selected,deadline,budget,backend)
        except rec.BindingError:
            raise
        except (ValueError,OSError,MemoryError,RuntimeError,subprocess.SubprocessError,cv2.error) as error:
            report.update(status='previous_cleanup_preserved',reason=str(error)[:500])
            continue
        if lettering is not None:
            text, new_layout, _, placements = lettering
            layout[:] = new_layout
            # The opaque patch originally covered pristine art and possibly
            # glyphs. Restore its source first, then compose the shared repair.
            plate[backings] = original[backings]
            for i,proof,tile,layer in placements:
                if rows[i]['status'] != 'automatic_composed':
                    rows[i].update(status='automatic_composed',reason_code=None,reason=None,
                                   cleanup_method='outlined_sound_group',render_quality='best_effort')
                rows[i]['layout'] = proof
                rows[i]['outlined_sound_placement'] = tile
                artifacts[f'outlined-sound-{index}-{i}-text.png'] = layer
            report['placed_translations'] = len(placements)
            report['replaced_backing_pixels'] = int(backings.sum())
        plate[roi][mask] = restored[mask]
        plate[roi][known] = pixels[known]
        tails = repair_gutter(pixels,plate[roi],mask,obstacle[roi])
        if tails.any():
            artifacts[f'outlined-sound-{index}-gutter.png'] = Image.fromarray(tails.astype(np.uint8)*255)
            report['gutter_pixels'] = int(tails.sum())
        erase[roi] |= mask | tails
        report.update(status='composed',requests=requests,reconstructed_pixels=int(mask.sum()),restored_original_pixels=int(known.sum()))
        for label, support in [('commit',mask),('original',known)]:
            artifacts[f'outlined-sound-{index}-{label}.png'] = Image.fromarray(support.astype(np.uint8)*255)
    return Image.fromarray(plate), text, reports
