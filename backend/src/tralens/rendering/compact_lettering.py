"""Exact lettering for a source whose usual balloon layout could not fit."""
from io import BytesIO
import math
from functools import lru_cache
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class NoLetteringRoom(ValueError):
    """A candidate is valid, but there is no free rectangle in this window."""


def wrap(text, font, width):
    """Retain every character and prefer spaces. Split long words only as needed."""
    lines = []
    for paragraph in text.split('\n'):
        while paragraph and font.getlength(paragraph.rstrip()) > width:
            lo, hi = 0, len(paragraph)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if font.getlength(paragraph[:mid].rstrip()) <= width:
                    lo = mid
                else:
                    hi = mid - 1
            cut = max((i+1 for i,c in enumerate(paragraph[:lo]) if c.isspace() or c in '-‐'), default=lo)
            if cut == 0:
                return None
            # If a forced break lands just before closing punctuation, carry
            # the last letter across with it. Keep explicit newlines intact.
            while 1 < cut < len(paragraph) and paragraph[cut] in '.,!?:;)]}…’”':
                cut -= 1
            while cut < len(paragraph) and unicodedata.combining(paragraph[cut]):
                cut += 1
            lines.append(paragraph[:cut])
            paragraph = paragraph[cut:]
        lines.append(paragraph)
    return lines


def splits_word(left, right):
    # Possessives and contractions are still one word across an apostrophe.
    if not left or not right:
        return False
    # Separators inside a quantity, price or version are not word boundaries.
    if len(left) >= 2 and left[-2].isdigit() and left[-1] in ',.:' and right[0].isdigit():
        return True
    return (left[-1].isalnum() and right in ('—','–')
            or (left[-1].isalnum() or left[-1] in "'’") and right[0].isalnum()
            or left[-1].isalnum() and right[:1] in "'’" and right[1:2].isalnum())


def fit(text, font_data, bounds, blocked, style, clean, *, width_scale=1.):
    """Find the closest unoccupied rectangle in this source's neighborhood."""
    left,top,right,bottom = bounds
    h,w = blocked.shape
    cx,cy = (left+right)/2,(top+bottom)/2
    integral = cv2.integral(blocked.astype(np.uint8))
    probe = ImageDraw.Draw(Image.new('L',(1,1)))
    paper = np.median(clean[top:bottom,left:right].reshape(-1,3),axis=0)
    distance = np.abs(clean.astype(np.int16)-paper.astype(np.int16)).max(2)
    flat = np.mean(distance[top:bottom,left:right] < 22) > .6
    edges = None
    spill_cost = 60
    if flat:
        outside = distance > 40
        if style.get('connected_balloon') and paper.min() >= 245:
            # A white gutter across an illustration is a different surface.
            # Score spill against the connected paper underneath the source.
            _, sheets = cv2.connectedComponents(np.uint8(~outside), connectivity=4)
            hits = np.bincount(sheets[top:bottom, left:right].ravel())
            hits[0] = 0
            owner = hits.argmax()
            if hits[owner] > .65 * (right-left) * (bottom-top):
                outside = sheets != owner
                spill_cost = 16
        edges = cv2.integral(np.uint8(outside))
    floor = style.get('readability_floor', 8)
    target = max(floor, 12, style['min_size'])
    best = None
    sizes = sorted({max(floor,round(target*f)) for f in (1,.85,.70,.56,.44,.34)} | {floor},reverse=True)
    for size in sizes:
        font = ImageFont.truetype(BytesIO(font_data),size)
        preferred = int(size * math.sqrt(max(1,len(text))) * 1.1)
        spans = [right-left, int(1.35*(right-left)), preferred, 2*preferred, w-2]
        if 'readability_floor' in style:
            words = text.split()
            if words:
                spans.append(math.ceil(max(font.getlength(word) for word in set(words))*width_scale) + 2)
                # A hyphen already marks a natural break in narrow names and compounds.
                if '-' in text or '‐' in text:
                    parts = text.replace('-', '- ').replace('‐', '‐ ').split()
                    spans.append(math.ceil(max(font.getlength(part) for part in parts)) + 2)
            spans.extend(range(max(size * 3, preferred // 2), min(w, 2 * preferred), size))
        widths = sorted({min(w-2,max(8,v)) for v in spans})
        for width in widths:
            lines = wrap(text,font,(width-2)/width_scale)
            if not lines:
                continue
            shaped = '\n'.join(line.rstrip() for line in lines)
            spacing = max(1,size//8)
            outline = max(1, round(floor / 9))
            align = 'left' if 'readability_floor' in style and len(lines)>=4 and len(text)>=100 else 'center'
            options = dict(font=font,align=align,spacing=spacing,stroke_width=outline)
            x,y,r,b = probe.multiline_textbbox((0,0),shaped,**options)
            tw,th = math.ceil(r)-math.floor(x),math.ceil(b)-math.floor(y)
            tw = max(1,round(tw*width_scale))
            if not (0 < tw <= w and 0 < th <= h):
                continue
            free = integral[th:,tw:] - integral[:-th,tw:] - integral[th:,:-tw] + integral[:-th,:-tw] == 0
            stride = 3
            ys,xs = np.nonzero(free[::stride,::stride])
            if len(xs):
                ys,xs = ys*stride,xs*stride
            else:
                ys,xs = np.nonzero(free)
                if not len(xs):
                    continue
            # All penalties are expressed in units of the requested type size.
            # Crossing a panel, separating a word or displacing the whole line
            # costs more than a modest reduction of the font.
            spill_x = np.maximum(0,left-xs) + np.maximum(0,xs+tw-right)
            spill_y = np.maximum(0,top-ys) + np.maximum(0,ys+th-bottom)
            costs = ((xs+tw/2-cx)**2 + (ys+th/2-cy)**2 + spill_x**2 + spill_y**2)/target**2
            if edges is not None:
                contrast = edges[ys+th,xs+tw]-edges[ys,xs+tw]-edges[ys+th,xs]+edges[ys,xs]
                costs += spill_cost*contrast/(tw*th)
            idx = costs.argmin()
            breaks = sum(splits_word(a, b) for a, b in zip(lines, lines[1:]))
            rank = float(costs[idx]) + 32*breaks + 2*(target/size-1)**2
            if 'readability_floor' in style:
                rank = (breaks, rank)
            if best is None or rank < best[0]:
                best = rank,(int(xs[idx]),int(ys[idx])),(tw,th),(-x,-y),shaped,options,lines,size
    if best:
        _,xy,dims,origin,shaped,options,lines,size = best
        return xy,dims,origin,shaped,options,dict(original_text=text,lines=lines,size=size)
    raise NoLetteringRoom('no unoccupied local rectangle for compact lettering')


@lru_cache(maxsize=1)
def english_hyphens():
    from pyphen import Pyphen
    return Pyphen(lang='en_US', left=2, right=3)


def syllable_lines(text, font):
    """Try a real English syllable boundary if a short balloon still splits words."""
    if not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){0,4}[.?!…]*", text):
        return
    words = text.split(' ')
    index = max(range(len(words)),key=lambda i:font.getlength(words[i]))
    word = words[index].rstrip('.?!…')
    if len(word) < 6 or not (word.islower() or word.istitle()):
        return
    # Prefer the most balanced lines. Preserve source spaces in the layout
    # record and add the discretionary hyphen only to the displayed lettering.
    parts = [w+' ' for w in words[:-1]] + words[-1:]
    positions = sorted(english_hyphens().positions(word),
                       key=lambda p:max(font.getlength(word[:p]+'-'),font.getlength(words[index][p:])))
    for cut in positions[:4]:
        lines = parts[:index] + [word[:cut],parts[index][cut:]] + parts[index+1:]
        yield lines, index


def narrow_breaks(lines, font):
    """Repair just the split word, keeping the surrounding rows in place."""
    broken = [i for i,(a,b) in enumerate(zip(lines,lines[1:])) if splits_word(a,b)]
    if not broken or len(broken)>2 or broken[-1]-broken[0] != len(broken)-1:
        return
    start,stop = broken[0],broken[-1]+2
    parts = ''.join(lines[start:stop])
    word = parts.rstrip()
    if not re.fullmatch(r"[A-Z]?[a-z]{5,18}[.?!…]*",word):
        return
    candidates = [pieces for pieces,_ in syllable_lines(word,font)]
    if len(broken) == 2:
        cuts = english_hyphens().positions(word.rstrip('.?!…'))
        if len(cuts) == 2:
            first,second = cuts
            candidates.append([word[:first],word[first:second],word[second:]])
    for pieces in candidates:
        pieces[-1] += parts[len(word):]
        yield lines[:start]+pieces+lines[stop:],list(range(start,start+len(pieces)-1))


def source_paper(clean, blocked, bounds, size, dark=False):
    """Find the usable paper once for all line breaks of this translation."""
    left, top, right, bottom = bounds
    pad = min(64, 2 * size)
    x0, y0 = max(0, left-pad), max(0, top-pad)
    x1, y1 = min(clean.shape[1], right+pad), min(clean.shape[0], bottom+pad)
    if (x1-x0)*(y1-y0) > 400_000:
        return None
    area = np.s_[y0:y1, x0:x1]
    clearance = max(1, min(4, round(size/16)))
    kernel = np.ones((1, 2*clearance+1), np.uint8)
    neighbor = cv2.dilate(blocked[area].astype(np.uint8), kernel) != 0
    blank = clean[area].max(2) <= 12 if dark else clean[area].min(2) >= 245
    free = blank & ~neighbor
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    source = labels[top-y0:bottom-y0, left-x0:right-x0]
    counts = np.bincount(source.ravel(), minlength=2)
    counts[0] = 0
    if counts.max() < .70 * source.size:
        return None
    paper = cv2.erode(np.uint8(labels == counts.argmax()), np.ones((3,3), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return x0, y0, 1-paper, 'white' if dark else 'black'


def on_source_paper(clean, blocked, bounds, shaped, options, size, angle, *, compact_label=False,
                    crowded=False, surface=None, improve=0.):
    """Fit actual glyphs on connected source paper, including the corners of tilted labels."""
    if len(shaped) > 300:
        return
    surface = surface or source_paper(clean, blocked, bounds, size)
    if surface is None:
        return
    left, top, right, bottom = bounds
    x0, y0, outside, ink = surface
    ph, pw = outside.shape
    # On confirmed flat paper the English needs neither backing nor outline.
    options = {**options, 'stroke_width': 0, 'spacing': max(1, size//16), 'align': 'center'}
    probe = ImageDraw.Draw(Image.new('L', (1,1)))
    l, t, r, b = probe.multiline_textbbox((0,0), shaped, **options)
    width, height = math.ceil(r)-math.floor(l)+4, math.ceil(b)-math.floor(t)+4
    scales = (1., .92, .86, .8)
    if not angle:
        if crowded:
            scales += (.76, .72, .68, .65)
            if '\n' in shaped:
                scales += (.62, .60)
        elif compact_label:
            scales += (.76, .72, .70, .68, .66)
        elif re.fullmatch(r"[A-Za-z]{3,18}[.?!…]*",shaped):
            scales += (.76, .72, .70)
    if width * height > 150_000 or height > ph or width*scales[-1] > pw+4:
        return None
    tile = Image.new('RGBA', (width, height))
    ImageDraw.Draw(tile).multiline_text((2-math.floor(l), 2-math.floor(t)), shaped, fill=ink, **options)
    glyph = tile.crop(tile.getchannel('A').getbbox())
    cx, cy = (left+right)/2-x0, (top+bottom)/2-y0
    for scale in scales:
        if scale <= improve:
            break
        candidate = glyph if scale == 1 else glyph.resize(
            (max(1, round(glyph.width*scale)), glyph.height), Image.Resampling.LANCZOS)
        if angle:
            candidate = candidate.rotate(angle, Image.Resampling.BICUBIC, expand=True)
            candidate = candidate.crop(candidate.getchannel('A').getbbox())
        w, h = candidate.size
        if w > pw or h > ph:
            continue
        strokes = np.uint8(np.asarray(candidate.getchannel('A')) != 0)
        scores = cv2.matchTemplate(outside, strokes, cv2.TM_CCORR)
        yy, xx = np.where(scores < .5)
        dx, dy = xx+w/2-cx, yy+h/2-cy
        anchored = (abs(dx) <= (right-left)/2) & (abs(dy) <= (bottom-top)/2)
        if crowded and '\n' not in shaped:
            anchored &= dx**2 + dy**2 <= (.75*size)**2
        if anchored.any():
            index = np.argmin(np.where(anchored, dx**2+dy**2, np.inf))
            return candidate, (int(xx[index])+x0, int(yy[index])+y0), scale


def condense(text, font_data, frame, blocked, style, clean):
    """Last resort for a full strip between other lines. Never lower the reader floor."""
    # Keep explicit line breaks if any condensed layout can preserve them.
    # Reflow a paragraph only after exhausting those possibilities.
    for label in dict.fromkeys((text, text.replace('\n', ' '))):
        for scale in ((.82, .70) if label == text else (1., .82, .70)):
            try:
                result = fit(label, font_data, frame, blocked, style, clean, width_scale=scale)
            except NoLetteringRoom:
                continue
            proof = result[-1]
            proof.update(original_text=text, horizontal_scale=scale, reflowed=label != text)
            return result
    raise NoLetteringRoom('no unoccupied local rectangle for compact lettering')


def letters(clean, bounds, blocked, text, font_data, style, *, angle=None):
    left,top,right,bottom = bounds
    full_h,full_w = blocked.shape
    # Start locally. An especially dense panel can leave the only contiguous
    # space for a long paragraph just outside the first search window.
    limits = [768]
    if 'readability_floor' in style:
        # A long credit line can occupy almost the full page width while the
        # two adjacent rows leave room for exactly one line at the reader floor.
        for limit in (1280, 2048):
            if max(full_w,full_h) > limits[-1]:
                limits.append(limit)
    for limit in limits:
        sw,sh = min(full_w,limit),min(full_h,limit)
        sx = min(full_w-sw,max(0,(left+right-sw)//2))
        sy = min(full_h-sh,max(0,(top+bottom-sh)//2))
        roi = np.s_[sy:sy+sh,sx:sx+sw]
        frame = max(0,left-sx),max(0,top-sy),min(sw,right-sx),min(sh,bottom-sy)
        try:
            xy,(w,h),origin,shaped,options,proof = fit(text,font_data,frame,blocked[roi],style,clean[roi])
            break
        except NoLetteringRoom:
            if limit != limits[-1]:
                continue
            if 'readability_floor' not in style:
                raise
            xy,(w,h),origin,shaped,options,proof = condense(text, font_data, frame, blocked[roi], style, clean[roi])
    xy = (xy[0]+sx,xy[1]+sy)
    x,y = xy
    displaced = x+w <= left or x >= right or y+h <= top or y >= bottom
    # Narrow narration boxes can have their center in the right place while
    # the rendered rectangle straddles their border and neighboring artwork.
    source = clean[top:bottom,left:right]
    spilling = crowded = False
    check_rim = 'readability_floor' in style and (len(proof['lines']) >= 2 or 3 <= len(text) <= 22)
    dark = check_rim and not angle and (source.max(2) <= 12).mean() >= .8
    if check_rim and (dark or (source.min(2) >= 245).mean() >= .8):
        landing = clean[y:y+h,x:x+w]
        outside = landing.max(2) > 12 if dark else landing.min(2) < 245
        spilling = len(proof['lines']) >= 2 and outside.mean() > .10
        if not angle and len(text) <= 72 and '\n' not in text and outside.any():
            # A thin balloon rim can cross several letters without occupying
            # much of their rectangle. Check the actual strokes, not the halo.
            if 'horizontal_scale' in proof:
                crowded = spilling or displaced
            else:
                trial = Image.new('L', (w,h))
                ImageDraw.Draw(trial).multiline_text(origin, shaped, fill=255, **{**options, 'stroke_width':0})
                crowded = bool(np.any(outside & (np.asarray(trial) > 128)))
            spilling |= crowded
    broken = any(splits_word(a, b) for a, b in zip(proof['lines'], proof['lines'][1:]))
    compact_label = (style.get('overlapping_printed_label') and not angle
                     and re.fullmatch(r"[A-Za-z][A-Za-z'-]*(?: [A-Za-z][A-Za-z'-]*){1,3}[.?!]?",text))
    if ('readability_floor' in style and not angle and not compact_label and len(proof['lines']) >= 2):
        from .balloon_paragraph import paragraph
        fitted = paragraph(clean, blocked, bounds, (x,y,w,h), text, options['font'], proof['size'],
                           broken=broken or displaced,
                           prior=None if 'horizontal_scale' in proof else (origin, shaped, options))
        if fitted:
            return fitted
    if 'readability_floor' in style and (compact_label or crowded or broken or ((displaced or spilling) and len(proof['lines']) >= 2)
                                         or (angle and len(proof['lines']) == 1)):
        breaks = [] if broken else [proof['lines']]
        if displaced or spilling or broken:
            # A layout chosen in another panel may be too wide for this balloon.
            widths = [round(1.25*(right-left)), right-left]
            if crowded:
                # Try fewer lines while retaining the full reading height.
                widths.extend(round(f*(right-left)) for f in (1.45, 1.75))
            if broken or crowded:
                # The initial search reserves a rectangle around outlined glyphs.
                # On verified paper the actual ink can fit between curved borders.
                longest = max((options['font'].getlength(word) for word in text.split()), default=0)
                widths.insert(0, max(right-left, math.ceil(longest)))
            for width in dict.fromkeys(widths):
                lines = wrap(text, options['font'], width)
                if lines and lines not in breaks and not any(
                        splits_word(a, b) for a,b in zip(lines,lines[1:])):
                    breaks.append(lines)
        if crowded:
            # The top and bottom of an oval often have room for one
            # fewer word than the middle. Test both shoulders of the rim.
            for lines in list(breaks):
                if len(lines) < 3:
                    continue
                first = re.fullmatch(r"(.+? +)([^ ]+ +)", lines[0])
                if first and any(c.isalnum() for c in first[1]):
                    shorter = [first[1], first[2]+lines[1], *lines[2:]]
                    if shorter not in breaks:
                        breaks.append(shorter)
                last = re.fullmatch(r"([^ ]+ +)(.+)", lines[-1])
                if last and any(c.isalnum() for c in last[2]):
                    shorter = [*lines[:-2], lines[-2]+last[1], last[2]]
                    if shorter not in breaks:
                        breaks.append(shorter)
        if compact_label:
            words = text.split()
            stacked = [w+' ' for w in words[:-1]] + words[-1:]
            if stacked not in breaks:
                breaks.append(stacked)
        candidates = [(lines,None) for lines in breaks]
        if broken and not angle:
            candidates.extend(syllable_lines(text,options['font']))
        best = None
        surface = source_paper(clean, blocked, bounds, proof['size'], dark)
        for lines, hyphen_after in (candidates if surface else ()):
            candidate = '\n'.join(line.rstrip()+('-' if i==hyphen_after else '') for i,line in enumerate(lines))
            anchored = on_source_paper(clean, blocked, bounds, candidate, options, proof['size'], angle,
                                       compact_label=bool(compact_label), crowded=crowded,
                                       surface=surface, improve=best[0][2] if best else 0.)
            if anchored and (best is None or anchored[2] > best[0][2]):
                best = anchored, candidate, lines, hyphen_after
                if not crowded or anchored[2] == 1:
                    break
        if best:
            (tile, position, scale), candidate, lines, hyphen_after = best
            layer = Image.new('RGBA', (full_w, full_h))
            layer.paste(tile, position)
            if angle:
                proof.update(source_rotation=angle, origin=None)
            if hyphen_after is not None:
                proof['discretionary_hyphen_after_line'] = hyphen_after
            proof.update(draw_text=candidate, lines=lines, horizontal_scale=scale,
                         placement_policy='source_balloon_paper', ink_bounds=layer.getchannel('A').getbbox())
            return layer, proof
    draw_width = w
    if proof.get('horizontal_scale', 1.) != 1.:
        box = ImageDraw.Draw(Image.new('L',(1,1))).multiline_textbbox((0,0),shaped,**options)
        draw_width = math.ceil(box[2])-math.floor(box[0])
    if broken and not angle and 'readability_floor' in style and len(text) <= 100:
        # Dense forms may have a strip beside the source outside the balloon paper.
        # Keep the font height and protect the full outlined glyph rectangle.
        center = ((left+right)/2,(top+bottom)/2)
        distance = math.hypot(x+w/2-center[0],y+h/2-center[1])
        max_distance = distance + proof['size']/2
        break_count = sum(splits_word(a,b) for a,b in zip(proof['lines'],proof['lines'][1:]))
        for scale in (.82,.70):
            try:
                pos, dims, offset, words, opts, layout = fit(
                    text,font_data,frame,blocked[roi],style,clean[roi],width_scale=scale)
            except NoLetteringRoom:
                continue
            bx,by = pos[0]+sx,pos[1]+sy
            bw,bh = dims
            count = sum(splits_word(a,b) for a,b in zip(layout['lines'],layout['lines'][1:]))
            if count >= break_count or math.hypot(bx+bw/2-center[0],by+bh/2-center[1]) > max_distance:
                continue
            xy = x,y = bx,by
            w,h = dims
            origin,shaped,options,proof = offset,words,opts,layout
            box = ImageDraw.Draw(Image.new('L',(1,1))).multiline_textbbox((0,0),shaped,**options)
            draw_width = math.ceil(box[2])-math.floor(box[0])
            proof['horizontal_scale'] = scale
            break_count = count
            if not break_count:
                break
    # If the space is too narrow for a whole word, try syllable breaks
    # inside the already approved rectangle. Never shrink the type height.
    if broken and not angle and 'readability_floor' in style and '\n' not in text:
        probe = ImageDraw.Draw(Image.new('L',(1,1)))
        for lines,indices in narrow_breaks(proof['lines'],options['font']):
            candidate = '\n'.join(line.rstrip()+('-' if i in indices else '') for i,line in enumerate(lines))
            l,t,r,b = probe.multiline_textbbox((0,0),candidate,**options)
            width,height = math.ceil(r)-math.floor(l),math.ceil(b)-math.floor(t)
            if height > h or width*.70 > w:
                continue
            shaped = candidate
            draw_width = max(w,width)
            origin = ((draw_width-width)//2-math.floor(l),(h-height)//2-math.floor(t))
            proof.update(lines=lines,horizontal_scale=w/draw_width)
            if len(indices) == 1:
                proof['discretionary_hyphen_after_line'] = indices[0]
            else:
                proof['discretionary_hyphen_after_lines'] = indices
            break
    surface = clean[y:y+h,x:x+w]
    light = np.median(surface) >= 128
    ink,outline = ('black','white') if light else ('white','black')
    tile = Image.new('RGBA',(draw_width,h))
    draw = ImageDraw.Draw(tile)
    if 'readability_floor' in style and len(proof['lines']) >= 3:
        # An outline separates a short word from line art. A paragraph over
        # detailed artwork needs contrast in the spaces between words as well.
        low,high = np.percentile(surface,(10,90))
        if high - low > 100:
            # On a mostly white balloon, a short caption can spill onto
            # smooth painted art. Its white glyph stroke already supplies
            # contrast there, without painting a rectangle across the rim.
            white = surface.min(axis=2) >= 245
            outline_suffices = False
            if light and len(text) <= 64 and white.mean() >= 2/3:
                gray = cv2.cvtColor(surface, cv2.COLOR_RGB2GRAY)
                outside = ~white
                detail = np.abs(cv2.Laplacian(gray, cv2.CV_16S))
                outline_suffices = (outside.any() and np.mean(gray[outside] < 75) < .05
                                    and np.mean(detail[outside] > 30) < .18)
            if not outline_suffices:
                backing = (255,255,255,225) if light else (0,0,0,225)
                draw.rounded_rectangle((0,0,draw_width-1,h-1),radius=options['stroke_width']*2,fill=backing)
                proof['contrast_backing'] = True
    draw.multiline_text(origin,shaped,fill=ink,stroke_fill=outline,**options)
    if ('readability_floor' in style and len(proof['lines']) >= 5 and len(text) >= 90
            and light and low > 150 and np.mean(surface.max(axis=2) < 128) > .015):
        # Sparse line art on paper can cross a paragraph without changing
        # the tenth percentile. Soften only ink close to the actual glyphs.
        radius = max(1, proof['size'] // 6)
        alpha = np.asarray(tile.getchannel('A'))
        halo = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2))
        paper = Image.new('RGBA', tile.size, 'white')
        paper.putalpha(Image.fromarray(halo // 2))
        tile = Image.alpha_composite(paper, tile)
        proof['paragraph_halo'] = radius
    if draw_width != w:
        tile = tile.resize((w,h), Image.Resampling.LANCZOS)
    if 'readability_floor' in style and not proof.get('contrast_backing'):
        # Judge the rasterized strokes against the actual repair. A bright
        # border can make the rectangle's median disagree with every glyph.
        from .aggressive import contrast_on_plate
        color = 0 if light else 255
        ink_style = {'fill':[color]*3, 'outline_fill':[255-color]*3}
        tile, review = contrast_on_plate(tile, {'resolved_style':ink_style}, surface)
        if 'ink_contrast' in review:
            proof.update(review)
    layer = Image.new('RGBA',(clean.shape[1],clean.shape[0]))
    layer.paste(tile,xy)
    if crowded and not dark and not broken and not compact_label and len(proof['lines']) >= 2:
        from .balloon_paragraph import overflow
        retry = overflow(clean, blocked, bounds, layer, text, options['font'], proof['size'], breaks)
        if retry:
            return retry
    proof.update(draw_text=shaped, ink_bounds=layer.getchannel('A').getbbox())
    return layer, proof


def paint(clean, erase, bounds, blocked, text, font_data, style, *, angle=None):
    layer, proof = letters(clean, bounds, blocked, text, font_data, style, angle=angle)
    if angle:
        from . import orientation
        layer,proof = orientation.within(layer,proof,angle,~blocked)
    patch = Image.fromarray(clean).convert('RGBA')
    mask = erase | (np.asarray(layer.getchannel('A')) != 0)
    patch.putalpha(Image.fromarray(mask))
    return patch,layer,proof
