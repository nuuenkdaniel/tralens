"""Restore whole words in verified flat balloons after source-local lettering."""
from io import BytesIO
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tralens.balloons import LightInteriors, key
from . import natural


def _bounds(layout):
    bounds = layout.get('ink_bounds')
    if not bounds or len(bounds) != 4:
        return None
    x, y = layout.get('crop_origin', (0, 0))
    return tuple(v + offset for v, offset in zip(bounds, (x, y, x, y)))


def _broken_word(row):
    layout = row.get('layout', {})
    lines = layout.get('lines', [])
    target = (row.get('binding') or {}).get('text', '')
    return (row.get('status') == 'automatic_composed' and len(lines) >= 2
            and not (row.get('source_rotation') or row.get('effect_style') or layout.get('source_rotation')
                     or layout.get('quarter_turn_clockwise') or layout.get('printed_rotation')
                     or layout.get('resolved_style', {}).get('rotation'))
            and 3 <= len(target) <= 36 and re.fullmatch(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*[.!?…]*", target)
            and ''.join(lines) == target and _bounds(layout))


def _retained(record, detections):
    decision = record.get('luna_decision', {})
    source = decision.get('source', '')
    if decision.get('category') != 'already_english' or not re.fullmatch(r"[A-Za-z][A-Za-z’' .,!?…-]{0,35}", source):
        return None
    pieces = []
    for ident in record['unit']['order']:
        item = detections[ident]
        value = item.get('selected_text') or item.get('text') or ''
        if not value or item.get('confidence', 0) < (0.95 if re.search('[A-Za-z]', value) else 0.7):
            return None
        pieces.append(value)
    if source not in (''.join(pieces), ' '.join(pieces)):
        return None
    return source


def _fit(room, labels, floor, ceiling, anchor):
    """Fit exact per-row strings inside one blank rectangle in the inset interior."""
    height, width = room.shape
    for size in range(min(ceiling, (floor * 5 + 3) // 4), floor - 1, -1):
        tiles = []
        for value, data in labels:
            face = ImageFont.truetype(BytesIO(data), size)
            left, top, right, bottom = face.getbbox(value)
            if not (0 < right-left <= width and 0 < bottom-top <= height):
                break
            tile = Image.new('L', (right-left, bottom-top))
            ImageDraw.Draw(tile).text((-left, -top), value, font=face, fill=255)
            if not tile.getbbox():
                break
            tiles.append(tile.crop(tile.getbbox()))
        if len(tiles) != len(labels):
            continue
        gap = max(2, size // 6)
        w = max(tile.width for tile in tiles)
        h = sum(tile.height for tile in tiles) + (len(tiles)-1)*gap
        if w > width or h > height:
            continue
        costs = cv2.boxFilter(np.uint8(~room), cv2.CV_32F, (w,h), normalize=False,
                              anchor=(0,0), borderType=cv2.BORDER_CONSTANT)
        yy, xx = np.nonzero(costs[:height-h+1, :width-w+1] < .5)
        if not len(xx):
            continue
        best = np.argmin((xx+w/2-anchor[0])**2 + (yy+h/2-anchor[1])**2)
        y = int(yy[best])
        placements = []
        for tile in tiles:
            x = int(xx[best]) + (w-tile.width)//2
            placements.append((tile, x, y))
            y += tile.height + gap
        return size, placements


def _committed_tile(row, artifacts, indices):
    old = _bounds(row['layout'])
    if not old:
        return None
    left, top, right, bottom = old
    # Require the tile actually committed by this row. Source-local, display
    # and recovery paths use different coordinate systems; a reported bounds
    # rectangle alone cannot establish ownership of another row's pixels.
    index = indices[row['unit_id']]
    layer = artifacts.get(f'recovery-{index:03d}-text.png')
    bounds = (row.get('reconstruction') or {}).get('bounds')
    if not isinstance(layer, Image.Image) or layer.mode != 'RGBA' or not bounds:
        return None
    bx,by,br,bb = bounds
    if layer.size != (br-bx,bb-by):
        return None
    tile_box = layer.getchannel('A').getbbox()
    if not tile_box:
        return None
    if old != tuple(v+d for v,d in zip(tile_box,(bx,by,bx,by))):
        return None
    return old, np.asarray(layer.crop(tile_box))


def _owned_tile(row, rows, artifacts, indices, text):
    # Two tight rectangles may overlap at transparent corners. Require
    # disjoint glyphs and account for every visible pixel before moving either.
    result = _committed_tile(row, artifacts, indices)
    if not result:
        return None
    old, tile = result
    left, top, right, bottom = old
    expected = tile.copy()
    for other in rows:
        if other is row:
            continue
        bounds = _bounds(other.get('layout', {}))
        if not bounds:
            continue
        l, t, r, b = bounds
        x0, y0, x1, y1 = max(l, left), max(t, top), min(r, right), min(b, bottom)
        if x1 <= x0 or y1 <= y0:
            continue
        neighbor = _committed_tile(other, artifacts, indices)
        if not neighbor:
            return None
        part = neighbor[1][y0-t:y1-t, x0-l:x1-l]
        section = expected[y0-top:y1-top, x0-left:x1-left]
        ink = part[:,:,3] != 0
        if section[ink, 3].any():
            return None
        section[ink] = part[ink]
    old_pixels = np.asarray(text.crop(old))
    old_support = tile[:,:,3] != 0
    known = expected[:,:,3] != 0
    if (not np.array_equal(old_pixels[:,:,3], expected[:,:,3])
            or not np.array_equal(old_pixels[known], expected[known])):
        return None
    return old, old_support, tile[tile[:,:,3] >= 128,:3]


def _repair(row, records, rows, geometry, detections, clean, text, erase, layout, resolve_font, style, artifacts, indices):
    members = row['binding']['member_ids']
    interior = geometry.locate(members)
    x,y,w,h = interior.evidence['bounds']
    box = (x,y,x+w,y+h)
    area = np.s_[y:y+h,x:x+w]
    core = interior.core[area]
    # Clip before rasterizing other source regions; the verified envelope can include
    # other speakers, artwork, or previously retained source lettering.
    masks = {}
    for ident, detection in detections.items():
        points = np.asarray(detection['polygon'])
        if (points[:,0].max()<x or points[:,0].min()>=x+w
                or points[:,1].max()<y or points[:,1].min()>=y+h):
            continue
        mask = geometry.masks[key(ident)][area]
        if (mask & interior.envelope[area]).any():
            masks[ident] = mask
    previous = _owned_tile(row, rows, artifacts, indices, text)
    if previous is None:
        return False
    old, old_support, ink = previous
    left,top,right,bottom = old
    if not (x <= left < right <= x+w and y <= top < bottom <= y+h):
        return False
    owned = np.zeros_like(core)
    owned[top-y:bottom-y,left-x:right-x] = old_support
    existing = (np.asarray(text.crop(box).getchannel('A')) != 0) & ~owned
    moved = [(old, old_support)]
    # The previous renderer outlines dark lettering in white. Select the fill
    # from high-contrast ink without allowing that white stroke into its color.
    ink = ink[ink.max(axis=1) < min(interior.background)-120]
    if not len(ink):
        return False
    color = tuple(int(v) for v in np.median(ink, axis=0))
    bg = np.asarray(interior.background)
    paper = np.asarray(clean.crop(box))
    dark = np.abs(paper.astype(np.int16)-bg).max(2)>3
    neighbors = set(masks) - set(members)
    row_value = row['binding']['text']
    # Resolve on temporary rows. The resolver also writes selection metadata.
    def face(value, original):
        temporary = {**original, 'binding':{'text':value}}
        data, coverage = resolve_font(temporary)
        natural.validate_text(value, coverage)
        return data
    primary = (row_value, face(row_value,row))
    floor = max(style.get('readability_floor', 10), row['layout']['size'], 10)
    ceiling = min(96, style.get('max_size', 96))
    if floor > ceiling:
        return False
    own_poly = np.logical_or.reduce([masks[i] for i in members])
    yy, xx = np.nonzero(own_poly)
    protected = np.logical_or.reduce([masks[i] for i in neighbors]) if neighbors else np.zeros_like(core)
    room = core & ~dark & ~existing & ~protected
    found = _fit(room, [primary], floor, ceiling, (xx.mean(),yy.mean()))
    group = [(row, row_value)]
    clear_ink = np.zeros_like(core)
    if not found and neighbors and (existing & core).any():
        # Two translated vertical columns can compete for the same blank paper.
        # Reflow them together only if the complete neighbor and its pixels are owned.
        nearby = [other for other in rows if other is not row and other.get('status') == 'automatic_composed'
                  and set((other.get('binding') or {}).get('member_ids', ())) == neighbors]
        if len(nearby) != 1:
            return False
        other = nearby[0]
        second = _owned_tile(other, rows, artifacts, indices, text)
        if not second or other.get('source_rotation') or other.get('effect_style'):
            return False
        second_box, support, _ = second
        geometry.locate(list(members) + list(neighbors))
        # The original vertical columns must overlap in height and have an
        # unambiguous right-to-left order. Other layouts keep their existing order.
        ys, xs = np.nonzero(protected)
        if (min(xx.max(),xs.max()) >= max(xx.min(),xs.min())
                or min(yy.max(),ys.max())-max(yy.min(),ys.min()) < .5*min(np.ptp(yy),np.ptp(ys))
                or np.ptp(yy) <= np.ptp(xx) or np.ptp(ys) <= np.ptp(xs)):
            return False
        other_value = other['binding']['text']
        group.append((other,other_value))
        labels = [primary,(other_value, face(other_value,other))]
        if xs.mean() > xx.mean():
            labels.reverse()
            group.reverse()
        l,t,r,b = second_box
        overlap = (max(x,l),max(y,t),min(x+w,r),min(y+h,b))
        a,c,d,e = overlap
        if d <= a or e <= c:
            return False
        existing[c-y:e-y,a-x:d-x] &= ~support[c-t:e-t,a-l:d-l]
        cy,cx = np.nonzero(core)
        found = _fit(core & ~dark & ~existing, labels, max(floor,other['layout']['size']),
                     ceiling, (cx.mean(),cy.mean()))
        if not found:
            return False
        moved.append((second_box,support))
    if not found and neighbors:
        # Move verified existing English only when a stand-alone fit is impossible
        # and both rows have a unique, adjacent reading order in the same balloon.
        if (existing & core).any():
            return False
        nearby = [other for other in rows if other.get('original_label_retained')
                  and other['unit_id'] in records
                  and set(records[other['unit_id']]['unit']['member_ids']) == neighbors]
        if len(nearby) != 1:
            return False
        other = nearby[0]
        record = records[other['unit_id']]
        preserved = _retained(record, detections)
        orders = (records[row['unit_id']].get('luna_page_order'), record.get('luna_page_order'))
        if not preserved or any(type(order) is not int for order in orders) or abs(orders[0]-orders[1]) != 1:
            return False
        geometry.locate(list(members) + list(neighbors))
        # Only move neutral ink fully enclosed by each source box on flat paper.
        # A connected mark crossing the source boundary or touching art vetoes it.
        original = geometry.pixels[area]
        source_ink = np.abs(original.astype(np.int16)-bg).max(2)>3
        for ident in neighbors:
            polygon = masks[ident]
            collar = cv2.dilate(np.uint8(polygon), np.ones((5,5),np.uint8)).astype(bool)
            ink_mask = source_ink & polygon
            if (not ink_mask.any() or (source_ink & collar & ~polygon).any()
                    or (ink_mask & ~core).any() or np.ptp(original[ink_mask], axis=1).max()>16):
                return False
            clear_ink |= ink_mask
        if (clear_ink & (existing | erase[area])).any():
            return False
        group.append((other, preserved))
        labels = [primary,(preserved, face(preserved,row))]
        if orders[1] < orders[0]:
            group.reverse()
            labels.reverse()
        yy, xx = np.nonzero(core)
        found = _fit(core & ~(dark & ~clear_ink) & ~existing, labels, floor, ceiling, (xx.mean(),yy.mean()))
    if not found:
        return False
    size, placements = found
    if clear_ink.any():
        clean.paste(tuple(interior.background), box, Image.fromarray(np.uint8(clear_ink)*255))
        erase[area] |= clear_ink
    for (l,t,r,b), support in moved:
        text.paste((0,0,0,0), (l,t,r,b), Image.fromarray(np.uint8(support)*255))
        layout[t:b,l:r][support] = False
    for (item,value), (tile,dx,dy) in zip(group, placements):
        ink_bounds = [x+dx,y+dy,x+dx+tile.width,y+dy+tile.height]
        lettering = Image.new('RGBA', tile.size, color+(255,))
        lettering.putalpha(tile)
        text.alpha_composite(lettering, tuple(ink_bounds[:2]))
        layout[y+dy:ink_bounds[3], x+dx:ink_bounds[2]] |= np.asarray(tile)!=0
        artifact = f'recovery-balloon-{indices[item["unit_id"]]:03d}-text.png'
        artifacts[artifact] = lettering
        new_layout = {'original_text':value, 'lines':[value], 'draw_text':value,
                      'size':size, 'ink_bounds':ink_bounds, 'crop_origin':[0,0],
                      'method':'whole_word_in_closed_balloon', 'text_artifact':artifact,
                      'page_tile_offset':ink_bounds[:2]}
        item['layout'] = new_layout
        if item.get('original_label_retained'):
            item['relettered_original'] = {'text':value, 'source_ids':record['unit']['order']}
    return True


def place(rgb, clean, text, erase, layout, rows, records, raw, resolve_font, style, *, artifacts):
    """Return the number of fragmented translations repaired, updating native layers."""
    indices = {row['unit_id']:i for i,row in enumerate(rows)}
    candidates = [row for row in rows if _broken_word(row)]
    if not candidates:
        return 0
    try:
        geometry = LightInteriors(rgb, raw)
    except ValueError:
        return 0
    records = {record['unit']['unit_id']:record for record in records}
    detections = {d['source_id']:d for d in raw}
    repaired = 0
    for row in candidates[:24]:
        try:
            repaired += bool(_repair(row,records,rows,geometry,detections,clean,text,erase,layout,
                                     resolve_font,style,artifacts,indices))
        except (ValueError, KeyError, OSError):
            continue
    return repaired
