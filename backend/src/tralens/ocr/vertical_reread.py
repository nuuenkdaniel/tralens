"""Reread fused vertical columns on the same paper as a reliable Japanese line."""

import re

import cv2
import numpy as np


def strips(image, anchor, weak):
    """Lay out connected strokes in reading order. Never change the page geometry."""
    x, y, r, b = anchor.bbox
    left, top, right, bottom = weak.bbox
    if not (0 <= left < right <= r < image.shape[1] and 0 <= min(top,y) and max(b,bottom) < image.shape[0]):
        return
    pad = round(.45 * (b-y))
    ox, oy = max(0, left-pad), max(0, min(top,y)-pad)
    gray = image[oy:max(b,bottom)+pad, ox:r+pad].min(2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray >= 215), connectivity=4)
    owner = None
    for l, t, u, v in (anchor.bbox, weak.bbox):
        region = labels[t-oy:v-oy+1, l-ox:u-ox+1]
        votes = np.bincount(region.ravel(), minlength=1)
        votes[0] = 0
        if not votes.max() or votes.max() < .5*region.size or owner is not None and votes.argmax() != owner:
            return
        owner = votes.argmax()
    l, t, w, h, area = stats[owner]
    if (min(l,t) < 2 or l+w >= gray.shape[1]-1 or t+h >= gray.shape[0]-1 or area < .45*w*h):
        return
    paper = np.uint8(labels == owner)
    contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(paper, contours, -1, 1, -1)
    ink = paper & (gray < 150)
    l, t, w, h = cv2.boundingRect(ink)
    rows = len(anchor.text)
    columns = round(w*rows/max(1,h))
    if not (2 <= columns <= 4 and .65*(b-y) < h < 1.2*(b-y) and 10 <= h/rows <= 64):
        return
    # Estimate the pitch from the intact column. Assign entire pen strokes
    # by centroid, so a dakuten or a hooked stroke can straddle the grid.
    count, labels, _, centers = cv2.connectedComponentsWithStats(ink[t:t+h,l:l+w])
    if count > 200:
        return
    cells = np.int32(centers*[columns/w, rows/h])
    cells[0] = (-1,-1)
    edge = round(max(h/rows, w/columns)) + 6
    tiles = []
    for column in reversed(range(columns)):
        for row in range(rows):
            mask = np.uint8(np.all(cells == [column,row], axis=1)[labels])
            a, c, width, height = cv2.boundingRect(mask)
            if max(width,height) > edge:
                return
            dx, dy = (edge-width)//2, (edge-height)//2
            tile = np.full((edge,edge), 255, np.uint8)
            tile[dy:dy+height,dx:dx+width] -= 255*mask[c:c+height,a:a+width]
            tiles.append(tile)
    whole = cv2.cvtColor(cv2.hconcat(tiles), cv2.COLOR_GRAY2BGR)
    return whole, cv2.copyMakeBorder(whole[:,rows*edge:], 3,3,3,3, cv2.BORDER_CONSTANT, value=(255,)*3)


def recover(image, boxes, recognize):
    if recognize is None:
        return
    trials = 0
    for weak in boxes:
        x,y,r,b = weak.bbox
        if (trials >= 6 or weak.confidence >= .6 or not re.fullmatch('[0-9]{1,2}', weak.text)
                or not 12 <= r-x <= 180 or not 20 <= b-y <= 256
                or 'short_column_anchor' in weak.ocr_metadata or 'corroborated_short_reading' in weak.ocr_metadata):
            continue
        anchors = []
        for box in boxes:
            l,t,u,v = box.bbox
            if (box.confidence >= .9 and re.fullmatch('[ぁ-ゖァ-ヺー一-鿿]{2,5}', box.text)
                    and v-t >= 1.5*(u-l) and 6 <= u-l <= 96 and abs(l-r) <= .8*(u-l)
                    and l > x and min(v,b)-max(t,y) >= .68*max(b-y,v-t)):
                anchors.append(box)
        if len(anchors) != 1 or 'corroborated_short_reading' in anchors[0].ocr_metadata:
            continue
        anchor, = anchors
        trials += 1
        views = strips(image, anchor, weak)
        if not views:
            continue
        try:
            full, tail = [(v['rec_text'].strip(), float(v['rec_score'])) for v in recognize(list(views))]
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, OSError):
            continue
        if (full[0] == anchor.text + tail[0] and re.fullmatch('[ぁ-ゖァ-ヺー一-鿿]{2,6}', tail[0])
                and all(.9 <= score <= 1 for _,score in (full,tail))):
            anchor.ocr_metadata['corroborated_short_reading'] = anchor.text
            weak.ocr_metadata.update(short_column_anchor=anchor.box_id, corroborated_short_reading=tail[0])
