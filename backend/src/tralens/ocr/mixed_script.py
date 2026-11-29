"""Local crop rereads for horizontal Chinese captions and vertical Korean mixed script."""
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .chapter_language import HAN, HANGUL
from .paddle_profiles import PROFILES
from .types import OCREngine, Text_Box


def reread_lettering(image, boxes, language, settings):
    @lru_cache(maxsize=2)
    def reader(name):
        from paddleocr import TextRecognition
        directory = settings.get("text_recognition_model_dir")
        if directory and name != settings["text_recognition_model_name"]:
            directory = str(Path(directory).parent / name)
            if not Path(directory).is_dir():
                return None
        return TextRecognition(model_name=name, model_dir=directory, device=settings.get("device"),
                               cpu_threads=settings["cpu_threads"], enable_mkldnn=False)

    if language == "zh":
        from .printed_page import recover_missing_lines
        recover_missing_lines(image,boxes,reader)
        recover_caption_initials(image, boxes, reader)
        recover_caption_ends(image, boxes, reader)
    elif language == "ko":
        recover_spaced_hanja(image, boxes, reader)
        recover_vertical_hanja(image, boxes, reader)
        recover_isolated_hanja(image, boxes, reader)


def isolated_ink(image, box):
    """Deskew a compact mark and discard rule lines touching the crop boundary."""
    points = np.asarray(box.paddle_poly, dtype=np.float32)
    if points.shape != (4, 2) or not cv2.isContourConvex(points):
        return None
    width, height = (round(float(np.linalg.norm(points[i+1] - points[i]))) for i in (0, 1))
    if not (20 <= min(width, height) <= max(width, height) <= 220 and .45 <= width/height <= 2):
        return None
    dest = np.float32([(0,0), (width-1,0), (width-1,height-1), (0,height-1)])
    chip = cv2.warpPerspective(image, cv2.getPerspectiveTransform(points, dest), (width, height))
    gray = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
    if np.mean(gray >= 225) < .55:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(gray < 160))
    x, y, w, h, area = stats.T
    keep = (x > 0) & (y > 0) & (x+w < width) & (y+h < height) & (area > 3)
    if keep.sum() < 2:
        return None  # A single outlined icon can look identical to an ideograph.
    ink = np.uint8(keep[labels]) * 255
    x, y, w, h = cv2.boundingRect(ink)
    if stats[keep, cv2.CC_STAT_HEIGHT].max() < .28*h:
        return None  # Parallel rules alone also resemble a three-stroke numeral.
    if not .45 <= w/h <= 1.8 or not .065 <= ink.sum()/(255*w*h) <= .50:
        return None
    glyph = 255 - ink[y:y+h, x:x+w]
    glyph = cv2.copyMakeBorder(glyph, 6,6,6,6, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(glyph, cv2.COLOR_GRAY2BGR)


def recover_isolated_hanja(image, boxes, reader):
    """Retry a missing Korean label as a single Hanja cell at two aspect ratios."""
    candidates = []
    attempts = 0
    for index, box in enumerate(boxes):
        if attempts >= 8:
            break
        if box.text and (box.confidence >= .50 or not re.fullmatch(r'[0-9]', box.text)):
            continue
        glyph = isolated_ink(image, box)
        if glyph is None:
            continue
        han = reader(PROFILES['v6_medium'][1])
        if han is None:
            return
        attempts += 1
        views = [cv2.resize(glyph, (width, 64)) for width in (46, 64)]
        views.append(cv2.copyMakeBorder(views[-1], 6,6,6,6, cv2.BORDER_CONSTANT, value=(255,)*3))
        readings = list(han.predict(views))
        if len(readings) != len(views):
            continue
        text = readings[0]['rec_text']
        confidence = min(float(r['rec_score']) for r in readings)
        if (HAN.fullmatch(text) and confidence >= .93 and max(float(r['rec_score']) for r in readings) >= .99
                and all(r['rec_text'] == text for r in readings)):
            candidates.append((index, text, confidence))
    # A printed digit can also look like a radical. Override a weak numeric
    # reading only when an independently recovered empty label agrees.
    corroborated = {text for index, text, _ in candidates if not boxes[index].text}
    for index, text, confidence in candidates:
        old = boxes[index]
        if old.text and text not in corroborated:
            continue
        recovered = Text_Box(old.box_id, confidence, old.paddle_poly, text)
        recovered.ocr_metadata.update({k:v for k,v in old.ocr_metadata.items() if k != 'candidates'})
        recovered.ocr_metadata['isolated_hanja'] = dict(previous_text=old.text, previous_confidence=old.confidence,
                                                      model=PROFILES['v6_medium'][1])
        boxes[index] = recovered


def recover_caption_initials(image, boxes, reader):
    """Confirm a weak enlarged initial both alone and in the printed caption."""
    attempts = 0
    for index, box in enumerate(boxes):
        x,y,r,b = box.bbox
        height = b-y
        if (attempts >= 6 or box.confidence >= .75 or not 12 <= height <= 250
                or not .65*height <= r-x <= 1.5*height):
            continue
        neighbors = [n for n in boxes if n.confidence >= .85 and len(HAN.findall(n.text)) >= 2
                     and x < n.bbox[0] and -.45*height <= n.bbox[0]-r <= .20*height
                     and n.bbox[2]-n.bbox[0] >= 1.5*height
                     and y <= (n.bbox[1]+n.bbox[3])/2 <= b]
        if len(neighbors) != 1:
            continue
        neighbor = neighbors[0]
        attempts += 1
        _,top,right,bottom = neighbor.bbox
        # A detector rectangle around a drop cap can extend into the artwork below the line.
        top = max(0, min(y, top))
        x = max(0, x)
        base = min(b + 1, bottom + max(2, height // 6))
        if x >= r or top >= base:
            continue
        cap = image[top:base, x:r]
        pad = max(2, round(height * .08))
        framed = cv2.copyMakeBorder(cap, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,255,255))
        initial, framed_initial, line = reader(PROFILES["v6_medium"][1]).predict([cap, framed, image[top:base, x:right+1]])
        initial = max((initial, framed_initial), key=lambda res: res['rec_score'] if HAN.fullmatch(res['rec_text']) else 0)
        glyph = initial['rec_text']
        confidence = min(float(initial['rec_score']), float(line['rec_score']))
        if HAN.fullmatch(glyph) and confidence >= .90 and line['rec_text'].startswith(glyph + neighbor.text[:2]):
            confirmed = Text_Box(box.box_id, confidence, box.paddle_poly, glyph)
            confirmed.ocr_metadata.update(deepcopy(box.ocr_metadata))
            confirmed.ocr_metadata["candidates"][OCREngine.PADDLE.value] = glyph
            confirmed.ocr_metadata['caption_reread'] = dict(previous_text=box.text, previous_confidence=box.confidence,
                crop=glyph, caption=line['rec_text'], neighbor=neighbor.box_id)
            boxes[index] = confirmed

def recover_caption_ends(image, boxes, reader):
    """A printed caption can end with a larger character outside Paddle's polygon."""
    attempts = 0
    for line in tuple(boxes):
        x, y, r, b = line.bbox
        h = b - y
        if (not 12 <= h <= 160 or r-x < 2*h or line.confidence < .85
                or not re.fullmatch(r"[一-鿿]{3,}", line.text) or attempts >= 12 or len(boxes) >= 512):
            continue
        left, top = max(0, r-2), max(0, y-h//3)
        strip = image[top:b+h//2, left:r+round(1.5*h)]
        if not strip.size:
            continue
        mask = (strip.max(axis=2) < 162).astype(np.uint8)
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        for dx, dy, width, height, area in stats:
            if not (dx <= .30*h and .55*h <= width <= 1.45*h and .65*h <= height <= 1.5*h
                    and area >= .12*width*height):
                continue
            l, t = int(left+dx), int(top+dy)
            rr, bb = l+int(width), t+int(height)
            if abs((t+bb)-(y+b)) > h or any(other is not line and other.bbox[0] < rr and
                    other.bbox[2] > l and other.bbox[1] < bb and other.bbox[3] > t for other in boxes):
                continue
            attempts += 1
            pad = max(2, h//12)
            glyph = image[max(0,t-pad):bb+pad, max(0,l-pad):rr+pad]
            full = image[max(0,min(t,y)-pad):max(bb,b)+pad, max(0,x):rr+pad]
            isolated, context = reader(PROFILES["v6_medium"][1]).predict([glyph, full])
            suffix = isolated["rec_text"]
            confidence = min(float(isolated["rec_score"]), float(context["rec_score"]))
            if confidence >= .90 and HAN.fullmatch(suffix) and context["rec_text"].strip() == line.text + suffix:
                box = Text_Box(max(box.box_id for box in boxes)+1, confidence,
                               [(l,t),(rr-1,t),(rr-1,bb-1),(l,bb-1)], suffix)
                box.ocr_metadata["caption_extension"] = dict(neighbor=line.box_id, caption=context["rec_text"])
                boxes.append(box)
            break


def trailing_glyphs(column):
    """Find the last two separated, roughly square ink bands in a vertical column."""
    width = column.shape[1]
    ink = (cv2.cvtColor(column, cv2.COLOR_BGR2GRAY) < 155).sum(axis=1) >= max(1, width*.06)
    bands = []
    for start, end in zip(np.flatnonzero(ink & ~np.r_[False, ink[:-1]]),
                          np.flatnonzero(ink & ~np.r_[ink[1:], False])+1):
        if bands and end - bands[-1][0] < .85*width:
            bands[-1][1] = end
        else:
            bands.append([start,end])
    if len(bands) >= 4 and all(.48*width <= b-a <= 1.4*width for a,b in bands[-2:]):
        return (bands[-3][1]+bands[-2][0])//2, bands[-2:]


def recover_vertical_hanja(image, boxes, reader):
    """Korean OCR can silently omit a Hanja compound alongside correctly read Hangul."""
    attempts = 0
    for index, box in enumerate(boxes):
        x,y,r,b = box.bbox
        if (attempts >= 12 or not 12 <= r-x <= 150 or b-y < 4*(r-x) or x < 0 or y < 0
                or not HANGUL.search(box.text) or box.confidence < .55):
            continue
        column = image[y:b+1, x:r+1]
        if not column.size:
            continue
        tail = trailing_glyphs(column)
        if not tail:
            continue
        han = reader(PROFILES["v6_medium"][1])
        if han is None:
            return
        cut, bands = tail
        attempts += 1
        separate = [cv2.copyMakeBorder(column[a:b], 2,2,3,3, cv2.BORDER_CONSTANT, value=(255,255,255))
                    for a,b in bands]
        pair, first, second = han.predict([np.rot90(column[cut:]).copy(), *separate])
        suffix = pair["rec_text"]
        confidence = min(float(v["rec_score"]) for v in (pair, first, second))
        if (confidence < .80 or len(suffix) != 2 or not all(HAN.fullmatch(c) for c in suffix)
                or suffix != first["rec_text"] + second["rec_text"]):
            continue
        korean = reader(PROFILES["v6_korean"][1])
        pad = max(2, (r-x)//16)
        prefixes = [np.rot90(column[:cut+offset]).copy() for offset in (-pad, 0, pad)]
        accepted = {}
        original = "".join(HANGUL.findall(box.text))
        for result in korean.predict(prefixes):
            prefix = result["rec_text"].strip()
            letters = "".join(HANGUL.findall(prefix))
            # Preserve the original Hangul in order, allowing the tighter reread to recover missing letters.
            sequence = iter(letters)
            if (float(result["rec_score"]) >= .75 and len(original) >= 2 and
                    len(original) <= len(letters) <= len(original)+2 and
                    all(letter in sequence for letter in original) and re.fullmatch(r"[가-힣 ]+", prefix)):
                accepted[prefix] = max(accepted.get(prefix, 0), float(result["rec_score"]))
        if not accepted:
            continue
        prefix = max(accepted, key=lambda text: (len(text.replace(" ", "")), accepted[text]))
        recovered = Text_Box(box.box_id, min(confidence, accepted[prefix]), box.paddle_poly, prefix + " " + suffix)
        recovered.ocr_metadata.update({key:value for key,value in box.ocr_metadata.items() if key != "candidates"})
        recovered.ocr_metadata["mixed_script_reread"] = dict(previous_text=box.text, previous_confidence=box.confidence,
                                                             hangul=prefix, hanja=suffix, cut=int(cut))
        boxes[index] = recovered


def recover_spaced_hanja(image, boxes, reader):
    """Verify widely spaced vertical Hanja as individual glyphs and as one complete line."""
    candidates = []
    for index,box in enumerate(boxes):
        if box.text.strip():
            continue
        x,y,r,b = box.bbox
        width = r-x+1
        if x<0 or y<0 or not 16<=width<=100 or not .65*width<=b-y<=4.2*width:
            continue
        chip = image[y:b+1,x:r+1]
        if not chip.size or np.mean(chip.min(2)>=220)<.60:
            continue
        ink = cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)<160
        active = np.flatnonzero(ink.sum(1)>=2)
        if not len(active):
            continue
        # A header or bullet can share the first detector box with the line.
        band = np.split(active,np.flatnonzero(np.diff(active)>max(3,.20*width))+1)[-1]
        top,bottom = int(band[0]),int(band[-1]+1)
        cols = np.flatnonzero(ink[top:bottom].any(0))
        left,right = int(cols[0]),int(cols[-1]+1)
        if not (.58*width<=right-left and .62*(right-left)<=bottom-top<=1.45*(right-left)):
            continue
        candidates.append((x+left,y+top,x+right,y+bottom,index))
    chains = []
    for l,t,r,b,index in sorted(candidates,key=lambda record:record[1]):
        matches = [chain for chain in chains for x,y,rr,bb,_ in [chain[-1]]
                   if abs((l+r)-(x+rr)) < .55*(r-l) and .7*(bb-y)<=b-t<=1.4*(bb-y)
                   and .55*(bb-y)<=t-bb<=3.5*(bb-y)]
        if len(matches)==1:
            matches[0].append((l,t,r,b,index))
        else:
            chains.append([(l,t,r,b,index)])
    for chain in [c for c in chains if 3<=len(c)<=5][:4]:
        centers=[(t+b)/2 for _,t,_,b,_ in chain]
        advances=np.diff(centers)
        if max(advances)>1.30*min(advances):
            continue
        gaps = [image[b:t,min(x,l):max(r,s)].min(2) for (x,_,r,b,_),(l,t,s,_,_) in zip(chain,chain[1:])]
        if any(np.mean(gap >= 220) < .94 or (gap < 160).mean(axis=1).max() > .22 for gap in gaps):
            continue
        han = reader(PROFILES['v6_medium'][1])
        if han is None:
            return
        tiles=[]
        for l,t,r,b,_ in chain:
            tile=cv2.copyMakeBorder(image[t:b,l:r],3,3,3,3,cv2.BORDER_CONSTANT,value=(255,255,255))
            tiles.append(cv2.resize(tile,(48,48),interpolation=cv2.INTER_CUBIC))
        *single,line = han.predict([*tiles,np.concatenate(tiles,axis=1)])
        text = ''.join(row['rec_text'] for row in single)
        confidence = min(float(row['rec_score']) for row in [*single,line])
        if confidence<.93 or not all(HAN.fullmatch(v['rec_text']) for v in single) or line['rec_text']!=text:
            continue
        ids=[boxes[i].box_id for *_,i in chain]
        for (l,t,r,b,i),row in zip(chain,single):
            old=boxes[i]
            points=[(l-1,t-1),(r,t-1),(r,b),(l-1,b)]
            glyph=Text_Box(old.box_id,confidence,np.clip(points,(0,0),(image.shape[1]-1,image.shape[0]-1)),row['rec_text'])
            glyph.ocr_metadata.update({k:v for k,v in old.ocr_metadata.items() if k!='candidates'})
            glyph.ocr_metadata['spaced_hanja']={'ids':ids,'line':text,'original_polygon':old.paddle_poly.tolist()}
            boxes[i]=glyph
