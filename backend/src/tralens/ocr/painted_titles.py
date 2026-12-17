"""Recover the full ink span of a large colored heading clipped by the detector."""
from difflib import SequenceMatcher
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image

from .types import Text_Box


def isolated(crop, paint):
    rgb = np.asarray(crop.convert('RGB')).astype(np.int16)
    ink = (np.abs(rgb-np.array(paint)).max(2) <= 28).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((3,3), np.uint8))
    return Image.fromarray(255-255*ink).convert('RGB')


def _common_swatch(image, bright, minimum_fraction):
    colors = image[bright]
    bins = colors.astype(np.int32)//12
    codes = (bins[:,0]*22+bins[:,1])*22+bins[:,2]
    pixels = colors[codes == np.bincount(codes).argmax()]
    if len(pixels) >= minimum_fraction*bright.size:
        return np.median(pixels, axis=0).astype(np.int16)


def _extent(image, seed):
    height,width = image.shape[:2]
    x,t,r,b = seed
    h = b-t
    x0,x1 = max(0,int(x-2.35*h)),min(width,int(r+2.35*h))
    y0,y1 = max(0,int(t-.32*h)),min(height,int(b+.45*h))
    if (x1-x0)*(y1-y0)>1_500_000 or not (0<=x<r<=width and 0<=t<b<=height):
        return
    sample = image[t:b,x:r]
    hsv = cv2.cvtColor(sample,cv2.COLOR_BGR2HSV)
    bright = (hsv[:,:,1]>=150) & (hsv[:,:,2]>=155)
    if bright.mean()<.09:
        return
    paint = _common_swatch(sample,bright,.06)
    if paint is None:
        return
    roi = image[y0:y1,x0:x1]
    mask = np.uint8(np.abs(roi.astype(np.int16)-paint).max(2)<=15)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    if n>4096:
        return
    keep = {i for i,(left,top,w,ht,area) in enumerate(stats[1:],1)
            if max(12,.08*h)<=ht<1.45*h and .045*h<w<1.8*h and area>max(75,.004*h*h,.16*ht*w)}
    if not 4<=len(keep)<=70:
        return
    active = keep.intersection(np.unique(labels[t-y0:b-y0,x-x0:r-x0]))
    connected = set(active)
    while active:
        a,v,ww,hh,_ = stats[active.pop()]
        for i in keep-connected:
            l,u,w,ht,_ = stats[i]
            if max(l-a-ww,a-l-w)<.18*h and max(u-v-hh,v-u-ht)<.22*h:
                active.add(i)
                connected.add(i)
    if not 4<=len(connected)<=42:
        return
    body = np.uint8(np.isin(labels,list(connected)))
    l,u,w,ht = cv2.boundingRect(body)
    if not (1.8*ht<w<6*ht and .7*h<ht<1.55*h and w>1.14*(r-x) and body.sum()>.1*w*ht):
        return
    area = roi[u:u+ht,l:l+w]
    other = np.abs(area.astype(np.int16)-paint).max(2)>28
    if other.mean()<.25:
        return
    paper = np.median(area[other],axis=0)
    if (np.abs(area.astype(np.int16)-paper).max(2)<16).mean()<.25:
        return
    pad = max(5,round(.04*ht))
    return ((max(0,l+x0-pad),max(0,u+y0-pad),min(width,l+x0+w+pad),min(height,u+y0+ht+pad)),
            paint[::-1].tolist())


def _quoted_cover_title(image, boxes, recognize):
    """Use the printed subtitle to check a colored heading missed by the detector."""
    height, width = image.shape[:2]
    captions = [box for box in boxes if box.confidence >= .9 and
                .08*height < box.bbox[1] < .32*height and
                re.match(r'^[「『“"](?=[^」』”"]*[ぁ-ヺ]{4})', box.text)]
    if len(captions) != 1:
        return
    bottom = captions[0].bbox[1]
    if bottom*width > 1_500_000:
        return
    header = image[:bottom]
    hsv = cv2.cvtColor(header, cv2.COLOR_BGR2HSV)
    bright = (hsv[:,:,1] >= 170) & (hsv[:,:,2] >= 150)
    if bright.mean() < .08:
        return
    paint = _common_swatch(header,bright,.055)
    if paint is None:
        return
    pigment = np.uint8(np.abs(header.astype(np.int16)-paint).max(2) <= 15)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pigment)
    if count > 4096:
        return
    keep = (stats[:,4] >= max(70,.0008*bright.size)) & (stats[:,3] >= .05*bottom)
    keep[0] = False
    if not 4 <= keep.sum() <= 36:
        return
    body = keep[labels]
    x,y,w,h = cv2.boundingRect(np.uint8(body))
    if not (.36*width <= w and .09*height <= h and 1.8*h <= w <= 6*h
            and body.sum() >= .1*w*h):
        return
    # Existing full-size lettering has its own source identity. Smaller
    # subtitle and byline detections can sit in the gaps between large glyphs.
    if any(min(x+w,r)-max(x,l) > .5*(r-l) and min(y+h,b)-max(y,t) > .5*(b-t)
           and b-t > .38*h for l,t,r,b in (box.bbox for box in boxes)):
        return
    pad = max(5, round(.035*h))
    x,t,r,b = max(0,x-pad),max(0,y-pad),min(width,x+w+pad),min(bottom,y+h+pad)
    crop = image[t:b,x:r]
    rgb_paint = paint[::-1].tolist()
    ink = np.asarray(isolated(Image.fromarray(crop[:,:,::-1]), rgb_paint))
    try:
        native,isolated_read = recognize([cv2.resize(view,None,fx=1.,fy=.60) for view in (crop,ink)])
    except (ValueError,RuntimeError,OSError):
        return
    word,other = [unicodedata.normalize('NFKC', v['rec_text']).strip() for v in (native,isolated_read)]
    name = word.rstrip('!?…')
    ink_name = other.rstrip('!?…')
    if (not re.fullmatch(r'[ぁ-ゖァ-ヺー]{4,16}', name) or name not in unicodedata.normalize('NFKC',captions[0].text)
            or native['rec_score'] < .82 or isolated_read['rec_score'] < .67
            or not re.fullmatch(r'[ぁ-ゖァ-ヺー]{3,16}', ink_name)
            or ink_name[:2] != name[:2] or SequenceMatcher(None,name,ink_name).ratio() < .78):
        return
    title = Text_Box(max(box.box_id for box in boxes)+1,float(native['rec_score']),
                     [(x,t),(r-1,t),(r-1,b-1),(x,b-1)],word,review=1)
    title.reason = 'color_ink_title_extent'
    title.ocr_metadata['painted_title'] = {
        'paint':rgb_paint, 'hue':int(cv2.cvtColor(np.uint8([[rgb_paint]]),cv2.COLOR_RGB2HSV)[0,0,0]),
        'confirmed_reading':word, 'aspect_readings':[word,other], 'subtitle_id':captions[0].box_id}
    boxes.append(title)


def recover(image, boxes, recognize):
    if not callable(recognize):
        return
    height = image.shape[0]
    candidates = []
    for box in boxes:
        x,t,r,b = box.bbox
        if (t<.27*height and b-t>=.078*height and .5*(b-t)<r-x<4*(b-t)
                and box.confidence<.86 and re.search('[ぁ-ヺ]',box.text)):
            candidates.append(box)
    if not candidates:
        _quoted_cover_title(image,boxes,recognize)
        return
    if len(candidates)>6:
        return
    extents = [hit for box in candidates if (hit:=_extent(image,box.bbox))]
    if not extents:
        return
    (x,t,r,b),paint = max(extents,key=lambda v:v[0][2]-v[0][0])
    fragments = []
    for box in boxes:
        l,y,rr,bb = box.bbox
        if (bb-y>.38*(b-t) and min(rr,r)-max(l,x)>.55*(rr-l)
                and min(bb,b)-max(y,t)>.65*(bb-y)):
            if box.confidence>=.86 or len(box.text)>8:
                return
            fragments.append(box)
    if not fragments or not any(box in fragments for box in candidates):
        return
    crop = image[t:b,x:r]
    chip = Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
    try:
        ink = np.asarray(isolated(chip,paint))
        native,recolored = recognize([crop,ink])
    except (ValueError,RuntimeError,OSError):
        return
    word = unicodedata.normalize('NFKC',native['rec_text']).strip()
    reading = unicodedata.normalize('NFKC',recolored['rec_text']).strip()
    # The two views must recover a longer kana title with shared syllables.
    # Their transcriptions remain hypotheses for the translation model.
    kana = re.compile('[ぁ-ゖァ-ヺー]')
    if (not 4<=len(word)<=18 or not 3<=len(reading)<=18 or len(kana.findall(word))<3
            or len(set(kana.findall(word)) & set(kana.findall(reading)))<2
            or min(native['rec_score'],recolored['rec_score'])<.45
            or len(word)<=max(len(part.text) for part in fragments)):
        return
    # A tall decorative glyph can resemble a Latin letter at the recognizer's
    # standard line height. Compare color and isolated ink at a wider aspect.
    confirmed = None
    try:
        flat = list(recognize([cv2.resize(view,None,fx=1.,fy=.60) for view in (crop,ink)]))
    except (ValueError,RuntimeError,OSError):
        flat = ()
    if len(flat)==2:
        candidate,other = [unicodedata.normalize('NFKC',v['rec_text']).strip() for v in flat]
        if (re.fullmatch(r'[ぁ-ゖァ-ヺー]{3,16}[!?…]*',candidate)
                and flat[0]['rec_score']>=.72 and candidate in (word,reading,other)
                and (candidate!=other or flat[1]['rec_score']>=.65)
                and len(set(kana.findall(candidate)) & set(kana.findall(word)))>=2):
            confirmed = candidate
    first = fragments[0]
    merged = Text_Box(first.box_id,float(native['rec_score']),[(x,t),(r-1,t),(r-1,b-1),(x,b-1)],confirmed or word,review=1)
    hue = int(cv2.cvtColor(np.uint8([[paint]]),cv2.COLOR_RGB2HSV)[0,0,0])
    merged.ocr_metadata = {**first.ocr_metadata,'painted_title':{'paint':paint,'hue':hue,
        'reads':[word,reading],'fragments':[{'id':v.box_id,'text':v.text,'polygon':v.poly.tolist()} for v in fragments]}}
    if confirmed:
        merged.ocr_metadata['painted_title']['confirmed_reading'] = confirmed
        merged.ocr_metadata['painted_title']['aspect_readings'] = [v['rec_text'] for v in flat]
    merged.reason = 'color_ink_title_extent'
    boxes[:] = [merged if box is first else box for box in boxes if box is first or box not in fragments]
