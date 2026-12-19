"""Discover missing page lettering before frontier translation and rendering."""
from . import frontier
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw


def propose(image, polygons, model, timeout, *, repeated=(), language="Japanese", unread=()):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with Image.open(image) as source:
            marked = source.convert('RGB')
        draw = ImageDraw.Draw(marked)
        for box in polygons:
            polygon = [tuple(p) for p in box]
            draw.line(polygon + polygon[:1], fill='#00ccff', width=2)
        outline = root/'coverage.png'
        marked.save(outline)
        fields = {'source': {'type':'string'}, 'english': {'type':'string'},
                  'box': {'type':'array', 'items':{'type':'integer'}, 'minItems':4, 'maxItems':4},
                  'landmark': {'type':'string'}}
        item = dict(type='object', properties=fields, required=list(fields), additionalProperties=False)
        schema = dict(type='object', properties={'regions':dict(type='array', items=item)}, required=['regions'],
                      additionalProperties=False)
        prompt = (f'Scan the entire {language} comic in image 1 for missed dialogue, handwritten asides, '
                  'signs and sound effects. Image 2 is the identical page with cyan outlines around EVERY '
                  f'existing reading. Return ONLY visible {language} lettering outside the existing polygons. '
                  'Inspect small handwritten notes beside faces and between balloons, even next to outlined effects. '
                  'Never split one sound into multiple beats merely because an outline covers part of a word. '
                  'For partially detected phrases report only separate uncovered characters if independently meaningful. '
                  'Exclude furigana repeating a detected word, pure punctuation, Latin lettering, motion lines, '
                  f'and drawings. Empty regions is a valid result. Give exact {language} transcription, concise '
                  'English lettering, landmark and tight [left,top,right,bottom] box in normalized 0..1000 '
                  'page coordinates. When the same glyph repeats as separate beats across artwork, give '
                  'each visible occurrence its own tight box. Keep the gaps between beats outside the boxes. '
                  'Scan every panel in reading order and double-check the bounds. No tools.')
        if repeated:
            prompt += (' Follow the visible trail of these repeated characters: '+', '.join(sorted(repeated))+
                       '. Inspect gaps between consecutive outlines, especially where a character crosses '
                       'clothing or changes direction. Return only an additional visible occurrence.')
        images = [image, outline]
        if unread:
            from .luna import crop_sheet
            ids = {row['id']: row['box'] for row in unread}
            sheet = root/'unread.png'
            with Image.open(image) as original:
                crop_sheet(original.convert('RGB'),unread).save(sheet)
            images.append(sheet)
            props = {'id':{'type':'integer','enum':list(ids)},'source':{'type':'string'}}
            schema['properties']['reread'] = {'type':'array','items':{'type':'object','properties':props,
                'required':list(props),'additionalProperties':False}}
            schema['required'].append('reread')
            scripts = 'Hangul or Hanja' if language == 'Korean' else language
            gaps = {row['id'] for row in unread if row.get('gap')}
            targets = 'possible lettering without an OCR reading' if gaps else 'exact detector boxes that had no OCR reading'
            prompt += (f' The last image magnifies {targets}. '
                       f'For reread, return the ID and exact visible {scripts} characters only when '
                       'the crop clearly contains lettering. Ignore the margin around each crop. '
                       'Omit drawings, motion lines, illegible marks, and text belonging to another box. '
                       'Keep these targets out of the regions list.')
            if gaps:
                prompt += (' A close-up may show a small handwritten note, or just artwork. Read a '
                           'complete note across rows, ignoring pointers. Never infer text from symbols. '
                           'If a crop shows only part of a larger sound or phrase, omit it from reread '
                           'and use regions for the complete missed lettering on the page.')
            if any(row.get('outline') for row in unread):
                prompt += (' A crop of outlined display lettering may include one character outlined in cyan '
                           'on the page. Read the entire continuous sound in that crop, including small kana. '
                           'Omit it if the shapes are unrelated or not legible as one sound.')
        result = frontier.infer(root, model, prompt, images, schema, timeout)
    regions = result['regions']
    if not unread or not isinstance(regions,list):
        return regions
    responses = result.get('reread',[])
    if not isinstance(responses,list):
        return regions
    counts = Counter(r['id'] for r in responses if isinstance(r,dict) and type(r.get('id')) is int)
    verified = []
    for row in responses:
        if not isinstance(row,dict) or type(row.get('id')) is not int:
            continue
        identity = row['id']
        if identity in ids and counts[identity]==1 and isinstance(row.get('source'),str):
            x,y,r,b = ids[identity]
            coords = [round(v*1000/marked.size[i%2]) for i,v in enumerate((x,y,r+1,b+1))]
            if identity in gaps:
                verified.append(dict(box=coords, source=row['source'], mask_crop=True))
            else:
                verified.append(dict(box=coords,source=row['source'],empty_id=identity))
    return [*verified,*regions]


def _overlapping_label(blank, original):
    """Two rejected/uncertain crops can cut across the same multi-line label."""
    l,t,r,b = blank.bbox
    neighbors = []
    for other in original:
        x,y,u,v = other.bbox
        if other is not blank and min(u,r)>=max(l,x) and min(v,b)>=max(t,y):
            neighbors.append(other)
    if len(neighbors)!=1:
        return None
    other = neighbors[0]
    if (other.reason!='neighbor_overlap' or not 0<len(other.selected_text.strip())<=4
            or other.paddle_confidence>=.85):
        return None
    x,y,u,v = other.bbox
    dx, dy = min(r,u)-max(l,x)+1, min(b,v)-max(t,y)+1
    w, h, ow, oh = r-l+1, b-t+1, u-x+1, v-y+1
    if dx*dy < .45*max(w*h,ow*oh):
        # Stylized lettering can be cut into overlapping ends of the same
        # line. Require matching axes and a shared strip, not a corner.
        def aligned(width, height, other_width, other_height, across, along):
            return (max(width,other_width) < min(height,other_height)
                    and across >= .65*min(width,other_width)
                    and along >= .2*min(height,other_height))
        if not (aligned(w,h,ow,oh,dx,dy) or aligned(h,w,oh,ow,dy,dx)):
            return None
    bounds = min(x,l),min(y,t),max(u,r),max(v,b)
    l,t,r,b = bounds
    if any(box is not blank and box is not other and min(box.bbox[2],r)>=max(l,box.bbox[0])
           and min(box.bbox[3],b)>=max(t,box.bbox[1]) for box in original):
        return None
    return other,bounds


def uncovered_notes(probability, boxes):
    """Locate compact groups of strokes outside OCR. These are questions, not new detections."""
    import cv2
    import numpy as np

    h, w = probability.shape
    # Work at the mask network's resolution even for very large scans.
    scale = min(1., 1024 / max(w, h))
    if scale < 1:
        probability = cv2.resize(probability, (max(1, round(w*scale)), max(1, round(h*scale))))
    ink = np.uint8(probability >= 112)
    nearby = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(nearby)
    if count > 1024:
        return []
    result = []
    for index, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if min(width, height) < 21 or max(width, height) > 146:
            continue
        area = np.s_[y:y+height, x:x+width]
        strokes = np.uint8((labels[area] == index) & (ink[area] != 0))
        l, t, a, b = cv2.boundingRect(strokes)
        area_ink = strokes.sum()
        if min(a,b) < 12 or not .2 <= a/b <= 5 or area_ink < .13*a*b:
            continue
        # A single dot, cursor or speed line is a poor reason to ask for a reading.
        cores = np.uint8((probability[area] >= 215) & (strokes != 0))
        if cores.sum() < .42 * area_ink:
            continue
        pieces = cv2.connectedComponentsWithStats(cores)[2][1:, cv2.CC_STAT_AREA]
        if np.count_nonzero(pieces >= 12) < 3:
            continue
        left, top = int((x+l)/scale), int((y+t)/scale)
        right, bottom = min(w-1, round((x+l+a)/scale)-1), min(h-1, round((y+t+b)/scale)-1)
        # Do not consume a small label, even one nested inside a larger shape.
        # A pointer beside a handwritten note can have its own punctuation box.
        for box in boxes:
            x1, y1, x2, y2 = box.bbox
            overlap = max(0, min(x2,right)-max(x1,left)+1)*max(0, min(y2,bottom)-max(y1,top)+1)
            if overlap and (any(c.isalnum() for c in box.selected_text)
                            or overlap > .15*(right-left+1)*(bottom-top+1)):
                break
        else:
            result.append((left, top, right, bottom))
            if len(result) == 6:
                break
    return result


def extend(engine, image, size, model, timeout, *, repeated=(), language="Japanese", mask_for_reading=None):
    """Rebuild one coherent batch so grouping sees the old and new lettering together."""
    import re
    import unicodedata
    from ..ocr.chapter_language import HAN, HANGUL, KANA
    from ..ocr.automatic_units import propose_page_from_boxes
    from ..ocr.types import OCREngine, Text_Box

    original = engine.raw_detections[0]
    unread = {box.box_id:box for box in original if not box.selected_text.strip()}
    polygons = [box.paddle_poly.tolist() for box in original if box.box_id not in unread]
    options = {"language": language} if language != "Japanese" else {}
    if repeated:
        options["repeated"] = repeated
    shared_labels = {}
    crops = []
    if unread and not repeated:
        for identity,box in unread.items():
            l,t,r,b = box.bbox
            if (type(identity) is int and 0<=l<r<size[0] and 0<=t<b<size[1]
                    and min(r-l,b-t)>=7 and (r-l)*(b-t)<=size[0]*size[1]//12):
                shared = _overlapping_label(box, original)
                bounds = box.bbox
                if shared:
                    other,bounds = shared
                    shared_labels[identity] = (other,bounds)
                crops.append(dict(id=identity,box=bounds,magnify=True))
    if language == 'Japanese' and not repeated:
        for box in original:
            bounds = box.ocr_metadata.get('outlined_candidate')
            if bounds and type(box.box_id) is int and box.box_id not in unread:
                shared_labels[box.box_id] = (box,bounds)
                crops.append(dict(id=box.box_id,box=bounds,magnify=True,outline=True))
    if mask_for_reading and not repeated and len(crops) < 12:
        import cv2
        try:
            probability = mask_for_reading()
            if getattr(probability, 'shape', None) == size[::-1]:
                start = max((box.box_id for box in original if type(box.box_id) is int), default=-1) + 1
                for offset, box in enumerate(uncovered_notes(probability, original)):
                    crops.append(dict(id=start+offset, box=box, magnify=True, gap=True))
        except (OSError, RuntimeError, ValueError, cv2.error):
            pass  # A missing mask must not disable the normal page scan.
    if crops:
        options['unread'] = crops[:12]
    proposals = propose(image, polygons, model, timeout, **options)
    if not isinstance(proposals, list):
        raise ValueError('invalid frontier discovery response')
    counts = Counter(row['source'] for row in proposals if isinstance(row,dict)
                     and isinstance(row.get('source'),str) and re.fullmatch(r'[ぁ-ゖァ-ヺ]',row['source']))
    trail = set(repeated) | {word for word,count in counts.items() if 4<=count<=16}

    covered = Image.new('1', size)
    draw = ImageDraw.Draw(covered)
    for polygon in polygons:
        draw.polygon(list(map(tuple, polygon)), fill=1)

    added = []
    recovered = set()
    report = dict(model=model, proposed=len(proposals), added_ids=[], skipped=[])
    next_id = max((box.box_id for box in original if isinstance(box.box_id, int)), default=-1) + 1
    scripts = {"Japanese": (KANA, HAN), "Chinese": (HAN,), "Korean": (HANGUL, HAN)}[language]
    for i,row in enumerate(proposals):
        coords = row.get('box') if isinstance(row, dict) else None
        if (not isinstance(coords, list) or len(coords) != 4
                or any(type(v) is not int or not 0 <= v <= 1000 for v in coords)):
            report['skipped'].append([i,'invalid_box'])
            continue
        source = row.get('source')
        if not isinstance(source,str) or len(source)>512 or not any(
                script.search(unicodedata.normalize("NFC", source)) for script in scripts):
            report['skipped'].append([i,'no_japanese_reading' if language == 'Japanese' else 'no_source_reading'])
            continue
        if repeated and source not in repeated:
            report['skipped'].append([i,'outside_repeated_sequence'])
            continue
        x,y,r,b = [round(n*size[j%2]/1000) for j,n in enumerate(coords)]
        if r-x<2 or b-y<2 or (r-x)*(b-y)>size[0]*size[1]//4:
            report['skipped'].append([i,'invalid_extent'])
            continue
        shared = shared_labels.get(row.get('empty_id'))
        outline = shared and row['empty_id'] not in unread
        if shared:
            other,bounds = shared
            if outline and not re.fullmatch('[ぁ-ゖァ-ヺー]{2,8}',source):
                report['skipped'].append([i,'unconfirmed_outlined_run'])
                continue
            expected = [round((v+(j>=2))*1000/size[j%2]) for j,v in enumerate(bounds)]
            if coords!=expected or other.box_id in recovered or row['empty_id'] in recovered:
                report['skipped'].append([i,'unbound_shared_label'])
                continue
        occupied = covered.crop((x,y,r,b))
        free = occupied.histogram()[0] / (occupied.width * occupied.height)
        if free < .75 and not shared:
            # Two angled beats can have intersecting box corners while their
            # centers and most of both glyphs remain separate.
            adjacent = free >= .60 and not covered.getpixel(((x+r)//2,(y+b)//2))
            if adjacent:
                for other in (*original,*added):
                    left,top,right,bottom = other.bbox
                    if (other.box_id in unread or right<x or left>=r or bottom<y or top>=b):
                        continue
                    # A wide sound can span foreground art and clip the
                    # edge of a different, smaller line on the same page.
                    ow, oh = right+1-left, bottom+1-top
                    beside_effect = (other in added and ow >= 3*oh and ow*oh >= 4*(r-x)*(b-y)
                                     and r-x >= 2*(b-y) and len(source) >= 2
                                     and source not in other.selected_text and other.selected_text not in source)
                    repeat = source in trail and other.selected_text == source
                    if (other.reason!='frontier_discovery' or not (repeat or beside_effect)
                            or (x<=(left+right)/2<r and y<=(top+bottom)/2<b)):
                        adjacent = False
                        break
        else:
            adjacent = True
        if not adjacent:
            report['skipped'].append([i,'already_covered'])
            continue
        # An unread detector footprint and a new reading of the same ink must
        # not become two overlapping text units.
        matches = []
        for key,empty in unread.items():
            if key in recovered:
                continue
            left,top,right,bottom = empty.bbox
            overlap = max(0,min(r,right+1)-max(x,left))*max(0,min(b,bottom+1)-max(y,top))
            if overlap >= .65*(r-x)*(b-y) and overlap >= .45*(right+1-left)*(bottom+1-top):
                matches.append(key)
        if shared:
            matches = [row['empty_id']]
        if 'empty_id' in row and matches!=[row['empty_id']]:
            report['skipped'].append([i,'unbound_empty_reading'])
            continue
        if len(matches)>1:
            report['skipped'].append([i,'ambiguous_empty_detections'])
            continue
        if not matches and len(original)-len(recovered)+len(added) >= 512:
            report['skipped'].append([i,'page_capacity'])
            continue
        identity = next_id+len(added)
        polygon = (unread[matches[0]].paddle_poly if 'empty_id' in row and not shared
                   else [(x,y),(r-1,y),(r-1,b-1),(x,b-1)])
        box = Text_Box(identity,0.0,polygon,source,review=1)
        box.reason = 'frontier_discovery'
        box.selected_engine = OCREngine.FRONTIER
        box.ocr_metadata = {'candidates':{'frontier':source},'frontier_discovery':{'model':model,'proposal':row}}
        if outline:
            box.ocr_metadata['outlined_run'] = dict(text=other.text, polygon=other.poly.tolist(),
                                                     confidence=float(other.confidence))
            report.setdefault('recovered_ids',[]).append(other.box_id)
        elif matches:
            prior = unread[matches[0]]
            box.ocr_metadata['empty_detection'] = {'source_id':prior.box_id,'text':prior.paddle_text,
                'polygon':prior.paddle_poly.tolist(),'reason':prior.reason,'confidence':float(prior.paddle_confidence)}
            recovered.add(prior.box_id)
            report.setdefault('recovered_ids',[]).append(prior.box_id)
        if shared:
            other,bounds = shared
            recovered.add(other.box_id)
            box.ocr_metadata['overlapping_detection'] = {'source_id':other.box_id,'text':other.selected_text,
                'polygon':other.paddle_poly.tolist(),'reason':other.reason,'confidence':float(other.paddle_confidence)}
        added.append(box)
        report['added_ids'].append(identity)
        draw.rectangle((x,y,r-1,b-1), fill=1)

    if added:
        counts = Counter(box.selected_text for box in added if re.fullmatch(r'[ぁ-ゖァ-ヺ]', box.selected_text))
        report['repeated_kana'] = [word for word,count in counts.items() if 4<=count<=16]
        combined = [box for box in original if box.box_id not in recovered] + added
        batch = propose_page_from_boxes(combined,str(image),complementary_ownership=True,regroup_companions=True,
                                        source_language=getattr(engine,"source_language","ja"))
        engine.raw_detections = [combined]
        engine.automatic_unit_proposals = [batch]
    return report
