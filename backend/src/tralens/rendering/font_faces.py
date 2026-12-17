"""Explicit collection faces and whole-target fallback; never system font lookup."""
import math
import struct
import unicodedata

import numpy as np

from . import natural as n


def checksum(data):
    """Sum big-endian sfnt words modulo 2**32, padding the final word with zeros."""
    whole = len(data) // 4
    words = np.frombuffer(data, dtype='>u4', count=whole)
    total = int(words.sum(dtype=np.uint32))
    tail = data[4 * whole:]
    return (total + int.from_bytes(tail.ljust(4, b'\0'), 'big')) & 0xffffffff


def standalone(data, face_index=None):
    """Copy one explicitly indexed TTC face to bounded, checksummed sfnt bytes.

    TTC directory offsets address the collection. Internal table offsets remain
    table-relative. The copied tables retain their original glyphs and shaping;
    only directory offsets and head.checkSumAdjustment change.
    """
    if data[:4]!=b'ttcf':
        n.require(face_index is None,'face_index requires a font collection')
        return data
    try:
        version,count=struct.unpack_from('>II',data,4)
        n.require(version in (0x10000,0x20000) and 1<=count<=32,'font collection header/budget')
        n.require(type(face_index) is int and 0<=face_index<count,'explicit valid collection face_index required')
        header_end=12+4*count+(12 if version==0x20000 else 0)
        n.require(header_end<=len(data),'truncated collection header')
        offset=struct.unpack_from('>I',data,12+4*face_index)[0]
        n.require(header_end<=offset and offset+12<=len(data),'invalid collection face offset')
        signature,tables=struct.unpack_from('>4sH',data,offset)
        n.require(signature in (b'\x00\x01\x00\x00',b'OTTO') and 1<=tables<=128,'collection sfnt header/budget')
        n.require(offset+12+16*tables<=len(data),'truncated face directory')
        entries=[];tags=set();total=12+16*tables
        for i in range(tables):
            tag,_,start,length=struct.unpack_from('>4sIII',data,offset+12+16*i)
            n.require(tag not in tags and start>=header_end and start+length<=len(data),'invalid collection table')
            tags.add(tag);entries.append((tag,start,length));total+=(length+3)&~3
        n.budget_check(total<=32*1024*1024,'extracted font byte budget')
        n.require(b'head' in tags and b'fvar' not in tags,'collection needs a static head table')
        result=bytearray(data[offset:offset+12]);result.extend(b'\0'*(16*tables))
        head=None
        for i,(tag,start,length) in enumerate(sorted(entries)):
            content=bytearray(data[start:start+length]);target=len(result)
            if tag==b'head':
                n.require(length>=54,'invalid collection head')
                content[8:12]=b'\0'*4;head=target
            struct.pack_into('>4sIII',result,12+16*i,tag,checksum(content),target,length)
            result.extend(content);result.extend(b'\0'*((-length)%4))
        struct.pack_into('>I',result,head+8,(0xb1b0afba-checksum(result))&0xffffffff)
        return bytes(result)
    except (struct.error,IndexError) as error:
        raise ValueError('malformed font collection') from error


def handwritten_columns(detections):
    """Look for independently leaning vertical columns in a single utterance."""
    if not 2 <= len(detections) <= 4:
        return False
    widths, angles = [], []
    for detection in detections:
        points = detection['polygon']
        if len(points) != 4:
            return False
        x, y = zip(*points)
        width = max(x) - min(x)
        if width < 17 or max(y) - min(y) < 1.6 * width:
            return False
        top_left, top_right, bottom_right, bottom_left = points
        dx = bottom_right[0] + bottom_left[0] - top_right[0] - top_left[0]
        dy = bottom_right[1] + bottom_left[1] - top_right[1] - top_left[1]
        widths.append(width)
        angles.append(math.degrees(math.atan2(dx, dy)))
    return (5 <= max(map(abs, angles)) <= 16 and max(angles) - min(angles) >= 4.5
            and max(widths) <= 2 * min(widths))


class MissingGlyphs(ValueError):
    pass


class ApprovedFaces:
    """Use the requested face unless it lacks glyphs; fallback order is explicit."""
    def __init__(self, manifest, requested_id):
        self.fonts=n.load_fonts(manifest)
        n.require(requested_id in self.fonts and not isinstance(self.fonts[requested_id],n.ResourceLimit),
            'unavailable explicit automatic font')
        fallbacks=manifest.get('fallbacks',{})
        n.require(type(fallbacks) is dict and len(fallbacks)<=16,'explicit font fallback map required')
        for key,values in fallbacks.items():
            n.require(key in self.fonts and type(values) is list and len(values)<=15
                and all(type(v) is str and v in self.fonts and v!=key for v in values)
                and len(set(values))==len(values),'invalid explicit font fallback list')
        self.requested=requested_id;self.ids=[requested_id,*fallbacks.get(requested_id,[])]
        self.primary=self.fonts[requested_id];self.cache={}
        self.role_faces = {role:[face['id'] for face in manifest['fonts']
                                 if face['role']==role and face['weight']==weight]
                           for role,weight in (('thought','regular'),('shout','bold'),('handwriting','regular'))}

    def resolve(self,row):
        text=row['binding']['text']
        role = row.get('lettering_role')
        preferred = self.role_faces.get(role,[])
        key = role,text
        if key not in self.cache:
            for identity in preferred+self.ids:
                font=self.fonts[identity]
                if isinstance(font,n.ResourceLimit):continue
                if all(ord(c) in font[1] for c in text if c!='\n'):
                    n.validate_text(text,font[1])
                    self.cache[key]=identity;break
            if key not in self.cache:
                raise MissingGlyphs('missing glyph coverage in requested and explicit fallback faces')
        identity=self.cache[key];font=self.fonts[identity]
        row['font_selection']={'requested_id':self.requested,'selected_id':identity,
            'reason':'requested_complete_coverage' if identity==self.requested else role+'_face' if identity in preferred else 'explicit_fallback_complete_coverage',
            'font_sha256':n.digest(font[0]),'exact_target_preserved':True}
        return font

    def resolve_display(self, row):
        """Keep the transcript exact while adapting unsupported forms for printing."""
        text = row['binding']['text']
        # Fullwidth Latin letters may have glyphs in a CJK fallback but fail
        # horizontal layout validation. Fold only ASCII-width variants.
        widths = {c: chr(ord(c) - 0xFEE0) for c in text if '！' <= c <= '～'}
        if widths:
            label = ''.join(widths.get(c, c) for c in text)
            printable = {**row, 'binding': {**row['binding'], 'text': label}}
            font = self._resolve_printable(printable)
            selection = printable['font_selection']
            row['font_selection'] = {
                **selection, 'reason': 'width_normalization', 'exact_target_preserved': False,
                'display_text': selection.get('display_text', label),
                'substitutions': {**widths, **selection.get('substitutions', {})},
            }
            return font
        return self._resolve_printable(row)

    def _resolve_printable(self, row):
        try:
            return self.resolve(row)
        except MissingGlyphs:
            text = row['binding']['text']
            if not any(c.isalnum() for c in text):
                raise
            best = None
            for identity in self.role_faces.get(row.get('lettering_role'), []) + self.ids:
                font = self.fonts[identity]
                if isinstance(font, n.ResourceLimit):
                    continue
                unsupported = {c for c in text if c != '\n' and ord(c) not in font[1]}
                if not unsupported or any(not unicodedata.category(c).startswith('S') for c in unsupported):
                    continue
                substitutions = {}
                for c in unsupported:
                    name = unicodedata.name(c, '')
                    fallback = '*' if any(s in name for s in ('STAR', 'ASTERISK', 'FLORET')) else '?'
                    substitutions[c] = fallback
                label = ''.join(substitutions.get(c, c) for c in text)
                if not all(c == '\n' or ord(c) in font[1] for c in label):
                    continue
                score = sum(c in unsupported for c in text)
                if best is None or score < best[0]:
                    best = score, identity, label, substitutions
            if best is None:
                raise
            _, identity, label, substitutions = best
            font = self.fonts[identity]
            n.validate_text(label, font[1])
            row['font_selection'] = dict(requested_id=self.requested, selected_id=identity,
                reason='symbol_substitution', font_sha256=n.digest(font[0]), exact_target_preserved=False,
                display_text=label, substitutions=substitutions)
            return font
