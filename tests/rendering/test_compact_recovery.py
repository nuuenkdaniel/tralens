"""A successful but stacked layout may improve without changing cleanup."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image,ImageDraw

from tralens.rendering import aggressive,replacement,natural as n
from .font_fixture import synthetic_font


class CompactRecovery(unittest.TestCase):
    def test_overflow_off_white_paper_can_retry_without_displacing_artwork(self):
        plate = np.full((80, 120, 3), 255, np.uint8)
        removal = np.zeros(plate.shape[:2], bool)
        removal[45:72, 36:85] = True
        ink = np.zeros_like(removal)
        ink[4:32, 7:110] = True
        self.assertFalse(aggressive.detached_from_paper(plate, removal, ink))
        plate[:35] = (96, 156, 124)
        self.assertTrue(aggressive.detached_from_paper(plate, removal, ink))
        self.assertFalse(aggressive.detached_from_paper(plate, removal, ink | removal))
        plate[removal] = (96, 156, 124)
        self.assertFalse(aggressive.detached_from_paper(plate, removal, ink))

    def test_dialogue_contrast_uses_background_under_the_ink(self):
        tile = Image.new('RGBA',(50,30))
        draw = ImageDraw.Draw(tile)
        draw.rectangle((9,9,39,19),fill='white')
        draw.rectangle((10,10,38,18),fill='black')
        proof = {'resolved_style':{'fill':[0,0,0],'outline_fill':[255,255,255]}}
        bg = np.full((30,50,3), 240, np.uint8)
        bg[10:19,10:39] = 32
        replacement, changed = aggressive.contrast_on_plate(tile,proof,bg)
        self.assertEqual(replacement.getpixel((20,14)), (255,255,255,255))
        self.assertEqual(replacement.getpixel((9,9)), (0,0,0,255))
        self.assertEqual(tile.getchannel('A').tobytes(),replacement.getchannel('A').tobytes())
        self.assertEqual(changed['resolved_style']['fill'], [255,255,255])
        bg[:,20:] = 200
        self.assertIs(aggressive.contrast_on_plate(tile,proof,bg)[0],tile)
        bg[:] = 30
        bg[:, ::2] = 150
        self.assertIs(aggressive.contrast_on_plate(tile,proof,bg)[0],tile)
        white, _ = aggressive.contrast_on_plate(tile,proof,bg,screened=True)
        self.assertEqual(white.getpixel((20,14)), (255,255,255,255))
        self.assertEqual(white.getchannel('A').tobytes(),tile.getchannel('A').tobytes())
        bg[:, ::2] = 230
        self.assertIs(aggressive.contrast_on_plate(tile,proof,bg,screened=True)[0],tile)

    def test_compact_retry_checks_actual_ink_on_mixed_background(self):
        from tralens.rendering.compact_lettering import letters

        page = np.full((100,230,3),195,np.uint8)
        blocked = np.ones(page.shape[:2],bool)
        blocked[36:66,81:150] = False
        args = ((25,25,205,75),blocked,'Read',synthetic_font(),{'min_size':24,'readability_floor':24})
        original,_ = letters(page,*args)
        pixels = np.asarray(original)
        ink = (pixels[:,:,3] > 224) & (pixels[:,:,0] == 0)
        page[ink & (np.indices(ink.shape)[1] % 4 != 0)] = 20
        repaired,proof = letters(page,*args)
        self.assertEqual(proof['ink_contrast'],'cleanplate')
        self.assertTrue((np.asarray(repaired)[:,:,0][ink] == 255).all())
        self.assertEqual(original.getchannel('A').tobytes(),repaired.getchannel('A').tobytes())

    def test_dense_paragraph_softens_sparse_line_art_only_near_ink(self):
        from tralens.rendering.compact_lettering import letters
        page = np.full((340,180,3),255,np.uint8)
        blocked = np.zeros(page.shape[:2],bool)
        args = ((6,6,174,334),blocked,'A long sentence with some words. '*4,
                synthetic_font(),{'min_size':16,'readability_floor':16})
        page[:,::24] = 135
        plain,_ = letters(page,*args)
        page[:,::24] = 0
        repaired,proof = letters(page,*args)
        self.assertIn('paragraph_halo',proof)
        old = np.asarray(plain)[:,:,3]
        new = np.asarray(repaired)[:,:,3]
        self.assertTrue((new > old).any())
        self.assertFalse((new < old).any())
        self.assertFalse(new[0].any())

    def test_short_label_fits_a_protected_strip_at_the_requested_height(self):
        from io import BytesIO
        from PIL import ImageFont
        from tralens.rendering.compact_lettering import letters
        raw = synthetic_font()
        font = ImageFont.truetype(BytesIO(raw),24)
        label = 'Teacher'
        width = round(font.getlength(label)*.85)
        blocked = np.ones((120,200),bool)
        blocked[20:100,40:40+width] = False
        page = np.full((*blocked.shape,3),210,np.uint8)
        layer,proof = letters(page,(50,50,60,68),blocked,label,raw,{'min_size':24,'readability_floor':24})
        self.assertEqual(proof['lines'],[label])
        self.assertEqual(proof['size'],24)
        self.assertFalse((np.asarray(layer.getchannel('A'))[blocked]!=0).any())

    def test_recovered_multiline_sign_can_fit_inside_white_paper_at_reader_height(self):
        from io import BytesIO
        from PIL import ImageFont
        from tralens.rendering.compact_lettering import letters
        data = synthetic_font()
        font = ImageFont.truetype(BytesIO(data),24)
        word = 'Entrance'
        width = round(font.getlength(word)*.74)+4
        page = np.full((180,240,3),150,np.uint8)
        page[32:134,62:62+width] = 255
        frame = (64,35,60+width,130)
        layer,proof = letters(page,frame,np.zeros(page.shape[:2],bool),word+' hall',data,
                              {'min_size':24,'readability_floor':24,'overlapping_printed_label':True})
        self.assertEqual(proof.get('placement_policy'),'source_balloon_paper')
        self.assertEqual(proof['size'],24)
        self.assertEqual(''.join(proof['lines']),'Entrance hall')
        self.assertFalse((np.asarray(layer.getchannel('A'))[page[:,:,0]<245]!=0).any())

    def test_numeric_separators_inside_amounts_versions_and_times(self):
        from tralens.rendering.compact_lettering import splits_word
        for left, right in [('2,','500'), ('3.','14'), ('12:','45')]:
            self.assertTrue(splits_word(left, right))
        self.assertFalse(splits_word('3. ', '14'))
        self.assertFalse(splits_word('Hundreds,', 'then'))

    def test_trailing_interruption_mark_stays_attached_to_its_word(self):
        from tralens.rendering.compact_lettering import splits_word
        self.assertTrue(splits_word('dependency','—'))
        self.assertFalse(splits_word('dependency ','—'))
        self.assertFalse(splits_word('dependency','—wait'))

    def test_compound_wrap_prefers_existing_hyphen_and_keeps_all_characters(self):
        from io import BytesIO
        from PIL import ImageFont
        from tralens.rendering.compact_lettering import wrap

        font = ImageFont.truetype(BytesIO(synthetic_font()), 21)
        for text in ('well-known', 'well‐known'):
            lines = wrap(text, font, font.getlength(text[:6]))
            self.assertEqual(lines, [text[:5], text[5:]])

    def test_discretionary_hyphen_preserves_the_bound_text_and_existing_newlines(self):
        from io import BytesIO
        from PIL import ImageFont
        from tralens.rendering.compact_lettering import syllable_lines

        font = ImageFont.truetype(BytesIO(synthetic_font()), 24)
        options = list(syllable_lines('Find tomorrow!', font))
        self.assertTrue(options)
        for lines, index in options:
            self.assertEqual(''.join(lines), 'Find tomorrow!')
            self.assertIn(lines[index], ('to', 'tomor'))
        for literal in ('Find\ntomorrow!', 'https://example.com', 'TCPFLAGS', 'Cherry-Picker'):
            self.assertFalse(list(syllable_lines(literal, font)))

    def test_narrow_breaks_leave_surrounding_lines_and_source_spaces_intact(self):
        from io import BytesIO
        from PIL import ImageFont
        from tralens.rendering.compact_lettering import narrow_breaks

        font = ImageFont.truetype(BytesIO(synthetic_font()),24)
        rows = ["It's ", "getting ", "interes", "ting. ", "Now!"]
        choices = list(narrow_breaks(rows,font))
        self.assertTrue(choices)
        for lines,indices in choices:
            self.assertEqual(lines[:2],rows[:2])
            self.assertEqual(lines[-1],rows[-1])
            self.assertEqual(''.join(lines),''.join(rows))
            self.assertEqual(indices,[2])
        self.assertIn((['Im','pres','sive!'],[0,1]),list(narrow_breaks(['Impr','essi','ve!'],font)))
        self.assertFalse(list(narrow_breaks(['AB','CDEF'],font)))

    def test_narrow_gray_label_uses_a_dictionary_break_without_lowering_the_floor(self):
        from tralens.rendering.compact_lettering import letters, english_hyphens

        page = np.full((120,95,3),220,np.uint8)
        label = 'Administration'
        layer,proof = letters(page,(2,4,93,116),np.zeros(page.shape[:2],bool),
                              label,synthetic_font(),{'min_size':24,'readability_floor':24})
        self.assertEqual(proof['size'],24)
        self.assertEqual(''.join(proof['lines']),label)
        self.assertEqual(proof['draw_text'].replace('-\n',''),label)
        self.assertIn(proof['draw_text'].index('-'),english_hyphens().positions(label))
        self.assertTrue(layer.getbbox())

    def test_caption_band_requires_two_edges_and_excludes_foreign_ink(self):
        own = np.zeros((100,240), bool)
        own[42:57,92:140] = True
        blocked = np.zeros_like(own)
        blocked[41:52,150:160] = True
        page = np.full((100,240,3), 222, np.uint8)
        self.assertIsNone(aggressive.caption_band(page,own,blocked))
        page[35:64,37:202] = [123,101,82]
        band = aggressive.caption_band(page,own,blocked)
        self.assertTrue(band[49,81])
        self.assertFalse(band[40,33])
        self.assertFalse((band & blocked).any())

    def setUp(self):
        self.image=Image.new('RGB',(320,360),'white')
        ImageDraw.Draw(self.image).rectangle((155,90,165,250),fill='black')
        self.raw=[{'source_id':1,'polygon':[[150,85],[170,85],[170,255],[150,255]]}]
        self.blank=np.zeros((360,320),bool)
        self.probability=np.zeros(self.blank.shape,np.uint8);self.probability[90:251,155:166]=220
        self.font=synthetic_font();self.coverage=n.font_coverage(self.font)
        self.style={'min_size':16,'max_size':26,'outline':0}

    def render(self,text,*,probability=True):
        rows=[{'unit_id':'one','status':'skipped','binding':{
            'member_ids':[1],'request_revision':'a'*64,'text':text}}]
        return aggressive.recover(self.image,{'size':list(self.image.size),'sha256':'f'*64},self.raw,
            rows,self.image.copy(),Image.new('RGBA',self.image.size),self.blank,self.blank,
            self.font,self.coverage,self.style,probability=self.probability if probability else None)

    def test_compact_retry_preserves_wording_font_floor_and_cleanup_pixels(self):
        text='One two three four five six.'
        result=self.render(text)
        with patch.object(replacement,'patch_layout',side_effect=ValueError('no better fit')):
            control=self.render(text)
        row=result[0][0];prior=row['reconstruction']['prior_placement'];proof=row['layout']
        self.assertEqual(row['reconstruction']['placement_retry'],'compact_source_centered_rectangle')
        self.assertEqual(proof['original_text'],text)
        self.assertGreaterEqual(proof['size'],prior['size'])
        self.assertGreaterEqual(proof['size'],self.style['min_size'])
        self.assertLess(len(proof['draw_text'].splitlines()),len(prior['draw_text'].splitlines()))
        exact=text
        for offset in reversed(proof['inserted_break_offsets']):exact=exact[:offset]+'\n'+exact[offset:]
        self.assertEqual(proof['draw_text'],exact)
        self.assertTrue(np.array_equal(result[4],control[4]))
        self.assertEqual(result[1].tobytes(),control[1].tobytes())
        self.assertEqual(control[0][0]['status'],'automatic_composed')

    def test_explicit_line_breaks_do_not_trigger_compact_retry(self):
        text='One\ntwo\nthree\nfour\nfive\nsix.'
        with patch.object(replacement,'patch_layout',side_effect=AssertionError('explicit lines')):
            result=self.render(text)
        self.assertEqual(result[0][0]['layout']['draw_text'],text)

    def test_broad_polygon_cleanup_cannot_authorize_compact_retry(self):
        with patch.object(replacement,'patch_layout',side_effect=AssertionError('requires stroke support')):
            result=self.render('One two three four five six.',probability=False)
        self.assertEqual(result[0][0]['status'],'automatic_composed')
        self.assertNotIn('prior_placement',result[0][0]['reconstruction'])


if __name__=='__main__':unittest.main()
