"""Paragraphs may follow a balloon rim, never the nearby panel or another line."""

from io import BytesIO
import unittest

import cv2
import numpy as np
from PIL import ImageFont

from tralens.rendering.balloon_paragraph import paragraph
from .font_fixture import synthetic_font


class BalloonParagraphTest(unittest.TestCase):
    def setUp(self):
        self.font = ImageFont.truetype(BytesIO(synthetic_font()), 21)
        self.paper = np.zeros((182, 220, 3), np.uint8)
        cv2.ellipse(self.paper, (104, 86), (98, 80), 0, 0, 360, (255,) * 3, -1)
        self.blocked = np.zeros(self.paper.shape[:2], bool)
        self.blocked[:65, 154:] = True

    def fit(self, text, box=(6, 5, 190, 150)):
        return paragraph(self.paper, self.blocked, (62, 43, 145, 138), box, text, self.font, 21, broken=False)

    def test_tapered_lines_keep_the_floor_and_each_source_character(self):
        for text in ("This is a longer letter in the middle of the round room.",
                     "Pass me 1,000,000 and  wait for the next train !"):
            layer, proof = self.fit(text)
            self.assertTrue(proof['variable_line_widths'])
            self.assertEqual(proof['size'], 21)
            self.assertEqual(''.join(proof['lines']), text)
            self.assertGreaterEqual(proof['horizontal_scale'], .73)
            self.assertGreater(len(proof['lines']), 2)
            self.assertNotIn('!', [s.strip() for s in proof['lines']])
            for word in text.split():
                self.assertIn(word, proof['draw_text'])
            ink = np.asarray(layer.getchannel('A')) > 0
            self.assertTrue(ink.any())
            margin = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
            self.assertFalse((margin & self.blocked).any())
            self.assertTrue((self.paper[margin] == 255).all())

    def test_preserve_manual_breaks_and_existing_clear_layout(self):
        self.assertIsNone(self.fit("Line one\nLine two"))
        self.assertIsNone(self.fit("One two three", box=(61, 56, 90, 50)))

    def test_neighboring_captions_on_an_open_strip_keep_a_visible_gap(self):
        clean = np.full((117, 332, 3), 255, np.uint8)
        occupied = np.zeros(clean.shape[:2], bool)
        occupied[21:89, 230:292] = True
        text = 'A short paragraph in the first panel.'
        _, proof = paragraph(clean, occupied, (37, 13, 226, 102), (0, 0, 200, 107),
                             text, self.font, 21, broken=True)
        self.assertEqual(''.join(proof['lines']), text)
        self.assertLessEqual(proof['ink_bounds'][2], 230 - 10)

    def test_no_crossing_to_a_different_sheet_of_paper(self):
        self.blocked[45:136, 66:141] = True
        self.paper[:, 164:] = 255
        self.assertIsNone(self.fit("No more room for us."))

    def test_short_and_wrapped_ink_fit_the_rim_at_full_height(self):
        from tralens.rendering.compact_lettering import letters
        for label in ('Manager!', 'Now get along...'):
            page = np.zeros((228,314,3),np.uint8)
            cv2.ellipse(page,(144,107),(44,40),0,0,360,(255,)*3,-1)
            blocked = np.zeros(page.shape[:2],bool)
            layer, proof = letters(page,(113,79,175,135),blocked,label,synthetic_font(),
                                   {'min_size':22,'readability_floor':22})
            self.assertEqual(proof['placement_policy'],'source_balloon_paper')
            self.assertEqual(''.join(proof['lines']),label)
            self.assertEqual(proof['size'],22)
            self.assertGreaterEqual(proof['horizontal_scale'],.6)
            self.assertTrue((page[np.asarray(layer.getchannel('A'))>0] == 255).all())

    def test_when_overflow_is_necessary_keep_it_off_neighboring_art_and_text(self):
        from tralens.rendering.compact_lettering import letters
        page = np.zeros((228,314,3),np.uint8)
        cv2.ellipse(page,(144,107),(40,32),0,0,360,(255,)*3,-1)
        page[69:151,188:238:4] = 255
        blocked = np.zeros(page.shape[:2],bool)
        blocked[:45] = True
        label = 'Now get along...'
        layer, proof = letters(page,(116,84,172,130),blocked,label,synthetic_font(),
                               {'min_size':22,'readability_floor':22})
        self.assertEqual(proof['placement_policy'],'balloon_overflow')
        self.assertEqual(''.join(proof['lines']),label)
        self.assertEqual(proof['size'],22)
        self.assertLessEqual(proof['ink_bounds'][2],188)
        ink = np.asarray(layer.getchannel('A')) > 0
        self.assertFalse((ink & blocked).any())
        self.assertTrue((page[ink] < 245).any())

    def test_black_balloon_keeps_white_ink_on_its_own_surface(self):
        from tralens.rendering.compact_lettering import letters
        page = np.full((228,314,3), (123,85,145), np.uint8)
        cv2.ellipse(page, (144,107), (44,40), 0, 0, 360, (0,)*3, -1)
        page[:,200:] = 0
        blocked = np.zeros(page.shape[:2],bool)
        layer, proof = letters(page,(113,79,175,135),blocked,'Manager!',synthetic_font(),
                               {'min_size':22,'readability_floor':22})
        ink = np.asarray(layer.getchannel('A')) > 0
        self.assertTrue(ink.any())
        self.assertTrue((page[ink] == 0).all())
        self.assertTrue((np.asarray(layer)[ink,:3] == 255).all())
        self.assertLess(proof['ink_bounds'][2],200)
