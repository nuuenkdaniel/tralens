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
