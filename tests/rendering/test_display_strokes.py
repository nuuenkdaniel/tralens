import unittest

import cv2
import numpy as np
from PIL import Image

from tralens.rendering import display_strokes as display, natural
from .font_fixture import synthetic_font


class DisplayStrokes(unittest.TestCase):
    @staticmethod
    def sample(brush, scale=1.0):
        gray = np.full((240, 640), 245 if brush else 190, np.uint8)
        for x in range(100, 561, 90):
            pts = np.int32([(x - 22, 91), (x, 161), (x + 27, 77)])
            if brush:
                cv2.polylines(gray, [pts], False, 50, 11, cv2.LINE_AA)
            else:
                cv2.polylines(gray, [pts], False, 0, 17, cv2.LINE_AA)
                cv2.polylines(gray, [pts], False, 255, 9, cv2.LINE_AA)
        gray[170:173, 30:601] = 0
        rgb = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), None, fx=scale, fy=scale)
        own = np.zeros(rgb.shape[:2], bool)
        own[round(60 * scale) : round(180 * scale), round(59 * scale) : round(585 * scale)] = True
        return rgb, own

    def test_scale_polarity_rules_and_occupied_ink(self):
        for brush in (True, False):
            for scale in (0.65, 1.0, 1.3):
                rgb, own = self.sample(brush, scale)
                blocked = np.zeros_like(own)
                blocked[:, round(410 * scale) : round(456 * scale)] = True
                mask, light = display.measure(rgb, own, blocked)
                self.assertEqual(light, not brush)
                self.assertFalse(mask[blocked].any())
                self.assertTrue(mask[round(120 * scale)].any())
                self.assertFalse(mask[round(171 * scale)].any())
                self.assertIsNone(display.measure(rgb, own, own))

    def test_single_highlight_hair_and_color_paint_do_not_qualify(self):
        rgb, own = self.sample(False)
        rgb[:, :, 0] = 95
        self.assertIsNone(display.measure(rgb, own, np.zeros_like(own)))
        rgb.fill(0)
        for x in range(80, 530, 70):
            cv2.line(rgb, (x, 90), (x + 20, 158), (255, 255, 255), 9)
        self.assertIsNone(display.measure(rgb, own, np.zeros_like(own)))

    def test_repair_is_atomic_and_bound_to_a_large_display_candidate(self):
        pixels, own = self.sample(False)
        rgb = Image.fromarray(pixels)
        raw = [dict(source_id=4, polygon=[[59, 60], [584, 60], [584, 179], [59, 179]])]
        font = synthetic_font()
        style = dict(min_size=24, max_size=54, outline=1)

        def render(label, eligible):
            erase = np.zeros_like(own)
            layout = np.zeros_like(own)
            text = Image.new("RGBA", rgb.size)
            row = dict(
                binding=dict(text=label, member_ids=[4]),
                large_display=eligible,
                status="skipped",
                reason_code="uncorroborated_source",
            )
            clean, letters, reports = display.finish(
                rgb,
                rgb.copy(),
                text,
                layout,
                erase,
                raw,
                [row],
                {},
                None,
                {},
                lambda r: (font, natural.font_coverage(font)),
                style,
            )
            self.assertFalse((np.any(np.array(clean) != pixels, axis=2) & ~erase).any())
            self.assertEqual(bool(reports), erase.any())
            self.assertEqual(bool(reports), letters.getbbox() is not None)
            return row

        for label, eligible in [("SNAP!", False), ("X" * 150, True)]:
            self.assertEqual(render(label, eligible)["status"], "skipped")
        row = render("SNAP!", True)
        self.assertEqual(row["status"], "automatic_composed")
        self.assertEqual(row["layout"]["original_text"], "SNAP!")

    def test_tinted_effect_carries_its_punctuation_across_a_gutter(self):
        pixels = np.full((264, 360, 3), [217, 171, 123], np.uint8)
        pixels[:, 200:230] = 255
        original = pixels.copy()
        pigment = (78, 43, 27)
        for x in (80, 126, 172, 221):
            cv2.line(pixels, (x - 8, 177), (x, 97), pigment, 9)
            cv2.circle(pixels, (x - 10, 194), 5, pigment, -1)
        # A nearby illustration in the same ink is not part of the sound.
        cv2.rectangle(pixels, (274, 112), (295, 118), pigment, -1)
        own = np.zeros(pixels.shape[:2], bool)
        own[79:207, 63:218] = True
        blocked = np.zeros_like(own)
        mask, color = display._painted(pixels, own, blocked)
        self.assertEqual(color, list(pigment))
        self.assertTrue(mask[105, 220])
        self.assertTrue(mask[194, 211])
        self.assertFalse(mask[:, 260:].any())
        self.assertFalse(mask[:79].any())
        self.assertIsNone(display._painted(pixels, own, own))
        self.assertIsNone(display._painted(original, own, blocked))
        self.assertIsNone(display._painted(pixels[::2, ::2], own[::2, ::2], blocked[::2, ::2]))
        pixels[~own] = pigment
        self.assertIsNone(display._painted(pixels, own, blocked))
