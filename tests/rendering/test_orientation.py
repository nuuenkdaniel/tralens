import unittest
from unittest.mock import Mock
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from tralens.ocr import turned_print
from tralens.ocr.types import Text_Box
from tralens.rendering import orientation


class LetteringOrientation(unittest.TestCase):
    def test_parallel_baselines_have_a_direction_but_upright_columns_do_not(self):
        row = {"polygon": [[0, 20], [80, 0], [83, 14], [3, 34]]}
        self.assertAlmostEqual(orientation.source_angle([row, row]), 14, delta=0.1)
        other = {"polygon": [[0, 0], [80, 20], [77, 34], [-3, 14]]}
        self.assertIsNone(orientation.source_angle([row, other]))
        column = {"polygon": [[2, 0], [18, 0], [18, 100], [2, 100]], "text": "店舗"}
        self.assertIsNone(orientation.source_angle([column]))
        column["ocr_metadata"] = {"confirmed_print_turn": {"degrees": 90, "reading": "店舗"}}
        self.assertEqual(orientation.source_angle([column]), 90)
        column["text"] = "別"
        self.assertIsNone(orientation.source_angle([column]))

    def test_turn_preserves_all_ink_and_falls_back_when_space_is_occupied(self):
        layer = Image.new("RGBA", (100, 100))
        draw = ImageDraw.Draw(layer)
        draw.rectangle((30, 44, 67, 46), fill="black")
        draw.rectangle((30, 47, 33, 55), fill="black")
        proof = {"size": 24, "original_text": "sample"}
        allowed = np.ones((100, 100), bool)
        turned, evidence = orientation.within(layer, proof, 90, allowed)
        before, after = [np.asarray(v.getchannel("A")) for v in (layer, turned)]
        self.assertEqual(before.sum(), after.sum())
        self.assertEqual(evidence["source_rotation"], 90)
        self.assertEqual(evidence["size"], 24)
        repeated, _ = orientation.within(turned, evidence, 90, allowed)
        self.assertIs(repeated, turned)
        self.assertGreater(np.ptp(after.nonzero()[0]), np.ptp(after.nonzero()[1]))
        safe, info = orientation.within(layer, proof, 90, before != 0)
        self.assertIs(safe, layer)
        self.assertIs(info, proof)

    def test_confirm_turns_independently_of_character_sequence_and_reject_upright_column(self):
        if turned_print._font() is None:
            self.skipTest("CJK typeface unavailable")
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 40)
        word = "図書館"
        strip = Image.new("L", (180, 65), 255)
        ImageDraw.Draw(strip).text((4, 0), word, font=font, fill=0)
        upright = Image.new("L", (60, 180), 255)
        for i, char in enumerate(word):
            ImageDraw.Draw(upright).text((4, i * 55), char, font=font, fill=0)
        for image, angle in [
            (strip, 0),
            (upright, 0),
            (strip.rotate(90, expand=True), 90),
            (strip.rotate(-90, expand=True), -90),
            (strip.rotate(180), 180),
        ]:
            crop = ImageOps.expand(image.crop(ImageOps.invert(image).getbbox()), 3, 255).convert("RGB")
            w, h = crop.size
            boxes = [Text_Box(0, 0.99, [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], word)]
            reader = Mock(side_effect=AssertionError("Already recognized type needs no inference"))
            turned_print.confirm(np.asarray(crop), boxes, reader)
            evidence = boxes[0].ocr_metadata.get("confirmed_print_turn", {})
            self.assertEqual(evidence.get("degrees", 0), angle)

            if angle == 180:
                # A confident reread still needs matching source glyphs.
                for reading, expected in (("図書館", word), ("受付室", "?")):
                    uncertain = [Text_Box(0, 0.35, boxes[0].paddle_poly, "?")]
                    turned_print.confirm(
                        np.asarray(crop),
                        uncertain,
                        lambda views: [dict(rec_text=reading, rec_score=0.99) for _ in views],
                    )
                    self.assertEqual(uncertain[0].text, expected)
