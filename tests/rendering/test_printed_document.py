import unittest

import numpy as np
from PIL import Image, ImageDraw

from tralens.rendering.document import reader_document
from .font_fixture import synthetic_font


class PrintedDocumentTests(unittest.TestCase):
    def test_overflow_keeps_the_illustration_intact_and_leaves_fitting_pages_aligned(self):
        source = Image.new("RGB", (360, 480), "white")
        draw = ImageDraw.Draw(source)
        raw, rows = [], []
        for i, y in enumerate((22, 52, 82, 268, 298, 328)):
            draw.text((25, y), "A line printed above or below a picture.", fill="black")
            raw.append(
                dict(
                    source_id=i, text="printed line", polygon=[[20, y], [340, y], [340, y + 12], [20, y + 12]]
                )
            )
            rows.append(
                dict(
                    unit_id=str(i),
                    display_status="undisplayed",
                    binding={"member_ids": [i], "text": "English line " + str(i)},
                )
            )
        picture = np.random.default_rng(17).integers(0, 200, (105, 180, 3), dtype=np.uint8)
        source.paste(Image.fromarray(picture), (90, 130))
        document, order = reader_document(source, raw, rows, synthetic_font(), range(32, 127), 12)
        self.assertEqual(order, [str(i) for i in range(6)])
        self.assertGreater(document.height, source.height)
        pixels = np.asarray(document)
        matches = np.flatnonzero((pixels[:, 90:270] == picture[0]).all(axis=(1, 2)))
        self.assertEqual(len(matches), 1)
        np.testing.assert_array_equal(picture, pixels[matches[0] : matches[0] + 105, 90:270])
        for row in rows:
            row["display_status"] = "clean"
        self.assertIsNone(reader_document(source, raw, rows, synthetic_font(), range(32, 127), 12))
