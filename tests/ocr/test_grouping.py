"""Offline grouping tests: no Paddle initialization or external resources."""
import socket
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")), \
     patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
    from tralens.ocr import detection as ocr_module
OCR = ocr_module.OCR


def box(identifier, bounds, text="text", confidence=.99):
    x1, y1, x2, y2 = bounds
    return ocr_module.Text_Box(identifier, confidence,
                               [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], text)


class GroupingTests(unittest.TestCase):
    def test_heavy_middle_row_needs_matching_light_print_on_both_sides(self):
        from tralens.ocr.automatic_evidence import OriginalInkEvidence
        from tralens.ocr.grouping import aligned_dialogue_rows

        paper = np.zeros((110, 180, 3), np.uint8)
        lines = []
        for i, (count, width) in enumerate(((2, 6), (6, 10), (7, 6))):
            y, x = 10 + i * 26, 90 - count * 10
            for j in range(count):
                left = x + 10 + j * 20 - width // 2
                paper[y+2:y+18, left:left+width] = 255
            lines.append(box(i, (x, y, 180-x, y+20), '手' * count))
        evidence = OriginalInkEvidence(paper)
        self.assertNotIn(1, evidence.reverse_lettering(lines[:2])[1])
        self.assertEqual(set(evidence.reverse_lettering(lines)[1]), {0, 1, 2})
        self.assertTrue(aligned_dialogue_rows(lines, paper, reverse=True))
        self.assertFalse(aligned_dialogue_rows(lines, paper))
        paper[58:60] = 255
        self.assertFalse(aligned_dialogue_rows(lines, paper, reverse=True))
        self.assertNotIn(1, OriginalInkEvidence(paper).reverse_lettering(lines)[1])

    def test_continuation_comma_requires_one_uninterrupted_balloon(self):
        from tralens.ocr.automatic_units import join_horizontal_continuations
        from tralens.ocr.types import Text_Group

        paper = np.full((140, 180, 3), 255, np.uint8)
        lines = [box(i, (24, y, 154, y+20), word) for i, (y, word) in
                 enumerate(((10, '我决定'), (34, '离开这里，'), (60, '一起去'), (84, '旅行。')))]
        groups = [Text_Group(part, direction='horizontal') for part in (lines[:2], lines[2:])]
        owners = {i: (1, .99) for i in range(4)}
        def join():
            return join_horizontal_continuations(groups, paper, [], owners,
                {i: (None, None, i) for i in range(4)}, set(), {})
        self.assertEqual(join()[0].group, lines)
        lines[1].text = '离开这里。'
        self.assertEqual(join(), groups)
        lines[1].text = '离开这里，'
        owners.pop(0)
        self.assertEqual(join(), groups)
        owners[0] = (1, .99)
        paper[57] = 0
        self.assertEqual(join(), groups)

    def test_slanted_handwritten_columns_compare_pitch_along_the_baseline(self):
        from types import SimpleNamespace
        import numpy as np
        from tralens.ocr.automatic_units import same_pitch_slanted_columns
        def column(text,x,width,height):
            return SimpleNamespace(text=text,poly=np.array([[x,0],[x+width,-10],
                [x+width+height*.25,height-10],[x+height*.25,height]]))
        main = column('今日の朝に',35,44,125)
        self.assertTrue(same_pitch_slanted_columns(column('ぼくの',85,32,75),main))
        self.assertFalse(same_pitch_slanted_columns(column('きょう',85,14,38),main))

    def test_leading_ruby_requires_local_ink_beside_a_clear_kanji(self):
        from types import SimpleNamespace
        from tralens.ocr.automatic_units import small_leading_reading
        def evidence(bounds,scale):
            return SimpleNamespace(bounds=bounds,scale=scale,flow='vertical',component_count=5)
        def candidate(text,confidence=.94):
            return SimpleNamespace(text=text,confidence=confidence,status='accepted')
        parent=candidate('読んで！')
        side=SimpleNamespace(text='よ5',status='review')
        ink=evidence((38,14,48,30),6)
        column=evidence((14,12,40,114),22)
        self.assertTrue(small_leading_reading(side,parent,ink,column,several_columns=False))
        for other in [evidence((60,14,70,30),6),evidence((38,65,48,82),6),evidence((38,14,48,30),18)]:
            self.assertFalse(small_leading_reading(side,parent,other,column,several_columns=True))
        digit=SimpleNamespace(text='1',status='review')
        self.assertFalse(small_leading_reading(digit,parent,ink,column,several_columns=False))
        self.assertFalse(small_leading_reading(side,candidate('あの子'),ink,column,several_columns=True))

    def test_latin_title_heading_requires_an_alias_or_two_katakana_display_rows(self):
        from tralens.ocr.automatic_units import latin_heading_over_title
        header=box(0,(35,8,100,30),'Brand')
        title=box(1,(20,26,140,70),'シリーズ')
        subtitle=box(2,(24,63,138,111),'テスト')
        self.assertTrue(latin_heading_over_title(header,title,[title,subtitle]))
        self.assertFalse(latin_heading_over_title(header,title,[title]))
        self.assertFalse(latin_heading_over_title(header,box(1,(20,26,140,70),'人名'),[subtitle]))

    def test_inline_katakana_requires_one_matching_tilted_baseline(self):
        from tralens.ocr.automatic_units import continuation_of_slanted_line
        def tilted(i,y):
            return ocr_module.Text_Box(i,.98,[(10,y),(110,y+20),(106,y+40),(6,y+20)],'依存関係')
        tail = box(3,(109,63,131,77),'ツリー')
        anchor = tilted(1,38)
        self.assertEqual(continuation_of_slanted_line(tail,[anchor,tail]),1)
        self.assertIsNone(continuation_of_slanted_line(tail,[anchor,tilted(2,40)]))
        self.assertIsNone(continuation_of_slanted_line(tail,[tilted(1,60)]))
        self.assertIsNone(continuation_of_slanted_line(tail,[box(1,(10,60,109,80),'依存関係')]))

    def test_diagonal_display_effects_use_baseline_distance(self):
        from types import SimpleNamespace
        from tralens.ocr.automatic_units import staggered_display_lines
        poly = np.array([[10.,85.],[190.,35.],[214.,125.],[34.,175.]])
        first = SimpleNamespace(poly=poly)
        for offset, expected in [([164,30],True),([170,-45],False),([18,91],False)]:
            second = SimpleNamespace(poly=poly+offset)
            self.assertEqual(staggered_display_lines(first, second, 800), expected)
        self.assertFalse(staggered_display_lines(first,second,3000))

    def test_right_aligned_quoted_instruction_requires_its_closing_quote_and_clear_seam(self):
        from tralens.ocr.automatic_units import join_horizontal_continuations
        from tralens.ocr.types import Text_Group
        top = box(0,(140,10,210,30),'「次の')
        targets = [box(1,(88,34,209,54),'交差点を'),box(2,(115,58,207,78),'渡る」')]
        groups = [Text_Group([top],direction='horizontal'),Text_Group(targets,direction='horizontal')]
        paper = np.full((100,240,3),255,np.uint8)
        def fit():
            return join_horizontal_continuations(groups,paper,[],{},
                {b.box_id:(None,b,b.box_id) for b in [top,*targets]},set(),{})
        self.assertEqual([b.box_id for b in fit()[0].group],[0,1,2])
        paper[32,100:213] = 0
        self.assertEqual(fit(),groups)
        paper[:] = 255
        targets[1].text = '渡る。'
        self.assertEqual(fit(),groups)

    def test_aligned_continuation_needs_one_enclosed_balloon(self):
        import cv2
        from tralens.ocr.automatic_units import join_shared_balloon
        from tralens.ocr.types import Text_Group
        lines = [box(i,(140-i*27,75,170-i*27,157),s) for i,s in enumerate(('もう少し','丁寧な','返事を'))]
        groups = [Text_Group(lines[:2],method='geometry_fallback',direction='vertical'),
                  Text_Group(lines[2:],method='geometry_fallback',direction='vertical')]
        paper = np.zeros((260,280,3),np.uint8)
        cv2.ellipse(paper,(135,115),(75,72),0,0,360,(255,255,255),-1)
        shared = join_shared_balloon(groups,paper,[],set())
        self.assertEqual([[b.box_id for b in g.group] for g in shared],[[0,1,2]])
        paper[:,114:117] = 0
        self.assertEqual(join_shared_balloon(groups,paper,[],set()),groups)
        self.assertEqual(join_shared_balloon(groups,np.full_like(paper,255),[],set()),groups)

    def test_ruby_fragments_need_a_unique_parent_and_an_aligned_kana_neighbor(self):
        from types import SimpleNamespace
        from tralens.ocr.automatic_units import aligned_ruby_fragments
        boxes=[box(0,(20,10,54,210),'管理者'),box(1,(52,82,61,102),'ス'),box(2,(52,107,61,127),'久',.32)]
        by_id={i:(SimpleNamespace(text=b.text,confidence=b.confidence),b,i) for i,b in enumerate(boxes)}
        glyphs={i:SimpleNamespace(scale=24 if i==0 else 8) for i in by_id}
        self.assertEqual(aligned_ruby_fragments({1:(0,),2:(0,)},by_id,glyphs),{1,2})
        self.assertFalse(aligned_ruby_fragments({1:(0,),2:(0,3)},by_id,glyphs))
        by_id[2][0].confidence=.97
        self.assertFalse(aligned_ruby_fragments({1:(0,),2:(0,)},by_id,glyphs))

    def test_numbered_heading_keeps_ordinal_number_and_subtitle_in_order(self):
        from tralens.ocr.automatic_units import join_ordinal_prefixes
        from tralens.ocr.types import Text_Group
        prefix = Text_Group([box(0,(20,30,43,54),'第')],direction='unknown')
        for text in ('４話','十二章'):
            title = Text_Group([box(1,(42,30,80,55),text),box(2,(18,57,120,81),'副題')],
                               direction='horizontal')
            groups = join_ordinal_prefixes([title,prefix])
            self.assertEqual([[b.box_id for b in g.group] for g in groups],[[0,1,2]])
            distant = Text_Group([box(0,(1,30,20,54),'第')],direction='unknown')
            self.assertEqual(join_ordinal_prefixes([title,distant]),[title,distant])
            self.assertEqual(join_ordinal_prefixes([title,title,prefix]),[title,title,prefix])

    def test_vertical_title_separates_only_with_gutter_and_matching_title_columns(self):
        from tralens.ocr.grouping import separate_vertical_headings
        from tralens.ocr.types import Text_Group
        for body_end,expected in [(45, [[2,1],[0]]), (65, [[2,1,0]])]:
            boxes = [box(2,(100,10,131,190)),box(1,(68,12,98,194)),
                     box(0,(body_end-20,11,body_end,189))]
            group = Text_Group(boxes,method='geometry_fallback',direction='vertical')
            self.assertEqual([[b.box_id for b in g.group] for g in separate_vertical_headings([group])],expected)

    def setUp(self):
        constructor = patch.object(ocr_module, "create_paddle_ocr",
                                   side_effect=AssertionError("OCR initialization forbidden"))
        constructor.start()
        self.addCleanup(constructor.stop)
        self.ocr = OCR.__new__(OCR)
        self.ocr.image_path = "not-read-by-geometric-tests"
        self.ocr._manga_regions = lambda boxes: ({}, "synthetic_no_region")

    def group(self, boxes):
        groups = self.ocr._group_boxes_manga(boxes)
        actual = [id(b) for g in groups for b in g.group]
        self.assertCountEqual(actual, [id(b) for b in boxes])
        self.assertEqual(len(actual), len(set(actual)))
        indices = [i for g in groups for i in g.metadata["source_indices"]]
        self.assertCountEqual(indices, range(len(boxes)))
        return groups

    def test_vertical_columns_merge_and_read_right_to_left(self):
        boxes = [box(0, (10, 10, 20, 90)), box(1, (28, 12, 38, 92)),
                 box(2, (46, 11, 56, 91))]
        groups = self.group(boxes)
        self.assertEqual(len(groups), 1)
        self.assertEqual([b.box_id for b in groups[0].group], [2, 1, 0])
        self.assertEqual(groups[0].direction, "vertical")
        self.assertEqual(groups[0].method, "geometry_fallback")
        reversed_groups = self.group(list(reversed(boxes)))
        self.assertEqual([b.box_id for b in reversed_groups[0].group], [2, 1, 0])

    def test_nearby_separate_dialogue_with_offset_alignment(self):
        boxes = [box(0, (10, 10, 20, 80)), box(1, (28, 10, 38, 80)),
                 box(2, (45, 45, 55, 115)), box(3, (63, 45, 73, 115))]
        groups = self.group(boxes)
        self.assertEqual([{b.box_id for b in g.group} for g in groups],
                         [{0, 1}, {2, 3}])

    def test_slanted_vertical_fragment_must_line_up_at_the_join(self):
        upper = box(0, (40, 10, 60, 100))
        neighbor = box(1, (63, 12, 83, 100))
        def slanted(left):
            return ocr_module.Text_Box(2, .99, [(left, 101), (left+20, 99),
                                       (left+28, 168), (left+8, 170)], '続き')
        groups = self.group([upper, neighbor, slanted(28)])
        self.assertEqual([[b.box_id for b in g.group] for g in groups], [[1, 0], [2]])
        self.assertEqual(len(self.group([upper, slanted(39)])), 1)

    def test_horizontal_narration_top_to_bottom(self):
        boxes = [box(2, (11, 42, 121, 52)), box(0, (10, 10, 120, 20)),
                 box(1, (12, 26, 122, 36))]
        groups = self.group(boxes)
        self.assertEqual(len(groups), 1)
        self.assertEqual([b.box_id for b in groups[0].group], [0, 1, 2])
        self.assertEqual(groups[0].direction, "horizontal")

    def test_horizontal_fragments_left_to_right_despite_jitter(self):
        groups = self.group([box(1, (55, 9, 95, 19)),
                             box(0, (10, 10, 50, 20))])
        self.assertEqual(len(groups), 1)
        self.assertEqual([b.box_id for b in groups[0].group], [0, 1])

    def test_direction_scale_and_unknown_boxes_stay_separate(self):
        groups = self.group([box(0, (10, 10, 20, 80)),
                             box(1, (22, 10, 92, 20)),
                             box(2, (22, 25, 47, 125)),
                             box(3, (100, 100, 110, 110), text=""),
                             box(4, (120, 100, 120, 110))])
        self.assertEqual(len(groups), 5)
        self.assertTrue(all(g.status == "singleton" for g in groups))

    def test_complete_link_does_not_bridge_long_chain(self):
        boxes = [box(i, (10 + 18*i, 10, 20 + 18*i, 90)) for i in range(7)]
        groups = self.group(boxes)
        self.assertGreater(len(groups), 1)
        for group in groups:
            self.assertLessEqual(max(b.bbox[0] for b in group.group)
                                 - min(b.bbox[2] for b in group.group), 40)

    def test_trusted_regions_separate_even_aligned_nearby_columns(self):
        boxes = [box(i, (10 + 18*i, 10, 20 + 18*i, 90)) for i in range(4)]
        self.ocr._manga_regions = lambda boxes: (
            {0: (7, 1.), 1: (7, .95), 2: (8, 1.), 3: (8, 1.)}, "synthetic")
        groups = self.group(boxes)
        self.assertEqual([{b.box_id for b in g.group} for g in groups],
                         [{2, 3}, {0, 1}])
        self.assertTrue(all(g.method == "region_geometry" for g in groups))

    def test_unassigned_box_cannot_bridge_known_regions(self):
        boxes = [box(i, (10 + 18*i, 10, 20 + 18*i, 90)) for i in range(3)]
        self.ocr._manga_regions = lambda boxes: (
            {0: (7, .95), 2: (8, .95)}, "synthetic")
        groups = self.group(boxes)
        self.assertEqual(len(groups), 2)
        self.assertIn("mixed", [g.method for g in groups])

    def test_same_region_does_not_override_distant_geometry(self):
        self.ocr._manga_regions = lambda boxes: (
            {0: (7, 1.), 1: (7, 1.)}, "synthetic")
        self.assertEqual(len(self.group([box(0, (10, 10, 20, 90)),
                                        box(1, (150, 10, 160, 90))])), 2)

    def test_empty_and_process_dispatch_without_constructor(self):
        self.assertEqual(self.group([]), [])
        boxes = [box(0, (10, 10, 20, 90))]
        self.ocr.predict = lambda: [boxes, []]
        self.ocr._group_boxes_proximity = lambda _: self.fail("legacy dispatch")
        with patch.object(ocr_module.cv2, "imread", return_value=None):
            groups = self.ocr.process_images()
        self.assertEqual(groups[0][0].group, boxes)
        self.assertEqual(groups[1], [])

    def test_missing_image_assigns_every_box_via_real_fallback(self):
        del self.ocr._manga_regions
        boxes = [box(0, (10, 10, 20, 90)), box(1, (28, 10, 38, 90)),
                 box(2, (150, 100, 160, 110), text="")]
        with patch.object(ocr_module.cv2, "imread", return_value=None):
            groups = self.group(boxes)
        self.assertEqual(len(groups), 2)
        self.assertTrue(all(g.method == "geometry_fallback" for g in groups))
        self.assertTrue(all(g.metadata["region_status"] == "image_unavailable"
                            for g in groups))


class RegionMaskTests(unittest.TestCase):
    cv2, np = ocr_module.cv2, np

    def setUp(self):
        constructor = patch.object(ocr_module, "create_paddle_ocr",
                                   side_effect=AssertionError("OCR initialization forbidden"))
        constructor.start()
        self.addCleanup(constructor.stop)
        self.ocr = OCR.__new__(OCR)
        self.ocr.image_path = "synthetic-image"
        self.image = self.np.full((180, 240, 3), 255, dtype=self.np.uint8)

    def regions(self, boxes):
        for b in boxes:
            b.poly = self.np.array(b.poly, dtype=self.np.float32)
        with patch.object(self.cv2, "imread", return_value=self.image):
            return self.ocr._manga_regions(boxes)

    def test_closed_bubbles_and_ocr_ink_removal(self):
        self.cv2.rectangle(self.image, (10, 10), (90, 140), (0, 0, 0), 3)
        self.cv2.rectangle(self.image, (110, 10), (190, 140), (0, 0, 0), 3)
        boxes = [box(0, (30, 30, 40, 100)), box(1, (55, 30, 65, 100)),
                 box(2, (130, 30, 140, 100))]
        for b in boxes:
            self.cv2.rectangle(self.image, b.bbox[:2], b.bbox[2:], (0, 0, 0), -1)
        regions, status = self.regions(boxes)
        self.assertEqual(status, "region_analysis_complete")
        self.assertEqual(set(regions), {0, 1, 2})
        self.assertEqual(regions[0][0], regions[1][0])
        self.assertNotEqual(regions[0][0], regions[2][0])

    def test_open_background_low_confidence_and_blank_use_fallback(self):
        boxes = [box(0, (30, 30, 40, 100))]
        self.assertEqual(self.regions(boxes)[0], {})
        self.cv2.rectangle(self.image, (10, 10), (90, 140), (0, 0, 0), 3)
        boxes = [box(1, (30, 30, 40, 100), confidence=.2),
                 box(2, (55, 30, 65, 100), text=" ")]
        self.assertEqual(self.regions(boxes)[0], {})

    def test_missing_image_keeps_all_boxes_via_fallback(self):
        boxes = [box(0, (10, 10, 20, 90)), box(1, (28, 10, 38, 90))]
        with patch.object(self.cv2, "imread", return_value=None):
            groups = self.ocr._group_boxes_manga(boxes)
        self.assertEqual(len(groups), 1)
        self.assertCountEqual([b.box_id for b in groups[0].group], [0, 1])
        self.assertEqual(groups[0].metadata["region_status"], "image_unavailable")


if __name__ == "__main__":
    unittest.main()
