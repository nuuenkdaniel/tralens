"""Automatic structure fixtures only; no engine initialization or human approval."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from tralens.ocr import automatic_units as a
from tralens.ocr import detection
from tralens.ocr.recognition_units import PageProvenance, image_fingerprint, snapshot_detections
from tralens.ocr.types import Text_Box, MediaType
from tools import diagnostics as d
from tests.local_evidence import local_evidence
from tralens.ocr.grouping import group_manga_boxes


def box(source_id, bounds, text="字", score=.3):
    x1, y1, x2, y2 = bounds
    return {"id": source_id, "polygon": [[x1,y1],[x2,y1],[x2,y2],[x1,y2]],
            "paddle": text, "selected": text, "score": score, "status": "review"}


class AutomaticUnitTests(unittest.TestCase):
    def test_mixed_script_caption_is_not_ruby_on_a_discovered_kana_effect(self):
        page = Image.new('RGB', (760, 250), 'white')
        draw = ImageDraw.Draw(page)
        for x in range(490, 665, 40):
            draw.rectangle((x, 36, x+22, 89), fill='black')
        for x in range(65, 445, 140):
            draw.rectangle((x, 52, x+78, 160), fill='black')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'source.png'
            page.save(path)
            for text, expected in [('そのCD', 2), ('そのへ', 1)]:
                label = Text_Box(0, .95, box(0, (480, 25, 670, 103))['polygon'], text)
                effect = Text_Box(1, 0., box(1, (30, 30, 678, 181))['polygon'], 'ゴゴン')
                effect.reason = 'frontier_discovery'
                batch = a.propose_page_from_boxes([label, effect], path, complementary_ownership=True,
                                                  regroup_companions=True, source_language='ja')
                self.assertEqual(len(batch.proposals), expected)

    def test_compound_glyphs_stay_in_one_row_and_repeated_beats_stay_separate(self):
        from tralens.ocr.types import Text_Group
        from tralens.ocr.automatic_units import join_split_ideographs

        def glyph(i, x, y, text):
            return Text_Group([Text_Box(i,.96,[(x,y),(x+25,y),(x+25,y+25),(x,y+25)],text)])

        row = [glyph(i,i*26,i*3,c) for i,c in enumerate('図書館')]
        other = glyph(3,50,40,'年')
        result = join_split_ideographs([row[1],other,row[2],row[0]],set())
        self.assertEqual(len(result),2)
        self.assertIn(other,result)
        self.assertEqual([v.text for v in result[-1].group],list('図書館'))
        self.assertEqual(join_split_ideographs(row,{1}),row)
        for text in ('人人','一二三四五'):
            line = [glyph(i,i*26,0,c) for i,c in enumerate(text)]
            self.assertEqual(join_split_ideographs(line,set()),line)

    def test_role_and_two_names_retain_all_five_source_bindings(self):
        def box(i, rect, text):
            l,t,r,b=rect
            return Text_Box(i,.98,[(l,t),(r,t),(r,b),(l,b)],text)
        boxes=[box(0,(106,25,131,151),'研究会会長'),box(1,(75,25,101,74),'山田'),
               box(2,(76,85,101,129),'春菜'),box(3,(94,25,111,73),'やまだ'),
               box(4,(96,86,108,130),'はるな')]
        page = Image.new('RGB',(180,210),'white')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'source.png'
            def run(items):
                page.save(path)
                batch = a.propose_page_from_boxes(items,path,complementary_ownership=True,regroup_companions=True)
                return [p for p in batch.proposals if p.grouping_method == 'vertical_nameplate']
            proposal, = run(boxes)
            self.assertEqual(proposal.main_ids,(0,1,2))
            self.assertEqual(proposal.annotation_ids,(3,4))
            self.assertFalse(run(boxes[:-1]))
            ImageDraw.Draw(page).line((12,80,104,80), fill='black', width=3)
            self.assertFalse(run(boxes))

    def test_interleaved_rows_need_common_ownership_pitch_and_no_divider(self):
        import numpy as np
        from tralens.ocr.types import Text_Group
        def line(i, y, text, x=24):
            return Text_Box(i, .96, [(x,y),(x+94,y),(x+94,y+24),(x,y+24)], text)
        image = np.full((120,150,3), 255, np.uint8)
        outer = Text_Group([line(1,12,'ついに'), line(3,70,'ました')],
                           method='geometry_fallback', direction='horizontal')
        def group(text='でき', x=24, owners=None):
            mid = Text_Group([line(2,41,text,x)], method='region_geometry', direction='horizontal')
            return [list(b.box_id for b in g.group)
                    for g in a.join_interleaved_rows([outer,mid], image, owners or {})]
        self.assertEqual(group(), [[1,2,3]])
        self.assertEqual(group(owners={1:8, 2:8, 3:8}), [[1,2,3]])
        self.assertEqual(group(owners={1:8, 2:9, 3:8}), [[1,3],[2]])
        self.assertEqual(group(x=43), [[1,3],[2]])
        self.assertEqual(group(text='ついに'), [[1,3],[2]])
        image[38:40,:,:] = 0
        self.assertEqual(group(), [[1,3],[2]])

    def test_continuation_column_requires_same_enclosed_regular_paragraph(self):
        import numpy as np
        from tralens.ocr.types import Text_Group

        image = Image.new('RGB', (245, 201), 'white')
        draw = ImageDraw.Draw(image)
        draw.ellipse((18, 8, 215, 187), outline='black', width=3)
        owners = {i: 91 for i in range(4)}

        def groups(left=70, ending='教えて', score=.96, regions=owners):
            def column(i, x, text):
                return Text_Box(i, score, [(x,57),(x+20,57),(x+20,129),(x,129)], text)
            first = [column(0,145,'本当の'), column(1,120,'理由を'), column(2,95,ending)]
            pair = [Text_Group(lines, method='region_geometry', direction='vertical')
                    for lines in (first,[column(3,left,'ください')])]
            merged = a.join_shared_balloon(pair, np.asarray(image), [], set(), region_ids=regions)
            return [[b.box_id for b in g.group] for g in merged]

        self.assertEqual(groups(), [[0,1,2,3]])
        for opts in (dict(left=56), dict(ending='終わり。'), dict(score=.80),
                     dict(regions={**owners, 3: 98}), dict(regions={0: 91, 1: 91, 2: 91})):
            self.assertEqual(groups(**opts), [[0,1,2],[3]])
        draw.line((92, 0, 92, 200), fill='black', width=2)
        self.assertEqual(groups(), [[0,1,2],[3]])

    def test_negative_request_shares_a_balloon_with_its_object(self):
        import numpy as np
        from tralens.ocr.types import Text_Group
        image=Image.new('RGB',(180,165),'white')
        draw=ImageDraw.Draw(image)
        draw.ellipse((24,12,153,147),outline='black',width=3)
        def column(identity,x,text):
            return Text_Group([Text_Box(identity,.95,[(x,50),(x+20,50),(x+20,108),(x,108)],text)],
                              method='single',direction='vertical')
        groups=[column(1,85,'電話を'),column(2,66,'しないでください')]
        self.assertEqual(len(a.join_shared_balloon(groups,np.asarray(image),[],set())),1)
        draw.line((86,13,86,145), fill='black',width=3)
        self.assertEqual(a.join_shared_balloon(groups,np.asarray(image),[],set()),groups)

    def test_event_noun_and_until_clause_share_a_bounded_balloon(self):
        import numpy as np
        from tralens.ocr.types import Text_Group
        image=Image.new('RGB',(245,180),'white')
        draw=ImageDraw.Draw(image)
        draw.ellipse((29,22,215,151),outline='black',width=3)
        def column(x,word):
            return Text_Box(x,.96,[(x,61),(x+22,61),(x+22,110),(x,110)],word)
        right=Text_Group([column(153,'さて'),column(129,'電車')],direction='vertical')
        left=Text_Group([column(106,'来るまで'),column(82,'待とう')],direction='vertical')
        merged=a.join_shared_balloon([left,right],np.asarray(image),[],set())
        self.assertEqual([[v.text for v in g.group] for g in merged],[['さて','電車','来るまで','待とう']])
        draw.line((128,22,128,151),fill='black',width=3)
        self.assertEqual(a.join_shared_balloon([left,right],np.asarray(image),[],set()),[left,right])

    def test_bottom_aligned_relative_clause_needs_shared_paper_and_a_matching_case(self):
        import numpy as np
        from tralens.ocr.types import Text_Group
        image=Image.new('RGB',(220,220),'white')
        draw=ImageDraw.Draw(image)
        draw.rectangle((20,12,191,198),outline='black',width=3)
        def column(i,x,y,word):
            return Text_Box(i,.96,[(x,y),(x+20,y),(x+20,166),(x,166)],word)
        head=column(1,122,31,'目的に')
        left=Text_Group([column(2,96,94,'応じた機材を'),column(3,70,94,'選ぼう')],direction='vertical')
        right=Text_Group([head],direction='vertical')
        groups=[right,left]
        self.assertEqual(len(a.join_shared_balloon(groups,np.asarray(image),[],set())),1)
        draw.line((119,12,119,198),fill='black',width=3)
        self.assertEqual(a.join_shared_balloon(groups,np.asarray(image),[],set()),groups)

    def test_two_distinct_baselines_separate_a_slanted_heading_from_furigana(self):
        def line(identity,y,width,height):
            x=20
            return Text_Box(identity,.8,[(x,y),(x+width,y-.25*width),
                (x+width,y-.25*width+height),(x,y+height)],'印刷された文字')
        head=line(1,130,190,30)
        body=line(4,253,320,30)
        middle=[line(2,171,220,30),line(3,212,260,30)]
        self.assertTrue(a.heading_above_slanted_rows(head,body,middle))
        self.assertFalse(a.heading_above_slanted_rows(head,body,middle[:1]))
        self.assertFalse(a.heading_above_slanted_rows(line(5,228,120,12),body,middle))

    def setUp(self):
        self.image = Image.new("RGB", (160, 140), "white")

    def propose(self, boxes, image=None):
        image = self.image if image is None else image
        page = PageProvenance("fixture", "/original.png", "1"*64, "2"*64, image_fingerprint(image))
        return a.propose_automatic_units(snapshot_detections(boxes, page), image)

    def assert_partition(self, batch):
        mains = [i for p in batch.proposals for i in p.main_ids]
        annotations = [i for p in batch.proposals for i in p.annotation_ids]
        unassigned = [i for i, _ in batch.unassigned]
        ids = mains + annotations + unassigned
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {r.source_id for r in batch.detections})
        parents = [child for p in batch.proposals for child, _ in p.annotation_parents]
        self.assertEqual(len(parents), len(set(parents)))

    def test_mixed_script_credit_list_accepts_decorative_separators(self):
        from tralens.ocr.types import is_credit_list
        self.assertTrue(is_credit_list('無名 ★李林 & 王明 ★ José Soto ★ Hannah ★ Uma'))
        self.assertTrue(is_credit_list('Aiko • Luis • María'))
        self.assertFalse(is_credit_list('無料です ★ 会員 ★ Maria ★ Hannah'))

    def test_credit_list_near_japanese_heading_is_a_separate_main_line(self):
        heading = box('heading', [16,40,145,60], '支援ありがとうございます', .99)
        names = box('names', [45,28,137,35], 'Åsa * Mei Lin * Pierre * Carlos', .99)
        batch = self.propose([heading, names])
        self.assert_partition(batch)
        self.assertTrue(all('names' not in p.annotation_ids for p in batch.proposals))
        self.assertFalse(any(set(p.main_ids) == {'heading','names'} for p in batch.proposals))

    def test_credit_can_translate_independently_of_an_uncertain_address(self):
        credit = box('credit', [25,25,145,44], '出版社発行', .99)
        url = box('url', [25,47,147,66], 'https://exaωple.jp/', .93)
        batch = self.propose([credit,url])
        self.assert_partition(batch)
        self.assertEqual({tuple(p.main_ids) for p in batch.proposals},{('credit',),('url',)})

    def test_terminal_punctuation_respects_clear_seam_and_reading_order(self):
        import numpy as np
        from tralens.ocr.types import Text_Group
        pixels = np.full((120,100,3),255,np.uint8)
        def col(i,x,word):
            return Text_Box(i,.9,[(x,25),(x+15,25),(x+15,65),(x,65)],word)
        phrase = Text_Group([col(0,65,'勝手に'),col(1,45,'投稿して')],direction='vertical')
        punctuation = Text_Group([col(2,28,'……!?')],direction='vertical')
        groups = [punctuation,phrase]
        by_id = {i:(None,None,i) for i in range(3)}
        joined = a.join_terminal_marks(groups,pixels,[],{},by_id,set())
        self.assertEqual([[b.box_id for b in group.group] for group in joined],[[0,1,2]])
        pixels[:,44] = 0
        self.assertEqual(a.join_terminal_marks(groups,pixels,[],{},by_id,set()),groups)

    def test_faint_parallel_table_rules_split_cells_without_splitting_dialogue(self):
        from tralens.ocr import table_rows
        from tralens.ocr.types import Text_Group
        import numpy as np
        pixels=np.full((150,175,3),245,np.uint8)
        boxes=[Text_Box(i,.8,[(60,y),(115,y+3),(114,y+21),(59,y+18)],'項目') for i,y in enumerate([35,55,75,95])]
        group=Text_Group(boxes,direction='horizontal')
        self.assertEqual(table_rows.split([group],pixels,set()),[group])
        for x in range(pixels.shape[1]):
            for y in [34,54,74,94,114]:
                pixels[y+round(.055*(x-60)),x]=183
        split=table_rows.split([group],pixels,set())
        self.assertEqual([[b.box_id for b in part.group] for part in split],[[0],[1],[2],[3]])
        self.assertEqual(table_rows.split([group],pixels,{1}),[group])
        pixels[:,:59]=245
        self.assertEqual(table_rows.split([group],pixels,set()),[group])

    def test_pair_of_axis_aligned_boxes_on_slanting_rule_continues_beyond_ink(self):
        from tralens.ocr import table_rows
        from tralens.ocr.types import Text_Group
        import numpy as np
        pixels = np.full((140,240,3),250,np.uint8)
        boxes = [Text_Box(i,.9,[(155,y),(210,y),(210,y+14),(155,y+14)],'項目')
                 for i,y in enumerate((52,73))]
        group = Text_Group(boxes,direction='horizontal')
        for x in range(240):
            for y in (28,49,70,91,112):
                pixels[y+round(.09*(x-180)),x] = 188
        pixels[:,174:192] = 70
        self.assertEqual([part.group for part in table_rows.split([group],pixels,set())], [[boxes[0]],[boxes[1]]])
        pixels[:,:155] = 250
        self.assertEqual(table_rows.split([group],pixels,set()),[group])

    def test_interpolated_print_cells_require_bounding_anchors_and_skip_existing_boxes(self):
        from types import SimpleNamespace
        from tralens.ocr import table_rows
        import numpy as np
        pixels = np.full((200,240,3),250,np.uint8)
        pixels[:,144] = 170
        pixels[:,211:214] = 0
        for y in range(19,180,20):
            pixels[y:y+1] = 177
        proposals = [SimpleNamespace(crop_bounds=(144,y+1,208,y+18),member_ids=(i,),
            grouping_method='separate_printed_table_rows') for i,y in enumerate((19,39,59,79,139))]
        blank = list(table_rows.missing_cells(proposals,[],pixels))
        self.assertEqual(len(blank),2)
        claimed = [SimpleNamespace(bbox=(145,100,205,118))]
        self.assertEqual(len(list(table_rows.missing_cells(proposals,claimed,pixels))),1)
        self.assertFalse(list(table_rows.missing_cells(proposals,[],np.full_like(pixels,250))))

    def test_confirmed_readers_keep_one_unit_per_measured_cell(self):
        from tralens.ocr import table_rows
        from tralens.ocr.types import Text_Group
        import numpy as np
        boxes=[Text_Box(i,.9,[(20,y),(70,y),(70,y+14),(20,y+14)],'漢字')
               for i,y in enumerate((30,45,60,75))]
        group=Text_Group(boxes,direction='horizontal')
        groups=table_rows.split([group],np.full((110,120,3),255,np.uint8),set(),confirmed={1,2})
        self.assertEqual([[b.box_id for b in g.group] for g in groups],[[0],[1],[2],[3]])
        self.assertEqual([g.method for g in groups[1:3]],['separate_printed_table_rows']*2)

    def test_corroborated_cells_bind_the_corrected_text_and_keep_original_evidence(self):
        from tralens.ocr.table_rows import corroborated_box
        from tralens.ocr.types import OCREngine
        original = Text_Box(4,.93,[(5,6),(77,9),(77,27),(5,24)],'ベダル')
        corrected = corroborated_box(original,'ペダル','corroborated_printed_voicing_mark',{'hayai':'ペダル'})
        self.assertEqual(corrected.paddle_text,'ペダル')
        self.assertEqual(corrected.selected_engine,OCREngine.HAYAI)
        self.assertEqual(corrected.ocr_metadata['printed_cell_readings']['original'],'ベダル')
        self.assertEqual(original.paddle_text,'ベダル')

    def test_resolving_diacritics_needs_a_second_reader_and_a_unique_known_word(self):
        from tralens.ocr.table_rows import loanword_reading
        known = {'プロフ','ペダル','バスケ'}.__contains__
        self.assertEqual(loanword_reading('ブロフから','プロつから',known),'プロフから')
        self.assertEqual(loanword_reading('ベダル','ペダル',known),'ペダル')
        self.assertIsNone(loanword_reading('プロフから','ブロつから',known))
        self.assertIsNone(loanword_reading('ベダル','メダル',known))
        self.assertIsNone(loanword_reading('ブロフから','プロつです',known))

    def test_stacked_vertical_condition_requires_a_clear_seam_and_continuation(self):
        from tralens.ocr.types import Text_Group
        import numpy as np
        pixels=np.full((120,100,3),255,np.uint8)
        def block(start,y,words):
            boxes=[]
            for index,word in enumerate(words):
                x=60-14*index
                boxes.append(Text_Box(start+index,.9,[(x,y),(x+12,y),(x+12,y+35),(x,y+35)],word))
            return Text_Group(boxes,direction='vertical')
        upper=block(0,8,['この本が','どうであろうと'])
        lower=block(2,50,['私には','関係ない'])
        groups=[upper,lower];by_id={i:(None,None,None) for i in range(4)}
        def join(regions=None):
            return a.stacked_vertical_clauses(groups,pixels,[],regions or {},by_id,set())
        self.assertEqual([box.box_id for box in join()[0].group],[0,1,2,3])
        pixels[46]=0
        self.assertEqual(join(),groups)
        pixels[46]=255
        upper.group[-1].text='どうでしょう。'
        self.assertEqual(join(),groups)
        upper.group[-1].text='先生が'
        by_id.update({1:(None,None,1), 2:(None,None,2)})
        self.assertEqual(join(),groups)
        self.assertEqual(join({1:(42,),2:(38,)}),groups)
        self.assertEqual(join({1:(42,),2:(42,)})[0].method,'stacked_vertical_subject')
        pixels[46]=0
        self.assertEqual(join({1:(42,),2:(42,)}),groups)

    def test_upright_dialogue_and_tilted_kana_have_independent_baselines(self):
        child = Text_Box(4,.99,[(90,20),(109,20),(109,130),(90,130)],'見ていて')
        tilted = Text_Box(2,.79,[(10,21),(47,8),(84,118),(47,131)],'なにこれ')
        self.assertTrue(a.upright_clause_beside_slanted_type(child,tilted))
        tilted.text = '必殺技'
        self.assertFalse(a.upright_clause_beside_slanted_type(child,tilted))
        upright = Text_Box(2,.79,[(10,10),(47,10),(47,130),(10,130)],'なにこれ')
        self.assertFalse(a.upright_clause_beside_slanted_type(child,upright))

    def test_vertical_order_right_to_left_with_tentative_annotation(self):
        image = self.image.copy()
        ImageDraw.Draw(image).ellipse((3, 5, 100, 118), outline="black", width=3)
        batch = self.propose([box("left", (20,30,40,95), "左"), box("right", (45,30,65,95), "漢字"),
                              box("reading", (66,35,74,70), "かんじ")], image)
        self.assertEqual(len(batch.proposals), 1)
        unit = batch.proposals[0]
        self.assertEqual(unit.main_ids, ("right", "left"))
        self.assertEqual(unit.annotation_parents, (("reading", "right"),))
        self.assertEqual(unit.direction, "vertical")
        self.assertFalse(unit.reviewed)
        self.assertEqual(unit.completeness, "unverified_full_utterance")
        self.assertTrue(batch.regions)
        self.assert_partition(batch)

    def test_horizontal_row_fragment_order_and_above_annotation(self):
        batch = self.propose([box("second", (10,50,70,62), "二行"), box("first", (10,30,70,42), "漢字"),
                              box("reading", (15,23,40,28), "かんじ")])
        self.assertEqual(batch.proposals[0].main_ids, ("first", "second"))
        self.assertEqual(batch.proposals[0].annotation_parents, (("reading", "first"),))
        self.assertEqual(batch.proposals[0].direction, "horizontal")
        fragments = self.propose([box("b", (40,20,65,30), "後"), box("a", (10,20,35,30), "前")])
        self.assertEqual(fragments.proposals[0].main_ids, ("a", "b"))
        self.assert_partition(batch)

    def test_punctuated_heading_above_overlapping_kana_title_is_read_first(self):
        from tralens.ocr.types import Text_Group
        # Reproduce the mixed-layout grouper's x-first result on overlapping rows.
        def mixed(boxes, **kwargs):
            return [Text_Group(sorted(boxes,key=lambda b:b.bbox[0]),method='mixed',direction='horizontal')]
        with patch.object(a,'group_manga_boxes',side_effect=mixed):
            batch = self.propose([box(14,(19,38,148,70),"サマーフェスト！",.75),
                                  box(13,(20,28,66,47),"ようこそ!",.77)])
        self.assertEqual(batch.proposals[0].main_ids, (13,14))
        self.assertFalse(batch.proposals[0].annotation_ids)
        self.assertIn('punctuated_horizontal_heading',batch.proposals[0].structural_reasons)

    def test_adjacent_distinct_original_bubbles_never_merge_by_distance(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        draw.ellipse((20,5,55,100), outline="black", width=2)
        draw.ellipse((60,5,95,100), outline="black", width=2)
        batch = self.propose([box(1,(40,25,50,80)), box(2,(65,25,75,80))], image)
        self.assertEqual(len(batch.regions), 2)
        self.assertEqual(len({r[1] for r in batch.regions}), 2)
        self.assertEqual(len(batch.proposals), 2)
        self.assert_partition(batch)

    def test_small_dialogue_sfx_and_dash_only_are_not_size_based_annotations(self):
        batch = self.propose([box("main",(30,15,50,75),"漢字"),
                              box("dialogue",(20,20,26,45),"はい"),
                              box("sfx",(90,80,100,90),"ドン"),
                              box("dash",(51,20,57,50),"ーー")])
        self.assertEqual(batch.coverage["tentative_annotations"], 0)
        self.assertEqual(batch.coverage["main_detections"], 4)
        self.assertTrue(any("missing_kana_and_main_kanji_corroboration" in r.reasons for r in batch.relationships))
        self.assert_partition(batch)

    def test_annotation_placement_cannot_override_distinct_region_evidence(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((15,5,49,105), outline="black", width=1)
        draw.rectangle((50,20,70,80), outline="black", width=1)
        batch = self.propose([box("main",(30,25,45,85),"漢字"),
                              box("reading",(53,30,60,65),"かんじ")], image)
        self.assertEqual(len({r[1] for r in batch.regions}),2)
        self.assertEqual(batch.coverage["tentative_annotations"],0)
        self.assertEqual(batch.coverage["main_detections"],2)
        self.assertTrue(any("annotation_geometry_crosses_distinct_regions" in r.reasons for r in batch.relationships))
        self.assert_partition(batch)

    def test_ambiguous_parents_retained_as_main_without_duplicate_assignment(self):
        batch = self.propose([box("p1",(30,10,50,70),"漢字"), box("p2",(31,12,51,72),"文字"),
                              box("child",(52,20,60,50),"かんじ")])
        relation = next(r for r in batch.relationships if r.source_id == "child")
        self.assertIsNone(relation.parent_id)
        self.assertEqual(relation.possible_parent_ids, ("p1", "p2"))
        self.assertIn("ambiguous_annotation_parents", relation.reasons)
        self.assertEqual(batch.coverage["main_detections"], 3)
        self.assert_partition(batch)

    def test_distant_columns_and_complete_link_anti_bridging(self):
        distant = self.propose([box(1,(10,10,20,90)), box(2,(100,10,110,90))])
        self.assertEqual(len(distant.proposals), 2)
        chain = self.propose([box(i,(5+20*i,10,15+20*i,90)) for i in range(7)])
        self.assertGreater(len(chain.proposals), 1)
        self.assert_partition(chain)

    def test_blank_noisy_readings_and_confidence_do_not_decide_structure(self):
        boxes = [box(1,(20,20,30,85),"",0), box(2,(40,20,50,85),"!?",float("nan"))]
        batch = self.propose(boxes)
        self.assertEqual(batch.coverage["main_detections"], 2)
        self.assertEqual(len(batch.proposals), 1)
        self.assertIn("blank_main_reading", batch.proposals[0].word_reasons)
        other = self.propose([dict(b, score=.99, status="accepted") for b in boxes])
        self.assertEqual([p.proposal_id for p in batch.proposals], [p.proposal_id for p in other.proposals])
        self.assertEqual([p.structural_reasons for p in batch.proposals], [p.structural_reasons for p in other.proposals])
        self.assert_partition(batch)

    def test_invalid_and_clipped_polygons_explicitly_unassigned_and_crop_uncertain(self):
        boxes = [box("valid",(20,20,30,80)), box("clipped",(-5,20,5,60)),
                 dict(box("invalid",(40,20,50,80)), polygon=[[40,20],[50,80],[40,80],[50,20]])]
        batch = self.propose(boxes)
        self.assertEqual(dict(batch.unassigned), {"clipped": "clipped_polygon", "invalid": "invalid_polygon"})
        self.assertFalse(batch.proposals[0].crop_safe)
        self.assertIn("invalid_nonmember_geometry", batch.proposals[0].crop_reasons)
        self.assert_partition(batch)

    def test_rotated_nonmember_intersecting_actual_union_blocks_crop(self):
        boxes = [box("main",(30,10,40,70),"漢字"), box("reading",(41,15,45,45),"かんじ"),
                 dict(box("neighbor",(39,69,47,77)), polygon=[[43,69],[47,73],[43,77],[39,73]])]
        batch = self.propose(boxes)
        unit = next(p for p in batch.proposals if "main" in p.main_ids)
        self.assertFalse(unit.crop_safe)
        self.assertIn("nonmember_polygon_intersects_crop", unit.crop_reasons)
        self.assertIn("punctuation_outside_detections_not_ruled_out", unit.crop_reasons)

    def test_deterministic_ids_order_nonmutation_and_no_review_promotion(self):
        boxes = [box(1,(20,20,30,85),"漢字"), box("1",(40,20,50,85),"文字"),
                 box("r",(51,25,55,55),"もじ")]
        before = copy.deepcopy(boxes)
        a1, a2 = self.propose(boxes), self.propose(list(reversed(boxes)))
        self.assertEqual(a1.proposals, a2.proposals)
        self.assertEqual(a1.relationships, a2.relationships)
        self.assertEqual(boxes, before)
        self.assertFalse(a1.reviewed)
        self.assertTrue(all(not p.reviewed for p in a1.proposals))
        self.assertFalse(any(hasattr(raw, "unit_candidate") for raw in a1.detections))
        self.assert_partition(a1)

    def test_bounds_duplicate_ids_and_image_provenance_fail_without_truncation(self):
        batch = self.propose([box(1,(20,20,30,80)), box(2,(40,20,50,80))])
        with self.assertRaises(ValueError):
            a.propose_automatic_units(batch.detections, self.image, max_detections=1)
        with self.assertRaises(ValueError):
            a.propose_automatic_units(batch.detections + (batch.detections[0],), self.image)
        with self.assertRaises(ValueError):
            a.propose_automatic_units(batch.detections, Image.new("RGB", self.image.size, "black"))

    def test_opt_in_ocr_workflow_preserves_groups_boxes_and_default_return_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"original.png"
            self.image.save(path)
            boxes = [Text_Box(1,.99,[(20,20),(30,20),(30,80),(20,80)],"漢字"),
                     Text_Box(2,.99,[(31,25),(35,25),(35,55),(31,55)],"かんじ")]
            with patch.object(detection, "create_paddle_ocr", side_effect=AssertionError("engine forbidden")):
                ocr = detection.OCR.__new__(detection.OCR)
                ocr.image_path = str(path)
                ocr.predict = Mock(return_value=[boxes])
                legacy = ocr.process_images()
                self.assertFalse(hasattr(ocr, "automatic_unit_proposals"))
                before = copy.deepcopy([(b.paddle_text, b.paddle_poly.tolist(), b.text, b.status) for b in boxes])
                opted = ocr.process_images(propose_units=True)
                self.assertEqual([[b.box_id for b in g.group] for g in opted[0]],
                                 [[b.box_id for b in g.group] for g in legacy[0]])
                self.assertEqual(before, [(b.paddle_text, b.paddle_poly.tolist(), b.text, b.status) for b in boxes])
                self.assertEqual(ocr.automatic_unit_proposals[0].coverage["tentative_annotations"], 1)
                ocr.predict.reset_mock()
                with self.assertRaises(ValueError):
                    ocr.process_images(propose_units=True, media_type=MediaType.OTHER)
                ocr.predict.assert_not_called()

    def test_short_overlapping_annotation_with_blank_ascii_or_kana_reading_uses_original_glyphs(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        for y in (15,35,55,75):
            draw.rectangle((32,y,43,y+11),fill="black")
        for y in (20,25):
            draw.rectangle((50,y,52,y+2),fill="black")
        before = image.tobytes()
        for reading in ("", "a", "かな"):
            with self.subTest(reading=reading):
                batch = self.propose([box("main",(30,10,54,100),"漢字"),
                                      box("short",(49,19,57,29),reading)],image)
                self.assertEqual(batch.proposals[0].annotation_parents,(("short","main"),))
                relation = next(r for r in batch.relationships if r.parent_id == "main")
                self.assertIn("original_small_glyph_scale_and_side_placement",relation.reasons)
                self.assertTrue(relation.image_evidence)
                if reading != "かな":
                    self.assertIn("annotation_wording_corroboration_missing",batch.proposals[0].word_reasons)
                self.assertFalse(batch.reviewed)
                self.assert_partition(batch)
        self.assertEqual(image.tobytes(),before)

    def test_horizontal_short_annotation_overlapping_parent_footprint(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        for x in (20,40,60):
            draw.rectangle((x,40,x+9,49),fill="black")
        for x in (22,27):
            draw.rectangle((x,30,x+2,32),fill="black")
        batch = self.propose([box("main",(15,32,80,54),"字"),box("reading",(21,28,31,36),"?")],image)
        self.assertEqual(batch.proposals[0].annotation_parents,(("reading","main"),))
        self.assert_partition(batch)

    def test_small_dialogue_same_original_glyph_scale_is_not_annotation_even_with_kana(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        for y in (15,35,55,75):
            draw.rectangle((32,y,39,y+9),fill="black")
        for y in (20,35):
            draw.rectangle((50,y,55,y+9),fill="black")
        batch = self.propose([box("main",(30,10,54,100),"漢字"),box("dialogue",(49,19,57,46),"はい")],image)
        self.assertEqual(batch.coverage["tentative_annotations"],0)
        self.assertTrue(any("original_glyph_scale_not_smaller_than_main" in r.reasons for r in batch.relationships))
        self.assert_partition(batch)

    def test_original_small_glyphs_do_not_resolve_two_plausible_parents(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        for y in (15,35,55,75):
            draw.rectangle((32,y,43,y+11),fill="black")
        for y in (20,25):
            draw.rectangle((50,y,52,y+2),fill="black")
        batch = self.propose([box("p1",(30,10,54,100),"字"),box("p2",(31,11,55,101),"文字"),
                              box("reading",(49,19,57,29),"")],image)
        self.assertEqual(batch.coverage["tentative_annotations"],0)
        self.assertTrue(any("ambiguous_annotation_parents" in r.reasons for r in batch.relationships))
        self.assert_partition(batch)

    def test_connected_white_balloon_interiors_do_not_override_original_divider(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((5,5,150,135),outline="black",width=2)
        draw.line((65,7,65,95),fill="black",width=2)  # White connector below divider.
        for x in (38,78):
            for y in (30,50,70):
                draw.rectangle((x,y,x+9,y+9),fill="black")
        batch = self.propose([box("left",(35,25,55,85)),box("right",(75,25,95,85))],image)
        self.assertEqual(len({region[1] for region in batch.regions}),1)
        self.assertEqual(len(batch.proposals),2)
        self.assertTrue(any("original_image_boundary_blocks_column_merge" in r["reasons"] for r in batch.rejected_merges))
        # Legacy helper, without the opt-in guard, retains its previous behavior.
        from types import SimpleNamespace
        plain = [SimpleNamespace(box_id=i,bbox=bounds) for i,bounds in
                 (("left",(35,25,55,85)),("right",(75,25,95,85)))]
        self.assertEqual(len(group_manga_boxes(plain,regions={0:(1,1.),1:(1,1.)})),1)
        self.assert_partition(batch)

    def test_original_panel_boundary_blocks_horizontal_row_merge(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        draw.line((5,49,120,49),fill="black",width=2)
        for x in (15,35,55,75):
            for y in (32,57):
                draw.rectangle((x,y,x+7,y+7),fill="black")
        batch = self.propose([box("above",(10,30,90,42)),box("below",(10,55,90,67))],image)
        self.assertEqual(len(batch.proposals),2)
        self.assertTrue(batch.rejected_merges)
        self.assert_partition(batch)

    def test_blank_noisy_box_cannot_bridge_other_mains_and_cannot_erase_boundary(self):
        for reading in ("", "ASCII!?", "ーー"):
            with self.subTest(reading=reading):
                batch = self.propose([box("left",(10,20,30,100)),box("bridge",(40,20,60,100),reading),
                                      box("right",(70,20,90,100))])
                self.assertFalse(any({"left","right"} <= set(p.main_ids) for p in batch.proposals))
                self.assertTrue(any("unsupported_blank_or_noisy_main_cannot_bridge_group" in r["reasons"]
                                    for r in batch.rejected_merges))
                self.assert_partition(batch)
        image = self.image.copy()
        ImageDraw.Draw(image).line((65,10,65,110),fill="black",width=2)
        batch = self.propose([box("left",(35,20,55,100)),box("bridge",(60,20,80,100),""),
                              box("right",(95,20,115,100))],image)
        self.assertFalse(any({"left","right"} <= set(p.main_ids) for p in batch.proposals))
        self.assert_partition(batch)

    @local_evidence(comparisons=("test-results/crop-isolation-v2/lmgJZ-comparison.json",))
    def test_external_saved_page_pairs_are_evaluation_only_and_remain_candidate_relations(self):
        root = Path(__file__).resolve().parents[2]
        comparison = root/"test-results/crop-isolation-v2/lmgJZ-comparison.json"
        _,image,_,raw = d.load_unit_page(comparison,root)
        before = comparison.read_bytes()
        batch = a.propose_automatic_units(raw,image)
        # External parent associations are evaluation evidence only, never an API input.
        expected = {(8,7),(12,11),(18,17),(21,14),(22,19)}
        candidates = {(r.source_id,parent) for r in batch.relationships for parent in r.possible_parent_ids}
        self.assertTrue(expected <= candidates,expected-candidates)
        self.assertEqual(len(raw),47)
        self.assertEqual(comparison.read_bytes(),before)
        self.assert_partition(batch)
        self.assertFalse(any(set(p.main_ids)&{10,11} and set(p.main_ids)&{14,15} for p in batch.proposals),
                         [(p.main_ids,p.annotation_ids) for p in batch.proposals])


class AutomaticProposalDiagnosticsTests(unittest.TestCase):
    def test_saved_page_cli_original_pixels_coverage_and_new_only_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("RGB",(100,100),"white")
            image.putpixel((25,40),(3,7,11))
            original = root/"original.png"
            image.save(original)
            comparison = root/"page-comparison.json"
            comparison.write_text(json.dumps({"input":str(original), "boxes":[
                box("main",(20,20,30,80),"漢字"), box("r",(31,25,35,55),"かんじ")]}))
            before = comparison.read_bytes()
            with patch.object(detection, "create_paddle_ocr", side_effect=AssertionError("engine forbidden")), \
                 patch.object(d.importlib, "import_module", side_effect=AssertionError("model import forbidden")):
                report = d.run_automatic_proposals([comparison],root/"output")
                self.assertEqual(report["completed_pages"],1)
                self.assertEqual(report["recognition_calls"],0)
                self.assertEqual(report["coverage"]["raw_detections"],2)
                self.assertEqual(report["coverage"]["tentative_annotations"],1)
                entry = report["pages"][0]["units"][0]
                with Image.open(entry["image_paths"][0]) as crop:
                    self.assertEqual(crop.tobytes(),image.crop(entry["proposal"]["crop_bounds"]).tobytes())
                self.assertEqual(d.main(["--automatic-proposals","--comparison",str(comparison),
                                        "--output-dir",str(root/"cli")]),0)
            self.assertEqual(comparison.read_bytes(),before)
            with self.assertRaises(FileExistsError):
                d.run_automatic_proposals([comparison],root/"output")
            with self.assertRaises(ValueError):
                d.run_automatic_proposals([comparison,comparison],root/"duplicates")
            over = d.run_automatic_proposals([comparison],root/"over",max_detections=1)
            self.assertEqual(over["completed_pages"],0)
            self.assertEqual(len(over["page_errors"]),1)
