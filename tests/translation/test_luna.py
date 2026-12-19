import threading
import unittest
from unittest.mock import patch

from tests.translation import test_workflow as fixtures
from tralens.translation import luna
from tralens.devui.server import options, RequestError


class LunaTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.WorkflowTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)

    def flow(self, **kwargs):
        return self.f.run_flow(model=luna.MODEL, run_local_model=True, max_attempts=1, **kwargs)

    def test_identified_latin_lettering_needs_no_isolated_rewrite(self):
        def review(ocr, source, **extra):
            decision = dict(source=source, english='', category='already_english')
            return luna.needs_detail(dict(ocr=ocr, **extra), decision)
        self.assertFalse(review('ZOOoM', 'ZOOOM!!'))
        self.assertFalse(review('Jane Doe · A. Smith', 'Jane Doe * A. Smith'))
        self.assertTrue(review('ZOOoM','BOOM!'))
        self.assertTrue(review('Zoom','Zoom',conflicting_readings=['Zoon']))
        self.assertTrue(review('LS','ls'))
        for mixed in ('Open の', 'Open 门', 'Open 문'):
            self.assertTrue(review(mixed, mixed))

    def test_overlapping_marks_need_an_independently_read_character(self):
        self.assertTrue(luna.supported_mark('ㅋㅋ', ['ᄏᄏ']))
        self.assertFalse(luna.supported_mark('ㅋㅋ', ['ㅎㅎ']))
        self.assertTrue(luna.supported_mark('𠮷', ['𠮷']))
        self.assertFalse(luna.supported_mark('𠮷', ['吉']))
        self.assertFalse(luna.supported_mark('っ',['っ2','フハ','フフ','フ']))
        self.assertFalse(luna.supported_mark('つん',['っ2','フハ','フフ','フ']))
        self.assertTrue(luna.supported_mark('コツッ',['?','こつ','…','し']))
        self.assertTrue(luna.supported_mark('ッ',['!','っ！','フ','く']))

    def test_page_batches_bound_replacement_and_abstention(self):
        decisions = {i: dict(id=i, source='こんにちは', english='Hello' if i == 0 else '',
                             reason='dialogue' if i == 0 else 'duplicate') for i in range(2)}
        with patch.object(luna, 'decide', return_value=decisions) as model:
            state = self.flow(related_pages=(self.f.image,))
        self.assertEqual(state['unit_status_counts'], {'preview': 1, 'abstained': 1})
        self.assertEqual(state['attempts'], 1)
        self.assertEqual(model.call_args.kwargs['image'], self.f.image)
        self.assertEqual(model.call_args.kwargs['related'], (self.f.image,))
        self.assertEqual(len(model.call_args.args[0]), 2)

    def test_korean_usage_cue_is_bound_to_its_target(self):
        rows = [dict(id=4, ocr="반드시 기억하자."), dict(id=9, ocr="오늘은 추워.")]
        with patch.object(luna.frontier, 'infer', return_value={'regions': []}) as model:
            luna.decide(rows, language="Korean")
        prompt = model.call_args.args[2]
        self.assertIn("For target ID 4: A final -자", prompt)
        self.assertNotIn("For target ID 9:", prompt)

    def test_korean_addresses_are_reread_only_with_numbered_images(self):
        rows = [dict(id=i,box=[0,0,44,16],ocr=s) for i,s in enumerate(
            ('지수, 왔니?', '정민, 반가워!', '유진?!', '날씨가 좋다.'))]
        with patch.object(luna.frontier, 'infer', return_value={'regions': []}) as model:
            luna.decide(rows, language='Korean', image=self.f.image, atlas=True)
            prompt = model.call_args.args[2]
            self.assertNotIn('정민', prompt)
            self.assertIn('날씨가 좋다.', prompt)
            self.assertEqual(rows[1]['ocr'], '정민, 반가워!')
            luna.decide(rows[:1], language='Korean', image=self.f.image, atlas=True)
            self.assertIn('지수',model.call_args.args[2])
            luna.decide(rows, language='Korean')
            self.assertIn('정민',model.call_args.args[2])

    def test_malformed_or_duplicate_regions_do_not_invalidate_siblings(self):
        def decision(i):
            return dict(id=i, source='文字', english='Text', reason='legible', category='translation')
        rows = [dict(id=i, ocr='文字') for i in range(4)]
        reply = [decision(1), decision(0), decision(0), decision(19),
                 {**decision(2), 'category': 'duplicate'}, None, decision(True)]
        with patch.object(luna.frontier, 'infer', return_value={'regions': reply}):
            self.assertEqual(luna.decide(rows), {1: decision(1)})

    def test_retry_only_missing_region_and_do_not_append_it_to_reading_order(self):
        def decision(i):
            return {i: dict(id=i, source='文字', english='Text', reason='legible', category='translation')}
        with patch('tralens.translation.discovery.propose', return_value=[]), \
                patch.object(luna, 'decide', side_effect=[decision(1), decision(0)]) as model:
            state = self.f.run_flow(model=luna.MODEL, run_local_model=True, luna_mode='page', max_attempts=3)
        self.assertEqual(state['unit_status_counts'], {'preview': 2})
        self.assertEqual([r['id'] for r in model.call_args.args[0]], [0])
        self.assertEqual([r['attempts_started'] for r in state['units']], [2, 1])
        self.assertTrue(all('luna_page_order' not in r for r in state['units']))

    def test_isolated_uses_no_images_and_respects_region_budget(self):
        with patch.object(luna, 'decide', return_value={0: dict(id=0, source='こんにちは',
                english='Hello', reason='dialogue')}) as model:
            state = self.flow(luna_mode='isolated')
        self.assertEqual(state['unit_status_counts'], {'preview': 1, 'budget_exhausted': 1})
        self.assertIsNone(model.call_args.kwargs['image'])

    def test_reviewed_mode_rechecks_only_declined_targets(self):
        def decide(rows, **kwargs):
            return {r['id']: dict(id=r['id'], source='かな', reason='reading',
                    english='Boom!' if kwargs.get('panel') or r['id'] == 0 else '') for r in rows}
        with patch('tralens.translation.discovery.propose', return_value=[]), patch.object(luna, 'decide', side_effect=decide) as model:
            state = self.f.run_flow(model="gpt-6.2-sol", run_local_model=True, max_attempts=3)
        self.assertTrue(all(call.kwargs["model"] == "gpt-6.2-sol" for call in model.call_args_list))
        self.assertTrue(all(row["result"]["model"] == "gpt-6.2-sol" for row in state["units"]))
        self.assertEqual(state['unit_status_counts'], {'preview': 2})
        self.assertEqual(state['attempts'], 3)
        self.assertTrue(model.call_args_list[0].kwargs['atlas'])
        self.assertTrue(model.call_args_list[1].kwargs['panel'])
        self.assertEqual(len(model.call_args_list[1].args[0]), 1)

    def test_overlapping_reviews_keep_request_ids_and_isolate_failures(self):
        both_started = threading.Barrier(2, timeout=5)

        def decide(rows, *, panel, **kwargs):
            if not panel:
                return {r['id']: dict(id=r['id'], source='かな', reason='uncertain', english='') for r in rows}
            self.assertEqual(len(rows), 1)
            both_started.wait()
            if rows[0]['id'] == 0:
                raise RuntimeError('first panel failed')
            return {1: dict(id=1, source='かな', reason='legible', english='Boom!')}

        with patch('tralens.translation.discovery.propose', return_value=[]), patch.object(luna, 'decide', side_effect=decide):
            state = self.f.run_flow(model=luna.MODEL, run_local_model=True, max_attempts=4)
        self.assertEqual(state['attempts'], 4)
        first, second = state['units']
        self.assertEqual((first['status'], first['luna_call'], first['luna_review_error']),
                         ('abstained', 2, 'first panel failed'))
        self.assertEqual((second['status'], second['luna_call']), ('preview', 4))
        self.assertEqual([u['attempts_started'] for u in state['units']], [2, 2])

    def test_only_first_pending_review_can_take_the_last_attempt(self):
        def decide(rows, *, panel, **kwargs):
            return {r['id']: dict(id=r['id'], source='かな', reason='reading', english='Boom!' if panel else '')
                    for r in rows}
        with patch('tralens.translation.discovery.propose', return_value=[]), patch.object(luna, 'decide', side_effect=decide):
            state = self.f.run_flow(model=luna.MODEL, run_local_model=True, max_attempts=3)
        self.assertEqual(state['attempts'], 3)
        self.assertEqual([(u['status'], u['attempts_started']) for u in state['units']],
                         [('preview', 2), ('abstained', 1)])

    def test_discovered_regions_join_translation_and_duplicate_boxes_are_skipped(self):
        rows = [dict(box=box, source='ドン', english='Boom!', landmark='test panel')
                for box in ([145,180,245,660], [310,870,530,990], [310,870,530,990])]
        def decide(regions, **kwargs):
            return {r['id']: dict(id=r['id'], source=r['ocr'], english='Boom!', reason='test')
                    for r in regions}
        with patch('tralens.translation.discovery.propose',return_value=rows), patch.object(luna,'decide',side_effect=decide):
            state = self.f.run_flow(model=luna.MODEL, run_local_model=True, max_attempts=2,
                                    translation_policy='coverage-first')
        self.assertEqual(state['status'], 'complete', state['error'])
        report = state['frontier_discovery']
        self.assertEqual(len(report['added_ids']),1)
        self.assertEqual(report['skipped'],[[0,'already_covered'],[2,'already_covered']])
        self.assertEqual(state['attempts'],2)
        identity = report['added_ids'][0]
        record = next(r for r in state['units'] if identity in r['unit']['member_ids'])
        self.assertEqual(record['status'],'preview')

    def test_unread_crop_sheet_binds_only_unique_requested_ids(self):
        from tralens.translation import discovery
        rows = [dict(id=i,box=(10,12,32,60),magnify=True) for i in (2,5)]
        read = [{'id':2,'source':'グイ'},{'id':5,'source':'入'},{'id':5,'source':'人'},
                {'id':400,'source':'犬'}]
        def infer(tmp,model,prompt,paths,schema,timeout):
            self.assertEqual(len(paths),3)
            self.assertTrue(paths[-1].is_file())
            self.assertIn('reread',schema['required'])
            return {'regions':[],'reread':read}
        with patch.object(discovery.frontier,'infer',side_effect=infer):
            result = discovery.propose(self.f.image,[],luna.MODEL,30,unread=rows)
        self.assertEqual([(r['empty_id'],r['source']) for r in result],[(2,'グイ')])

    def test_mask_suggestions_share_the_page_scan_and_require_a_reading(self):
        import numpy as np
        from tralens.translation import discovery
        probability = np.zeros((130, 180), np.uint8)
        for x in (66, 74, 82):
            probability[30:47, x:x+4] = 255
            probability[77:94, x:x+4] = 255

        def infer(tmp, model, prompt, paths, schema, timeout):
            self.assertEqual(len(paths), 3)
            ids = schema['properties']['reread']['items']['properties']['id']['enum']
            self.assertEqual(len(ids), 2)
            self.assertTrue(set(ids).isdisjoint(b.box_id for b in self.f.boxes))
            return {'regions': [], 'reread': [dict(id=ids[0], source='メモ'), dict(id=ids[1], source='→')]}

        with patch.object(discovery.frontier, 'infer', side_effect=infer) as call:
            report = discovery.extend(self.f.engine, self.f.image, (180,130), luna.MODEL, 30,
                                      mask_for_reading=lambda: probability)
        call.assert_called_once()
        self.assertEqual(report['skipped'], [[1, 'no_japanese_reading']])
        self.assertEqual(len(report['added_ids']), 1)
        *kept, note = self.f.engine.raw_detections[0]
        self.assertEqual(kept, self.f.boxes)
        self.assertEqual(note.bbox, (66,30,85,46))
        self.assertEqual(note.selected_text, 'メモ')
        self.assertTrue(note.ocr_metadata['frontier_discovery']['proposal']['mask_crop'])

    def test_mask_candidates_respect_existing_ink_scale_and_confidence(self):
        from types import SimpleNamespace
        import numpy as np
        from tralens.translation.discovery import uncovered_notes
        signal = np.zeros((100,1024), np.uint8)
        for x in (20,28,36):
            signal[30:50, x:x+4] = 255
        signal[15:43, 100:125] = 255  # A single solid shape
        signal[60:] = signal[:40] // 2
        mark = SimpleNamespace(bbox=(34,39,38,44), selected_text='→')
        self.assertEqual(uncovered_notes(signal, [mark]), [(20,30,39,49)])
        self.assertEqual(uncovered_notes(np.repeat(np.repeat(signal, 2, 0), 2, 1), []), [(40,60,79,99)])
        mark.selected_text = '字'
        self.assertEqual(uncovered_notes(signal, [mark]), [])
        mark.selected_text, mark.bbox = '', (14,27,38,50)
        self.assertEqual(uncovered_notes(signal, [mark]), [])

    def test_missing_mask_keeps_normal_discovery_and_repeats_do_not_read_it(self):
        from tralens.translation import discovery
        with patch.object(discovery,'propose',return_value=[]) as scan:
            def missing():
                raise OSError('no mask')
            for mask in (missing, lambda: None):
                discovery.extend(self.f.engine, self.f.image, (180,130), luna.MODEL, 30, mask_for_reading=mask)
                self.assertNotIn('unread', scan.call_args.kwargs)
            discovery.extend(self.f.engine, self.f.image, (180,130), luna.MODEL, 30,
                             repeated=['あ'], mask_for_reading=lambda: self.fail('rechecked mask'))
            self.assertEqual(scan.call_count, 3)

    def test_blank_outline_can_be_read_without_duplicate_membership(self):
        from PIL import Image
        from tralens.ocr.types import Text_Box
        from tralens.translation import discovery
        old, kept = self.f.boxes
        empty = Text_Box(old.box_id,0,old.poly,'')
        self.f.engine.raw_detections = [[empty,kept]]
        with Image.open(self.f.image) as im:
            size = im.size
        coords = [round(v*1000/size[i%2]) for i,v in enumerate(empty.bbox)]
        row = dict(source='パタン',english='Clack!',box=coords,landmark='door')
        with patch.object(discovery,'propose',return_value=[row,row]) as scan:
            report = discovery.extend(self.f.engine,self.f.image,size,luna.MODEL,30)
        self.assertEqual(scan.call_args.args[1],[kept.paddle_poly.tolist()])
        self.assertEqual(report['recovered_ids'],[empty.box_id])
        self.assertEqual(report['skipped'],[[1,'already_covered']])
        unchanged,recovered = self.f.engine.raw_detections[0]
        self.assertIs(unchanged,kept)
        self.assertNotEqual(recovered.box_id,empty.box_id)
        self.assertEqual(recovered.ocr_metadata['empty_detection']['text'],'')
        self.assertEqual(recovered.paddle_text,'パタン')

    def test_overlapping_unread_and_weak_reading_form_one_sign_only_after_visual_read(self):
        from types import SimpleNamespace
        from tralens.ocr.types import Text_Box
        from tralens.translation import discovery
        def rect(identity,x,reading,confidence):
            return Text_Box(identity,confidence,[(x,20),(x+19,20),(x+19,40),(x,40)],reading)
        blank,weak = rect(1,18,'',0),rect(2,10,'力',.7)
        weak.reason = 'neighbor_overlap'
        engine = SimpleNamespace(raw_detections=[[blank,weak]])
        def scan(image,polygons,model,timeout,*,unread):
            self.assertEqual(unread[0]['box'],(10,20,37,40))
            return [dict(empty_id=1,source='案内図',box=[100,200,380,410])]
        with patch.object(discovery,'propose',side_effect=scan), patch('tralens.ocr.automatic_units.propose_page_from_boxes'):
            discovery.extend(engine,self.f.image,(100,100),luna.MODEL,30)
        recovered, = engine.raw_detections[0]
        self.assertEqual(recovered.selected_text,'案内図')
        self.assertEqual(recovered.ocr_metadata['overlapping_detection']['source_id'],2)
        self.assertIsNone(discovery._overlapping_label(blank,[blank,weak,rect(3,36,'口',1)]))
        weak.paddle_confidence=.96
        self.assertIsNone(discovery._overlapping_label(blank,[blank,weak]))

    def test_overlapping_ends_of_one_word_can_share_a_visual_reread(self):
        from tralens.ocr.types import Text_Box
        from tralens.translation.discovery import _overlapping_label

        for vertical in (False, True):
            def box(identity, x, y, width, height, text):
                points = [(x,y),(x+width,y),(x+width,y+height),(x,y+height)]
                if vertical:
                    points = [(b,a) for a,b in points]
                result = Text_Box(identity,.4,points,text)
                result.reason = 'neighbor_overlap'
                return result
            line = box(1,10,10,100,32,'さら')
            end = box(2,95,12,50,30,'')
            expected = (10,10,42,145) if vertical else (10,10,145,42)
            self.assertEqual(_overlapping_label(end,[line,end]),(line,expected))
            for separate in (box(2,107,12,50,30,''),box(2,95,32,50,30,''),box(2,92,12,20,56,'')):
                self.assertIsNone(_overlapping_label(separate,[line,separate]))

    def test_repeated_beats_can_share_a_corner_but_not_a_center_or_another_word(self):
        from types import SimpleNamespace
        from tralens.translation import discovery
        engine = SimpleNamespace(raw_detections=[[]])
        def glyph(word,x):
            return {'source':word,'english':'beat','box':[x,10,x+100,110],'landmark':'strip'}
        proposals = [glyph('パ',10),glyph('パ',80),glyph('パ',240),glyph('パ',400),
                     glyph('パ',82),glyph('タン',470)]
        with patch.object(discovery,'propose',return_value=proposals), patch('tralens.ocr.automatic_units.propose_page_from_boxes'):
            report = discovery.extend(engine,self.f.image,(1000,1000),luna.MODEL,30)
        self.assertEqual(len(report['added_ids']),4)
        self.assertEqual(report['skipped'],[[4,'already_covered'],[5,'already_covered']])

    def test_a_wide_effect_can_overlap_the_edge_of_a_distinct_phrase(self):
        from types import SimpleNamespace
        from tralens.translation import discovery
        for text, expected in [('まさか', 2), ('どーん', 1), ('どー', 1), ('あ', 1)]:
            engine = SimpleNamespace(raw_detections=[[]])
            proposals = [dict(source='どーん', box=[50,50,730,220]),
                         dict(source=text, box=[510,200,705,260])]
            with patch.object(discovery,'propose',return_value=proposals), patch('tralens.ocr.automatic_units.propose_page_from_boxes'):
                report = discovery.extend(engine,self.f.image,(1000,1000),luna.MODEL,30)
            self.assertEqual(len(report['added_ids']),expected)

    def test_only_a_whole_kana_reread_can_replace_an_incomplete_outline(self):
        from types import SimpleNamespace
        from tralens.ocr.types import Text_Box
        from tralens.translation import discovery
        for answer in ('H', 'ド', 'ドンッ'):
            mark = Text_Box(8,.61,[[12,12],[52,12],[52,51],[12,51]],'H')
            mark.ocr_metadata['outlined_candidate'] = [10,10,111,50]
            engine = SimpleNamespace(raw_detections=[[mark]])
            with patch.object(discovery.frontier,'infer',return_value={
                    'regions':[], 'reread':[dict(id=8,source=answer)]}) as infer, \
                    patch('tralens.ocr.automatic_units.propose_page_from_boxes'):
                from PIL import Image
                with Image.open(self.f.image) as img:
                    report = discovery.extend(engine,self.f.image,img.size,luna.MODEL,30)
            infer.assert_called_once()
            result, = engine.raw_detections[0]
            if answer == 'ドンッ':
                self.assertEqual(result.text,answer)
                self.assertEqual(report['recovered_ids'],[8])
                self.assertEqual(result.ocr_metadata['outlined_run']['polygon'],mark.poly.tolist())
                self.assertEqual(result.bbox[2],111)
            else:
                self.assertIs(result,mark)

    def test_second_scan_for_repeated_ink_reserves_the_translation_call(self):
        def scan(*args, **kwargs):
            if kwargs.get('repeated'):
                return {'proposed':2,'added_ids':[12]}
            return {'proposed':5,'added_ids':[8,9,10,11],'repeated_kana':['ド']}
        def word(rows, **_):
            return {r['id']:dict(id=r['id'],source='こんにちは',english='Hi',reason='dialogue') for r in rows}
        for budget,expected in ((2,1),(3,2)):
            with patch('tralens.translation.discovery.extend', side_effect=scan) as detector, patch.object(luna,'decide',side_effect=word):
                state = self.f.run_flow(name='repeated-'+str(budget),model=luna.MODEL,
                    luna_mode='page',run_local_model=True,max_attempts=budget)
            self.assertEqual(detector.call_count,expected)
            self.assertEqual(state['attempts'],budget)
            self.assertEqual(state['unit_status_counts'],{'preview':2})
            if expected==2:
                self.assertEqual(state['frontier_discovery']['proposed'],7)
                self.assertEqual(state['frontier_discovery']['added_ids'],[8,9,10,11,12])

    def test_viewer_context_requires_safe_saved_job_ids_and_visual_mode(self):
        for bad in [{'related_jobs': ['../private']}, {'related_jobs': ['a'*32], 'luna_mode': 'isolated'}]:
            with self.assertRaises(RequestError):
                options(dict(mode='translate', translation_model=luna.MODEL, **bad), render_enabled=True)
