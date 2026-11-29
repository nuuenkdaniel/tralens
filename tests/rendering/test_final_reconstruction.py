"""Removal-only reconstruction must retain binding, budgets and prior edits."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image,ImageDraw

from tralens.rendering import aggressive,natural as n,replacement,reconstruction as rec
from .font_fixture import synthetic_font


class FinalReconstruction(unittest.TestCase):
    def setUp(self):
        pixels=np.full((180,240,3),180,np.uint8)
        pixels[:]=np.arange(240,dtype=np.uint8)[None,:,None]%20+170
        self.image=Image.fromarray(pixels)
        ImageDraw.Draw(self.image).rectangle((96,64,108,112),fill='black')
        self.raw=[{'source_id':1,'polygon':[[90,60],[114,60],[114,116],[90,116]]}]
        self.rows=[{'unit_id':'one','status':'skipped','reason_code':'replacement_layout_confidence',
            'binding':{'member_ids':[1],'request_revision':'a'*64,'text':'Exact words.'}}]
        self.source={'size':list(self.image.size),'sha256':'f'*64}
        self.probability=np.zeros((180,240),np.uint8);self.probability[64:113,96:109]=220
        self.font=synthetic_font();self.coverage=n.font_coverage(self.font)
        self.style={'min_size':16,'max_size':26,'outline':0}

    def test_outlined_effect_recovers_dark_flat_and_shaded_art(self):
        from tralens.rendering.visible_translations import outlined_color_plate

        y, x = np.indices((80, 100))
        source = (y > 22) & (y < 54) & (x > 27) & (x < 60)
        protected = (x == 36) & source
        for background in (np.full_like(x, 52), 20 + x // 2 + y // 3):
            clean = np.stack([background, background + 8, background + 18], axis=-1).astype(np.uint8)
            crop = clean.copy()
            crop[30:46, 37:49] = 238
            crop[33:43, 40:46] = [223, 45, 63]
            plate, commit, _ = outlined_color_plate(crop, source, np.zeros_like(source))
            self.assertTrue(commit[30:46, 37:49].all())
            error = np.abs(plate[commit].astype(int) - clean[commit])
            self.assertLessEqual(error.max(), 1)
            _, limited, _ = outlined_color_plate(crop, source, protected)
            self.assertFalse((limited & protected).any())

    def test_short_gap_uses_matching_neighbors_and_respects_junctions(self):
        mask = np.zeros((35, 45), bool)
        mask[17, 22] = True
        for conflicting, blocked, expected in ((False, False, 80), (True, False, 115), (False, True, 115)):
            art = np.full((*mask.shape, 3), 80, np.uint8)
            art[mask] = 0
            if conflicting:
                art[17, :22] = art[17, 23:] = 180
            protected = mask.copy() if blocked else np.zeros_like(mask)
            candidate = art.copy()
            candidate[mask] = 115
            aggressive.restore_thin_gaps(art, mask, protected, candidate)
            np.testing.assert_array_equal(candidate[~mask], art[~mask])
            self.assertTrue((candidate[mask] == expected).all())

    def test_soft_shadow_keeps_part_of_the_classical_estimate(self):
        art = np.full((35, 45, 3), 210, np.uint8)
        art[15, 23] = 175  # An off-axis shadow near a narrow gap.
        mask = np.zeros(art.shape[:2], bool)
        mask[17, 22] = True
        art[mask] = 10
        candidate = art.copy()
        candidate[mask] = 186
        aggressive.restore_thin_gaps(art, mask, np.zeros_like(mask), candidate)
        self.assertTrue((candidate[mask] == 198).all())

    def test_single_inscription_dilation_preserves_adjacent_sign_frame(self):
        from tralens.rendering import preparation, source_support
        image = np.full((80, 100, 3), 255, np.uint8)
        own = np.zeros(image.shape[:2], bool)
        own[12:60, 23:72] = True
        image[10:65, 24:26] = 25  # A frame entering the detector polygon.
        image[28:39, 28:31] = 10
        blocked = np.zeros_like(own)
        blocked[32,30] = True
        core, border = source_support.isolated_printed_strokes(image, own, blocked)
        self.assertTrue(core[32,29])
        self.assertFalse(core[32,30])
        for pad in (2,3):
            mask = preparation.dilate(core, pad) & ~border & ~blocked
            self.assertFalse(mask[:,24:26].any())

    def test_gradient_fill_requires_consistent_surrounding_color(self):
        y, x = np.indices((40, 80))
        clean = np.stack((80+x, 100+y, 180-x), axis=-1).astype(np.uint8)
        mask = (x > 15) & (x < 60) & (y > 8) & (y < 27)
        source = clean.copy()
        source[mask] = 0
        protected = np.zeros_like(mask)
        result, method = aggressive.cheap(source, mask, protected)
        self.assertEqual(method, 'measured_gradient_fill')
        np.testing.assert_array_equal(result, clean)
        for blocked, disturbed in ((True, False), (False, True)):
            protected[10, 15] = blocked
            if disturbed:
                source[10, 15] = 0
            result, method = aggressive.cheap(source, mask, protected)
            self.assertNotEqual(method, 'measured_gradient_fill')
            np.testing.assert_array_equal(result[~mask], source[~mask])

    def test_telea_keeps_exact_local_paper_color_on_two_tone_panel(self):
        y, x = np.indices((48, 80))
        clean = np.where((x < 40)[:, :, None], [92, 150, 101], [195, 110, 52]).astype(np.uint8)
        mask = (y == 20) & (x > 10) & (x < 70)
        source = clean.copy()
        source[mask] = 0
        result, method = aggressive.cheap(source, mask, np.zeros_like(mask))
        self.assertEqual(method, 'classical_telea_unverified')
        verified = mask & (abs(x - 40) > 2)
        np.testing.assert_array_equal(result[verified], clean[verified])
        np.testing.assert_array_equal(result[~mask], source[~mask])

    def test_broken_rule_restored_only_with_matching_flanks(self):
        clean = np.full((31, 60, 3), 190, np.uint8)
        clean[15] = [25, 50, 80]
        mask = np.zeros(clean.shape[:2], bool)
        mask[8:23, 29:31] = True
        protected = np.zeros_like(mask)
        crop = clean.copy()
        crop[mask] = 0
        self.assertTrue(aggressive.repeated_row_donors(crop, mask, protected, 8)[15, 29])
        result, _ = aggressive.cheap(crop, mask, protected)
        np.testing.assert_array_equal(result[15, 29], clean[15, 29])
        np.testing.assert_array_equal(result[~mask], crop[~mask])
        white_paper = np.where(crop == 190, 255, crop).astype(np.uint8)
        # A broader OCR mask includes enough white paper to choose the dominant fill.
        broad = mask.copy()
        broad[5:26, 28:33] = True
        restored, method = aggressive.cheap(white_paper, broad, protected)
        self.assertEqual(method, "dominant_surface_fill")
        np.testing.assert_array_equal(restored[15, 30], clean[15, 30])
        vertical, _ = aggressive.cheap(white_paper.transpose(1, 0, 2), broad.T, protected.T)
        np.testing.assert_array_equal(vertical.transpose(1, 0, 2), restored)
        protected[15, 21] = True
        self.assertFalse(aggressive.repeated_row_donors(crop, mask, protected, 8)[15, 29])
        protected[:] = False
        crop[15, 37] = 190
        self.assertFalse(aggressive.repeated_row_donors(crop, mask, protected, 8)[15, 29])

    def test_light_print_on_midtone_panel_respects_border_and_reserved_pixels(self):
        crop = np.full((80,160,3),255,np.uint8)
        crop[5:75,5:150] = 25
        crop[7:73,7:148] = 170
        own = np.zeros(crop.shape[:2],bool)
        own[20:54,20:137] = True
        for x in range(25,130,15):
            crop[23:45,x:x+6] = 255
        blocked = np.zeros_like(own)
        blocked[20:52,21:28] = True
        ink,field,tone = replacement.light_printed_surface(crop,own,blocked)
        self.assertEqual(tone,170)
        self.assertFalse(np.any(ink & blocked))
        self.assertFalse(field[:,5].any())
        self.assertTrue(ink[28,42])
        self.assertIsNone(replacement.light_printed_surface(np.full_like(crop,170),own,blocked))

    def test_caption_strip_preserves_art_and_uses_available_horizontal_space(self):
        crop = np.full((92, 370, 3), [245,223,201], np.uint8)
        own = np.zeros(crop.shape[:2], bool)
        own[28:51,70:270] = True
        for x in range(74, 268, 10):
            crop[30:47,x:x+4] = [40,20,10]
        crop[52:,260:265] = 10
        protected = np.zeros_like(own)
        protected[:,:50] = True
        args = (crop,own,protected,'A new chapter',self.font,self.coverage,self.style)
        ink,tone,tile,(x,y),proof = replacement.flat_caption(*args)
        self.assertTrue(np.array_equal(tone,[245,223,201]))
        self.assertTrue(np.array_equal(ink,crop[:,:,0]==40))
        self.assertFalse(protected[y:y+tile.height,x:x+tile.width][np.asarray(tile.getchannel('A'))>0].any())
        self.assertEqual(proof['draw_text'],'A new chapter')
        crop[:,70:270] = [40,20,10]
        self.assertIsNone(replacement.flat_caption(*args))

    def test_multiline_sign_uses_only_the_connected_paper(self):
        paper = np.zeros((170, 190), bool)
        paper[12:155, 17:174] = True
        paper[50:95, 155:] = False
        target = 'Library hours\nWeekdays\n9 to 4'
        with patch.object(replacement, 'patch_layout', side_effect=ValueError('no rectangle')):
            tile, (x, y), proof = replacement.printed_surface_layout(target, self.font, self.coverage,
                (30, 25, 145, 136), paper, self.style)
        ink = np.asarray(tile.getchannel('A')) != 0
        self.assertTrue(ink.any())
        self.assertTrue(paper[y:y+tile.height, x:x+tile.width][ink].all())
        self.assertEqual(proof['original_text'], target)
        self.assertGreaterEqual(proof['size'], self.style['min_size'])

    def finish(self,backend,*,budget=None,erase=None,clean=None):
        blank=np.zeros((180,240),bool)
        with patch.object(replacement,'patch_layout',side_effect=ValueError('no room')), \
                patch.object(aggressive,'cheap',side_effect=lambda crop,*_:(crop.copy(),'classical_telea_unverified')):
            return replacement.finish(self.image,self.raw,self.rows,clean or self.image.copy(),
                Image.new('RGBA',self.image.size),blank if erase is None else erase,blank,
                self.font,self.coverage,self.style,probability=self.probability,source=self.source,
                backend=backend,budget=budget)

    def test_fresh_request_excludes_prior_edits_and_preserves_source_without_layout(self):
        old=np.zeros((180,240),bool);old[83:87,100:104]=True
        before=np.asarray(self.image).copy();before[old]=[20,30,40]
        calls=[]
        def reconstruct(request,crop,inference,commit,protected,**kwargs):
            rec.validate(request,crop,inference,commit,protected)
            calls.append((request,crop.copy(),commit.copy(),protected.copy()))
            self.assertFalse((commit&protected).any())
            return {'request_revision':request['revision'],'pixels':np.full_like(crop,150)}
        backend=SimpleNamespace(config={},reconstruct=Mock(side_effect=reconstruct))
        rows,clean,text,_,erase,_,artifacts,summary=self.finish(backend,erase=old,clean=Image.fromarray(before))
        self.assertEqual(summary['learned_calls'],1);self.assertEqual(summary['selected_learned'],0)
        self.assertEqual(rows[0]['status'],'skipped');self.assertIsNone(text.getbbox())
        self.assertTrue(np.array_equal(np.asarray(clean),before))
        self.assertTrue(np.array_equal(np.asarray(clean)[~erase],before[~erase]))
        request,crop,commit,protected=calls[0]
        x,y,r,b=request['bounds']
        self.assertTrue(np.array_equal(crop,np.asarray(self.image)[y:b,x:r]))
        self.assertEqual(json.loads(artifacts['recovery-final-000-request.json']),request)
        self.assertFalse(np.any(erase & ~old))
        self.assertTrue(np.array_equal(np.asarray(artifacts['recovery-final-000-protected-mask.png'])!=0,protected))

    def test_backend_failure_and_exhausted_budget_preserve_unplaced_source(self):
        backend=SimpleNamespace(config={},reconstruct=Mock(side_effect=TimeoutError('worker stopped')))
        result=self.finish(backend)
        self.assertEqual(result[-1]['learned_failures'],1)
        self.assertEqual(result[0][0]['removal_fallback']['method'],'local_surface_occlusion')
        self.assertTrue(np.array_equal(result[1],self.image))
        backend.reconstruct.reset_mock()
        result=self.finish(backend,budget=rec.Budget(maximum_calls=0))
        backend.reconstruct.assert_not_called()
        self.assertEqual(result[-1]['removed'],0)
        self.assertEqual(result[-1]['learned_calls'],0)

    def test_neighbor_text_is_hidden_at_native_origin_but_never_committed(self):
        self.raw.append({'source_id':2,'polygon':[[122,65],[138,65],[138,114],[122,114]]})
        self.probability[70:110,126:134]=220
        ImageDraw.Draw(self.image).rectangle((126,70,133,109),fill='black')
        calls=[]
        def reconstruct(request,crop,inference,commit,protected,**kwargs):
            rec.validate(request,crop,inference,commit,protected)
            x,y,r,b=request['bounds'];self.assertGreater(min(x,y),0)
            neighbor=(slice(70-y,110-y),slice(126-x,134-x))
            self.assertTrue(inference[neighbor].all())
            self.assertTrue(protected[neighbor].all())
            self.assertFalse(commit[neighbor].any())
            self.assertTrue(np.array_equal(crop,np.asarray(self.image)[y:b,x:r]))
            calls.append(inference.copy())
            return {'request_revision':request['revision'],'pixels':np.full_like(crop,150)}
        backend=SimpleNamespace(config={},reconstruct=Mock(side_effect=reconstruct))
        _,clean,_,_,erase,_,artifacts,_=self.finish(backend)
        self.assertEqual(len(calls),1)
        self.assertTrue(np.array_equal(np.asarray(clean)[~erase],np.asarray(self.image)[~erase]))
        self.assertTrue(np.array_equal(np.asarray(clean)[70:110,126:134],np.asarray(self.image)[70:110,126:134]))
        self.assertTrue(np.array_equal(np.asarray(artifacts['recovery-final-000-inference-mask.png'])!=0,calls[0]))

    def test_recovery_pass_keeps_inference_only_predictions_out_of_output(self):
        self.rows[0]['binding']['text']='Hi.'
        self.raw.append({'source_id':2,'polygon':[[142,65],[155,65],[155,114],[142,114]]})
        self.probability[70:110,145:151]=220
        ImageDraw.Draw(self.image).rectangle((145,70,150,109),fill='black')
        blank=np.zeros((180,240),bool);calls=[]
        def reconstruct(request,crop,inference,commit,protected,**kwargs):
            rec.validate(request,crop,inference,commit,protected)
            x,y,r,b=request['bounds']
            neighbor=(slice(70-y,110-y),slice(145-x,151-x))
            self.assertTrue(inference[neighbor].all())
            self.assertFalse(commit[neighbor].any())
            self.assertTrue(np.array_equal(crop,np.asarray(self.image)[y:b,x:r]))
            calls.append(inference.copy())
            return {'request_revision':request['revision'],'pixels':np.full_like(crop,150)}
        backend=SimpleNamespace(config={},reconstruct=Mock(side_effect=reconstruct))
        with patch.object(aggressive,'cheap',side_effect=lambda crop,*_:(crop.copy(),'classical_telea_unverified')):
            rows,clean,_,_,erase,_,artifacts,summary=aggressive.recover(self.image,self.source,self.raw,
                self.rows,self.image.copy(),Image.new('RGBA',self.image.size),blank,blank,self.font,
                self.coverage,self.style,probability=self.probability,backend=backend)
        self.assertEqual(len(calls),1);self.assertEqual(summary['selected_learned'],1)
        self.assertEqual(rows[0]['status'],'automatic_composed')
        self.assertTrue(np.array_equal(np.asarray(clean)[~erase],np.asarray(self.image)[~erase]))
        self.assertTrue(np.array_equal(np.asarray(artifacts['recovery-000-0-inference-mask.png'])!=0,calls[0]))

    def test_foreign_result_is_a_hard_error(self):
        backend=SimpleNamespace(config={},reconstruct=Mock(return_value={'request_revision':'foreign','pixels':None}))
        with self.assertRaises(rec.BindingError):self.finish(backend)

    def test_wrong_page_probability_is_not_silently_replaced_by_broad_cleanup(self):
        self.probability=self.probability[1:]
        backend=SimpleNamespace(config={},reconstruct=Mock())
        with self.assertRaisesRegex(rec.BindingError,'probability shape'):
            self.finish(backend)
        backend.reconstruct.assert_not_called()


if __name__=='__main__':unittest.main()
