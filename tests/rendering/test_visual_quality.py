"""Synthetic visual regression cases. No downloaded models, pages or system fonts."""

import unittest
from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tralens.rendering import reconstruction
from tralens.rendering import visual_quality as quality
from tralens.rendering import visual_surfaces as surfaces

from .font_fixture import synthetic_font


class ScoringTests(unittest.TestCase):
    def test_uncertain_difference_keeps_incumbent(self):
        selected, decision = quality._decision([1.0, 0.88, 1.3], ['keep', 'soft', 'flat'], 0.4)
        self.assertEqual(selected, 0)
        self.assertEqual(decision['selected'], 'keep')

    def test_cuda_failure_retries_same_features_on_cpu_once(self):
        samples = np.random.default_rng(15).random((5, 20), dtype=np.float32)
        expected = quality.Scorer().predict('repair', samples)
        scorer = quality.Scorer(cuda=True)
        with patch.object(scorer, '_accelerated', side_effect=RuntimeError('out of memory')) as cuda:
            for _ in range(2):
                np.testing.assert_allclose(scorer.predict('repair', samples), expected)
        cuda.assert_called_once()
        self.assertEqual(scorer.fallback, 'RuntimeError')
        self.assertFalse(scorer.cuda)

    def test_tinted_surface_with_faint_stroke_is_repaired_only_within_mask(self):
        source = np.full((78, 136, 3), [241, 215, 193], np.uint8)
        correct = source.copy()
        source[26:49, 22:116:13] = 0
        strokes = source[:, :, 0] == 0
        mask = quality._dilate(strokes, 5)
        prior = correct.copy()
        prior[strokes] -= 47
        candidate, decision = quality.review_repair(source, prior, mask, mask, np.zeros_like(mask), quality.Scorer())
        self.assertNotEqual(decision['selected'], 'original_choice')
        np.testing.assert_array_equal(candidate[~mask], source[~mask])
        self.assertLess(cv2.absdiff(candidate, correct).sum(), cv2.absdiff(prior, correct).sum())
        with_obstacle, skipped = quality.review_repair(source, prior, mask, mask, strokes, quality.Scorer())
        self.assertIs(with_obstacle, prior)
        self.assertIsNone(skipped)

    def test_rim_detail_veto_survives_a_strong_model_preference_for_blur(self):
        source = np.full((80, 120, 3), 255, np.uint8)
        source[25:28, 32:84] = 0
        mask = np.zeros(source.shape[:2], bool)
        mask[25:55, 30:90] = True
        scorer = quality.Scorer()
        with patch.object(scorer, 'predict', side_effect=lambda _, x: [3.0] + [0.0] * (len(x) - 1)):
            result, decision = quality.review_repair(source, source, mask, mask, ~np.ones_like(mask), scorer)
        self.assertIs(result, source)
        self.assertEqual(decision['veto'], 'seam_detail')


class LetteringTests(unittest.TestCase):
    def setUp(self):
        self.text = 'Two words!'
        self.data = synthetic_font()
        self.font = ImageFont.truetype(BytesIO(self.data), 24)
        self.image = Image.new('RGB', (242, 160), '#66403f')
        self.bounds = (76, 52, 166, 108)
        self.layer = Image.new('RGBA', self.image.size)
        ImageDraw.Draw(self.layer).text((121, 80), self.text, anchor='mm', font=self.font, fill='black')
        self.blocked = np.zeros((160, 242), bool)
        self.proof = {
            'size': 24,
            'original_text': self.text,
            'draw_text': self.text,
            'ink_bounds': self.layer.getchannel('A').getbbox(),
        }

    def review(self):
        return quality.review_letters(
            np.asarray(self.image),
            self.bounds,
            self.blocked,
            self.text,
            self.data,
            self.layer,
            self.proof,
            quality.Scorer(),
        )

    def test_balanced_words_keep_original_text_height_and_clear_neighbors(self):
        ImageDraw.Draw(self.image).ellipse((53, 28, 189, 132), fill='#d8dce8')
        self.blocked[:, :60] = True
        layer, proof, review = self.review()
        self.assertEqual(review['selected'], 'reflow')
        self.assertEqual(proof['size'], self.proof['size'])
        self.assertEqual(''.join(proof['lines']), self.text)
        self.assertEqual(proof['original_text'], self.text)
        ink = np.asarray(layer.getchannel('A')) > 64
        self.assertTrue(ink.any())
        self.assertFalse((ink & self.blocked).any())
        self.assertGreater(np.asarray(self.image)[ink].min(), 200)

    def test_no_space_or_no_supported_paper_keeps_existing_translation(self):
        self.assertIs(self.review()[0], self.layer)
        ImageDraw.Draw(self.image).ellipse((63, 28, 179, 132), fill='white')
        self.blocked[:] = True
        self.assertIs(self.review()[0], self.layer)

    def test_perfect_fit_is_left_alone(self):
        ImageDraw.Draw(self.image).rectangle((10, 20, 232, 140), fill='white')
        self.assertIs(self.review()[0], self.layer)

    def test_side_by_side_speakers_have_space_without_blocking_stacked_lines(self):
        neighbors = self.blocked.copy()
        neighbors[70:84, 120:132] = True
        small = quality._lettering_obstacles(self.blocked, neighbors, neighbors, 16)
        large = quality._lettering_obstacles(self.blocked, neighbors, neighbors, 32)
        self.assertTrue(small[76, 111])
        self.assertFalse(small[76, 104])
        self.assertTrue(large[76, 104])
        self.assertFalse(large[66, 124])
        self.assertFalse(large[87, 124])

    def test_white_type_keeps_a_dark_outline_after_reflow(self):
        self.image.paste('white', (0, 0, *self.image.size))
        ImageDraw.Draw(self.image).ellipse((53, 28, 189, 132), fill='#142138')
        self.layer = Image.new('RGBA', self.image.size)
        ImageDraw.Draw(self.layer).text(
            (121, 80), self.text, anchor='mm', font=self.font, fill='white', stroke_width=1, stroke_fill='black'
        )
        self.proof['outline'] = 1
        layer, proof, review = self.review()
        self.assertEqual(review['selected'], 'reflow')
        self.assertEqual(proof['outline'], 1)
        ink = np.asarray(layer)
        self.assertTrue(np.any((ink[:, :, 3] > 128) & (ink[:, :, 0] < 40)))
        self.assertTrue(np.any((ink[:, :, 3] > 128) & (ink[:, :, 0] > 215)))

    def test_do_not_straighten_intentionally_rotated_type(self):
        ImageDraw.Draw(self.image).ellipse((53, 28, 189, 132), fill='white')
        self.proof['resolved_style'] = {'rotation': -21}
        self.assertIs(self.review()[0], self.layer)
        del self.proof['resolved_style']
        self.proof['quarter_turn_clockwise'] = True
        self.assertIs(self.review()[0], self.layer)

    def test_reserved_fallback_and_unknown_text_tiles_veto_changes(self):
        ImageDraw.Draw(self.image).ellipse((53, 28, 189, 132), fill='white')
        artifacts = {
            'recovery-000-text.png': self.layer,
            'recovery-000-lettering-evidence.png': self.layer.getchannel('A'),
        }
        empty = Image.new('L', self.layer.size)
        for kind in ('protected', 'commit'):
            artifacts['recovery-000-0-' + kind + '-mask.png'] = empty
        artifacts['recovery-000-0-cleanplate.png'] = self.image
        artifacts['recovery-000-original.png'] = self.image
        row = {
            'unit_id': 'a',
            'status': 'automatic_composed',
            'cleanup_method': 'dominant_surface_fill',
            'binding': {'text': self.text},
            'layout': self.proof,
            'reconstruction': {
                'status': 'composed_unverified',
                'method': 'dominant_surface_fill',
                'bounds': [0, 0, 242, 160],
                'selected_attempt': 0,
                'attempts': [{}],
                'mask_evidence': {},
            },
        }
        overlay = np.zeros_like(self.blocked)
        overlay[70:90, 80:150] = True
        for foreign in (False, True):
            text = self.layer.copy()
            if foreign:
                ImageDraw.Draw(text).rectangle(self.proof['ink_bounds'], fill='red')
                overlay[:] = False
            original = text.tobytes()
            stats = quality.finish(
                self.image,
                text,
                self.blocked.copy(),
                self.blocked.copy(),
                overlay,
                [row],
                artifacts,
                lambda _: (self.data, None),
            )
            self.assertEqual(stats['changed'], 0)
            self.assertEqual(stats['failed'], 0)
            self.assertEqual(text.tobytes(), original)

        # The same tile is eligible once the overlay and foreign ink are gone.
        # The independently tracked support must follow both vacated and new ink.
        text = self.layer.copy()
        expected = np.asarray(text.getchannel('A')) != 0
        original = expected.copy()
        stats = quality.finish(
            self.image,
            text,
            self.blocked.copy(),
            self.blocked.copy(),
            overlay,
            [row],
            artifacts,
            lambda _: (self.data, None),
            expected_alpha=expected,
        )
        self.assertEqual(stats['reflows'], 1)
        self.assertTrue((original & ~expected).any())
        self.assertTrue((expected & ~original).any())
        np.testing.assert_array_equal(expected, np.asarray(text.getchannel('A')) != 0)


class SurfaceTests(unittest.TestCase):
    def test_hollow_mark_and_protected_ink_are_not_deleted(self):
        src = np.full((94, 154, 3), 255, np.uint8)
        mask = np.zeros(src.shape[:2], bool)
        mask[25:66, 32:97] = True
        clean = src.copy()
        src[28:55, 36:93:9] = 0
        cv2.rectangle(src, (99, 35), (112, 51), (0, 0, 0), thickness=2)
        clean[~mask] = src[~mask]
        obstacle = np.zeros_like(mask)
        probability = np.full_like(mask, 242, dtype=np.uint8)
        self.assertIsNone(surfaces.detached_ink(src, clean, mask, obstacle, probability))
        src[:, 97:] = 255
        cv2.line(src, (99, 40), (111, 48), (0, 0, 0), thickness=3)
        clean[~mask] = src[~mask]
        plate, support, _ = surfaces.detached_ink(src, clean, mask, obstacle, probability)
        self.assertTrue((plate == 255).all())
        self.assertFalse((support & mask).any())
        self.assertIsNone(surfaces.detached_ink(src, clean, mask, support, probability))
        self.assertIsNone(surfaces.detached_ink(src, clean, mask, obstacle, probability // 2))

    def test_recover_oval_rim_and_contain_tall_effect(self):
        src = np.full((174, 190, 3), 132, np.uint8)
        cv2.ellipse(src, (95, 87), (26, 57), 0, 0, 360, (0, 0, 0), -1)
        cv2.ellipse(src, (95, 87), (23, 54), 0, 0, 360, (255, 255, 255), -1)
        for y in (55, 74, 94, 114):
            src[y : y + 8, 83:107] = 0
        mask = np.zeros(src.shape[:2], bool)
        mask[46:127, 70:117] = True
        broken = src.copy()
        broken[mask] = 234
        blank = np.zeros_like(mask)
        fixed, extra, _ = surfaces.enclosed_paper(src, broken, mask, blank)
        np.testing.assert_array_equal(fixed[~(mask | extra)], src[~(mask | extra)])
        self.assertTrue((fixed[55:120, 85:105] == 255).all())
        self.assertEqual(int(fixed[87, 70, 0]), 0)
        self.assertIsNone(surfaces.enclosed_paper(src, broken, mask, mask))
        text = 'RUSTLE'
        data = synthetic_font()
        old = Image.new('RGBA', (190, 174))
        ImageDraw.Draw(old).text(
            (95, 12), text, font=ImageFont.truetype(BytesIO(data), 22), fill='black', anchor='mm'
        )
        new, proof, _ = quality.review_letters(
            fixed, (82, 55, 108, 122), blank, text, data, old, {'size': 22}, quality.Scorer(), closed=True
        )
        self.assertTrue(proof['quarter_turn_clockwise'])
        self.assertEqual(proof['draw_text'], text)
        self.assertTrue((fixed[np.asarray(new)[:, :, 3] > 48] == 255).all())

    def test_framed_grid_uses_local_period_without_crossing_rules(self):
        y, x = np.mgrid[:162, :460]
        level = np.uint8(164 + x // 15 - 62 * (x % 10 < 2) - 50 * (y % 10 < 2))
        level[[10, 151]] = 0
        clean = np.repeat(level[:, :, None], 3, axis=2)
        src = clean.copy()
        mask = np.zeros(level.shape, bool)
        for left in range(50, 411, 95):
            src[38:122, left : left + 53] = 0
            src[39:121, left + 16 : left + 46] = 255
            mask[38:122, left + 9 : left + 53] = True
        prior = src.copy()
        prior[mask] = 180
        repaired, area, decision = surfaces.screened_label(src, prior, mask)
        self.assertEqual(decision['period'], 10)
        self.assertFalse(area[[10, 151]].any())
        np.testing.assert_array_equal(repaired[~area], prior[~area])
        self.assertLess(cv2.absdiff(repaired, clean).mean(), cv2.absdiff(prior, clean).mean())
        src[[10, 151]] = 200
        self.assertIsNone(surfaces.screened_label(src, prior, mask))


class ColumnTests(unittest.TestCase):
    def setUp(self):
        self.backend = reconstruction.LocalReconstruction(
            {'backend': 'auto', 'models': {'lama': {'backend': 'lama-onnx-512'}}}
        )
        self.h, self.w = 1280, 382
        rng = np.random.default_rng(19)
        gray = rng.integers(12, 246, (self.h, self.w), dtype=np.uint8)
        self.rgb = Image.fromarray(np.repeat(gray[:, :, None], 3, axis=2))
        self.row = {
            'binding': {'text': 'Test', 'request_revision': 'x', 'member_ids': [1]},
            'display_fallback': {
                'kind': 'aggressive',
                'source_bounds': [120, 80, 236, 1190],
                'routes': [{'cleanup': 'classical_telea_unverified'}],
            },
        }
        self.background = Image.new('RGBA', self.rgb.size)
        streak = np.repeat(np.uint8(123 + 96 * np.sin(np.arange(1110) * 0.085))[:, None], 116, axis=1)
        self.tile = Image.fromarray(streak).convert('RGBA')
        self.background.paste(self.tile, (120, 80))
        self.letters = Image.new('RGBA', self.tile.size)
        ImageDraw.Draw(self.letters).rectangle([40, 340, 80, 380], fill='white')
        self.reserved = np.zeros(gray.shape, bool)
        self.reserved[720:740, 150:160] = True
        self.stats = {'changed': 0, 'repairs': 0, 'reviewed': 0, 'failed': 0}

    def run_review(self):
        quality.review_columns(
            self.rgb,
            {'size': [self.w, self.h]},
            self.backend,
            [self.row],
            self.background,
            {0: (self.tile, self.letters, (120, 80))},
            self.reserved,
            self.stats,
        )

    def test_long_column_repairs_all_windows_without_moving_ink_or_protected_pixels(self):
        previous = np.array(self.background)
        foreground = self.letters.tobytes()

        def worker(req, rgb, *_masks, timeout):
            return {'request_revision': req['revision'], 'pixels': rgb.copy()}

        with patch.object(reconstruction.LocalReconstruction, 'reconstruct', side_effect=worker) as run:
            self.run_review()
        self.assertEqual(run.call_count, 3)
        self.assertEqual(self.stats['repairs'], 1)
        self.assertEqual(self.letters.tobytes(), foreground)
        updated = np.asarray(self.background)
        np.testing.assert_array_equal(updated[:, :, 3], previous[:, :, 3])
        untouched = self.reserved | (previous[:, :, 3] == 0)
        np.testing.assert_array_equal(updated[untouched], previous[untouched])
        np.testing.assert_array_equal(updated[80:1190, 120:236], np.asarray(self.tile))

    def test_lost_context_or_incomplete_retry_preserves_earlier_plate(self):
        previous = self.background.tobytes()
        with patch.object(reconstruction.LocalReconstruction, 'reconstruct', side_effect=RuntimeError('no VRAM')):
            self.run_review()
        self.assertEqual(self.stats['failed'], 1)
        self.assertEqual(self.background.tobytes(), previous)
        self.rgb = Image.new('RGB', self.rgb.size, 'white')
        with patch.object(reconstruction.LocalReconstruction, 'reconstruct') as run:
            self.run_review()
            run.assert_not_called()
        self.assertEqual(self.background.tobytes(), previous)

    def test_extra_contrast_fades_at_boundary_instead_of_splitting_a_word(self):
        # The English touches the edge of the patch. Outside this column the
        # original weight must remain visible without a hard jump in thickness.
        ImageDraw.Draw(self.letters).rectangle([0, 340, 80, 380], fill='white')
        ImageDraw.Draw(self.rgb).line([120, 419, 185, 419], fill=(60, 60, 60))

        def worker(req, rgb, *_masks, timeout):
            return {'request_revision': req['revision'], 'pixels': rgb.copy()}

        with patch.object(reconstruction.LocalReconstruction, 'reconstruct', side_effect=worker):
            self.run_review()
        self.assertEqual(self.stats['repairs'], 1)
        line = np.asarray(self.background)[419, :, 0]
        self.assertLess(line[120], 110)
        self.assertGreater(line[123], line[120])
        self.assertGreater(line[155], 210)
        self.assertEqual(self.background.getpixel((119, 419))[3], 0)

    def test_flat_column_repair_skips_the_column_supporting_the_english_text(self):
        mask = np.zeros((self.h, self.w), bool)
        mask[150:1100, 32:89] = True
        mask[160:1190, 140:209] = True
        mask[170:1100, 272:348] = True
        before = np.array(self.rgb)
        before[mask] = 254
        clean = Image.fromarray(before)
        artifacts = {
            'recovery-final-000-original.png': self.rgb,
            'recovery-final-000-commit-mask.png': Image.fromarray(mask),
            'recovery-final-000-cleanplate.png': clean.copy(),
        }
        row = {
            'binding': self.row['binding'],
            'cleanup_method': 'removal_with_outlined_target',
            'removal_fallback': {
                'bounds': [0, 0, self.w, self.h],
                'outlined_tile_bounds': [260, 180, 354, 330],
                'protected_source_pixels': 0,
                'method': 'local_surface_occlusion',
            },
        }

        def worker(req, rgb, *_masks, timeout):
            return {'request_revision': req['revision'], 'pixels': rgb.copy()}

        with patch.object(reconstruction.LocalReconstruction, 'reconstruct', side_effect=worker):
            quality.review_columns(
                self.rgb,
                {'size': [self.w, self.h]},
                self.backend,
                [row],
                Image.new('RGBA', self.rgb.size),
                {},
                mask,
                self.stats,
                clean=clean,
                artifacts=artifacts,
            )
        self.assertEqual(self.stats['repairs'], 1)
        expected = mask.copy()
        expected[:, 260:] = False
        updated = np.asarray(clean)
        np.testing.assert_array_equal(updated[~expected], before[~expected])
        np.testing.assert_array_equal(updated[expected], np.asarray(self.rgb)[expected])
