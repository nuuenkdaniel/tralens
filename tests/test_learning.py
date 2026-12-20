"""Background visual review must never change a translation by accident."""

import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image, ImageFont

from tralens.devui.library import Library
from tralens.devui.server import App, Config, RequestError
from tralens.learning import (
    capture,
    controls,
    proposals,
    schedule,
    store,
    synthetic,
    teacher,
    training,
    worker,
)
from tralens.rendering import quality_weights


def pair():
    return proposals.Pair(
        7, "repair", (5, 4, 13, 12), Image.new("RGB", (8, 8), "red"), np.zeros((2, 20), np.float32), 1.0
    )


def reply(winner="A", confidence="high", issue="residue", row=1):
    return {"reviews": [{"winner": winner, "confidence": confidence, "issue": issue, "row": row}]}


class TeacherTests(unittest.TestCase):
    def test_double_blind_requires_the_same_choice_after_swap(self):
        page = Image.new("RGB", (200, 130), "white")
        for first, second, expected in [
            (reply("A"), reply("B"), "candidate"),
            (reply("B"), reply("A"), "baseline"),
            (reply("A"), reply("A"), "abstain"),
            (reply("A"), reply("B", "low"), "abstain"),
            (reply("A", issue="missing_text"), reply("B"), "abstain"),
            (reply("A"), reply("B", issue="translation"), "abstain"),
            (reply("A", issue="none"), reply("B"), "abstain"),
            (reply("neither"), reply("neither"), "neither"),
            (reply("tie"), reply("tie"), "tie"),
        ]:
            credits = []
            with (
                self.subTest(first=first, second=second),
                patch.object(teacher, "randbits", return_value=1),
                patch.object(teacher.chatgpt, "infer", side_effect=[first, second]) as infer,
            ):
                result = teacher.compare(page, page, [pair()], credits.append)
                self.assertEqual(result[0]["vote"], expected)
                self.assertEqual(credits, [2, 1])
                for call in infer.call_args_list:
                    self.assertEqual(call.args[0], "gpt-6.3-astra")
                    self.assertEqual(len(call.args[2]), 3)
                    self.assertFalse(any(path.exists() for path in call.args[2]))

    def test_no_request_without_reservation(self):
        page = Image.new("RGB", (64, 64))
        with patch.object(teacher.chatgpt, "infer") as infer:
            with self.assertRaises(store.Ineligible):
                teacher.compare(page, page, [pair()], Mock(side_effect=store.Ineligible))
            infer.assert_not_called()

    def test_verdict_is_a_bijection_with_no_extra_payload(self):
        good = reply()["reviews"][0]
        for bad in [
            None,
            {},
            {"reviews": []},
            reply(row=2),
            reply(row=True),
            reply(row=0),
            reply(winner="yes"),
            reply(confidence=0.8),
            reply(issue="other"),
            dict(reply(), text="new"),
            {"reviews": [good, good]},
            {"reviews": [dict(good, patch="untrusted")]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                teacher._parse(bad, [False])
        r = teacher._parse({"reviews": [dict(good, row=2), good]}, [False, True])
        self.assertEqual([item[0] for item in r], ["baseline", "candidate"])


class PixelTests(unittest.TestCase):
    def test_undo_verifies_revision_and_restores_every_pixel(self):
        page = Image.fromarray(np.random.default_rng(0).integers(0, 256, (30, 42, 3), dtype=np.uint8))
        data, undo = worker._apply(page, [pair()])
        self.assertFalse(np.array_equal(page, worker.decode(data)))
        self.assertTrue(np.array_equal(page, worker.decode(worker.revert(data, undo))))
        self.assertEqual(worker._apply(page, []), (None, None))
        with self.assertRaises(ValueError):
            worker.revert(data + b"!", undo)
        plan = json.loads(undo)
        plan["edits"][0][0][0] = -1
        with self.assertRaises(ValueError):
            worker.revert(data, json.dumps(plan))

    def test_bounded_evidence(self):
        p = np.arange(24, dtype=np.uint8).reshape((2, 4, 3))
        self.assertTrue(np.array_equal(p, capture.unpack(capture.pack(p), p.shape)))
        for shape in [(1, 2), (24, 3), (capture.MAX_AREA * 5,)]:
            with self.assertRaises(ValueError):
                capture.unpack(capture.pack(p), shape)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run" / capture.FILE
            path.parent.mkdir()
            path.write_bytes(b"x" * (capture.MAX_PLAN + 1))
            self.assertIsNone(schedule.read_plan(Path(tmp)))
            self.assertFalse(path.exists())
            other = Path(tmp) / "file"
            other.write_bytes(b"private")
            path.symlink_to(other)
            self.assertIsNone(schedule.read_plan(Path(tmp)))
            self.assertTrue(other.exists())

    def test_only_backing_may_fade_and_nearby_outlines_are_intact(self):
        for col in [0, 255]:
            layer = np.full((40, 60, 4), col, np.uint8)
            layer[:, :, 3] = 225
            layer[12:28, 19:40] = (255 - col,) * 3 + (255,)
            layer[11:12, 19:40, 3] = 245
            alt = proposals._soften(layer, 22)
            self.assertTrue(np.array_equal(layer[11:29, 19:40], alt[11:29, 19:40]))
            self.assertTrue(np.array_equal(layer[:, :, :3], alt[:, :, :3]))
            self.assertEqual(alt[0, 0, 3], 0)

    def test_vertical_word_preserves_type_size_and_stays_inside_owned_pixels(self):
        font = ImageFont.load_default(size=24)
        fonts = {"body": (font.font_bytes, set(range(128)))}
        layout = {"original_text": "CLICK", "lines": ["CL", "IC", "K"]}
        row = {
            "layout": layout,
            "binding": {"text": "CLICK"},
            "font_selection": {"exact_target_preserved": True, "selected_id": "body"},
        }
        flags = np.zeros((144, 72), np.uint8)
        flags[10:130, 16:56] = 1
        ink = np.full((120 * 40, 4), 255, np.uint8)
        ink[:, 3] = 225
        region = {
            "anchor": (25, 26, 47, 106),
            "size": 24,
            "box": (10, 20, 82, 164),
            "flags": capture.pack(flags),
            "ink": capture.pack(ink),
        }
        candidate = region.copy()
        capture._whole_word(row, candidate, fonts)
        new = capture.unpack(candidate["whole_word"], ink.shape).reshape(120, 40, 4)
        l, t, r, b = font.getbbox("CLICK", stroke_width=2)
        _, _, w, h = cv2.boundingRect(new[:, :, 3])
        self.assertGreaterEqual(h, r - l - 3)
        self.assertLessEqual(w, b - t)
        self.assertGreater(h, 2 * w)
        for alt in ({"original_text": "CLACK"}, {"lines": ["CL", "ICK"]}):
            capture._whole_word(dict(row, layout=dict(layout, **alt)), region, fonts)
            self.assertNotIn("whole_word", region)
        for bounds in ({"size": 72}, {"anchor": (5, 5, 70, 40)}):
            rejected = dict(region, **bounds)
            capture._whole_word(row, rejected, fonts)
            self.assertNotIn("whole_word", rejected)
        flags[46:80, :] |= 4
        region["flags"] = capture.pack(flags)
        capture._whole_word(row, region, fonts)
        self.assertNotIn("whole_word", region)

    def test_enclosed_strokes_recover_original_edge_without_squeezing_height(self):
        for size in (18, 32, 48):
            reference = np.full((5 * size, 10 * size, 3), (80, 129, 200), np.uint8)
            x, y = 5 * size, 5 * size // 2
            cv2.ellipse(reference, (x, y), (round(2.45 * size), size), 0, 0, 360, (255, 255, 255), -1)
            source = reference.copy()
            flags = np.zeros(source.shape[:2], np.uint8)
            # A broad removal mask cuts through the right edge of the oval.
            flags[y - size // 2 : y + size // 2, x - 2 * size : x + round(2.65 * size)] = 8
            for j in range(-3, 4):
                l = x + j * size // 2
                area = np.s_[y - size // 3 : y + size // 3, l : l + size // 5]
                flags[area] |= 32
                source[area] = 0
            plate = reference.copy()
            plate[flags & 8 != 0] = 231
            ink = np.zeros((*flags.shape, 4), np.uint8)
            for i in range(-5, 6):
                mid = x + i * size // 2
                ink[y - 3 * size // 8 : y + 3 * size // 8, mid - size // 8 : mid + size // 8, 3] = 255
            flags[ink[:, :, 3] > 0] |= 1
            label = {
                "anchor": (x - 2 * size, y - size // 2, x + 2 * size, y + size // 2),
                "size": size,
                "backing": False,
                "single_line": True,
            }
            clean, layer, kind, features, _ = proposals._fit_line(source, plate, flags, ink, label)
            self.assertEqual(kind, "combined")
            self.assertIsNone(features)
            self.assertTrue(np.array_equal(clean, reference))
            self.assertEqual(cv2.boundingRect(ink[:, :, 3])[3], cv2.boundingRect(layer[:, :, 3])[3])
            core = layer[:, :, 3] >= 128
            self.assertTrue(np.all(reference[core] == 255))
            self.assertEqual(cv2.connectedComponents(np.uint8(core))[0], 12)
            self.assertIsNone(proposals._fit_line(source, plate, flags, ink, dict(label, single_line=False)))
            flags[y, x] |= 4
            self.assertIsNone(proposals._fit_line(source, plate, flags, ink, label))
            flags[y, x] = 8 | 32
            source[:y, x] = 0
            self.assertIsNone(proposals._enclosed_ink(source, flags))

    def test_centering_cannot_cross_another_line(self):
        art = np.zeros((96, 140, 3), np.uint8)
        cv2.ellipse(art, (70, 48), (53, 38), 0, 0, 360, (255, 255, 255), -1)
        view = proposals.visual.Paper(art, (35, 37, 80, 62))
        ink = np.zeros(art.shape[:2], bool)
        ink[38:56, 39:83:3] = True
        move = proposals._shift(view, ink, np.zeros_like(ink), 20)
        self.assertIsNotNone(move)
        self.assertGreater(move[1], 0)
        self.assertIsNone(proposals._shift(view, ink, ~ink, 20))

    def test_restore_clipped_tips_only_on_supported_colored_backgrounds(self):
        rgb = np.full((110, 110, 3), [185, 210, 145], np.uint8)
        flags = np.zeros(rgb.shape[:2], np.uint8)
        flags[26:74, 24:86] = 8
        for x in [32, 48, 66]:
            rgb[25:62, x : x + 5] = 23
            flags[26:62, x : x + 5] |= 32
        old = flags & 8 != 0
        new = proposals._complete_strokes(rgb, flags, 24)
        self.assertTrue(new[25, 33])
        self.assertTrue(
            np.array_equal(old, proposals._complete_strokes(np.repeat(rgb[:, :, :1], 3, axis=2), flags, 24))
        )
        flags[24:26, :] = 4
        self.assertFalse(proposals._complete_strokes(rgb, flags, 24)[25, 33])
        flags[24:26, :] = 0
        rgb[4:25, 32:37] = 23
        self.assertFalse(proposals._complete_strokes(rgb, flags, 24)[25, 33])

    def test_synthetic_masks_never_borrow_original_lettering(self):
        image = Image.fromarray(np.random.default_rng(2).integers(0, 256, (500, 500, 3), dtype=np.uint8))
        full = {"regions": [], "avoid": [[0, 0, 500, 500]]}
        self.assertFalse(list(synthetic.samples(image, full, 3)))
        empty = dict(full, avoid=[])
        samples = list(synthetic.samples(image, empty, 3))
        self.assertGreater(len(samples), 2)
        for ref, source, mask in samples:
            self.assertTrue(np.array_equal(source[~mask], ref[~mask]))
            self.assertGreater(synthetic.loss(ref, source, mask), 0)
            self.assertEqual(synthetic.loss(ref, ref, mask), 0)
        labels = list(synthetic.examples(image, empty, 3, lambda src, m: src, for_training=False))
        self.assertTrue(labels)
        self.assertEqual({r["label"] for r in labels}, {"reference"})
        self.assertTrue(all(r["winner"] == int(r["loss"][1] < r["loss"][0]) for r in labels))
        self.assertIn(
            "contrast",
            {r["label"] for r in synthetic.examples(image, empty, 3, lambda src, m: src, for_training=True)},
        )


def example(kind="repair", winner=1):
    settings = quality_weights.REPAIR if kind == "repair" else quality_weights.LETTERING
    mean, std = (np.float32(a) for a in settings[:2])
    views = np.stack([mean - std, mean + std])
    if kind == "lettering":
        views = np.column_stack((views, [0, 1]))
    if not winner:
        views = views[::-1]
    return {"kind": kind, "label": "astra", "values": views.tolist(), "winner": winner}


def dataset(kind="repair"):
    rows = []
    for i in range(96):
        test = i >= 64
        title = (4 if test else 1) + (i % 2) * 4
        rows.append(
            dict(
                example(kind, int(test or i % 3 != 0)),
                title=f"{title:08x}",
                page=f"page{i}",
                style="mono" if i < 80 else "color",
            )
        )
    return rows


class PolicyTests(unittest.TestCase):
    def test_title_normalization_ignores_spacing_forms_and_case(self):
        self.assertEqual(training.title_key("Ａll   Pages！"), training.title_key("all-pages"))
        self.assertNotEqual(training.title_key("漫画"), training.title_key("만화"))

    def test_promotion_is_per_style_and_stricter_than_the_current_model(self):
        for kind in training.DIMENSIONS:
            rows = dataset(kind)
            rows[-1]["winner"] = 0
            control = dict(example(kind, 0), page="fixed")
            approved, stats = training.evaluate(kind, rows, None, "cpu", [control])
            self.assertEqual(list(approved), ["mono"])
            self.assertEqual(stats["styles"]["color"]["validation"]["regressions"], 1)
            model = approved["mono"]
            self.assertTrue(training.prefer(kind, example(kind)["values"], model))
            self.assertFalse(training.prefer(kind, example(kind, 0)["values"], model))
            next_model, _ = training.evaluate(kind, rows, approved, "cpu", [control])
            self.assertIsNone(next_model)

    def test_one_harmful_control_vetoes_promotion_and_repeats_are_one_page(self):
        rows = dataset()
        harmful = dict(example(), winner=0, page="fixed")
        model, stats = training.evaluate("repair", rows, None, "cpu", [harmful])
        self.assertIsNone(model)
        self.assertEqual(stats["controls"]["regressions"], 1)
        for row in rows[64:]:
            row["page"] = "repeated"
        model, stats = training.evaluate("repair", rows, None, "cpu", [dict(example(winner=0), page="fixed")])
        self.assertIsNone(model)
        self.assertEqual(stats["styles"]["mono"]["validation"]["pages"], 1)

    def test_no_training_on_holdouts_or_promotion_by_default(self):
        rows = dataset()
        self.assertIsNone(training.evaluate("repair", rows, None, "cpu")[0])
        self.assertEqual(training.evaluate("repair", rows[:65], None, "cpu")[1]["status"], "collecting")
        rows[-1]["page"] = rows[0]["page"]
        with patch.object(training, "_fit") as fit:
            self.assertEqual(training.evaluate("repair", rows, None, "cpu")[1]["status"], "duplicate")
            fit.assert_not_called()

    def test_damaged_model_or_features_never_choose_an_edit(self):
        model = training._fit("repair", dataset()[:64], "cpu")
        for data in [
            None,
            [],
            {},
            dict(model, margin=0),
            dict(model, weights=[1.2]),
            dict(model, weights=[float("nan")] * 36),
            dict(model, digest="junk"),
        ]:
            self.assertFalse(training.prefer("repair", example()["values"], data))
        for values in [[[0], [1]], np.full((2, 20), np.nan)]:
            self.assertFalse(training.prefer("repair", values, model))
        fixed = list(controls.regression_set())
        self.assertEqual({r["kind"] for r in fixed}, set(training.DIMENSIONS))
        for r in fixed:
            self.assertTrue(np.isfinite(training._features(r["kind"], [r["values"]])).all())

    def test_a_new_counterexample_retires_only_the_unsafe_style(self):
        model = training._fit("repair", dataset()[:64], "cpu")
        row = dict(example(), style="mono", winner=0)
        prior = {"repair": {"mono": model, "color": model}}
        active, retired = training.audit(prior, [row], [])
        self.assertEqual(active, {"repair": {"color": model}})
        self.assertEqual(retired, ["mono repair"])
        active, retired = training.audit(prior, [], [row])
        self.assertEqual(active, {})
        self.assertEqual(len(retired), 2)


class ReviewQueueTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = root = Path(folder.name)
        (root / "queue.paused").touch()
        self.config = Config(
            root,
            root,
            reader_mode=True,
            fonts=root / "fonts.json",
            device="gpu:0",
            isolated_workers=True,
            reconstruction_config=root / "lama.json",
        )
        self.library = Library(App(self.config))
        self.addCleanup(self.library.close)
        self.png = worker._png(Image.new("RGB", (100, 110), "gray"))
        patcher = patch.dict(os.environ, TRALENS_ASTRA_DAILY_PAGES="1")
        patcher.start()
        self.addCleanup(patcher.stop)

    def enroll(self, account="owner", **opts):
        meta = {
            "title": "Book",
            "chapter": "Chapter",
            "options": dict({"translation_model": "gpt-6.1-terra"}, **opts),
        }
        chapter = self.library.add(meta, [("p.png", self.png)], account)["chapter"]
        with self.library.db() as db:
            return db.execute("SELECT id FROM pages WHERE chapter=?", (chapter,)).fetchone()[0]

    def ready(self, **opts):
        page = self.enroll(**opts)
        evidence = json.dumps({"final": hashlib.sha256(self.png).hexdigest(), "regions": [], "avoid": []}).encode()
        with self.library.db() as db:
            db.execute(
                "UPDATE pages SET job=?,translated_with=options,final=?,status='ready' WHERE id=?",
                (page, self.png, page),
            )
            store.queue(db, page, page, evidence)
            return db.execute(
                "SELECT v.*,p.final,p.source,p.mime,b.title,s.active" + store.ELIGIBLE + " AND v.page=?", (page,)
            ).fetchone()

    def test_off_by_default_and_no_retroactive_or_cross_user_enrollment(self):
        self.enroll()
        with self.assertRaises(RequestError):
            self.library.learning({"action": "astra"})
        self.library.learning({"action": "astra"}, connected=True)
        self.enroll("member", translation_model="local")
        self.enroll(reconstruction_policy="lama")
        self.enroll(replacement_policy="confidence-gated")
        self.assertEqual(self.library.learning()["pages"], 0)
        self.assertEqual(self.ready(translation_model="local")["teacher"], 0)
        self.assertEqual(self.ready()["teacher"], 1)
        self.library.learning({"action": "off"})
        self.assertEqual(self.library.learning()["pages"], 0)
        self.library.learning({"action": "local"})
        self.assertEqual(self.ready()["teacher"], 0)

    def test_budget_cannot_be_reset_by_restart_switching_or_forget(self):
        self.library.learning({"action": "astra"}, connected=True)
        row = self.ready()
        with self.library.db() as db:
            store.reserve(db, row, 2)
            with self.assertRaises(store.Ineligible):
                store.reserve(db, row, 2)
            store.reserve(db, row, 1)
            store.setup(db)
        self.library.learning({"action": "forget"})
        self.library.learning({"action": "astra"}, connected=True)
        row = self.ready()
        with self.library.db() as db, self.assertRaises(store.Ineligible):
            store.reserve(db, row, 2)
        self.assertEqual(self.library.learning()["calls"], 2)

    def test_revalidate_consent_before_second_call_and_publication(self):
        self.library.learning({"action": "astra"}, connected=True)
        row = self.ready()

        def interrupted(source, page, pairs, gate):
            gate(2)
            self.library.learning({"action": "local"})
            gate(1)
            self.fail("A second request must not be made")

        with (
            self.library.db() as db,
            patch.object(worker, "proposals", return_value=[pair()]),
            patch.object(teacher, "compare", side_effect=interrupted),
        ):
            worker.process(db, row, None, "chatgpt", self.library.path, 2**30)
            self.assertEqual(db.execute("SELECT final FROM pages").fetchone()[0], self.png)
        self.assertEqual(self.library.learning()["examples"], 0)
        self.assertEqual(self.library.learning()["calls"], 1)

    def test_review_does_not_follow_retry_or_reassignment(self):
        for action in ["retry", "member", "delete", "model"]:
            self.library.learning({"action": "astra"}, connected=True)
            row = self.ready()
            with self.library.db() as db:
                if action == "retry":
                    db.execute("UPDATE pages SET status='queued' WHERE id=?", (row["page"],))
                if action == "member":
                    db.execute("UPDATE books SET account='member'")
                if action == "delete":
                    db.execute("DELETE FROM pages WHERE id=?", (row["page"],))
                if action == "model":
                    db.execute("UPDATE pages SET translated_with='{}'")
                db.commit()
                with self.assertRaises(store.Ineligible):
                    store.reserve(db, row, 2)
        self.assertEqual(self.library.learning()["calls"], 0)

    def test_promote_only_in_matching_style_with_offline_undo_after_forget(self):
        self.library.learning({"action": "local"})
        model = training._fit("repair", dataset()[:64], "cpu")
        target = pair()
        target.features = np.float32(example()["values"])
        with self.library.db() as db:
            db.execute("UPDATE learning_settings SET active=?", (json.dumps({"repair": {"color": model}}),))
        row = self.ready()
        with (
            self.library.db() as db,
            patch.object(worker, "proposals", return_value=[target]),
            patch.object(teacher, "compare") as remote,
        ):
            self.assertFalse(worker._review(db, row, None, None, {"regions": []}, None, "chatgpt", "mono")[-1])
            self.assertEqual(
                worker._review(db, row, None, None, {"regions": []}, None, "chatgpt", "color")[-1], [target]
            )
            db.execute("UPDATE learning_settings SET active=?", (json.dumps({"repair": {"mono": model}}),))
            db.commit()
            remote.assert_not_called()
        with self.library.db() as db:
            row = db.execute("SELECT v.*,p.source,p.mime,p.final,b.title,s.active" + store.ELIGIBLE).fetchone()
            with (
                patch.object(worker, "proposals", return_value=[target]),
                patch.object(teacher, "compare") as remote,
            ):
                worker.process(db, row, None, "chatgpt", self.library.path, 2**30)
                remote.assert_not_called()
            self.assertTrue(store.needs_training(db))
            self.assertNotEqual(db.execute("SELECT final FROM pages").fetchone()[0], self.png)
        self.assertEqual(self.library.learning()["improved"], 1)
        self.assertTrue(self.library.catalog()["books"][0]["chapters"][0]["pages"][0]["reviewed"])
        self.library.learning({"action": "forget"})
        self.assertFalse(self.library.learning()["active"])
        self.library.learning({"action": "undo", "page": row["page"]})
        with self.library.db() as db:
            self.assertTrue(
                np.array_equal(
                    worker.decode(self.png), worker.decode(db.execute("SELECT final FROM pages").fetchone()[0])
                )
            )
        with self.assertRaises(RequestError):
            self.library.learning({"action": "undo", "page": row["page"]})

    def test_joint_edits_require_a_teacher_and_do_not_mislabel_individual_repairs(self):
        self.library.learning({"action": "astra"}, connected=True)
        row = self.ready()
        combined = replace(pair(), kind="combined", features=None)
        with (
            self.library.db() as db,
            patch.object(worker, "proposals", return_value=[combined]),
            patch.object(
                teacher, "compare", return_value=[{"vote": "candidate", "issues": ["layout", "layout"]}]
            ) as compare,
        ):
            method, _, samples, changes = worker._review(
                db, row, None, None, {"regions": []}, None, "chatgpt", "color"
            )
            self.assertEqual((method, samples, changes), (teacher.MODEL, [], [combined]))
            compare.assert_called_once()

    def test_provider_error_keeps_published_translation_and_teaches_no_vote(self):
        self.library.learning({"action": "astra"}, connected=True)
        row = self.ready()
        with (
            self.library.db() as db,
            patch.object(worker, "proposals", return_value=[pair()]),
            patch.object(teacher, "compare", side_effect=TimeoutError),
        ):
            worker.process(db, row, None, "chatgpt", self.library.path, 2**30)
            self.assertEqual(db.execute("SELECT final FROM pages").fetchone()[0], self.png)
            self.assertEqual(
                json.loads(db.execute("SELECT report FROM visual_reviews").fetchone()[0])["method"], "unavailable"
            )
            self.assertEqual(db.execute("SELECT examples FROM visual_reviews").fetchone()[0], "[]")
        self.assertEqual(self.library.learning()["incomplete"], 1)

    def test_optional_evidence_never_blocks_the_published_page_at_capacity(self):
        self.assertIsNone(self.library.learning_mode(include_empty=False))
        self.library.learning({"action": "local"})
        page = self.enroll()
        with self.library.db() as db:
            db.execute("UPDATE pages SET job='test',final=?,status='ready' WHERE id=?", (self.png, page))
        with (
            patch.object(schedule, "read_plan", return_value=b"test"),
            patch.object(self.library, "check_capacity", side_effect=RequestError("Full", 507)),
        ):
            self.library._queue_review(page, "test", self.root)
        self.assertEqual(self.library.learning()["skipped"], 1)
        self.library.learning({"action": "off"})
        self.assertEqual(self.library.learning_mode(include_empty=False), "off")
        self.library.learning({"action": "forget"})
        self.assertIsNone(self.library.learning_mode(include_empty=False))
        with self.library.db() as db:
            self.assertEqual(db.execute("SELECT final FROM pages").fetchone()[0], self.png)

    def test_revalidation_survives_interruption_and_sanitizes_rollback(self):
        self.library.learning({"action": "local"})
        row = self.ready()
        harmful = dict(example(), style="mono", winner=0)
        model = training._fit("repair", dataset()[:64], "cpu")
        encoded = json.dumps({"repair": {"mono": model}})
        with self.library.db() as db:
            db.execute("UPDATE learning_settings SET active=?, previous=?", (encoded, encoded))
            db.execute(
                """UPDATE visual_reviews SET state='done',examples=?,fingerprint='abc',series=?
                          WHERE page=?""",
                (json.dumps([harmful]), training.title_key("A"), row["page"]),
            )
        with self.library.db() as db:
            self.assertTrue(store.needs_training(db))
            worker.train(db, "cpu")
            self.assertFalse(store.needs_training(db))
            status = store.status(db)
            self.assertFalse(status["rollback"])
            self.assertFalse(status["active"])
            self.assertEqual(status["training"]["retired"], ["mono repair"])

    def test_new_epoch_rejects_stale_training(self):
        self.library.learning({"action": "local"})
        with self.library.db() as db:
            db.execute("UPDATE learning_settings SET revision=1")
            db.commit()

            def stale(*args):
                self.library.learning({"action": "off"})
                return {"mono": {"weights": [0]}}, {}

            with patch.object(training, "evaluate", side_effect=stale):
                worker.train(db, "cpu")
            self.assertEqual(store.status(db)["mode"], "off")
            self.assertFalse(store.status(db)["active"])

    def test_unsupported_configuration_cannot_start_but_can_stop(self):
        self.assertFalse(store.available(replace(self.config, device="cpu")))
        with self.library.db() as db:
            with self.assertRaises(RequestError):
                store.configure(db, "local", replace(self.config, device="cpu"), True)
            store.configure(db, "off", replace(self.config, device="cpu"), False)
        for bad in ["-1", "0", "abc", "999999999999999999"]:
            with patch.dict(os.environ, TRALENS_ASTRA_DAILY_PAGES=bad):
                self.assertEqual(store.daily_limit(), 0)


class ProtectedRegionTests(unittest.TestCase):
    def test_slanted_repair_boxes_can_share_a_corner_but_not_a_pixel(self):
        image = Image.new("RGB", (25, 25), "white")
        a, b = pair(), pair()
        a.image = Image.new("RGB", (8, 8), "white")
        a.image.putpixel((2, 2), (100, 80, 40))
        b.image = Image.new("RGB", (8, 8), "white")
        b.image.putpixel((3, 3), (10, 20, 30))
        self.assertFalse(proposals._conflict(image, a, b))
        png, undo = worker._apply(image, [a, b])
        self.assertEqual(worker.decode(png).getpixel((7, 6)), (100, 80, 40))
        self.assertEqual(worker.decode(png).getpixel((8, 7)), (10, 20, 30))
        self.assertTrue(np.array_equal(image, worker.decode(worker.revert(png, undo))))
        self.assertTrue(proposals._conflict(image, a, replace(b, kind="lettering")))
        b.image.putpixel((2, 2), (0, 0, 0))
        self.assertTrue(proposals._conflict(image, a, b))
        with self.assertRaises(ValueError):
            worker._apply(image, [a, b])

    def test_foreign_detection_protected_even_inside_inference_mask(self):
        def detection(unit, x):
            return {"source_id": unit, "polygon": [[x, 20], [x + 20, 20], [x + 20, 64], [x, 64]]}

        inference = np.zeros((100, 100), bool)
        inference[26:42, 18:66] = True
        blocked = capture._outside_source((0, 0, 100, 100), [0], [detection(0, 18), detection(1, 56)], inference)
        self.assertFalse(blocked[30, 25])
        self.assertFalse(blocked[30, 51])
        self.assertTrue(blocked[30, 55])
        self.assertTrue(blocked[30, 58])
        self.assertTrue(blocked[20, 95])

    def test_hue_is_inferred_and_unsupported_extensions_are_rejected(self):
        for rim in ((228, 42, 86), (17, 176, 208), (20, 226, 20)):
            source = np.full((110, 180, 3), 55, np.uint8)
            flags = np.zeros(source.shape[:2], np.uint8)
            for x in [26, 55, 84, 113, 142]:
                cv2.circle(source, (x, 55), 10, rim, -1)
                cv2.circle(source, (x, 55), 6, (255, 255, 255), -1)
                flags[43:68, x - 12 : x + 13] = 16
                if x <= 84:
                    flags[43:68, x - 12 : x + 13] |= 40
            updated = proposals._outlined_strokes(source, flags, 30)
            self.assertIsNotNone(updated)
            self.assertTrue(updated[55, 142])
            flags[55, 142] |= 64
            self.assertIsNone(proposals._outlined_strokes(source, flags, 30))
            flags[55, 142] &= 63
            source[43:68, 100:160] = 60
            self.assertIsNone(proposals._outlined_strokes(source, flags, 30))

    def test_flat_fallback_reuses_only_a_proven_plate_and_exact_ink(self):
        source = np.random.default_rng(32).integers(0, 256, (168, 216, 3), np.uint8)
        original = Image.fromarray(source)
        mask = np.zeros(source.shape[:2], bool)
        mask[44:124, 52:164] = True
        fallback = source.copy()
        fallback[mask] = 128
        clean = Image.fromarray(fallback)
        tile = Image.new("RGBA", (44, 36), (0, 0, 0, 255))
        text = Image.new("RGBA", original.size)
        text.paste(tile, (76, 60))
        ink = Image.alpha_composite(clean.convert("RGBA"), text).convert("RGB")
        box = (0, 0, 216, 168)
        row = {
            "unit_id": "a",
            "status": "automatic_composed",
            "cleanup_method": "removal_with_outlined_target",
            "removal_fallback": {
                "status": "removed_and_placed",
                "method": "local_surface_occlusion",
                "protected_source_pixels": 0,
                "bounds": box,
                "outlined_tile_bounds": [76, 60, 120, 96],
            },
            "reconstruction": {
                "status": "cleanup_candidate_only",
                "method": "learned_lama",
                "bounds": box,
                "selected_attempt": 1,
            },
        }
        artifacts = {
            "recovery-final-000-text.png": tile,
            "recovery-final-000-commit-mask.png": Image.fromarray(mask),
            "recovery-final-000-cleanplate.png": clean,
            "recovery-000-1-commit-mask.png": Image.fromarray(mask),
            "recovery-000-1-protected-mask.png": Image.fromarray(np.zeros_like(mask)),
            "recovery-000-1-cleanplate.png": original,
        }

        def regions():
            return json.loads(
                capture.capture(
                    clean, text, ink, [row], artifacts, np.zeros_like(mask), [], worker._png(ink), erase=mask
                )
            )["regions"]

        self.assertEqual(len(regions()), 1)
        self.assertFalse(proposals.proposals(original, ink, regions()))
        with patch("tralens.rendering.line_continuity.bridges", return_value=[]):
            offered = proposals.proposals(original, ink, regions(), teacher_review=True)
        self.assertEqual(len(offered), 1)
        after = worker.decode(worker._apply(ink, offered)[0])
        self.assertTrue(
            np.array_equal(after, Image.alpha_composite(original.convert("RGBA"), text).convert("RGB"))
        )
        artifacts["recovery-000-1-protected-mask.png"].putpixel((60, 70), 1)
        self.assertFalse(regions())
        artifacts["recovery-000-1-protected-mask.png"].putpixel((60, 70), 0)
        text.putpixel((85, 68), (255, 255, 255, 255))
        self.assertFalse(regions())
