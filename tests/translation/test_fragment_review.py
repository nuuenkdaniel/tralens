import unittest
from dataclasses import replace
from unittest.mock import patch

from PIL import Image

from tests.translation import test_workflow as fixtures
from tralens.ocr.automatic_units import propose_page_from_boxes
from tralens.ocr.types import Text_Box
from tralens.translation import fragment_review as review, luna


class FragmentValidation(unittest.TestCase):
    def setUp(self):
        self.first = review.Fragment((0,), (30, 30, 55, 75), "あ", True, (7,))
        self.second = review.Fragment((1, 2), (38, 50, 113, 75), "りがとう", False, (7,))
        self.row = dict(crop=0, letters="AB", source="ありがとう")

    def accept(self, *rows, first=None, second=None):
        return review.accepted([[first or self.first, second or self.second]], list(rows))

    def test_complete_reading_and_only_complete_targets(self):
        self.assertEqual(self.accept(self.row), [dict(ids=[0, 1, 2], reading="ありがとう")])
        for bad in (
            None,
            1,
            {},
            dict(self.row, crop=True),
            dict(self.row, crop=-1),
            dict(self.row, letters="AZ"),
            dict(self.row, letters="AA"),
            dict(self.row, letters=["A", "B"]),
            dict(self.row, source="りがとう"),
            dict(self.row, source="ありがとう\x01"),
            dict(self.row, source="ありがとう" * 11),
            dict(self.row, source="Thanks"),
            dict(self.row, source="あしたは"),
        ):
            with self.subTest(bad=bad):
                self.assertEqual(self.accept(bad), [])
        self.assertEqual(self.accept(self.row, dict(self.row, letters="BA")), [])
        self.assertEqual(self.accept(self.row, second=replace(self.second, regions=(4,))), [])
        self.assertEqual(self.accept(self.row, second=replace(self.second, bounds=(180, 50, 249, 75))), [])

    def test_review_cannot_use_part_of_one_uncertain_block_for_both(self):
        sound = replace(self.first, text="ゴゴン")
        caption = replace(self.second, text="気をつけて危険", uncertain=True)
        self.assertEqual(self.accept(dict(self.row, source="気をつけて！"),
                                     first=sound, second=caption), [])
        self.assertTrue(self.accept(dict(self.row, source="気をつけて危険ゴゴン"),
                                    first=sound, second=caption))

    def test_repeated_beats_and_whole_labels_stay_independent(self):
        for sound in ("ドン", "톡", "啪"):
            first = replace(self.first, text=sound)
            second = replace(self.second, text=sound)
            self.assertEqual(self.accept(dict(self.row, source=sound * 2), first=first, second=second), [])
        self.assertEqual(
            self.accept(
                dict(self.row, source="一二三四五六七八"),
                first=replace(self.first, text="一二三四"),
                second=replace(self.second, text="五六七八"),
            ),
            [],
        )

    def test_transitive_links_do_not_join_disconnected_subsets(self):
        last = replace(self.first, ids=(3,), text="ね", bounds=(109, 50, 140, 75))
        group = [self.first, self.second, last]
        self.assertEqual(review.accepted([group], [dict(self.row, letters="AC", source="あね")]), [])
        result = review.accepted([group], [dict(self.row, letters="ACB", source="あねりがとう")])
        self.assertEqual(result, [dict(ids=[0, 3, 1, 2], reading="あねりがとう")])


class FragmentWorkflow(unittest.TestCase):
    def setUp(self):
        f = self.f = fixtures.WorkflowTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        Image.new("RGB", (360, 220), "white").save(f.image)
        boxes = [
            Text_Box(i, 0.54, [[x, y], [r, y], [r, b], [x, b]], label)
            for i, x, y, r, b, label in (
                (0, 30, 30, 55, 75, "あ"),
                (1, 38, 50, 113, 75, "りがとう"),
                (2, 225, 100, 315, 130, "どうぞ"),
            )
        ]
        f.boxes = boxes
        f.engine.raw_detections = [boxes]
        f.engine.automatic_unit_proposals = [self.propose()]

    def propose(self):
        return propose_page_from_boxes(
            self.f.boxes, str(self.f.image), complementary_ownership=True, regroup_companions=True
        )

    def run_review(self, attempts, error=None, mode="reviewed"):
        def infer(directory, model, prompt, paths, schema, timeout):
            self.assertEqual(len(paths), 1)
            with Image.open(paths[0]) as sheet:
                self.assertGreater(sheet.width, 2 * sheet.height - 100)
            if error:
                raise error
            return {"joins": [dict(crop=0, letters="AB", source="ありがとう")]}

        def decide(rows, **kwargs):
            return {
                r["id"]: dict(
                    id=r["id"],
                    source=r.get("combined_crop_reading", r["ocr"]),
                    english="Thanks!",
                    category="translation",
                    reason="dialogue",
                )
                for r in rows
            }

        with (
            patch("tralens.translation.discovery.propose", return_value=[]),
            patch.object(review.frontier, "infer", side_effect=infer) as call,
            patch.object(luna, "decide", side_effect=decide) as translate,
        ):
            state = self.f.run_flow(
                model="gpt-6.1-terra",
                run_local_model=True,
                max_attempts=attempts,
                translation_policy="coverage-first",
                luna_mode=mode,
            )
        self.assertEqual(state["status"], "complete", state["error"])
        self.assertEqual(translate.call_count, 1)
        return state, call.call_count, translate.call_args.args[0]

    def test_new_binding_replays_and_original_detections_remain_immutable(self):
        state, calls, rows = self.run_review(3)
        self.assertEqual((calls, state["attempts"], len(rows)), (1, 3, 2))
        self.assertEqual(
            [r.get("combined_crop_reading") for r in rows if r.get("combined_crop_reading")], ["ありがとう"]
        )
        self.assertEqual(state["frontier_discovery"]["joins"], [dict(ids=[0, 1], reading="ありがとう")])
        self.assertCountEqual([r["unit"]["member_ids"] for r in state["units"]], [[0, 1], [2]])
        self.assertTrue(all(u["binding_current"] for u in state["units"]))
        self.assertNotIn("frontier_fragments", self.f.boxes[0].ocr_metadata)
        self.assertEqual(len(self.propose().proposals), 3)

    def test_last_call_is_saved_for_translation(self):
        state, calls, rows = self.run_review(2)
        self.assertEqual((calls, state["attempts"], len(rows)), (0, 2, 3))

    def test_page_mode_has_no_additional_request(self):
        state, calls, rows = self.run_review(4, mode="page")
        self.assertEqual((calls, state["attempts"], len(rows)), (0, 2, 3))

    def test_bad_response_or_transport_failure_keeps_all_targets(self):
        state, calls, rows = self.run_review(3, RuntimeError("unavailable"))
        self.assertEqual((calls, state["attempts"], len(rows)), (1, 3, 3))
        self.assertEqual(state["frontier_discovery"]["fragment_error"], "unavailable")

    def test_malformed_and_stale_hints_are_not_installed(self):
        for ids in ([0, 1, 1], [0, False], [0, {}], [], [1, 0], [0, 11]):
            self.f.boxes[0].ocr_metadata["frontier_fragments"] = dict(ids=ids, reading="ありがとう")
            self.assertEqual(len(self.propose().proposals), 3)
        self.f.boxes[0].ocr_metadata.pop("frontier_fragments")
        self.assertEqual(
            review.apply(self.f.engine, self.f.image, [dict(ids=[0, 111], reading="ありがとう")]), []
        )
        self.assertIs(self.f.engine.raw_detections[0], self.f.boxes)
