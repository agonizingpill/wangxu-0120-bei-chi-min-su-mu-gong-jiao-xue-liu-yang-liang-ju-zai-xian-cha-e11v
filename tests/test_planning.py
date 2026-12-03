from concurrent.futures import ThreadPoolExecutor

from domain import seed
from runtime import storage
from runtime.errors import BusinessError
from tests.helpers import SampleCase


class PlanningCase(SampleCase):
    REQUEST = {"query": "rabbet gauge", "low_mm": 10, "high_mm": 60, "precision_mm": .2}
    THREE = ("LESSON-DEPTH", "LESSON-TRAVEL", "LESSON-START")

    def entry(self, lesson, ref=None, **overrides):
        item = {"lesson": lesson, **self.REQUEST, **overrides}
        if ref is not None:
            item["ref"] = ref
        return item

    def batch_plan(self, lessons=THREE, role="viewer", **overrides):
        return self.call("batch-plan",
                         {"items": [self.entry(lesson, **overrides) for lesson in lessons]}, role)

    def batch_reserve(self, refs, lessons=THREE, key=None):
        return self.call("batch-reserve",
                         {"items": [self.entry(lesson, ref=ref) for lesson, ref in zip(lessons, refs)]},
                         key=key)

    def receipt_state(self, ref):
        with storage.transaction(self.db, write=False) as conn:
            row = conn.execute("SELECT custody FROM loans WHERE ref=?", (ref,)).fetchone()
        return row["custody"] if row else None

    def add_free_gauge(self, code="TOOL-SPARE", seal="SEAL-SPARE", card="CAL-SPARE"):
        tool = {**seed.read("catalog")[0], "code": code, "seal": seal, "controlled": False}
        self.call("inventory-enter", tool, "admin")
        paper = {**seed.read("calibration")[0], "card": card, "tool": code, "seal": seal,
                 "measured": "2026-11-25", "expires": "2027-01-25"}
        draft = self.call("calibration-submit", paper)
        self.call("calibration-publish",
                  {"card": draft["card"], "digest": draft["digest"], "verifier": "Spare desk"}, "admin")
        return code


class BatchPlanningTests(PlanningCase):
    def test_planner_maximises_covered_lessons_before_total_score(self):
        plan = self.batch_plan()
        self.assertEqual(plan["day"], "2026-12-20")
        self.assertEqual((plan["lesson_count"], plan["matched_count"]), (3, 2))
        chosen = {row["lesson"]: row["tool"] for row in plan["assignments"]}
        # Every eligible pool has TOOL-DEPTH; the protected TOOL-OLD only serves on-site LESSON-DEPTH.
        self.assertEqual(chosen, {"LESSON-DEPTH": "TOOL-OLD", "LESSON-TRAVEL": "TOOL-DEPTH"})
        self.assertEqual(plan["total_score"],
                         round(sum(row["score"] for row in plan["assignments"]), 7))
        # The cardinality winner beats the greedy "every lesson grabs its own top rank" outcome.
        self.assertGreater(plan["matched_count"], 1)
        missed = {row["lesson"]: row for row in plan["unmatched"]}
        self.assertEqual(missed["LESSON-START"]["reason"],
                         "no free eligible specimen remains for this lesson")

    def test_batch_reserve_creates_exclusive_holds_and_releases_nothing_on_failure(self):
        result = self.batch_reserve(("LOAN-B1-D", "LOAN-B1-T", "LOAN-B1-S"))
        self.assertEqual([row["ref"] for row in result["assignments"]],
                         ["LOAN-B1-D", "LOAN-B1-T"])
        receipts = {row["lesson"]: row for row in result["assignments"]}
        self.assertEqual(receipts["LESSON-DEPTH"]["tool"], "TOOL-OLD")
        self.assertEqual(receipts["LESSON-TRAVEL"]["tool"], "TOOL-DEPTH")
        for ref in ("LOAN-B1-D", "LOAN-B1-T"):
            self.assertEqual(self.call("custody-statement", {"ref": ref})["receipt"]["custody"],
                             "reserved")
        # A conflicting duplicate receipt aborts the whole batch, leaving no partial reservation.
        with self.assertRaisesRegex(BusinessError, "Custody receipt already exists"):
            self.batch_reserve(("LOAN-B1-D", "LOAN-OTHER-T", "LOAN-OTHER-S"))
        fresh = self.batch_plan(("LESSON-START",))
        self.assertEqual(fresh["matched_count"], 0)

    def test_generated_sheets_support_the_normal_checkout_flow(self):
        result = self.batch_reserve(("LOAN-B1-D", "LOAN-B1-T", "LOAN-B1-S"))
        travel = next(row for row in result["assignments"] if row["lesson"] == "LESSON-TRAVEL")
        collected = self.checkout({"ref": travel["ref"], "seal": "SEAL-DEPTH"})
        self.assertEqual(collected["custody"], "collected")

    def test_two_concurrent_batches_keep_one_winner_and_replan_against_remainder(self):
        def compete(prefix):
            try:
                # Both batches reserve the same lesson: only TOOL-DEPTH is usable, so they collide.
                return self.call("batch-reserve", {"items": [
                    self.entry("LESSON-TRAVEL", ref=f"{prefix}-T")]})
            except BusinessError as error:
                return str(error)

        with ThreadPoolExecutor(max_workers=2) as bound:
            outcomes = list(bound.map(compete, ("LOAN-X", "LOAN-Y")))
        refusals = [value for value in outcomes if isinstance(value, str)]
        # A lock rejection, when it happens, names the physical collision.
        for text in refusals:
            self.assertIn("already assigned", text)
        # Regardless of which branch the scheduler took, the specimen has one active holder.
        holders = [ref for ref in ("LOAN-X-T", "LOAN-Y-T")
                   if self.receipt_state(ref) in ("reserved", "collected")]
        self.assertEqual(len(holders), 1)
        # The loser's re-plan against the remaining capacity finds nothing free.
        remaining = self.call("batch-plan",
                              {"items": [self.entry("LESSON-TRAVEL")]}, "viewer")
        self.assertEqual(remaining["matched_count"], 0)

    def test_viewer_cannot_create_reservations(self):
        with self.assertRaisesRegex(BusinessError, "Role cannot perform this command"):
            self.call("batch-reserve",
                      {"items": [self.entry("LESSON-TRAVEL", ref="LOAN-DENIED")]}, "viewer")

    def test_batch_rejects_cross_day_and_duplicate_lessons(self):
        duplicated = {"items": [self.entry("LESSON-DEPTH"), self.entry("LESSON-DEPTH")]}
        with self.assertRaisesRegex(BusinessError, "only once"):
            self.call("batch-plan", duplicated, "viewer")
        self.call("lesson-review", {"lesson": "LESSON-DEPTH", "revision": 2,
                                    "decision": "revoked"}, "admin")
        other = {**seed.read("labs")["lessons"][0], "code": "LESSON-OTHER",
                 "day": "2026-12-21", "room": "SHOP-WEST"}
        self.call("lesson-open", other)
        self.call("lesson-review", {"lesson": "LESSON-OTHER", "revision": 1,
                                    "decision": "approved"}, "admin")
        with self.assertRaisesRegex(BusinessError, "same teaching day"):
            self.call("batch-plan", {"items": [
                self.entry("LESSON-TRAVEL"), self.entry("LESSON-OTHER")]}, "viewer")


class ReplanTests(PlanningCase):
    TWO = ("LESSON-DEPTH", "LESSON-TRAVEL")

    def reserve_batch(self):
        return self.batch_reserve(("LOAN-B1-D", "LOAN-B1-T"), lessons=self.TWO)

    def test_withdrawn_calibration_releases_stale_hold_and_replans_with_free_tools(self):
        self.add_free_gauge()
        result = self.reserve_batch()
        depth = next(row for row in result["assignments"] if row["lesson"] == "LESSON-DEPTH")
        self.call("calibration-withdraw", {"card": "CAL-OLD"}, "admin")
        replanned = self.call("batch-replan", {"items": [
            {"lesson": "LESSON-DEPTH", "ref": depth["ref"], "new_ref": "LOAN-B2-D"}]})
        self.assertEqual(replanned["released"], ["LOAN-B1-D"])
        self.assertEqual(replanned["collected_untouched"], [])
        assignment = replanned["plan"]["assignments"][0]
        self.assertEqual(assignment["lesson"], "LESSON-DEPTH")
        self.assertIn(assignment["tool"], {"TOOL-DEPTH", "TOOL-SPARE"})
        self.assertEqual(assignment["ref"], "LOAN-B2-D")
        trail = self.call("custody-statement", {"ref": "LOAN-B1-D"})["trail"]
        self.assertEqual(trail[-1]["state"], "void")
        self.assertEqual(trail[-1]["memorandum"], "no current signed calibration")
        self.assertEqual(
            self.call("custody-statement", {"ref": "LOAN-B2-D"})["receipt"]["custody"],
            "reserved")

    def test_replan_without_free_tool_leaves_lesson_unmatched_but_keeps_audit(self):
        result = self.reserve_batch()
        depth = next(row for row in result["assignments"] if row["lesson"] == "LESSON-DEPTH")
        self.call("calibration-withdraw", {"card": "CAL-OLD"}, "admin")
        replanned = self.call("batch-replan", {"items": [
            {"lesson": "LESSON-DEPTH", "ref": depth["ref"]}]})
        self.assertEqual(replanned["released"], ["LOAN-B1-D"])
        self.assertEqual(replanned["plan"]["matched_count"], 0)
        self.assertEqual(replanned["plan"]["unmatched"][0]["lesson"], "LESSON-DEPTH")
        statement = self.call("custody-statement", {"ref": "LOAN-B1-D"})
        self.assertEqual(statement["receipt"]["custody"], "void")
        self.assertEqual(
            self.call("custody-statement", {"ref": "LOAN-B1-T"})["receipt"]["custody"],
            "reserved")

    def test_failed_replan_rolls_back_the_void_and_keeps_the_original_hold(self):
        self.add_free_gauge()
        result = self.reserve_batch()
        depth = next(row for row in result["assignments"] if row["lesson"] == "LESSON-DEPTH")
        travel = next(row for row in result["assignments"] if row["lesson"] == "LESSON-TRAVEL")
        self.call("calibration-withdraw", {"card": "CAL-OLD"}, "admin")
        # Reusing the sibling's live receipt as new_ref violates the distinct-receipt rule; the
        # whole re-planning transaction must roll back, including the void written above.
        with self.assertRaisesRegex(BusinessError, "Replacement custody receipt already exists"):
            self.call("batch-replan", {"items": [
                {"lesson": "LESSON-DEPTH", "ref": depth["ref"], "new_ref": travel["ref"]}]})
        # The original reservation is restored to its provisional hold, nothing was half-released.
        self.assertEqual(
            self.call("custody-statement", {"ref": depth["ref"]})["receipt"]["custody"],
            "reserved")
        self.assertEqual(
            self.call("custody-statement", {"ref": travel["ref"]})["receipt"]["custody"],
            "reserved")

    def test_replan_without_replacement_ref_aborts_and_restores_the_hold(self):
        self.add_free_gauge()
        result = self.reserve_batch()
        depth = next(row for row in result["assignments"] if row["lesson"] == "LESSON-DEPTH")
        self.call("calibration-withdraw", {"card": "CAL-OLD"}, "admin")
        with self.assertRaisesRegex(BusinessError, "fresh replacement custody receipt"):
            self.call("batch-replan", {"items": [
                {"lesson": "LESSON-DEPTH", "ref": depth["ref"]}]})
        # Rollback restores the original provisional hold despite an eligible tool existing.
        self.assertEqual(
            self.call("custody-statement", {"ref": depth["ref"]})["receipt"]["custody"],
            "reserved")
        self.assertEqual(self.receipt_state("LOAN-B2-D"), None)

    def test_cardinality_beats_individual_top_choice_when_tools_are_shared(self):
        # Two lessons, each ranks TOOL-DEPTH highest among its usable tools; a second free gauge
        # exists for one lesson. The planner covers both rather than giving both top picks to one.
        self.add_free_gauge()
        plan = self.batch_plan(("LESSON-TRAVEL", "LESSON-START"))
        self.assertEqual(plan["matched_count"], 2)
        chosen = {row["lesson"]: row["tool"] for row in plan["assignments"]}
        self.assertEqual(len(set(chosen.values())), 2)
        self.assertEqual(set(chosen), {"LESSON-TRAVEL", "LESSON-START"})

    def test_collected_loan_is_returned_untouched_while_sibling_is_replanned(self):
        self.add_free_gauge()
        result = self.reserve_batch()
        depth = next(row for row in result["assignments"] if row["lesson"] == "LESSON-DEPTH")
        travel = next(row for row in result["assignments"] if row["lesson"] == "LESSON-TRAVEL")
        travel_seal = self.call("custody-statement", {"ref": travel["ref"]})["receipt"]["seal"]
        self.checkout({"ref": travel["ref"], "seal": travel_seal})
        self.call("calibration-withdraw", {"card": "CAL-OLD"}, "admin")
        replanned = self.call("batch-replan", {"items": [
            {"lesson": "LESSON-DEPTH", "ref": depth["ref"], "new_ref": "LOAN-B2-D"},
            {"lesson": "LESSON-TRAVEL", "ref": travel["ref"]}]})
        self.assertEqual(replanned["collected_untouched"], ["LOAN-B1-T"])
        self.assertEqual(replanned["released"], ["LOAN-B1-D"])
        self.assertEqual(
            self.call("custody-statement", {"ref": "LOAN-B1-T"})["receipt"]["custody"],
            "collected")
        new_hold = next(row for row in replanned["plan"]["assignments"]
                        if row["lesson"] == "LESSON-DEPTH")
        self.assertEqual(new_hold["ref"], "LOAN-B2-D")
        self.assertIn(new_hold["tool"], {"TOOL-DEPTH", "TOOL-SPARE"})

    def test_healthy_holds_are_not_voided_by_replan(self):
        result = self.reserve_batch()
        depth = next(row for row in result["assignments"] if row["lesson"] == "LESSON-DEPTH")
        replanned = self.call("batch-replan", {"items": [
            {"lesson": "LESSON-DEPTH", "ref": depth["ref"], "new_ref": "LOAN-B2-D"}]})
        self.assertEqual(replanned["released"], [])
        self.assertEqual(replanned["plan"]["matched_count"], 0)
        self.assertEqual(
            self.call("custody-statement", {"ref": depth["ref"]})["receipt"]["custody"],
            "reserved")

    def test_reserve_is_idempotent_and_failed_batch_creates_no_reply(self):
        body = {"items": [self.entry("LESSON-TRAVEL", ref="LOAN-IDEM")]}
        first = self.call("batch-reserve", body, key="same-batch")
        self.assertEqual(first, self.call("batch-reserve", body, key="same-batch"))
        # A failed attempt rolls back and stores no reply, so its key remains usable afterwards.
        clashing = {"items": [self.entry("LESSON-TRAVEL", ref="LOAN-IDEM")]}
        with self.assertRaisesRegex(BusinessError, "already exists"):
            self.call("batch-reserve", clashing, key="retry-batch")
        fresh = {"items": [self.entry("LESSON-START", ref="LOAN-FRESH")]}
        # START has no free eligible specimen while TOOL-DEPTH is held: a valid empty allocation.
        outcome = self.call("batch-reserve", fresh, key="retry-batch")
        self.assertEqual(outcome["matched_count"], 0)
        self.assertEqual(self.call("batch-reserve", fresh, key="retry-batch"), outcome)
        # A different body under a used key is rejected by the standard idempotency contract.
        with self.assertRaisesRegex(BusinessError, "different body"):
            self.call("batch-reserve",
                      {"items": [self.entry("LESSON-START", ref="LOAN-OTHER")]}, key="same-batch")
