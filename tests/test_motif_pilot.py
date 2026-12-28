"""Keep the pilot comparator independent of labels, with no Studio publication."""

from dataclasses import replace
from unittest import TestCase

from tools.motif_pilot import run, search
from tools.motif_pilot_cases import examples


class MotifPilotTests(TestCase):
    @classmethod
    def setUpClass(cls):
        """
        Build the same isolated UI and production views used by the report.
        """
        cls.cases = examples()

    def test_three_distinct_repeats_per_route(self):
        """
        Identify two-step UI paths and ordered cuts under changed clocks.
        """
        for query, *rows in self.cases.values():
            result = search(query, rows)
            self.assertEqual([hit["case"] for hit in result["hits"]], [2, 5, 8])
            self.assertTrue(all(hit["times_ms"] != query.times for hit in result["hits"]))
            self.assertEqual((result["examined"], result["stop"]), (8, "exhausted"))
            self.assertEqual(sum(result["rejected"].values()), 5)
            self.assertEqual(result["rejected"]["length"], 1)
            self.assertEqual(result["rejected"]["ordered_types"], 2)

    def test_structural_near_misses(self):
        """
        Shared endpoint, reversed path, missing step and unverified evidence all fail.
        """
        for name, rows in self.cases.items():
            query = rows[0]
            self.assertEqual(query.steps[-1], rows[3].steps[-1])
            self.assertEqual(tuple(reversed(query.steps)), rows[4].steps)
            self.assertLess(len(rows[1].steps), len(query.steps))
            for i in (1, 3, 4, 6, 7):
                self.assertFalse(search(query, [rows[i]])["hits"])
            self.assertEqual(rows[7].gap, "gap" if name == "ui" else "missing_material")

    def test_clock_identity_scope_and_budget(self):
        """
        Prevent injected labels, duplicate occurrences and truncated results from inflating counts.
        """
        for query, *rows in self.cases.values():
            repeat = replace(rows[1], case=999)
            tests = [query, repeat, repeat, replace(repeat, times=(8, 7, 6)),
                     replace(repeat, route="other"), replace(repeat, project="other"),
                     replace(repeat, pins=())]
            result = search(query, tests)
            self.assertEqual([hit["case"] for hit in result["hits"]], [999])
            self.assertEqual(result["rejected"], dict(scope=2, same_occurrence=2, clock=1, incomplete=1))
            short = search(query, rows, budget=2)
            self.assertEqual((short["stop"], short["examined"]), ("budget", 2))
            with self.assertRaises(ValueError):
                search(replace(query, gap="gap"), rows)

    def test_paired_metrics(self):
        """
        Compare both routes on identical rows without requiring a hardware-specific latency.
        """
        report = run(repeats=3)
        for route in ("ui", "production"):
            simple, ordered = report[route]["endpoint"], report[route]["ordered"]
            self.assertEqual(simple["precision_at_3"], 1/3)
            self.assertEqual(ordered["precision_at_3"], 1)
            self.assertLess(simple["rotated_precision_at_3"], ordered["rotated_precision_at_3"])
            for mode in (simple, ordered):
                self.assertEqual((mode["recall"], mode["coverage"]), (1, 1))
                self.assertGreaterEqual(mode["p95_us"], mode["p50_us"])
