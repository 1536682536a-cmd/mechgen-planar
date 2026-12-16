import unittest
from math import dist

from mechgen import FAMILIES, FOUR, SIX_COUPLER, SIX_INPUT, Task, Topology, evaluate, pose
from mechgen.geometry import ClosureError, clearance, intersection


class GeometryTests(unittest.TestCase):
    def test_links_close_on_one_branch(self):
        for graph in FAMILIES.values():
            for angle in range(30, 151):
                p = pose(Task(), graph, graph.initial, angle)
                for (i, j), length in zip(graph.links, graph.initial):
                    self.assertAlmostEqual(dist(p[i], p[j]), length, places=9)
                for a, b, c in ["BDC", "EGF"] if graph.host else ["BDC"]:
                    x, y = p[a]
                    self.assertGreater(
                        (p[b][0] - x) * (p[c][1] - y) - (p[b][1] - y) * (p[c][0] - x), 0
                    )

    def test_six_bars_have_distinct_graphs(self):
        self.assertIn((1, 4), SIX_INPUT.joints)
        self.assertIn((2, 4), SIX_COUPLER.joints)
        for g in [SIX_INPUT, SIX_COUPLER]:
            p = pose(Task(), g, g.initial, 73)
            i, j = g.host
            self.assertAlmostEqual(dist(p[i], p["E"]), 0.6 * dist(p[i], p[j]))

    def test_contact_is_not_first_margin_violation(self):
        r = evaluate(Task(), FOUR, FOUR.initial)
        self.assertEqual(r.status, "collision")
        self.assertEqual(r.first_contact.link, "BC")
        self.assertEqual(r.first_contact.detected_deg, 67.5)
        self.assertLess(r.first_margin.detected_deg, r.first_contact.detected_deg)
        self.assertAlmostEqual(r.travel_deg, 37.524544, places=5)
        self.assertTrue(evaluate(Task(), FOUR, FOUR.initial, 1).passed)

    def test_invalid_or_singular_cases(self):
        with self.assertRaises(ValueError):
            Task(margin=0)
        with self.assertRaises(ValueError):
            Task(obstacle=(float("nan"), 1))
        with self.assertRaises(ValueError):
            Topology("invalid", "AC")
        with self.assertRaises(ValueError):
            evaluate(Task(), FOUR, (30, 90))
        with self.assertRaises(ClosureError):
            intersection((0, 0), (2, 0), 1, 1, 1)
        self.assertEqual(evaluate(Task(), FOUR, (30, 10, 10)).status, "closure_failure")

    def test_distances_to_segment_and_endpoints(self):
        t = Task(obstacle=(0, 0), radius=1)
        self.assertAlmostEqual(clearance(t, (-3, 2), (3, 2)), 1)
        self.assertAlmostEqual(clearance(t, (3, 4), (5, 4)), 4)
        self.assertAlmostEqual(clearance(t, (5, 4), (3, 4)), 4)
        self.assertAlmostEqual(clearance(t, (-3, 0), (3, 0)), -1)
