"""Regression cases where face and diagonal links or periodic seams disagree."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_native_geometry import link_graph, periodic_clearance, widest_path


class TestNativeGeometry(unittest.TestCase):
    def test_diagonal_contact(self):
        pore = np.eye(3, dtype=bool)
        self.assertEqual(link_graph(pore, 4, False)["components"], 3)
        self.assertEqual(link_graph(pore, 8, False)["spanning_components"], 1)
        self.assertEqual(link_graph(pore, 4, False)["spanning_components"], 0)

    def test_seam_path_and_no_x_wrap(self):
        pore = np.array([[1, 0, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]], dtype=bool)
        self.assertEqual(link_graph(pore, 4, False)["spanning_components"], 0)
        self.assertEqual(link_graph(pore, 4, True)["spanning_components"], 1)
        self.assertEqual(widest_path(periodic_clearance(pore)), 1)
        pore[1] = False
        self.assertEqual(link_graph(pore, 8, True)["components"], 2)
        self.assertIsNone(widest_path(periodic_clearance(pore)))

    def test_periodic_channel_clearance(self):
        pore = np.ones((6, 7), dtype=bool)
        pore[:, 2:4] = False
        np.testing.assert_array_equal(
            periodic_clearance(pore)[0], [2, 1, 0, 0, 1, 2, 3]
        )
        self.assertEqual(widest_path(periodic_clearance(pore)), 3)
