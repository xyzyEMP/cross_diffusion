import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.native_navigation import NavigationMap, RouteUnavailable, astar, corridor_features


class NativeNavigationTests(unittest.TestCase):
    def make_map(self, grid, resolution=1.):
        temp = tempfile.TemporaryDirectory()
        path = Path(temp.name)
        metadata = {
            "origin_xy_m": [-2., -2.],
            "resolution_m": resolution,
            "shape_hw": list(grid.shape),
            "state_encoding": {str(i): name for i, name in enumerate(
                ("unknown", "free", "low_plant", "inflated_obstacle", "natural_landscape"))},
            "robot_radius_m": .35,
        }
        (path / "metadata.json").write_text(json.dumps(metadata))
        np.save(path / "traversability.npy", grid)
        return temp, NavigationMap(path)

    def test_nwu_grid_center_roundtrip(self):
        temp, nav = self.make_map(np.ones((5, 5), dtype=np.uint8))
        with temp:
            cells = np.array([[0, 0], [3, 1]])
            np.testing.assert_array_equal(nav.cells(nav.xy(cells)), cells)

    def test_astar_forbids_diagonal_corner_cutting(self):
        cost = np.array([[1., np.inf], [np.inf, 1.]])
        self.assertIsNone(astar(cost, (0, 0), (1, 1)))

    def test_reference_length_is_unit_cost_not_weighted_route_length(self):
        grid = np.zeros((5, 22), dtype=np.uint8)
        grid[2, 1:21] = 4
        grid[1, 1:21] = 1
        grid[3, 1:21] = 1
        temp, nav = self.make_map(grid)
        with temp:
            start, goal = nav.xy([2, 1]), nav.xy([2, 20])
            _, _, diagnostics = nav.route(start, goal, radius=40.)
            reference = nav.reference_length(start, goal, radius=40.)
            self.assertAlmostEqual(reference, 19.)
            self.assertGreater(diagnostics["route_length_m"], reference)

    def test_collision_checks_intermediate_segment_cells(self):
        grid = np.ones((10, 10), dtype=np.uint8)
        grid[5, 5] = 3
        temp, nav = self.make_map(grid)
        with temp:
            path = nav.xy([[5, 2], [5, 8]])
            self.assertTrue(nav.collides(path))
            self.assertFalse(nav.collides(nav.xy([[2, 2], [2, 8]])))

    def test_corridor_features_preserve_turn_frame_and_width(self):
        world = np.array([[10., 10.], [10., 20.], [10., 30.]])
        widths = np.ones(3)
        maps, reference = corridor_features(world, widths, np.array([10., 10.]), np.pi / 2)
        self.assertEqual(maps["point_position"].shape, (2, 3, 20, 2))
        np.testing.assert_allclose(maps["point_position"][0, 0, 0], [0., 0.])
        np.testing.assert_allclose(maps["point_position"][0, 1, 0], [0., 1.], atol=1e-7)
        np.testing.assert_allclose(reference["position"][0, 0], [0., 0.])
        np.testing.assert_allclose(reference["vector"][0, 0], [1., 0.], atol=1e-7)

    def test_map_metadata_rejects_other_robot_inflation_radius(self):
        temp, nav = self.make_map(np.ones((5, 5), dtype=np.uint8))
        with temp:
            metadata = dict(nav.metadata, robot_radius_m=.5)
            (nav.path / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "0.35 m"):
                NavigationMap(nav.path)


if __name__ == "__main__":
    unittest.main()
