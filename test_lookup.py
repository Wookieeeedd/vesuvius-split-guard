from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ct_lookup import describe, indices, lookup, update


class NearestTests(unittest.TestCase):
    def test_equal_banks(self):
        codes = np.array([3, 5, 6, 1, 7, 7, 7, 4], np.uint8)
        chosen = indices(codes)
        baseline = (codes[:, None] & (1 << np.arange(3))) > 0
        self.assertTrue((chosen[:, :3].sum(0) == baseline.sum(0).min()).all())
        self.assertFalse((chosen[:, :3] & ~baseline).any())
        self.assertTrue(np.array_equal(chosen[:, -1], baseline[:, 0]))

    def test_ties(self):
        best = np.full((2, 2), -np.inf)
        idx = np.full((2, 2), -1)
        keep = np.array([[True, False], [True, True]])
        scores = np.array([[1., 1.], [-.2, -.1]])
        update(scores, keep, 10, best, idx)
        update(scores, keep, 12, best, idx)
        self.assertEqual(idx.tolist(), [[10, 11], [11, 11]])

    def test_two_orders_and_resume(self):
        rng = np.random.default_rng(42)
        image = rng.integers(1, 250, size=(24, 50, 17), dtype="u1")
        image[1:10, 1:10] = image[1:10, 21:30, ::-1]
        points = np.array([[5, 5], [5, 25], [13, 30], [15, 42]])
        query, ok = describe(image, points[:1])
        self.assertTrue(ok[0])
        memberships = np.ones((4, 4), bool)
        memberships[0, 1] = False
        memberships[1, 2] = False
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            target = Path(td)/"test.npz"
            result = lookup(query, points, image, memberships, target, batch=2)
            repeated = lookup(query, points, image, memberships, target, batch=2)
            for x, y in zip(result, repeated):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(result[0][:, 0, 0].tolist(), [0, 1])
            self.assertNotEqual(result[0][0, 0, 1], 0)
            self.assertNotEqual(result[0][1, 0, 2], 1)
            np.testing.assert_allclose(result[1][:, 0, 0], 1., atol=1e-6)

    def test_plane_offsets(self):
        rng = np.random.default_rng(4)
        image = rng.integers(1, 120, size=(9, 9, 17), dtype="u1")
        a, b = [describe(v, np.array([[4, 4]]))[0] for v in
                (image, image+np.arange(17, dtype="u1"))]
        np.testing.assert_allclose(a, b, atol=1e-6)
