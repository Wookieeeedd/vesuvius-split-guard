from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np

from split_guard import area, counts, repack, restore, window_sum


from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist

from pooled_geometry import Protected, balls, footprint_flags


@dataclass(frozen=True)
class Patch:
    bbox: tuple
    segment: object
    is_validation: bool = False
    is_unlabeled: bool = False


def record(i, j, side=4, val=False):
    return Patch((2, i, j, 19, i+side, j+side), SimpleNamespace(segment_name="train"), val)


def brute(s, b, side, grid):
    best = []
    left = s.copy()
    while True:
        valid = [(int(left[i:i+side, j:j+side].sum()), -i, -j)
                 for i in range(0, len(s)-side+1, grid)
                 for j in range(0, s.shape[1]-side+1, grid)
                 if not b[i:i+side, j:j+side].any()]
        n, i, j = max(valid, default=(0, 0, 0))
        if not n:
            return best
        best.append((-i, -j, n))
        left[-i:-i+side, -j:-j+side] = False


class TestRestore(unittest.TestCase):
    def test_exhaustive_integer_starts(self):
        rng = np.random.default_rng(20261220)
        for side in (1, 2, 3, 4, 8, 11):
            for grid in (1, 2, 4):
                for _ in range(4):
                    sup = rng.random((11, 12)) < .1
                    danger = rng.random(sup.shape) < .02
                    expected = brute(sup, danger, side, grid)
                    got, ceiling = restore(sup, danger, [], side, 200, grid=grid)
                    self.assertEqual(expected, got)
                    self.assertEqual(ceiling, sum(v for _, _, v in expected))

    def test_keep_exposure_and_labels(self):
        s = np.zeros((12, 12), bool)
        s[2:4, 2:4] = True
        s[8, 8] = True
        risk = np.zeros_like(s)
        risk[9, 9] = True
        entries = [record(0, 0), record(1, 1), record(6, 6), record(6, 6, val=True)]
        plans, detail = repack(entries, risk, s, "train", side=4)
        self.assertEqual(detail["recoverable"], 1)
        self.assertEqual(len(plans["matched"]), 3)
        self.assertEqual(np.count_nonzero(s & (counts(plans["drop"], s.shape)>0)), 4)
        for p in (plans["add"], plans["matched"]):
            self.assertTrue((counts(p, s.shape)[s]>0).all())
            self.assertEqual([x is entries[-1] for x in p if x.is_validation], [True])
            self.assertFalse(any(risk[area(x)].any() for x in p if not x.is_validation))

    def test_cannot_exchange_or_cross_void(self):
        s = np.zeros((11, 11), bool)
        s[0, 0] = s[8, 8] = True
        risk = np.zeros_like(s)
        risk[9, 9] = True
        plans, _ = repack([record(0, 0), record(7, 7)], risk, s, "train", side=4)
        self.assertEqual(len(plans["add"]), 2)
        self.assertEqual(plans["matched"], plans["drop"])
        risk[8, 8] = True
        plans, _ = repack([record(0, 0), record(7, 7)], risk, s, "train", side=4)
        self.assertEqual(plans["add"], plans["drop"])

    def test_noop_empty_validation_or_distant_case(self):
        s = np.ones((5, 6), bool)
        originals = [record(0, 0), record(1, 1), record(0, 0, val=True)]
        plans, _ = repack(originals, ~s, s, "train", side=4)
        for entries in plans.values():
            self.assertEqual(entries, originals)

    def test_bad_values(self):
        a = np.zeros((4, 6), bool)
        with self.assertRaises(ValueError):
            window_sum(a, 9)
        with self.assertRaises(ValueError):
            restore(a, a, [], 4, 1, grid=0)


def mesh(n=12, m=13):
    y, x = np.indices((n, m))
    return np.stack((20*x+10., 20*y+12., 50.+x*.25+y*.5), -1).astype("f")


def mapped(surface, coords, dy, dx):
    uv = (4.*coords+[dy, dx]).T/20
    return np.stack([map_coordinates(ch, uv, order=1, output="f8")
                     for ch in np.moveaxis(surface, -1, 0)], -1)


def independent(surface, coords):
    centre = mapped(surface, coords, 1.5, 1.5)
    radius = np.zeros(len(coords))
    for dy in (0, 3):
        for dx in (0, 3):
            loc = mapped(surface, coords, dy, dx)
            radius = np.maximum(radius, np.linalg.norm(loc-centre, axis=1))
    return centre, radius


class TestCell(unittest.TestCase):
    def test_corner_hull(self):
        rng = np.random.default_rng(16)
        m = mesh().astype(float) + rng.normal(size=(12, 13, 3))*1.8
        coords = np.indices((50, 50)).reshape(2, -1).T
        p, r, ok = balls(m, *coords.T)
        self.assertTrue(ok.all())
        q, s = independent(m, coords)
        np.testing.assert_allclose(q, p, atol=1e-10)
        np.testing.assert_allclose(r, s, atol=1e-10)
        for i in range(10):
            dy, dx = rng.random(2)*3
            self.assertTrue(np.all(np.linalg.norm(mapped(m, coords, dy, dx)-p, axis=1) <= r+1e-10))

    def test_against_every_pair(self):
        rng = np.random.default_rng(17)
        m = mesh()+rng.uniform(-4, 4, size=(12, 13, 3))
        b = mesh()+rng.uniform(-4, 4, size=(12, 13, 3))
        a = np.ones((30, 32), bool)
        v = (rng.random((31, 32)) < .018)
        qp, qr = independent(m, np.argwhere(a))
        tp, tr = independent(b, np.argwhere(v))
        for radius in (1, 8, 24):
            expected = (cdist(qp, tp) <= radius+qr[:, None]+tr+1e-7).any(1)
            blocked, _ = footprint_flags(a, m, v, b, side=4, radius=radius)
            np.testing.assert_array_equal(expected.reshape(a.shape), blocked)

    def test_unknown_and_mismatched_target(self):
        broken = mesh()
        broken[2, 2] = np.nan
        mask = np.ones((30, 30), bool)
        with self.assertRaises(ValueError):
            Protected(broken, mask, 80., 2)
        blocked, report = footprint_flags(mask, broken, mask, mesh()+1000, side=3)
        self.assertEqual(int(blocked.sum()), report["unknown"])
        self.assertTrue(blocked[8, 8])
        self.assertFalse(blocked[21, 21])


if __name__ == "__main__":
    unittest.main()
