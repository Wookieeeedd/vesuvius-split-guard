import unittest

import numpy as np

from probe import fit, moment, features, score


class ProbeChecks(unittest.TestCase):
    def test_ridge(self):
        rng = np.random.default_rng(20261220)
        x = rng.normal(size=(90, 7))
        x[:, 4] = 77
        y = rng.integers(2, size=len(x))
        w = rng.uniform(.25, 1, len(x))
        sol = fit(moment(x[:50], y[:50], w[:50])+moment(x[50:], y[50:], w[50:]))
        w /= w.sum()
        mu = w @ x
        sd = np.maximum(1e-4, np.sqrt(w @ np.square(x-mu)))
        design = np.column_stack(((x-mu)/sd, np.ones(len(x))))
        penalty = np.diag([.1]*7+[0])
        coef = np.linalg.lstsq(np.vstack((np.sqrt(w[:, None])*design, penalty)),
                               np.r_[np.sqrt(w)*y, np.zeros(8)], rcond=None)[0]
        np.testing.assert_allclose(x @ sol[:-1]+sol[-1], design@coef, rtol=0, atol=1e-9)

    def test_edges(self):
        rng = np.random.default_rng(6)
        image = rng.integers(0, 250, size=(17,128,128), dtype="u1")
        image[1] = 0
        for y, x in ((0, 0), (0, 127), (127, 127), (84, 37)):
            feat = features(image, np.array([y]), np.array([x]))[0]
            for i, r in enumerate((1, 4, 12)):
                for z, c in enumerate(image[:, y, x]):
                    patch = image[z, max(0,y-r):y+r+1, max(0,x-r):x+r+1]
                    ref = float(c) - patch[patch>0].mean() if c else 0
                    self.assertAlmostEqual(ref, feat[17+i*17+z])

    def test_tied_scores(self):
        res = score(np.array([1, 0, 1, 0], bool), np.array([.5]*4))
        for k, expected in (("ap", .5), ("auc", .5), ("fpr80", .8), ("fp50", 2)):
            self.assertAlmostEqual(res[k], expected)
        self.assertIsNone(score(np.zeros(4, bool), np.arange(4.))["ap"])
