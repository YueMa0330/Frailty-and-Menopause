"""Spline representation and person-time likelihood for pattern survival."""

import numpy as np
import pandas as pd
from pattern_models import PAT

SEEDS = {"HRS": 62347, "CHARLS": 62348}
GRID = np.arange(60, 100.01, 0.25)
AGE = GRID[::4]


def spline(age, knots, legacy=False):
    x = np.log(age)
    parts = [np.ones_like(x), x]
    if legacy:
        # Reconstruct the previous truncated powers, including the unrestricted
        # upper tail, for numerical comparison only. Omit the duplicate intercept.
        for j in range(2, len(knots)):
            k = knots[: j + 1]
            v = np.maximum(x - k[-1], 0) ** 3
            for z in k[:-1]:
                v -= (k[-1] - z) / (k[-1] - k[0]) * np.maximum(x - z, 0) ** 3
            v += (k[-2] - k[0]) / (k[-1] - k[0]) * np.maximum(x - k[-2], 0) ** 3
            parts.append(v / (k[-1] - k[0]) ** 2)
    else:
        # Harrell restricted cubic basis. The quadratic and cubic coefficients
        # above the final knot cancel, giving a linear tail in log age.
        k = knots
        for z in k[:-2]:
            v = np.maximum(x - z, 0) ** 3
            v -= (k[-1] - z) / (k[-1] - k[-2]) * np.maximum(x - k[-2], 0) ** 3
            v += (k[-2] - z) / (k[-1] - k[-2]) * np.maximum(x - k[-1], 0) ** 3
            parts.append(v / (k[-1] - k[0]) ** 2)
    return np.column_stack(parts)


def solve(X, py, events):
    """Scale via QR, iterate Fisher scoring with backtracking and verify score."""
    Q, R = np.linalg.qr(X, mode="reduced")
    t = R[:, 0] * np.log(events.sum() / py.sum())
    for i in range(60):
        eta = Q @ t
        mu = py * np.exp(eta)
        score = Q.T @ (events - mu)
        info = Q.T @ (Q * mu[:, None])
        step = np.linalg.solve(info, score)
        if score @ step < 1.0e-15:
            return np.linalg.solve(R, t)
        old = events @ eta - mu.sum()
        while True:
            yy = Q @ (t + step)
            if yy.max() < 100 and events @ yy - py @ np.exp(yy) >= old - 1.0e-10:
                break
            step *= 0.5
        t += step
    raise RuntimeError("The Poisson fit failed to converge")


class Model:
    def __init__(self, d):
        self.names = [p for p in PAT if (d.pattern == p).sum() >= 40]
        assert self.names[0] == "NoCMD"
        self.d = d = d[d.pattern.isin(self.names)].copy()
        assert d.id.is_unique and d.fu_years.gt(0).all()
        self.n = len(d)
        self.g = len(self.names)
        counts = np.ceil(d.fu_years.to_numpy()).astype(int)
        self.person = np.repeat(np.arange(self.n), counts)
        offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        age = d.age.to_numpy(float)
        assert np.array_equal(age, np.floor(age))
        self.time = np.minimum(1.0, d.fu_years.to_numpy()[self.person] - offset)
        assert (self.time > 0).all() and np.isclose(self.time.sum(), d.fu_years.sum())
        mid = age[self.person] + offset + self.time / 2
        self.mid, mi = np.unique(mid, return_inverse=True)
        self.last = np.cumsum(counts) - 1
        g = pd.Categorical(d.pattern, categories=self.names).codes.astype(int)
        self.cell = g[self.person] * len(self.mid) + mi
        self.events = d.death.to_numpy(float)
        self.length = self.g * len(self.mid)
        self.dummy = np.repeat(np.eye(self.g)[:, 1:], len(self.mid), axis=0)

    def fit(self, weights, legacy=False):
        w = weights[self.person]
        freq = np.bincount(self.cell, weights=w, minlength=self.length)
        py = np.bincount(self.cell, weights=w * self.time, minlength=self.length)
        ev = np.bincount(
            self.cell[self.last], weights=self.events * weights, minlength=self.length
        )
        assert ev.reshape(self.g, -1).sum(1).min() > 0
        # Exact type-7 quantiles at 1/6, ..., 5/6 of expanded person-intervals.
        cum = freq.reshape(self.g, -1).sum(0).cumsum()
        pos = (cum[-1] - 1) * np.linspace(0, 1, 7)[1:-1]
        idx = np.vstack([np.floor(pos), np.ceil(pos)])
        lo, hi = np.log(self.mid[np.searchsorted(cum, idx, side="right")])
        k = lo + (hi - lo) * (pos - np.floor(pos))
        assert np.all(np.diff(k) > 0)
        B = spline(self.mid, k, legacy)
        X = np.column_stack([np.tile(B, (self.g, 1)), self.dummy])
        theta = solve(X, py, ev)
        eta = spline(GRID, k, legacy) @ theta[:5]
        hazard = np.exp(eta[None, :] + np.r_[0.0, theta[5:]][:, None])
        H = np.cumsum((hazard[:, 1:] + hazard[:, :-1]) / 8.0, axis=1)
        surv = np.column_stack([np.ones(self.g), np.exp(-H[:, 3::4])])
        # Trapezoids over linearly interpolated annual survival agree exactly
        # with trapezoids over the annual endpoints themselves.
        rmst = np.column_stack(
            [np.trapezoid(surv[:, :26], axis=1), np.trapezoid(surv, axis=1)]
        )
        assert np.isfinite(surv).all() and (np.diff(surv, axis=1) <= 0).all()
        assert (rmst[:, 0] <= 25).all() and (rmst[:, 1] <= 40).all()
        return (
            np.column_stack(
                [
                    rmst[:, 0],
                    rmst[0, 0] - rmst[:, 0],
                    rmst[:, 1],
                    rmst[0, 1] - rmst[:, 1],
                ]
            ),
            surv,
            k,
        )
