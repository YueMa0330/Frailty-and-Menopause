"""S3a. Fit masked k-means to the analysis panel. Recompute full dip, ARIs and silhouettes.

The cohort's documented seed and masking rules are used. Distances here use
only jointly observed bins in both squared terms of the pairwise numerator.
"""

from settings import OUT as BASE_OUTPUT
from settings import ROOT

OUT = BASE_OUTPUT / "diagnostics"


import numpy as np
import pandas as pd
from diptest import diptest
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

RES = ROOT / "submission/release_v9/results"
COHORTS = ["HRS", "ELSA", "CHARLS", "SHARE", "KLoSA", "MHAS"]


def standardize(x):
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    return mu, np.where(sd > 0, sd, 1)


def prepare(x, center_scale):
    mean, sd = center_scale
    mask = np.isfinite(x)
    z = np.where(mask, (x - mean) / sd, 0.0)
    return z, mask.astype(float), mask.sum(1), (z * z).sum(1)


def distance(a, centers):
    z, mask, count, sq = a
    return np.maximum(
        (sq[:, None] - 2 * (z @ centers.T) + mask @ (centers**2).T) / count[:, None],
        0.0,
    )


def fit(a, k, seed=42, starts=20):
    z, mask, count, sq = a
    n = len(z)
    rng = np.random.default_rng(seed)
    best = np.inf
    for rep in range(starts):
        centers = np.empty((k, z.shape[1]))
        centers[0] = z[rng.integers(n)]
        nearest = np.full(n, np.inf)
        for j in range(1, k):
            c = centers[j - 1]
            nearest = np.minimum(
                nearest, np.maximum((sq - 2 * (z @ c) + mask @ (c * c)) / count, 0.0)
            )
            centers[j] = z[rng.choice(n, p=nearest / nearest.sum())]
        labels = np.full(n, -1)
        for i in range(300):
            updated = distance(a, centers).argmin(1)
            if np.array_equal(labels, updated):
                break
            labels = updated
            for j in range(k):
                group = labels == j
                assert group.any()
                denom = mask[group].sum(0)
                centers[j] = np.where(
                    denom > 0, z[group].sum(0) / np.maximum(denom, 1), centers[j]
                )
        else:
            raise ValueError("k-means did not converge")
        loss = distance(a, centers)[np.arange(n), labels].sum()
        if loss < best:
            best, result = loss, (labels.copy(), centers.copy())
    return result


def silhouettes(a, assignments, chunk=300):
    z, mask, _, _ = a
    n = len(z)
    sq = z * z
    indicators = np.column_stack([np.eye(k)[lab] for k, lab in assignments.items()])
    result = {k: np.zeros(n) for k in assignments}
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        s = slice(start, end)
        shared = mask[s] @ mask.T
        distance2 = sq[s] @ mask.T + mask[s] @ sq.T - 2 * (z[s] @ z.T)
        d = np.sqrt(np.maximum(distance2 / np.maximum(shared, 1.0), 0.0))
        valid = shared >= 2
        valid[np.arange(end - start), np.arange(start, end)] = False
        d[~valid] = 0.0
        denom = valid.astype(float) @ indicators
        means = np.where(denom > 0, (d @ indicators) / np.maximum(denom, 1.0), np.inf)
        j = 0
        for k, labels in assignments.items():
            block = means[:, j : j + k]
            ix = np.arange(end - start), labels[s]
            own = block[ix].copy()
            block[ix] = np.inf
            other = block.min(1)
            large = np.maximum(own, other)
            use = np.isfinite(large) & (large > 0)
            result[k][s][use] = (other[use] - own[use]) / large[use]
            j += k
    return {k: v.mean() for k, v in result.items()}


def stability(x, labels):
    rng = np.random.default_rng(49)
    score = []
    for b in range(100):
        sample = x[rng.integers(0, len(x), len(x))]
        stats = standardize(sample)
        _, centers = fit(prepare(sample, stats), 2, seed=43 + b, starts=5)
        pred = distance(prepare(x, stats), centers).argmin(1)
        score.append(adjusted_rand_score(labels, pred))
    return np.mean(score), np.std(score, ddof=1)


def main():
    d = pd.read_csv(
        ROOT / "derived/multicohort_fi_panel_v4.csv",
        usecols=["cohort", "pid", "fi", "agey_std"],
        low_memory=False,
    )
    d = d.loc[d.fi.notna() & d.agey_std.ge(50) & d.agey_std.lt(85)].copy()
    d["agebin"] = d.agey_std // 5
    d["pid"] = d.pid.astype(str)
    features = pd.read_csv(RES / "cluster_kmeans_v9_features.csv", dtype={"pid": str})
    gbtm = pd.read_csv(RES / "fi_gbtm_assignments.csv", dtype={"pid": str})
    orig = pd.read_csv(RES / "cluster_kmeans_v9_stability.csv").set_index("cohort")
    rows, diagnostics = [], []
    for c in COHORTS:
        wide = (
            d.loc[d.cohort.eq(c)]
            .pivot_table(index="pid", columns="agebin", values="fi", aggfunc="mean")
            .dropna(thresh=3)
        )
        x = wide.to_numpy(float)
        features_c = (
            features.loc[features.cohort.eq(c)].set_index("pid").loc[wide.index]
        )
        g = gbtm.loc[gbtm.cohort.eq(c)].set_index("pid")
        joined = features_c.join(g[["group"]], how="inner", validate="1:1")
        assert len(joined) == len(x) == orig.loc[c, "n_persons"]
        prepared = prepare(x, standardize(x))
        zmean = prepared[0].sum(1) / prepared[2]
        np.testing.assert_allclose(zmean, features_c.zmean, atol=1e-12)
        dip, p = diptest(zmean)
        labels = {k: fit(prepared, k)[0] for k in range(2, 6)}
        ari_check = adjusted_rand_score(labels[2], features_c.cluster_rank)
        assert ari_check == 1, (c, ari_check)
        si = silhouettes(prepared, labels)
        shares = {k: np.bincount(lab).min() / len(x) for k, lab in labels.items()}
        ksel = max((k for k in si if shares[k] >= 0.05), key=si.get)
        assert ksel == 2, (c, si, shares)
        for k in si:
            diagnostics.append(
                dict(
                    cohort=c,
                    k=k,
                    silhouette=si[k],
                    min_share=shares[k],
                    selected=k == ksel,
                )
            )
        boot, sd = stability(x, labels[2])
        assert np.isclose(boot, orig.loc[c, "bootstrap_ARI_mean"], atol=0.002), (
            c,
            boot,
        )
        high = features_c.cluster_rank.eq(2).to_numpy()
        assert zmean[high].mean() > zmean[~high].mean()
        row = dict(
            cohort=c,
            n=len(x),
            low_n=int((~high).sum()),
            high_n=int(high.sum()),
            high_pct=high.mean() * 100,
            k=ksel,
            silhouette=si[2],
            bootstrap_ari=boot,
            bootstrap_ari_sd=sd,
            gbtm_k=g.group.nunique(),
            overlap_n=len(joined),
            gbtm_ari=adjusted_rand_score(joined.cluster_rank, joined.group),
            dip=dip,
            dip_pvalue=p,
            gbtm_n=len(g),
            gbtm_mean_max_posterior=g.post_max.mean(),
            historical_silhouette=orig.loc[c, "silhouette"],
        )
        print(row, flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "S3a.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "kmeans_selection.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
