"""Compare basic and adjusted estimates in the same complete cases."""

import numpy as np
import pandas as pd
from pattern_models import PAT, wald
from statsmodels.api import Logit, PHReg

STATS = ["estimate", "ci_low", "ci_high", "p_value"]


def estimate(fit, i):
    return dict(estimate=np.exp(fit.params[i]), **wald(fit.params[i], fit.bse[i]))


def odds(d, adjusted):
    ref = d.pattern.eq("NoCMD")
    for p in PAT[1:]:
        case = d.pattern.eq(p)
        g = d[ref | case]
        row = dict(pattern=p, n=int(case.sum()), n_ref=int(ref.sum()))
        if row["n"] < 40 or row["n_ref"] < 50:
            yield dict(**row, status="excluded: n<40 or reference n<50")
            continue
        age = (g.age - 60) / 10
        x = [
            np.ones(len(g)),
            (50 - g.menopause_age) / 10,
            age,
            age**2,
            (g.birth_year - 1950) / 10,
        ]
        if adjusted:
            x.extend([g.education, g.ever])
        model = Logit(
            g.pattern.eq(p).to_numpy(int), np.column_stack(x), missing="raise"
        )
        fit = model.fit(disp=False)
        assert (
            fit.mle_retvals["converged"]
            and np.abs(model.score(fit.params)).max() < 1e-4
        )
        yield dict(**row, status="estimated", **estimate(fit, 1))


def mortality(d, adjusted, cutoff):
    included = [p for p in PAT[1:] if d.pattern.eq(p).sum() >= cutoff]
    g = d[d.pattern.isin(["NoCMD"] + included)]
    ref = g[g.pattern.eq("NoCMD")]
    x = [g.pattern.eq(p).to_numpy(float) for p in included] + [
        (g.birth_year - 1950) / 10
    ]
    if adjusted:
        x.extend([g.education, g.ever])
    start = g.entry_age if "entry_age" in g else g.age
    entry = np.nextafter(start.to_numpy(float), np.inf)
    assert np.all(entry <= g.exit_age) and np.all(g.fu_years > 0)
    model = PHReg(
        g.exit_age.to_numpy(float),
        np.column_stack(x),
        status=g.death.to_numpy(int),
        entry=entry,
        ties="efron",
        missing="raise",
    )
    fit = model.fit(disp=False)
    assert np.abs(model.score(fit.params)).max() < 1e-4
    for p in PAT[1:]:
        z = d[d.pattern.eq(p)]
        row = dict(
            pattern=p,
            n=len(z),
            deaths=int(z.death.sum()),
            n_ref=len(ref),
            deaths_ref=int(ref.death.sum()),
            model_n=len(g),
            model_deaths=int(g.death.sum()),
        )
        if p not in included:
            yield dict(**row, status=f"excluded: n<{cutoff}")
            continue
        yield dict(**row, status="estimated", **estimate(fit, included.index(p)))


def compare(d, cutoff=None, original=None):
    cc = d[d.complete]
    blocks = []
    basic = "v13" if original is None else "timed"
    for tag, sample, adjusted in [
        (basic, d, False),
        ("cc", cc, False),
        ("adj", cc, True),
    ]:
        rows = (
            odds(sample, adjusted)
            if cutoff is None
            else mortality(sample, adjusted, cutoff)
        )
        block = pd.DataFrame(rows).set_index("pattern", verify_integrity=True)
        blocks.append(block.add_prefix(tag + "_"))
    table = pd.concat(blocks, axis=1).reset_index()
    table.insert(0, "cohort", d.cohort.iat[0])
    table.insert(2, "measure", "OR" if cutoff is None else "HR")
    if original is not None:
        v13 = original.loc[
            original.cohort.eq(d.cohort.iat[0]),
            ["cohort", "pattern", "measure"]
            + [c for c in original if c.startswith("v13_")],
        ]
        table = v13.merge(
            table, on=["cohort", "pattern", "measure"], how="left", validate="1:1"
        )
    for col in blocks[1].columns:
        if col[3:] not in STATS:
            assert table[col].equals(table["adj_" + col[3:]])
    assert table.cc_n.le(table.v13_n).all() and table.cc_n_ref.le(table.v13_n_ref).all()
    assert table.cc_n.le(table[basic + "_n"]).all()
    for tag in [basic + "_", "cc_", "adj_"]:
        fitted = table[tag + "status"].eq("estimated")
        vals = table[[tag + v for v in STATS]].to_numpy()
        assert np.isnan(vals[~fitted]).all() and np.isfinite(vals[fitted]).all()
        point, lo, hi, p = vals[fitted].T
        assert ((0 < lo) & (lo < point) & (point < hi) & (0 <= p) & (p <= 1)).all()
    return table


def primary(table, measure):
    keys = ["cohort", "pattern"]
    counts = (
        ["n", "n_ref"] if measure == "OR" else ["n", "deaths", "n_ref", "deaths_ref"]
    )
    rename = {"adj_" + x: x for x in counts + STATS}
    rename["adj_estimate"] = measure
    return table.loc[table.adj_status.eq("estimated"), keys + list(rename)].rename(
        columns=rename
    )
