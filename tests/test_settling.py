"""What donors have in common is told from what did not change, and what did not change from what is left without it. The answer must not be chance."""
import warnings

import numpy as np
import pandas as pd

import fulcrum
from fulcrum import abundance as ab


def cohort(seed, donors, noise, kinds=6, cells=150, changed=3, fold=8.0, K=8):
    """Half of the populations are `fold` times as large in the second arm, so either half can be what the donors have in common, and the turns go round and round between the two."""
    rng = np.random.default_rng([seed, 5])
    centre = 8 * np.linalg.qr(rng.normal(size=(K, K)))[0][:kinds]
    case = np.arange(donors) >= donors // 2
    size = rng.normal(0, 0.5, kinds) + rng.normal(0, noise, (donors, kinds))
    size[np.ix_(case, np.arange(changed))] += np.log(fold)
    kind = np.concatenate([rng.choice(kinds, cells, p=s / s.sum()) for s in np.exp(size)])
    names = [f"D{d:02d}" for d in range(donors)]
    return (centre[kind] + rng.normal(size=(len(kind), K))).astype(np.float32), np.repeat(names, cells), pd.DataFrame({"group": np.where(case, "case", "control")}, index=names)


def fit(places, donor, table, reference="control"):
    other = "case" if reference == "control" else "control"
    table = table.assign(group=pd.Categorical(table["group"], categories=[reference, other]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fulcrum.fit_arrays(places, donor, table, design="~ group", contrast=f"group[T.{other}]", align="none", test_intrinsic=False, device="cpu")


def test_which_group_is_named_first_is_of_no_account():
    """Swapped groups change every sign, and with it the rounding."""
    data = cohort(47, 8, 0.7)
    here, there = fit(*data), fit(*data, reference="case")
    np.testing.assert_array_equal(here.da_sig, there.da_sig)
    np.testing.assert_allclose(here.da_lfc, -there.da_lfc, rtol=0, atol=1e-9)
    for what in ("da_fdr", "da_score"):
        np.testing.assert_allclose(getattr(here, what), getattr(there, what), rtol=0, atol=1e-9)


def test_a_contrast_is_looked_at_the_same_way_however_it_is_written_down(monkeypatch):
    """If signs differed, random studies would round otherwise, and one of them more or less might reach the study's evidence: an FDR would change in the fourth digit."""
    kept, prepare = [], ab.Abundance._prepare

    def seen(self, *more):
        prepare(self, *more)
        kept.append((self.c, self.per_unit))
    monkeypatch.setattr(ab.Abundance, "_prepare", seen)
    data = cohort(3, 8, 0.7)
    fit(*data)
    fit(*data, reference="case")
    (here, unit), (there, other) = kept
    np.testing.assert_allclose(here, there, rtol=0, atol=1e-12 * np.abs(here).max())
    np.testing.assert_allclose(unit, -other, rtol=1e-12)
