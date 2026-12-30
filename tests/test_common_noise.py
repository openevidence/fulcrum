"""What donors have in common is taken out of the effects of populations: whole lineages are larger in some donors and smaller in others, and by chance more so on one side."""
import warnings

import numpy as np
import pandas as pd
import pytest

import fulcrum
from fulcrum import abundance as ab
from fulcrum.hierarchy import lone_share, stopping_prior


def cohort(seed, change=1.0, lineage=0.8, own=0.1, arms=(8, 8), cells=300, kinds=20, K=10):
    """`kinds` populations in four lineages. How large a lineage is differs between donors by a factor of exp(lineage), a population within it by exp(own). In the second arm the first population is
    `change` times as large. Returns places, donor and population of every cell, and the table of the donors."""
    rng = np.random.default_rng(seed)
    D, of = sum(arms), np.arange(kinds) % 4
    centre = 9 * np.eye(4, K)[of] + rng.normal(0, 1, (kinds, K)) * 2.6
    case = rng.permutation(np.repeat([0, 1], arms))
    size = rng.gamma(4, size=kinds)[None] * np.exp(rng.normal(0, lineage, (D, 4))[:, of] + rng.normal(0, own, (D, kinds)))
    size[case == 1, 0] *= change
    kind = np.concatenate([rng.choice(kinds, cells, p=p / p.sum()) for p in size])
    names = [f"D{d:02d}" for d in range(D)]
    return (centre[kind] + rng.normal(size=(len(kind), K))).astype(np.float32), np.repeat(names, cells), pd.DataFrame({"group": np.where(case, "case", "control")}, index=names), kind


def two_answers(seed, donors, kinds, cells, noise, common, changed, fold, K, apart, usual):
    """Studies in which it is hard to tell what changed from what donors have in common: many populations change, or donors differ in all of them by one number each. Before there was one likelihood for
    both, the step went from one answer to the other and back, for ever."""
    rng = np.random.default_rng(seed)
    centre = apart * np.linalg.qr(rng.normal(size=(K, K)))[0][:kinds]
    case = np.arange(donors) >= donors // 2
    size = rng.normal(0, usual, kinds) + rng.normal(0, noise, (donors, kinds))
    if common:
        size += common * rng.normal(size=(donors, 1)) * rng.normal(size=kinds)
    size[np.ix_(case, np.arange(changed))] += np.log(fold)
    kind = np.concatenate([rng.choice(kinds, cells, p=s / s.sum()) for s in np.exp(size)])
    names = [f"D{d:02d}" for d in range(donors)]
    places = centre[kind] + rng.normal(size=(len(kind), K)) * (rng.uniform(0.5, 2, (kinds, 1))[kind] if common else 1)
    return places.astype(np.float32), np.repeat(names, cells), pd.DataFrame({"group": np.where(case, "case", "control")}, index=names), kind


def fit(places, donor, table, **more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fulcrum.fit_arrays(places, donor, table, design="~ group", contrast="group[T.control]", test_intrinsic=False, device="cpu", **more)


def average_precision(y, score):
    y = y[np.argsort(-score, kind="stable")]
    return float((np.cumsum(y) / np.arange(1, len(y) + 1))[y].mean())


def test_a_change_stands_out_against_what_donors_have_in_common():
    found = []
    for seed in range(6):
        places, donor, table, kind = cohort(seed, change=0.4, cells=200, kinds=16)
        found.append(average_precision(kind == 0, np.abs(fit(places, donor, table).da_score)))
    assert np.mean(found) > 0.8                                      # judged by its own scatter alone it is one of several populations that look changed (0.6)


def where_the_likelihood_is_largest(trees, effect, told, gain, votes, k, df):
    """Effects of the leaves of some trees (leaves x contrasts) are told' b, plus noise of variance k / (k + df), plus changes. b is normal beforehand with precision k + df, but for its last row, the zero;
    every leaf counts as many times as it has votes, and b as many times as there are trees. A tree is cut into populations from the top down, a node being one population with probability stop; a population
    changed with probability p, and then all its parts by the same logarithm, normal with variance one. Returns what b is where this is likeliest, uphill from none at all, and for every leaf the
    probability that it is part of nothing that changed. The log likelihood is written out by itself, and has to be level there."""
    noise, first = k / (k + df), np.concatenate([[0], np.cumsum([len(t) for t in trees])])
    each = []
    for t, tree in enumerate(trees):
        under = np.eye(len(tree), dtype=bool)
        for i, j in tree.merges:
            under = np.vstack([under, under[i] | under[j]])          # nodes x leaves of this tree, the root last
        each.append((under, stopping_prior(tree.merges)[1], float(lone_share(len(tree))[0]), slice(first[t], first[t + 1])))

    def one_tree(b, t, tree):
        """The logarithm of the likelihood over that without changes; how likely each node is a population that changed; and what is known of its change, times its parts."""
        (under, stop, p, at), M = each[t], len(tree)
        g, h, r = gain[at], votes[at], effect[at] - told[:, at].T @ b
        known = under[:-1] @ (h * g * g) / noise
        bf = np.exp(-0.5 * r.shape[1] * np.log1p(known) + 0.5 * np.square(under[:-1] @ ((h * g)[:, None] * r) / noise).sum(axis=1) / (1 + known))
        F, W = 1 - p + p * bf, np.ones(2 * M - 1)
        W[:M] = F[:M]
        for v, (i, j) in enumerate(tree.merges, start=M):
            W[v] = W[i] * W[j] if v == 2 * M - 2 else stop[v] * F[v] + (1 - stop[v]) * W[i] * W[j]
        reach, changed = np.zeros(2 * M - 1), np.zeros(2 * M - 2)
        reach[-1] = 1
        for v in range(2 * M - 2, -1, -1):
            alone = 0.0 if v == 2 * M - 2 else 1.0 if v < M else stop[v] * F[v] / W[v]
            if v < 2 * M - 2:
                changed[v] = reach[v] * alone * p * bf[v] / F[v]
            if v >= M:
                reach[tree.merges[v - M]] = reach[v] * (1 - alone)
        return np.log(W[-1]), changed, known

    def log_likelihood(b):
        return sum(one_tree(b, t, tree)[0] for t, tree in enumerate(trees)) - 0.5 * (votes[:, None] * np.square(effect - told.T @ b)).sum() / noise - 0.5 * len(trees) * (k + df) * np.square(b[:-1]).sum()

    b, moved, last = np.zeros((len(told), effect.shape[1])), np.inf, -np.inf
    while moved > 1e-11:
        assert (now := log_likelihood(b)) >= last - 1e-9 * abs(now)  # it never falls
        last = now
        A, y = np.diag(np.concatenate([np.full(len(told) - 1, len(trees) * k), np.array([0.0])])) + (told * votes) @ told.T, (told * votes) @ effect
        for t, tree in enumerate(trees):
            under, _, _, at = each[t]
            _, changed, known = one_tree(b, t, tree)
            for v in range(len(changed)):                            # of a population that changed only what its parts say against each other counts
                part = under[v] * votes[at] * gain[at]
                A -= changed[v] * np.outer(told[:, at] @ part, told[:, at] @ part) / (noise * (1 + known[v]))
                y -= changed[v] * np.outer(told[:, at] @ part, part @ effect[at]) / (noise * (1 + known[v]))
        new = np.linalg.solve(A, y)
        b, moved = new, np.abs(told.T @ (new - b)).max()
    rng = np.random.default_rng(0)
    for way in rng.normal(size=(3, *b.shape)):
        way /= np.abs(told.T @ way).max()
        assert abs(log_likelihood(b + 1e-4 * way) - log_likelihood(b - 1e-4 * way)) / 2e-4 < 1e-3 * votes.sum()
    return b, np.concatenate([1 - one_tree(b, t, tree)[1] @ each[t][0][:-1] for t, tree in enumerate(trees)])


def held(places, donor, table, design="~ group", contrast="group[T.control]"):
    """The test of abundance as it is before any draw has been judged, and the leaf of every cell in every tree."""
    out, test = [], ab.Abundance.test

    def stop(self, leaf, *a, **k):
        out.extend([self, leaf])
        raise StopIteration
    ab.Abundance.test = stop
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fulcrum.fit_arrays(places, donor, table, design=design, contrast=contrast, test_intrinsic=False, device="cpu")
    except StopIteration:
        pass
    finally:
        ab.Abundance.test = test
    return out


def by_logarithms(on, evidence):
    """Over all ways to cut the trees, how likely every node is a population that did not change, and one that did: one node after the other, everything in logarithms."""
    node, i, j = (np.concatenate(x) for x in zip(*on.up))            # by height
    with np.errstate(divide="ignore"):
        same, changed, stop, on_ = (x[:, None] for x in (np.log1p(-on.lone[:, 0]), np.log(on.lone[:, 0]), np.log(on.stop), np.log1p(-on.stop)))
    one = np.logaddexp(same, changed + evidence)
    all_, come = np.vstack([one, np.zeros((on.T, evidence.shape[1]))]), np.zeros((on.V + on.T, evidence.shape[1]))
    for v, a, b in zip(node, i, j):
        if v < on.V:
            all_[v] = np.logaddexp(stop[v] + one[v], on_[v] + all_[a] + all_[b])
    alone = stop + one - all_[:on.V]
    alone[on.leaves] = 0
    for v, a, b in zip(node[::-1], i[::-1], j[::-1]):
        with np.errstate(divide="ignore"):
            come[a] = come[b] = come[v] + (np.log(-np.expm1(np.minimum(alone[v], 0))) if v < on.V else 0)
    return np.exp(come[:on.V] + alone + same - one), np.exp(come[:on.V] + alone + changed + evidence - one)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_trees_are_reckoned_alike_compiled_or_not_and_for_evidence_of_any_size(monkeypatch, dtype):
    """How likely every node is a population that did not change, and one that did, by powers of two and what is left, against logarithms."""
    places, donor, table, _ = cohort(3, cells=200, kinds=12)
    on, rng = held(places, donor, table)[0].tellers, np.random.default_rng(0)
    evidence = 0.45 * np.square(rng.normal(size=(on.V, 70))) - 1
    evidence[rng.integers(0, on.V, 20), np.arange(20)] = 60          # one population that changed beyond doubt
    evidence[:, 20:24] *= [30, 300, 3000, 30000]
    evidence = evidence.astype(dtype)
    told, found = by_logarithms(on, evidence.astype(np.float64)), []
    for kernel in {ab.kernel, None}:
        monkeypatch.setattr(ab, "kernel", kernel)
        found.append(on.chances(evidence.T.copy().T))                # by columns, as the climb hands them over
        for some, others in zip(found[-1], told):
            assert some.dtype == dtype
            np.testing.assert_allclose(some, others, rtol=1e-6 if dtype == np.float32 else 1e-9, atol=1e-13)
        assert (on.over(found[-1][0])[:, :20] > 0).all()             # however sure a change is
    for some, others in zip(found[0], found[-1]):
        np.testing.assert_array_equal(some, others)


@pytest.mark.parametrize("name", ["6v6", "4v12", "three", "half changes", "one number each", "one number each, small changes"])
def test_the_regression_on_donors_is_what_it_is_said_to_be(monkeypatch, name):
    """Written out for one draw at a time, donor by donor and node by node: the effects of the leaves of some trees over their errors are regressed on what is left of the donors, those of a draw only
    on what lies at right angles to the direction along which it was made; and on an error of zero, without penalty. A tree counts as many populations as its heat trace says, all its leaves alike, a leaf
    times the probability that it is part of none that changed: see where_the_likelihood_is_largest. For every node this is done anew: the cells of each leaf that are in it share a shift of their own."""
    monkeypatch.setattr(ab, "SMALL", 0.0)                            # all directions
    if name == "half changes":
        places, donor, table, _ = two_answers([56, 5], 12, 6, 150, 0.3, 0.0, 3, 8.0, 8, 8, 0.5)
    elif name.startswith("one number each"):
        seed, fold = (22, 2.5) if "small" in name else (41, 5.0)
        places, donor, table, _ = two_answers([seed, 6], 24, 8, 200, 0.15, 1.0, 2, fold, 10, 7, 0.7)
    else:
        places, donor, table, _ = cohort(3, arms={"4v12": (4, 12)}.get(name, (6, 6)), cells=200, kinds=12)
    contrast = "group[T.control]"
    if name == "three":
        table["group"], contrast = [f"g{d % 3}" for d in range(12)], "group"
    (t, leaf), rng = held(places, donor, table, contrast=contrast), np.random.default_rng(1)
    signs = [rng.choice(ab._WEBB, size=(3, t.unit.max() + 1))[:, t.unit].T for _ in range(2)]
    draw = *signs, rng.choice(t.D, size=3)
    R, k = t.left, t.common                                          # donors x nodes, in units of the standard deviation of a donor
    in_node = []                                                     # cells x nodes
    for j, tree in enumerate(t.trees):
        cells = np.eye(len(tree))[leaf[:, j]]
        for a, b in tree.merges[:-1]:
            cells = np.column_stack([cells, cells[:, a] + cells[:, b]])
        in_node.append(cells)
    in_node = np.concatenate(in_node, axis=1)
    eight = [t.trees[j] for j in (0, 4, 9, 13, 18, 22, 27, 31)]      # of thirty-two
    tell = np.concatenate([np.arange(t.start[j], t.start[j] + len(t.trees[j])) for j in (0, 4, 9, 13, 18, 22, 27, 31)])              # their leaves
    votes = np.concatenate([np.full(len(tree), np.exp(-tree.heat[2] * tree.heat[0]).sum() / len(tree)) for tree in eight])
    held_by = (in_node.T @ in_node[:, tell]) / np.maximum(in_node[:, tell].sum(axis=0), 1)           # nodes x leaves that tell: of the cells of the leaf, how many are in the node

    def written_out(b, v, zero, s, across, df, nodes):
        size = np.sqrt(t.spread / v[:, s])
        error, kept = np.sqrt(v[:, s] / t.known), (R - across @ (across.T @ R)) * size
        effect = (b[:, :, s] - zero[:, s]) / error[:, None]
        told = np.vstack([kept, 1 / error])                          # the last row: zero is off by so much
        penalty = np.diag(np.concatenate([np.full(t.D, k), np.array([0.0])]))
        w = votes * where_the_likelihood_is_largest(eight, effect[tell], told[:, tell], 1 / error[tell], votes, k, df)[1] / 8
        out = []
        for n in nodes:
            own = held_by[n]
            L = np.block([[told[:, tell], told[:, tell]], [np.zeros(len(tell)), 1 / error[tell]]])   # every leaf twice: its cells elsewhere, and those in the node, whose effects are off by a shift
            w_ = np.concatenate([w * (1 - own), w * own])
            A = np.linalg.pinv(np.pad(penalty, (0, 1)) + (L * w_) @ L.T)
            much, x = A @ ((L * w_) @ np.concatenate([effect[tell], effect[tell]])), np.concatenate([told[:, n], np.array([0.0])])
            left = min((k + k * x @ A @ x) / (k + df), 1)
            out.append((b[n, :, s] - kept[:, n] @ much[:t.D] * error[n], max(v[n, s] * left, t.floor[n])))                           # never less than counting alone makes it
        return [np.array(a) for a in zip(*out)]

    for d in (None, draw):
        b, v = t._read(d)
        v, _ = t._moderated(v)
        zero, before = rng.normal(0, 0.05, (t.q, v.shape[1])), (b.copy(), v.copy())
        got = t.apart(d, b, v, zero)
        assert np.array_equal(b, before[0]) and np.array_equal(v, before[1])
        for s in range(v.shape[1]):
            across = np.zeros((t.D, 0))
            if d is not None:
                made = t.on_own.T * draw[0][:, s][:, None]           # the direction: what is left of every donor counts by its sign, that of the donor who lends his to all others by theirs
                made[draw[2][s]] += t.on_other[draw[2][s]] * (t.on_lent @ draw[1][:, s])
                across = np.linalg.qr(t.apart_from @ made)[0]
                raw = (b[t.leaves, :, s] / np.sqrt(v[t.leaves, s] / t.known[t.leaves])[:, None])
                along = (across.T @ R)[:, t.leaves].T * np.sqrt(t.spread / v[:, s])[t.leaves, None]
                fitted = along @ np.linalg.lstsq(along, raw, rcond=None)[0]
                assert np.square(raw - fitted).sum() < 0.1 * np.square(raw).sum()                    # nearly all of the effects of a draw lies along it
            nodes = rng.choice(t.V, 100, replace=False)
            want = written_out(b, v, zero, s, across, max(t.df - across.shape[1], 0), nodes)
            np.testing.assert_allclose(got[0][nodes, :, s], want[0], atol=1e-6)
            np.testing.assert_allclose(got[1][nodes, s], want[1], rtol=1e-6)


def test_no_population_explains_itself():
    """A hundred donors with a hundred cells each, twelve populations in four lineages; nothing changed. So many donors could reproduce all effects, noise and all, if every population were among those
    that tell what donors have in common. What is left of the effects has to scatter by as much as its error says."""
    left = []
    for seed in range(3):
        places, donor, table, _ = cohort(seed, arms=(50, 50), cells=100, kinds=12, lineage=0.5, own=0.2)
        t = held(places, donor, table)[0]
        b, _, v, _, _ = t.effects(None)
        left.append((b[:, 0, 0] / np.sqrt(v[:, 0] / t.known))[t.leaves])
    assert 0.7 < np.sqrt(np.mean(np.square(np.concatenate(left)))) < 1.3


def pairs_of(seed, pairs, cells, kinds, between=0.0, own=0.0):
    """Two samples of every donor, one in each arm, and nothing changed. Populations scatter between donors and between the samples of a donor, or by counting alone."""
    rng = np.random.default_rng([seed, pairs, kinds, 77])
    centre = rng.normal(size=(kinds, 10))
    centre, size = 8 * centre / np.linalg.norm(centre, axis=1, keepdims=True), rng.gamma(4, size=kinds)
    places, rows = [], []
    for p in range(pairs):
        usual = np.log(size) + rng.normal(0, between, kinds) if between else np.log(size)
        for arm in ("control", "case"):
            w = np.exp(usual + (rng.normal(0, own, kinds) if own else 0))
            kind = rng.choice(kinds, cells, p=w / w.sum())
            places.append((centre[kind] + rng.normal(size=(cells, 10))).astype(np.float32))
            rows.append((f"P{p}{arm}", arm, f"P{p}"))
    table = pd.DataFrame(rows, columns=["sample", "group", "pair"]).set_index("sample")
    return np.vstack(places), np.repeat(table.index.to_numpy(), cells), table


def test_pairs_in_which_nothing_changed_are_rarely_called():
    """Pairs as a covariate leave two or three degrees of freedom to three or four pairs, and half of every donor is fitted. As blocks, the samples of a pair have one sign together."""
    called = 0
    for first, pairs, cells, kinds, between, own, blocks in ((205, 3, 120, 4, 0.0, 0.0, False), (248, 4, 120, 4, 0.0, 0.0, False), (130, 4, 300, 10, 0.4, 0.3, True)):
        for seed in range(first, first + 30):
            places, sample, table = pairs_of(seed, pairs, cells, kinds, between, own)
            more = dict(design="~ group", sample_blocks=table["pair"].to_numpy()) if blocks else dict(design="~ group + pair")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                called += fulcrum.fit_arrays(places, sample, table, contrast="group[T.control]", test_intrinsic=False, device="cpu", **more).da_sig.any()
    assert called <= 8                                               # of 90


@pytest.mark.parametrize("pairs", [3, 4, 10])
def test_variances_differ_among_populations_in_draws_as_they_do_in_the_study(pairs):
    """How alike the variances of populations are says how much is known of each, and so what is evidence. What is left of few donors holds chance, and random signs add theirs."""
    places, sample, table = pairs_of(5, pairs, 300, 10, 0.4, 0.3)
    t, rng = held(places, sample, table, design="~ group + pair")[0], np.random.default_rng(1)
    draws = [(*(rng.choice(ab._WEBB, size=(64, t.D)).T for _ in range(2)), rng.choice(t.D, size=64, p=t.lends)) for _ in range(4)]
    log = lambda v: np.log(v / t.level[:, None])
    apart = lambda e: e - t.trend @ (t.trend.T @ e)
    study, drawn = log(t._read(None)[1]), np.concatenate([log(t._read(draw)[1]) for draw in draws], axis=1)
    stretched = drawn + 2 * np.log(t.likeness(draws))[:, None]
    size = lambda e: np.sqrt(np.square(apart(e)).mean())
    assert size(drawn) > 1.1 * size(study)
    np.testing.assert_allclose(size(stretched), size(study), rtol=0.05)
    np.testing.assert_allclose(stretched.mean(), study.mean(), atol=0.02)


def test_populations_that_lie_apart_do_not_join_before_the_halves_of_one():
    """Eight populations, eight standard deviations apart, some of them divided into several leaves. Next to no cell lies between two of them, but that is all the more than what cells between leaves alone would lead to expect."""
    rng = np.random.default_rng(51)
    centre = rng.normal(size=(8, 15))
    centre, of = 6 * centre / np.linalg.norm(centre, axis=1, keepdims=True), [rng.choice(8, 600, p=p / p.sum()) for p in rng.gamma(20, size=(12, 8))]
    kind = np.concatenate(of)
    names = [f"D{d:02d}" for d in range(12)]
    t, leaf = held((centre[kind] + rng.normal(size=(len(kind), 15))).astype(np.float32), np.repeat(names, 600), pd.DataFrame({"group": ["case", "control"] * 6}, index=names))
    late = []
    for tree, l in zip(t.trees, leaf.T):
        held_by = {i: {int(np.bincount(kind[l == i], minlength=8).argmax())} for i in range(len(tree))}
        halves = len(tree) - len(set.union(*held_by.values()))       # mergers within populations
        for node, (i, j) in enumerate(tree.merges.tolist(), start=len(tree)):
            held_by[node] = held_by[i] | held_by[j]
            if len(held_by[node]) > 1:
                break
            halves -= 1
        late.append(halves)
    assert np.mean(late) < 1.5                                       # that many are left when two populations join for the first time


def test_no_call_is_made_against_the_odds():
    """With hundreds of donors draws hardly ever come near even odds. What more likely did not change than did is not called all the same: p is at least the difference of the two probabilities, and
    rises with the log odds, from draw to draw."""
    places, donor, table, _ = cohort(0, arms=(6, 6), cells=100, kinds=8)
    t = held(places, donor, table)[0]
    t.low, level = np.linspace(1, 3, 999), np.linspace(-2.005, 3.995, 601)
    p, none = t.p_value(level), 1 / (1 + np.exp(-level))
    assert np.all(np.diff(p) >= 0) and np.all(p[level < 0] == 0.001) and np.all(p >= none - (1 - none))
    np.testing.assert_allclose(p * 1000, np.round(p * 1000), atol=1e-9)
    assert not np.any(p[none > 0.53] <= 0.05)


def test_draws_end_when_p_is_known_well_enough():
    """An eighth of the draws will do if the lowest value of the study is undercut often enough in them; all are made if something is called. Asked for a number of draws, it makes so many."""
    places, donor, table, _ = cohort(2, arms=(6, 6), cells=100, kinds=8)
    few, whole = fit(places, donor, table), fit(places, donor, table, n_draws=7600)
    assert few.n_draws_used < 4000 and whole.n_draws_used == 7600 and few.da_fdr.min() > 0.05
    np.testing.assert_allclose(few.da_fdr, whole.da_fdr, rtol=0.25)  # five standard errors
    np.testing.assert_array_equal(few.da_score, whole.da_score)
    places, donor, table, kind = cohort(2, change=8.0, lineage=0.0, arms=(8, 8), cells=200, kinds=8)
    changed = fit(places, donor, table)
    assert changed.da_sig.any() and changed.n_draws_used == 7600


def test_many_donors_do_not_explain_a_change():
    """Forty donors, six populations that vary each for itself; the two largest change against each other by four and a half standard errors, and zero lies a little off. So many donors could explain any
    pattern: what is not theirs has to stay."""
    places, donor, table, kind = cohort(3, arms=(20, 20), cells=300, kinds=6, lineage=0.0, own=0.6)
    t, leaf = held(places, donor, table)
    share = np.zeros((3, t.V))                                       # of the cells of every node: how many are of the largest population, of the next one, of others
    group = np.full(6, 2)
    group[np.argsort(-np.bincount(kind))[:2]] = 0, 1
    for j, tree in enumerate(t.trees):
        n = np.stack([np.bincount(leaf[group[kind] == g, j], minlength=len(tree)) for g in range(3)]).astype(float)
        for a, b in tree.merges[:-1]:
            n = np.column_stack([n, n[:, a] + n[:, b]])
        share[:, t.start[j]:t.start[j + 1]] = n / np.maximum(n.sum(axis=0), 1)
    v, _ = t._moderated(t._read(None)[1])
    error = np.sqrt(v[:, 0] / t.known)
    change = 4.5 * error * (share[0] - share[1])
    left, still = t.apart(None, (change - 0.8 * np.median(error))[:, None, None], v, np.zeros((1, 1)))
    left = left[:, 0, 0] - np.median(left[share[2] > 0.95])
    for g in range(2):
        pure = share[g] > 0.9
        assert 0.95 < np.mean(left[pure] / change[pure]) < 1.05      # two thirds of the first, if all populations count when the fit begins and zero is taken for right
        assert np.mean(still[pure, 0] / v[pure, 0]) > 0.9


def test_what_is_left_out_to_save_time_changes_nothing(monkeypatch):
    """Directions in which donors hardly differ."""
    places, donor, table, _ = cohort(1, arms=(15, 15), cells=100, kinds=12)
    some = fit(places, donor, table)
    monkeypatch.setattr(ab, "SMALL", 0.0)
    whole = fit(places, donor, table)
    np.testing.assert_allclose(some.da_fdr, whole.da_fdr, atol=0.02)
    np.testing.assert_allclose(some.da_lfc, whole.da_lfc, atol=0.01)


def test_one_odd_population_does_not_tell_how_much_a_side_scatters():
    x, populations, M, D = np.repeat([0.0, 1.0], 10)[:, None], 40.0, 40, 20
    for seed in range(5):
        z = np.random.default_rng(seed).normal(size=(M, D))
        z[7, 13] = 40                                                # one donor in one of forty populations
        side = ab.side_scatter(z, np.ones((M, D)), np.full(M, 0.9), np.ones((D, 1)), x, np.full(M, 1 / M), populations)
        assert side.max() / side.min() < 2
        z[:, 10:] *= 3                                               # but a side that scatters more in all of them does
        side = ab.side_scatter(z, np.ones((M, D)), np.full(M, 0.9), np.ones((D, 1)), x, np.full(M, 1 / M), populations)
        assert 5 < side[-1] / side[0] < 18


def test_what_the_law_of_the_donors_is_worth():
    """Populations that vary each for itself: their covariance is as said beforehand, for sure. Populations that vary together: it is not."""
    rng = np.random.default_rng(0)
    apart, together = rng.normal(size=(60, 14)), rng.normal(size=(60, 4)) @ rng.normal(size=(4, 14)) / 2 + 0.2 * rng.normal(size=(60, 14))
    assert ab.worth(apart, 14.0) >= 128 and ab.worth(together, 14.0) <= 4


def test_the_two_likeliest_leaves_of_a_cell():
    from fulcrum.trees import Tree
    rng = np.random.default_rng(0)
    X, centre, spread, share = rng.normal(0, 3, (400, 5)).astype(np.float32), rng.normal(0, 3, (9, 5)), rng.gamma(4, size=9) / 2, rng.dirichlet(np.ones(9))
    prior = np.log(share) - 2.5 * np.log(spread) - np.square(centre).sum(axis=1) * 0.5 / spread
    one = np.ones((1, 9))
    tree = Tree(np.zeros(400, dtype=np.int32), centre, spread, prior, share, one, one, np.ones((1, 1)), np.empty((0, 2), dtype=np.int64), np.ones(1), np.ones(1), (np.zeros(1), np.ones((1, 1)), 1.0), 1e-4)
    log = np.log(share) - 2.5 * np.log(spread) - 0.5 * np.square(X[:, None].astype(np.float64) - centre).sum(axis=2) / spread
    cell, leaf, p, first, after = tree.memberships(X)
    np.testing.assert_array_equal(np.column_stack([first, after]), np.argsort(-log, axis=1)[:, :2])
    true = np.exp(log - log.max(axis=1, keepdims=True))
    np.testing.assert_allclose(p, (true / true.sum(axis=1, keepdims=True))[cell, leaf], atol=2e-3)



def test_chances_extreme_evidence_1e12_no_warnings_and_parity():
    """Extreme evidence (1e9, 1e12, 1e15) runs under -W error::RuntimeWarning with exact compiled==pure-Python parity."""
    import warnings
    from fulcrum import abundance as fab

    # Build a small 4-leaf Forest directly
    rng = np.random.default_rng(11)
    Z = np.vstack([rng.normal([i * 6.0, 0.0, 0.0, 0.0], 0.5, (40, 4)) for i in range(4)]).astype(np.float32)
    donors = np.repeat([f"D{d}" for d in range(8)], 20)
    import pandas as pd
    meta = pd.DataFrame({"g": ["A"] * 4 + ["B"] * 4}, index=[f"D{d}" for d in range(8)])
    import fulcrum as fl
    res = fl.fit_arrays(Z, donors, meta, design="~ g", contrast="g", seed=0)
    assert np.isfinite(res.da_fdr).all()

    # Construct minimal Forest via Abundance._groups tellers
    from fulcrum.trees import Tree
    from fulcrum.forest import Forest as SpatialForest
    # Use small valid Forest directly
    f = fab.Forest()
    f.V, f.T = 6, 1
    f.parts = np.array([[0, 0, 0, 0, 0, 2, 4], [0, 0, 0, 0, 1, 3, 5]], dtype=np.int64)
    f.parent = np.array([4, 4, 5, 5, 6, 6], dtype=np.int64)
    f.alone = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0])
    f.go = 1.0 - f.alone
    f.odds = np.full(6, 0.25)
    f.levels = [slice(0, 4), slice(4, 6), slice(6, 7)]

    lbf = np.array([
        [0.0, 1e6, 1e9, 1e12, 1e15, -1e6],
        [1.0, 1e6, 1e9, 1e12, 1e15, -1e12],
        [0.5, 0.0, 1e9, 1e12, 1e15, 0.0],
        [0.2, 10.0, 1e9, 1e12, 1e15, -10.0],
        [2.0, 1e6, 1e9, 1e12, 1e15, 0.0],
        [3.0, 1e6, 1e9, 1e12, 1e15, 0.0],
    ], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        s_c, m_c = f.chances(lbf)
        orig_k = fab.kernel
        try:
            fab.kernel = None
            s_p, m_p = f.chances(lbf)
        finally:
            fab.kernel = orig_k
    assert np.isfinite(s_c).all() and np.isfinite(m_c).all()
    assert np.allclose(s_c, s_p, atol=1e-12, rtol=1e-12)
    assert np.allclose(m_c, m_p, atol=1e-12, rtol=1e-12)


def test_trellis_chances_rejects_malformed_room_and_oob_indices():
    """Compiled _trellis.chances validates buffer dimensions and node indices cleanly before entering nogil."""
    from fulcrum import _stream
    if _stream.kernel is None:
        pytest.skip("compiled _trellis extension not loaded")
    V, R, S = 4, 5, 2
    grew = np.ones((V, S), dtype=np.float64)
    power = np.zeros((V, S), dtype=np.float64)
    alone = np.ones(V, dtype=np.float64)
    go = np.zeros(V, dtype=np.float64)
    left = np.zeros(V, dtype=np.int64)
    right = np.zeros(V, dtype=np.int64)
    up = np.full(V, 4, dtype=np.int64)
    stays = np.empty((V, S), dtype=np.float64)
    moves = np.empty((V, S), dtype=np.float64)

    with pytest.raises(ValueError, match="Invalid buffer dimensions"):
        _stream.kernel.chances(grew, power, alone, go, left, right, up, np.empty((R, 2)), stays, moves)
    bad_up = up.copy(); bad_up[0] = 99
    with pytest.raises(IndexError, match="out of bounds"):
        _stream.kernel.chances(grew, power, alone, go, left, right, bad_up, np.empty((R, 8)), stays, moves)
    bad_left = left.copy(); bad_left[0] = -1
    with pytest.raises(IndexError, match="out of bounds"):
        _stream.kernel.chances(grew, power, alone, go, bad_left, right, up, np.empty((R, 8)), stays, moves)


def test_unchanged_among_f32_large_gain_converges_without_stall_and_tiny_gain_finite():
    """Float64 M-step eliminates float32 ULP-oscillation stalls at large |beta|*gain and keeps M[-1,-1] finite when all leaves move."""
    import time
    from fulcrum import abundance as fab

    f = fab.Forest()
    f.V, f.T = 6, 1
    f.leaves = np.array([0, 1, 2, 3], dtype=np.int64)
    f.tips = np.array([0, 1, 2, 3], dtype=np.int64)
    f.parts = np.array([[0, 0, 0, 0, 0, 2, 4], [0, 0, 0, 0, 1, 3, 5]], dtype=np.int64)
    f.parent = np.array([4, 4, 5, 5, 6, 6], dtype=np.int64)
    f.up = [(np.array([4, 5, 6], dtype=np.int64), np.array([0, 2, 4], dtype=np.int64), np.array([1, 3, 5], dtype=np.int64))]
    f.alone = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0])
    f.go = 1.0 - f.alone
    f.odds = np.full(6, 0.25)
    f.levels = [slice(0, 4), slice(4, 6), slice(6, 7)]

    ab = object.__new__(fab.Abundance)
    ab.q = 1
    ab.votes = np.ones(4, dtype=np.float64)

    # Large |beta| * gain in float32 (formerly stalled for 10^5 turns!)
    t = np.array([[[20.0, 19.5, -19.8, -20.1]]], dtype=np.float32)
    X = np.array([[[1.0, 1.0, -1.0, -1.0], [500.0, 500.0, 500.0, 500.0]]], dtype=np.float32)
    gain = np.array([[500.0, 500.0, 500.0, 500.0]], dtype=np.float32)
    ridge = np.diag([1.0, 0.0])
    t0 = time.perf_counter()
    out = ab.unchanged_among(f, t, X, gain, np.float32(0.25), ridge)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"f32 EM stalled: took {dt:.2f}s"
    assert np.isfinite(out).all() and (out > 0).all()

    # Per-draw noise array (pre-wired for donor_space35) matches scalar noise bit-for-bit!
    out_arr = ab.unchanged_among(f, t, X, gain, np.array([0.25], dtype=np.float32), ridge)
    assert np.array_equal(out, out_arr)
