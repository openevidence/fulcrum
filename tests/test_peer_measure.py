"""Conditional donor membership is a population average over all legal peers."""
from types import SimpleNamespace
import numpy as np
import pytest

from fulcrum import align


def test_unmatched_share_uses_all_eligible_donors():
    # One donor lacks the second population. Every donor that has it must
    # receive exactly one absence, irrespective of where the donor sits.
    d = 130
    donors = np.r_[np.arange(d), np.delete(np.arange(d), d - 2)]
    cells = (np.arange(len(donors)) >= d).astype(int)
    data = (1000 * cells).astype(np.float32)[:, None]
    tree = SimpleNamespace(label=None, leaf=cells, spread=np.ones(2), overlap=np.eye(2))
    peers = align.peers_of(np.bincount(donors), None, None)
    _, unmatched = align.one_pass(data, donors, d, tree, peers, 2)
    np.testing.assert_allclose(unmatched[cells == 1], 1 / (d - 1), atol=1e-12, rtol=0)


@pytest.mark.parametrize("width", [1, 3, 11, 64])
def test_unordered_batches_have_each_legal_direction_once(width):
    # Donor 4 has no partner outside its block in its own stratum. Its
    # comparison to donor 0 contributes only to 4. Donor 6 is absent.
    n = np.array([2, 1, 2, 1, 4, 4, 0])
    strata = np.array([0, 0, 0, 0, 1, 1, 1])
    blocks = np.array([0, 1, 0, 2, 1, 1, 3])
    p = align.peers_of(n, strata, blocks)
    A = np.array([[0, 1, 0, 1, 0, 0, 0],
                  [1, 0, 1, 1, 0, 0, 0],
                  [0, 1, 0, 1, 0, 0, 0],
                  [1, 1, 1, 0, 0, 0, 0],
                  [1, 0, 1, 1, 0, 0, 0],
                  [1, 0, 1, 1, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0]], dtype=bool)
    assert p.any()
    np.testing.assert_array_equal(p.size, A.sum(axis=1))
    u, v = np.nonzero(np.triu(A | A.T, 1))
    start = 0
    for i, j in p.batches(width):
        assert 0 < len(i) <= width
        np.testing.assert_array_equal(i, u[start:start + len(i)])
        np.testing.assert_array_equal(j, v[start:start + len(i)])
        np.testing.assert_array_equal(p.eligible(i, j), A[i, j])
        np.testing.assert_array_equal(p.eligible(j, i), A[j, i])
        start += len(i)
    assert start == len(u)
    same = align.peers_of(n, strata, np.zeros_like(blocks))
    assert not same.any()
    assert not list(same.batches(width))


def test_partner_absent_in_later_view_has_zero_matched_mass():
    p = align.peers_of(np.ones(3), None, None)
    x = np.array([[0], [1000], [0], [1000]], dtype=np.float32)
    tree = SimpleNamespace(label=None, leaf=np.array([0, 1, 0, 1]), spread=np.ones(2), overlap=np.eye(2))
    places, unmatched = align.one_pass(x, np.array([0, 0, 1, 1]), 3, tree, p, 1)
    np.testing.assert_array_equal(places, x)
    np.testing.assert_array_equal(unmatched, np.full(len(x), .5))


def test_peers_rejects_2d_counts_and_respects_labels_blocks_strata():
    """2-D donor counts raise ValueError cleanly; D=130 with labels, blocks, and strata aligns deterministically."""
    from fulcrum.align import Peers
    import fulcrum as fl
    import pandas as pd

    with pytest.raises(ValueError, match="1-D"):
        Peers(np.ones((4, 2), dtype=np.int64), None, None)

    rng = np.random.default_rng(130)
    D, npc, K = 130, 12, 4
    Z = np.vstack([
        rng.normal([0.0, 0.0, 0.0, 0.0], 0.6, (D * npc // 2, K)),
        rng.normal([5.0, 0.0, 0.0, 0.0], 0.6, (D * npc - D * npc // 2, K)),
    ]).astype(np.float32)
    labels = np.array(["T"] * (D * npc // 2) + ["B"] * (D * npc - D * npc // 2))
    donors = np.repeat([f"D{i:03d}" for i in range(D)], npc)
    meta = pd.DataFrame({
        "cond": ["A"] * (D // 2) + ["B"] * (D - D // 2),
        "batch": [f"b{i % 2}" for i in range(D)],
        "blk": [f"p{i // 2}" for i in range(D)],
    }, index=[f"D{i:03d}" for i in range(D)])
    r1 = fl.fit_arrays(Z, donors, meta, design="~ batch + cond", contrast="cond",
                       sample_blocks=meta["blk"], labels=labels, seed=0)
    r2 = fl.fit_arrays(Z, donors, meta, design="~ batch + cond", contrast="cond",
                       sample_blocks=meta["blk"], labels=labels, seed=0)
    assert np.array_equal(r1.da_sig, r2.da_sig)
    assert float(np.max(np.abs(r1.da_fdr - r2.da_fdr))) == 0.0
