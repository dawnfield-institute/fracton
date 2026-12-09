"""fracton.balance (Ξ-calc v2). Spec: .spec/balance.spec.md."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from fracton.balance import BALANCE_VERSION, balance_reading, build_stencil
from fracton.balance import eca
from fracton.balance.legacy import pa_ratio_v1_rule


def _reference(X, scope):
    """Slow, independent plug-in reference: H(next | context) and I(context; next) from explicit tables (1D only)."""
    T, N = X.shape
    pairs = []
    for t in range(T - 1):
        for i in range(N):
            ctx = tuple(X[t, (i + d) % N] for d in range(-scope, scope + 1))
            pairs.append((ctx, X[t + 1, i]))
    n = len(pairs)
    joint = Counter(pairs); c_ctx = Counter(c for c, _ in pairs); c_next = Counter(y for _, y in pairs)
    h_cond = -sum(m / n * math.log2(m / c_ctx[c]) for (c, _), m in joint.items())
    mi = sum(m / n * math.log2((m / n) / ((c_ctx[c] / n) * (c_next[y] / n))) for (c, y), m in joint.items())
    h_next = -sum(m / n * math.log2(m / n) for m in c_next.values())
    return h_cond, mi, h_next


@pytest.mark.parametrize("scope,k", [(0, 2), (1, 2), (0, 3), (1, 3)])
def test_P_and_A_match_an_independent_reference(scope, k):
    X = np.random.default_rng(scope * 10 + k).integers(0, k, (40, 30))
    r = balance_reading(X, scope=scope, shuffle_floor=False)
    h_cond, mi, h_next = _reference(X, scope)
    assert r.P == pytest.approx(h_cond, abs=1e-12)
    assert r.A == pytest.approx(mi, abs=1e-12)
    assert r.H == pytest.approx(h_next, abs=1e-12)
    assert r.P + r.A == pytest.approx(h_next, abs=1e-12)


def test_identity_holds_with_correction_and_in_2d():
    X = np.random.default_rng(3).integers(0, 3, (30, 12, 10))
    for corr in (None, "miller_madow"):
        r = balance_reading(X, scope=1, correction=corr)
        assert r.P + r.A == pytest.approx(r.H, abs=1e-12)
        assert r.n_samples == 29 * 12 * 10


def test_constant_trajectory_has_no_entropy():
    r = balance_reading(np.zeros((20, 15), dtype=int))
    assert r.H == 0 and math.isnan(r.ratio) and math.isnan(r.b)


def test_period_two_is_fully_determined_at_own_scope():
    X = np.tile(np.array([[0], [1]]), (25, 40))
    r = balance_reading(X, scope=0)
    assert r.P == pytest.approx(0.0, abs=1e-12)
    assert r.b == pytest.approx(-1.0)


def test_iid_noise_carries_nothing_forward():
    X = np.random.default_rng(1).integers(0, 2, (400, 400))
    r = balance_reading(X, scope=1)
    assert r.b > 0.99
    assert r.A < 10 * max(r.A_floor, 1e-6)


def test_shuffle_floor_falls_with_samples():
    rng = np.random.default_rng(2)
    small = balance_reading(rng.integers(0, 2, (20, 20)), scope=1).A_floor
    large = balance_reading(rng.integers(0, 2, (400, 400)), scope=1).A_floor
    assert large < small


def test_invariant_to_relabelling_symbols():
    X = np.random.default_rng(4).integers(0, 3, (50, 40))
    relabel = np.array([7, -2, 41])[X]
    a, b = balance_reading(X, scope=1), balance_reading(relabel, scope=1)
    assert (a.P, a.A, a.H) == pytest.approx((b.P, b.A, b.H), abs=1e-12)


@pytest.mark.parametrize("rule", [0, 4, 30, 54, 90, 110, 150, 184])
def test_deterministic_rule_at_its_own_scope_has_no_potential(rule):
    r = balance_reading(eca.evolve(rule, 200, 100, seed=rule), scope=1)
    assert r.P == pytest.approx(0.0, abs=1e-9)


def test_continuous_input_needs_bins():
    X = np.random.default_rng(5).normal(size=(30, 20))
    with pytest.raises(ValueError):
        balance_reading(X)
    r = balance_reading(X, bins=4)
    assert r.alphabet == 4 and r.bins == 4


def test_bad_shapes_and_params_raise():
    with pytest.raises(ValueError):
        balance_reading(np.zeros(10, dtype=int))
    with pytest.raises(ValueError):
        balance_reading(np.zeros((1, 10), dtype=int))
    with pytest.raises(ValueError):
        balance_reading(np.zeros((5, 10), dtype=int), scope=-1)


def test_reading_carries_its_version():
    r = balance_reading(np.random.default_rng(6).integers(0, 2, (10, 10)))
    assert r.version == BALANCE_VERSION == r.to_dict()["version"]


def test_eca_has_88_inequivalent_rules():
    reps = eca.inequivalent_rules()
    assert len(reps) == 88
    assert 110 in reps and 124 not in reps and 137 not in reps and 193 not in reps  # one class: 110 is its minimum
    assert {eca.mirror(110), eca.complement(110), eca.mirror(eca.complement(110))} == {124, 137, 193}


def test_v1_reproduces_the_published_values():
    """Lineage: the frozen v1 port gives the paper's numbers (Rule 110 P/A = 1.0579; 137/193 = 1.0553)."""
    assert pa_ratio_v1_rule(110) == pytest.approx(1.0579, abs=5e-5)
    assert pa_ratio_v1_rule(124) == pytest.approx(1.0579, abs=5e-5)
    assert pa_ratio_v1_rule(137) == pytest.approx(1.0553, abs=5e-5)
    assert pa_ratio_v1_rule(54) == pytest.approx(0.4114, abs=5e-5)


# --- v2.1: the space-time stencil -------------------------------------------------------------------------------


def _reference_stencil(X, stencil, lag=1):
    """Slow, independent plug-in reference for an arbitrary 1D stencil of (dt, dx) points."""
    T, N = X.shape
    t0 = max(dt for dt, _ in stencil)
    pairs = []
    for t in range(t0, T - lag):
        for i in range(N):
            ctx = tuple(X[t - dt, (i + dx) % N] for dt, dx in stencil)
            pairs.append((ctx, X[t + lag, i]))
    n = len(pairs)
    joint = Counter(pairs); c_ctx = Counter(c for c, _ in pairs); c_next = Counter(y for _, y in pairs)
    h_cond = -sum(m / n * math.log2(m / c_ctx[c]) for (c, _), m in joint.items())
    h_next = -sum(m / n * math.log2(m / n) for m in c_next.values())
    return h_cond, h_next - h_cond, h_next, n


def test_defaults_reproduce_version_2_0_0():
    """Pinned readings computed with fracton.balance 2.0.0 (fracton 32e7945) before the stencil existed."""
    X = np.random.default_rng(11).integers(0, 3, (60, 50))
    r0 = balance_reading(X, scope=0, correction="miller_madow")
    r1 = balance_reading(X, scope=1, correction="miller_madow")
    assert (r0.P, r0.A, r0.A_floor) == (1.5852226219321497, 9.767239978142328e-05, 0.0001098154097420867)
    assert (r1.P, r1.A, r1.A_floor) == (1.585312128469964, 8.165861967057708e-06, 0.0004516893753008233)
    r = balance_reading(eca.evolve(110, 300, 200, seed=7), scope=0)
    assert (r.P, r.A, r.A_floor) == (0.9706590833256123, 0.018096431702256277, 1.9251642240369904e-06)
    r = balance_reading(np.random.default_rng(12).normal(size=(30, 8, 9)), scope=1, bins=3)
    assert (r.P, r.A) == (1.3931401204346112, 0.1918154268221901)


@pytest.mark.parametrize("stencil,lag", [
    (((0, 0),), 2),
    (((0, -1), (0, 0)), 1),
    (((0, 1), (1, 1)), 1),
    (((0, 0), (1, 0), (2, 0)), 1),
    (((0, -1), (0, 1), (2, 0)), 2),
])
def test_stencil_matches_an_independent_reference(stencil, lag):
    X = np.random.default_rng(len(stencil) + lag).integers(0, 3, (40, 25))
    r = balance_reading(X, stencil=stencil, lag=lag, shuffle_floor=False)
    h_cond, mi, h_next, n = _reference_stencil(X, stencil, lag)
    assert r.P == pytest.approx(h_cond, abs=1e-12)
    assert r.A == pytest.approx(mi, abs=1e-12)
    assert r.H == pytest.approx(h_next, abs=1e-12)
    assert r.n_samples == n
    assert r.history == max(dt for dt, _ in stencil) + 1 and r.scope is None


def test_scope_and_history_are_builders_of_the_stencil():
    X = np.random.default_rng(8).integers(0, 2, (50, 30, 20))
    for scope, history in [(1, 1), (0, 3), (1, 2)]:
        a = balance_reading(X, scope=scope, history=history)
        b = balance_reading(X, stencil=build_stencil(2, scope, history))
        assert (a.P, a.A, a.n_samples) == (b.P, b.A, b.n_samples)
        assert a.stencil == b.stencil and a.history == history


def test_history_resolves_a_period_four_cycle():
    """In 0,1,0,2,... a depth-1 past cannot tell what follows 0; a depth-2 past can."""
    seq = np.array([0, 1, 0, 2] * 30)
    X = np.tile(seq[:, None], (1, 20))
    one, two = balance_reading(X, history=1), balance_reading(X, history=2)
    assert one.P > 0.4
    assert two.P == pytest.approx(0.0, abs=1e-12) and two.b == pytest.approx(-1.0)


def test_a_shift_rule_has_no_potential_in_its_comoving_frame():
    """Rule 170 shifts the pattern one cell per step: the rest-frame own past carries nothing, the co-moving one all."""
    h = eca.evolve(170, 300, 200, seed=3)
    rest = balance_reading(h)
    moving = balance_reading(h, stencil=[(0, 1)])
    assert rest.b > 0.99
    assert moving.P == pytest.approx(0.0, abs=1e-12) and moving.b == pytest.approx(-1.0)


def test_bad_stencils_raise():
    X = np.zeros((10, 10), dtype=int)
    for bad in ([], [(0, 0), (0, 0)], [(-1, 0)], [(0,)], [(0, 0, 0)]):
        with pytest.raises(ValueError):
            balance_reading(X, stencil=bad)
    with pytest.raises(ValueError):
        balance_reading(X, stencil=[(0, 0)], scope=1)
    with pytest.raises(ValueError):
        balance_reading(X, stencil=[(0, 0)], history=2)
    with pytest.raises(ValueError):
        balance_reading(X, history=0)
    with pytest.raises(ValueError):
        balance_reading(X, history=10)  # no step left beyond the history
