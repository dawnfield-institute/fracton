"""Weight-free potential/actualization balance of a trajectory (Ξ-calc v2). Spec: .spec/balance.spec.md.

    H(next) = H(next | context) + I(context ; next)
    P = H(next | context)    A = I(context ; next)    P + A = H(next) exactly

The only parameters are declared: the observer's context (a space-time stencil, or its builders scope and history),
lag, bins (continuous input only), correction, and the shuffle floor. v1 (hand-weighted CA embedding) lives frozen in fracton.balance.legacy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np

BALANCE_VERSION = "2.1.0"
_LN2 = np.log(2.0)


@dataclass(frozen=True)
class BalanceReading:
    P: float
    A: float
    H: float
    ratio: float
    b: float
    A_floor: Optional[float]
    n_samples: int
    alphabet: int
    n_contexts_seen: int
    scope: Optional[int]
    lag: int
    bins: Optional[int]
    correction: Optional[str]
    history: int = 1
    stencil: tuple = ()
    version: str = BALANCE_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def _discretize(X: np.ndarray, bins: Optional[int]) -> np.ndarray:
    if bins is not None:
        if bins < 2:
            raise ValueError("bins must be >= 2")
        edges = np.quantile(X, np.linspace(0, 1, bins + 1)[1:-1])
        X = np.searchsorted(edges, X, side="right")
    elif not np.issubdtype(X.dtype, np.integer) and not np.issubdtype(X.dtype, np.bool_):
        raise ValueError("float input needs bins (quantile discretization)")
    _, inv = np.unique(X, return_inverse=True)
    return inv.reshape(X.shape).astype(np.int64)


def _offsets(ndim: int, scope: int) -> list:
    if ndim == 1:
        return [(d,) for d in range(-scope, scope + 1)]
    return [(du, dv) for du in range(-scope, scope + 1) for dv in range(-scope, scope + 1) if abs(du) + abs(dv) <= scope]


def build_stencil(ndim: int, scope: int = 0, history: int = 1) -> tuple:
    """The stencil of an observer seeing radius `scope` at each of its last `history` steps: points (dt, *dx)."""
    if scope < 0 or history < 1:
        raise ValueError("scope must be >= 0 and history >= 1")
    return tuple((j, *off) for j in range(history) for off in _offsets(ndim, scope))


def _check_stencil(stencil, ndim: int) -> tuple:
    pts = tuple(tuple(int(c) for c in p) for p in stencil)
    if not pts:
        raise ValueError("stencil is empty")
    if len(set(pts)) != len(pts):
        raise ValueError("stencil has repeated points")
    for p in pts:
        if len(p) != 1 + ndim:
            raise ValueError(f"stencil point {p} must be (dt, *dx) with {ndim} spatial offsets")
        if p[0] < 0:
            raise ValueError(f"stencil point {p}: dt must be >= 0 (the observer sees only the past)")
    return pts


def _context_codes(S: np.ndarray, stencil: tuple, k: int, lag: int) -> tuple:
    """S: (T, *lattice) discrete states. Mixed-radix code of each cell's context, for context times
    t = max_dt .. T - lag - 1 (the next state is read at t + lag)."""
    lat_axes = tuple(range(1, S.ndim))
    T = S.shape[0]
    t0 = max(p[0] for p in stencil)
    n_t = T - lag - t0
    code = np.zeros((n_t,) + S.shape[1:], dtype=np.int64)
    base = 1
    for dt, *off in stencil:
        block = S[t0 - dt: t0 - dt + n_t]
        shifted = np.roll(block, shift=tuple(-o for o in off), axis=lat_axes) if any(off) else block
        code += shifted * base
        base *= k
        if base > np.iinfo(np.int64).max // max(k, 2):
            raise ValueError("context alphabet too large for int64 codes; shrink the stencil or bins")
    return code, base, t0


def _entropy(counts: np.ndarray, n: int, correction: Optional[str]) -> float:
    c = counts[counts > 0].astype(float)
    p = c / n
    h = float(-(p * np.log2(p)).sum())
    if correction == "miller_madow":
        h += (len(c) - 1) / (2.0 * n * _LN2)
    elif correction is not None:
        raise ValueError(f"unknown correction {correction!r}")
    return h


def _split(ctx: np.ndarray, nxt: np.ndarray, k: int, correction: Optional[str]) -> tuple:
    n = ctx.size
    h_next = _entropy(np.bincount(nxt, minlength=k), n, correction)
    _, c_ctx = np.unique(ctx, return_counts=True)
    _, c_joint = np.unique(ctx * k + nxt, return_counts=True)
    h_ctx = _entropy(c_ctx, n, correction)
    h_joint = _entropy(c_joint, n, correction)
    A = max(h_next + h_ctx - h_joint, 0.0)
    A = min(A, h_next)
    return h_next - A, A, h_next, len(c_ctx)


def balance_reading(X, scope: int = 0, lag: int = 1, bins: Optional[int] = None, correction: Optional[str] = None,
                    shuffle_floor: bool = True, seed: int = 0, history: int = 1,
                    stencil: Optional[Sequence[Sequence[int]]] = None) -> BalanceReading:
    X = np.asarray(X)
    if X.ndim not in (2, 3):
        raise ValueError("X must be (T, N) or (T, nu, nv)")
    if lag < 1:
        raise ValueError("lag must be >= 1")
    ndim = X.ndim - 1
    if stencil is None:
        pts = build_stencil(ndim, scope, history)
        scope_out = scope
    else:
        if scope != 0 or history != 1:
            raise ValueError("pass either stencil or scope/history, not both")
        pts = _check_stencil(stencil, ndim)
        scope_out = None
    hist = max(p[0] for p in pts) + 1
    if X.shape[0] - lag - (hist - 1) < 1:
        raise ValueError("need at least one time step beyond lag and the stencil's history")
    S = _discretize(X, bins)
    k = int(S.max()) + 1
    codes, _, t0 = _context_codes(S, pts, k, lag)
    ctx = codes.ravel()
    nxt = S[t0 + lag:].ravel()
    P, A, H, n_ctx = _split(ctx, nxt, k, correction)
    A_floor = None
    if shuffle_floor:
        rng = np.random.default_rng(seed)
        A_floor = _split(ctx, rng.permutation(nxt), k, correction)[1]
    if H <= 0:
        ratio = b = float("nan")
    else:
        ratio = P / A if A > 0 else float("inf")
        b = (P - A) / (P + A)
    return BalanceReading(P=float(P), A=float(A), H=float(H), ratio=float(ratio), b=float(b), A_floor=A_floor,
                          n_samples=int(ctx.size), alphabet=k, n_contexts_seen=int(n_ctx), scope=scope_out, lag=lag,
                          bins=bins, correction=correction, history=hist, stencil=pts)
