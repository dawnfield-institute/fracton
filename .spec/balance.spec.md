# Balance (Ξ-calc) Specification

**Module:** `fracton/balance/` · **Version:** 2.1.0 · **Status:** active · **Since:** 2026-12-07 (2.1.0: 2026-12-09)

## 1. Purpose

One canonical, weight-free calculation of the potential/actualization balance of a trajectory of states, usable on
any substrate (cellular automata, the reality-engine field, model activations). It replaces the corpus's divergent
copies of the v1 "P/A ratio".

## 2. The math

For a trajectory of states X observed at a declared scope:

    H(next) = H(next | context) + I(context ; next)

- **P (potential)** = H(next | context): what the observer's context leaves unresolved.
- **A (actualization)** = I(context ; next): what the context carries forward into what happens.
- **P + A = H(next)** exactly, by identity: the PAC split, with no weights.
- **ratio** = P / A (inf when A = 0 and P > 0; nan when H = 0).
- **b** = (P − A) / (P + A) ∈ [−1, 1], the bounded balance (nan when H = 0).
  - b → −1: the past determines the next state (frozen, or fully determined at this scope).
  - b → +1: the past carries nothing forward (noise, at this scope).

**The observer's context is a space-time stencil (2.1.0).** A stencil is a set of points (dt, dx): the state at
time t − dt and lattice offset dx from the cell. The next state is read at t + lag. Growing the stencil can only
lower P (more context never adds uncertainty, up to estimation). So P read along a growing family of stencils,
for example own history of depth 1, 2, …, k, is a curve: the conditional-entropy curve of what that observer sees.
Its convergence is the excess-entropy idea of the information-theory literature, read here without weights. A
single b is one point on such a curve. The curve's shape (how fast and over what depth P falls) is a reading in its
own right, and the library reports points; the curve is assembled by the caller.

## 3. Declared parameters (there are no others)

| parameter | meaning |
|---|---|
| `scope` | context radius. 0 = the cell's own past state. r ≥ 1 = the neighbourhood of radius r (1D: i−r..i+r; 2D: von Neumann, \|du\|+\|dv\| ≤ r). Periodic boundaries. |
| `history` | (2.1.0) how many past steps the observer sees, each at radius `scope`: the stencil {(j, dx) : j < history, dx within scope}. Default 1 = 2.0.0's context exactly. |
| `stencil` | (2.1.0) an explicit context, a sequence of (dt, *dx) points with dt ≥ 0: one side only, e.g. [(0, −1), (0, 0)]; a co-moving frame of velocity v, [(j, v·(j+1)) for j < depth]; any other observer. Mutually exclusive with a non-default `scope` or `history`. `build_stencil(ndim, scope, history)` gives the builders' stencil. |
| `lag` | steps between context and next (default 1). |
| `bins` | for continuous input only: quantile bins over the whole trajectory. None = the input is already discrete. |
| `correction` | None (plug-in) or "miller_madow", applied to each entropy before the split. The identity still holds exactly because P is defined as H(next) − A. |
| `shuffle_floor` | when true, A is recomputed with the next states permuted across samples, giving the reading's own bias floor (`A_floor`) from the same formula. |
| `seed` | for the shuffle permutation. |

**Scope is the observation dependency made explicit.** For a deterministic local rule observed at the rule's own
scope (an elementary CA at r = 1), P = 0 for every rule. That is the degeneracy of the cell-count definition in
`theory/essays/observation_dependency_pac_measurement_unified.md` §7.2: "could change" equals "did change". An
observer narrower than the rule sees potential.

## 4. Contract

`balance_reading(X, scope=0, lag=1, bins=None, correction=None, shuffle_floor=True, seed=0, history=1, stencil=None) -> BalanceReading`

- **X** has shape (T, N) for a 1D lattice or (T, nu, nv) for a 2D lattice. Integer labels are relabelled to
  0..k−1, so readings are invariant to symbol names. Floats require `bins`.
- **Estimation** pools (context, next) pairs over all cells and context times max(dt) ≤ t < T − lag, which assumes a homogeneous rule.
  Entropies are in bits.
- **BalanceReading** (frozen dataclass): P, A, H, ratio, b, A_floor, n_samples, alphabet, n_contexts_seen, scope,
  lag, bins, correction, history (max dt + 1), stencil (the points used), version. `scope` is None when an explicit
  stencil was passed. `to_dict()` gives a JSON-ready dict.
- **Raises** ValueError on a float input without `bins`, on no time step left beyond `lag` and the stencil's
  history, on a negative scope, on history < 1, on an empty stencil, a repeated point, a point of the wrong
  dimension or with dt < 0, and on a stencil passed with a non-default scope or history.
- **Defaults are 2.0.0's readings bit-for-bit** (pinned in the tests).

## 5. Lineage: v1 and why v2 replaces it

v1 is `papers/standalone/cellular_automata_xi_clustering/Code/core/pac_embedding.py` in dawn-field-theory (Dec 2025):

    P = 1 − min(H_density / log2(20), 1)
    A = min(0.5·MI + 0.3·min(structure/10, 1) + 0.2·blockH/8, 1),  then P, A /= (P + A)
    ratio = P / A

Its weights are hand-picked and it forces P + A = 1. The corpus holds at least six divergent copies.
dawn-field-theory exp_13 (alternative embeddings) found the 1.057 Class IV clustering metric-dependent
(`theory/corrections.md`: Class IV means 0.998–12.26 by embedding). The corrected claim is the existence of a
boundary, not its numerical label.

v1 is kept runnable and frozen as `fracton.balance.legacy.pa_ratio_v1` (verbatim port, including the paper's
single-cell initial condition, width 101 and 200 steps), so the published number can be reproduced and v2 read
beside it. It is never edited.

## 6. Also provided

`fracton.balance.eca`: a minimal elementary CA (rule table, periodic, vectorised), so the regression suite lives with
the library.

## 7. Tests (`tests/test_balance.py`)

- The identity P + A = H to 1e-12 on random inputs, both estimators, 1D and 2D.
- Limits: a constant trajectory gives H = 0 and nan ratio and b; a period-2 trajectory at scope 0 gives P ≈ 0 and
  b ≈ −1; iid noise gives A at its shuffle floor and b ≈ +1.
- The shuffle floor tends to 0 as samples grow.
- Invariance to relabelling symbols.
- The scope degeneracy: every ECA rule at scope 1 gives P = 0.
- `pa_ratio_v1` reproduces the paper's Rule 110 value (1.0579).
- Floats without `bins` and bad shapes raise.
- (2.1.0) The defaults reproduce pinned 2.0.0 readings exactly; arbitrary stencils (time and space offsets, lag 2)
  match an independent slow reference; scope/history equal their explicit stencils (2D); a depth-2 history
  resolves a cycle depth 1 cannot; shift rule 170 has P = 0 in its co-moving frame and b ≈ +1 at rest; bad stencils
  raise.

Mutation checks (by hand, recorded in the changelogs): breaking the identity makes the identity tests fail (2.0.0);
ignoring each point's dt makes the stencil reference and history tests fail (2.1.0).
