# Balance (Ξ-calc) Specification

**Module:** `fracton/balance/` · **Version:** 2.0.0 · **Status:** active · **Since:** 2026-12-07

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

## 3. Declared parameters (there are no others)

| parameter | meaning |
|---|---|
| `scope` | context radius. 0 = the cell's own past state. r ≥ 1 = the neighbourhood of radius r (1D: i−r..i+r; 2D: von Neumann, \|du\|+\|dv\| ≤ r). Periodic boundaries. |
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

`balance_reading(X, scope=0, lag=1, bins=None, correction=None, shuffle_floor=True, seed=0) -> BalanceReading`

- **X** has shape (T, N) for a 1D lattice or (T, nu, nv) for a 2D lattice. Integer labels are relabelled to
  0..k−1, so readings are invariant to symbol names. Floats require `bins`.
- **Estimation** pools (context, next) pairs over all cells and times t < T − lag, which assumes a homogeneous rule.
  Entropies are in bits.
- **BalanceReading** (frozen dataclass): P, A, H, ratio, b, A_floor, n_samples, alphabet, n_contexts_seen, scope,
  lag, bins, correction, version. `to_dict()` gives a JSON-ready dict.
- **Raises** ValueError on a float input without `bins`, on fewer than 2 time steps beyond `lag`, or on a
  negative scope.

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

Mutation check (by hand, recorded in the changelog): breaking the identity in the implementation makes the identity
test fail.
