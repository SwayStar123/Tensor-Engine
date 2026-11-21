# RhoDynamics.lean: notes

Status: the whole file compiles, no `sorry`, no warnings. Nothing is left as a statement only.
File: `RhoDynamics.lean` (this directory), `import Mathlib` only, namespace `TensorEngine.RhoDynamics`.
Toolchain: Lean 4.34.1 (commit 5045d0056413), Lake 5.0.0; Mathlib rev d13f23b723b8a846827a245b89c10fc7d3f11612
(inputRev v4.34.1, from `formal/lake-manifest.json`), oleans from `lake exe cache get`.
Command (from `formal/`, `LEAN_NUM_THREADS=3`): `lake env lean <scratchpad>/lean/RhoDynamics.lean`, exit 0.
No tracked file touched, nothing added under `formal/` (`git status --short` empty; `.lake` is ignored).
The TensorEngine library was not built, so nothing is imported from it; the bridges below are not written.

## Exact final output (also in `compile.log`); the `#print axioms` lines are the whole output

```
'TensorEngine.RhoDynamics.Q_sub_D' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.rho_mul' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.Q_le' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.rho_bounds' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.split_pooled' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.split' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.rho_mul_split' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.rho_eq_drift_mul_share' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.rho_eq_drift_mul_share'' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.lift' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.lift_ratio' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.offdiag_floor' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.Q_floor' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.ratio_floor' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.multiplier_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.transfer_bounds' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.profile_div_tendsto' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.sqrt_profile_linear' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.sqrt_profile_flat' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.ar1_offdiag' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.ar1_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.ar1_offdiag_le' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.loop_unique' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.RhoDynamics.loop_root_le' depends on axioms: [propext, Classical.choice, Quot.sound]
```

## Definitions

`D U = Σ‖U l‖²`, `Q U = ‖Σ U l‖²`, `diag U V = Σ_i ⟪U i, V i⟫`, `off U V = Σ_i Σ_{j ≠ i} ⟪U i, V j⟫`,
`rho U = (Q U / D U - 1) / (L - 1)`, all for `U V : Fin L → E`, `E` a real inner product space.

## What is proved, with the edge cases in the statements

| Item | Theorems | Hypotheses / edge cases |
|---|---|---|
| T1 | `inner_sum_sum`, `Q_sub_D` (`Q - D = off U U`), `rho_mul` (`rho·(L-1)·D = off U U`) | none at all: `rho_mul` is unconditional (L = 0, 1 and D = 0 give 0 = 0; `D = 0 → Q = 0` is `Q_eq_zero_of_D_eq_zero`) |
| T2 | `Q_nonneg`, `Q_le` (`Q ≤ L·D`), `rho_bounds` | `rho_bounds` needs `1 < L`, `0 < D U` (rho is junk otherwise) |
| T3 | `split_pooled`, `split`, `rho_mul_split`, `rho_eq_drift_mul_share`, `rho_eq_drift_mul_share'`, `D_add` | pooled form needs only `off N N = 0`, `off N A = 0`; the diagonal cross `diag N A` is free. `rho = r·D_A/D` needs only `0 < D (N+A)` (true at L = 1 as 0 = 0, at `D A = 0` as junk·0). Primed version adds `diag N A = 0` to get the denominator `D N + D A`. `D_add`: `D(N+A) = D N + 2 diag N A + D A` |
| T4 | `lift` (division-free), `lift_ratio` | `off X A = 0`, `diag X A = 0`; ratio form needs only `0 < D (X+A)` (an empty channel has weight 0) |
| T5 | `transfer_bounds`, `profile_div_tendsto`, `sqrt_profile_linear`, `sqrt_profile_flat` | `1 ≤ L0 ≤ L1` real, `0 ≤ r ≤ 1`. The limits hold for all real `a b`, so `a ≥ 0`, `b > 0` are not assumed. Added `√(L·J(L))/L → √b` |
| T6 | `offdiag_floor`, `Q_floor`, `D_add_le`, `ratio_floor`, `multiplier_bound` | see below |
| T7 | `lag_sum_range`, `lag_sum` (general lag kernel `g`), `ar1_offdiag`, `ar1_bound`, `ar1_offdiag_le` | `|i-j|` is `Nat.dist`; identity for every real `t` and every `L`; bound for `0 ≤ t < 1` |
| T8 | `loop_root_exists`, `loop_unique` (`∃! x, 0 ≤ x ∧ p l u κ x = 0`), `loop_root_le` | `1 ≤ l`, `0 ≤ u`, `0 ≤ κ` (real `l`); `κ ≤ 1` is not needed |

T6 as proved (differences from the request):
- `offdiag_floor`: `k0 t² L (L-1) ≤ Q(N+A) - D(N+A)` from the floor on the off-diagonal overlaps only
  (`i ≠ j`); no sign condition on `k0`, `t`. `Q_floor` drops `D ≥ 0`. `Q` is the whole write's, not only the drift's.
- `ratio_floor`: `k0 t² (L-1) / (a + M t² + 2 √(a M) t) ≤ Q/D - 1`, with `0 ≤ k0, a, M, t`, `‖N i‖² ≤ a`,
  `‖A i‖² ≤ M t²`, `0 < D (N+A)` (which excludes L = 0 and makes the denominator positive). The diagonal cross is
  bounded through `‖N i + A i‖ ≤ √a + √M t`.
- `multiplier_bound`: `c² Q ≤ s²`, `0 < k0`, `0 < t`, `0 ≤ s`, `1 < L` give `c ≤ s / (t √(k0 L (L-1)))`.
  It is an upper bound on `c` of any sign (the proof bounds `|c|`).
- What T6 does not say: that alpha = 1 follows. It gives `c = O(1/L)` under the positivity premise; the premise
  (a uniform positive floor `k0` on drift overlaps) is an assumption, not derived.

## Where each would sit in the repo, and the bridge it needs

Common bridge (not written): the repo measures vectors by `ms n x = (Σ x_i²)/n` and `crossN u w = (Σ u_i w_i)/n`
(`TrainedDeep/Basic.lean`), i.e. on `EuclideanSpace ℝ (Fin n)`, `ms n x = ‖x‖²/n` and `crossN u w = ⟪u, w⟫/n`.
One lemma pair `ms_eq_norm_sq_div`, `crossN_eq_inner_div` turns every statement here into the `ms` form (all
identities are homogeneous of degree 2, so the `1/n` cancels in `rho`, in `Q/D` and in `f`).

- T1 `Q_sub_D`, `rho_mul`: a new `TrainedDeep/WriteGram.lean` importing pr372 `TrainedDeep/Flow.lean`, with
  `U l = y_(l+1) - y_l = k·bb_l(y_l) + e_l`. It is the many-term version of `ms_add_smul` (Basic.lean:65,
  `ms(x + k b) = ms x + k² ms b + 2k crossN x b`), which is the L = 2 case after the bridge.
- T2 `Q_le`: same content as `DepthRay/Prefix.lean` `norm_sum_sq_le` (`‖Σ_(l<j) v_l‖² ≤ j Σ‖v_l‖²`); bridge is
  `Fin L` versus `range j` (`Fin.sum_univ_eq_sum_range`). `rho_bounds` is new (the repo has no Gram ratio).
- T3 `split_pooled`: beside `Flow.lean`'s `ys`/`es` pair (noise `N l = k·bb_l(y_l)`, drift `A l = es l`). It is
  pointwise in ω; `DepthRay/Prefix.lean` `integral_norm_sum_sq` is the expectation-level statement of
  `off N N = 0`. Bridge: integrate `Q_sub_D` and use the HORTH field (`∫ crossN (xs l) (b l) = 0`,
  ThmHalf.lean:86) to get `∫ off N N = 0`, `∫ off N A = 0`; the split then holds for `∫Q`, `∫D` by linearity
  (the proof of `split_pooled` is linear in the two `off` terms, so the expectation version is the same three
  lines over `∫`). Stating it for a general bilinear form rather than `⟪·,·⟫` would give both at once.
- T4 `lift`, `lift_ratio`: same file as T3; channels = init stream / trained part as in `valsHalf`.
- T5 `transfer_bounds` and the limits: pure real analysis, next to the depth-law claim that uses it
  (`claims/trained_deep.py`, `used_by` `depth_law.RUN_DEPTH_COHERENCE`); no bridge needed.
- T6: `TrainedDeep/WriteGram.lean`, after T3; `D_add_le` is the `Fin L` analogue of `ms_sum_range_le`
  (Basic.lean:90) with `abs_crossN_le` (ThmHalf.lean:31) playing the Cauchy-Schwarz role. Bridge to `PNNet`:
  `c` is `kres`, `s²` the bound on `ms` of the stream displacement.
- T7: standalone combinatorics (`Mathlib`-level); would sit in `DepthRay/` beside `Prefix.lean`. Bridge: a
  family with `⟪A i, A j⟫ = σ² t^|i-j|` gives `off A A = σ² · ar1` and `rho ≤ 2t/((1-t)(L-1))` via `rho_mul`.
- T8: not tied to the shipped engine (the imposed-alpha law is not the engine's); by CLAUDE.md it should not be
  merged except as a recorded refutation.

## Caveats

- `import Mathlib` (whole library) was used; a merged version needs direct imports (`tools/lean_imports.py`).
- Statements are pointwise (one realisation). No probability, no network, no dynamics: nothing here shows the
  hypotheses (`off N N = 0`, the overlap floor, equal rho at two depths) hold for the engine's trained network.
- Not reviewed by a second agent and not statement-reviewed (`docs/cloud_tasks.md` bar).

## Added after the referee (compiled by the orchestrator only; compile.log is the 27-theorem run)

`offdiag_floor_pooled`, `ratio_floor_pooled`, `multiplier_bound_pooled`: the pooled forms of the floor lemmas
(hypotheses `off N N = 0`, `off N A = 0`, `k * L * (L - 1) <= off A A`), which is what Theorem A supplies: its
pairwise floor is not depth-uniform, only the pair average is.
