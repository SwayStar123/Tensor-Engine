# Batch: gate 1a.1's level theorems (task 107 goal 1)

Repo: Tensor Engine (read CLAUDE.md; its rules bind). Git worktree on D:. Do NOT commit, and do NOT run lake or any
build or test (the lead builds and sends you errors). Check every Mathlib name against `formal/.lake/packages/mathlib`
by grep; do not guess names.

## Context
Gate 1a.1 (`experiments/release/coord.py`: `low_side`, `tested_null`, `null_distance`, `lack_of_fit`) tests a law's
lack of fit with a Hotelling distance to a pilot-widened box. The two claims are in `tensor_engine/claims/gate_level.py`;
their Lean statements are generated in `formal/TensorEngine/Generated/GateLevel.lean` (do not edit; read them there).

## Goal: prove both in `formal/TensorEngine/Proofs/GateLevel.lean` (replace the two `sorry`s; statements unchanged)
1. `lack_of_fit_distance_scalar_identity_holds`: the closed form equals n times the infimum over the box of
   (c - Σ q_w r_w)²/S. The image of the box under r ↦ Σ q_w r_w is exactly [e0, e1] (each coordinate's image is
   [min(q lo, q hi), max(q lo, q hi)]); the squared distance from c to an interval is gap²; both directions: a lower
   bound for every box point (`le_ciInf`) and attainment by the box point that clamps (e.g. r_w = lo or hi chosen by
   the sign of q_w, interpolated so Σ q r hits the clamp of c into [e0, e1]; the intermediate value of a continuous
   path from the min-corner to the max-corner, or a direct construction). The infimum is over a nonempty subtype
   (lo ≤ hi) and bounded below by 0.
2. `lack_of_fit_level_identity_holds`: let g = 1 + tq sd/(√np mp), μ = Q^T(ρ m / mp). On the event that no width fails
   its bound (mp + tq sd/√np ≥ m for every w), t_w := m_w/mp_w ∈ (0, g_w], so ρ_w t_w lies in
   [min(lo g, 0), max(hi g, 0)] (case split on the sign of ρ_w); hence that point is in the subtype, and the infimum
   (bounded below by 0: Sinv positive semidefinite) is ≤ the quadratic form at it (`ciInf_le`). So
   {thr < n · inf} ⊆ {thr < n · quad(μ)} ∪ ⋃_w {width w fails}; measure_union_le, measure_iUnion_fintype_le (or
   measure_biUnion_finset_le), the two hypotheses, then ENNReal.ofReal arithmetic: ofReal a + Σ_w ofReal b_w =
   ofReal(a + Σ b) for nonnegative terms (ENNReal.ofReal_add, ENNReal.ofReal_sum_of_nonneg), with the constant
   (coverage_share = 1/2 in the generated statement) and W > 0, α ≥ 0. No measurability is needed (outer measure
   monotonicity and subadditivity).
3. A nondegenerate witness theorem for 2 at the end of the file, `lack_of_fit_level_witness`: a concrete instance
   (e.g. W = p = 1, a finite probability space with at least two points of positive mass, Q = 1, Sinv = 1, a pilot
   whose bound fails on a positive-probability event) where every hypothesis holds and both P(width fails) and
   P(T² > thr) are positive, concluding the theorem's bound. One-line docstring saying what it shows.

## Rules
No `sorry`, `axiom`, `native_decide`; never derive False from a sorry. Lean code lean, one-line docstrings.
Final message: what you wrote and anything you are unsure compiles.
