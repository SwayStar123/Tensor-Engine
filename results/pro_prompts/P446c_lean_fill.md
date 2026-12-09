# P446c: fill three Lean proofs (Lean 4 + Mathlib), Tensor Engine repo

You are in the repo root (a git worktree). You may edit ONLY these two files:
- `formal/TensorEngine/Proofs/Programs/Measurable/RankStability.lean`
- `formal/TensorEngine/Proofs/Programs/Measurable/GramStability.lean`
Replace each `sorry` (four theorems) with a complete proof. You may add private helper lemmas in those files (above the theorem that
uses them) and imports of existing repo modules or Mathlib. You cannot run lake/lean (read-only commands only), so
write carefully against the actual definitions: read every lemma you use in the repo before using it, and mimic the
existing proofs cited below, which compile.

Forbidden: `sorry`, `admit`, `axiom`, `native_decide`, `decide := true` tricks, deriving `False` from anything other
than real hypotheses, changing any theorem statement, editing any other file. Lean style: no `;`-chained tactics on
one line, lines ≤ 120 characters, one-line docstrings for helpers.

## The four theorems (statements fixed)

1. `netsor_measurable_zero_stability` (RankStability.lean): ∀ s ∃ C ≠ ⊤, ∀ f with f =ᵐ[limLaw mat tr σ φ 1 K] 0,
   ∀ n ≥ 1, matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ≤ C / n^s. f need NOT be measurable.

   Route:
   - `obtain ⟨Ω, hΩm, hrate, hac⟩ := (prefixInvariant_all (squareDesign (mat := mat) (tr := tr) (σ := σ) hφm) hφm
     (polyClass hφm hφ) K).event` (see `Master.lean` `netsor_measurable_master_rate` for the exact argument order:
     `prefixInvariant_all _ hφm (polyClass hφm hφ) K`; `PrefixEvent` in `Invariant.lean`; `Design.Rate` /
     `Design.RateAt` in `Design.lean`; for `squareDesign`, `ι = {n // 0 < n}`, `F = ⊤`, `N z = m z = z`,
     `X _ = rowX σ φ`; use `Filter.eventually_top.1` as `rate_of_prefixInvariant` does).
   - `obtain ⟨C, hC, h⟩ := hrate s`; take this C (it does not depend on f).
   - For f with hf: get a measurable null set: `hf : ∀ᵐ u ∂μ, f u = 0`; use `measurableSet_toMeasurable` /
     `measure_toMeasurable` on `{u | f u ≠ 0}` (Mathlib: `ae_iff`, `MeasureTheory.toMeasurable`) to get a measurable
     B ⊇ {f ≠ 0} with μ B = 0. Then {Ws | ∃ i, f (row i) ≠ 0} ⊆ gvarsT ⁻¹' {G | ∃ i, G i ∈ B} =: gvarsT ⁻¹' S, S
     measurable (`MeasurableSet.iUnion` over `i : Fin n` of preimages under `measurable_pi_apply i`).
   - `measure_mono`, then transfer exactly as `rate_of_prefixInvariant` (Master.lean) does:
     `rw [← Measure.map_apply (measurable_gvarsT hφm K) hS, gvarsT_eq_rowX, GenX.resampleGen_law mat tr (rowX σ φ)
     (meas_rowX hφm) K, Measure.map_apply (GenX.measurable_resGen mat tr _ (meas_rowX hφm) K) hS]`
     (check the exact names and which `measurable_gvarsT` that proof uses).
   - Bound weightLaw (resGen ⁻¹' S) ≤ weightLaw (Ω z ∩ resGen ⁻¹' S) + weightLaw (Ω z)ᶜ (`measure_mono` into the
     union, `measure_union_le`), the first term is 0 by `hac z` (`RestrictedAC` in `ZeroInnovation.lean`: for
     measurable B with ν B = 0 and each row i, P (A ∩ u i ⁻¹' B) = 0; union over `i : Fin n` with
     `measure_iUnion_null_iff`, or use `relations_hold_on_event` with ρ := indicator of B), the second is the rate.

2. `netsor_measurable_rank_stability` (RankStability.lean): a.s. under any coupling, eventually f = 0 at every row.
   Route: `ProgramsAS.ae_eventually_of_summable` (`ProgramsAS/Coupling.lean`, namespace check needed: it is stated
   for `μ : ∀ n, Measure (Ω n)`, A n arbitrary sets) with A n := {Ws | ∃ i, f (gvarsT … n K Ws i) ≠ 0}; summability
   from theorem 1 at s = 2: it gives `Rate.InvSqRate` of `fun n => matsLaw M n (A n)`; then `Rate.invSq_summable`
   (`Rate/Ideal.lean`; needs `∀ n, a n ≤ 1`: `prob_le_one`, matsLaw is a probability measure — find its
   `IsProbabilityMeasure` instance as other proofs do). `ae_eventually_of_summable` gives `∀ᶠ n, W n ω ∉ A n`; unfold
   to `∀ i, f (…) = 0` with `not_exists`, `not_not`.

3. `netsor_measurable_gram_rank_stability_rate` (GramStability.lean): ∀ s ∃ C ≠ ⊤, ∀ n ≥ 1,
   P(ker Kn ≠ ker Kstar) ≤ C/nˢ. Then 4. `netsor_measurable_gram_rank_stability` (a.s. eventually equal kernels)
   follows from 3 at s = 2 exactly as theorem 2 follows from theorem 1 (`ae_eventually_of_summable`,
   `Rate.invSq_summable`); no a.s. master theorem is needed. For theorem 3 the bad event is contained in the union of
   (i) the zero-stability bad event of theorem 1 for f := ∑ j, (∑ a, w j a * ψ a u) ^ 2 (w_j a basis of ker Kstar)
   and (ii) the finitely many deviation events {|entry_ab(Kn) − Kstar_ab| ≥ δ} of `netsor_measurable_master_rate`
   (Master.lean, test ψ a * ψ b, which is Borel and PolyBounded), δ > 0 from the linear-algebra helper below; sum
   the rates (`Rate.FastRate.add`, `finset_sum` in `Rate/Fast.lean`, or directly). Note the master theorem's average
   is `(∑ i, ψ (row i)) / n` with ψ := fun u => ψ a u * ψ b u. Kernel statement for both:
   `LinearMap.ker (Matrix.toLin' Kn) = LinearMap.ker (Matrix.toLin' Kstar)` with
   `LinearMap.ker (Matrix.toLin' Kn) = LinearMap.ker (Matrix.toLin' Kstar)` with
   `Kn = Matrix.of fun a b => (∑ i, ψ a (row i) * ψ b (row i)) / n`, `Kstar = Matrix.of fun a b => ∫ u, ψ a u * ψ b u ∂μ`.
   Mathematical proof (refereed):
   - (⊇) Let v ∈ ker K*. Then vᵀK*v = ∫ (Σ_a v_a ψ_a)² dμ = 0 (integrability: ψ_a ψ_b are Borel polynomially bounded,
     hence μ-integrable: `(polyClass hφm hφ).integrable` as used in `ProgramsMeasurable.lean`, or the `PolyBounded`
     product lemmas in `Moments.lean`), so g_v := Σ_a v_a ψ_a = 0 μ-a.e. (`integral_eq_zero_iff_of_nonneg`). Apply
     theorem 2 to f := fun u => ∑ j, (∑ a, w j a * ψ a u) ^ 2 for a basis w_1..w_r of ker K* (or for each basis vector
     separately and intersect finitely many a.e. events with `ae_all_iff` / `Filter.eventually_all`): eventually every
     row has w_j · ψ(row i) = 0, hence Kn w_j = 0, hence ker K* ⊆ ker Kn (a submodule spanned by the w_j). Choosing a
     basis: `Module.finBasis` of the finite-dimensional `LinearMap.ker (Matrix.toLin' Kstar)`, or avoid bases by
     working with `Basis.ofVectorSpace`.
   - (⊆) on the event where every entry of Kn is within δ of K* (rate from `netsor_measurable_master_rate`). Let V = (ker K*)ᗮ (orthogonal complement in `EuclideanSpace ℝ (Fin l)`, or argue with the quadratic form
     directly on `Fin l → ℝ` with the dot product). K* is PSD and vᵀK*v > 0 for v ∈ V \ {0}; by compactness of the
     unit sphere of V there is λ > 0 with vᵀK*v ≥ λ‖v‖² on V. Once |Kn_ab − K*_ab| < λ/(2 l + 1) for all a, b,
     vᵀKn v ≥ (λ/2)‖v‖² on V (bound |vᵀ(Kn − K*)v| ≤ Σ_ab |Δ_ab||v_a||v_b| ≤ l·max|Δ|·‖v‖² in the sup or Euclidean
     norm; pick the constant to match the norm you use). If Kn x = 0, write x = a + v with a ∈ ker K* (⊆ ker Kn on the
     same eventual event) and v ∈ V: Kn v = 0, so vᵀKn v = 0, so v = 0, so x ∈ ker K*.
   - Simplification allowed: an alternative purely algebraic route for (⊆) is fine (e.g. via rank: `Matrix.rank`
     lower semicontinuity is NOT in Mathlib, so prefer the quadratic-form argument).
   Split into helper lemmas: (a) a deterministic linear-algebra lemma "if A is PSD symmetric, ker A ⊆ ker B, and
   |B_ab − A_ab| < δ(A) for all a b with δ(A) > 0 depending only on A, and B symmetric, then ker B = ker A"
   (state it with an explicit ∃ δ > 0); (b) the probabilistic assembly (theorem 3), (c) theorem 4 from theorem 3.

Read before writing: `Master.lean`, `Invariant.lean`, `ZeroInnovation.lean`, `Design.lean`, `RateSucc.lean`
(`prefixInvariant_all`), `Moments.lean`, `PolyClass.lean`, `TestClass.lean`, `Rate/Fast.lean`, `Rate/Ideal.lean`,
`Rate/Defs.lean`, `ProgramsAS/Coupling.lean`, `Proofs/ProgramsMeasurable.lean`, and
`General/X/LawG.lean` (`resampleGen_law`) — all under `formal/TensorEngine/Proofs/`.

When done, reply with: the final contents of both files, the list of every external lemma name you used with the file
where you verified it exists, and any step you are unsure compiles.
