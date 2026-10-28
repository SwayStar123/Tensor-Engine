/- Degenerate NETSOR⊤+ programs, part 4: rank stability when the degenerate inputs read the moments
   (`rankStableG_of_localRel`). If, at every moment vector near the limit moments, the input of a zero-pivot use is
   an exact linear combination of the earlier inputs of its class (`LocalRel`; the coefficients may depend on the
   moments), its empirical pivot is 0 whenever the empirical moments are in that neighbourhood, which has
   probability → 1 by the stage-wise convergence of the parameters (`thetaHatGM_cvp_deg`, whose hypothesis
   `PivotsOK` is the induction hypothesis on the earlier uses). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Exact

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The input of u is, at every moment vector near the limit moments of stage u, an exact (pointwise in the row)
    linear combination of the inputs of the earlier uses of its class; the coefficients may depend on m. -/
def LocalRel (K u : ℕ) : Prop :=
  ∀ᶠ m in 𝓝 (fun b : Fin u => pg (thetaStarG mat tr σ φ ψ K u) 4 b b), ∃ β : ℕ → ℝ, ∀ v : Fin u → ℝ,
    σ u * φ u m v = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
      β s * (σ s * φ s (fun b : Fin s => m (Fin.castLE s.isLt.le b)) (fun b => v (Fin.castLE s.isLt.le b))) else 0

variable {φ}

/-- If the relation holds at the moments stored in θ, the pivot of u of the rows G with the inputs read at θ is 0. -/
lemma rowPivot_zero_of_rel {n u : ℕ} (θ : ParG u) (G : Fin n → Fin u → ℝ) (β : ℕ → ℝ)
    (h : ∀ v : Fin u → ℝ, σ u * φ u (fun b : Fin u => pg θ 4 b b) v = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
      β s * (σ s * φ s (fun b : Fin s => pg θ 4 (Fin.castLE s.isLt.le b) (Fin.castLE s.isLt.le b))
        (fun b => v (Fin.castLE s.isLt.le b))) else 0) :
    cholRec (cls mat tr) (empGramM σ φ θ G) u u = 0 := by
  let X : ℕ → Fin n → ℝ := fun a i => inpM σ φ θ u a (G i)
  have hΓ : empGramM σ φ θ G = gramB (ipForm n) X := rfl
  rw [hΓ]
  refine pivot_zero_of_span (ipForm n) (cls mat tr) X (ipForm_symm n) (ipForm_pos n) β (funext fun i => ?_)
  simp only [X, inpM, le_rfl, ↓reduceDIte, Fin.castLE_refl, Finset.sum_apply]
  rw [h]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases hc : cls mat tr s = cls mat tr u
  · simp only [hc, ↓reduceIte, Pi.smul_apply, smul_eq_mul, s.isLt.le, ↓reduceDIte]
    rfl
  · simp only [hc, ↓reduceIte, Pi.zero_apply]

variable {ψ}

/-- **Rank stability from local exact relations**: if every zero-pivot use (of a matrix used again before K) satisfies
    `LocalRel`, the program is rank stable. -/
theorem rankStableG_of_localRel (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ)
    (h : ∀ u j, u < j → j < K → mat u = mat j →
      cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0 → LocalRel mat tr σ φ ψ K u) :
    RankStableG mat tr σ φ ψ K := by
  intro u
  induction u using Nat.strong_induction_on with
  | _ u ih =>
  intro j huj hjK hm h0
  have huK : u ≤ K := (huj.trans hjK).le
  -- the earlier pivots: nonzero in the limit or rank stable (induction hypothesis)
  have hOK : PivotsOK mat tr σ φ ψ K u := by
    intro u' j' huj' hjK' hu' hm'
    by_cases hp : cholRec (cls mat tr) (gramG mat tr σ φ u' (thetaStarG mat tr σ φ ψ K u')) u' u' = 0
    · exact Or.inr (ih u' hu' j' huj' hjK' hm' hp)
    · exact Or.inl hp
  have hθ := thetaHatGM_cvp_deg mat tr σ hφ hψ huK hOK u le_rfl
  obtain ⟨ε, hε, hN⟩ := Metric.eventually_nhds_iff.1 (h u j huj hjK hm h0)
  refine (tendsto_congr fun n => rowPivot_measure mat tr σ hφ hψ (n := n) huK le_rfl).1 ?_
  -- a nonzero pivot needs some empirical moment ε-far from its limit
  have hsub : ∀ n, {E : Fin n → Fin u → ℝ | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K u E)
      (fun i => zG mat tr σ φ u (thetaHatG mat tr σ φ ψ K u E) (E i))) u u ≠ 0}
      ⊆ ⋃ b : Fin u, {E | ε ≤ |thetaHatG mat tr σ φ ψ K u E b b 4 - thetaStarG mat tr σ φ ψ K u b b 4|} := by
    intro n E hE
    by_contra hne
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hne
    have hd : dist (fun b : Fin u => pg (thetaHatG mat tr σ φ ψ K u E) 4 b b)
        (fun b : Fin u => pg (thetaStarG mat tr σ φ ψ K u) 4 b b) < ε := by
      refine (dist_pi_lt_iff hε).2 fun b => ?_
      simp only [pg, b.isLt, ↓reduceDIte, Fin.eta, Real.dist_eq]
      exact hne b
    obtain ⟨β, hβ⟩ := hN hd
    exact hE (rowPivot_zero_of_rel mat tr σ _ _ β hβ)
  have hsum : Tendsto (fun n => ∑ b : Fin u, Limits.weightLaw n u
      {E | ε ≤ |thetaHatG mat tr σ φ ψ K u E b b 4 - thetaStarG mat tr σ φ ψ K u b b 4|}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin u)) fun b _ => hθ b b 4 ε hε
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun n => zero_le)
    fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _)

end TensorEngine.Programs.GenX
