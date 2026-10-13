/- The special cases of general NETSOR⊤ without nondegeneracy hypotheses (round 3).
   * No transposes: the general limit row map is the stage-2 linear map `mv (limStage k)` with zero pivots allowed
     (`zG_false_free`: a zero pivot s gives λ_s L_ss = 0, but then every later Cholesky coefficient L_ks of its
     matrix is (…)/0 = 0 too, so the term L_ks γ_s vanishes on both sides); hence the reuse master theorem holds
     without `NonDegenerate` (`netsor_master_reuse_free`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.General.Special

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

/-- **Without transposes the general limit is the stage-2 limit, zero pivots allowed.** -/
theorem zG_false_free {K : ℕ} :
    ∀ k, k ≤ K → ∀ ξ, zG mat (fun _ => false) σ φ k (thetaStarG mat (fun _ => false) σ φ K k) ξ
      = mv (limStage mat σ φ k) ξ := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hk ξ
  cases k with
  | zero => exact funext fun c => c.elim0
  | succ k =>
      have hφc : ∀ m, Continuous (φ m) := fun m => by
        obtain ⟨L', p', h'⟩ := hφ m
        exact h'.continuous
      have hkK : k < K := Nat.lt_of_succ_le hk
      have hgram : ∀ u ≤ k, gramG mat (fun _ => false) σ φ u (thetaStarG mat (fun _ => false) σ φ K u)
          = limGram σ φ (limStage mat σ φ u) := by
        intro u hu
        funext a b
        unfold gramG limGram
        simp_rw [ih u (Nat.lt_succ_of_le hu) (hu.trans (Nat.le_of_succ_le hk))]
      have hrow : ∀ t (ht : t ≤ k), pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 0 k t
          = cholRec mat (limGram σ φ (limStage mat σ φ k)) k t := by
        intro t ht
        rw [pg_thetaStarG mat _ σ φ K (k + 1) k (Nat.lt_succ_self k) t ht]
        show cholRec (cls mat (fun _ => false)) (gramG mat (fun _ => false) σ φ k
          (thetaStarG mat (fun _ => false) σ φ K k)) k t = _
        rw [hgram k le_rfl, cholRec_false]
      -- a stored pivot times its inverse is 1, or the pivot is 0 and so is the coefficient of row k
      have hpiv : ∀ s < k, mat s = mat k →
          pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 3 s s
            * pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 0 s s = 1 ∨
          cholRec mat (limGram σ φ (limStage mat σ φ k)) k s = 0 := by
        intro s hs hm
        rw [pg_thetaStarG mat _ σ φ K (k + 1) s (hs.trans (Nat.lt_succ_self k)) s le_rfl,
          pg_thetaStarG mat _ σ φ K (k + 1) s (hs.trans (Nat.lt_succ_self k)) s le_rfl]
        have hU : usedLater mat K s := usedLater_of mat hs hkK hm.symm
        show (if (s : ℕ) = s ∧ usedLater mat K s then
            (cholRec (cls mat (fun _ => false)) (gramG mat (fun _ => false) σ φ s
              (thetaStarG mat (fun _ => false) σ φ K s)) s s)⁻¹ else 0)
          * cholRec (cls mat (fun _ => false)) (gramG mat (fun _ => false) σ φ s
              (thetaStarG mat (fun _ => false) σ φ K s)) s s = 1 ∨ _
        rw [if_pos ⟨rfl, hU⟩, hgram s hs.le, cholRec_false]
        by_cases hne : cholRec mat (limGram σ φ (limStage mat σ φ s)) s s = 0
        · right
          rw [cholRec_lt_same mat _ hs hm,
            cholRec_congr mat s (fun c d hc hd => limGram_stage mat σ φ hφc hs.le hc hd) s, hne, div_zero]
        · exact Or.inl (inv_mul_cancel₀ hne)
      have hrest : restP (thetaStarG mat (fun _ => false) σ φ K (k + 1)) = thetaStarG mat (fun _ => false) σ φ K k :=
        restP_growP _ _
      funext c
      refine Fin.lastCases ?_ (fun c' => ?_) c
      · have haR : ∀ (m k' : ℕ) (θ : ParG m) (S : Fin k' → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ),
            aRow mat (fun _ => false) θ S e s = e s := by
          intro m k' θ S e s
          simp only [aRow, not_opp_false, ↓reduceIte, sum_const_zero, sub_zero]
        show stG mat (fun _ => false) σ φ (k + 1) (thetaStarG mat (fun _ => false) σ φ K (k + 1)) ξ (Fin.last k) 0
          = mv (limStage mat σ φ (k + 1)) ξ (Fin.last k)
        simp only [stG, Fin.snoc_last, Matrix.cons_val_zero]
        unfold newG
        simp only [not_opp_false, ↓reduceIte, sum_const_zero, add_zero, haR]
        simp only [mv, limStage, Fin.lastCases_last]
        rw [Fin.sum_univ_castSucc, eg_last, hrow k le_rfl]
        congr 1
        refine sum_congr rfl fun s _ => ?_
        simp only [Fin.coe_castSucc]
        by_cases hm : mat s = mat k
        · rw [if_pos ((cls_false_iff mat).2 hm), hrow s s.isLt.le]
          unfold gamRow
          simp only [haR, not_opp_false, ↓reduceIte, sum_const_zero, add_zero]
          rcases hpiv s s.isLt hm with h1 | h0
          · rw [← mul_assoc (pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 3 s s), h1, one_mul]
            rw [show eg ξ (s : ℕ) = ξ (Fin.castSucc s) from eg_of_lt ξ (Fin.castSucc s)]
          · rw [h0, zero_mul, zero_mul]
        · rw [if_neg (fun h => hm ((cls_false_iff mat).1 h)), cholRec_lt_ne mat _ s.isLt hm, zero_mul]
      · show stG mat (fun _ => false) σ φ (k + 1) (thetaStarG mat (fun _ => false) σ φ K (k + 1)) ξ
            (Fin.castSucc c') 0 = _
        simp only [stG, Fin.snoc_castSucc]
        rw [mv_limStage_castSucc mat σ φ k ξ c', hrest]
        exact congrFun (ih k (Nat.lt_succ_self k) (Nat.le_of_succ_le hk) (Fin.init ξ)) c'

/-- **Master theorem for NETSOR programs with matrix reuse, no nondegeneracy hypothesis.** -/
theorem netsor_master_reuse_free (k : ℕ) :
    ∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsR mat σ φ n k Ws i)) / n
          - ∫ ξ, ψ (mv (limStage mat σ φ k) ξ) ∂(stdPi k)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have h := netsorGen_master_free mat (fun _ => false) σ φ hφ k ψ L p hψ ε hε
  simp_rw [gvarsT_false mat σ φ, zG_false_free mat σ φ hφ k le_rfl] at h
  exact h

end TensorEngine.Programs
