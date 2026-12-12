import TensorEngine.Proofs.Blocks.RectZdot.ClassGauss
import TensorEngine.Proofs.Programs.Measurable.IdentifyChol
import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.FrozenStats
import TensorEngine.Proofs.RankFree.ModeRate
import TensorEngine.Proofs.RankFree.PivotRates

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

lemma inverse_pivots_bdd {k : ℕ} (hk : k < K) {S : Set ℕ} (h : P.Mixed S)
    (hg : ∀ a b, P.opp a k → P.opp b k →
      Conv Rate.FastRate (fun n W => GenX.empGram P.input (P.rows k n W) a b)
        (Measurable.popGram 1 (P.frozen K) (P.law k) a b))
    (hs : ∀ t, P.opp t k → P.pivot t = 0 → P.pivotStable t) :
    ∀ t, P.opp t k → Mode.fast.bdd fun n W =>
      (gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.rows K n W)) t)⁻¹ := by
  intro t ht
  let c := cls P.mat P.tr
  let w := oppClass P.mat P.tr k
  let Γ₀ := Measurable.popGram 1 (P.frozen K) (P.law k)
  let Γ (n : ℕ) (W : Draw M n) (a b : ℕ) :=
    if P.opp a k ∧ P.opp b k then GenX.empGram P.input (P.rows k n W) a b else Γ₀ a b
  have hΓ (a b : ℕ) : Conv Rate.FastRate (fun n W => Γ n W a b) (Γ₀ a b) := by
    by_cases h : P.opp a k ∧ P.opp b k
    · simpa only [Γ, if_pos h] using hg a b h.1 h.2
    · intro ε hε
      simp only [Γ, if_neg h, sub_self, abs_zero]
      exact Rate.FastRate.mono (fun n _ => by simp [not_le.mpr hε]) Rate.FastRate.zero
  have hpop (j : ℕ) (hj : j < k) :
      P.pivot j = cholRec c Γ₀ j j ^ 2 := by
    let φ := P.frozen K
    have hreg := frozen_poly P S h
    have hm a := (hreg a).1
    have hP := Measurable.polyClass (mat := P.mat) (tr := P.tr) (σ := 1)
      (θ := 1) hm (fun a => (hreg a).2)
    rw [Program.pivot, ← P.law_frozen_prefix (show j ≤ K from hj.le.trans hk.le),
      Measurable.qStar_eq_cholRec_sq (hP.memLp_inp hm)]
    congr 1
    refine cholRec_congr c j (fun a b ha hb => ?_) j
    dsimp [Γ₀]
    rw [← P.law_frozen_prefix hk.le]
    exact Measurable.popGram_stage hm hj.le ha hb
  have hactual (n : ℕ) (W : Draw M n) (j : ℕ) (hj : P.opp j k) :
      cholRec c (Γ n W) j j = gsNrm c (GenX.xin P.input (P.rows j n W)) j := by
    have hc := Blocks.cholRec_congr_class c w k
      (Γ := Γ n W) (Γ' := GenX.empGram P.input (P.rows k n W))
      (fun a b ha hb hca hcb => if_pos (And.intro (And.intro ha hca) (And.intro hb hcb)))
      j hj.1 hj.2 j
    rw [hc, GenX.empGram_eq_ip, ← (gs_chol c (GenX.xin P.input (P.rows k n W)) j).2]
    exact (gs_congr c _ j
      (fun a ha => GenX.xin_gvarsT_stage P.mat P.tr P.input ha hj.1.le W)).2.2.1
  have hz (j : ℕ) (hj : P.opp j k) :
      cholRec c Γ₀ j j ≠ 0 ∨ Rate.FastRate fun n => matsLaw M n {W | cholRec c (Γ n W) j j ≠ 0} := by
    by_cases h0 : cholRec c Γ₀ j j = 0
    · right
      have hp0 : P.pivot j = 0 := by rw [hpop j hj.1, h0]; norm_num
      simpa only [hactual _ _ j hj, Program.pivotStable] using hs j hj hp0
    · exact Or.inl h0
  refine bdd_of_mode_cv .fast (c := (cholRec c Γ₀ t t)⁻¹) ?_
  have hcv := cholRec_cv_fast (μ := matsLaw M) c Γ Γ₀ hΓ t
    (fun j hj he => hz j ⟨hj.trans ht.1, he.trans ht.2⟩) t
  apply (inv_pivot_cv_fast hcv (hz t ht)).congr
  intro n W
  rw [hactual n W t ht]
  congr 1
  exact ((gs_congr c _ t (fun a ha =>
    GenX.xin_gvarsT_stage P.mat P.tr P.input ha (ht.1.trans hk).le W)).2.2.1).symm

end TensorEngine.Programs.RankFree
