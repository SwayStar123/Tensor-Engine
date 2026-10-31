/- The empirical parameters converge with explicit tail constants (`thetaHat_cvr`): the proof of
   `Programs.GenX.thetaHatGM_cvp` with every in-probability step replaced by its tail-constant version. This file
   holds the stage-k facts the step uses: the limit parameters of the earlier stages are kept and bounded by Θ, the
   limit Gram matrix is stable in the stage (continuity of the inputs from `QPL`, not `JointPL`), and the
   regularity of the stage-k integrands at the limit. -/
import TensorEngine.Proofs.RatesGeneral.TailRank
import TensorEngine.Proofs.RatesGeneral.RowReg
import TensorEngine.Proofs.RatesGeneral.Gauss
import TensorEngine.Proofs.RatesGeneral.Bound
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg usedLater cholRec cholRec_congr initCol stdPi)

lemma QPL.continuous {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {F : Ξ → (Fin m → ℝ) → ℝ} {θ₀ : Ξ} {c : QC}
    (hF : QPL F θ₀ c) : Continuous (F θ₀) :=
  hF.pseudoLipschitz.continuous

/-! ### The limit parameters of the earlier stages -/

section Limit

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  {K : ℕ} {Θ : ℝ}

/-- The uses of one class among the first K instructions are at most `cMax` many. -/
lemma card_le_cMax {k : ℕ} (hk : k < K) :
    ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cMax (cls mat tr) K :=
  Finset.le_sup (f := fun k => ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card)
    (Finset.mem_range.2 hk)

/-- Every entry of the stage-k limit parameters (k ≤ K) is bounded by Θ. -/
lemma star_abs_le (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) {k : ℕ} (hk : k ≤ K) :
    ∀ s t q, |thetaStarG mat tr σ φ ψ K k s t q| ≤ Θ := by
  intro s t q
  have h := pg_thetaStarGM_stage mat tr σ φ ψ (K := K) hk q s.isLt t.isLt
  have e1 := pg_abs_le hΘ0 hΘ q s t
  have e2 : pg (thetaStarG mat tr σ φ ψ K k) q s t = thetaStarG mat tr σ φ ψ K k s t q := by
    simp [pg, s.isLt, t.isLt]
  rwa [h, e2] at e1

/-- The stage-j input of the row map is continuous in the row at the limit parameters. -/
lemma cont_inp {cφ : ℕ → QC} (hφ : PhiReg φ cφ Θ K) (hΘ0 : 0 ≤ Θ)
    (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) {j : ℕ} (hj : j ≤ K) (a : ℕ) :
    Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a
      (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η) := by
  have hb := star_abs_le mat tr σ φ ψ hΘ0 hΘ hj
  have hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card
      ≤ cMax (cls mat tr) K := fun k hk => card_le_cMax mat tr hk
  have hS := qpl_stG mat tr σ φ hφ hcm j hj _ hb
  exact (qpl_inpM σ φ hφ hj hΘ0 (parReg_id hΘ0 hb) (qSt_L_nonneg σ cφ Θ (cMax (cls mat tr) K) j)
    (u := fun θ e c => stG mat tr σ φ j θ e c 0) (fun c => hS c 0) a).continuous

/-- The stage Gram integrands are continuous at the limit parameters. -/
lemma gramCont_of_phiReg {cφ : ℕ → QC} (hφ : PhiReg φ cφ Θ K) (hΘ0 : 0 ≤ Θ)
    (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ) : GramCont mat tr σ φ ψ K K :=
  fun _ hj a b => (cont_inp mat tr σ φ ψ hφ hΘ0 hΘ hj.le a).mul (cont_inp mat tr σ φ ψ hφ hΘ0 hΘ hj.le b)

variable {mat tr σ φ ψ}

/-- Every limit Cholesky entry of the rows a ≤ k of the stage-k Gram matrix (k < K) is bounded by Θ. -/
lemma chol_star_abs_le (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
    (hcont : GramCont mat tr σ φ ψ K K) {k : ℕ} (hk : k < K) :
    ∀ a ≤ k, ∀ b ≤ a, |cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) a b| ≤ Θ := by
  intro a ha b hb
  rcases ha.lt_or_eq with hak | rfl
  · rw [← pg_star_chol' (fun j hj => hcont j (hj.trans_le hk.le)) hak hb]
    exact pg_abs_le hΘ0 (star_abs_le mat tr σ φ ψ hΘ0 hΘ hk.le) 0 a b
  · have h := pg_growP_new (thetaStarG mat tr σ φ ψ K a) (newRowStar mat tr σ φ ψ K a (thetaStarG mat tr σ φ ψ K a))
      0 (Nat.lt_succ_of_le hb)
    have h2 := pg_abs_le hΘ0 (star_abs_le mat tr σ φ ψ hΘ0 hΘ (Nat.succ_le_of_lt hk)) 0 a b
    change |pg (growP (thetaStarG mat tr σ φ ψ K a) _) 0 a b| ≤ Θ at h2
    rw [h] at h2
    exact h2

/-- The limit pivots of earlier uses of k's class (k < K) are at least lam, at stage k. -/
lemma pivot_ge (hcont : GramCont mat tr σ φ ψ K K) {lam : ℝ}
    (hpiv : ∀ u < K, PivotOK lam (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u)
      (usedLater mat K u)) {k : ℕ} (hk : k < K) :
    ∀ u < k, cls mat tr u = cls mat tr k →
      lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) u u := by
  intro u hu hc
  have h := (hpiv u (hu.trans hk)).1 ⟨k, Finset.mem_Ioo.2 ⟨hu, hk⟩, ((cls_eq_iff mat tr).1 hc).1.symm⟩
  rwa [← cholRec_congr (cls mat tr) u (fun c d hc hd => gram_stage_of_cont hc hd k hu.le
    (fun j hj => hcont j (hj.trans_le hk.le))) u] at h

end Limit

end TensorEngine.RatesGen
