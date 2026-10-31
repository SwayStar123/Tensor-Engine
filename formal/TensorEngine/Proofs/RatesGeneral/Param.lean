/- The empirical parameters converge with explicit tail constants (`thetaHat_cvr`): the proof of
   `Programs.GenX.thetaHatGM_cvp` with every in-probability step replaced by its tail-constant version. This file
   holds the stage-k facts the step uses: the limit parameters of the earlier stages are kept and bounded by Θ, the
   limit Gram matrix is stable in the stage (continuity of the inputs from `QPL`, not `JointPL`), and the
   regularity of the stage-k integrands at the limit. -/
import TensorEngine.Proofs.RatesGeneral.TailRank
import TensorEngine.Proofs.RatesGeneral.RowReg
import TensorEngine.Proofs.RatesGeneral.Gauss
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg usedLater cholRec cholRec_congr initCol stdPi)

lemma QPL.continuous {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {F : Ξ → (Fin m → ℝ) → ℝ} {θ₀ : Ξ} {c : QC}
    (hF : QPL F θ₀ c) : Continuous (F θ₀) :=
  (show Limits.PseudoLipschitz (F θ₀) c.L c.p from fun e e' => by
    simpa using hF.2 θ₀ θ₀ e e' (by simp) (by simp)).continuous

/-- The Gaussian expectation of a `QPL` function is bounded by `iBd`. -/
lemma QPL.abs_integral_le {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {F : Ξ → (Fin m → ℝ) → ℝ} {θ₀ : Ξ}
    {c : QC} (hF : QPL F θ₀ c) : |∫ ξ, F θ₀ ξ ∂(stdPi m)| ≤ iBd m c := by
  have hb : ∀ e, ‖F θ₀ e‖ ≤ c.L * (1 + ‖e‖) ^ c.g := fun e => by
    simpa using hF.1 θ₀ e (by simp)
  have h := norm_integral_le_of_norm_le ((integrable_one_add_norm_pow m c.g).const_mul c.L)
    (Filter.Eventually.of_forall hb)
  rw [integral_const_mul] at h
  rw [Real.norm_eq_abs] at h
  exact h.trans (mul_le_mul_of_nonneg_left (integral_one_add_norm_pow_le m c.g) hF.L_nonneg)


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

variable {mat tr σ φ ψ}

/-- The limit Gram matrix of stage k + 1 restricted to the first k + 1 uses is that of stage k (`gramGM_succ`
    with the continuity of the inputs as hypothesis). -/
lemma gram_succ {k a b : ℕ}
    (hc : ∀ a ≤ k, Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)) (ha : a ≤ k) (hb : b ≤ k) :
    gramG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) a b
      = gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b := by
  unfold gramG
  have hrest : restP (thetaStarG mat tr σ φ ψ K (k + 1)) = thetaStarG mat tr σ φ ψ K k := restP_growP _ _
  have hθ : ∀ a' ≤ k, ∀ c < a', pg (thetaStarG mat tr σ φ ψ K (k + 1)) 4 c c
      = pg (thetaStarG mat tr σ φ ψ K k) 4 c c :=
    fun a' ha' c hc => pg_growP_old _ _ 4 (lt_of_lt_of_le hc ha') (lt_of_lt_of_le hc ha')
  have hfun : ∀ ξ : Fin (k + 1) → ℝ,
      inpM σ φ (thetaStarG mat tr σ φ ψ K (k + 1)) (k + 1) a
        (zG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) ξ)
      * inpM σ φ (thetaStarG mat tr σ φ ψ K (k + 1)) (k + 1) b
          (zG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) ξ)
      = (fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)
          * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k b (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η))
          (Fin.init ξ) := by
    intro ξ
    simp only [inpM_init σ φ _ _ (hθ a ha) ha, inpM_init σ φ _ _ (hθ b hb) hb, init_zGM, hrest]
  simp_rw [hfun]
  have hcp : Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a
        (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)
      * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k b (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η) :=
    (hc a ha).mul (hc b hb)
  rw [← integral_map (TensorEngine.Programs.measurable_init k).aemeasurable hcp.aestronglyMeasurable,
    TensorEngine.Programs.stdPi_map_init]

/-- The limit Gram matrix of stage k restricted to the first j uses is that of stage j. -/
lemma gram_stage (hcont : ∀ j < K, ∀ a ≤ j, Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a
      (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)) {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) {a b : ℕ}
    (ha : a ≤ j) (hb : b ≤ j) :
    gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b = gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) a b := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih => rw [gram_succ (hcont k (by omega)) (ha.trans hjk) (hb.trans hjk), ih (by omega)]

variable (mat tr σ φ ψ) in
/-- The limit Cholesky coefficients of earlier uses are the stage-u coefficients of the Gram matrix. -/
lemma pg_star_chol_stage (hcont : ∀ j < K, ∀ a ≤ j, Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a
      (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)) {u s t : ℕ} (hu : u ≤ K) (hs : s < u) (ht : t ≤ s) :
    pg (thetaStarG mat tr σ φ ψ K u) 0 s t
      = cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s t := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hs) 0 (Nat.lt_succ_self s) (Nat.lt_succ_of_le ht)]
  show pg (growP (thetaStarG mat tr σ φ ψ K s) _) 0 s t = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_of_le ht)]
  show cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s t = _
  exact cholRec_congr (cls mat tr) s (fun c d hc hd => (gram_stage hcont hs.le hu hc hd).symm) t

/-- Every limit Cholesky entry of the rows a ≤ k of the stage-k Gram matrix (k < K) is bounded by Θ. -/
lemma chol_star_abs_le (hΘ0 : 0 ≤ Θ) (hΘ : ∀ s t q, |thetaStarG mat tr σ φ ψ K K s t q| ≤ Θ)
    (hcont : ∀ j < K, ∀ a ≤ j, Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a
      (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)) {k : ℕ} (hk : k < K) :
    ∀ a ≤ k, ∀ b ≤ a, |cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) a b| ≤ Θ := by
  intro a ha b hb
  rcases ha.lt_or_eq with hak | rfl
  · rw [← pg_star_chol_stage mat tr σ φ ψ hcont hk.le hak hb]
    exact pg_abs_le hΘ0 (star_abs_le mat tr σ φ ψ hΘ0 hΘ hk.le) 0 a b
  · have h := pg_growP_new (thetaStarG mat tr σ φ ψ K a) (newRowStar mat tr σ φ ψ K a (thetaStarG mat tr σ φ ψ K a))
      0 (Nat.lt_succ_of_le hb)
    have h2 := pg_abs_le hΘ0 (star_abs_le mat tr σ φ ψ hΘ0 hΘ (Nat.succ_le_of_lt hk)) 0 a b
    change |pg (growP (thetaStarG mat tr σ φ ψ K a) _) 0 a b| ≤ Θ at h2
    rw [h] at h2
    exact h2

/-- The limit pivots of earlier uses of k's class (k < K) are at least lam, at stage k. -/
lemma pivot_ge (hcont : ∀ j < K, ∀ a ≤ j, Continuous fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a
      (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)) {lam : ℝ}
    (hpiv : ∀ u < K, PivotOK lam (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u)
      (usedLater mat K u)) {k : ℕ} (hk : k < K) :
    ∀ u < k, cls mat tr u = cls mat tr k →
      lam ≤ cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) u u := by
  intro u hu hc
  have h := (hpiv u (hu.trans hk)).1 ⟨k, Finset.mem_Ioo.2 ⟨hu, hk⟩, ((cls_eq_iff mat tr).1 hc).1.symm⟩
  rwa [← cholRec_congr (cls mat tr) u (fun c d hc hd => gram_stage hcont hu.le hk.le hc hd) u] at h

end Limit

end TensorEngine.RatesGen
