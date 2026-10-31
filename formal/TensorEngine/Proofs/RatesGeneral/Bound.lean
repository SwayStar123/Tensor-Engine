/- The limit parameters θ*_K are bounded by `thBd` (`netsor_limit_param_bound`): stage by stage, the new row of
   `GenX.thetaStarG` consists of Cholesky entries (|L*_kt| ≤ √Γ*_kk, Bessel for the Gram-Schmidt residual), the
   inverse pivot (≤ 1/lam), the Ż coefficients and the moment (Gaussian integrals bounded by `iBd` through `QPL`). -/
import TensorEngine.Proofs.RatesGeneral.RowReg
import TensorEngine.Proofs.RatesGeneral.Gauss
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.Degenerate.GS

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg stdPi cholRec cholRec_congr cholRec_diag cholRec_lt_ne gramB
  gs_bilin0)
open Limits (PseudoLipschitz)

/-! ### Gaussian integrals of regular integrands -/

section Basic

variable {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {F : Ξ → (Fin m → ℝ) → ℝ} {θ₀ : Ξ} {c : QC}

lemma QPL.pseudoLipschitz (hF : QPL F θ₀ c) : PseudoLipschitz (F θ₀) c.L c.p := fun e e' => by
  simpa using hF.2 θ₀ θ₀ e e' (by simp) (by simp)

/-- A Gaussian integral of an integrand regular at θ₀ is bounded by `iBd`. -/
lemma QPL.abs_integral_le (hF : QPL F θ₀ c) : |∫ ξ, F θ₀ ξ ∂(stdPi m)| ≤ iBd m c := by
  have hb : ∀ ξ, ‖F θ₀ ξ‖ ≤ c.L * (1 + ‖ξ‖) ^ c.g := fun ξ => by
    simpa using hF.1 θ₀ ξ (by simp)
  calc |∫ ξ, F θ₀ ξ ∂(stdPi m)| = ‖∫ ξ, F θ₀ ξ ∂(stdPi m)‖ := (Real.norm_eq_abs _).symm
    _ ≤ ∫ ξ, c.L * (1 + ‖ξ‖) ^ c.g ∂(stdPi m) :=
        norm_integral_le_of_norm_le ((integrable_one_add_norm_pow m c.g).const_mul c.L)
          (Filter.Eventually.of_forall hb)
    _ = c.L * ∫ ξ, (1 + ‖ξ‖) ^ c.g ∂(stdPi m) := integral_const_mul _ _
    _ ≤ iBd m c := mul_le_mul_of_nonneg_left (integral_one_add_norm_pow_le m c.g) hF.L_nonneg

lemma QPL.iBd_nonneg (hF : QPL F θ₀ c) : 0 ≤ iBd m c := mul_nonneg hF.L_nonneg (gm_nonneg m c.g)

/-- A sum over at most cm terms, each bounded by b. -/
lemma abs_sum_ite_le {k : ℕ} (P : Fin k → Prop) [DecidablePred P] (f : Fin k → ℝ) {b : ℝ} (hb : 0 ≤ b)
    (hf : ∀ u, P u → |f u| ≤ b) {cm : ℕ} (hcard : (Finset.univ.filter P).card ≤ cm) :
    |∑ u, if P u then f u else 0| ≤ cm * b :=
  calc |∑ u, if P u then f u else 0| ≤ ∑ u, |if P u then f u else 0| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ u, if P u then b else 0 := Finset.sum_le_sum fun u _ => by
        split_ifs with h
        · exact hf u h
        · simp
    _ = (Finset.univ.filter P).card * b := by
        rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
    _ ≤ cm * b := mul_le_mul_of_nonneg_right (by exact_mod_cast hcard) hb

end Basic

lemma thBd_nonneg (σ : ℕ → ℝ) (cφ cψ : ℝ → ℕ → QC) (lam : ℝ) (cm k : ℕ) : 0 ≤ thBd σ cφ cψ lam cm k := by
  induction k with
  | zero => simp [thBd]
  | succ k ih => exact ih.trans (le_max_left _ _)

/-! ### Stage invariance of the limit Gram matrix and of the earlier parameters

  `MRowCvp.gramGM_stage`, `MPivot.pg_star_chol`, `MPivot.pg_star_inv` under continuity of the stage Gram integrands
  (a consequence of `QPL`) instead of `JointPL`. -/

section Stage

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-- The Gram integrands of the stages j < k are continuous (at the limit parameters of stage j). -/
def GramCont (k : ℕ) : Prop := ∀ j < k, ∀ a b : ℕ,
  Continuous fun η : Fin j → ℝ =>
    inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)
      * inpM σ φ (thetaStarG mat tr σ φ ψ K j) j b (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)

variable {mat tr σ φ ψ K}

lemma gram_succ_of_cont {k a b : ℕ} (ha : a ≤ k) (hb : b ≤ k)
    (hc : Continuous fun η : Fin k → ℝ =>
      inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)
        * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k b (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)) :
    gramG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) a b
      = gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b := by
  unfold gramG
  have hrest : restP (thetaStarG mat tr σ φ ψ K (k + 1)) = thetaStarG mat tr σ φ ψ K k := restP_growP _ _
  have hθ : ∀ a' ≤ k, ∀ c < a',
      pg (thetaStarG mat tr σ φ ψ K (k + 1)) 4 c c = pg (thetaStarG mat tr σ φ ψ K k) 4 c c :=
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
  rw [← integral_map (Programs.measurable_init k).aemeasurable hc.aestronglyMeasurable, Programs.stdPi_map_init]

lemma gram_stage_of_cont {j : ℕ} {a b : ℕ} (ha : a ≤ j) (hb : b ≤ j) :
    ∀ k, j ≤ k → GramCont mat tr σ φ ψ K k →
      gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b
        = gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) a b := by
  intro k hjk
  induction k, hjk using Nat.le_induction with
  | base => exact fun _ => rfl
  | succ k hjk ih =>
    intro hc
    rw [gram_succ_of_cont (ha.trans hjk) (hb.trans hjk) (hc k (Nat.lt_succ_self k) a b),
      ih fun j hj => hc j (hj.trans (Nat.lt_succ_self k))]

variable {u : ℕ} (hGC : GramCont mat tr σ φ ψ K u)
include hGC

lemma pg_star_chol' {s t : ℕ} (hs : s < u) (ht : t ≤ s) :
    pg (thetaStarG mat tr σ φ ψ K u) 0 s t
      = cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s t := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hs) 0 (Nat.lt_succ_self s) (Nat.lt_succ_of_le ht)]
  show pg (growP (thetaStarG mat tr σ φ ψ K s) _) 0 s t = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_of_le ht)]
  show cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s t = _
  exact cholRec_congr (cls mat tr) s
    (fun c d hc hd => (gram_stage_of_cont hc hd u hs.le hGC).symm) t

lemma pg_star_inv' {s : ℕ} (hs : s < u) (hu : u < K) (hm : mat u = mat s) :
    pg (thetaStarG mat tr σ φ ψ K u) 3 s s
      = (cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s)⁻¹ := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hs) 3 (Nat.lt_succ_self s) (Nat.lt_succ_self s)]
  show pg (growP (thetaStarG mat tr σ φ ψ K s) _) 3 s s = _
  rw [pg_growP_new _ _ 3 (Nat.lt_succ_self s)]
  show (if s = s ∧ Programs.usedLater mat K s then
    (cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s)⁻¹ else 0) = _
  have hU : s = s ∧ Programs.usedLater mat K s := ⟨rfl, ⟨u, Finset.mem_Ioo.2 ⟨hs, hu⟩, hm⟩⟩
  rw [ite_eq_left hU]
  congr 1
  exact cholRec_congr (cls mat tr) s (fun c d hc hd => (gram_stage_of_cont hc hd u hs.le hGC).symm) s

end Stage

end TensorEngine.RatesGen
