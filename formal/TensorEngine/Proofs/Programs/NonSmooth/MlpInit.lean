/- Deep relu MLP at initialisation, forward and backward (round 3, NonSmooth, instance C(1)).

   The program of `MlpDefs.lean` (D hidden n × n layers, relu = `Ops.relu`, relu' = 1[· > 0]) is a
   gradient-independence program: every class is used once, no moments, and the Ż coefficient of each transposed use
   vanishes (E[ξ_t · ℓ_a ξ_a relu'(ℓ_t ξ_t)] = ℓ_a E ξ_a · E[ξ_t relu'(ℓ_t ξ_t)] = 0, a ≠ t), so the limit row map is
   diagonal with the explicit ℓ (`mlpEll`): ℓ_k² = (σw²/2) ℓ_(k-1)², the factor 1/2 being E relu(Z)² / E Z² forward
   and E relu'(Z)² backward. The pivots are ℓ_k > 0, so `NonDegenerateG` holds and every kink relu'(h^l) has no atom
   (h^l = ℓ ξ in the limit): the piecewise master theorem applies with every hypothesis discharged. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.Thm
import TensorEngine.Proofs.Programs.NonSmooth.Diag
import TensorEngine.Proofs.Programs.NonSmooth.MlpDefs
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.ActLower.Gaussian

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-! ### Gaussian integrals of one or two coordinates -/

lemma integral_stdPi_coord {k : ℕ} (j : Fin k) {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ ξ, f (ξ j) ∂(stdPi k) = ∫ x, f x ∂(gaussianReal 0 1) := by
  have h := measurePreserving_eval (fun _ : Fin k => gaussianReal 0 1) j
  conv_rhs => rw [← h.map_eq]
  rw [integral_map (measurable_pi_apply j).aemeasurable hf.aestronglyMeasurable]
  rfl

lemma integral_stdPi_two {k : ℕ} {a b : Fin k} (hab : a ≠ b) (f g : ℝ → ℝ) :
    ∫ ξ, f (ξ a) * g (ξ b) ∂(stdPi k) = (∫ x, f x ∂(gaussianReal 0 1)) * ∫ x, g x ∂(gaussianReal 0 1) := by
  set h : Fin k → ℝ → ℝ := fun i x => if i = a then f x else if i = b then g x else 1 with hh
  have hp : ∀ ξ : Fin k → ℝ, ∏ i, h i (ξ i) = f (ξ a) * g (ξ b) := by
    intro ξ
    rw [Finset.prod_eq_mul a b hab (fun c _ hc => by simp [hh, hc.1, hc.2]) (by simp) (by simp)]
    simp [hh, hab.symm]
  simp_rw [← hp]
  show ∫ ξ, ∏ i, h i (ξ i) ∂(Measure.pi fun _ : Fin k => gaussianReal 0 1) = _
  rw [integral_fintype_prod_eq_prod (𝕜 := ℝ) h (μ := fun _ => gaussianReal 0 1)]
  rw [Finset.prod_eq_mul a b hab (fun c _ hc => by simp [hh, hc.1, hc.2]) (by simp) (by simp)]
  simp [hh, hab.symm]

lemma heav_eq_reluVjp (x : ℝ) : heav x = Ops.reluVjp 1 x := rfl

lemma heav_mul_pos {ℓ : ℝ} (hℓ : 0 < ℓ) (x : ℝ) : heav (ℓ * x) = heav x := by
  unfold heav
  by_cases hx : 0 < x
  · rw [if_pos (mul_pos hℓ hx), if_pos hx]
  · rw [if_neg hx, if_neg]
    intro h
    exact hx (pos_of_mul_pos_right h hℓ.le)

lemma heav_sq (x : ℝ) : heav x ^ 2 = heav x := by
  unfold heav
  split_ifs <;> norm_num

lemma gauss_sq : ∫ x, x ^ 2 ∂(gaussianReal 0 1) = 1 := by
  simpa using ActLower.integral_sq_gauss 1

lemma gauss_relu_sq : ∫ x, Ops.relu x ^ 2 ∂(gaussianReal 0 1) = 1 / 2 := by
  simpa using gaussian_relu_sq 1

lemma gauss_heav_sq : ∫ x, heav x ^ 2 ∂(gaussianReal 0 1) = 1 / 2 := by
  simpa [heav_eq_reluVjp] using ActLower.gauss_reluVjp_sq 1 one_ne_zero

lemma relu_mul_nonneg {ℓ : ℝ} (hℓ : 0 ≤ ℓ) (x : ℝ) : Ops.relu (ℓ * x) = ℓ * Ops.relu x := by
  simp only [Ops.relu_real]
  rcases le_total x 0 with hx | hx
  · rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos hℓ hx), max_eq_right hx, mul_zero]
  · rw [max_eq_left (mul_nonneg hℓ hx), max_eq_left hx]

/-! ### The expressions -/

lemma eval_cstE {d : ℕ} (c : ℝ) (x : Fin d → ℝ) : (cstE c).eval x = c := rfl

lemma eval_rowE {a c : ℕ} (h : c < a) (m u : Fin a → ℝ) : (rowE a c).eval (Fin.append m u) = u ⟨c, h⟩ := by
  simp only [rowE, dif_pos h, PExpr.eval]
  exact Fin.append_right m u ⟨c, h⟩

lemma eval_reluE {d : ℕ} (e : PExpr d) (x : Fin d → ℝ) : (reluE e).eval x = Ops.relu (e.eval x) := by
  simp [reluE, PExpr.eval]

lemma eval_mulStepE {d : ℕ} (e1 e2 : PExpr d) (x : Fin d → ℝ) :
    (mulStepE e1 e2).eval x = e1.eval x * heav (e2.eval x) := by
  simp [mulStepE, PExpr.eval]

lemma wf_cstE {d : ℕ} (c : ℝ) : (cstE (d := d) c).WF :=
  ⟨⟨0, 0, fun u u' => by simp⟩, fun i => i.elim0⟩

lemma wf_rowE (a c : ℕ) : (rowE a c).WF := by
  unfold rowE
  split_ifs
  · trivial
  · exact wf_cstE 0

lemma pl_relu1 : PseudoLipschitz (fun v : Fin 1 → ℝ => Ops.relu (v 0)) 1 0 := by
  intro u u'
  simp only [Ops.relu_real, pow_zero, mul_one, one_mul]
  exact (abs_max_sub_max_le_abs (u 0) (u' 0) 0).trans (by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0)

lemma wf_reluE {d : ℕ} {e : PExpr d} (he : e.WF) : (reluE e).WF :=
  ⟨⟨1, 0, pl_relu1⟩, fun i => by fin_cases i; exact he⟩

lemma wf_mulStepE {d : ℕ} {e1 e2 : PExpr d} (h1 : e1.WF) (h2 : e2.WF) : (mulStepE e1 e2).WF :=
  ⟨pl_mul2, fun i => by fin_cases i; exacts [h1, h2]⟩

lemma mlpPhiE_wf (D : ℕ) : PWF (mlpPhiE D) := by
  intro a
  unfold mlpPhiE
  split_ifs
  · exact wf_cstE 1
  · exact wf_reluE (wf_rowE _ _)
  · exact wf_mulStepE (wf_rowE _ _) (wf_rowE _ _)
  · exact wf_mulStepE (wf_rowE _ _) (wf_rowE _ _)

lemma mlpPsiE_wf : PWF mlpPsiE := fun _ => wf_cstE 0

lemma pwFun_mlpPsiE : pwFun mlpPsiE = psi0 := by
  funext a m u
  rfl

/-! ### Classes -/

variable (D : ℕ) (s0 σw : ℝ)

lemma mat_val (k : ℕ) : (mlpMat D k : ℕ) = if k ≤ D + 1 then k else 2 * D + 3 - k := by
  unfold mlpMat
  split_ifs <;> rfl

lemma cls_val (k : ℕ) : (Programs.cls (mlpMat D) (mlpTr D) k : ℕ)
    = if k ≤ D + 1 then 2 * k else 2 * (2 * D + 3 - k) + 1 := by
  simp only [Programs.cls, mat_val, mlpTr]
  by_cases hk : k ≤ D + 1
  · have h2 : ¬ (D + 2 ≤ k) := by omega
    simp [hk, h2]
  · have h2 : D + 2 ≤ k := by omega
    simp [hk, h2]

lemma oppClass_val (k : ℕ) : (Programs.oppClass (mlpMat D) (mlpTr D) k : ℕ)
    = if k ≤ D + 1 then 2 * k + 1 else 2 * (2 * D + 3 - k) := by
  unfold Programs.oppClass
  by_cases hk : k ≤ D + 1
  · have h2 : ¬ (D + 2 ≤ k) := by omega
    simp [mlpTr, h2, Programs.bClass, mat_val, hk]
  · have h2 : D + 2 ≤ k := by omega
    simp [mlpTr, h2, Programs.fClass, mat_val, hk]

lemma mlp_cls_inj {a b : ℕ} (ha : a < mlpK D) (hb : b < mlpK D)
    (h : Programs.cls (mlpMat D) (mlpTr D) a = Programs.cls (mlpMat D) (mlpTr D) b) : a = b := by
  have h' := congrArg Fin.val h
  rw [cls_val, cls_val] at h'
  unfold mlpK at ha hb
  split_ifs at h' <;> omega

/-- The only earlier use of the opposite class of a transposed use k is the forward use 2D + 3 − k. -/
lemma mlp_opp {k t : ℕ} (htk : t < k) (h : Programs.cls (mlpMat D) (mlpTr D) t = Programs.oppClass (mlpMat D) (mlpTr D) k) :
    D + 2 ≤ k ∧ t = 2 * D + 3 - k := by
  have h' := congrArg Fin.val h
  rw [cls_val, oppClass_val] at h'
  split_ifs at h' <;> omega

/-! ### The limit standard deviations -/

lemma mlpEll_nonneg : ∀ k, 0 ≤ mlpEll D s0 σw k
  | 0 => zero_le_one
  | 1 => abs_nonneg s0
  | k + 2 => by
      simp only [mlpEll]
      split_ifs
      · positivity
      · exact mul_nonneg (by positivity) (mlpEll_nonneg (k + 1))

lemma mlpEll_pos (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) : ∀ k, 0 < mlpEll D s0 σw k
  | 0 => zero_lt_one
  | 1 => abs_pos.mpr hs0
  | k + 2 => by
      simp only [mlpEll]
      have : 0 < |σw| / Real.sqrt 2 := div_pos (abs_pos.mpr hσ) (Real.sqrt_pos.mpr two_pos)
      split_ifs
      · positivity
      · exact mul_pos this (mlpEll_pos hs0 hσ (k + 1))

lemma mlpEll_sq_step (k : ℕ) :
    mlpEll D s0 σw (k + 2) ^ 2 = σw ^ 2 / 2 * (if k + 2 = D + 2 then 1 else mlpEll D s0 σw (k + 1)) ^ 2 := by
  simp only [mlpEll]
  rw [mul_pow, div_pow, sq_abs, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]

/-- Forward kernel: ℓ_(l+1)² = s0² (σw²/2)^l for the hidden layer h^l (l ≤ D). -/
lemma mlpEll_fwd : ∀ l ≤ D, mlpEll D s0 σw (l + 1) ^ 2 = s0 ^ 2 * (σw ^ 2 / 2) ^ l
  | 0, _ => by simp [mlpEll, sq_abs]
  | l + 1, hl => by
      rw [show l + 1 + 1 = l + 2 by ring, mlpEll_sq_step, if_neg (show ¬ (l + 2 = D + 2) by omega),
        mlpEll_fwd l (by omega)]
      ring

/-- Backward kernel: ℓ_(D+2+j)² = (σw²/2)^(j+1) for σw W_(D-j)ᵀ δ^(D-j) (j < D): each layer contributes
    σw² E relu'(Z)² = σw²/2. -/
lemma mlpEll_bwd : ∀ j, mlpEll D s0 σw (D + 2 + j) ^ 2 = (σw ^ 2 / 2) ^ (j + 1)
  | 0 => by
      rw [show D + 2 + 0 = D + 2 by ring, mlpEll_sq_step, if_pos rfl]
      ring
  | j + 1 => by
      rw [show D + 2 + (j + 1) = (D + 1 + j) + 2 by ring, mlpEll_sq_step,
        if_neg (show ¬ (D + 1 + j + 2 = D + 2) by omega),
        show D + 1 + j + 1 = D + 2 + j by ring, mlpEll_bwd j]
      ring

/-! ### The inputs on the diagonal row -/

/-- The nonlinearities on the diagonal row, with zero moments. -/
lemma phi_diag (a : ℕ) (ξ : Fin a → ℝ) :
    pwFun (mlpPhiE D) a 0 (diagRow (mlpEll D s0 σw) ξ)
      = if h1 : a ≤ 1 then 1
        else if h : a ≤ D + 1 then Ops.relu (mlpEll D s0 σw (a - 1) * ξ ⟨a - 1, by omega⟩)
        else if h3 : a = D + 2 then mlpEll D s0 σw 0 * ξ ⟨0, by omega⟩
            * heav (mlpEll D s0 σw (D + 1) * ξ ⟨D + 1, by omega⟩)
        else mlpEll D s0 σw (a - 1) * ξ ⟨a - 1, by omega⟩
            * heav (mlpEll D s0 σw (2 * D + 3 - a) * ξ ⟨2 * D + 3 - a, by omega⟩) := by
  unfold pwFun mlpPhiE
  split_ifs with h1 h2 h3
  · rfl
  · rw [eval_reluE, eval_rowE (by omega)]
    rfl
  · rw [eval_mulStepE, eval_rowE (by omega), eval_rowE (by omega)]
    rfl
  · rw [eval_mulStepE, eval_rowE (by omega), eval_rowE (by omega)]
    rfl

/-- ℓ_c² is the limit mean square of the input of instruction c. -/
lemma mlp_hℓ (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) {c : ℕ} (hc : c < mlpK D) :
    0 ≤ mlpEll D s0 σw c ∧ mlpEll D s0 σw c ^ 2
      = ∫ ξ, (mlpSig s0 σw c * pwFun (mlpPhiE D) c 0 (diagRow (mlpEll D s0 σw) ξ)) ^ 2 ∂(stdPi c) := by
  refine ⟨mlpEll_nonneg D s0 σw c, ?_⟩
  unfold mlpK at hc
  simp_rw [phi_diag]
  have hpos := mlpEll_pos D s0 σw hs0 hσ
  have hnn := mlpEll_nonneg D s0 σw
  rcases Nat.lt_or_ge c 2 with h2 | h2
  · interval_cases c
    · simp [mlpEll, mlpSig]
    · simp [mlpEll, mlpSig, sq_abs]
  · obtain ⟨k, rfl⟩ : ∃ k, c = k + 2 := ⟨c - 2, by omega⟩
    rw [mlpEll_sq_step]
    have hs : mlpSig s0 σw (k + 2) = σw := by simp [mlpSig]
    simp only [hs, dif_neg (show ¬ (k + 2 ≤ 1) by omega)]
    by_cases hf : k + 2 ≤ D + 1
    · -- a hidden layer: σw relu(ℓ ξ)
      simp only [dif_pos hf, if_neg (show k + 2 ≠ D + 2 by omega)]
      have e : ∀ ξ : Fin (k + 2) → ℝ, (σw * Ops.relu (mlpEll D s0 σw (k + 2 - 1) * ξ ⟨k + 2 - 1, by omega⟩)) ^ 2
          = σw ^ 2 * mlpEll D s0 σw (k + 2 - 1) ^ 2 * (fun x => Ops.relu x ^ 2) (ξ ⟨k + 2 - 1, by omega⟩) := by
        intro ξ
        rw [relu_mul_nonneg (hnn _)]
        ring
      simp_rw [e]
      rw [integral_const_mul, integral_stdPi_coord _ (measurable_relu.pow_const 2), gauss_relu_sq,
        show k + 2 - 1 = k + 1 by omega]
      ring
    · simp only [dif_neg hf]
      by_cases hD : k + 2 = D + 2
      · simp only [dif_pos hD]
        have hne : (⟨0, by omega⟩ : Fin (k + 2)) ≠ ⟨D + 1, by omega⟩ := by
          simp [Fin.ext_iff]
        have e : ∀ ξ : Fin (k + 2) → ℝ, (σw * (mlpEll D s0 σw 0 * ξ ⟨0, by omega⟩
              * heav (mlpEll D s0 σw (D + 1) * ξ ⟨D + 1, by omega⟩))) ^ 2
            = σw ^ 2 * ((fun x => x ^ 2) (ξ ⟨0, by omega⟩) * (fun x => heav x ^ 2) (ξ ⟨D + 1, by omega⟩)) := by
          intro ξ
          rw [heav_mul_pos (hpos _)]
          simp only [mlpEll]
          ring
        simp_rw [e]
        have h2 := integral_stdPi_two hne (fun x => x ^ 2) (fun x => heav x ^ 2)
        beta_reduce at h2
        rw [integral_const_mul, h2, gauss_sq, gauss_heav_sq, if_pos hD]
        ring
      · simp only [dif_neg hD]
        have hne : (⟨k + 2 - 1, by omega⟩ : Fin (k + 2)) ≠ ⟨2 * D + 3 - (k + 2), by omega⟩ := by
          simp [Fin.ext_iff]
          omega
        have e : ∀ ξ : Fin (k + 2) → ℝ, (σw * (mlpEll D s0 σw (k + 2 - 1) * ξ ⟨k + 2 - 1, by omega⟩
              * heav (mlpEll D s0 σw (2 * D + 3 - (k + 2)) * ξ ⟨2 * D + 3 - (k + 2), by omega⟩))) ^ 2
            = σw ^ 2 * mlpEll D s0 σw (k + 2 - 1) ^ 2 * ((fun x => x ^ 2) (ξ ⟨k + 2 - 1, by omega⟩)
                * (fun x => heav x ^ 2) (ξ ⟨2 * D + 3 - (k + 2), by omega⟩)) := by
          intro ξ
          rw [heav_mul_pos (hpos _)]
          ring
        simp_rw [e]
        have h2 := integral_stdPi_two hne (fun x => x ^ 2) (fun x => heav x ^ 2)
        beta_reduce at h2
        rw [integral_const_mul, h2, gauss_sq, gauss_heav_sq, show k + 2 - 1 = k + 1 by omega, if_neg hD]
        ring

/-- Gradient independence: the Ż coefficients vanish. -/
lemma mlp_gia (hs0 : s0 ≠ 0) (hσ : σw ≠ 0) {k : ℕ} (hk : k < mlpK D) (t : Fin k)
    (ht : Programs.cls (mlpMat D) (mlpTr D) t = Programs.oppClass (mlpMat D) (mlpTr D) k) :
    ∫ ξ : Fin k → ℝ, ξ t * (mlpSig s0 σw k * pwFun (mlpPhiE D) k 0 (diagRow (mlpEll D s0 σw) ξ)) ∂(stdPi k) = 0 := by
  obtain ⟨hkD, htv⟩ := mlp_opp D t.isLt ht
  unfold mlpK at hk
  simp_rw [phi_diag]
  have hpos := mlpEll_pos D s0 σw hs0 hσ
  simp only [dif_neg (show ¬ (k ≤ 1) by omega), dif_neg (show ¬ (k ≤ D + 1) by omega)]
  by_cases hD : k = D + 2
  · simp only [dif_pos hD]
    have hne : (⟨0, by omega⟩ : Fin k) ≠ t := by simp [Fin.ext_iff]; omega
    have e : ∀ ξ : Fin k → ℝ, ξ t * (mlpSig s0 σw k * (mlpEll D s0 σw 0 * ξ ⟨0, by omega⟩
          * heav (mlpEll D s0 σw (D + 1) * ξ ⟨D + 1, by omega⟩)))
        = mlpSig s0 σw k * mlpEll D s0 σw 0 * ((fun x => x) (ξ ⟨0, by omega⟩)
            * (fun x => x * heav (mlpEll D s0 σw (D + 1) * x)) (ξ t)) := by
      intro ξ
      have : (⟨D + 1, by omega⟩ : Fin k) = t := by ext; simp; omega
      rw [this]
      ring
    simp_rw [e]
    have h2 := integral_stdPi_two hne (fun x => x) (fun x => x * heav (mlpEll D s0 σw (D + 1) * x))
    beta_reduce at h2
    rw [integral_const_mul, h2, integral_id_gaussianReal]
    ring
  · simp only [dif_neg hD]
    have hne : (⟨k - 1, by omega⟩ : Fin k) ≠ t := by simp [Fin.ext_iff]; omega
    have e : ∀ ξ : Fin k → ℝ, ξ t * (mlpSig s0 σw k * (mlpEll D s0 σw (k - 1) * ξ ⟨k - 1, by omega⟩
          * heav (mlpEll D s0 σw (2 * D + 3 - k) * ξ ⟨2 * D + 3 - k, by omega⟩)))
        = mlpSig s0 σw k * mlpEll D s0 σw (k - 1) * ((fun x => x) (ξ ⟨k - 1, by omega⟩)
            * (fun x => x * heav (mlpEll D s0 σw (2 * D + 3 - k) * x)) (ξ t)) := by
      intro ξ
      have : (⟨2 * D + 3 - k, by omega⟩ : Fin k) = t := by ext; simp; omega
      rw [this]
      ring
    simp_rw [e]
    have h2 := integral_stdPi_two hne (fun x => x) (fun x => x * heav (mlpEll D s0 σw (2 * D + 3 - k) * x))
    beta_reduce at h2
    rw [integral_const_mul, h2, integral_id_gaussianReal]
    ring

end TensorEngine.Programs.GenX.NonSmooth
