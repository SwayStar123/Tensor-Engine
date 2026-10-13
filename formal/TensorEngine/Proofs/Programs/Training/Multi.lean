/- T μP SGD steps of the one-hidden-layer network on one training input ξ (Tensor Programs IV), in probability.

   * `traj_rows`: exactly, at every width, after t steps the pre-activations on ξ and on any ξ̄ and the readout
     are the per-row recursion `rs t` applied to the initial row and the realised loss gradients
     χ_0, ..., χ_(t-1) (`chiHat`); hence f_t, χ_t = ℓ'(f_t) and the outputs are row averages (`chiHat_eq`,
     `out_traj_eq`).
   * `chiHat_limit`: χ_t → χ̊_t = `thetaStar t` for every t, by strong induction over t: the LLN with the
     vector of random parameters (χ_0, ..., χ_(t-1)) (`lln_locPoly`) and continuity of ℓ'.
     `thetaStar_eq`: χ̊_t = ℓ'(E[fRow t χ̊]) (the TP4 limit recursion).
   * `out_traj_limit`: the output after t steps on any ξ̄ → E[Z^(v_t) φ(Z^(h̄_t))];
     `feature_traj_limit`: ms(h̄^t − h̄^0) → E[(Z^(h̄_t) − Z^(h̄_0))²].
   * Consistency: χ̊_0 = ℓ'(0) and the t = 1 limit is `outLimit` (`thetaStar_zero`, `out_one_step_limit_eq`).
   Hypotheses: φ and φ' Lipschitz (tanh, sigmoid, gelu, silu; relu excluded from step 2 on, since φ' is then
   evaluated at a parameter-dependent pre-activation), ℓ' continuous. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.LocPoly
import TensorEngine.Proofs.Programs.Training.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

/-! ### The per-row recursion -/

/-- `rs t` only reads θ 0, ..., θ (t-1). -/
lemma rs_congr (φ φ' : ℝ → ℝ) (η : ℝ) (ξ ξ' : Fin d → ℝ) :
    ∀ (t : ℕ) (θ θ' : ℕ → ℝ), (∀ s < t, θ s = θ' s) → ∀ r, rs φ φ' η ξ ξ' t θ r = rs φ φ' η ξ ξ' t θ' r
  | 0 => fun _ _ _ _ => rfl
  | t + 1 => fun θ θ' h r => by
      have ih := rs_congr φ φ' η ξ ξ' t θ θ' (fun s hs => h s (by omega)) r
      simp only [rs, ih, h t (by omega)]

/-- The components on the training input and the readout do not depend on the test input. -/
lemma rs_train (φ φ' : ℝ → ℝ) (η : ℝ) (ξ ξ' : Fin d → ℝ) :
    ∀ (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ),
      (rs φ φ' η ξ ξ' t θ r).1 = (rs φ φ' η ξ ξ t θ r).1 ∧ (rs φ φ' η ξ ξ' t θ r).2.2 = (rs φ φ' η ξ ξ t θ r).2.2
  | 0 => fun _ _ => ⟨rfl, rfl⟩
  | t + 1 => fun θ r => by
      obtain ⟨h1, h3⟩ := rs_train φ φ' η ξ ξ' t θ r
      simp only [rs, h1, h3, and_self]

/-- On the training input itself the two pre-activation components coincide. -/
lemma rs_diag (φ φ' : ℝ → ℝ) (η : ℝ) (ξ : Fin d → ℝ) :
    ∀ (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ), (rs φ φ' η ξ ξ t θ r).2.1 = (rs φ φ' η ξ ξ t θ r).1
  | 0 => fun _ _ => rfl
  | t + 1 => fun θ r => by
      have ih := rs_diag φ φ' η ξ t θ r
      simp only [rs, ih]

lemma thetaStar_eq (φ φ' dloss : ℝ → ℝ) (η : ℝ) (ξ : Fin d → ℝ) (t : ℕ) :
    thetaStar φ φ' dloss η ξ t
      = dloss (∫ r, fRow φ φ' η ξ t (thetaStar φ φ' dloss η ξ) r ∂(stdPi (d + 1))) := by
  conv_lhs => rw [thetaStar]
  congr 2
  funext r
  unfold fRow
  rw [rs_congr φ φ' η ξ ξ t _ (thetaStar φ φ' dloss η ξ) (fun s hs => by simp [hs]) r]

/-! ### Exactly at every width -/

/-- After t steps the network is the per-row recursion at the realised loss gradients. -/
theorem traj_rows {n : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (ξ ξ' : Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) :
    ∀ (t : ℕ) (i : Fin n),
      hid (traj φ φ' dloss η ξ E t).1 ξ i = (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).1 ∧
      hid (traj φ φ' dloss η ξ E t).1 ξ' i = (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).2.1 ∧
      (traj φ φ' dloss η ξ E t).2 i = (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).2.2
  | 0 => fun i => ⟨hid_Ue E ξ i, hid_Ue E ξ' i, rfl⟩
  | t + 1 => fun i => by
      obtain ⟨h1, h2, h3⟩ := traj_rows φ φ' dloss η ξ ξ' E t i
      have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
      set U := (traj φ φ' dloss η ξ E t).1
      set v := (traj φ φ' dloss η ξ E t).2
      have hχ : chiHat φ φ' dloss η ξ E t = chi φ dloss (1 / n) U v ξ := rfl
      have key : ∀ x : Fin d → ℝ, hid (stepU φ φ' dloss (1 / n) (η * n) U v ξ) x i
          = hid U x i - η * chi φ dloss (1 / n) U v ξ * gram ξ x * (v i * φ' (hid U ξ i)) := by
        intro x
        have h := hidAfter_eq φ φ' dloss (1 / n) (η * n) U v ξ x i
        simp only [hidAfter] at h
        rw [h]
        field_simp
      have hv : stepV φ dloss (1 / n) (η * n) U v ξ i = v i - η * chi φ dloss (1 / n) U v ξ * φ (hid U ξ i) := by
        simp only [stepV, gradV]
        field_simp
      simp only [traj]
      refine ⟨?_, ?_, ?_⟩
      · rw [key, h1, h3, ← hχ]
        rfl
      · rw [key, h1, h2, h3, ← hχ]
        rfl
      · rw [hv, h1, h3, ← hχ]
        rfl

/-- The output after t steps on any input ξ̄: (1/n) Σ_i v^t_i φ(h̄^t_i). -/
theorem out_traj_eq {n : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (ξ ξ' : Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ)
    (t : ℕ) :
    out φ (1 / n) (traj φ φ' dloss η ξ E t).1 (traj φ φ' dloss η ξ E t).2 ξ'
      = (∑ i, (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).2.2
          * φ (rs φ φ' η ξ ξ' t (chiHat φ φ' dloss η ξ E) (E i)).2.1) / n := by
  rw [out_eq, ← div_eq_mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨-, h2, h3⟩ := traj_rows φ φ' dloss η ξ ξ' E t i
  rw [h2, h3]

/-- χ_t = ℓ'((1/n) Σ_i fRow t (χ_0, ..., χ_(t-1)) (row i)). -/
theorem chiHat_eq {n : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (ξ : Fin d → ℝ) (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) :
    chiHat φ φ' dloss η ξ E t
      = dloss ((∑ i, fRow φ φ' η ξ t (chiHat φ φ' dloss η ξ E) (E i)) / n) := by
  show dloss (out φ (1 / n) _ _ ξ) = _
  rw [out_traj_eq φ φ' dloss η ξ ξ E t]
  congr 2
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [fRow, rs_diag]

/-! ### The rows are locally Lipschitz in the parameters with polynomial envelopes -/

lemma locPoly_hrow (T : ℕ) (θ0 : ℕ → ℝ) (ξ : Fin d → ℝ) : LocPoly T (fun _ r => hrow ξ r) θ0 :=
  LocPoly.of_row (measurable_hrow ξ) (inA_nonneg ξ) 1 fun r => by
    rw [pow_one]
    exact (abs_hrow_le ξ r).trans (mul_le_mul_of_nonneg_left (le_one_add_norm r) (inA_nonneg ξ))

lemma locPoly_vrow (T : ℕ) (θ0 : ℕ → ℝ) : LocPoly (k := d + 1) T (fun _ r => vrow r) θ0 :=
  LocPoly.of_row measurable_vrow zero_le_one 1 fun r => by
    rw [pow_one, one_mul]
    exact (abs_vrow_le r).trans (le_one_add_norm r)

theorem rs_locPoly {φ φ' : ℝ → ℝ} {Lφ Lφ' : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ' : ∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|) (η : ℝ) (ξ ξ' : Fin d → ℝ) (T : ℕ) (θ0 : ℕ → ℝ) :
    ∀ t ≤ T, LocPoly T (fun θ r => (rs φ φ' η ξ ξ' t θ r).1) θ0 ∧
      LocPoly T (fun θ r => (rs φ φ' η ξ ξ' t θ r).2.1) θ0 ∧
      LocPoly T (fun θ r => (rs φ φ' η ξ ξ' t θ r).2.2) θ0
  | 0, _ => ⟨locPoly_hrow T θ0 ξ, locPoly_hrow T θ0 ξ', locPoly_vrow T θ0⟩
  | t + 1, ht => by
      obtain ⟨h1, h2, h3⟩ := rs_locPoly hφ hφ' η ξ ξ' T θ0 t (by omega)
      have hc : ∀ g : ℝ, LocPoly (k := d + 1) T (fun θ _ => η * θ t * g) θ0 := fun g =>
        ((LocPoly.coord (by omega)).const_mul η).mul (LocPoly.const g)
      have hvd := h3.mul (h1.comp hφ')
      refine ⟨?_, ?_, ?_⟩
      · exact (h1.sub ((hc (gram ξ ξ)).mul hvd)).congr fun θ r => by simp only [rs]
      · exact (h2.sub ((hc (gram ξ ξ')).mul hvd)).congr fun θ r => by simp only [rs]
      · exact (h3.sub (((LocPoly.coord (s := t) (by omega)).const_mul η).mul (h1.comp hφ))).congr fun θ r => by
          simp only [rs]

/-! ### The limit -/

/-- **T μP SGD steps: the loss gradients converge**, χ_t → χ̊_t for every t (strong induction). -/
theorem chiHat_limit {φ φ' dloss : ℝ → ℝ} {Lφ Lφ' : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ' : ∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|) (hℓ : Continuous dloss) (η : ℝ) (ξ : Fin d → ℝ) (t : ℕ) :
    CvP (fun n => Limits.weightLaw n (d + 1)) (fun _ E => chiHat φ φ' dloss η ξ E t)
      (thetaStar φ φ' dloss η ξ t) := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    obtain ⟨h1, -, h3⟩ := rs_locPoly hφ hφ' η ξ ξ t (thetaStar φ φ' dloss η ξ) t le_rfl
    have hF : LocPoly t (fRow φ φ' η ξ t) (thetaStar φ φ' dloss η ξ) := h3.mul (h1.comp hφ)
    have hL := lln_locPoly hF (θ := fun n E => chiHat φ φ' dloss η ξ E) (fun s hs => ih s hs)
    have hc := hL.comp dloss hℓ.continuousAt
    refine CvP.congr_lim (thetaStar_eq φ φ' dloss η ξ t).symm (CvP.congr (fun n E => ?_) hc)
    exact (chiHat_eq φ φ' dloss η ξ E t).symm

/-- **The output after t μP SGD steps** on any input ξ̄ converges to E[Z^(v_t) φ(Z^(h̄_t))], the per-row
    recursion `rs` at the limit loss gradients χ̊ under N(0, I_(d+1)). -/
theorem out_traj_limit {φ φ' dloss : ℝ → ℝ} {Lφ Lφ' : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ' : ∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|) (hℓ : Continuous dloss) (η : ℝ) (ξ ξ' : Fin d → ℝ) (t : ℕ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => out φ (1 / n) (traj φ φ' dloss η ξ E t).1 (traj φ φ' dloss η ξ E t).2 ξ')
      (∫ r, (rs φ φ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) r).2.2
          * φ (rs φ φ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) r).2.1 ∂(stdPi (d + 1))) := by
  obtain ⟨-, h2, h3⟩ := rs_locPoly hφ hφ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) t le_rfl
  have hL := lln_locPoly (h3.mul (h2.comp hφ)) (θ := fun n E => chiHat φ φ' dloss η ξ E)
    (fun s _ => chiHat_limit hφ hφ' hℓ η ξ s)
  exact CvP.congr (fun n E => (out_traj_eq φ φ' dloss η ξ ξ' E t).symm) hL

/-- **The feature change after t μP SGD steps**: ms(h̄^t − h̄^0) → E[(Z^(h̄_t) − Z^(h̄_0))²]. -/
theorem feature_traj_limit {φ φ' dloss : ℝ → ℝ} {Lφ Lφ' : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ' : ∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|) (hℓ : Continuous dloss) (η : ℝ) (ξ ξ' : Fin d → ℝ) (t : ℕ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i => hid (traj φ φ' dloss η ξ E t).1 ξ' i - hid (Ue E) ξ' i))
      (∫ r, ((rs φ φ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) r).2.1 - hrow ξ' r) ^ 2 ∂(stdPi (d + 1))) := by
  obtain ⟨-, h2, -⟩ := rs_locPoly hφ hφ' η ξ ξ' t (thetaStar φ φ' dloss η ξ) t le_rfl
  have hF : LocPoly t (fun θ r => ((rs φ φ' η ξ ξ' t θ r).2.1 - hrow ξ' r) ^ 2) (thetaStar φ φ' dloss η ξ) :=
    ((h2.sub (locPoly_hrow t _ ξ')).mul (h2.sub (locPoly_hrow t _ ξ'))).congr fun θ r => by ring
  have hL := lln_locPoly hF (θ := fun n E => chiHat φ φ' dloss η ξ E)
    (fun s _ => chiHat_limit hφ hφ' hℓ η ξ s)
  refine CvP.congr (fun n E => ?_) hL
  rw [Ops.meanSquare_eq]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨-, h2', -⟩ := traj_rows φ φ' dloss η ξ ξ' E t i
  rw [h2', hid_Ue]

/-! ### Consistency with the one-step theorem -/

theorem thetaStar_zero {φ φ' dloss : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (η : ℝ)
    (ξ : Fin d → ℝ) : thetaStar φ φ' dloss η ξ 0 = dloss 0 := by
  rw [thetaStar_eq]
  congr 1
  obtain ⟨hm, C, hC, q, hb⟩ := (locPoly_vrow (d := d) 0 (fun _ => 0)).mul ((locPoly_hrow 0 (fun _ => 0) ξ).comp hφ)
  have h0 : pd 0 (fun _ => (0 : ℝ)) (fun _ => 0) ≤ 1 := by rw [pd_self]; exact zero_le_one
  have hint : Integrable (fun r : Fin (d + 1) → ℝ => vrow r * φ (hinit ξ (Fin.init r))) (stdPi (d + 1)) :=
    (memLp_of_pow_bound (hm (fun _ => 0)).aestronglyMeasurable hC q
      fun r => (hb _ _ r h0 h0).1).integrable one_le_two
  exact integral_vrow_mul (fun u => φ (hinit ξ u)) hint

/-- The t = 1 limit of the test output is the one-step TP4 limit `outLimit` at χ̊_0 = ℓ'(0). -/
theorem out_one_step_limit_eq {φ φ' dloss : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (η : ℝ)
    (ξ ξ' : Fin d → ℝ) :
    ∫ r, (rs φ φ' η ξ ξ' 1 (thetaStar φ φ' dloss η ξ) r).2.2
        * φ (rs φ φ' η ξ ξ' 1 (thetaStar φ φ' dloss η ξ) r).2.1 ∂(stdPi (d + 1))
      = outLimit φ φ' η (dloss 0) ξ ξ' := by
  unfold outLimit
  congr 1
  funext r
  simp only [rs, stepMap, thetaStar_zero hφ η ξ]

end TensorEngine.Programs.Training
