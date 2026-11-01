/- Polynomial physical-state moments of the actual Gaussian training program. -/
import TensorEngine.Proofs.LongTraining.PivotBoundsMlp

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

lemma plx_h1F_of_row {a : ℕ} {act dact : ℝ → ℝ} (ha : Lip act) (hd : Lip dact)
    (η : ℝ) (T : ℕ) (row : (Fin a → ℝ) → ℕ → ℝ) (mom : ℕ → ℝ)
    (hrow : ∀ k, Plx (fun ξ => row ξ k)) :
    ∀ t, Plx (fun ξ => h1F act dact η T (row ξ) mom t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    cases t with
    | zero => simpa only [h1F_zero] using hrow 0
    | succ t =>
      simp only [h1F_succ]
      exact (ih t (Nat.lt_succ_self t)).sub (((plx_const η).mul ((hrow _).sub
        ((plx_const η).mul (plx_sum _ fun r => (plx_const (mom (qIdx T r t))).mul
          ((ih r (Nat.lt_succ_of_lt r.isLt)).comp ha))))).mul
        ((ih t (Nat.lt_succ_self t)).comp hd))

lemma plx_h2F_of_row {a : ℕ} {act dact dl : ℝ → ℝ} (ha : Lip act) (hd : Lip dact)
    (η : ℝ) (T : ℕ) (row : (Fin a → ℝ) → ℕ → ℝ) (mom : ℕ → ℝ)
    (hrow : ∀ k, Plx (fun ξ => row ξ k)) :
    ∀ t, Plx (fun ξ => h2F act dact dl η T (row ξ) mom t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    have he : (fun ξ => h2F act dact dl η T (row ξ) mom t) =
        fun ξ => row ξ (fIdx T t) - η * ∑ r : Fin t, mom (pIdx T r t) *
          (dl (mom (outIdx T r)) * (row ξ 1 - η * ∑ s : Fin r,
            dl (mom (outIdx T s)) * act (h2F act dact dl η T (row ξ) mom s)) *
              dact (h2F act dact dl η T (row ξ) mom r)) := by
      funext ξ
      rw [h2F]
    rw [he]
    exact (hrow _).sub ((plx_const η).mul (plx_sum _ fun r => (plx_const (mom (pIdx T r t))).mul
      (((plx_const (dl (mom (outIdx T r)))).mul ((hrow 1).sub ((plx_const η).mul
        (plx_sum _ fun s => (plx_const (dl (mom (outIdx T s)))).mul
          ((ih s (s.isLt.trans r.isLt)).comp ha))))).mul ((ih r r.isLt).comp hd))))

lemma plx_vF_of_row {a : ℕ} {act dact dl : ℝ → ℝ} (ha : Lip act) (hd : Lip dact)
    (η : ℝ) (T : ℕ) (row : (Fin a → ℝ) → ℕ → ℝ) (mom : ℕ → ℝ)
    (hrow : ∀ k, Plx (fun ξ => row ξ k)) (t : ℕ) :
    Plx (fun ξ => vF act dact dl η T (row ξ) mom t) := by
  unfold vF
  exact (hrow 1).sub ((plx_const η).mul (plx_sum _ fun s =>
    (plx_const (dl (mom (outIdx T s)))).mul
      ((plx_h2F_of_row ha hd η T row mom hrow s).comp ha)))

lemma plx_tanh_row (η : ℝ) (T u k : ℕ) :
    Plx (fun ξ => tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ k) := by
  by_cases hk : k < u
  · obtain ⟨L, p, h⟩ := (locPL_stGM (tMat T) (tTr T) (fun _ => 1)
      (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) u
      (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u) ⟨k, hk⟩ 0).pl_at
    simp only [tRow, eg, dif_pos hk, GenX.zG]
    exact LocPL.of_pl h
  · simpa only [tRow, eg, dif_neg hk] using (plx_const (m := u) (0 : ℝ))

lemma bounded_vF_sub {act dact dl : ℝ → ℝ} (ha : ∀ x, |act x| ≤ 1)
    (hl : ∀ x, |dl x| ≤ 1) (η : ℝ) (T : ℕ) (row mom : ℕ → ℝ) (t : ℕ) :
    |vF act dact dl η T row mom t - row 1| ≤ |η| * t := by
  have hs : |∑ s : Fin t, dl (mom (outIdx T s)) * act (h2F act dact dl η T row mom s)| ≤ t := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc _ ≤ ∑ _s : Fin t, (1 : ℝ) := Finset.sum_le_sum fun s _ => by
          rw [abs_mul]
          exact (mul_le_mul (hl _) (ha _) (abs_nonneg _) (by norm_num)).trans_eq (by norm_num)
      _ = t := by simp
  unfold vF
  rw [sub_sub_cancel_left, abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left hs (abs_nonneg η)

lemma bounded_h1F {act dact : ℝ → ℝ} (ha : ∀ x, |act x| ≤ 1)
    (hd : ∀ x, |dact x| ≤ 1) (η : ℝ) (T : ℕ) (row mom : ℕ → ℝ)
    {M : ℝ} (hM : 0 ≤ M) (hmom : ∀ k, |mom k| ≤ M) (t : ℕ) :
    |h1F act dact η T row mom t| ≤ |row 0| + |η| * (∑ s : Fin t, |row (bIdx T s)|) +
      η ^ 2 * M * (t : ℝ) ^ 2 := by
  induction t with
  | zero => simp [h1F_zero]
  | succ t ih =>
    have hsum : |∑ r : Fin t, mom (qIdx T r t) * act (h1F act dact η T row mom r)| ≤ t * M := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      calc (∑ r : Fin t, |mom (qIdx T r t) * act (h1F act dact η T row mom r)|)
          ≤ ∑ _r : Fin t, M := by
            apply Finset.sum_le_sum
            intro r _
            rw [abs_mul]
            exact (mul_le_mul (hmom _) (ha _) (abs_nonneg _) hM).trans_eq (mul_one _)
        _ = t * M := by simp
    have hsub : |row (bIdx T t) - η * ∑ r : Fin t,
        mom (qIdx T r t) * act (h1F act dact η T row mom r)| ≤
        |row (bIdx T t)| + |η| * (t * M) := by
      refine (abs_sub _ _).trans ?_
      rw [abs_mul]
      exact add_le_add_right (mul_le_mul_of_nonneg_left hsum (abs_nonneg η)) _
    rw [h1F_succ]
    have htri := abs_sub (h1F act dact η T row mom t)
      (η * (row (bIdx T t) - η * ∑ r : Fin t,
        mom (qIdx T r t) * act (h1F act dact η T row mom r)) * dact (h1F act dact η T row mom t))
    rw [abs_mul, abs_mul] at htri
    have hmul := mul_le_of_le_one_right
      (mul_nonneg (abs_nonneg η) (abs_nonneg (row (bIdx T t) - η * ∑ r : Fin t,
        mom (qIdx T r t) * act (h1F act dact η T row mom r)))) (hd (h1F act dact η T row mom t))
    have hsum' : (∑ s : Fin (t + 1), |row (bIdx T s)|) =
        (∑ s : Fin t, |row (bIdx T s)|) + |row (bIdx T t)| := by
      rw [Fin.sum_univ_castSucc]
      rfl
    rw [hsum', Nat.cast_add, Nat.cast_one]
    have hsub' := mul_le_mul_of_nonneg_left hsub (abs_nonneg η)
    have hsub'' : |η| * |row (bIdx T t) - η * ∑ r : Fin t,
        mom (qIdx T r t) * act (h1F act dact η T row mom r)| ≤
        |η| * |row (bIdx T t)| + η ^ 2 * (t * M) := by
      refine hsub'.trans_eq ?_
      rw [mul_add, ← mul_assoc, ← sq, sq_abs]
    have hbound := htri.trans (add_le_add ih (hmul.trans hsub''))
    nlinarith only [hbound, mul_nonneg (sq_nonneg η) hM,
      mul_nonneg (mul_nonneg (sq_nonneg η) hM) (Nat.cast_nonneg (α := ℝ) t)]

lemma bounded_h2F {act dact dl : ℝ → ℝ} (ha : ∀ x, |act x| ≤ 1)
    (hd : ∀ x, |dact x| ≤ 1) (hl : ∀ x, |dl x| ≤ 1)
    (η : ℝ) (T : ℕ) (row mom : ℕ → ℝ) {M : ℝ} (hM : 0 ≤ M)
    (hmom : ∀ k, |mom k| ≤ M) (t : ℕ) :
    |h2F act dact dl η T row mom t| ≤
      |row (fIdx T t)| + |η| * M * t * (|row 1| + |η| * t) := by
  rw [h2F_eq]
  have hs : |∑ r : Fin t, mom (pIdx T r t) * d2F act dact dl η T row mom r| ≤
      (t : ℝ) * (M * (|row 1| + |η| * t)) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc (∑ r : Fin t, |mom (pIdx T r t) * d2F act dact dl η T row mom r|)
        ≤ ∑ _r : Fin t, M * (|row 1| + |η| * t) := by
          apply Finset.sum_le_sum
          intro r _
          rw [abs_mul]
          have hr : (r : ℝ) ≤ t := by exact_mod_cast r.isLt.le
          exact mul_le_mul (hmom _)
            ((bounded_d2F ha hd hl η T row mom r).trans (by gcongr)) (abs_nonneg _) hM
      _ = (t : ℝ) * (M * (|row 1| + |η| * t)) := by simp
  have h := abs_sub (row (fIdx T t))
    (η * ∑ r : Fin t, mom (pIdx T r t) * d2F act dact dl η T row mom r)
  rw [abs_mul] at h
  exact h.trans ((add_le_add_right (mul_le_mul_of_nonneg_left hs (abs_nonneg η)) _).trans_eq (by ring))

lemma tanh_row_square_integrable (η : ℝ) (T u k : ℕ) :
    Integrable (fun ξ => tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ k ^ 2) (stdPi u) := by
  by_cases hk : k < u
  · have h := (locPL_stGM (tMat T) (tTr T) (fun _ => 1)
      (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) u
      (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u) ⟨k, hk⟩ 0).pl_at
    obtain ⟨L, p, h⟩ := h
    simpa only [tRow, eg, dif_pos hk, GenX.zG, sq] using integrable_sq_of_pl h
  · simp only [tRow, eg, dif_neg hk, zero_pow (by norm_num : 2 ≠ 0)]
    exact integrable_zero _ _ _

def mlpRawMomentBound (η : ℝ) (T : ℕ) : ℝ :=
  (2 * (tK T : ℝ) + 1) ^ 2 * mlpMomentEnvelope η T

def mlpH1MomentBound (η : ℝ) (T t : ℕ) : ℝ :=
  3 * (mlpRawMomentBound η T + η ^ 2 * (t : ℝ) ^ 2 * mlpRawMomentBound η T +
    η ^ 4 * mlpMomentEnvelope η T ^ 2 * (t : ℝ) ^ 4)

def mlpH2MomentBound (η : ℝ) (T t : ℕ) : ℝ :=
  2 * mlpRawMomentBound η T + 4 * η ^ 2 * mlpMomentEnvelope η T ^ 2 * (t : ℝ) ^ 2 *
    (mlpRawMomentBound η T + η ^ 2 * (t : ℝ) ^ 2)

lemma mlpRawMomentBound_nonneg (η : ℝ) (T : ℕ) : 0 ≤ mlpRawMomentBound η T := by
  unfold mlpRawMomentBound mlpMomentEnvelope
  positivity

lemma mlpH1MomentBound_nonneg (η : ℝ) (T t : ℕ) : 0 ≤ mlpH1MomentBound η T t := by
  unfold mlpH1MomentBound
  have h := mlpRawMomentBound_nonneg η T
  positivity

lemma mlpH2MomentBound_nonneg (η : ℝ) (T t : ℕ) : 0 ≤ mlpH2MomentBound η T t := by
  unfold mlpH2MomentBound
  have h := mlpRawMomentBound_nonneg η T
  positivity

lemma mlpH1MomentBound_mono (η : ℝ) (T : ℕ) : Monotone (mlpH1MomentBound η T) := by
  intro s t hst
  have h := mlpRawMomentBound_nonneg η T
  have hst' : (s : ℝ) ≤ t := by exact_mod_cast hst
  unfold mlpH1MomentBound
  gcongr

lemma mlpH2MomentBound_mono (η : ℝ) (T : ℕ) : Monotone (mlpH2MomentBound η T) := by
  intro s t hst
  have h := mlpRawMomentBound_nonneg η T
  have hst' : (s : ℝ) ≤ t := by exact_mod_cast hst
  unfold mlpH2MomentBound
  gcongr

/-- The first hidden preactivation has a polynomial second moment throughout
    training, with no inverse-pivot factor. -/
theorem tanh_h1_second_moment_le (η : ℝ) (T : ℕ) {u : ℕ} (hu : u ≤ tK T) (t : ℕ) :
    (∫ ξ, h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T
      (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ)
      (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u) t ^ 2 ∂stdPi u) ≤
      mlpH1MomentBound η T t := by
  let row := fun ξ k => tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ k
  let mom := tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u
  let M := mlpMomentEnvelope η T
  let G := mlpRawMomentBound η T
  have hM : 0 ≤ M := (mlpMomentEnvelope_one_le η T).trans' (by norm_num)
  have hI (k : ℕ) : Integrable (fun ξ => row ξ k ^ 2) (stdPi u) := tanh_row_square_integrable η T u k
  have hB (k : ℕ) : (∫ ξ, row ξ k ^ 2 ∂stdPi u) ≤ G := by
    simpa only [row, G, mlpRawMomentBound, sq] using tanh_row_second_moment_le η T hu k
  have hS : Integrable (fun ξ => ∑ s : Fin t, row ξ (bIdx T s) ^ 2) (stdPi u) :=
    integrable_finset_sum _ fun s _ => hI _
  have hF : Integrable (fun ξ => 3 * (row ξ 0 ^ 2 + η ^ 2 * (t : ℝ) *
      (∑ s : Fin t, row ξ (bIdx T s) ^ 2) + η ^ 4 * M ^ 2 * (t : ℝ) ^ 4)) (stdPi u) :=
    ((hI 0).add (hS.const_mul _ ) |>.add (integrable_const _)).const_mul 3
  have hpoint (ξ : Fin u → ℝ) :
      h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T (row ξ) mom t ^ 2 ≤
        3 * (row ξ 0 ^ 2 + η ^ 2 * (t : ℝ) *
          (∑ s : Fin t, row ξ (bIdx T s) ^ 2) + η ^ 4 * M ^ 2 * (t : ℝ) ^ 4) := by
    have hh := bounded_h1F (fun x => (Real.abs_tanh_lt_one x).le) abs_dtanh_le_one
      η T (row ξ) mom hM (tanh_moment_abs_le η T hu) t
    have hc := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun _ : Fin t => (1 : ℝ)) (fun s => |row ξ (bIdx T s)|)
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one, sq_abs] at hc
    have habs := sq_le_sq₀ (abs_nonneg _) (by positivity) |>.mpr hh
    have hs0 : 0 ≤ ∑ s : Fin t, |row ξ (bIdx T s)| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have hmul := mul_le_mul_of_nonneg_left hc (sq_nonneg η)
    nlinarith [sq_abs (row ξ 0), sq_abs η,
      sq_abs (h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T (row ξ) mom t),
      sq_nonneg (|row ξ 0| - |η| * ∑ s : Fin t, |row ξ (bIdx T s)|),
      sq_nonneg (|row ξ 0| - η ^ 2 * M * (t : ℝ) ^ 2),
      sq_nonneg (|η| * (∑ s : Fin t, |row ξ (bIdx T s)|) - η ^ 2 * M * (t : ℝ) ^ 2)]
  have h := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => sq_nonneg _)
    hF (Filter.Eventually.of_forall hpoint)
  refine h.trans ?_
  rw [integral_const_mul,
    integral_add (f := fun ξ => row ξ 0 ^ 2 + η ^ 2 * (t : ℝ) * ∑ s : Fin t, row ξ (bIdx T s) ^ 2)
      (g := fun _ => η ^ 4 * M ^ 2 * (t : ℝ) ^ 4) ((hI 0).add (hS.const_mul _)) (integrable_const _),
    integral_add (f := fun ξ => row ξ 0 ^ 2)
      (g := fun ξ => η ^ 2 * (t : ℝ) * ∑ s : Fin t, row ξ (bIdx T s) ^ 2) (hI 0) (hS.const_mul _),
    integral_const_mul, integral_finset_sum _ (fun s _ => hI _)]
  simp only [integral_const, measureReal_def, measure_univ, ENNReal.toReal_one, one_smul]
  have hsum : (∑ s : Fin t, ∫ ξ, row ξ (bIdx T s) ^ 2 ∂stdPi u) ≤ t * G := by
    calc _ ≤ ∑ _s : Fin t, G := Finset.sum_le_sum fun s _ => hB _
      _ = t * G := by simp
  have hsum' := mul_le_mul_of_nonneg_left hsum (mul_nonneg (sq_nonneg η) (Nat.cast_nonneg (α := ℝ) t))
  dsimp [mlpH1MomentBound]
  nlinarith [hB 0]

/-- The second hidden preactivation has a polynomial second moment throughout
    training, with no inverse-pivot factor. -/
theorem tanh_h2_second_moment_le (η : ℝ) (T : ℕ) {u : ℕ} (hu : u ≤ tK T) (t : ℕ) :
    (∫ ξ, h2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T
      (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ)
      (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u) t ^ 2 ∂stdPi u) ≤
      mlpH2MomentBound η T t := by
  let row := fun ξ k => tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ k
  let mom := tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u
  let M := mlpMomentEnvelope η T
  let G := mlpRawMomentBound η T
  have hM : 0 ≤ M := (mlpMomentEnvelope_one_le η T).trans' (by norm_num)
  have hI (k : ℕ) : Integrable (fun ξ => row ξ k ^ 2) (stdPi u) := tanh_row_square_integrable η T u k
  have hB (k : ℕ) : (∫ ξ, row ξ k ^ 2 ∂stdPi u) ≤ G := by
    simpa only [row, G, mlpRawMomentBound, sq] using tanh_row_second_moment_le η T hu k
  have hF : Integrable (fun ξ => 2 * row ξ (fIdx T t) ^ 2 +
      4 * η ^ 2 * M ^ 2 * (t : ℝ) ^ 2 * (row ξ 1 ^ 2 + η ^ 2 * (t : ℝ) ^ 2)) (stdPi u) :=
    ((hI _).const_mul 2).add (((hI 1).add (integrable_const _)).const_mul _)
  have hpoint (ξ : Fin u → ℝ) :
      h2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (row ξ) mom t ^ 2 ≤
        2 * row ξ (fIdx T t) ^ 2 +
          4 * η ^ 2 * M ^ 2 * (t : ℝ) ^ 2 * (row ξ 1 ^ 2 + η ^ 2 * (t : ℝ) ^ 2) := by
    have hh := bounded_h2F (fun x => (Real.abs_tanh_lt_one x).le) abs_dtanh_le_one
      abs_dlogistic_le_one η T (row ξ) mom hM (tanh_moment_abs_le η T hu) t
    have habs := sq_le_sq₀ (abs_nonneg _) (by positivity) |>.mpr hh
    have hx : (|row ξ 1| + |η| * (t : ℝ)) ^ 2 ≤
        2 * (row ξ 1 ^ 2 + η ^ 2 * (t : ℝ) ^ 2) := by
      nlinarith [sq_abs (row ξ 1), sq_abs η, sq_nonneg (|row ξ 1| - |η| * (t : ℝ))]
    have hmul := mul_le_mul_of_nonneg_left hx (sq_nonneg (|η| * M * (t : ℝ)))
    calc _ ≤ (|row ξ (fIdx T t)| + |η| * M * (t : ℝ) * (|row ξ 1| + |η| * (t : ℝ))) ^ 2 := by
          simpa only [sq_abs] using habs
      _ ≤ 2 * |row ξ (fIdx T t)| ^ 2 +
          2 * (|η| * M * (t : ℝ) * (|row ξ 1| + |η| * (t : ℝ))) ^ 2 := by
          nlinarith [sq_nonneg (|row ξ (fIdx T t)| - |η| * M * (t : ℝ) * (|row ξ 1| + |η| * (t : ℝ)))]
      _ = 2 * row ξ (fIdx T t) ^ 2 +
          2 * ((|η| * M * (t : ℝ)) ^ 2 * (|row ξ 1| + |η| * (t : ℝ)) ^ 2) := by
          rw [sq_abs, mul_pow]
      _ ≤ 2 * row ξ (fIdx T t) ^ 2 +
          2 * ((|η| * M * (t : ℝ)) ^ 2 * (2 * (row ξ 1 ^ 2 + η ^ 2 * (t : ℝ) ^ 2))) := by
          gcongr
      _ = _ := by simp only [mul_pow, sq_abs]; ring
  have h := integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => sq_nonneg _)
    hF (Filter.Eventually.of_forall hpoint)
  refine h.trans ?_
  rw [integral_add (f := fun ξ => 2 * row ξ (fIdx T t) ^ 2)
      (g := fun ξ => 4 * η ^ 2 * M ^ 2 * (t : ℝ) ^ 2 * (row ξ 1 ^ 2 + η ^ 2 * (t : ℝ) ^ 2))
      ((hI _).const_mul 2) (((hI 1).add (integrable_const _)).const_mul _),
    integral_const_mul, integral_const_mul,
    integral_add (f := fun ξ => row ξ 1 ^ 2) (g := fun _ => η ^ 2 * (t : ℝ) ^ 2) (hI 1) (integrable_const _)]
  simp only [integral_const, measureReal_def, measure_univ, ENNReal.toReal_one, one_smul]
  dsimp [mlpH2MomentBound]
  exact add_le_add (mul_le_mul_of_nonneg_left (hB _) (by norm_num))
    (mul_le_mul_of_nonneg_left (add_le_add (hB 1) le_rfl) (by positivity))

#print axioms tanh_h1_second_moment_le
#print axioms tanh_h2_second_moment_le

end TensorEngine.LongTraining
