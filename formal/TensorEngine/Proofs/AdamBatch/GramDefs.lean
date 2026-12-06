/- Tools for the pivots of a batch with a NONSINGULAR input Gram matrix K = (⟨x_a, x_b⟩)_(a,b<B):
   * congruences: hh_t reads the G-vars below the stage and only the transposed events of earlier steps (`hh_congr2`,
     `x1_congr2`), and the transposed events of step t0 read the G-vars below the stage only (`idealZ_eB_congr`);
   * `hh_shift_gen`: moving the G-vars of the B transposed uses of step t0 (the earlier G-vars kept) moves the newest
     entry of Adam's gradient history of every first-layer column j by (1/B) Σ_a δ_a act'(h1_(t0,a)) x_(a,j);
   * `adS_newest_deriv`: the Adam update, as a function of its newest gradient entry, has a positive derivative at 0;
   * `dual_zero`: Σ_a y_a x_a = 0 implies y = 0 when K is nonsingular. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.IdealPL
import TensorEngine.Proofs.Programs.Adam.Pivots

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d}

/-! ### Congruences -/

lemma hh_congr2 (u u' z z' : ℕ → ℝ) :
    ∀ t, (∀ i < sI c.B d t, u i = u' i) → (∀ s b, b < c.B → s < t → z (eB c.B s b) = z' (eB c.B s b)) →
      ∀ j, hh c u z t j = hh c u' z' t j := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz j
  cases t with
  | zero => rw [hh_zero, hh_zero]; exact hu j (by unfold sI; omega)
  | succ t =>
      have hr : ∀ r : Fin (t + 1), ∀ j, hh c u z r j = hh c u' z' r j := fun r =>
        ih r r.isLt (fun i hi => hu i (lt_of_lt_of_le hi (sI_mono (by have := r.isLt; omega))))
          (fun s b hb hs => hz s b hb (by have := r.isLt; omega))
      rw [hh_succ, AdamMlp.uCarry_adam, AdamMlp.uDir_adam,  hh_succ, ih t (Nat.lt_succ_self t) (fun i hi => hu i (lt_of_lt_of_le hi (sI_mono (by omega))))
        (fun s b hb hs => hz s b hb (by omega)) j]
      congr 3
      funext r
      congr 1
      refine sum_congr rfl fun b hb => ?_
      have hbB : b < c.B := mem_range.1 hb
      have hrt := r.isLt
      have : h1of c (hh c u z r) b = h1of c (hh c u' z' r) b := by
        unfold h1of
        exact sum_congr rfl fun j' _ => by rw [hr r j']
      rw [this]
      simp only [d1, AdamMlp.mCarry_adam]
      rw [hu _ (bI_lt_sI (by omega) hbB), hz r b hbB (by omega)]

lemma x1_congr2 (u u' z z' : ℕ → ℝ) (t b : ℕ) (hu : ∀ i < sI c.B d t, u i = u' i)
    (hz : ∀ s b', b' < c.B → s < t → z (eB c.B s b') = z' (eB c.B s b')) : x1 c u z t b = x1 c u' z' t b := by
  unfold x1 h1 h1of
  congr 1
  exact sum_congr rfl fun j _ => by rw [hh_congr2 u u' z z' t hu hz j]

/-- The transposed events of step t' read the G-vars below the stage of step t' only. -/
lemma idealZ_eB_congr {Fs Gs : OuterFns c.B} (u u' m : ℕ → ℝ) :
    ∀ e, e % 3 = 2 → (∀ i < sI c.B d (tOf c.B (e / 3)), u i = u' i) →
      idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro he hu
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  simp only [if_neg (show ¬ (e % 3 = 0) by omega), if_neg (show ¬ (e % 3 = 1) by omega)]
  have hdec := slot_decomp c.B (e / 3)
  have hle := tOf_mul_le c.B (e / 3)
  congr 1
  funext r
  have hrt := r.isLt
  have hr1 := tOf_lt (B := c.B) (p := r) hrt
  have hr3 := slot_decomp c.B (r : ℕ)
  unfold histX
  refine x1_congr2 _ _ _ _ _ _ (fun i hi => hu i (lt_of_lt_of_le hi (sI_mono hr1.le))) (fun s b' hb' hs => ?_)
  have hs' : s < tOf c.B (e / 3) := lt_trans hs hr1
  have hlt := slot_lt (B := c.B) (r := s) (t := tOf c.B (e / 3)) (b := b') hs' hb'
  have hts : tOf c.B (eB c.B s b' / 3) = s := by
    rw [show eB c.B s b' / 3 = s * c.B + b' by unfold eB; omega]
    exact tOf_slot hb'
  refine ih (eB c.B s b') (by unfold eB; omega) (by unfold eB; omega) (fun i hi => hu i ?_)
  rw [hts] at hi
  exact lt_of_lt_of_le hi (sI_mono hs'.le)

/-! ### Moving the transposed G-vars of one step -/

lemma hh_shift_gen {Fs Gs : OuterFns c.B} (u u' m : ℕ → ℝ) (t0 : ℕ) (hu : ∀ i < bI c.B d t0 0, u i = u' i)
    (j : Fin d) :
    hh c u' (idealZ c Fs Gs u' m) (t0 + 1) j = hh c u (idealZ c Fs Gs u m) t0 j
      - c.η * adS c (fun r : Fin (t0 + 1) => (∑ a ∈ range c.B,
          (if (r : ℕ) = t0 then u' (bI c.B d t0 a) - c.η * idealZ c Fs Gs u m (eB c.B t0 a)
            else d1 c u (idealZ c Fs Gs u m) r a)
          * c.dact (h1of c (hh c u (idealZ c Fs Gs u m) r) a) * c.xs a j) / c.B) := by
  have hsI : ∀ i < sI c.B d t0, u i = u' i := fun i hi => hu i (lt_of_lt_of_le hi (by unfold sI bI; omega))
  have hz : ∀ e < 3 * (t0 * c.B), idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun i hi => hsI i (by unfold sI; omega)) (fun _ _ => rfl)
  have hz0 : ∀ a < c.B, idealZ c Fs Gs u m (eB c.B t0 a) = idealZ c Fs Gs u' m (eB c.B t0 a) := by
    intro a ha
    refine idealZ_eB_congr u u' m _ (by unfold eB; omega) (fun i hi => hsI i ?_)
    have : tOf c.B (eB c.B t0 a / 3) = t0 := by
      rw [show eB c.B t0 a / 3 = t0 * c.B + a by unfold eB; omega]
      exact tOf_slot ha
    rwa [this] at hi
  have hhr : ∀ r ≤ t0, ∀ j', hh c u (idealZ c Fs Gs u m) r j' = hh c u' (idealZ c Fs Gs u' m) r j' := by
    intro r hr j'
    refine hh_congr u u' _ _ r (fun i hi => hsI i (lt_of_lt_of_le hi (sI_mono hr))) (fun e he => hz e ?_) j'
    have := slot_mono (B := c.B) hr
    omega
  rw [hh_succ, AdamMlp.uCarry_adam, AdamMlp.uDir_adam,  ← hhr t0 le_rfl j]
  congr 3
  funext r
  have hrt := r.isLt
  congr 1
  refine sum_congr rfl fun a ha => ?_
  have haB := mem_range.1 ha
  have h1 : h1of c (hh c u' (idealZ c Fs Gs u' m) r) a = h1of c (hh c u (idealZ c Fs Gs u m) r) a := by
    unfold h1of
    exact sum_congr rfl fun j' _ => by rw [hhr r (by omega) j']
  rw [h1]
  by_cases hr0 : (r : ℕ) = t0
  · rw [if_pos hr0]
    simp only [d1, AdamMlp.mCarry_adam]
    rw [hr0, ← hz0 a haB]
  · rw [if_neg hr0]
    have hrlt : (r : ℕ) < t0 := by omega
    simp only [d1, AdamMlp.mCarry_adam]
    rw [← hsI _ (bI_lt_sI hrlt haB), ← hz _ (eB_lt hrlt haB)]

/-! ### The derivative of Adam's update in its newest entry -/

lemma deriv_core (M0 W0 a b C1 C2 e : ℝ) (ha : 0 < a) (hb : 0 < b) (hC1 : 0 < C1) (hC2 : 0 < C2) (he : 0 < e)
    (hW0 : 0 ≤ W0) (hM : W0 = 0 → M0 = 0) :
    ∃ lam : ℝ, 0 < lam ∧ HasDerivAt (fun τ : ℝ => ((M0 + a * τ) / C1) / (Real.sqrt ((W0 + b * (τ * τ)) / C2) + e))
      lam 0 := by
  rcases hW0.lt_or_eq with hW | hW
  · have hsq : Real.sqrt (W0 / C2) > 0 := Real.sqrt_pos.2 (div_pos hW hC2)
    have hq : HasDerivAt (fun τ : ℝ => (W0 + b * (τ * τ)) / C2) 0 0 := by
      have h1 := ((hasDerivAt_id (0 : ℝ)).mul (hasDerivAt_id (0 : ℝ))).const_mul b
      have h2 := (h1.const_add W0).div_const C2
      simpa using h2
    have hq0 : (W0 + b * ((0 : ℝ) * 0)) / C2 ≠ 0 := by
      simp only [mul_zero, add_zero]
      exact (div_pos hW hC2).ne'
    have hD := (hq.sqrt hq0).add_const e
    have hN : HasDerivAt (fun τ : ℝ => (M0 + a * τ) / C1) (a / C1) 0 := by
      have := (((hasDerivAt_id (0 : ℝ)).const_mul a).const_add M0).div_const C1
      simpa using this
    have hD0 : Real.sqrt ((W0 + b * ((0 : ℝ) * 0)) / C2) + e ≠ 0 := by
      simp only [mul_zero, add_zero]
      positivity
    have h := hN.div hD hD0
    refine ⟨a / (C1 * (Real.sqrt (W0 / C2) + e)), by positivity, h.congr_deriv ?_⟩
    simp only [mul_zero, add_zero, zero_div, zero_mul, sub_zero]
    field_simp
  · subst hW
    have hM0 := hM rfl
    subst hM0
    have hfun : (fun τ : ℝ => ((0 + a * τ) / C1) / (Real.sqrt ((0 + b * (τ * τ)) / C2) + e))
        = fun τ : ℝ => τ * ((a / C1) / (Real.sqrt (b * (τ * τ) / C2) + e)) := by
      funext τ
      simp only [zero_add]
      field_simp
    refine ⟨(a / C1) / e, by positivity, ?_⟩
    rw [hfun]
    have hcont : ContinuousAt (fun τ : ℝ => (a / C1) / (Real.sqrt (b * (τ * τ) / C2) + e)) 0 := by
      refine ContinuousAt.div continuousAt_const (by fun_prop) ?_
      simp only [mul_zero, zero_div, Real.sqrt_zero, zero_add]
      exact he.ne'
    rw [hasDerivAt_iff_tendsto_slope_zero]
    have := hcont.tendsto
    simp only [mul_zero, zero_div, Real.sqrt_zero, zero_add] at this
    refine (this.mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with τ hτ
    beta_reduce
    simp only [zero_add, smul_eq_mul, zero_mul, sub_zero]
    have : τ ≠ 0 := hτ
    field_simp

/-- Adam's update as a function of its newest gradient entry has a positive derivative at 0. -/
lemma adS_newest_deriv (hc : Reg c) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) {t0 : ℕ} (old : Fin (t0 + 1) → ℝ) :
    ∃ lam : ℝ, 0 < lam ∧
      HasDerivAt (fun g : ℝ => adS c (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then g else old r)) lam 0 := by
  set M0 : ℝ := ∑ r : Fin t0, (1 - c.β₁) * c.β₁ ^ (t0 - (r : ℕ)) * old (Fin.castSucc r) with hM0
  set W0 : ℝ := ∑ r : Fin t0, (1 - c.β₂) * c.β₂ ^ (t0 - (r : ℕ)) * (old (Fin.castSucc r) * old (Fin.castSucc r))
    with hW0
  have hb2 := hc.β₂pos
  have hb2' := hc.β₂lt
  have hC1 : 0 < 1 - c.β₁ ^ (t0 + 1) := by
    have := pow_lt_one₀ hβ0 hβ1 (by omega : t0 + 1 ≠ 0)
    linarith
  have hC2 : 0 < 1 - c.β₂ ^ (t0 + 1) := by
    have := pow_lt_one₀ hb2.le hb2' (by omega : t0 + 1 ≠ 0)
    linarith
  have hlt : ∀ r : Fin t0, ((r : ℕ) = t0) = False := fun r => by
    simp [Nat.ne_of_lt r.isLt]
  have hfun : (fun g : ℝ => adS c (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then g else old r))
      = fun g : ℝ => ((M0 + (1 - c.β₁) * g) / (1 - c.β₁ ^ (t0 + 1))) /
          (Real.sqrt ((W0 + (1 - c.β₂) * (g * g)) / (1 - c.β₂ ^ (t0 + 1))) + c.ε) := by
    funext g
    show Training.adamUpd c.β₁ c.β₂ c.ε (t0 + 1) _ _ = _
    unfold Training.adamUpd
    rw [AdamMlp.piv_ema_split, AdamMlp.piv_ema_split]
    simp only [Fin.val_castSucc, Fin.val_last, if_true, hlt, if_false]
    rfl
  rw [hfun]
  have hWnn : 0 ≤ W0 := Finset.sum_nonneg fun r _ => by
    have := pow_pos hb2 (t0 - (r : ℕ))
    have := mul_self_nonneg (old (Fin.castSucc r))
    have : 0 < 1 - c.β₂ := by linarith
    positivity
  have hMz : W0 = 0 → M0 = 0 := by
    intro hW
    have h0 : ∀ r ∈ (Finset.univ : Finset (Fin t0)),
        (1 - c.β₂) * c.β₂ ^ (t0 - (r : ℕ)) * (old (Fin.castSucc r) * old (Fin.castSucc r)) = 0 := by
      refine (Finset.sum_eq_zero_iff_of_nonneg fun r _ => ?_).1 hW
      have := pow_pos hb2 (t0 - (r : ℕ))
      have := mul_self_nonneg (old (Fin.castSucc r))
      have : 0 < 1 - c.β₂ := by linarith
      positivity
    have hold : ∀ r : Fin t0, old (Fin.castSucc r) = 0 := fun r => by
      have := h0 r (Finset.mem_univ r)
      have hp : (1 - c.β₂) * c.β₂ ^ (t0 - (r : ℕ)) ≠ 0 := by
        have := pow_pos hb2 (t0 - (r : ℕ))
        have : 0 < 1 - c.β₂ := by linarith
        positivity
      rcases mul_eq_zero.1 this with h | h
      · exact absurd h hp
      · exact mul_self_eq_zero.1 h
    rw [hM0]
    exact Finset.sum_eq_zero fun r _ => by rw [hold r, mul_zero]
  exact deriv_core M0 W0 (1 - c.β₁) (1 - c.β₂) (1 - c.β₁ ^ (t0 + 1)) (1 - c.β₂ ^ (t0 + 1)) c.ε
    (by linarith) (by linarith) hC1 hC2 hc.εpos hWnn hMz

/-! ### The dual of a nonsingular Gram matrix -/

lemma dual_zero (hK : (Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0) (y : ℕ → ℝ)
    (h : ∀ k : Fin d, ∑ a ∈ range c.B, y a * c.xs a k = 0) : ∀ a < c.B, y a = 0 := by
  set K : Matrix (Fin c.B) (Fin c.B) ℝ := Matrix.of fun a b => ∑ j, c.xs a j * c.xs b j with hKdef
  have h1 : K.mulVec (fun a : Fin c.B => y a) = 0 := by
    funext a
    simp only [Matrix.mulVec, dotProduct, hKdef, Matrix.of_apply, Pi.zero_apply]
    calc ∑ a' : Fin c.B, (∑ j, c.xs a j * c.xs a' j) * y a'
        = ∑ j, c.xs a j * ∑ a' : Fin c.B, y a' * c.xs a' j := by
          simp only [Finset.mul_sum, Finset.sum_mul]
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun a' _ => by ring
      _ = 0 := by
          refine Finset.sum_eq_zero fun j _ => ?_
          have := h j
          rw [← Fin.sum_univ_eq_sum_range (fun a' => y a' * c.xs a' j) c.B] at this
          rw [this, mul_zero]
  have h2 := Matrix.eq_zero_of_mulVec_eq_zero hK h1
  intro a ha
  exact congrFun h2 ⟨a, ha⟩

end TensorEngine.Programs.AdamBatch
