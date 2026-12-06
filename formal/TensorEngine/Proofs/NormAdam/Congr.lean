/- Causality of the NormAdam programs (`Construction.lean`): every row function at step t reads only earlier
   G-vars and events, every event e reads the columns below e + 2 and the events below e (ideal: the moments below
   e + 3), and instruction k reads the columns below k and the events e with e + 2 < k.

   Reading bounds: h1_t, the gain g_t, act(h1_t), v_t read u below `muI t` and z below 5t; x1_t also z (5t); h2_t,
   f_t read u below `oI t` and z below 5t + 2; δh2_t z below 5t + 3; δx1_t, dA_t read u below `tauI t` and z below
   5t + 4, 5t + 5. -/
import TensorEngine.Proofs.NormAdam.Construction

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

variable (c : Cfg) [AdamMlp.Plan c.adam]

/-! ### Unfolding equations -/

lemma hg_succ (u z : ℕ → ℝ) (t : ℕ) :
    hg c u z (t + 1) = (AdamMlp.uCarry c.adam 1 (h1 c u z t) - c.η * AdamMlp.uDir c.adam t (fun r : Fin (t + 1) => c.dact (h1 c u z r) * dA c u z r),
      AdamMlp.vCarry c.adam 1 (gm c u z t) - c.ηG * AdamMlp.vDir c.adam t (fun r : Fin (t + 1) => gG c u z r)) := by
  rw [hg]
  rfl

lemma h1_zero (u z : ℕ → ℝ) : h1 c u z 0 = u 0 := by unfold h1; rw [hg]
lemma gm_zero (u z : ℕ → ℝ) : gm c u z 0 = c.γ := by unfold gm; rw [hg]

lemma h1_succ (u z : ℕ → ℝ) (t : ℕ) :
    h1 c u z (t + 1) = AdamMlp.uCarry c.adam 1 (h1 c u z t) - c.η * AdamMlp.uDir c.adam t (fun r : Fin (t + 1) => c.dact (h1 c u z r) * dA c u z r) := by
  rw [h1, hg_succ]

lemma gm_succ (u z : ℕ → ℝ) (t : ℕ) :
    gm c u z (t + 1) = AdamMlp.vCarry c.adam 1 (gm c u z t) - c.ηG * AdamMlp.vDir c.adam t (fun r : Fin (t + 1) => gG c u z r) := by
  rw [gm, hg_succ]

/-! ### Row functions -/

section Row

variable {c}

lemma sc_congr (z z' : ℕ → ℝ) (t : ℕ) (hz : ∀ e < 5 * t + 1, z e = z' e) : sc c z t = sc c z' t := by
  unfold sc
  rw [hz _ (by omega)]

lemma dx_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 4, z e = z' e) :
    dx c u z t = dx c u' z' t := by
  unfold dx
  rw [hu _ (by unfold bI tauI; omega), hz _ (by omega)]

lemma hg_congr (u u' z z' : ℕ → ℝ) :
    ∀ t, (∀ i < muI t, u i = u' i) → (∀ e < 5 * t, z e = z' e) → hg c u z t = hg c u' z' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz
  cases t with
  | zero => rw [hg, hg, hu 0 (by unfold muI; omega)]
  | succ t =>
      have hr : ∀ r : Fin (t + 1), hg c u z r = hg c u' z' r := fun r =>
        ih r (by omega) (fun i hi => hu i (by unfold muI at hi ⊢; omega))
          (fun e he => hz e (by have := r.isLt; omega))
      have hdx : ∀ r : Fin (t + 1), dx c u z r = dx c u' z' r := fun r => by
        have := r.isLt
        unfold dx
        rw [hu _ (by unfold bI muI; omega), hz _ (by omega)]
      have hsc : ∀ r : Fin (t + 1), sc c z r = sc c z' r := fun r => by
        have := r.isLt
        exact sc_congr z z' r fun e he => hz e (by omega)
      have hτ : ∀ r : Fin (t + 1), z (5 * r + 4) = z' (5 * r + 4) := fun r => by
        have := r.isLt
        exact hz _ (by omega)
      rw [hg_succ, hg_succ]
      simp only [h1, gm, dA, gG, aa, hr, hdx, hsc, hτ, ih t (by omega) (fun i hi => hu i (by unfold muI at hi ⊢; omega))
        (fun e he => hz e (by omega))]

lemma h1_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    h1 c u z t = h1 c u' z' t := by
  unfold h1
  rw [hg_congr u u' z z' t hu hz]

lemma gm_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    gm c u z t = gm c u' z' t := by
  unfold gm
  rw [hg_congr u u' z z' t hu hz]

lemma aa_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    aa c u z t = aa c u' z' t := by
  unfold aa
  rw [h1_congr u u' z z' t hu hz]

lemma x1_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t + 1, z e = z' e) :
    x1 c u z t = x1 c u' z' t := by
  unfold x1
  rw [gm_congr u u' z z' t hu (fun e he => hz e (by omega)), aa_congr u u' z z' t hu (fun e he => hz e (by omega)),
    sc_congr z z' t hz]

lemma dA_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 5, z e = z' e) :
    dA c u z t = dA c u' z' t := by
  unfold dA
  rw [dx_congr u u' z z' t hu (fun e he => hz e (by omega)), sc_congr z z' t (fun e he => hz e (by omega)),
    aa_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega)),
    gm_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega)),
    hz _ (by omega)]

lemma gG_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 4, z e = z' e) :
    gG c u z t = gG c u' z' t := by
  unfold gG
  rw [dx_congr u u' z z' t hu hz, sc_congr z z' t (fun e he => hz e (by omega)),
    aa_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega))]

lemma h2_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i) (hz : ∀ e < 5 * t + 2, z e = z' e) :
    h2 c u z t = h2 c u' z' t := by
  unfold h2
  rw [hu _ (by unfold fI oI; omega), hz _ (by omega)]

lemma gV_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i) (hz : ∀ e < 5 * t + 3, z e = z' e) :
    gV c u z t = gV c u' z' t := by
  unfold gV
  rw [hz _ (by omega), h2_congr u u' z z' t hu (fun e he => hz e (by omega))]

lemma vv_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    vv c u z t = vv c u' z' t := by
  unfold vv
  rw [hu 1 (by unfold muI; omega)]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  apply congrArg (AdamMlp.vCarry c.adam (t - 1 - s))
  apply congrArg (AdamMlp.vDir c.adam s)
  funext r
  have h1 := s.isLt
  have h2 := r.isLt
  exact gV_congr u u' z z' r (fun i hi => hu i (by unfold oI muI at *; omega)) (fun e he => hz e (by omega))

lemma dd_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i) (hz : ∀ e < 5 * t + 3, z e = z' e) :
    dd c u z t = dd c u' z' t := by
  unfold dd
  rw [hz _ (by omega), vv_congr u u' z z' t (fun i hi => hu i (by unfold oI muI at *; omega))
      (fun e he => hz e (by omega)),
    h2_congr u u' z z' t hu (fun e he => hz e (by omega))]

lemma phiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i) (hz : ∀ e, e + 2 < k → z e = z' e) :
    phiRow c k u z = phiRow c k u' z' := by
  unfold phiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 5 = 1
  · rw [ite_eq_left h1, ite_eq_left h1]
    exact x1_congr u u' z z' _ (fun i hi => hu i (by unfold muI at hi; omega)) (fun e he => hz e (by omega))
  rw [ite_eq_right h1, ite_eq_right h1]
  by_cases h3 : 2 ≤ k ∧ (k - 2) % 5 = 3
  · rw [ite_eq_left h3, ite_eq_left h3]
    exact dd_congr u u' z z' _ (fun i hi => hu i (by unfold oI at hi; omega)) (fun e he => hz e (by omega))
  rw [ite_eq_right h3, ite_eq_right h3]

lemma psiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i) (hz : ∀ e, e + 2 < k → z e = z' e) :
    psiRow c k u z = psiRow c k u' z' := by
  unfold psiRow
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 5 = 0
  · rw [ite_eq_left h0, ite_eq_left h0,
      aa_congr u u' z z' _ (fun i hi => hu i (by unfold muI at hi; omega)) (fun e he => hz e (by omega))]
  rw [ite_eq_right h0, ite_eq_right h0]
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 5 = 2
  · rw [ite_eq_left h2, ite_eq_left h2,
      vv_congr u u' z z' _ (fun i hi => hu i (by unfold muI at hi; omega)) (fun e he => hz e (by omega)),
      h2_congr u u' z z' _ (fun i hi => hu i (by unfold oI at hi; omega)) (fun e he => hz e (by omega))]
  rw [ite_eq_right h2, ite_eq_right h2]
  by_cases h4 : 2 ≤ k ∧ (k - 2) % 5 = 4
  · rw [ite_eq_left h4, ite_eq_left h4,
      gm_congr u u' z z' _ (fun i hi => hu i (by unfold muI at hi; omega)) (fun e he => hz e (by omega)),
      dx_congr u u' z z' _ (fun i hi => hu i (by unfold tauI at hi; omega)) (fun e he => hz e (by omega)),
      aa_congr u u' z z' _ (fun i hi => hu i (by unfold muI at hi; omega)) (fun e he => hz e (by omega))]
  rw [ite_eq_right h4, ite_eq_right h4]

end Row

/-! ### Events -/

section Events

variable {c} {n : ℕ}

lemma qW_congr (A A' Z Z' : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ) (hA : ∀ l, ∀ b < oI s, A l b = A' l b)
    (hZ : ∀ l, ∀ e < 5 * s + 3, Z l e = Z' l e) : qW c A Z i j s = qW c A' Z' i j s := by
  unfold qW
  congr 1
  funext r
  have := r.isLt
  rw [dd_congr _ _ _ _ _ (fun b hb => hA i b (by unfold oI at hb ⊢; omega)) (fun e he => hZ i e (by omega)),
    x1_congr _ _ _ _ _ (fun b hb => hA j b (by unfold muI oI at *; omega)) (fun e he => hZ j e (by omega))]

lemma evExec_congr (A A' Z Z' : Fin n → ℕ → ℝ) (e : ℕ) (hA : ∀ l, ∀ b < e + 2, A l b = A' l b)
    (hZ : ∀ l, ∀ e' < e, Z l e' = Z' l e') : evExec c A Z e = evExec c A' Z' e := by
  funext i
  have := Nat.div_mul_le_self e 5
  have := Nat.mod_add_div e 5
  have hq : ∀ l m : Fin n, ∀ s : Fin (e / 5), qW c A Z l m s = qW c A' Z' l m s := fun l m s => by
    have := s.isLt
    exact qW_congr A A' Z Z' l m s (fun l b hb => hA l b (by unfold oI at hb; omega))
      (fun l e' he => hZ l e' (by omega))
  unfold evExec
  by_cases h0 : e % 5 = 0
  · rw [ite_eq_left h0, ite_eq_left h0]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [aa_congr _ _ _ _ _ (fun b hb => hA j b (by unfold muI at hb; omega)) (fun e' he => hZ j e' (by omega))]
  rw [ite_eq_right h0, ite_eq_right h0]
  by_cases h1 : e % 5 = 1
  · rw [ite_eq_left h1, ite_eq_left h1]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [hq]
    rw [x1_congr _ _ _ _ _ (fun b hb => hA j b (by unfold muI at hb; omega)) (fun e' he => hZ j e' (by omega))]
  rw [ite_eq_right h1, ite_eq_right h1]
  by_cases h2 : e % 5 = 2
  · rw [ite_eq_left h2, ite_eq_left h2]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [vv_congr _ _ _ _ _ (fun b hb => hA l b (by unfold muI at hb; omega)) (fun e' he => hZ l e' (by omega)),
      h2_congr _ _ _ _ _ (fun b hb => hA l b (by unfold oI at hb; omega)) (fun e' he => hZ l e' (by omega))]
  rw [ite_eq_right h2, ite_eq_right h2]
  by_cases h3 : e % 5 = 3
  · rw [ite_eq_left h3, ite_eq_left h3]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    simp only [hq]
    rw [dd_congr _ _ _ _ _ (fun b hb => hA l b (by unfold oI at hb; omega)) (fun e' he => hZ l e' (by omega))]
  rw [ite_eq_right h3, ite_eq_right h3]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [gm_congr _ _ _ _ _ (fun b hb => hA j b (by unfold muI at hb; omega)) (fun e' he => hZ j e' (by omega)),
    dx_congr _ _ _ _ _ (fun b hb => hA j b (by unfold tauI at hb; omega)) (fun e' he => hZ j e' (by omega)),
    aa_congr _ _ _ _ _ (fun b hb => hA j b (by unfold muI at hb; omega)) (fun e' he => hZ j e' (by omega))]

/-- Event e of the executed program reads the columns below e + 2 only. -/
lemma execZ_congr (A A' : Fin n → ℕ → ℝ) :
    ∀ e, (∀ l, ∀ b < e + 2, A l b = A' l b) → execZ c A e = execZ c A' e := by
  intro e hA
  exact GenX.events_congr (ev := (fun A z => evExec c A (fun i b => z b i)))
    (R := fun e => ∀ l b, b < e + 2 → A l b = A' l b)
    (fun h hA l b hb => hA l b (by omega))
    (fun e z z' hA hZ => evExec_congr _ _ _ _ e hA fun l b hb => congrFun (hZ b hb) l) e hA

/-- The executed events in terms of the full event array. -/
lemma execZ_eq (A : Fin n → ℕ → ℝ) (e : ℕ) :
    execZ c A e = evExec c A (fun i e' => execZ c A e' i) e := by
  exact GenX.events_eq (ev := (fun A z => evExec c A (fun i b => z b i))) (p := A) e
    (fun z z' hZ => evExec_congr _ _ _ _ e (fun _ _ _ => rfl) fun l b hb => congrFun (hZ b hb) l)

end Events

section Ideal

variable {c} (Fs Gs : OuterFns)

lemma evIdeal_congr (u u' m m' z z' : ℕ → ℝ) (e : ℕ) (hu : ∀ b < e + 2, u b = u' b)
    (hm : ∀ b < e + 3, m b = m' b) (hz : ∀ e' < e, z e' = z' e') :
    evIdeal c Fs Gs u m z e = evIdeal c Fs Gs u' m' z' e := by
  unfold evIdeal
  have := Nat.div_mul_le_self e 5
  have := Nat.mod_add_div e 5
  by_cases h0 : e % 5 = 0
  · rw [ite_eq_left h0, ite_eq_left h0, hm _ (by unfold muI; omega)]
  rw [ite_eq_right h0, ite_eq_right h0]
  by_cases h1 : e % 5 = 1
  · rw [ite_eq_left h1, ite_eq_left h1]
    congr 1
    funext r
    have := r.isLt
    exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) (fun e' he => hz e' (by omega))
  rw [ite_eq_right h1, ite_eq_right h1]
  by_cases h2 : e % 5 = 2
  · rw [ite_eq_left h2, ite_eq_left h2, hm _ (by unfold oI; omega)]
  rw [ite_eq_right h2, ite_eq_right h2]
  by_cases h3 : e % 5 = 3
  · rw [ite_eq_left h3, ite_eq_left h3]
    congr 1
    funext r
    have := r.isLt
    exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold muI at hb; omega)) (fun e' he => hz e' (by omega))
  rw [ite_eq_right h3, ite_eq_right h3, hm _ (by unfold tauI; omega)]

/-- Event e of an ideal row reads the row below e + 2 and the moments below e + 3 only. -/
lemma idealZ_congr (u u' m m' : ℕ → ℝ) :
    ∀ e, (∀ b < e + 2, u b = u' b) → (∀ b < e + 3, m b = m' b) →
      idealZ c Fs Gs u m e = idealZ c Fs Gs u' m' e := by
  intro j hu hm
  exact GenX.events_congr (ev := (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Fs Gs p.1 p.2)) (p := (u, m)) (q := (u', m'))
    (R := fun j => (∀ b < j + 2, u b = u' b) ∧ (∀ b, b < j + 3 → m b = m' b))
    (fun h ⟨hu, hm⟩ => ⟨fun b hb => hu b (by omega), fun b hb => hm b (by omega)⟩)
    (fun j z z' ⟨hu, hm⟩ hZ => evIdeal_congr Fs Gs _ _ _ _ _ _ j hu hm hZ) j ⟨hu, hm⟩

lemma idealZ_eq (u m : ℕ → ℝ) (e : ℕ) :
    idealZ c Fs Gs u m e = evIdeal c Fs Gs u m (idealZ c Fs Gs u m) e := by
  exact GenX.events_eq (ev := (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Fs Gs p.1 p.2)) (p := (u, m)) e
    (fun z z' hZ => evIdeal_congr Fs Gs _ _ _ _ _ _ e (fun _ _ => rfl) (fun _ _ => rfl) hZ)

end Ideal

end TensorEngine.Programs.NormAdamExec
