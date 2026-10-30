/- The one-row recursion of the first-layer pre-activation of the relu batch Adam program under DISJOINT input
   supports, and the weighted Adam map it is driven by.

   With act' = relu' = heav and x_b j · x_b' j = 0 for b ≠ b', every first-layer coordinate j of the support of x_b is
   fed by sample b only: its gradient entry is x_(b,j) γ_r with the common scalar γ_r = d1_(r,b) heav(h1_(r,b))/B.
   Adam acts per coordinate, so h1_(s+1,b) = h1_(s,b) − η adSw_(x_b)(γ_≤s) (`h1_rec_disj`) with the weighted map
   `AdamMlp.adSw`: a ONE-ROW recursion in the sample's own data. Consequences: h1_(t,b) reads only the columns
   of the first layer, the G-vars bI(r,b) and the events eB(r,b), r < t (`h1_congr_disj`); the weighted update of a
   history separates its newest entry from the negative (`adSw_newest_ne`); it is bounded and continuous
   (`adSw_abs_le`, `continuous_adSw`).

   The disjointness hypothesis is a PROOF DEVICE of unknown necessity; with nonzero inputs it forces B ≤ d. -/
import TensorEngine.Proofs.AdamBatch.Congr
import TensorEngine.Proofs.Programs.Adam.Pivots
import TensorEngine.Proofs.Programs.Adam.Traj

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth AdamMlp

variable {d : ℕ}

/-- The inputs of the batch have pairwise disjoint supports. -/
def DisjSupp (c : Cfg d) : Prop := ∀ b < c.B, ∀ b' < c.B, b ≠ b' → ∀ j, c.xs b j * c.xs b' j = 0

variable {c : Cfg d}

/-- **The one-row recursion** (disjoint supports, act' = heav). -/
lemma h1_rec_disj (hdact : c.dact = heav) (hdisj : DisjSupp c) {b : ℕ} (hb : b < c.B) (u z : ℕ → ℝ) (t : ℕ) :
    h1 c u z (t + 1) b = h1 c u z t b - c.η * adSw c.ad (c.xs b)
      (fun r : Fin (t + 1) => gEnt (fun r => h1 c u z r b) (fun r => d1 c u z r b / c.B) r) := by
  unfold h1 h1of
  simp only [hh_succ, mul_sub, sum_sub_distrib]
  rw [show ∑ j, c.xs b j * (c.η * adS c _) = c.η * ∑ j, c.xs b j * adS c _ from by
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring]
  congr 2
  unfold adSw
  refine sum_congr rfl fun j _ => ?_
  by_cases hj : c.xs b j = 0
  · simp [hj]
  · refine congrArg (fun y => c.xs b j * y) ?_
    show AdamMlp.adS c.ad _ = AdamMlp.adS c.ad _
    congr 1
    funext r
    rw [sum_eq_single b]
    · simp only [gEnt, hdact]
      change _ = c.xs b j * (d1 c u z r b / c.B * heav (h1of c (hh c u z r) b))
      ring
    · intro b' hb' hne
      have := hdisj b hb b' (mem_range.1 hb') (Ne.symm hne) j
      rw [(mul_eq_zero.1 this).resolve_left hj, mul_zero]
    · exact fun h => absurd (mem_range.2 hb) h

/-- **h1_(t,b) reads only the first-layer columns and the G-vars / events of the sample's own earlier slots.** -/
lemma h1_congr_disj (hdact : c.dact = heav) (hdisj : DisjSupp c) {b : ℕ} (hb : b < c.B) (u u' z z' : ℕ → ℝ)
    (hu0 : ∀ i < d, u i = u' i) :
    ∀ t, (∀ r < t, u (bI c.B d r b) = u' (bI c.B d r b)) → (∀ r < t, z (eB c.B r b) = z' (eB c.B r b)) →
      h1 c u z t b = h1 c u' z' t b := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz
  cases t with
  | zero =>
      unfold h1 h1of
      exact sum_congr rfl fun j _ => by rw [hh_zero, hh_zero, hu0 j j.isLt]
  | succ t =>
      have e : (fun r : Fin (t + 1) => gEnt (fun r => h1 c u z r b) (fun r => d1 c u z r b / c.B) r)
          = fun r : Fin (t + 1) => gEnt (fun r => h1 c u' z' r b) (fun r => d1 c u' z' r b / c.B) r := by
        funext r
        have hr := r.isLt
        simp only [gEnt]
        rw [d1_congr u u' z z' r b (hu r (by omega)) (hz r (by omega)),
          ih r (by omega) (fun r' hr' => hu r' (by omega)) (fun r' hr' => hz r' (by omega))]
      rw [h1_rec_disj hdact hdisj hb, h1_rec_disj hdact hdisj hb, e,
        ih t (Nat.lt_succ_self t) (fun r hr => hu r (by omega)) (fun r hr => hz r (by omega))]

/-! ### The weighted Adam map -/

section Adw

variable {c : AdamMlp.Cfg} {m : ℕ} (w : Fin m → ℝ)

lemma adSw_abs_le {t : ℕ} {Bd : ℝ} (hB : ∀ g : Fin t → ℝ, |AdamMlp.adS c g| ≤ Bd) (g : Fin t → ℝ) :
    |adSw c w g| ≤ (∑ j, |w j|) * Bd := by
  unfold adSw
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [sum_mul]
  refine sum_le_sum fun j _ => ?_
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)

lemma continuous_adSw (hc : RegA c) (t : ℕ) : Continuous fun g : Fin t → ℝ => adSw c w g := by
  obtain ⟨L, hL⟩ := AdamMlp.adS_pl hc t
  unfold adSw
  exact continuous_finsetSum _ fun j _ => continuous_const.mul
    (hL.continuous.comp (continuous_pi fun i => continuous_const.mul (continuous_apply i)))

/-- Adam's update of a history at its newest entry a and at −a differ by 2(1 − β₁) a/((1 − β₁^(t+1)) (√… + ε)). -/
lemma adS_newest_diff (hc : RegA c) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) {t : ℕ} (g : Fin (t + 1) → ℝ) (a : ℝ) :
    AdamMlp.adS c (fun r : Fin (t + 1) => if (r : ℕ) = t then a else g r)
      - AdamMlp.adS c (fun r : Fin (t + 1) => if (r : ℕ) = t then -a else g r)
    = 2 * ((1 - c.β₁) * a) / (1 - c.β₁ ^ (t + 1))
      / (Real.sqrt ((∑ r : Fin t, (1 - c.β₂) * c.β₂ ^ (t - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r))
        + (1 - c.β₂) * (a * a)) / (1 - c.β₂ ^ (t + 1))) + c.ε) := by
  unfold AdamMlp.adS Training.adamUpd
  rw [piv_ema_split, piv_ema_split, piv_ema_split, piv_ema_split]
  have hlt : ∀ r : Fin t, ((r : ℕ) = t) = False := fun r => by simp [Nat.ne_of_lt r.isLt]
  simp only [Fin.val_castSucc, Fin.val_last, hlt, ite_false, ite_true, neg_mul_neg]
  set D := Real.sqrt ((∑ r : Fin t, (1 - c.β₂) * c.β₂ ^ (t - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r))
    + (1 - c.β₂) * (a * a)) / (1 - c.β₂ ^ (t + 1))) + c.ε
  have hD : 0 < D := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos
  have hb : 1 - c.β₁ ^ (t + 1) ≠ 0 := by
    have := pow_lt_one₀ hβ0 hβ1 (by omega : t + 1 ≠ 0)
    linarith
  field_simp
  ring

/-- **The weighted update separates the newest entry from its negative** (some weight nonzero, a ≠ 0). -/
lemma adSw_newest_ne (hc : RegA c) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (hw : ∃ j, w j ≠ 0) {t : ℕ}
    (g : Fin (t + 1) → ℝ) {a : ℝ} (ha : a ≠ 0) :
    adSw c w (fun r : Fin (t + 1) => if (r : ℕ) = t then a else g r)
      ≠ adSw c w (fun r : Fin (t + 1) => if (r : ℕ) = t then -a else g r) := by
  have hb : 0 < 1 - c.β₁ ^ (t + 1) := by
    have := pow_lt_one₀ hβ0 hβ1 (by omega : t + 1 ≠ 0)
    linarith
  set Dj : Fin m → ℝ := fun j => Real.sqrt ((∑ r : Fin t, (1 - c.β₂) * c.β₂ ^ (t - (r : ℕ))
    * ((w j * g (Fin.castSucc r)) * (w j * g (Fin.castSucc r))) + (1 - c.β₂) * ((w j * a) * (w j * a)))
      / (1 - c.β₂ ^ (t + 1))) + c.ε with hDj
  have hDpos : ∀ j, 0 < Dj j := fun j => add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos
  have hterm : ∀ j, w j * (AdamMlp.adS c (fun r : Fin (t + 1) => w j * if (r : ℕ) = t then a else g r)
      - AdamMlp.adS c (fun r : Fin (t + 1) => w j * if (r : ℕ) = t then -a else g r))
      = 2 * (1 - c.β₁) / (1 - c.β₁ ^ (t + 1)) * a * (w j * w j / Dj j) := by
    intro j
    have e1 : (fun r : Fin (t + 1) => w j * if (r : ℕ) = t then a else g r)
        = fun r : Fin (t + 1) => if (r : ℕ) = t then w j * a else (fun i => w j * g i) r := by
      funext r
      split_ifs <;> rfl
    have e2 : (fun r : Fin (t + 1) => w j * if (r : ℕ) = t then -a else g r)
        = fun r : Fin (t + 1) => if (r : ℕ) = t then -(w j * a) else (fun i => w j * g i) r := by
      funext r
      split_ifs
      · ring
      · rfl
    rw [e1, e2, adS_newest_diff hc hβ0 hβ1 (fun i => w j * g i) (w j * a)]
    show w j * (2 * ((1 - c.β₁) * (w j * a)) / (1 - c.β₁ ^ (t + 1)) / Dj j) = _
    have := (hDpos j).ne'
    have := hb.ne'
    field_simp
  have hsum : adSw c w (fun r : Fin (t + 1) => if (r : ℕ) = t then a else g r)
      - adSw c w (fun r : Fin (t + 1) => if (r : ℕ) = t then -a else g r)
      = 2 * (1 - c.β₁) / (1 - c.β₁ ^ (t + 1)) * a * ∑ j, w j * w j / Dj j := by
    unfold adSw
    rw [← sum_sub_distrib, mul_sum]
    exact sum_congr rfl fun j _ => by rw [← mul_sub, hterm j]
  obtain ⟨j0, hj0⟩ := hw
  have hpos : 0 < ∑ j, w j * w j / Dj j :=
    sum_pos' (fun j _ => div_nonneg (mul_self_nonneg _) (hDpos j).le)
      ⟨j0, mem_univ _, div_pos (mul_self_pos.2 hj0) (hDpos j0)⟩
  intro h
  rw [← sub_eq_zero, hsum] at h
  have h1b : 0 < 1 - c.β₁ := by linarith
  exact (mul_ne_zero (mul_ne_zero (div_pos (mul_pos two_pos h1b) hb).ne' ha) hpos.ne') h

end Adw

end TensorEngine.Programs.AdamBatch
