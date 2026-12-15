/- P479 Lemma 2* (C): one hat step maps hat oscillations to hat oscillations. The row-slot oscillation of the kernel
   integral is the sum of the oscillation of the test (weight `w j`) and the shift lemma applied to the shift
   `Ż z - Ż z'` of the new row slot (weight `w k * b j`). -/
import TensorEngine.Proofs.DyckTracking.HatStep

open MeasureTheory Real Filter Finset Matrix

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {H k p d : ℕ} {A V S l s Cc : ℝ} {w b : ℕ → ℝ} {c : Fin H → ℝ} {Ż : Row k → ℝ}
  {D : Finset (Fin (H+1)) → Row (H+1) → Row (k+1) → ℝ}

lemma apart_append {j : ℕ} {z z' : Row k} (h : apart j z z') (a : ℝ) : apart j (append z a) (append z' a) := by
  intro i hi
  cases i using Fin.lastCases with
  | last => simp [append]
  | cast i => simpa [append] using h i hi

lemma apart_last (z : Row k) (a a' : ℝ) : apart k (append z a) (append z a') := by
  intro i hi
  cases i using Fin.lastCases with
  | last => exact absurd (Fin.val_last k) hi
  | cast i => simp [append]

lemma norm_append_pair_le (z : Row k) (a a' : ℝ) : ‖(append z a, append z a')‖ ≤ ‖z‖ + |a| + |a'| := by
  refine max_le ?_ ?_
  · have h : ‖append z a‖ ≤ ‖z‖ + |a| := Limits.norm_snoc_le z a
    linarith [abs_nonneg a']
  · have h : ‖append z a'‖ ≤ ‖z‖ + |a'| := Limits.norm_snoc_le z a'
    linarith [abs_nonneg a]

lemma hn_translate (n : ℕ) (m s y : ℝ) : hn n m s (m + y) = hn n 0 s y := by
  simp [hn, gaussDens]

lemma HOsc.osc_last (hD : HOsc A p w D) (α : Finset (Fin (H+1))) (x : Row H) (m y : ℝ) (z : Row k) (a a' : ℝ) :
    |D α (append x (m + y)) (append z a) - D α (append x (m + y)) (append z a')| ≤
      A * w k * (1 + ‖x‖ + |m| + ‖z‖)^p * (1 + |y| + |a| + |a'|)^p := by
  refine (hD.osc α k (Nat.lt_succ_self k) _ _ _ (apart_last z a a')).trans ?_
  have hbase : 1 + ‖append x (m + y)‖ + ‖(append z a, append z a')‖ ≤
      (1 + ‖x‖ + |m| + ‖z‖) * (1 + |y| + |a| + |a'|) := by
    have h1 := Limits.norm_snoc_le x (m + y)
    have h2 := norm_append_pair_le z a a'
    have h3 := abs_add_le m y
    have : 0 ≤ (‖x‖ + |m| + ‖z‖) * (|y| + |a| + |a'|) := by positivity
    simp only [append] at h1 h2 ⊢
    nlinarith [abs_nonneg m, abs_nonneg y, norm_nonneg x, norm_nonneg z, abs_nonneg a, abs_nonneg a']
  have hp := pow_le_pow_left₀ (by positivity) hbase p
  rw [mul_pow] at hp
  calc A * w k * (1 + ‖append x (m + y)‖ + ‖(append z a, append z a')‖)^p
      ≤ A * w k * ((1 + ‖x‖ + |m| + ‖z‖)^p * (1 + |y| + |a| + |a'|)^p) :=
        mul_le_mul_of_nonneg_left hp (mul_nonneg hD.nonneg (hD.weights k))
    _ = _ := by ring

/-- The shift lemma for the new row slot: the last hat's test, shifted in the row slot by `Δ`. -/
lemma abs_integral_shift_hn_le (hD : HOsc A p w D) (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S)
    (β : Finset (Fin H)) (x : Row H) (z : Row k) (a Δ m : ℝ) (n : ℕ) :
    |∫ y, (D (lift β) (append x y) (append z (y + a + Δ)) - D (lift β) (append x y) (append z (y + a))) *
        hn n m s y| ≤
      ShiftLemma.shiftConst (1 / (4 * S^2)) (p + (n+1)) * (envC n 0 l + envC (n+1) 0 l) *
        (A * w k * (1 + ‖x‖ + |m| + ‖z‖)^p) * |Δ| * (1 + |m + a| + |Δ|)^(p + (n+1)) := by
  have hs : 0 < s := hl.trans_le hls
  have hS : 0 < S := hs.trans_le hsS
  have hb : 0 < 1 / (4 * S^2) := by positivity
  set G : ℝ → ℝ → ℝ := fun y ζ => D (lift β) (append x (m + y)) (append z ζ) with hG
  set G' : ℝ → ℝ → ℝ := fun y ζ => D (insert (Fin.last H) (lift β)) (append x (m + y)) (append z ζ) with hG'
  have hlast : Fin.last H ∉ lift β := by simp [lift, Fin.castSucc_ne_last]
  have hmeas : ∀ α, Measurable fun q : ℝ × ℝ => D α (append x (m + q.1)) (append z q.2) := fun α =>
    (hD.meas α).comp (((measurable_snoc H).comp (measurable_const.prodMk (measurable_const.add measurable_fst))).prodMk
      ((measurable_snoc k).comp (measurable_const.prodMk measurable_snd)))
  have hP : ShiftLemma.PolyDiff G G' (A * w k * (1 + ‖x‖ + |m| + ‖z‖)^p) p := by
    refine ⟨fun y ζ ζ' => hD.osc_last _ x m y z ζ ζ', fun y ζ => ?_, fun y ζ ζ' => hD.osc_last _ x m y z ζ ζ'⟩
    have h := hD.deriv (lift β) (Fin.last H) hlast (append x (m + y)) (append z ζ)
    simp only [append, Fin.update_snoc_last, Fin.snoc_last] at h
    exact h.comp_const_add m y
  have hE : ∀ y, |hn n 0 s y| ≤ (envC n 0 l + envC (n+1) 0 l) * ((1 + |y|)^(n+1) * exp (-(1 / (4 * S^2)) * y^2)) ∧
      |-hn (n+1) 0 s y| ≤ (envC n 0 l + envC (n+1) 0 l) * ((1 + |y|)^(n+1) * exp (-(1 / (4 * S^2)) * y^2)) := by
    intro y
    have hu : 1 ≤ 1 + |y| := by linarith [abs_nonneg y]
    have hX : 0 ≤ exp (-(1 / (4 * S^2)) * y^2) := (exp_pos _).le
    have c0 := envC_nonneg n (B := 0) le_rfl hl
    have c1 := envC_nonneg (n+1) (B := 0) le_rfl hl
    have h0 := abs_hn_le (B := 0) (m := 0) hl (by simp) hls hsS n y
    have h1 := abs_hn_le (B := 0) (m := 0) hl (by simp) hls hsS (n+1) y
    have hp : (1 + |y|)^n ≤ (1 + |y|)^(n+1) := pow_le_pow_right₀ hu (Nat.le_succ n)
    rw [abs_neg]
    constructor
    · refine h0.trans ?_
      have : 0 ≤ (1 + |y|)^(n+1) * exp (-(1 / (4 * S^2)) * y^2) := by positivity
      nlinarith [mul_le_mul_of_nonneg_right hp hX]
    · refine h1.trans ?_
      have : 0 ≤ (1 + |y|)^(n+1) * exp (-(1 / (4 * S^2)) * y^2) := by positivity
      nlinarith
  have hψ : ShiftLemma.GaussWeight (fun y => hn n 0 s y) (fun y => -hn (n+1) 0 s y)
      (envC n 0 l + envC (n+1) 0 l) (1 / (4 * S^2)) (n+1) :=
    ⟨fun y => hasDerivAt_hn_y hs n 0 y, fun y => hE y⟩
  have hshift := ShiftLemma.abs_integral_shift_le (G := G) (G' := G') (ψ := fun y => hn n 0 s y)
    (ψ' := fun y => -hn (n+1) 0 s y) (hmeas _) hP hψ hb (m + a) Δ
  have htr : ∫ y, (D (lift β) (append x y) (append z (y + a + Δ)) - D (lift β) (append x y) (append z (y + a))) *
        hn n m s y =
      ∫ y, (G y (y + (m + a) + Δ) - G y (y + (m + a))) * hn n 0 s y := by
    rw [← integral_add_left_eq_self (μ := volume) _ m]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only [hG, hn_translate]
    have e1 : m + y + a + Δ = y + (m + a) + Δ := by ring
    have e2 : m + y + a = y + (m + a) := by ring
    rw [e1, e2]
  rw [htr]
  exact hshift

end TensorEngine.DyckTracking
