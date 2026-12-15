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

lemma norm_le_pair_left (z z' : Row k) : ‖z‖ ≤ ‖(z, z')‖ := by
  rw [Prod.norm_def]
  exact le_max_left _ _

lemma norm_le_pair_right (z z' : Row k) : ‖z'‖ ≤ ‖(z, z')‖ := by
  rw [Prod.norm_def]
  exact le_max_right _ _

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
    |∫ y, (D (liftMask β) (append x y) (append z (y + a + Δ)) - D (liftMask β) (append x y) (append z (y + a))) *
        hn n m s y| ≤
      ShiftLemma.shiftConst (1 / (4 * S^2)) (p + (n+1)) * (envC n 0 l + envC (n+1) 0 l) *
        (A * w k * (1 + ‖x‖ + |m| + ‖z‖)^p) * |Δ| * (1 + |m + a| + |Δ|)^(p + (n+1)) := by
  have hs : 0 < s := hl.trans_le hls
  have hS : 0 < S := hs.trans_le hsS
  have hb : 0 < 1 / (4 * S^2) := by positivity
  set G : ℝ → ℝ → ℝ := fun y ζ => D (liftMask β) (append x (m + y)) (append z ζ) with hG
  set G' : ℝ → ℝ → ℝ := fun y ζ => D (insert (Fin.last H) (liftMask β)) (append x (m + y)) (append z ζ) with hG'
  have hlast : Fin.last H ∉ liftMask β := by simp [liftMask, Fin.castSucc_ne_last]
  have hmeas : ∀ α, Measurable fun q : ℝ × ℝ => D α (append x (m + q.1)) (append z q.2) := fun α =>
    (hD.meas α).comp (((measurable_snoc H).comp (measurable_const.prodMk (measurable_const.add measurable_fst))).prodMk
      ((measurable_snoc k).comp (measurable_const.prodMk measurable_snd)))
  have hP : ShiftLemma.PolyDiff G G' (A * w k * (1 + ‖x‖ + |m| + ‖z‖)^p) p := by
    refine ⟨fun y ζ ζ' => hD.osc_last _ x m y z ζ ζ', fun y ζ => ?_, fun y ζ ζ' => hD.osc_last _ x m y z ζ ζ'⟩
    have h := hD.deriv (liftMask β) (Fin.last H) hlast (append x (m + y)) (append z ζ)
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
  have htr : ∫ y, (D (liftMask β) (append x y) (append z (y + a + Δ)) - D (liftMask β) (append x y) (append z (y + a))) *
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


lemma HOsc.integrable_line (hD : HOsc A p w D) (hs : 0 < s) (α : Finset (Fin (H+1))) (x : Row H) (z : Row k)
    (a : ℝ) (n : ℕ) (m : ℝ) :
    Integrable fun y => D α (append x y) (append z (y + a)) * hn n m s y :=
  integrable_mul_hn (hD.measurable_line α x z a) (C := A * 2^p) (R := ‖x‖ + ‖z‖ + |a|) (e := p)
    (fun y => hD.abs_line_le α x z a y) (mul_nonneg hD.nonneg (by positivity)) (by positivity) hs n m

lemma abs_K1_le (hD : HOsc A p w D) (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc)
    (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) {j : ℕ} (hj : j < k) (β : Finset (Fin H)) (n : ℕ) (x : Row H)
    {z z' : Row k} (hz : apart j z z') :
    |∫ y, (D (liftMask β) (append x y) (append z (y + Ż z)) - D (liftMask β) (append x y) (append z' (y + Ż z))) *
        hn n (c ⬝ᵥ x) s y| ≤
      A * growCost p V Cc l S n * w j * (1 + ‖x‖ + ‖(z, z')‖)^(d * p) := by
  have hA := hD.nonneg
  have hwj := hD.weights j
  have hz1 := norm_le_pair_left z z'
  have hE : ∀ y, |D (liftMask β) (append x y) (append z (y + Ż z)) - D (liftMask β) (append x y) (append z' (y + Ż z))| ≤
      A * w j * 2^p * (1 + (‖x‖ + ‖(z, z')‖ + |Ż z|) + |y|)^p := by
    intro y
    refine (hD.osc (liftMask β) j (hj.trans (Nat.lt_succ_self k)) _ _ _ (apart_append hz _)).trans ?_
    have h1 : ‖append x y‖ ≤ ‖x‖ + |y| := Limits.norm_snoc_le x y
    have h2 : ‖(append z (y + Ż z), append z' (y + Ż z))‖ ≤ ‖(z, z')‖ + |y + Ż z| := snoc_pair z z' le_rfl
    have h3 := abs_add_le y (Ż z)
    have hle : 1 + ‖append x y‖ + ‖(append z (y + Ż z), append z' (y + Ż z))‖ ≤
        2 * (1 + (‖x‖ + ‖(z, z')‖ + |Ż z|) + |y|) := by
      linarith [abs_nonneg (Ż z), abs_nonneg y, norm_nonneg x, norm_nonneg (z, z')]
    calc A * w j * (1 + ‖append x y‖ + ‖(append z (y + Ż z), append z' (y + Ż z))‖)^p
        ≤ A * w j * (2 * (1 + (‖x‖ + ‖(z, z')‖ + |Ż z|) + |y|))^p :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hle p) (mul_nonneg hA hwj)
      _ = _ := by
          rw [mul_pow]
          ring
  have hmeas : Measurable fun y => D (liftMask β) (append x y) (append z (y + Ż z)) -
      D (liftMask β) (append x y) (append z' (y + Ż z)) :=
    (hD.measurable_line _ _ _ _).sub (hD.measurable_line _ _ _ _)
  refine (abs_integral_hn_le (c := c) (x := x) (p := p) hŻ hd hc hl hls hsS hz1 (C := A * w j * 2^p)
    (by positivity) hmeas hE n).trans_eq ?_
  unfold growCost
  ring

lemma shift_algebra (A SC Cψ u v V X wk bj : ℝ) (p d n : ℕ) :
    SC * Cψ * (A * wk * (u * X)^p) * (V * bj * X^d) * (v * X^d)^(p + (n+1)) =
      A * (SC * Cψ * (u^p * V * v^(p + (n+1)))) * (wk * bj) * X^(p + d + d * (p + (n+1))) := by
  rw [mul_pow, mul_pow, ← pow_mul]
  ring

lemma abs_K2_le (hD : HOsc A p w D) (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc)
    (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) {j : ℕ} (hj : j < k) (β : Finset (Fin H)) {n : ℕ} (hnH : n ≤ H)
    (x : Row H) {z z' : Row k} (hz : apart j z z') :
    |∫ y, (D (liftMask β) (append x y) (append z' (y + Ż z)) - D (liftMask β) (append x y) (append z' (y + Ż z'))) *
        hn n (c ⬝ᵥ x) s y| ≤
      A * shiftCost p V Cc l S n * (w k * b j) * (1 + ‖x‖ + ‖(z, z')‖)^(stepDeg H p d) := by
  have hs : 0 < s := hl.trans_le hls
  have hA := hD.nonneg
  have hV := hŻ.nonneg
  have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg (c a)).trans hc
  have hwk := hD.weights k
  have hbj := hŻ.weights j
  have hz1 := norm_le_pair_left z z'
  have hz2 := norm_le_pair_right z z'
  generalize hX : 1 + ‖x‖ + ‖(z, z')‖ = X
  have hX1 : 1 ≤ X := by rw [← hX]; linarith [norm_nonneg x, norm_nonneg (z, z')]
  have hXd : X ≤ X^d := by simpa using pow_le_pow_right₀ hX1 hd
  have hxX : ‖x‖ ≤ X := by rw [← hX]; linarith [norm_nonneg (z, z')]
  have hpair : 1 + ‖(z, z')‖ ≤ X := by rw [← hX]; linarith [norm_nonneg x]
  have hm1 : |c ⬝ᵥ x| ≤ Cc * X := (abs_dot_le hc x).trans (mul_le_mul_of_nonneg_left hxX hCc)
  have hzX : ∀ u : Row k, ‖u‖ ≤ ‖(z, z')‖ → |Ż u| ≤ V * X^d := fun u hu =>
    (hŻ.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith [norm_nonneg u]) d) hV)
  have hΔj : |Ż z - Ż z'| ≤ V * b j * X^d :=
    (hŻ.osc j hj z z' hz).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hpair d)
      (mul_nonneg hV hbj))
  have hΔ2 : |Ż z - Ż z'| ≤ 2 * V * X^d := by
    have := abs_sub (Ż z) (Ż z')
    have := hzX z hz1
    have := hzX z' hz2
    linarith
  have hQ : 1 + ‖x‖ + |c ⬝ᵥ x| + ‖z'‖ ≤ (1 + Cc) * X := by
    have : 0 ≤ Cc * ‖(z, z')‖ := by positivity
    rw [← hX] at hm1 ⊢
    nlinarith [norm_nonneg x]
  have hR : 1 + |c ⬝ᵥ x + Ż z'| + |Ż z - Ż z'| ≤ (1 + Cc + 3 * V) * X^d := by
    have h1 := abs_add_le (c ⬝ᵥ x) (Ż z')
    have h2 := hzX z' hz2
    have h1d : 1 ≤ X^d := one_le_pow₀ hX1
    have hCX : Cc * X ≤ Cc * X^d := mul_le_mul_of_nonneg_left hXd hCc
    nlinarith
  have e : ∀ y, y + Ż z = y + Ż z' + (Ż z - Ż z') := fun y => by ring
  simp only [e (_ : ℝ)]
  refine (abs_integral_shift_hn_le hD hl hls hsS β x z' (Ż z') (Ż z - Ż z') (c ⬝ᵥ x) n).trans ?_
  have e1 : (1 + ‖x‖ + |c ⬝ᵥ x| + ‖z'‖)^p ≤ ((1 + Cc) * X)^p := pow_le_pow_left₀ (by positivity) hQ p
  have e2 : (1 + |c ⬝ᵥ x + Ż z'| + |Ż z - Ż z'|)^(p + (n+1)) ≤ ((1 + Cc + 3 * V) * X^d)^(p + (n+1)) :=
    pow_le_pow_left₀ (by positivity) hR _
  have hSC := shiftConst_nonneg (1 / (4 * S^2)) (p + (n+1))
  have hCψ := envC_nonneg n (B := 0) le_rfl hl
  have hCψ' := envC_nonneg (n+1) (B := 0) le_rfl hl
  have hexp : p + d + d * (p + (n+1)) ≤ stepDeg H p d := by
    have h := Nat.mul_le_mul_left d (show p + n + 2 ≤ p + H + 2 by omega)
    unfold stepDeg
    nlinarith [h]
  calc _ ≤ ShiftLemma.shiftConst (1 / (4 * S^2)) (p + (n+1)) * (envC n 0 l + envC (n+1) 0 l) *
        (A * w k * ((1 + Cc) * X)^p) * (V * b j * X^d) * ((1 + Cc + 3 * V) * X^d)^(p + (n+1)) := by
        gcongr
    _ = A * shiftCost p V Cc l S n * (w k * b j) * X^(p + d + d * (p + (n+1))) := by
        unfold shiftCost
        exact shift_algebra ..
    _ ≤ _ := by
        have : 0 ≤ A * shiftCost p V Cc l S n * (w k * b j) := by
          have := shiftCost_nonneg (p := p) (S := S) hV hCc hl n
          positivity
        exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hX1 hexp) this

lemma abs_hatTerm_sub_le (hD : HOsc A p w D) (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc)
    (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) {j : ℕ} (hj : j < k) (β : Finset (Fin H)) {n : ℕ} (hnH : n ≤ H)
    (x : Row H) {z z' : Row k} (hz : apart j z z') :
    |hatTerm s Ż D β n (c ⬝ᵥ x) x z - hatTerm s Ż D β n (c ⬝ᵥ x) x z'| ≤
      A * ((growCost p V Cc l S n + shiftCost p V Cc l S n) * (w j + w k * b j)) *
        (1 + ‖x‖ + ‖(z, z')‖)^(stepDeg H p d) := by
  have hs : 0 < s := hl.trans_le hls
  have hA := hD.nonneg
  have hV := hŻ.nonneg
  have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg (c a)).trans hc
  have hS0 : 0 ≤ S := hs.le.trans hsS
  have hwj := hD.weights j
  have hwk := hD.weights k
  have hbj := hŻ.weights j
  have hg0 := growCost_nonneg (p := p) hV hCc hl hS0 n
  have hsh0 := shiftCost_nonneg (p := p) (S := S) hV hCc hl n
  have hX1 : 1 ≤ 1 + ‖x‖ + ‖(z, z')‖ := by linarith [norm_nonneg x, norm_nonneg (z, z')]
  have hN : d * p ≤ stepDeg H p d := by
    unfold stepDeg
    nlinarith [Nat.zero_le (d * (H + 2)), Nat.zero_le p]
  have hXN := pow_le_pow_right₀ hX1 hN
  have hA1 := hD.integrable_line hs (liftMask β) x z (Ż z) n (c ⬝ᵥ x)
  have hB1 := hD.integrable_line hs (liftMask β) x z' (Ż z') n (c ⬝ᵥ x)
  have hC1 := hD.integrable_line hs (liftMask β) x z' (Ż z) n (c ⬝ᵥ x)
  have hsplit : hatTerm s Ż D β n (c ⬝ᵥ x) x z - hatTerm s Ż D β n (c ⬝ᵥ x) x z' =
      (∫ y, (D (liftMask β) (append x y) (append z (y + Ż z)) - D (liftMask β) (append x y) (append z' (y + Ż z))) *
          hn n (c ⬝ᵥ x) s y) +
        ∫ y, (D (liftMask β) (append x y) (append z' (y + Ż z)) - D (liftMask β) (append x y) (append z' (y + Ż z'))) *
          hn n (c ⬝ᵥ x) s y := by
    simp only [sub_mul]
    rw [integral_sub hA1 hC1, integral_sub hC1 hB1]
    unfold hatTerm
    ring
  rw [hsplit]
  refine (abs_add_le _ _).trans ((add_le_add (abs_K1_le hD hŻ hd hc hl hls hsS hj β n x hz)
    (abs_K2_le hD hŻ hd hc hl hls hsS hj β hnH x hz)).trans ?_)
  set X := 1 + ‖x‖ + ‖(z, z')‖
  have hpos : 0 ≤ A * X^(stepDeg H p d) *
      (growCost p V Cc l S n * (w k * b j) + shiftCost p V Cc l S n * w j) := by positivity
  have h1 : A * growCost p V Cc l S n * w j * X^(d * p) ≤ A * growCost p V Cc l S n * w j * X^(stepDeg H p d) :=
    mul_le_mul_of_nonneg_left hXN (by positivity)
  nlinarith [hpos, h1]

/-- **One hat step.** Integrating the last hat out of a hat oscillation, against its Gaussian kernel with mean `c · x` and
scale `s ∈ [l, S]`, with the new row slot `y + Ż z` for an oscillation `Ż`, is a hat oscillation: the row weights become
`w j + w k * b j`, the amplitude grows by `stepCost`, and the degree becomes `stepDeg`. -/
theorem HOsc.step (hD : HOsc A p w D) (hŻ : Osc V d b Ż) (hd : 1 ≤ d) (hc : ∑ a, |c a| ≤ Cc)
    (hl : 0 < l) (hls : l ≤ s) (hsS : s ≤ S) :
    HOsc (A * stepCost H p V Cc l S) (stepDeg H p d) (fun j => w j + w k * b j) (hatIntegral c s Ż D) where
  nonneg := by
    have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg (c a)).trans hc
    exact mul_nonneg hD.nonneg (stepCost_nonneg hŻ.nonneg hCc hl (hl.le.trans (hls.trans hsS)))
  weights j := add_nonneg (hD.weights j) (mul_nonneg (hD.weights k) (hŻ.weights j))
  meas α := measurable_hatIntegral hD hŻ.meas α
  deriv α i hi x z := hasDerivAt_hatIntegral hD hl hls hsS hi x z
  growth α x z := abs_hatIntegral_le hD hŻ hd hc hl hls hsS α x z
  osc α j hj x z z' hz := by
    have hV := hŻ.nonneg
    have hCc : 0 ≤ Cc := (sum_nonneg fun a _ => abs_nonneg (c a)).trans hc
    have hS0 : 0 ≤ S := (hl.le.trans hls).trans hsS
    have hW : 0 ≤ w j + w k * b j := add_nonneg (hD.weights j) (mul_nonneg (hD.weights k) (hŻ.weights j))
    have hg0 : ∀ n, 0 ≤ growCost p V Cc l S n + shiftCost p V Cc l S n := fun n =>
      add_nonneg (growCost_nonneg hV hCc hl hS0 n) (shiftCost_nonneg hV hCc hl n)
    unfold hatIntegral
    rw [← sum_sub_distrib]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    have hterm : ∀ β ∈ α.powerset,
        |(∏ a ∈ α \ β, c a) * hatTerm s Ż D β (α \ β).card (c ⬝ᵥ x) x z -
          (∏ a ∈ α \ β, c a) * hatTerm s Ż D β (α \ β).card (c ⬝ᵥ x) x z'| ≤
        A * (w j + w k * b j) * (1 + ‖x‖ + ‖(z, z')‖)^(stepDeg H p d) *
          (Cc^(α \ β).card * (growCost p V Cc l S (α \ β).card + shiftCost p V Cc l S (α \ β).card)) :=
      fun β _ => by
      have hnH : (α \ β).card ≤ H := (card_le_card sdiff_subset).trans (card_le_univ α |>.trans (by simp))
      rw [← mul_sub, abs_mul]
      calc |∏ a ∈ α \ β, c a| * |hatTerm s Ż D β (α \ β).card (c ⬝ᵥ x) x z -
            hatTerm s Ż D β (α \ β).card (c ⬝ᵥ x) x z'|
          ≤ Cc^(α \ β).card * (A * ((growCost p V Cc l S (α \ β).card + shiftCost p V Cc l S (α \ β).card) *
              (w j + w k * b j)) * (1 + ‖x‖ + ‖(z, z')‖)^(stepDeg H p d)) :=
            mul_le_mul (abs_prod_le hc _) (abs_hatTerm_sub_le hD hŻ hd hc hl hls hsS hj β hnH x hz)
              (abs_nonneg _) (by positivity)
        _ = _ := by ring
    refine (sum_le_sum hterm).trans ?_
    rw [← mul_sum]
    have := sum_powerset_le_stepCost (p := p) (V := V) (l := l) (S := S) hCc (fun n => growCost p V Cc l S n + shiftCost p V Cc l S n)
      hg0 (fun n => le_rfl) α
    calc A * (w j + w k * b j) * (1 + ‖x‖ + ‖(z, z')‖)^(stepDeg H p d) *
          ∑ β ∈ α.powerset, Cc^(α \ β).card * (growCost p V Cc l S (α \ β).card +
            shiftCost p V Cc l S (α \ β).card)
        ≤ A * (w j + w k * b j) * (1 + ‖x‖ + ‖(z, z')‖)^(stepDeg H p d) * stepCost H p V Cc l S :=
          mul_le_mul_of_nonneg_left this (by have := hD.nonneg; positivity)
      _ = _ := by ring

end TensorEngine.DyckTracking
