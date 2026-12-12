import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.Limits.PseudoLipschitz
import Mathlib.Analysis.MeanInequalities

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Normalized finite row L^r norm (with r ≥ 1 at its uses). -/
def lpAvg {N : ℕ} (r : ℕ) (x : Fin N → ℝ) : ℝ :=
  ((∑ i, |x i| ^ r) / N) ^ (1 / (r : ℝ))

/-- Normalized Hölder for one coordinate of the error and one PL weight. -/
private theorem lpAvg_mul_pow {N : ℕ} (hN : 0 < N) (q : ℕ)
    (x y : Fin N → ℝ) :
    (∑ i, |x i| * |y i| ^ q) / N ≤ lpAvg (q+1) x * (lpAvg (q+1) y) ^ q := by
  by_cases hq₀ : q = 0
  · subst q
    simp [lpAvg, Real.rpow_one]
  have hq : 0 < q := Nat.pos_of_ne_zero hq₀
  let r : ℝ := (q+1 : ℕ)
  let p : ℝ := r / q
  have hn : (0 : ℝ) < N := by exact_mod_cast hN
  have hq' : (0 : ℝ) < q := by exact_mod_cast hq
  have hr : r = (q : ℝ) + 1 := by simp [r]
  have hr' : 0 < r := by
    rw [hr]
    positivity
  have hp : p ≠ 0 := (div_pos hr' hq').ne'
  have hmul : (q : ℝ) * p = r := by
    dsimp [p]
    field_simp
  have hdiv : 1 / p = (1 / r) * q := by
    dsimp [p]
    field_simp
  have hrec : 1 / r + 1 / p = 1 := by
    rw [hdiv, hr]
    field_simp
    ring
  have hconj : r.HolderConjugate p := Real.holderConjugate_iff.mpr
    ⟨by
      rw [hr]
      linarith, by simpa only [one_div] using hrec⟩
  have hy (i : Fin N) : (|y i| ^ q) ^ p = |y i| ^ (q+1) := by
    rw [← Real.rpow_natCast _ q, ← Real.rpow_mul (abs_nonneg _), hmul, Real.rpow_natCast]
  have hH := Real.inner_le_Lp_mul_Lq_of_nonneg (s := (univ : Finset (Fin N)))
    (f := fun i => |x i|) (g := fun i => |y i| ^ q) hconj
    (fun _ _ => abs_nonneg _) (fun _ _ => by positivity)
  simp_rw [hy] at hH
  change (∑ i, |x i| * |y i| ^ q) ≤
    (∑ i, |x i| ^ ((q+1 : ℕ) : ℝ)) ^ (1 / r) * (∑ i, |y i| ^ (q+1)) ^ (1 / p) at hH
  simp_rw [Real.rpow_natCast] at hH
  refine (div_le_div_of_nonneg_right hH hn.le).trans_eq ?_
  unfold lpAvg
  change ((∑ i, |x i| ^ (q+1)) ^ (1 / r) * (∑ i, |y i| ^ (q+1)) ^ (1 / p)) / N =
    ((∑ i, |x i| ^ (q+1)) / N) ^ (1 / r) * (((∑ i, |y i| ^ (q+1)) / N) ^ (1 / r)) ^ q
  rw [← Real.rpow_natCast _ q, ← Real.rpow_mul (by positivity), ← hdiv,
    Real.div_rpow (by positivity) hn.le, Real.div_rpow (by positivity) hn.le,
    div_mul_div_comm, ← Real.rpow_add hn, hrec, Real.rpow_one]

/-- The joint PL weight needs at most the sum of the two coordinate envelopes. -/
private theorem pl_weight {d q : ℕ} (u v : Fin d → ℝ) :
    (1 + ‖u+v‖ + ‖u‖) ^ q ≤
      (6 : ℝ) ^ q * (1 + (∑ j, |u j| ^ q) + ∑ j, |v j| ^ q) := by
  by_cases hq₀ : q = 0
  · subst q
    simp
    linarith [Nat.cast_nonneg (α := ℝ) d]
  let M := max (1 : ℝ) (max ‖u‖ ‖v‖)
  have h1 : 1 ≤ M := le_max_left _ _
  have hu : ‖u‖ ≤ M := (le_max_left _ _).trans (le_max_right _ _)
  have hv : ‖v‖ ≤ M := (le_max_right _ _).trans (le_max_right _ _)
  have hsmall : 1 + ‖u+v‖ + ‖u‖ ≤ 6 * M := by linarith [norm_add_le u v]
  have hM : M ^ q ≤ 1 + (∑ j, |u j| ^ q) + ∑ j, |v j| ^ q := by
    rcases max_cases (1 : ℝ) (max ‖u‖ ‖v‖) with ⟨h, _⟩ | ⟨h, _⟩
    · change (max (1 : ℝ) (max ‖u‖ ‖v‖)) ^ q ≤ _
      rw [h, one_pow]
      linarith [show 0 ≤ ∑ j, |u j| ^ q by positivity, show 0 ≤ ∑ j, |v j| ^ q by positivity]
    · rcases max_cases ‖u‖ ‖v‖ with ⟨h', _⟩ | ⟨h', _⟩
      · change (max (1 : ℝ) (max ‖u‖ ‖v‖)) ^ q ≤ _
        rw [h, h']
        have hel := Programs.Stab.norm_pow_le_sum u hq₀
        exact hel.trans (by linarith [show 0 ≤ ∑ j, |v j| ^ q by positivity])
      · change (max (1 : ℝ) (max ‖u‖ ‖v‖)) ^ q ≤ _
        rw [h, h']
        have hel := Programs.Stab.norm_pow_le_sum v hq₀
        exact hel.trans (by linarith [show 0 ≤ ∑ j, |u j| ^ q by positivity])
  exact (pow_le_pow_left₀ (by positivity) hsmall q).trans
    (by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_left hM (by positivity))

/-- A pointwise PL error separates the controlled row weights from the error-only powers. -/
theorem pl_pointwise_error {d p : ℕ} {L : ℝ} (hL : 0 ≤ L) {f : (Fin d → ℝ) → ℝ}
    (hf : Limits.PseudoLipschitz f L p) (g r : Fin d → ℝ) :
    |f (g+r)-f g| ≤ (6:ℝ)^p*L*(∑ j, |r j|)*
      (1+(∑ j, |g j|^p)+(∑ j, |r j|^p)) := by
  have h := hf (g+r) g
  rw [add_sub_cancel_left] at h
  refine h.trans ?_
  refine (mul_le_mul (mul_le_mul_of_nonneg_left (pl_weight g r) hL)
    (Limits.pi_norm_le_sum_abs r) (norm_nonneg _) (by positivity)).trans_eq ?_
  ring

/-- Hölder transfer at fixed scalar parameters. -/
def MomentTransfer : Prop :=
  ∀ {N d : ℕ}, 0 < N → ∀ (q : ℕ) (L : ℝ), 0 ≤ L →
    ∀ (f : (Fin d → ℝ) → ℝ), Limits.PseudoLipschitz f L q →
    ∀ (g r : Fin N → Fin d → ℝ),
    ((∑ i, |f (g i + r i) - f (g i)|) / N) ≤
      (6 : ℝ) ^ q * L * (∑ j, lpAvg (q+1) (fun i => r i j)) *
      (1 + ∑ j : Fin d, (lpAvg (q+1) (fun i => g i j)) ^ q +
        ∑ j : Fin d, (lpAvg (q+1) (fun i => r i j)) ^ q)

/-- Joint PL row error via normalized Hölder, with the sup-norm weight bounded by 6^q. -/
theorem pl_average_error : MomentTransfer := by
  intro N d hN q L hL f hf g r
  let c : ℝ := (6 : ℝ)^q * L
  let x (i : Fin N) := ∑ j, |r i j|
  let y (z : Fin N → Fin d → ℝ) (i : Fin N) := ∑ j, |z i j|^q
  let A := ∑ j : Fin d, lpAvg (q+1) (fun i => r i j)
  let B (z : Fin N → Fin d → ℝ) := ∑ j : Fin d, (lpAvg (q+1) (fun i => z i j))^q
  have hn : 0 ≤ (N : ℝ) := by positivity
  have hc : 0 ≤ c := mul_nonneg (by positivity) hL
  have hpoint (i : Fin N) : |f (g i+r i) - f (g i)| ≤
      c * (x i * (1 + y g i + y r i)) := by
    rw [← mul_assoc]
    exact pl_pointwise_error hL hf (g i) (r i)
  have hm (z : Fin N → Fin d → ℝ) : (∑ i, x i * y z i) / N ≤ A * B z := by
    unfold x y A B
    calc
      _ = ∑ j : Fin d, ∑ k : Fin d, (∑ i, |r i j| * |z i k| ^ q) / N := by
        simp_rw [sum_mul, mul_sum, sum_div]
        rw [sum_comm]
        exact sum_congr rfl (fun j _ => sum_comm)
      _ ≤ ∑ j : Fin d, ∑ k : Fin d,
          lpAvg (q+1) (fun i => r i j) * (lpAvg (q+1) (fun i => z i k))^q :=
        sum_le_sum fun j _ => sum_le_sum fun k _ =>
          lpAvg_mul_pow hN q (fun i => r i j) (fun i => z i k)
      _ = _ := by
        rw [sum_mul]
        apply sum_congr rfl
        intro j _
        rw [mul_sum]
  have honeq : lpAvg (q+1) (fun _ : Fin N => (1 : ℝ)) = 1 := by
    have hN' : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
    simp [lpAvg, hN']
  have hone : (∑ i, x i) / N ≤ A := by
    unfold x A
    rw [sum_comm, sum_div]
    apply sum_le_sum
    intro j _
    simpa [honeq] using lpAvg_mul_pow hN q (fun i => r i j) (fun _ => (1 : ℝ))
  calc
    _ ≤ (∑ i, c * (x i * (1 + y g i + y r i))) / N :=
      div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpoint i) hn
    _ = c * ((∑ i, x i) / N + (∑ i, x i * y g i) / N + (∑ i, x i * y r i) / N) := by
      rw [← mul_sum, mul_div_assoc]
      simp_rw [mul_add, mul_one, sum_add_distrib, add_div]
      ring
    _ ≤ c * (A + A * B g + A * B r) :=
      mul_le_mul_of_nonneg_left (add_le_add (add_le_add hone (hm g)) (hm r)) hc
    _ = _ := by
      change c * (A + A * B g + A * B r) = c * A * (1 + B g + B r)
      ring

/-- The Euclidean norm of a plain finite real row. -/
def rowL2 {N : ℕ} (f : Fin N → ℝ) : ℝ := ‖(WithLp.toLp 2 f : EuclideanSpace ℝ (Fin N))‖

theorem rowL2_nonneg {N : ℕ} (f : Fin N → ℝ) : 0 ≤ rowL2 f := norm_nonneg _

theorem rowL2_sq {N : ℕ} (f : Fin N → ℝ) : rowL2 f^2 = ∑ i, f i^2 := by
  simp only [rowL2,PiLp.norm_sq_eq_of_L2,PiLp.toLp_apply,Real.norm_eq_abs,sq_abs]

theorem sum_abs_pow_le_rowL2 {N : ℕ} (f : Fin N → ℝ) (r : ℕ) (hr : 2 ≤ r) :
    (∑ i, |f i| ^r) ≤ rowL2 f^r := by
  have he (i : Fin N) : |f i| ≤ rowL2 f := by
    simpa only [Real.norm_eq_abs,rowL2] using PiLp.norm_apply_le (WithLp.toLp 2 f) i
  calc
    _ = ∑ i, |f i| ^2*|f i| ^(r-2) := by simp only [← pow_add,Nat.add_sub_of_le hr]
    _ ≤ ∑ i, |f i| ^2*rowL2 f^(r-2) := sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (he i) _) (sq_nonneg _)
    _ = _ := by simp only [sq_abs,← sum_mul,← rowL2_sq,← pow_add,Nat.add_sub_of_le hr]

/-- Euclidean-to-normalized error conversion used for the nonlinear remainder. -/
theorem lpAvg_le_euclidean {N : ℕ} (x : Fin N → ℝ) (r : ℕ) (hr : 2 ≤ r) :
    lpAvg r x ≤ (N : ℝ) ^ (-(1 / (r : ℝ))) * ‖(WithLp.toLp 2 x : PiLp 2 (fun _ : Fin N => ℝ))‖ := by
  let v : PiLp 2 (fun _ : Fin N => ℝ) := WithLp.toLp 2 x
  have hp : (∑ i, |x i| ^ r) ≤ ‖v‖ ^ r := sum_abs_pow_le_rowL2 x r hr
  unfold lpAvg
  rw [Real.div_rpow (by positivity) (by positivity), Real.rpow_neg (by positivity), div_eq_mul_inv,
    mul_comm _ (((N : ℝ)^(1/(r : ℝ)))⁻¹)]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  calc
    _ ≤ (‖v‖ ^ r) ^ (1 / (r : ℝ)) := Real.rpow_le_rpow (by positivity) hp (by positivity)
    _ = _ := by rw [one_div, Real.pow_rpow_inv_natCast (norm_nonneg _) (by omega)]

end TensorEngine.VardimReal.BetaStar
