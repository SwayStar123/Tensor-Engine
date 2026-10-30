/- Transfer to real class ratios (`class_ray_transfer_real`), bounded Lipschitz nonlinearities and tests. The class
   program and the block program of a rational point d / q within δ of ρ run as two masked square programs on the
   same matrices; with bounded nonlinearities the mismatch rows carry deterministic energy, so the quantitative
   stability theorem (`gvars_msApprox64`) bounds their G-var difference by 64 η T_s, η ~ δ (`gvar_approx`), and the
   class averages differ by Ψ(η) (`avg_prob`). Two such block limits are then within Ψ(δ_a) + Ψ(δ_b) (`gap_le`), so the
   limits along a reference sequence of rational points are Cauchy. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Blocks.RectZdot.RayTransfer

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-! ### Deterministic estimates, bounded nonlinearities -/

section Det

lemma card_Ico_le {w : ℕ} (p p' : ℕ) :
    ((Finset.univ : Finset (Fin w)).filter (fun j : Fin w => p ≤ (j : ℕ) ∧ (j : ℕ) < p')).card ≤ p' - p := by
  have := Finset.card_le_card_of_injOn (s := (Finset.univ : Finset (Fin w)).filter
      (fun j : Fin w => p ≤ (j : ℕ) ∧ (j : ℕ) < p')) (t := Finset.Ico p p') (fun j : Fin w => (j : ℕ))
    (fun j hj => Finset.mem_Ico.2 (Finset.mem_filter.1 hj).2) (fun j _ j' _ h => Fin.ext h)
  simpa using this

/-- Pointwise bound of the input difference of two masked rescaled rows with bounded values. -/
lemma input_pt_b (a1 a2 σ B u1 u2 : ℝ) (h1 : |u1| ≤ B) (h2 : |u2| ≤ B) (p1 p2 j : ℕ) :
    ((if j < p1 then a1 * (σ * u1) else 0) - (if j < p2 then a2 * (σ * u2) else 0)) ^ 2
      ≤ 2 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 + 2 * σ ^ 2 * (a1 - a2) ^ 2 * B ^ 2
        + σ ^ 2 * B ^ 2 * (a1 ^ 2 + a2 ^ 2) * (if min p1 p2 ≤ j ∧ j < max p1 p2 then 1 else 0) := by
  have hu1 : u1 ^ 2 ≤ B ^ 2 := by simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) h1 2
  have hu2 : u2 ^ 2 ≤ B ^ 2 := by simpa [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) h2 2
  have t1 : 0 ≤ 2 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 := by positivity
  have t2 : 0 ≤ 2 * σ ^ 2 * (a1 - a2) ^ 2 * B ^ 2 := by positivity
  have t3 : 0 ≤ σ ^ 2 * B ^ 2 * (a1 ^ 2 + a2 ^ 2) := by positivity
  by_cases hj1 : j < p1
  · by_cases hj2 : j < p2
    · simp only [hj1, hj2, ite_true]
      set x := σ * a1 * (u1 - u2)
      set y := σ * (a1 - a2) * u2
      have e : a1 * (σ * u1) - a2 * (σ * u2) = x + y := by simp only [x, y]; ring
      have e1 : 2 * σ ^ 2 * a1 ^ 2 * (u1 - u2) ^ 2 = 2 * x ^ 2 := by simp only [x]; ring
      have e2 : σ ^ 2 * (a1 - a2) ^ 2 * u2 ^ 2 = y ^ 2 := by simp only [y]; ring
      have hy : y ^ 2 ≤ σ ^ 2 * (a1 - a2) ^ 2 * B ^ 2 := by
        rw [← e2]
        exact mul_le_mul_of_nonneg_left hu2 (by positivity)
      have h3 : 0 ≤ σ ^ 2 * B ^ 2 * (a1 ^ 2 + a2 ^ 2) * (if min p1 p2 ≤ j ∧ j < max p1 p2 then 1 else 0) := by
        split_ifs <;> positivity
      rw [e, e1]
      nlinarith [sq_nonneg (x - y)]
    · have hc : min p1 p2 ≤ j ∧ j < max p1 p2 :=
        ⟨(min_le_right _ _).trans (not_lt.1 hj2), lt_of_lt_of_le hj1 (le_max_left _ _)⟩
      simp only [hj1, hj2, hc, ite_true, ite_false, sub_zero, mul_one, and_self]
      have : (a1 * (σ * u1)) ^ 2 = σ ^ 2 * a1 ^ 2 * u1 ^ 2 := by ring
      rw [this]
      have : σ ^ 2 * a1 ^ 2 * u1 ^ 2 ≤ σ ^ 2 * B ^ 2 * (a1 ^ 2 + a2 ^ 2) := by
        nlinarith [mul_le_mul_of_nonneg_left hu1 (by positivity : 0 ≤ σ ^ 2 * a1 ^ 2),
          mul_nonneg (mul_nonneg (sq_nonneg σ) (sq_nonneg B)) (sq_nonneg a2)]
      linarith
  · by_cases hj2 : j < p2
    · have hc : min p1 p2 ≤ j ∧ j < max p1 p2 :=
        ⟨(min_le_left _ _).trans (not_lt.1 hj1), lt_of_lt_of_le hj2 (le_max_right _ _)⟩
      simp only [hj1, hj2, hc, ite_true, ite_false, zero_sub, neg_sq, mul_one, and_self]
      have : (a2 * (σ * u2)) ^ 2 = σ ^ 2 * a2 ^ 2 * u2 ^ 2 := by ring
      rw [this]
      have : σ ^ 2 * a2 ^ 2 * u2 ^ 2 ≤ σ ^ 2 * B ^ 2 * (a1 ^ 2 + a2 ^ 2) := by
        nlinarith [mul_le_mul_of_nonneg_left hu2 (by positivity : 0 ≤ σ ^ 2 * a2 ^ 2),
          mul_nonneg (mul_nonneg (sq_nonneg σ) (sq_nonneg B)) (sq_nonneg a1)]
      linarith
    · simp only [hj1, hj2, ite_false, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
      positivity

lemma ms_input_le_b {w : ℕ} (p1 p2 : ℕ) (a1 a2 σ B : ℝ) (u1 u2 : Fin w → ℝ) (h1 : ∀ j, |u1 j| ≤ B)
    (h2 : ∀ j, |u2 j| ≤ B) :
    Stab.ms (fun j : Fin w => (if (j : ℕ) < p1 then a1 * (σ * u1 j) else 0)
        - (if (j : ℕ) < p2 then a2 * (σ * u2 j) else 0))
      ≤ 2 * σ ^ 2 * a1 ^ 2 * Stab.ms (fun j => u1 j - u2 j) + 2 * σ ^ 2 * (a1 - a2) ^ 2 * B ^ 2
        + σ ^ 2 * B ^ 2 * (a1 ^ 2 + a2 ^ 2) *
          (((Finset.univ : Finset (Fin w)).filter (fun j : Fin w => min p1 p2 ≤ (j : ℕ) ∧ (j : ℕ) < max p1 p2)).card
            / (w : ℝ)) := by
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp [Stab.ms]
    positivity
  have hw' : (0 : ℝ) < w := by exact_mod_cast hw
  unfold Stab.ms
  have hsum : (∑ j : Fin w, (if min p1 p2 ≤ (j : ℕ) ∧ (j : ℕ) < max p1 p2 then (1 : ℝ) else 0))
      = (((Finset.univ : Finset (Fin w)).filter
        (fun j : Fin w => min p1 p2 ≤ (j : ℕ) ∧ (j : ℕ) < max p1 p2)).card : ℝ) := by
    rw [← Finset.sum_filter]
    simp
  calc (∑ j : Fin w, ((if (j : ℕ) < p1 then a1 * (σ * u1 j) else 0)
          - (if (j : ℕ) < p2 then a2 * (σ * u2 j) else 0)) ^ 2) / w
      ≤ (∑ j : Fin w, (2 * σ ^ 2 * a1 ^ 2 * (u1 j - u2 j) ^ 2 + 2 * σ ^ 2 * (a1 - a2) ^ 2 * B ^ 2
          + σ ^ 2 * B ^ 2 * (a1 ^ 2 + a2 ^ 2) *
            (if min p1 p2 ≤ (j : ℕ) ∧ (j : ℕ) < max p1 p2 then 1 else 0))) / w :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => input_pt_b a1 a2 σ B _ _ (h1 j) (h2 j) p1 p2 j)
          hw'.le
    _ = _ := by
        simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, hsum]
        field_simp

lemma real_avg_ineq {a b q X X' Y Y' Bf : ℝ} (hBf : 0 ≤ Bf) (hq : 0 < q) (hqa : q ≤ a) (hqb : q ≤ b)
    (hab : a - q ≤ |a - b|) (hba : b - q ≤ |a - b|) (hqab : q * q ≤ a * b)
    (hX : |X - X'| ≤ Bf * (a - q)) (hY : |Y - Y'| ≤ Bf * (b - q)) (hY' : |Y'| ≤ Bf * q) :
    |X / a - Y / b| ≤ 3 * Bf * |a - b| / q + |X' - Y'| / a := by
  have ha : 0 < a := lt_of_lt_of_le hq hqa
  have hb : 0 < b := lt_of_lt_of_le hq hqb
  have e : X / a - Y / b = (X - X') / a + (X' - Y') / a + (Y' / a - Y' / b) + (Y' - Y) / b := by
    field_simp
    ring
  have mono : ∀ (t s c : ℝ), 0 ≤ t → t ≤ s → q ≤ c → Bf * t / c ≤ Bf * s / q := fun t s c ht hts hc =>
    div_le_div₀ (mul_nonneg hBf (ht.trans hts)) (mul_le_mul_of_nonneg_left hts hBf) hq hc
  have b1 : |(X - X') / a| ≤ Bf * |a - b| / q := by
    rw [abs_div, abs_of_pos ha]
    refine (div_le_div_of_nonneg_right hX ha.le).trans ?_
    exact mono _ _ _ (by linarith) hab hqa
  have b4 : |(Y' - Y) / b| ≤ Bf * |a - b| / q := by
    rw [abs_div, abs_of_pos hb, abs_sub_comm]
    refine (div_le_div_of_nonneg_right hY hb.le).trans ?_
    exact mono _ _ _ (by linarith) hba hqb
  have b3 : |Y' / a - Y' / b| ≤ Bf * |a - b| / q := by
    have : Y' / a - Y' / b = Y' * (b - a) / (a * b) := by field_simp
    rw [this, abs_div, abs_mul, abs_of_pos (mul_pos ha hb), abs_sub_comm b a]
    calc |Y'| * |a - b| / (a * b) ≤ Bf * q * |a - b| / (a * b) :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hY' (abs_nonneg _)) (mul_pos ha hb).le
      _ ≤ Bf * |a - b| / q := by
          rw [div_le_div_iff₀ (mul_pos ha hb) hq]
          have : 0 ≤ Bf * |a - b| := mul_nonneg hBf (abs_nonneg _)
          nlinarith
  have b2 : |(X' - Y') / a| = |X' - Y'| / a := by rw [abs_div, abs_of_pos ha]
  rw [e]
  have h1 := abs_add_le ((X - X') / a + (X' - Y') / a + (Y' / a - Y' / b)) ((Y' - Y) / b)
  have h2 := abs_add_le ((X - X') / a + (X' - Y') / a) (Y' / a - Y' / b)
  have h3 := abs_add_le ((X - X') / a) ((X' - Y') / a)
  rw [b2] at h3
  have : 3 * Bf * |a - b| / q = Bf * |a - b| / q + Bf * |a - b| / q + Bf * |a - b| / q := by ring
  rw [this]
  linarith

lemma tail_sum_le {w : ℕ} (g : Fin w → ℝ) {Bf : ℝ} (hB : 0 ≤ Bf) (hg : ∀ j, |g j| ≤ Bf) {p p' : ℕ}
    (hp : p ≤ p') :
    |(∑ j : Fin w, if (j : ℕ) < p' then g j else 0) - (∑ j : Fin w, if (j : ℕ) < p then g j else 0)|
      ≤ Bf * ((p' : ℝ) - p) := by
  have e : (∑ j : Fin w, if (j : ℕ) < p' then g j else 0) - (∑ j : Fin w, if (j : ℕ) < p then g j else 0)
      = ∑ j ∈ (Finset.univ : Finset (Fin w)).filter (fun j : Fin w => p ≤ (j : ℕ) ∧ (j : ℕ) < p'), g j := by
    rw [Finset.sum_filter, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases h1 : (j : ℕ) < p
    · have h1' : (j : ℕ) < p' := lt_of_lt_of_le h1 hp
      simp [h1, h1', not_le.2 h1]
    · by_cases h2 : (j : ℕ) < p'
      · simp [h1, h2, not_lt.1 h1]
      · simp [h1, h2]
  rw [e]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  refine (Finset.sum_le_sum fun j _ => hg j).trans ?_
  rw [Finset.sum_const, nsmul_eq_mul]
  have hc := card_Ico_le (w := w) p p'
  have : ((((Finset.univ : Finset (Fin w)).filter (fun j : Fin w => p ≤ (j : ℕ) ∧ (j : ℕ) < p')).card : ℕ) : ℝ)
      ≤ (p' : ℝ) - p := by
    have := (Nat.cast_le (α := ℝ)).2 hc
    rwa [Nat.cast_sub hp] at this
  nlinarith

/-- The average of a bounded Lipschitz test over the first p1 rows of one array and the first p2 rows of another,
    both programs' rows being close. -/
lemma avg_det {w K : ℕ} (f : (Fin K → ℝ) → ℝ) {Bf Lf κ : ℝ} (hBf : 0 ≤ Bf) (hLf : 0 ≤ Lf) (hκ : 0 < κ)
    (hb : ∀ u, |f u| ≤ Bf) (hl : ∀ u v, |f u - f v| ≤ Lf * ‖u - v‖) (v1 v2 : Fin w → Fin K → ℝ) {p1 p2 : ℕ}
    (hp1 : p1 ≤ w) (hq : κ * w ≤ min p1 p2) (hκw : 0 < κ * w) :
    |(∑ j : Fin w, if (j : ℕ) < p1 then f (v1 j) else 0) / p1
        - (∑ j : Fin w, if (j : ℕ) < p2 then f (v2 j) else 0) / p2|
      ≤ 3 * Bf * |(p1 : ℝ) - p2| / (min p1 p2 : ℕ) + Lf * Real.sqrt ((∑ s : Fin K, Stab.ms (fun i => v1 i s - v2 i s)) / κ) := by
  set q := min p1 p2 with hqdef
  have hq0 : (0 : ℝ) < q := lt_of_lt_of_le hκw hq
  have hqa : (q : ℝ) ≤ p1 := by exact_mod_cast min_le_left _ _
  have hqb : (q : ℝ) ≤ p2 := by exact_mod_cast min_le_right _ _
  have hqw : (q : ℝ) ≤ w := hqa.trans (by exact_mod_cast hp1)
  have hw0 : (0 : ℝ) < w := by
    by_contra h
    have : (w : ℝ) = 0 := le_antisymm (not_lt.1 h) (Nat.cast_nonneg w)
    rw [this, mul_zero] at hκw
    exact lt_irrefl _ hκw
  set g1 : Fin w → ℝ := fun j => f (v1 j)
  set g2 : Fin w → ℝ := fun j => f (v2 j)
  have hbl : ∀ j, |g1 j| ≤ Bf := fun j => hb _
  have hbl2 : ∀ j, |g2 j| ≤ Bf := fun j => hb _
  have hS0 : ∀ g : Fin w → ℝ, (∑ j : Fin w, if (j : ℕ) < 0 then g j else 0) = 0 := fun g => by simp
  have hmain := real_avg_ineq (a := p1) (b := p2) (q := q)
    (X := ∑ j : Fin w, if (j : ℕ) < p1 then g1 j else 0) (X' := ∑ j : Fin w, if (j : ℕ) < q then g1 j else 0)
    (Y := ∑ j : Fin w, if (j : ℕ) < p2 then g2 j else 0) (Y' := ∑ j : Fin w, if (j : ℕ) < q then g2 j else 0)
    hBf hq0 hqa hqb
    (by rcases le_total p1 p2 with h | h
        · have : (q : ℝ) = p1 := by rw [hqdef, min_eq_left h]
          rw [this]; simp [abs_nonneg]
        · have : (q : ℝ) = p2 := by rw [hqdef, min_eq_right h]
          rw [this]; exact le_trans (by linarith [(Nat.cast_le (α := ℝ)).2 h]) (le_abs_self _))
    (by rcases le_total p1 p2 with h | h
        · have : (q : ℝ) = p1 := by rw [hqdef, min_eq_left h]
          rw [this, abs_sub_comm]; exact le_abs_self _
        · have : (q : ℝ) = p2 := by rw [hqdef, min_eq_right h]
          rw [this]; simp)
    (mul_le_mul hqa hqb hq0.le (hq0.le.trans hqa))
    (tail_sum_le g1 hBf hbl (min_le_left p1 p2))
    (tail_sum_le g2 hBf hbl2 (min_le_right p1 p2))
    (by have := tail_sum_le g2 hBf hbl2 (Nat.zero_le q)
        rwa [hS0, sub_zero, Nat.cast_zero, sub_zero] at this)
  set S : ℝ := ∑ s : Fin K, Stab.ms (fun i => v1 i s - v2 i s) with hSdef
  have hS0' : 0 ≤ S := Finset.sum_nonneg fun s _ => Stab.ms_nonneg _
  have hdiff : |(∑ j : Fin w, if (j : ℕ) < q then g1 j else 0) - (∑ j : Fin w, if (j : ℕ) < q then g2 j else 0)|
      ≤ Lf * Real.sqrt (q * w * S) := by
    set sq := (Finset.univ : Finset (Fin w)).filter (fun j : Fin w => (j : ℕ) < q) with hsq
    have e : (∑ j : Fin w, if (j : ℕ) < q then g1 j else 0) - (∑ j : Fin w, if (j : ℕ) < q then g2 j else 0)
        = ∑ j ∈ sq, (g1 j - g2 j) := by
      rw [Finset.sum_sub_distrib, hsq, Finset.sum_filter, Finset.sum_filter]
    rw [e]
    set T : ℝ := ∑ j ∈ sq, ‖v1 j - v2 j‖ with hT
    have h1 : |∑ j ∈ sq, (g1 j - g2 j)| ≤ Lf * T := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      rw [hT, Finset.mul_sum]
      exact Finset.sum_le_sum fun j _ => hl _ _
    have hT0 : 0 ≤ T := Finset.sum_nonneg fun j _ => norm_nonneg _
    have hcard : (sq.card : ℝ) ≤ q := by
      have := card_Ico_le (w := w) 0 q
      have h' : sq.card ≤ q := by simpa [hsq] using this
      exact_mod_cast h'
    have h2 : T ^ 2 ≤ sq.card * ∑ j ∈ sq, ‖v1 j - v2 j‖ ^ 2 := sq_sum_le_card_mul_sum_sq
    have h3 : ∑ j ∈ sq, ‖v1 j - v2 j‖ ^ 2 ≤ w * S := by
      calc ∑ j ∈ sq, ‖v1 j - v2 j‖ ^ 2 ≤ ∑ j : Fin w, ‖v1 j - v2 j‖ ^ 2 :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun j _ _ => sq_nonneg _
        _ ≤ ∑ j : Fin w, ∑ t : Fin K, (v1 j t - v2 j t) ^ 2 :=
            Finset.sum_le_sum fun j _ => Stab.norm_sq_le_sum_sq _
        _ = w * S := by
            rw [Finset.sum_comm, hSdef, Finset.mul_sum]
            refine Finset.sum_congr rfl fun t _ => ?_
            unfold Stab.ms
            field_simp
    have h4 : T ^ 2 ≤ q * w * S := by
      calc T ^ 2 ≤ sq.card * ∑ j ∈ sq, ‖v1 j - v2 j‖ ^ 2 := h2
        _ ≤ q * (w * S) := mul_le_mul hcard h3 (Finset.sum_nonneg fun j _ => sq_nonneg _) (Nat.cast_nonneg q)
        _ = q * w * S := by ring
    have h5 : T ≤ Real.sqrt (q * w * S) := Real.le_sqrt_of_sq_le h4
    exact h1.trans (mul_le_mul_of_nonneg_left h5 hLf)
  have h6 : Real.sqrt (q * w * S) / q ≤ Real.sqrt (S / κ) := by
    rw [div_le_iff₀ hq0]
    have : Real.sqrt (S / κ) * q = Real.sqrt (S / κ * (q * q)) := by
      rw [Real.sqrt_mul (div_nonneg hS0' hκ.le), Real.sqrt_mul_self hq0.le]
    rw [this]
    refine Real.sqrt_le_sqrt ?_
    have : (w : ℝ) ≤ q / κ := by rw [le_div_iff₀ hκ]; linarith
    calc (q : ℝ) * w * S = q * S * w := by ring
      _ ≤ q * S * (q / κ) := mul_le_mul_of_nonneg_left this (by positivity)
      _ = S / κ * (q * q) := by ring
  have hp1' : (q : ℝ) ≤ p1 := hqa
  calc _ ≤ _ := hmain
    _ ≤ 3 * Bf * |(p1 : ℝ) - p2| / (q : ℝ) + Lf * Real.sqrt (S / κ) := by
        refine add_le_add le_rfl ?_
        calc |(∑ j : Fin w, if (j : ℕ) < q then g1 j else 0) - (∑ j : Fin w, if (j : ℕ) < q then g2 j else 0)| / p1
            ≤ Lf * Real.sqrt (q * w * S) / q :=
              (div_le_div_of_nonneg_left (abs_nonneg _) hq0 hp1').trans (div_le_div_of_nonneg_right hdiff hq0.le)
          _ = Lf * (Real.sqrt (q * w * S) / q) := by ring
          _ ≤ Lf * Real.sqrt (S / κ) := mul_le_mul_of_nonneg_left h6 hLf

end Det

/-! ### The setup and the quantitative stability of the inputs -/

section Quant

/-- A class program of sizes n1 and a block program of sizes μ d on the square width w, all sizes at least κ w and
    within η w of each other (eventually). -/
structure RealSetup (P : CSpec) (d : Fin P.C → ℕ) (μ : ℕ → ℕ) (n1 : ℕ → Fin P.C → ℕ) (κ η : ℝ) : Prop where
  le1w : ∀ w c, n1 w c ≤ w
  le2w : ∀ w c, μ w * d c ≤ w
  hμ : Tendsto μ atTop atTop
  κ_pos : 0 < κ
  η_nonneg : 0 ≤ η
  lower1 : ∀ᶠ w in atTop, ∀ c, κ * w ≤ n1 w c
  lower2 : ∀ᶠ w in atTop, ∀ c, κ * w ≤ ((μ w * d c : ℕ) : ℝ)
  close : ∀ᶠ w in atTop, ∀ c, |(n1 w c : ℝ) - (μ w * d c : ℕ)| ≤ η * w

/-- The coefficient of the earlier columns' mean squares in the input difference of instruction k. -/
def Aco (P : CSpec) (L : ℕ → NNReal) (κ : ℝ) (k : ℕ) : ℝ := 2 * P.σ k ^ 2 * (L k : ℝ) ^ 2 / κ

/-- The coefficient of η in the input difference of instruction k. -/
def Eco (P : CSpec) (B : ℕ → ℝ) (κ : ℝ) (k : ℕ) : ℝ := P.σ k ^ 2 * B k ^ 2 * (2 / κ ^ 2 + 2 / κ)

/-- Σ_{s<k} 64 T_s for T_k = A_k Σ_{s<k} 64 T_s + E_k. -/
def Upre (A E : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => Upre A E k + 64 * (A k * Upre A E k + E k)

lemma sum_Tco (A E : ℕ → ℝ) (k : ℕ) : ∑ s : Fin k, 64 * (A s * Upre A E s + E s) = Upre A E k := by
  induction k with
  | zero => simp [Upre]
  | succ k ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih]
    simp [Upre]

lemma sq_sub_le_abs {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : (a - b) ^ 2 ≤ |a ^ 2 - b ^ 2| := by
  have : a ^ 2 - b ^ 2 = (a - b) * (a + b) := by ring
  rw [this, abs_mul, abs_of_nonneg (add_nonneg ha hb), ← sq_abs (a - b), sq]
  exact mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith, by linarith⟩) (abs_nonneg _)

variable {P : CSpec} {d : Fin P.C → ℕ} {μ : ℕ → ℕ} {n1 : ℕ → Fin P.C → ℕ} {κ η : ℝ}

/-- The input difference of the class program and the block program, eventually in the width. -/
lemma input_det (L : ℕ → NNReal) (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ)
    (hB : ∀ k u, |P.φ k u| ≤ B k) (H : RealSetup P d μ n1 κ η) (k : ℕ) :
    ∀ᶠ w in atTop, ∀ Ws : Idx P.M w → ℝ,
      Stab.ms (xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k)
      ≤ Aco P L κ k * ∑ s : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i s
          - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s) + Eco P B κ k * η := by
  filter_upwards [H.lower1, H.lower2, H.close, eventually_gt_atTop 0] with w h1 h2 h3 hw0 Ws
  have hκ := H.κ_pos
  have hη := H.η_nonneg
  have hw0' : (0 : ℝ) < w := by exact_mod_cast hw0
  let φ' : (Fin k → ℝ) → ℝ := fun u => P.φ k (fun t => if P.outC t = P.inC k then u t else 0)
  have hφ' : ∀ u v, |φ' u - φ' v| ≤ (L k : ℝ) * ‖u - v‖ := fun u v => lip_mask (P.φ k) (hL k) _ u v
  have hx : (xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k)
      = fun j : Fin w => (if (j : ℕ) < n1 w (P.inC k) then Real.sqrt ((w : ℝ) / n1 w (P.colC (P.mat k)))
            * (P.σ k * φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j)) else 0)
        - (if (j : ℕ) < blkSize P d μ w (P.inC k) then Real.sqrt ((w : ℝ) / blkSize P d μ w (P.colC (P.mat k)))
            * (P.σ k * φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j)) else 0) := by
    funext j
    simp only [Pi.sub_apply, Stab.xin_self]
    rfl
  rw [hx]
  refine (ms_input_le_b (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) _ _ (P.σ k) (B k)
    (fun j => φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j))
    (fun j => φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j)) (fun j => hB k _) (fun j => hB k _)).trans ?_
  have hms := Stab.ms_rowwise_le φ' hφ' (gvarsT P.mat P.tr (cX P n1) w k Ws)
    (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws)
  set S := ∑ s : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i s
          - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i s) with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun s _ => Stab.ms_nonneg _
  set c := P.colC (P.mat k) with hc
  have hn1 : κ * w ≤ n1 w c := h1 c
  have hn2 : κ * w ≤ (blkSize P d μ w c : ℕ) := h2 c
  have hn1p : (0 : ℝ) < n1 w c := lt_of_lt_of_le (by positivity) hn1
  have hn2p : (0 : ℝ) < (blkSize P d μ w c : ℕ) := lt_of_lt_of_le (by positivity) hn2
  have hsq : ∀ (n : ℕ), Real.sqrt ((w : ℝ) / n) ^ 2 = (w : ℝ) / n := fun n =>
    Real.sq_sqrt (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  have ha1 : (w : ℝ) / n1 w c ≤ 1 / κ := by
    rw [div_le_div_iff₀ hn1p hκ]
    nlinarith
  have ha2 : (w : ℝ) / (blkSize P d μ w c : ℕ) ≤ 1 / κ := by
    rw [div_le_div_iff₀ hn2p hκ]
    nlinarith
  have hdiff : (Real.sqrt ((w : ℝ) / n1 w c) - Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ))) ^ 2 ≤ η / κ ^ 2 := by
    refine (sq_sub_le_abs (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)).trans ?_
    rw [hsq, hsq]
    have e : (w : ℝ) / n1 w c - (w : ℝ) / (blkSize P d μ w c : ℕ)
        = w * ((blkSize P d μ w c : ℕ) - n1 w c) / (n1 w c * (blkSize P d μ w c : ℕ)) := by
      field_simp
    rw [e, abs_div, abs_mul, abs_of_pos hw0', abs_of_pos (mul_pos hn1p hn2p), abs_sub_comm]
    have h3c := h3 c
    rw [div_le_div_iff₀ (mul_pos hn1p hn2p) (by positivity)]
    have hk2 : (κ * w) * (κ * w) ≤ n1 w c * (blkSize P d μ w c : ℕ) :=
      mul_le_mul hn1 hn2 (by positivity) hn1p.le
    have : (w : ℝ) * |(n1 w c : ℝ) - (blkSize P d μ w c : ℕ)| ≤ w * (η * w) :=
      mul_le_mul_of_nonneg_left h3c hw0'.le
    nlinarith [mul_nonneg hη (sq_nonneg (w : ℝ)), sq_nonneg κ]
  have hcard : (((Finset.univ : Finset (Fin w)).filter (fun j : Fin w => min (n1 w (P.inC k))
        (blkSize P d μ w (P.inC k)) ≤ (j : ℕ) ∧ (j : ℕ) < max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))).card
        : ℝ) / w ≤ η := by
    rw [div_le_iff₀ hw0']
    have hc1 := card_Ico_le (w := w) (min (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))
      (max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))
    have hc2 : (((Finset.univ : Finset (Fin w)).filter (fun j : Fin w => min (n1 w (P.inC k))
        (blkSize P d μ w (P.inC k)) ≤ (j : ℕ) ∧ (j : ℕ) < max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))).card
        : ℝ) ≤ |(n1 w (P.inC k) : ℝ) - (blkSize P d μ w (P.inC k) : ℕ)| := by
      have hle : min (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) ≤ max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) :=
        (min_le_left _ _).trans (le_max_left _ _)
      have := (Nat.cast_le (α := ℝ)).2 hc1
      rw [Nat.cast_sub hle] at this
      refine this.trans ?_
      rcases le_total (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) with h | h
      · rw [min_eq_left h, max_eq_right h, abs_sub_comm]
        exact le_abs_self _
      · rw [min_eq_right h, max_eq_left h]
        exact le_abs_self _
    exact hc2.trans (h3 (P.inC k))
  have hσ := sq_nonneg (P.σ k)
  have hBk : 0 ≤ B k := (abs_nonneg _).trans (hB k 0)
  have t1 : 2 * P.σ k ^ 2 * Real.sqrt ((w : ℝ) / n1 w c) ^ 2 * Stab.ms (fun j =>
      φ' (gvarsT P.mat P.tr (cX P n1) w k Ws j) - φ' (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws j))
      ≤ Aco P L κ k * S := by
    rw [hsq]
    calc _ ≤ 2 * P.σ k ^ 2 * ((w : ℝ) / n1 w c) * ((L k : ℝ) ^ 2 * S) :=
          mul_le_mul_of_nonneg_left hms (by positivity)
      _ ≤ 2 * P.σ k ^ 2 * (1 / κ) * ((L k : ℝ) ^ 2 * S) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left ha1 (by positivity)) (by positivity)
      _ = Aco P L κ k * S := by unfold Aco; field_simp
  have t2 : 2 * P.σ k ^ 2 * (Real.sqrt ((w : ℝ) / n1 w c) - Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ))) ^ 2
      * B k ^ 2 ≤ 2 * P.σ k ^ 2 * B k ^ 2 * (η / κ ^ 2) := by
    calc _ = 2 * P.σ k ^ 2 * B k ^ 2 * (Real.sqrt ((w : ℝ) / n1 w c)
          - Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ))) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hdiff (by positivity)
  have t3 : P.σ k ^ 2 * B k ^ 2 * (Real.sqrt ((w : ℝ) / n1 w c) ^ 2
      + Real.sqrt ((w : ℝ) / (blkSize P d μ w c : ℕ)) ^ 2) * ((((Finset.univ : Finset (Fin w)).filter
        (fun j : Fin w => min (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)) ≤ (j : ℕ) ∧
          (j : ℕ) < max (n1 w (P.inC k)) (blkSize P d μ w (P.inC k)))).card : ℝ) / w)
      ≤ P.σ k ^ 2 * B k ^ 2 * (2 / κ) * η := by
    rw [hsq, hsq]
    have : (w : ℝ) / n1 w c + (w : ℝ) / (blkSize P d μ w c : ℕ) ≤ 2 / κ := by
      have := add_le_add ha1 ha2
      linarith [show 1 / κ + 1 / κ = 2 / κ by ring]
    exact mul_le_mul (mul_le_mul_of_nonneg_left this (by positivity)) hcard (by positivity) (by positivity)
  have e : Eco P B κ k * η = 2 * P.σ k ^ 2 * B k ^ 2 * (η / κ ^ 2) + P.σ k ^ 2 * B k ^ 2 * (2 / κ) * η := by
    unfold Eco
    ring
  rw [e]
  linarith [t1, t2, t3]

/-- **The inputs are close if the earlier columns are** (quantitative form: ms ≤ θ + o(1) in probability). -/
lemma input_approx (L : ℕ → NNReal) (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ)
    (hB : ∀ k u, |P.φ k u| ≤ B k) (H : RealSetup P d μ n1 κ η) (k : ℕ) (θ : ℕ → ℝ)
    (hθ : Aco P L κ k * ∑ c : Fin k, 64 * θ c + Eco P B κ k * η ≤ θ k)
    (hc : ∀ c : Fin k, Stab.MsApprox (64 * θ c) (fun w Ws i => gvarsT P.mat P.tr (cX P n1) w k Ws i c
        - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c)) :
    Stab.MsApprox (θ k) (fun w Ws => xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) w k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws) k) := by
  intro ε hε
  have hA : 0 ≤ Aco P L κ k := div_nonneg (by positivity) H.κ_pos.le
  set Ak := Aco P L κ k with hAk
  set ε₁ : ℝ := ε / (2 * (Ak * k + 1)) with hε₁
  have hε₁pos : 0 < ε₁ := by positivity
  have hsum : Tendsto (fun n => ∑ c : Fin k, matsLaw P.M n {Ws | 64 * θ c + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) n k Ws i c - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n k Ws i c)})
      atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin k)) fun c _ => hc c ε₁ hε₁pos
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [input_det L hL B hB H k] with w hw
  refine (measure_mono (t := ⋃ c : Fin k, {Ws | 64 * θ c + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) w k Ws i c - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c)})
    fun Ws (hWs : θ k + ε ≤ _) => ?_).trans (measure_iUnion_fintype_le _ _)
  by_contra hcon
  simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hcon
  have h1 := hw Ws
  have h2 : ∑ c : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i c
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c) ≤ ∑ c : Fin k, (64 * θ c + ε₁) :=
    Finset.sum_le_sum fun c _ => (hcon c).le
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h2
  have h3 : Ak * ∑ c : Fin k, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w k Ws i c
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w k Ws i c)
      ≤ Ak * (∑ c : Fin k, 64 * θ c + k * ε₁) := mul_le_mul_of_nonneg_left h2 hA
  have h4 : Ak * (k * ε₁) ≤ ε / 2 := by
    rw [hε₁, ← mul_assoc, mul_div_assoc']
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith [mul_nonneg hA (Nat.cast_nonneg k : (0 : ℝ) ≤ k)]
  nlinarith

lemma cols_restrict_approx (X X' : InMap) {k K : ℕ} (hk : k ≤ K) (θ : ℕ → ℝ)
    (hs : ∀ s : Fin K, (s : ℕ) < k → Stab.MsApprox (64 * θ s) (fun n Ws i =>
      gvarsT P.mat P.tr X n K Ws i s - gvarsT P.mat P.tr X' n K Ws i s)) :
    ∀ c : Fin k, Stab.MsApprox (64 * θ c) (fun n Ws i =>
      gvarsT P.mat P.tr X n k Ws i c - gvarsT P.mat P.tr X' n k Ws i c) := by
  intro c
  have he : (fun n (Ws : Idx P.M n → ℝ) i => gvarsT P.mat P.tr X n k Ws i c - gvarsT P.mat P.tr X' n k Ws i c)
      = (fun n Ws i => gvarsT P.mat P.tr X n K Ws i (Fin.castLE hk c)
          - gvarsT P.mat P.tr X' n K Ws i (Fin.castLE hk c)) := by
    funext n Ws i
    rw [← congrFun (congrFun (Stab.gvars_restrict P.mat P.tr X Ws hk) i) c,
      ← congrFun (congrFun (Stab.gvars_restrict P.mat P.tr X' Ws hk) i) c]
  rw [he]
  have := hs (Fin.castLE hk c) c.isLt
  simpa using this

/-- The coefficient sequence: T_k = A_k Σ_{s<k} 64 T_s + E_k. -/
def Tco (P : CSpec) (L : ℕ → NNReal) (B : ℕ → ℝ) (κ : ℝ) (k : ℕ) : ℝ :=
  Aco P L κ k * Upre (Aco P L κ) (Eco P B κ) k + Eco P B κ k

/-- **Every G-var column of the class program is within 64 η T_s of that of the block program** in mean square. -/
lemma gvar_approx (L : ℕ → NNReal) (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ)
    (hB : ∀ k u, |P.φ k u| ≤ B k) (H : RealSetup P d μ n1 κ η) (K : ℕ) (s : Fin K) :
    Stab.MsApprox (64 * (η * Tco P L B κ s)) (fun n Ws i => gvarsT P.mat P.tr (cX P n1) n K Ws i s
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n K Ws i s) := by
  have hθ : ∀ k, Aco P L κ k * ∑ c : Fin k, 64 * (η * Tco P L B κ c) + Eco P B κ k * η
      ≤ η * Tco P L B κ k := by
    intro k
    have e : ∑ c : Fin k, 64 * (η * Tco P L B κ c) = η * Upre (Aco P L κ) (Eco P B κ) k := by
      rw [← sum_Tco (Aco P L κ) (Eco P B κ) k, Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      unfold Tco
      ring
    rw [e]
    unfold Tco
    exact le_of_eq (by ring)
  have hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → Stab.MsApprox (64 * (η * Tco P L B κ s)) (fun n Ws i =>
        gvarsT P.mat P.tr (cX P n1) n K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n K Ws i s)) →
      Stab.MsApprox (η * Tco P L B κ k) (fun n Ws => xin (cX P n1) (gvarsT P.mat P.tr (cX P n1) n k Ws) k
        - xin (cX P (blkSize P d μ)) (gvarsT P.mat P.tr (cX P (blkSize P d μ)) n k Ws) k) := by
    intro k hk hs
    exact input_approx L hL B hB H k (fun k => η * Tco P L B κ k) (hθ k)
      (cols_restrict_approx (cX P n1) (cX P (blkSize P d μ)) hk.le (fun k => η * Tco P L B κ k) hs)
  exact Stab.gvars_msApprox64 P.mat P.tr (cX P n1) (cX P (blkSize P d μ)) K (fun k => η * Tco P L B κ k) hin s

lemma ms_mask_le {w K : ℕ} (c : Fin P.C) (G1 G2 : Fin w → Fin K → ℝ) (s : Fin K) :
    Stab.ms (fun i => (fun t : Fin K => if P.outC t = c then G1 i t else 0) s
      - (fun t : Fin K => if P.outC t = c then G2 i t else 0) s) ≤ Stab.ms (fun i => G1 i s - G2 i s) := by
  unfold Stab.ms
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg w)
  by_cases h : P.outC s = c
  · simp [h]
  · simp [h]
    positivity

/-- The class averages of the two programs differ by at most this, from the closeness of the columns. -/
lemma cAvg_close_det (H : RealSetup P d μ n1 κ η) {K : ℕ} (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) {Bf Lf : ℝ}
    (hBf : 0 ≤ Bf) (hLf : 0 ≤ Lf) (hb : ∀ u, |f u| ≤ Bf) (hl : ∀ u v, |f u - f v| ≤ Lf * ‖u - v‖) {w : ℕ}
    (hw : 0 < w) (h1 : ∀ c, κ * w ≤ n1 w c) (h2 : ∀ c, κ * w ≤ ((μ w * d c : ℕ) : ℝ))
    (h3 : ∀ c, |(n1 w c : ℝ) - (μ w * d c : ℕ)| ≤ η * w) (Ws : Idx P.M w → ℝ) :
    |cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f
        - cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f|
      ≤ 3 * Bf * η / κ + Lf * Real.sqrt ((∑ s : Fin K, Stab.ms (fun i =>
          gvarsT P.mat P.tr (cX P n1) w K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)) / κ) := by
  have hκ := H.κ_pos
  have hη := H.η_nonneg
  have hw' : (0 : ℝ) < w := by exact_mod_cast hw
  rw [cAvg_eq_gvarsT P n1 (H.le1w w) Ws K c f, cAvg_eq_gvarsT P (blkSize P d μ) (H.le2w w) Ws K c f]
  have e1 : (∑ i : Fin (n1 w c), f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P n1) w K Ws ⟨i, lt_of_lt_of_le i.2 (H.le1w w c)⟩ t else 0))
      = ∑ j : Fin w, if (j : ℕ) < n1 w c then f (fun t : Fin K => if P.outC t = c then
        gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0) else 0 :=
    (sum_fin_lt (H.le1w w c) (fun j => f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0))).symm
  have e2 : (∑ i : Fin (blkSize P d μ w c), f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws ⟨i, lt_of_lt_of_le i.2 (H.le2w w c)⟩ t else 0))
      = ∑ j : Fin w, if (j : ℕ) < blkSize P d μ w c then f (fun t : Fin K => if P.outC t = c then
        gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0) else 0 :=
    (sum_fin_lt (H.le2w w c) (fun j => f (fun t : Fin K => if P.outC t = c then
      gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0))).symm
  rw [e1, e2]
  have hq : κ * w ≤ ((min (n1 w c) (blkSize P d μ w c) : ℕ) : ℝ) := by
    rcases le_total (n1 w c) (blkSize P d μ w c) with h | h
    · rw [min_eq_left h]; exact h1 c
    · rw [min_eq_right h]; exact h2 c
  have hmain := avg_det f hBf hLf hκ hb hl
    (fun j => fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P n1) w K Ws j t else 0)
    (fun j => fun t : Fin K => if P.outC t = c then gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws j t else 0)
    (H.le1w w c) hq (by positivity)
  refine hmain.trans (add_le_add ?_ ?_)
  · rw [div_le_div_iff₀ (lt_of_lt_of_le (by positivity) hq) hκ]
    have a := mul_le_mul_of_nonneg_left (h3 c) (by positivity : 0 ≤ 3 * Bf * κ)
    have b := mul_le_mul_of_nonneg_left hq (by positivity : 0 ≤ 3 * Bf * η)
    calc 3 * Bf * |(n1 w c : ℝ) - (blkSize P d μ w c : ℕ)| * κ = 3 * Bf * κ * |(n1 w c : ℝ) - (μ w * d c : ℕ)| := by
          simp only [blkSize]; ring
      _ ≤ 3 * Bf * κ * (η * w) := a
      _ = 3 * Bf * η * (κ * w) := by ring
      _ ≤ _ := b
  · refine mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt ?_) hLf
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun s _ => ms_mask_le c _ _ s) hκ.le

lemma lip_abs {K : ℕ} {f : (Fin K → ℝ) → ℝ} {Lf : NNReal} (hf : LipschitzWith Lf f) (u v : Fin K → ℝ) :
    |f u - f v| ≤ (Lf : ℝ) * ‖u - v‖ := by
  have := hf.dist_le_mul u v
  rwa [Real.dist_eq, dist_eq_norm] at this

lemma pl_of_lip {K : ℕ} {f : (Fin K → ℝ) → ℝ} {Lf : NNReal} (hf : LipschitzWith Lf f) :
    PseudoLipschitz f (Lf : ℝ) 1 := by
  intro u v
  refine (lip_abs hf u v).trans ?_
  rw [pow_one]
  have : (1 : ℝ) ≤ 1 + ‖u‖ + ‖v‖ := by linarith [norm_nonneg u, norm_nonneg v]
  have h0 : 0 ≤ (Lf : ℝ) * ‖u - v‖ := mul_nonneg Lf.2 (norm_nonneg _)
  nlinarith

variable {D : ℕ} (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

include hD hdD in
/-- The block master theorem at square width w (the sizes only need the two `RealSetup` facts about the block part). -/
lemma cvp_block_real (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (H : RealSetup P d μ n1 κ η) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ)
    (hf : PseudoLipschitz f L 1) :
    CvP (fun w => matsLaw P.M w)
      (fun w Ws => cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f)
      (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
  have h : CvP (fun w => cLaw P (blkSize P d μ w)) (fun w W => cAvg P (blkSize P d μ w) W K c f)
      (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)) := by
    intro ε hε
    have h2 := (cAvg_tendsto_blockLimit P d hD hdD hφ K c f L hf ε hε).comp H.hμ
    simp only [Function.comp_def] at h2
    exact h2
  have hmeas : ∀ w, Measurable (cRestrict P (blkSize P d μ w) (H.le2w w)) := fun w =>
    measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hmap : ∀ w, (matsLaw P.M w).map (cRestrict P (blkSize P d μ w) (H.le2w w)) = cLaw P (blkSize P d μ w) :=
    fun w => cLaw_restrict P (blkSize P d μ w) (H.le2w w)
  have := CvP.transport (Ω := fun w => CIdx P (blkSize P d μ w) → ℝ) (μ := fun w => cLaw P (blkSize P d μ w))
    (Ω' := fun w => Idx P.M w → ℝ) (μ' := fun w => matsLaw P.M w)
    (f := fun w => cRestrict P (blkSize P d μ w) (H.le2w w)) hmeas hmap h
  intro ε hε
  exact this ε hε

include hD hdD in
/-- **The class average of the class program is within Θ(η) of the block limit, in probability.** -/
theorem avg_prob (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (L : ℕ → NNReal)
    (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ) (hB : ∀ k u, |P.φ k u| ≤ B k)
    (H : RealSetup P d μ n1 κ η) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (Lf : NNReal)
    (hf : LipschitzWith Lf f) (Bf : ℝ) (hfb : ∀ u, |f u| ≤ Bf) (ε' : ℝ) (hε' : 0 < ε') :
    Tendsto (fun w => matsLaw P.M w {Ws | 3 * Bf * η / κ + Lf * Real.sqrt ((∑ s : Fin K,
        64 * (η * Tco P L B κ s)) / κ) + ε' ≤ |cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f
          - blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)|}) atTop (𝓝 0) := by
  have hκ := H.κ_pos
  have hBf : 0 ≤ Bf := (abs_nonneg _).trans (hfb 0)
  set x0 : ℝ := ∑ s : Fin K, 64 * (η * Tco P L B κ s) with hx0
  set ℓ := blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f) with hℓ
  have hcont : Continuous (fun x : ℝ => (Lf : ℝ) * Real.sqrt (x / κ)) :=
    continuous_const.mul (Real.continuous_sqrt.comp (continuous_id.div_const κ))
  obtain ⟨δ, hδ, hδ'⟩ := Metric.continuousAt_iff.1 (hcont.continuousAt (x := x0)) (ε' / 4) (by positivity)
  set ε₁ : ℝ := δ / (2 * (K + 1)) with hε₁
  have hε₁pos : 0 < ε₁ := by positivity
  have hsum : Tendsto (fun n => ∑ s : Fin K, matsLaw P.M n {Ws | 64 * (η * Tco P L B κ s) + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) n K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) n K Ws i s)})
      atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin K)) fun s _ => gvar_approx L hL B hB H K s ε₁ hε₁pos
  have hblk := cvp_block_real hD hdD hφ H K c f _ (pl_of_lip hf) (ε' / 2) (half_pos hε')
  have hup := hsum.add hblk
  rw [zero_add] at hup
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [H.lower1, H.lower2, H.close, eventually_gt_atTop 0] with w h1 h2 h3 hw
  refine (measure_mono (t := (⋃ s : Fin K, {Ws | 64 * (η * Tco P L B κ s) + ε₁ ≤ Stab.ms (fun i =>
      gvarsT P.mat P.tr (cX P n1) w K Ws i s - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)})
      ∪ {Ws | ε' / 2 ≤ |cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f - ℓ|})
    ?_).trans ((measure_union_le _ _).trans (add_le_add (measure_iUnion_fintype_le _ _) le_rfl))
  intro Ws hWs
  simp only [Set.mem_ofPred_eq] at hWs
  by_contra hcon
  simp only [Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_le] at hcon
  obtain ⟨hcol, hblk2⟩ := hcon
  have hS : (∑ s : Fin K, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w K Ws i s
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)) ≤ x0 + K * ε₁ := by
    have := Finset.sum_le_sum fun s (_ : s ∈ Finset.univ) => (hcol s).le
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at this
    exact this
  have hKε : (K : ℝ) * ε₁ < δ := by
    rw [hε₁]
    have : (0 : ℝ) < K + 1 := by positivity
    rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
    nlinarith [Nat.cast_nonneg (α := ℝ) K]
  have hg := hδ' (x := x0 + K * ε₁) (by
    rw [Real.dist_eq]
    simpa [abs_of_nonneg (mul_nonneg (Nat.cast_nonneg K) hε₁pos.le)] using hKε)
  rw [Real.dist_eq] at hg
  have hgS : (Lf : ℝ) * Real.sqrt ((∑ s : Fin K, Stab.ms (fun i => gvarsT P.mat P.tr (cX P n1) w K Ws i s
      - gvarsT P.mat P.tr (cX P (blkSize P d μ)) w K Ws i s)) / κ)
      ≤ (Lf : ℝ) * Real.sqrt ((x0 + K * ε₁) / κ) :=
    mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (div_le_div_of_nonneg_right hS hκ.le)) Lf.2
  have hdet := cAvg_close_det H c f (Bf := Bf) (Lf := (Lf : ℝ)) hBf Lf.2 hfb (lip_abs hf) hw h1 h2 h3 Ws
  have hg2 := (abs_lt.1 hg).2
  have hz : |cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f
      - cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f| < 3 * Bf * η / κ
        + (Lf : ℝ) * Real.sqrt (x0 / κ) + ε' / 4 := by linarith
  have htri := abs_sub_le (cAvg P (n1 w) (cRestrict P (n1 w) (H.le1w w) Ws) K c f)
    (cAvg P (blkSize P d μ w) (cRestrict P (blkSize P d μ w) (H.le2w w) Ws) K c f) ℓ
  linarith

end Quant

/-! ### Two approximate limits in probability are close -/

section Gap

/-- If a random variable is within radius ra of la and within rb of lb with probability → 1 (for every slack),
    then |la - lb| ≤ ra + rb. -/
lemma gap_le {Ω : ℕ → Type*} [∀ N, MeasurableSpace (Ω N)] (μ : ∀ N, Measure (Ω N))
    [∀ N, IsProbabilityMeasure (μ N)] (A : ∀ N, Ω N → ℝ) {la lb ra rb : ℝ}
    (ha : ∀ ε > 0, Tendsto (fun N => μ N {ω | ra + ε ≤ |A N ω - la|}) atTop (𝓝 0))
    (hb : ∀ ε > 0, Tendsto (fun N => μ N {ω | rb + ε ≤ |A N ω - lb|}) atTop (𝓝 0)) :
    |la - lb| ≤ ra + rb := by
  by_contra hne
  rw [not_le] at hne
  set ε := (|la - lb| - ra - rb) / 3 with hε
  have hpos : 0 < ε := by rw [hε]; linarith
  have hlt : ∀ᶠ m in atTop, μ m {ω | ra + ε ≤ |A m ω - la|} < 1 / 2 :=
    (ha ε hpos).eventually (gt_mem_nhds (by norm_num))
  have hlt' : ∀ᶠ m in atTop, μ m {ω | rb + ε ≤ |A m ω - lb|} < 1 / 2 :=
    (hb ε hpos).eventually (gt_mem_nhds (by norm_num))
  obtain ⟨m, hm1, hm2⟩ := (hlt.and hlt').exists
  have hcover : (Set.univ : Set (Ω m)) ⊆ {ω | ra + ε ≤ |A m ω - la|} ∪ {ω | rb + ε ≤ |A m ω - lb|} := by
    intro ω _
    by_contra hω
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hω
    have : |la - lb| < ra + rb + 2 * ε := by
      calc |la - lb| = |(A m ω - lb) - (A m ω - la)| := by ring_nf
        _ ≤ |A m ω - lb| + |A m ω - la| := abs_sub _ _
        _ < (rb + ε) + (ra + ε) := add_lt_add hω.2 hω.1
        _ = ra + rb + 2 * ε := by ring
    rw [hε] at this
    linarith
  have h1 : (1 : ENNReal) ≤ μ m {ω | ra + ε ≤ |A m ω - la|} + μ m {ω | rb + ε ≤ |A m ω - lb|} := by
    calc (1 : ENNReal) = μ m Set.univ := (measure_univ).symm
      _ ≤ μ m ({ω | ra + ε ≤ |A m ω - la|} ∪ {ω | rb + ε ≤ |A m ω - lb|}) := measure_mono hcover
      _ ≤ _ := measure_union_le _ _
  have h2 := ENNReal.add_lt_add hm1 hm2
  rw [ENNReal.add_halves 1] at h2
  exact absurd h1 (not_le.2 h2)

end Gap

/-! ### The modulus Ψ -/

section Modulus

variable (P : CSpec)

lemma Upre_nonneg (A E : ℕ → ℝ) (hA : ∀ k, 0 ≤ A k) (hE : ∀ k, 0 ≤ E k) (k : ℕ) : 0 ≤ Upre A E k := by
  induction k with
  | zero => simp [Upre]
  | succ k ih => simp only [Upre]; have := hA k; have := hE k; positivity

lemma Tco_nonneg (L : ℕ → NNReal) (B : ℕ → ℝ) {κ : ℝ} (hκ : 0 < κ) (k : ℕ) : 0 ≤ Tco P L B κ k := by
  have hA : ∀ k, 0 ≤ Aco P L κ k := fun k => div_nonneg (by positivity) hκ.le
  have hE : ∀ k, 0 ≤ Eco P B κ k := fun k => by unfold Eco; positivity
  unfold Tco
  have := Upre_nonneg (Aco P L κ) (Eco P B κ) hA hE k
  have := hA k
  have := hE k
  positivity

/-- The radius Θ(η) of `avg_prob`. -/
def Psi (L : ℕ → NNReal) (B : ℕ → ℝ) (κ Bf : ℝ) (Lf : NNReal) (K : ℕ) (η : ℝ) : ℝ :=
  3 * Bf * η / κ + Lf * Real.sqrt ((∑ s : Fin K, 64 * (η * Tco P L B κ s)) / κ)

lemma Psi_zero (L : ℕ → NNReal) (B : ℕ → ℝ) (κ Bf : ℝ) (Lf : NNReal) (K : ℕ) :
    Psi P L B κ Bf Lf K 0 = 0 := by
  simp [Psi]

lemma Psi_continuous (L : ℕ → NNReal) (B : ℕ → ℝ) (κ Bf : ℝ) (Lf : NNReal) (K : ℕ) :
    Continuous (Psi P L B κ Bf Lf K) := by
  unfold Psi
  fun_prop

lemma Psi_mono (L : ℕ → NNReal) (B : ℕ → ℝ) {κ Bf : ℝ} (hκ : 0 < κ) (hBf : 0 ≤ Bf) (Lf : NNReal) (K : ℕ)
    {η η' : ℝ} (hη : η ≤ η') : Psi P L B κ Bf Lf K η ≤ Psi P L B κ Bf Lf K η' := by
  unfold Psi
  refine add_le_add (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hη (by positivity)) hκ.le) ?_
  refine mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (div_le_div_of_nonneg_right ?_ hκ.le)) Lf.2
  exact Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_right hη (Tco_nonneg P L B hκ s)) (by norm_num)

end Modulus

/-! ### Concrete sizes -/

section Concrete

variable (P : CSpec)

lemma cLaw_event_eq (hφm : ∀ k, Measurable (P.φ k)) {w : ℕ} (nn : Fin P.C → ℕ) (hn : ∀ c, nn c ≤ w) {K : ℕ}
    (c : Fin P.C) {f : (Fin K → ℝ) → ℝ} (hf : Continuous f) (r ℓ : ℝ) :
    matsLaw P.M w {Ws | r ≤ |cAvg P nn (cRestrict P nn hn Ws) K c f - ℓ|}
      = cLaw P nn {W | r ≤ |cAvg P nn W K c f - ℓ|} := by
  have hmeas : Measurable (cRestrict P nn hn) := measurable_pi_iff.2 fun x => measurable_pi_apply _
  have hset : MeasurableSet {W : CIdx P nn → ℝ | r ≤ |cAvg P nn W K c f - ℓ|} :=
    measurableSet_le measurable_const (continuous_abs.measurable.comp
      ((measurable_cAvg P hφm nn K c hf).sub measurable_const))
  rw [← cLaw_restrict P nn hn, Measure.map_apply hmeas hset]
  rfl

/-- The ratios n(w / K0)_c / w, eventually min'ed with w, tend to ρ_c / K0. -/
lemma tendsto_n1 {n : ℕ → Fin P.C → ℕ} {ρ : Fin P.C → ℝ} (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c)))
    {K0 : ℕ} (hK0 : 0 < K0) (hρK : ∀ c, ρ c < K0) (c : Fin P.C) :
    Tendsto (fun w => ((min (n (w / K0) c) w : ℕ) : ℝ) / w) atTop (𝓝 (ρ c / K0)) := by
  have hN : Tendsto (fun w : ℕ => w / K0) atTop atTop := Nat.tendsto_div_const_atTop hK0.ne'
  have hfl := tendsto_floor_div hK0
  have h1 : Tendsto (fun w : ℕ => (n (w / K0) c : ℝ) / w) atTop (𝓝 (ρ c / K0)) := by
    have := ((hn c).comp hN).mul hfl
    rw [show ρ c * (1 / (K0 : ℝ)) = ρ c / K0 by ring] at this
    refine this.congr' ?_
    filter_upwards [hN.eventually_gt_atTop 0] with w hw
    have : ((w / K0 : ℕ) : ℝ) ≠ 0 := by exact_mod_cast hw.ne'
    simp only [Function.comp]
    field_simp
  have hlt : ∀ᶠ w : ℕ in atTop, (n (w / K0) c : ℝ) / w < 1 :=
    h1.eventually (gt_mem_nhds (by rw [div_lt_one (by exact_mod_cast hK0)]; exact hρK c))
  refine h1.congr' ?_
  filter_upwards [hlt, eventually_gt_atTop 0] with w h hw
  have hw' : (0 : ℝ) < w := by exact_mod_cast hw
  have : n (w / K0) c ≤ w := by
    have := (div_lt_one hw').1 h
    exact_mod_cast this.le
  rw [min_eq_left this]

lemma tendsto_blk {K0 q : ℕ} (hKq : 0 < K0 * q) (dc : ℕ) :
    Tendsto (fun w : ℕ => (((w / (K0 * q)) * dc : ℕ) : ℝ) / w) atTop (𝓝 ((dc : ℝ) / (K0 * q : ℕ))) := by
  have := (tendsto_floor_div hKq).mul_const (dc : ℝ)
  rw [show 1 / ((K0 * q : ℕ) : ℝ) * dc = (dc : ℝ) / (K0 * q : ℕ) by ring] at this
  refine this.congr fun w => ?_
  push_cast
  ring

variable {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)

include hD hdD in
/-- **The class average of the class program, at class sizes n(N) with n_c / N → ρ_c, is within Ψ(δ / K0) of the
    limit of the block program of any rational point d / q within δ of ρ** (for the radius ρ0 / (4 K0) of sizes). -/
theorem real_Q (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (L : ℕ → NNReal)
    (hL : ∀ k, LipschitzWith (L k) (P.φ k)) (B : ℕ → ℝ) (hB : ∀ k u, |P.φ k u| ≤ B k)
    (n : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c)))
    {ρ0 : ℝ} (hρ0 : 0 < ρ0) (hρ0c : ∀ c, ρ0 ≤ ρ c) {K0 : ℕ} (hK0 : 0 < K0) (hρK : ∀ c, ρ c < K0)
    (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (Lf : NNReal) (hf : LipschitzWith Lf f) (Bf : ℝ)
    (hfb : ∀ u, |f u| ≤ Bf) {q : ℕ} (hq : 0 < q) (hdq : ∀ c, d c ≤ K0 * q) {δ : ℝ}
    (hδ : δ ≤ ρ0 / 2) (hdev : ∀ c, |ρ c - d c / q| < δ) (ε' : ℝ) (hε' : 0 < ε') :
    Tendsto (fun N => ClsDev P K c f (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f))
      (Psi P L B (ρ0 / (4 * K0)) Bf Lf K (δ / K0) + ε') (n N)) atTop (𝓝 0) := by
  have hK0r : (0 : ℝ) < K0 := by exact_mod_cast hK0
  have hqr : (0 : ℝ) < q := by exact_mod_cast hq
  set κ : ℝ := ρ0 / (4 * K0) with hκdef
  have hκ : 0 < κ := by positivity
  have hη : 0 ≤ δ / K0 := div_nonneg ((abs_nonneg _).trans (hdev c).le) hK0r.le
  have hφm : ∀ k, Measurable (P.φ k) := fun k => by
    obtain ⟨L, hL⟩ := hφ k
    exact hL.continuous.measurable
  have hKq : 0 < K0 * q := Nat.mul_pos hK0 hq
  set μ : ℕ → ℕ := fun w => w / (K0 * q) with hμ
  set n1 : ℕ → Fin P.C → ℕ := fun w c => min (n (w / K0) c) w with hn1
  have hr1 : ∀ c, Tendsto (fun w => ((n1 w c : ℕ) : ℝ) / w) atTop (𝓝 (ρ c / K0)) := fun c =>
    tendsto_n1 P hn hK0 hρK c
  have hr2 : ∀ c, Tendsto (fun w => (((μ w * d c : ℕ)) : ℝ) / w) atTop (𝓝 ((d c : ℝ) / (K0 * q : ℕ))) :=
    fun c => tendsto_blk hKq (d c)
  have hdq' : ∀ c, (d c : ℝ) / (K0 * q : ℕ) = (d c / q) / K0 := fun c => by push_cast; field_simp
  have hset : RealSetup P d μ n1 κ (δ / K0) := by
    refine ⟨fun w c => min_le_right _ _, fun w c => ?_, Nat.tendsto_div_const_atTop hKq.ne', hκ, hη, ?_, ?_, ?_⟩
    · show w / (K0 * q) * d c ≤ w
      exact (Nat.mul_le_mul_left _ (hdq c)).trans (Nat.div_mul_le_self _ _)
    · have : ∀ c, ∀ᶠ w : ℕ in atTop, κ < ((n1 w c : ℕ) : ℝ) / w := fun c =>
        (hr1 c).eventually (lt_mem_nhds (by
          rw [hκdef, lt_div_iff₀ hK0r]
          have := hρ0c c
          have : ρ0 / (4 * K0) * K0 = ρ0 / 4 := by field_simp
          linarith))
      filter_upwards [Filter.eventually_all.2 this, eventually_gt_atTop 0] with w h hw c
      have hw' : (0 : ℝ) < w := by exact_mod_cast hw
      exact ((lt_div_iff₀ hw').1 (h c)).le
    · have : ∀ c, ∀ᶠ w : ℕ in atTop, κ < (((μ w * d c : ℕ)) : ℝ) / w := fun c =>
        (hr2 c).eventually (lt_mem_nhds (by
          rw [hdq', hκdef, div_lt_div_iff₀ (by positivity) hK0r]
          have h1 := (abs_lt.1 (hdev c)).2
          have h2 : ρ0 / 2 ≤ (d c : ℝ) / q := by linarith [hρ0c c]
          nlinarith))
      filter_upwards [Filter.eventually_all.2 this, eventually_gt_atTop 0] with w h hw c
      have hw' : (0 : ℝ) < w := by exact_mod_cast hw
      exact ((lt_div_iff₀ hw').1 (h c)).le
    · have : ∀ c, ∀ᶠ w : ℕ in atTop, |((n1 w c : ℕ) : ℝ) / w - (((μ w * d c : ℕ)) : ℝ) / w| < δ / K0 := fun c => by
        have hl := ((hr1 c).sub (hr2 c)).abs
        refine hl.eventually (gt_mem_nhds ?_)
        rw [hdq', ← sub_div, abs_div, abs_of_pos hK0r, div_lt_div_iff_of_pos_right hK0r]
        exact hdev c
      filter_upwards [Filter.eventually_all.2 this, eventually_gt_atTop 0] with w h hw c
      have hw' : (0 : ℝ) < w := by exact_mod_cast hw
      have := (h c).le
      rw [← sub_div, abs_div, abs_of_pos hw', div_le_iff₀ hw'] at this
      exact this
  have hcont : Continuous f := hf.continuous
  have hav := avg_prob hD hdD hφ L hL B hB hset K c f Lf hf Bf hfb ε' hε'
  have h2 : Tendsto (fun w => ClsDev P K c f (blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f))
      (Psi P L B κ Bf Lf K (δ / K0) + ε') (n1 w)) atTop (𝓝 0) := by
    refine hav.congr fun w => ?_
    exact (cLaw_event_eq P hφm (n1 w) (hset.le1w w) c hcont _ _).symm.symm ▸ rfl
  have hmul : Tendsto (fun N : ℕ => K0 * N) atTop atTop := tendsto_id.const_mul_atTop' hK0
  refine (h2.comp hmul).congr' ?_
  have hle : ∀ c, ∀ᶠ N : ℕ in atTop, n N c ≤ K0 * N := fun c => by
    filter_upwards [(hn c).eventually (gt_mem_nhds (hρK c)), eventually_gt_atTop 0] with N h hN
    have hN' : (0 : ℝ) < N := by exact_mod_cast hN
    have := (div_lt_iff₀ hN').1 h
    exact_mod_cast this.le
  filter_upwards [Filter.eventually_all.2 hle] with N h
  have : n1 (K0 * N) = n N := by
    funext c'
    simp only [hn1, Nat.mul_div_cancel_left _ hK0]
    exact min_eq_left (h c')
  simp only [Function.comp, this]

end Concrete

/-! ### The theorem -/

section Final

lemma cLaw_prob (P : CSpec) (n : Fin P.C → ℕ) : IsProbabilityMeasure (cLaw P n) := by
  unfold cLaw
  infer_instance

/-- A rational point d / q within δ of ρ, with block size bound D. -/
structure Appr (P : CSpec) (ρ : Fin P.C → ℝ) (ρ0 : ℝ) (K0 : ℕ) where
  d : Fin P.C → ℕ
  D : ℕ
  hD : 0 < D
  hdD : ∀ c, d c ≤ D
  q : ℕ
  hq : 0 < q
  hdq : ∀ c, d c ≤ K0 * q
  δ : ℝ
  hδ : δ ≤ ρ0 / 2
  hdev : ∀ c, |ρ c - d c / q| < δ

/-- **Transfer to real class ratios** (bounded Lipschitz nonlinearities, bounded Lipschitz test functions). For class
    sizes with n_c(N) / N → ρ_c > 0 (any reals) the class-c average converges in probability to a deterministic L, and
    L is the limit of the block limits of every rational approximation d_c(j) / q(j) → ρ_c. -/
theorem class_ray_transfer_real (P : CSpec) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (hφb : ∀ k, ∃ B : ℝ, ∀ u, |P.φ k u| ≤ B) (n : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c))) (K : ℕ) (c : Fin P.C)
    (f : (Fin K → ℝ) → ℝ) (Lf : NNReal) (hf : LipschitzWith Lf f) (hfb : ∃ B : ℝ, ∀ u, |f u| ≤ B) :
    ∃ L : ℝ, (∀ ε : ℝ, 0 < ε →
        Tendsto (fun N => cLaw P (n N) {W | ε ≤ |cAvg P (n N) W K c f - L|}) atTop (𝓝 0)) ∧
      ∀ (D : ℕ → ℕ) (d : ℕ → Fin P.C → ℕ) (q : ℕ → ℕ) (hD : ∀ j, 0 < D j) (hdD : ∀ j c, d j c ≤ D j),
        (∀ c, Tendsto (fun j => (d j c : ℝ) / q j) atTop (𝓝 (ρ c))) →
        Tendsto (fun j => blockLimit (toBlock P (d j) (hD j) (hdD j)) K (classTest P (d j) (hdD j) c f))
          atTop (𝓝 L) := by
  classical
  choose L hL using hφ
  choose B hB using hφb
  obtain ⟨Bf, hBf⟩ := hfb
  have : Nonempty (Fin P.C) := ⟨c⟩
  obtain ⟨c0, hc0⟩ := Finite.exists_min ρ
  obtain ⟨c1, hc1⟩ := Finite.exists_max ρ
  set ρ0 := ρ c0 with hρ0def
  have hρ0 : 0 < ρ0 := hρ c0
  have hρ0c : ∀ c, ρ0 ≤ ρ c := hc0
  set K0 : ℕ := ⌈ρ c1⌉₊ + 2 with hK0def
  have hK0 : 0 < K0 := by omega
  have hK0r : (0 : ℝ) < K0 := by exact_mod_cast hK0
  have hρK : ∀ c, ρ c + 1 ≤ K0 := fun c => by
    have h1 := Nat.le_ceil (ρ c1)
    have h2 := hc1 c
    rw [hK0def]
    push_cast
    linarith
  set κ : ℝ := ρ0 / (4 * K0) with hκdef
  have hκ : 0 < κ := by positivity
  have hBf0 : 0 ≤ Bf := (abs_nonneg _).trans (hBf 0)
  set Ψ : ℝ → ℝ := fun δ => Psi P L B κ Bf Lf K (δ / K0) with hΨ
  have hΨ0 : Ψ 0 = 0 := by simp [hΨ, Psi_zero]
  have hΨc : Continuous Ψ := (Psi_continuous P L B κ Bf Lf K).comp (continuous_id.div_const _)
  have hΨm : Monotone Ψ := fun a b hab => Psi_mono P L B hκ hBf0 Lf K (div_le_div_of_nonneg_right hab hK0r.le)
  have hφ' : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k) := fun k => ⟨L k, hL k⟩
  have hρK' : ∀ c, ρ c < K0 := fun c => by linarith [hρK c]
  have : ∀ N, IsProbabilityMeasure (cLaw P (n N)) := fun N => cLaw_prob P (n N)
  let ℓ : Appr P ρ ρ0 K0 → ℝ := fun a => blockLimit (toBlock P a.d a.hD a.hdD) K (classTest P a.d a.hdD c f)
  have hQ : ∀ (a : Appr P ρ ρ0 K0) (ε' : ℝ), 0 < ε' →
      Tendsto (fun N => cLaw P (n N) {W | Ψ a.δ + ε' ≤ |cAvg P (n N) W K c f - ℓ a|}) atTop (𝓝 0) :=
    fun a ε' hε' => real_Q P a.d a.hD a.hdD hφ' L hL B hB n ρ hn hρ0 hρ0c hK0 hρK' K c f Lf hf Bf hBf a.hq a.hdq
      a.hδ a.hdev ε' hε'
  have gap : ∀ a b : Appr P ρ ρ0 K0, |ℓ a - ℓ b| ≤ Ψ a.δ + Ψ b.δ := fun a b =>
    gap_le (fun N => cLaw P (n N)) (fun N W => cAvg P (n N) W K c f) (hQ a) (hQ b)
  -- the reference approximants d_j c = ⌊ρ_c m⌋ + 1, q_j = m = j + J + 1, δ_j = 2 / m
  set J : ℕ := ⌈4 / ρ0⌉₊ with hJ
  have hex : ∀ j : ℕ, ∃ a : Appr P ρ ρ0 K0, a.δ = 2 / ((j + J + 1 : ℕ) : ℝ) := by
    intro j
    set m : ℕ := j + J + 1 with hm
    have hmpos : 0 < m := by omega
    have hmr : (0 : ℝ) < m := by exact_mod_cast hmpos
    have hρm : ∀ c, 0 ≤ ρ c * m := fun c => by have := hρ c; positivity
    have hfl1 : ∀ c, ((⌊ρ c * m⌋₊ : ℕ) : ℝ) ≤ ρ c * m := fun c => Nat.floor_le (hρm c)
    have hfl2 : ∀ c, ρ c * m < ((⌊ρ c * m⌋₊ : ℕ) : ℝ) + 1 := fun c => Nat.lt_floor_add_one _
    have hbig : 4 / ρ0 ≤ m := by
      have := Nat.le_ceil (4 / ρ0)
      have h2 : (J : ℝ) ≤ m := by rw [hm]; push_cast; linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
      exact this.trans h2
    refine ⟨⟨fun c => ⌊ρ c * m⌋₊ + 1, Finset.univ.sup (fun c => ⌊ρ c * m⌋₊ + 1),
      lt_of_lt_of_le (Nat.succ_pos _) (Finset.le_sup (f := fun c => ⌊ρ c * m⌋₊ + 1) (Finset.mem_univ c)),
      fun c => Finset.le_sup (f := fun c => ⌊ρ c * m⌋₊ + 1) (Finset.mem_univ c), m, hmpos, fun c => ?_,
      2 / m, ?_, fun c => ?_⟩, rfl⟩
    · have h1 : ((⌊ρ c * m⌋₊ + 1 : ℕ) : ℝ) ≤ K0 * m := by
        push_cast
        have h3 := mul_le_mul_of_nonneg_right (hρK c) hmr.le
        have h4 : (1 : ℝ) ≤ m := by exact_mod_cast hmpos
        linarith [hfl1 c]
      exact_mod_cast h1
    · rw [div_le_div_iff₀ hmr (by norm_num)]
      have := (div_le_iff₀ hρ0).1 hbig
      linarith
    · have h1 : ρ c < ((⌊ρ c * m⌋₊ + 1 : ℕ) : ℝ) / m := by
        rw [lt_div_iff₀ hmr]
        push_cast
        linarith [hfl2 c]
      have h2 : ((⌊ρ c * m⌋₊ + 1 : ℕ) : ℝ) / m ≤ ρ c + 1 / m := by
        rw [div_le_iff₀ hmr]
        push_cast
        have : (ρ c + 1 / m) * m = ρ c * m + 1 := by field_simp
        linarith [hfl1 c]
      rw [abs_sub_comm, abs_of_pos (by linarith)]
      have : 1 / (m : ℝ) < 2 / m := by gcongr; norm_num
      linarith
  choose ref href using hex
  have hδlim : Tendsto (fun j => (ref j).δ) atTop (𝓝 0) := by
    simp only [href]
    refine tendsto_const_nhds.div_atTop ?_
    exact tendsto_natCast_atTop_atTop.comp (tendsto_atTop_mono (fun j => by show j ≤ j + J + 1; omega) tendsto_id)
  have hδanti : ∀ i j, i ≤ j → (ref j).δ ≤ (ref i).δ := fun i j hij => by
    rw [href, href]
    have : (0 : ℝ) < ((i + J + 1 : ℕ) : ℝ) := by positivity
    exact div_le_div_of_nonneg_left (by norm_num) this (by exact_mod_cast (by omega : i + J + 1 ≤ j + J + 1))
  have hΨlim : Tendsto (fun j => Ψ (ref j).δ) atTop (𝓝 0) := by
    have := (hΨc.tendsto 0).comp hδlim
    rwa [hΨ0] at this
  have hcau : CauchySeq (fun j => ℓ (ref j)) := by
    refine cauchySeq_of_le_tendsto_0 (fun N => 2 * Ψ (ref N).δ) (fun i j N hi hj => ?_) (by simpa using hΨlim.const_mul 2)
    rw [Real.dist_eq]
    refine (gap (ref i) (ref j)).trans ?_
    have := hΨm (hδanti N i hi)
    have := hΨm (hδanti N j hj)
    linarith
  obtain ⟨Ls, hLs⟩ := cauchySeq_tendsto_of_complete hcau
  have hbL : ∀ b : Appr P ρ ρ0 K0, |ℓ b - Ls| ≤ Ψ b.δ := fun b => by
    have h1 : Tendsto (fun j => |ℓ b - ℓ (ref j)|) atTop (𝓝 |ℓ b - Ls|) := (tendsto_const_nhds.sub hLs).abs
    have h2 : Tendsto (fun j => Ψ b.δ + Ψ (ref j).δ) atTop (𝓝 (Ψ b.δ + 0)) := tendsto_const_nhds.add hΨlim
    rw [add_zero] at h2
    exact le_of_tendsto_of_tendsto h1 h2 (Eventually.of_forall fun j => gap b (ref j))
  refine ⟨Ls, fun ε hε => ?_, fun D d q hD hdD hdr => ?_⟩
  · obtain ⟨j, hj⟩ := (hΨlim.eventually (gt_mem_nhds (by positivity : (0 : ℝ) < ε / 4))).exists
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hQ (ref j) (ε / 2) (half_pos hε))
      (fun N => zero_le) (fun N => measure_mono fun W (hW : ε ≤ |cAvg P (n N) W K c f - Ls|) => ?_)
    show Ψ (ref j).δ + ε / 2 ≤ |cAvg P (n N) W K c f - ℓ (ref j)|
    have h1 := hbL (ref j)
    have h2 := abs_sub_le (cAvg P (n N) W K c f) (ℓ (ref j)) Ls
    linarith
  · have hq0 : ∀ᶠ j in atTop, ∀ c, 0 < d j c ∧ 0 < q j ∧ d j c ≤ K0 * q j := by
      have h1 : ∀ c, ∀ᶠ j in atTop, 0 < (d j c : ℝ) / q j := fun c => (hdr c).eventually (lt_mem_nhds (hρ c))
      have h2 : ∀ c, ∀ᶠ j in atTop, (d j c : ℝ) / q j < K0 := fun c => (hdr c).eventually (gt_mem_nhds (hρK' c))
      filter_upwards [Filter.eventually_all.2 h1, Filter.eventually_all.2 h2] with j hj1 hj2 c
      have hq : 0 < q j := by
        rcases Nat.eq_zero_or_pos (q j) with h | h
        · have := hj1 c
          simp [h] at this
        · exact h
      have hqr : (0 : ℝ) < q j := by exact_mod_cast hq
      refine ⟨?_, hq, ?_⟩
      · have := (div_pos_iff_of_pos_right hqr).1 (hj1 c)
        exact_mod_cast this
      · have := ((div_lt_iff₀ hqr).1 (hj2 c)).le
        exact_mod_cast this
    set e : ℕ → ℝ := fun j => (∑ c' : Fin P.C, |ρ c' - (d j c' : ℝ) / q j|) + 1 / ((j : ℝ) + 1) with he
    have helim : Tendsto e atTop (𝓝 0) := by
      have h1 : Tendsto (fun j => ∑ c' : Fin P.C, |ρ c' - (d j c' : ℝ) / q j|) atTop (𝓝 0) := by
        simpa using tendsto_finsetSum (Finset.univ : Finset (Fin P.C)) fun c' _ =>
          ((tendsto_const_nhds (x := ρ c')).sub (hdr c')).abs
      have h2 : Tendsto (fun j : ℕ => 1 / ((j : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
      have := h1.add h2
      rw [add_zero] at this
      exact this
    have hΨe : Tendsto (fun j => Ψ (e j)) atTop (𝓝 0) := by
      have := (hΨc.tendsto 0).comp helim
      rwa [hΨ0] at this
    have hsmall : ∀ᶠ j in atTop, e j ≤ ρ0 / 2 := helim.eventually (ge_mem_nhds (by positivity))
    refine (tendsto_iff_dist_tendsto_zero.2 (squeeze_zero' (Eventually.of_forall fun j => dist_nonneg) ?_ hΨe))
    filter_upwards [hq0, hsmall] with j hj hs
    rw [Real.dist_eq]
    exact hbL ⟨d j, D j, hD j, hdD j, q j, (hj c).2.1, fun c' => (hj c').2.2, e j, hs, fun c' => by
      have h1 : |ρ c' - (d j c' : ℝ) / q j| ≤ ∑ c'' : Fin P.C, |ρ c'' - (d j c'' : ℝ) / q j| :=
        Finset.single_le_sum (f := fun c'' => |ρ c'' - (d j c'' : ℝ) / q j|) (fun _ _ => abs_nonneg _)
          (Finset.mem_univ c')
      have h2 : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
      simp only [he]
      linarith⟩

end Final

end TensorEngine.Blocks
