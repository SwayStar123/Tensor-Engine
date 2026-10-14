/- The part of `Proofs/RuleCheck/Link4.lean` with the results that use proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Attention
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.RuleCheck.Link4Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- claims.LINEAR_INIT_FORWARD on every output row, as expected mean squares: each row of W (orthogonal entries of
    second moment sd², in L²) independent of x (entries in L²) gives E ms(k W x) = k² sd² n E ms(x). -/
theorem EQ_linear_init (m nn : ℝ → ℕ) (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (hmpos : (0 : ℝ) < m N) (hnpos : (0 : ℝ) < nn N)
    (hW2 : ∀ i j, MemLp (W N i j) 2) (hX2 : ∀ j, MemLp (fun ω => X N ω j) 2)
    (horth : ∀ i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0) (hsd : ∀ i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ i, IndepFun (fun ω j => W N i j ω) (fun ω j => X N ω j)) :
    EQ Ω m (fun N ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω)) N
      = kf N ^ 2 * sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn X N) := by
  -- each output entry is in L² (a finite sum of products of independent L² variables)
  have hY2 : ∀ i, MemLp (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω) i) 2 := by
    intro i
    have hprod : ∀ j, MemLp (fun ω => W N i j ω * X N ω j) 2 := fun j =>
      memLp_two_mul_of_indep (hW2 i j) (hX2 j) ((hind i).comp
        (φ := fun y : Fin (nn N) → ℝ => y j) (ψ := fun y : Fin (nn N) → ℝ => y j) (by fun_prop) (by fun_prop))
    have hs := (memLp_finset_sum Finset.univ fun j _ => hprod j).mul_const (kf N)
    have he : (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (X N ω) i)
        = fun ω => (∑ j, W N i j ω * X N ω j) * kf N := by
      funext ω; simp [Ops.linear_apply]
    rw [he]; exact hs
  rw [EQ_eq_sum m _ N hY2, EQ_eq_sum nn X N hX2]
  have hrow : ∀ i, ∫ ω, (Ops.linear (kf N) (fun i j => W N i j ω) (X N ω) i) ^ 2
      = kf N ^ 2 * (sd N ^ 2 * ∑ j, ∫ ω, (X N ω j) ^ 2) := fun i =>
    linear_init_forward_identity_holds (m N) (nn N) (kf N) (sd N) (W N) (fun j ω => X N ω j) i (hW2 i)
      hX2 (horth i) (hsd i) (hind i)
  simp only [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- The mean square of a causal softmax row is at most e^(4M) c / T² when the attended scores differ by at most 2M
    and the row attends at least T / c of the T keys (claims.SOFTMAX_UNIFORM_INIT, third part). -/
theorem softmax_row_ms_le {T : ℕ} (q : Fin T) (s : Fin T → ℝ) (M c : ℝ)
    (hM : ∀ j k, j ≤ q → k ≤ q → s j - s k ≤ 2 * M) (hc : (T : ℝ) ≤ c * (((q : ℕ) : ℝ) + 1)) :
    Ops.meanSquare T (Ops.causalSoftmaxRow q s) * (T : ℝ) ^ 2 ≤ Real.exp (4 * M) * |c| := by
  have hTpos : (0 : ℝ) < T := by
    have : 0 < T := Fin.pos q
    exact_mod_cast this
  set Q : ℝ := ((q : ℕ) : ℝ) + 1 with hQ
  have hQpos : 0 < Q := by positivity
  have hbound := (softmax_uniform_init_identity_holds).2.2 T q s M hM
  have hent : ∀ k, Ops.causalSoftmaxRow q s k ^ 2 ≤ if k ≤ q then Real.exp (2 * M) ^ 2 / Q ^ 2 else 0 := by
    intro k
    split_ifs with hkq
    · obtain ⟨-, hhi⟩ := hbound k hkq
      have h0 : 0 ≤ Ops.causalSoftmaxRow q s k := (softmax_uniform_init_identity_holds.2.1 T q s k).1
      have h2 := pow_le_pow_left₀ h0 hhi 2
      rw [div_pow] at h2
      simpa [hQ] using h2
    · have : Ops.causalSoftmaxRow q s k = 0 := by
        rw [Ops.causalSoftmaxRow_eq]; simp [hkq]
      rw [this]; simp
  have hsum : ∑ k, Ops.causalSoftmaxRow q s k ^ 2 ≤ Real.exp (2 * M) ^ 2 / Q := by
    calc ∑ k, Ops.causalSoftmaxRow q s k ^ 2
        ≤ ∑ k : Fin T, (if k ≤ q then Real.exp (2 * M) ^ 2 / Q ^ 2 else 0) := Finset.sum_le_sum fun k _ => hent k
      _ = ((Finset.univ.filter fun k : Fin T => k ≤ q).card : ℝ) * (Real.exp (2 * M) ^ 2 / Q ^ 2) := by
          rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
      _ ≤ Q * (Real.exp (2 * M) ^ 2 / Q ^ 2) := by
          apply mul_le_mul_of_nonneg_right _ (by positivity)
          have : (Finset.univ.filter fun k : Fin T => k ≤ q) = Finset.Iic q := by ext; simp
          rw [this, Fin.card_Iic]; simp [hQ]
      _ = Real.exp (2 * M) ^ 2 / Q := by field_simp
  have hexp : Real.exp (2 * M) ^ 2 = Real.exp (4 * M) := by rw [← Real.exp_nat_mul]; ring_nf
  rw [Ops.meanSquare_eq]
  rw [div_mul_eq_mul_div, pow_two, ← mul_assoc, mul_div_assoc, div_self hTpos.ne', mul_one]
  calc (∑ k, Ops.causalSoftmaxRow q s k ^ 2) * (T : ℝ)
      ≤ Real.exp (2 * M) ^ 2 / Q * (c * Q) := mul_le_mul hsum hc hTpos.le (by positivity)
    _ = Real.exp (4 * M) * c := by rw [hexp]; field_simp
    _ ≤ Real.exp (4 * M) * |c| := mul_le_mul_of_nonneg_left (le_abs_self c) (Real.exp_pos _).le

/-- The softmax row's expected mean square with T ≥ cT N^kx keys: E ms(p) (N^kx)² ≤ e^(4M) |c| / cT². -/
theorem EQ_softmax_row_le_c {kx : Exp} (T : ℝ → ℕ) (q : ∀ N, Fin (T N)) (s : ∀ N, Ω N → Fin (T N) → ℝ) (M c : ℝ)
    (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ c * (((q N : ℕ) : ℝ) + 1)) (cT : ℝ) (hcT : 0 < cT)
    (hT : ∀ N : ℝ, 1 ≤ N → cT * N ^ val A r kx ≤ (T N : ℝ)) (N : ℝ) (hN : 1 ≤ N) :
    EQ Ω T (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) N * (N ^ val A r kx) ^ 2
      ≤ Real.exp (4 * M) * |c| / cT ^ 2 := by
  have hP : (0 : ℝ) < N ^ val A r kx := Real.rpow_pos_of_pos (by linarith) _
  have hlow := hT N hN
  have hTpos : (0 : ℝ) < T N := lt_of_lt_of_le (by positivity) hlow
  have := EQ_le_const (Ω := Ω) (m := T) (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω))
    (Real.exp (4 * M) * |c| / (T N : ℝ) ^ 2) N (fun ω => by
      rw [le_div_iff₀ (by positivity)]
      exact softmax_row_ms_le (q N) (s N ω) M c (hM N ω) (hc N))
  have hB : 0 ≤ Real.exp (4 * M) * |c| := by positivity
  calc EQ Ω T (fun N ω => Ops.causalSoftmaxRow (q N) (s N ω)) N * (N ^ val A r kx) ^ 2
      ≤ Real.exp (4 * M) * |c| / (T N : ℝ) ^ 2 * (N ^ val A r kx) ^ 2 :=
        mul_le_mul_of_nonneg_right this (by positivity)
    _ ≤ Real.exp (4 * M) * |c| / (cT * N ^ val A r kx) ^ 2 * (N ^ val A r kx) ^ 2 :=
        mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left hB (by positivity)
          (pow_le_pow_left₀ (by positivity) hlow 2)) (by positivity)
    _ = Real.exp (4 * M) * |c| / cT ^ 2 := by field_simp

end TensorEngine.Rules
