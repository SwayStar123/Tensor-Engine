/- Deterministic per-op lemmas behind the trained attention theorems (formalization round 5, area TrainedAttention).
   Everything here is about ONE realisation (fixed sizes, fixed real arrays): no probability and no independence. The
   trained theorems apply them on the event where the init matrices have their operator norms, so the bounds hold for
   every training history.

   * mean squares of sums (`ms_add2`, `ms_add3`) and of a vector scaled entrywise by a bounded vector;
   * a matrix with entries bounded by a (an optimizer step: Adam's executed direction has entries bounded by a constant
     of the betas) acts on ANY vector with ms(k W x) ≤ k² a² n² ms(x): the aligned gain n² of the model;
   * heads: a vector of size H·D read as H heads of D coordinates (`finProdFinEquiv`); `headSq x h` the squared norm of
     head h, summing to |x|²;
   * the score contraction per head: the change of κ⟨q_h, k_{s,h}⟩ when both move is at most
     3κ²(|dq_h|²|k_{s,h}|² + |q_h|²|dk_{s,h}|² + |dq_h|²|dk_{s,h}|²) (Cauchy–Schwarz within the head);
   * the softmax row's change when the scores move by d with |d_s| ≤ M: |softmax(a + d) − softmax(a)|² ≤
     4 e^{4M} p² |d|² where p bounds the base weights (elementary: no derivative);
   * attention: Cauchy–Schwarz over the keys, and Jensen for a probability row. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.OpsReal

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

/-! ### mean squares of sums -/

theorem sq_add3_le (a b c : ℝ) : (a + b + c) ^ 2 ≤ 3 * (a ^ 2 + b ^ 2 + c ^ 2) := by
  nlinarith [sq_nonneg (a - b), sq_nonneg (b - c), sq_nonneg (a - c)]

theorem sq_add2_le (a b : ℝ) : (a + b) ^ 2 ≤ 2 * (a ^ 2 + b ^ 2) := by
  nlinarith [sq_nonneg (a - b)]

theorem ms_add2 (n : ℕ) (x y : Fin n → ℝ) :
    meanSquare n (fun i => x i + y i) ≤ 2 * (meanSquare n x + meanSquare n y) := by
  simp only [meanSquare_eq]
  rw [← add_div, ← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => sq_add2_le _ _

theorem ms_add3 (n : ℕ) (x y z : Fin n → ℝ) :
    meanSquare n (fun i => x i + y i + z i) ≤ 3 * (meanSquare n x + meanSquare n y + meanSquare n z) := by
  simp only [meanSquare_eq]
  rw [← add_div, ← add_div, ← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => sq_add3_le _ _ _

theorem ms_neg (n : ℕ) (x : Fin n → ℝ) : meanSquare n (fun i => -x i) = meanSquare n x := by
  simp [meanSquare_eq]

theorem ms_sub (n : ℕ) (x y : Fin n → ℝ) :
    meanSquare n (fun i => x i - y i) ≤ 2 * (meanSquare n x + meanSquare n y) := by
  have h := ms_add2 n x (fun i => -y i)
  rw [ms_neg] at h
  simpa [sub_eq_add_neg] using h

theorem ms_zero' (n : ℕ) : meanSquare n (fun _ : Fin n => (0 : ℝ)) = 0 := by
  simp [meanSquare_eq]

/-- A vector scaled entrywise by a vector with entries at most g in absolute value. -/
theorem ms_mul_le (n : ℕ) (x w : Fin n → ℝ) (g : ℝ) (hw : ∀ i, |w i| ≤ g) :
    meanSquare n (fun i => x i * w i) ≤ g ^ 2 * meanSquare n x := by
  simp only [meanSquare_eq]
  rw [← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have h1 : w i ^ 2 ≤ g ^ 2 := by
    have := hw i
    nlinarith [abs_nonneg (w i), sq_abs (w i)]
  rw [mul_pow]
  nlinarith [sq_nonneg (x i)]

/-! ### a matrix with bounded entries acting on any vector -/

/-- (Σ_j W_ij x_j)² ≤ a² n Σ_j x_j² when every |W_ij| ≤ a. -/
theorem row_sq_le {nn : ℕ} (w x : Fin nn → ℝ) (a : ℝ) (hw : ∀ j, |w j| ≤ a) :
    (∑ j, w j * x j) ^ 2 ≤ a ^ 2 * nn * ∑ j, x j ^ 2 := by
  have h1 : |∑ j, w j * x j| ≤ a * ∑ j, |x j| := by
    calc |∑ j, w j * x j| ≤ ∑ j, |w j * x j| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, a * |x j| := Finset.sum_le_sum fun j _ => by
          rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hw j) (abs_nonneg _)
      _ = a * ∑ j, |x j| := by rw [Finset.mul_sum]
  have h2 : (∑ j, |x j|) ^ 2 ≤ (nn : ℝ) * ∑ j, |x j| ^ 2 := by
    have := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin nn))) (f := fun j => |x j|)
    simpa using this
  have h3 : (∑ j, w j * x j) ^ 2 ≤ (a * ∑ j, |x j|) ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) h1 2
  calc (∑ j, w j * x j) ^ 2 ≤ (a * ∑ j, |x j|) ^ 2 := h3
    _ = a ^ 2 * (∑ j, |x j|) ^ 2 := by ring
    _ ≤ a ^ 2 * ((nn : ℝ) * ∑ j, |x j| ^ 2) := mul_le_mul_of_nonneg_left h2 (sq_nonneg a)
    _ = a ^ 2 * nn * ∑ j, x j ^ 2 := by simp only [sq_abs]; ring

/-- **A matrix with entries bounded by a acts on any vector with the aligned gain**: ms(k W x) ≤ k² a² n² ms(x)
    (n the fan-in). No hypothesis on how x depends on W. -/
theorem ms_linear_entry {m nn : ℕ} (k a : ℝ) (W : Fin m → Fin nn → ℝ) (hW : ∀ i j, |W i j| ≤ a)
    (x : Fin nn → ℝ) :
    meanSquare m (linear k W x) ≤ k ^ 2 * a ^ 2 * (nn : ℝ) ^ 2 * meanSquare nn x := by
  rcases Nat.eq_zero_or_pos m with hm | hm
  · subst hm; simp [meanSquare_eq]
    positivity
  rcases Nat.eq_zero_or_pos nn with hn | hn
  · subst hn; simp [meanSquare_eq, linear_apply]
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hnR : (0 : ℝ) < nn := by exact_mod_cast hn
  simp only [meanSquare_eq, linear_apply]
  rw [div_le_iff₀ hmR]
  have hrow : ∀ i, ((∑ j, W i j * x j) * k) ^ 2 ≤ k ^ 2 * (a ^ 2 * nn * ∑ j, x j ^ 2) := fun i => by
    rw [mul_pow, mul_comm]
    exact mul_le_mul_of_nonneg_left (row_sq_le (W i) x a (hW i)) (sq_nonneg k)
  calc ∑ i, ((∑ j, W i j * x j) * k) ^ 2 ≤ ∑ _i : Fin m, k ^ 2 * (a ^ 2 * nn * ∑ j, x j ^ 2) :=
        Finset.sum_le_sum fun i _ => hrow i
    _ = k ^ 2 * a ^ 2 * (nn : ℝ) ^ 2 * ((∑ j, x j ^ 2) / nn) * m := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

/-! ### heads -/

section Heads

variable {H D : ℕ}

/-- Coordinate (h, o) of a vector of size H·D. -/
def hc (h : Fin H) (o : Fin D) : Fin (H * D) := finProdFinEquiv (h, o)

/-- The squared norm of head h. -/
def headSq (x : Fin (H * D) → ℝ) (h : Fin H) : ℝ := ∑ o, x (hc h o) ^ 2

theorem headSq_nonneg (x : Fin (H * D) → ℝ) (h : Fin H) : 0 ≤ headSq x h :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- The heads' squared norms sum to the squared norm. -/
theorem sum_headSq (x : Fin (H * D) → ℝ) : ∑ h, headSq x h = ∑ i, x i ^ 2 := by
  unfold headSq hc
  rw [← Fintype.sum_prod_type']
  exact Fintype.sum_equiv finProdFinEquiv _ _ (fun _ => rfl)

/-- One head's squared norm is at most the whole squared norm. -/
theorem headSq_le_total (x : Fin (H * D) → ℝ) (h : Fin H) : headSq x h ≤ ∑ i, x i ^ 2 := by
  rw [← sum_headSq]
  exact Finset.single_le_sum (f := headSq x) (fun j _ => headSq_nonneg x j) (Finset.mem_univ h)

/-- The heads' squared norms are the mean square times H·D. -/
theorem sum_headSq_ms (x : Fin (H * D) → ℝ) : ∑ h, headSq x h = ((H * D : ℕ) : ℝ) * meanSquare (H * D) x := by
  rw [sum_headSq, meanSquare_eq]
  rcases Nat.eq_zero_or_pos (H * D) with h0 | h0
  · have : IsEmpty (Fin (H * D)) := by rw [h0]; infer_instance
    simp
  · have : (0 : ℝ) < ((H * D : ℕ) : ℝ) := by exact_mod_cast h0
    field_simp

/-- A head's dot product. -/
def headDot (x y : Fin (H * D) → ℝ) (h : Fin H) : ℝ := ∑ o, x (hc h o) * y (hc h o)

theorem headDot_sq_le (x y : Fin (H * D) → ℝ) (h : Fin H) : headDot x y h ^ 2 ≤ headSq x h * headSq y h :=
  Finset.sum_mul_sq_le_sq_mul_sq _ _ _

/-- The score contraction's change, per head and key: κ⟨q + dq, k + dk⟩ − κ⟨q, k⟩ squared is at most
    3κ²(|dq|²|k|² + |q|²|dk|² + |dq|²|dk|²) on that head. -/
theorem contract_change_sq (κ : ℝ) (q dq k dk : Fin (H * D) → ℝ) (h : Fin H) :
    (κ * headDot (fun i => q i + dq i) (fun i => k i + dk i) h - κ * headDot q k h) ^ 2
      ≤ 3 * κ ^ 2 * (headSq dq h * headSq k h + headSq q h * headSq dk h + headSq dq h * headSq dk h) := by
  have e : κ * headDot (fun i => q i + dq i) (fun i => k i + dk i) h - κ * headDot q k h
      = κ * (headDot dq k h + headDot q dk h + headDot dq dk h) := by
    unfold headDot
    rw [← mul_sub, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    congr 1
    exact Finset.sum_congr rfl fun o _ => by ring
  rw [e, mul_pow]
  have h3 := sq_add3_le (headDot dq k h) (headDot q dk h) (headDot dq dk h)
  have a1 := headDot_sq_le dq k h
  have a2 := headDot_sq_le q dk h
  have a3 := headDot_sq_le dq dk h
  calc κ ^ 2 * (headDot dq k h + headDot q dk h + headDot dq dk h) ^ 2
      ≤ κ ^ 2 * (3 * (headDot dq k h ^ 2 + headDot q dk h ^ 2 + headDot dq dk h ^ 2)) :=
        mul_le_mul_of_nonneg_left h3 (sq_nonneg κ)
    _ ≤ κ ^ 2 * (3 * (headSq dq h * headSq k h + headSq q h * headSq dk h + headSq dq h * headSq dk h)) := by
        apply mul_le_mul_of_nonneg_left _ (sq_nonneg κ)
        linarith
    _ = _ := by ring

/-- |κ⟨q, k⟩| on a head is at most |κ| √(|q|² |k|²) ≤ |κ| √(Kq Kk). -/
theorem contract_abs_le (κ : ℝ) (q k : Fin (H * D) → ℝ) (h : Fin H) (Kq Kk : ℝ) (hq : headSq q h ≤ Kq)
    (hk : headSq k h ≤ Kk) : |κ * headDot q k h| ≤ |κ| * Real.sqrt (Kq * Kk) := by
  rw [abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg κ)
  rw [← Real.sqrt_sq_eq_abs]
  apply Real.sqrt_le_sqrt
  calc headDot q k h ^ 2 ≤ headSq q h * headSq k h := headDot_sq_le q k h
    _ ≤ Kq * Kk := mul_le_mul hq hk (headSq_nonneg k h) (le_trans (headSq_nonneg q h) hq)

end Heads

/-! ### the softmax row's change -/

/-- |e^x − e^y| ≤ e^M |x − y| when |x|, |y| ≤ M. -/
theorem abs_exp_sub_le (x y M : ℝ) (hx : |x| ≤ M) (hy : |y| ≤ M) :
    |Real.exp x - Real.exp y| ≤ Real.exp M * |x - y| := by
  have key : ∀ u v : ℝ, u ≤ v → |v| ≤ M → Real.exp v - Real.exp u ≤ Real.exp M * (v - u) := by
    intro u v huv hv
    have ht : 0 ≤ v - u := by linarith
    -- e^v − e^u = e^v (1 − e^{−(v − u)}) ≤ e^v (v − u)
    have h1 : 1 - Real.exp (-(v - u)) ≤ v - u := by linarith [Real.add_one_le_exp (-(v - u))]
    have h2 : Real.exp v - Real.exp u = Real.exp v * (1 - Real.exp (-(v - u))) := by
      rw [mul_sub, mul_one, ← Real.exp_add]; ring_nf
    rw [h2]
    have hv' : Real.exp v ≤ Real.exp M := Real.exp_le_exp.2 (le_trans (le_abs_self v) hv)
    calc Real.exp v * (1 - Real.exp (-(v - u))) ≤ Real.exp v * (v - u) :=
          mul_le_mul_of_nonneg_left h1 (Real.exp_pos v).le
      _ ≤ Real.exp M * (v - u) := mul_le_mul_of_nonneg_right hv' ht
  rcases le_total x y with h | h
  · rw [abs_sub_comm, abs_of_nonneg (by linarith [Real.exp_le_exp.2 h]), abs_of_nonpos (by linarith)]
    have := key x y h hy
    linarith
  · rw [abs_of_nonneg (by linarith [Real.exp_le_exp.2 h]), abs_of_nonneg (by linarith)]
    exact key y x h hx

/-- The softmax row over all keys (every key unmasked) is e^{a_k} / Σ e^{a_j}. -/
theorem softmax_all {T : ℕ} (qr : Fin T) (hall : ∀ k : Fin T, k ≤ qr) (a : Fin T → ℝ) (k : Fin T) :
    causalSoftmaxRow qr a k = Real.exp (a k) / ∑ j, Real.exp (a j) := by
  rw [causalSoftmaxRow_eq]
  simp [hall]

/-- **The softmax row's change under a bounded change of the scores**: with every base weight at most p and every
    score change |d_s| ≤ M, |softmax(a + d) − softmax(a)|² ≤ 4 e^{4M} p² |d|². Elementary: P'_s = P_s e^{d_s}/m with
    m = Σ_u P_u e^{d_u} ≥ e^{−M}, and (e^{d_s} − m)² ≤ Σ_u P_u (e^{d_s} − e^{d_u})² ≤ e^{2M} Σ_u P_u (d_s − d_u)². -/
theorem softmax_change_sq {T : ℕ} (qr : Fin T) (hall : ∀ k : Fin T, k ≤ qr) (a d : Fin T → ℝ) (M p : ℝ)
    (hd : ∀ s, |d s| ≤ M) (hp : ∀ s, causalSoftmaxRow qr a s ≤ p) :
    ∑ s, (causalSoftmaxRow qr (fun j => a j + d j) s - causalSoftmaxRow qr a s) ^ 2
      ≤ 4 * Real.exp (4 * M) * p ^ 2 * ∑ s, d s ^ 2 := by
  set P : Fin T → ℝ := fun s => causalSoftmaxRow qr a s with hPdef
  have hP0 : ∀ s, 0 ≤ P s := fun s => by
    simp only [hPdef, softmax_all qr hall]; positivity
  have hP1 : ∑ s, P s = 1 := causalSoftmaxRow_sum qr a
  have hpp : ∀ s, P s ≤ p := hp
  have hM0 : ∀ s, 0 ≤ M := fun s => le_trans (abs_nonneg _) (hd s)
  set m : ℝ := ∑ u, P u * Real.exp (d u) with hm
  have hZ : 0 < ∑ j, Real.exp (a j) := by
    rcases (Finset.univ : Finset (Fin T)).eq_empty_or_nonempty with he | hne
    · exfalso; exact absurd (Finset.mem_univ qr) (by rw [he]; simp)
    · exact Finset.sum_pos (fun j _ => Real.exp_pos _) hne
  -- m ≥ e^{-M}
  have hmlow : Real.exp (-M) ≤ m := by
    calc Real.exp (-M) = ∑ u, P u * Real.exp (-M) := by rw [← Finset.sum_mul, hP1, one_mul]
      _ ≤ m := Finset.sum_le_sum fun u _ => mul_le_mul_of_nonneg_left
          (Real.exp_le_exp.2 (by linarith [neg_abs_le (d u), hd u])) (hP0 u)
  have hmpos : 0 < m := lt_of_lt_of_le (Real.exp_pos _) hmlow
  -- P'_s = P_s e^{d_s} / m
  have hP' : ∀ s, causalSoftmaxRow qr (fun j => a j + d j) s = P s * Real.exp (d s) / m := by
    intro s
    rw [softmax_all qr hall, hm]
    simp only [hPdef, softmax_all qr hall, Real.exp_add]
    rw [show (∑ x, (Real.exp (a x) / ∑ j, Real.exp (a j)) * Real.exp (d x))
        = (∑ x, Real.exp (a x) * Real.exp (d x)) / ∑ j, Real.exp (a j) from by
      rw [Finset.sum_div]; exact Finset.sum_congr rfl fun u _ => by ring]
    have hZ2 : 0 < ∑ x, Real.exp (a x) * Real.exp (d x) := by
      rcases (Finset.univ : Finset (Fin T)).eq_empty_or_nonempty with he | hne
      · exfalso; exact absurd (Finset.mem_univ qr) (by rw [he]; simp)
      · exact Finset.sum_pos (fun j _ => by positivity) hne
    field_simp
  -- the deviation e^{d_s} − m
  have hdev : ∀ s, (Real.exp (d s) - m) ^ 2 ≤ 2 * Real.exp (2 * M) * (d s ^ 2 + ∑ u, P u * d u ^ 2) := by
    intro s
    have e1 : Real.exp (d s) - m = ∑ u, P u * (Real.exp (d s) - Real.exp (d u)) := by
      rw [hm, Finset.sum_congr rfl fun u _ => mul_sub (P u) _ _, Finset.sum_sub_distrib, ← Finset.sum_mul, hP1,
        one_mul]
    -- weighted Cauchy–Schwarz (Jensen)
    have hJ : (∑ u, P u * (Real.exp (d s) - Real.exp (d u))) ^ 2
        ≤ ∑ u, P u * (Real.exp (d s) - Real.exp (d u)) ^ 2 := by
      have := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin T)) (fun u => Real.sqrt (P u))
        (fun u => Real.sqrt (P u) * (Real.exp (d s) - Real.exp (d u)))
      have hs : ∀ u, Real.sqrt (P u) * (Real.sqrt (P u) * (Real.exp (d s) - Real.exp (d u)))
          = P u * (Real.exp (d s) - Real.exp (d u)) := fun u => by
        rw [← mul_assoc, Real.mul_self_sqrt (hP0 u)]
      have hs2 : ∀ u, Real.sqrt (P u) ^ 2 = P u := fun u => Real.sq_sqrt (hP0 u)
      have hs3 : ∀ u, (Real.sqrt (P u) * (Real.exp (d s) - Real.exp (d u))) ^ 2
          = P u * (Real.exp (d s) - Real.exp (d u)) ^ 2 := fun u => by rw [mul_pow, hs2]
      simp only [hs, hs2, hs3, hP1, one_mul] at this
      exact this
    have hterm : ∀ u, P u * (Real.exp (d s) - Real.exp (d u)) ^ 2
        ≤ P u * (2 * Real.exp (2 * M) * (d s ^ 2 + d u ^ 2)) := by
      intro u
      apply mul_le_mul_of_nonneg_left _ (hP0 u)
      have h1 := abs_exp_sub_le (d s) (d u) M (hd s) (hd u)
      have h2 : (Real.exp (d s) - Real.exp (d u)) ^ 2 ≤ (Real.exp M * |d s - d u|) ^ 2 := by
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h1 2
      have h3 : (Real.exp M * |d s - d u|) ^ 2 = Real.exp (2 * M) * (d s - d u) ^ 2 := by
        rw [mul_pow, sq_abs, ← Real.exp_nat_mul]; push_cast; ring_nf
      have h4 : (d s - d u) ^ 2 ≤ 2 * (d s ^ 2 + d u ^ 2) := by nlinarith [sq_nonneg (d s + d u)]
      nlinarith [Real.exp_pos (2 * M)]
    rw [e1]
    calc (∑ u, P u * (Real.exp (d s) - Real.exp (d u))) ^ 2
        ≤ ∑ u, P u * (Real.exp (d s) - Real.exp (d u)) ^ 2 := hJ
      _ ≤ ∑ u, P u * (2 * Real.exp (2 * M) * (d s ^ 2 + d u ^ 2)) := Finset.sum_le_sum fun u _ => hterm u
      _ = 2 * Real.exp (2 * M) * (d s ^ 2 + ∑ u, P u * d u ^ 2) := by
          have e2 : ∀ u, P u * (2 * Real.exp (2 * M) * (d s ^ 2 + d u ^ 2))
              = 2 * Real.exp (2 * M) * d s ^ 2 * P u + 2 * Real.exp (2 * M) * (P u * d u ^ 2) := fun u => by ring
          rw [Finset.sum_congr rfl fun u _ => e2 u, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
            hP1]
          ring
  have hp0 : 0 ≤ p := le_trans (hP0 qr) (hpp qr)
  set S2 := ∑ u, P u * d u ^ 2 with hS2
  have hS2nn : 0 ≤ S2 := Finset.sum_nonneg fun u _ => mul_nonneg (hP0 u) (sq_nonneg _)
  have hinvm : 1 / m ^ 2 ≤ Real.exp (2 * M) := by
    have h1 : Real.exp (-M) ^ 2 ≤ m ^ 2 := pow_le_pow_left₀ (Real.exp_pos _).le hmlow 2
    have h2 : Real.exp (-M) ^ 2 = 1 / Real.exp (2 * M) := by
      rw [← Real.exp_nat_mul, one_div, ← Real.exp_neg]; push_cast; ring_nf
    rw [h2] at h1
    rw [div_le_iff₀ (by positivity)]
    have := (div_le_iff₀ (Real.exp_pos (2 * M))).1 h1
    linarith
  have hs : ∀ s, (causalSoftmaxRow qr (fun j => a j + d j) s - causalSoftmaxRow qr a s) ^ 2
      ≤ 2 * Real.exp (4 * M) * (P s ^ 2 * (d s ^ 2 + S2)) := by
    intro s
    have e : causalSoftmaxRow qr (fun j => a j + d j) s - causalSoftmaxRow qr a s
        = P s * (Real.exp (d s) - m) * (1 / m) := by
      rw [hP']; simp only [hPdef]; field_simp
    rw [e, mul_pow, mul_pow]
    have hd2 := hdev s
    have h4M : Real.exp (4 * M) = Real.exp (2 * M) * Real.exp (2 * M) := by rw [← Real.exp_add]; ring_nf
    have hA : 0 ≤ P s ^ 2 := sq_nonneg _
    have hB : 0 ≤ (1 / m) ^ 2 := sq_nonneg _
    have hB' : (1 / m) ^ 2 = 1 / m ^ 2 := by rw [div_pow, one_pow]
    calc P s ^ 2 * (Real.exp (d s) - m) ^ 2 * (1 / m) ^ 2
        ≤ P s ^ 2 * (2 * Real.exp (2 * M) * (d s ^ 2 + S2)) * Real.exp (2 * M) := by
          apply mul_le_mul (mul_le_mul_of_nonneg_left hd2 hA) (by rw [hB']; exact hinvm) hB
          exact mul_nonneg hA (mul_nonneg (by positivity) (add_nonneg (sq_nonneg _) hS2nn))
      _ = 2 * Real.exp (4 * M) * (P s ^ 2 * (d s ^ 2 + S2)) := by rw [h4M]; ring
  have hPs2 : ∀ s, P s ^ 2 ≤ p * P s := fun s => by
    rw [sq]; exact mul_le_mul_of_nonneg_right (hpp s) (hP0 s)
  have hPsq : ∀ s, P s ^ 2 ≤ p ^ 2 := fun s => pow_le_pow_left₀ (hP0 s) (hpp s) 2
  have hS2le : S2 ≤ p * ∑ s, d s ^ 2 := by
    rw [hS2, Finset.mul_sum]
    exact Finset.sum_le_sum fun u _ => mul_le_mul_of_nonneg_right (hpp u) (sq_nonneg _)
  have hsumP2 : ∑ s, P s ^ 2 ≤ p := by
    calc ∑ s, P s ^ 2 ≤ ∑ s, p * P s := Finset.sum_le_sum fun s _ => hPs2 s
      _ = p := by rw [← Finset.mul_sum, hP1, mul_one]
  calc ∑ s, (causalSoftmaxRow qr (fun j => a j + d j) s - causalSoftmaxRow qr a s) ^ 2
      ≤ ∑ s, 2 * Real.exp (4 * M) * (P s ^ 2 * (d s ^ 2 + S2)) := Finset.sum_le_sum fun s _ => hs s
    _ = 2 * Real.exp (4 * M) * (∑ s, P s ^ 2 * d s ^ 2 + S2 * ∑ s, P s ^ 2) := by
        rw [← Finset.mul_sum, Finset.mul_sum (s := Finset.univ) (f := fun s => P s ^ 2) (a := S2)]
        rw [← Finset.sum_add_distrib]
        congr 1
        exact Finset.sum_congr rfl fun s _ => by ring
    _ ≤ 2 * Real.exp (4 * M) * (p ^ 2 * ∑ s, d s ^ 2 + (p * ∑ s, d s ^ 2) * p) := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        apply add_le_add
        · rw [Finset.mul_sum]
          exact Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_right (hPsq s) (sq_nonneg _)
        · exact mul_le_mul hS2le hsumP2 (Finset.sum_nonneg fun s _ => sq_nonneg _)
            (mul_nonneg hp0 (Finset.sum_nonneg fun s _ => sq_nonneg _))
    _ = 4 * Real.exp (4 * M) * p ^ 2 * ∑ s, d s ^ 2 := by ring

/-! ### attention over the keys -/

/-- Cauchy–Schwarz over the keys. -/
theorem attend_cs {T : ℕ} (w v : Fin T → ℝ) : (∑ s, w s * v s) ^ 2 ≤ (∑ s, w s ^ 2) * ∑ s, v s ^ 2 :=
  Finset.sum_mul_sq_le_sq_mul_sq _ _ _

/-- Jensen for a probability row: (Σ_s P_s v_s)² ≤ Σ_s P_s v_s². -/
theorem attend_jensen {T : ℕ} (P v : Fin T → ℝ) (h0 : ∀ s, 0 ≤ P s) (h1 : ∑ s, P s = 1) :
    (∑ s, P s * v s) ^ 2 ≤ ∑ s, P s * v s ^ 2 := by
  have := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin T)) (fun s => Real.sqrt (P s))
    (fun s => Real.sqrt (P s) * v s)
  have hs : ∀ s, Real.sqrt (P s) * (Real.sqrt (P s) * v s) = P s * v s := fun s => by
    rw [← mul_assoc, Real.mul_self_sqrt (h0 s)]
  have hs2 : ∀ s, Real.sqrt (P s) ^ 2 = P s := fun s => Real.sq_sqrt (h0 s)
  have hs3 : ∀ s, (Real.sqrt (P s) * v s) ^ 2 = P s * v s ^ 2 := fun s => by rw [mul_pow, hs2]
  simp only [hs, hs2, hs3, h1, one_mul] at this
  exact this

end TensorEngine.Rules.TrainedAttn
