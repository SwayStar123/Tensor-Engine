import Mathlib.Analysis.Normed.Group.Constructions
import TensorEngine.Proofs.HyperDepth.Leakage

/-! The executed Sinkhorn stack contracts in the sup norm: each column of `Ops.sinkhorn` keeps at most
`q = 1/(1 + eps/n + eps²)` of its sources (`sinkhorn_column_mass_le`; at most `n/(n+eps)`) and `Ops.hyperUpdate` mixes
through those columns. -/

open Finset

namespace TensorEngine.HyperDepth

variable {n d : ℕ}

/-- One block with nonnegative mixing whose column sums are at most `q`. -/
theorem hyperUpdate_sup_le (σ q : ℝ) (hq : 0 ≤ q) (X : Fin n → Fin d → ℝ) (M : Fin n → Fin n → ℝ)
    (c : Fin n → ℝ) (b : Fin d → ℝ) (hM : ∀ i j, 0 ≤ M i j) (hcol : ∀ k, ∑ j, M j k ≤ q) :
    ‖Ops.hyperUpdate σ X M c b‖ ≤ q * ‖X‖ + ‖fun k r => σ * (c k * b r)‖ := by
  have h0 : 0 ≤ q * ‖X‖ + ‖fun k r => σ * (c k * b r)‖ := by positivity
  refine (pi_norm_le_iff_of_nonneg h0).2 fun k => (pi_norm_le_iff_of_nonneg h0).2 fun r => ?_
  have hX : ∀ j, |X j r| ≤ ‖X‖ := fun j =>
    (Real.norm_eq_abs (X j r)).symm.le.trans ((norm_le_pi_norm (X j) r).trans (norm_le_pi_norm X j))
  have hw : |σ * (c k * b r)| ≤ ‖fun k r => σ * (c k * b r)‖ :=
    (Real.norm_eq_abs _).symm.le.trans
      ((norm_le_pi_norm (fun r => σ * (c k * b r)) r).trans
        (norm_le_pi_norm (fun k r => σ * (c k * b r)) k))
  have hmix : |∑ j, M j k * X j r| ≤ q * ‖X‖ :=
    calc
      |∑ j, M j k * X j r| ≤ ∑ j, |M j k * X j r| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, M j k * ‖X‖ := sum_le_sum fun j _ => by
        rw [abs_mul, abs_of_nonneg (hM j k)]
        exact mul_le_mul_of_nonneg_left (hX j) (hM j k)
      _ = (∑ j, M j k) * ‖X‖ := by rw [sum_mul]
      _ ≤ q * ‖X‖ := mul_le_mul_of_nonneg_right (hcol k) (norm_nonneg X)
  rw [Real.norm_eq_abs, Ops.hyperUpdate_apply]
  exact (abs_add_le _ _).trans (add_le_add hmix hw)

/-- Iterating `hyperUpdate_sup_le`: the stream forgets its start geometrically and sums discounted writes. -/
theorem stack_sup_le (σ q : ℝ) (hq : 0 ≤ q) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hM : ∀ l i j, 0 ≤ M l i j) (hcol : ∀ l k, ∑ j, M l j k ≤ q) :
    ∀ l, ‖X l‖ ≤ q ^ l * ‖X 0‖ +
      ∑ j ∈ range l, q ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖ := by
  intro l
  induction l with
  | zero => simp
  | succ l ih =>
      have hs := hyperUpdate_sup_le σ q hq (X l) (M l) (c l) (b l) (hM l) (hcol l)
      rw [← hX] at hs
      have hdisc : q * ∑ j ∈ range l, q ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖ =
          ∑ j ∈ range l, q ^ (l + 1 - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖ := by
        rw [mul_sum]
        refine sum_congr rfl fun j hj => ?_
        rw [show l + 1 - 1 - j = l - 1 - j + 1 by have := mem_range.mp hj; omega, pow_succ]
        ring
      calc
        ‖X (l + 1)‖ ≤ q * ‖X l‖ + ‖fun k r => σ * (c l k * b l r)‖ := hs
        _ ≤ q * (q ^ l * ‖X 0‖ +
              ∑ j ∈ range l, q ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖) +
            ‖fun k r => σ * (c l k * b l r)‖ := by gcongr
        _ = _ := by
          rw [mul_add, hdisc, sum_range_succ, show l + 1 - 1 - l = 0 by omega, pow_succ]
          ring

/-- Writes of sup norm at most `W` under column caps `q < 1` add at most `W / (1 - q)` in total. -/
theorem stack_sup_geom (σ q W : ℝ) (hq : 0 ≤ q) (hq1 : q < 1) (X : ℕ → Fin n → Fin d → ℝ)
    (M : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hM : ∀ l i j, 0 ≤ M l i j) (hcol : ∀ l k, ∑ j, M l j k ≤ q)
    (hW : ∀ j, ‖fun k r => σ * (c j k * b j r)‖ ≤ W) :
    ∀ l, ‖X l‖ ≤ q ^ l * ‖X 0‖ + W / (1 - q) := by
  intro l
  have h1 : 0 < 1 - q := by linarith
  have hW0 : 0 ≤ W := (norm_nonneg _).trans (hW 0)
  have hgeom : ∑ i ∈ range l, q ^ i ≤ 1 / (1 - q) := by
    rw [le_div_iff₀ h1, mul_comm, mul_neg_geom_sum]
    linarith [pow_nonneg hq l]
  calc ‖X l‖ ≤ q ^ l * ‖X 0‖ + ∑ j ∈ range l, q ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖ :=
        stack_sup_le σ q hq X M c b hX hM hcol l
    _ ≤ q ^ l * ‖X 0‖ + ∑ j ∈ range l, q ^ (l - 1 - j) * W := by
        gcongr with j
        exact hW j
    _ = q ^ l * ‖X 0‖ + W * ∑ i ∈ range l, q ^ i := by
        rw [← sum_mul, sum_range_reflect (fun i => q ^ i) l, mul_comm _ W]
    _ ≤ q ^ l * ‖X 0‖ + W * (1 / (1 - q)) := by gcongr
    _ = _ := by rw [mul_one_div]

/-- **The executed stack under the leakage mass bound.** Sinkhorn mixers with `eps ≥ 0`, `iters ≥ 2` and any logits
contract the sup norm by `q = 1/(1 + eps/n + eps²)` per block (`sinkhorn_column_mass_le`). -/
theorem sinkhorn_stack_mass_le {iters : ℕ} {eps σ : ℝ} (heps : 0 ≤ eps) (hiters : 2 ≤ iters)
    (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)) :
    ∀ l, ‖X l‖ ≤ (1 / (1 + eps / n + eps ^ 2)) ^ l * ‖X 0‖ +
      ∑ j ∈ range l, (1 / (1 + eps / n + eps ^ 2)) ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖ :=
  stack_sup_le σ _ (by positivity) X (fun l => Ops.sinkhorn iters eps (Z l)) c b hX
    (fun l i j => ((sinkhorn_exec_defect eps heps iters (Z l)).1 i j).le)
    (fun l k => sinkhorn_column_mass_le heps hiters (Z l) k)

/-- Writes of sup norm at most `W` add at most `W (1 + eps/n + eps²)/(eps/n + eps²)` (`eps > 0`). -/
theorem sinkhorn_stack_mass_geom {iters : ℕ} {eps σ : ℝ} (heps : 0 < eps) (hiters : 2 ≤ iters)
    (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (W : ℝ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l))
    (hW : ∀ j, ‖fun k r => σ * (c j k * b j r)‖ ≤ W) :
    ∀ l, ‖X l‖ ≤ (1 / (1 + eps / n + eps ^ 2)) ^ l * ‖X 0‖ +
      W * ((1 + eps / n + eps ^ 2) / (eps / n + eps ^ 2)) := by
  have hg : 0 < eps / n + eps ^ 2 := by positivity
  have hq1 : 1 / (1 + eps / n + eps ^ 2) < 1 := by rw [div_lt_one (by positivity)]; linarith
  have he : W / (1 - 1 / (1 + eps / n + eps ^ 2)) = W * ((1 + eps / n + eps ^ 2) / (eps / n + eps ^ 2)) := by
    rw [add_assoc]
    generalize eps / n + eps ^ 2 = g at hg ⊢
    rw [show 1 - 1 / (1 + g) = g / (1 + g) by field_simp; ring, div_div_eq_mul_div, mul_div_assoc]
  intro l
  rw [← he]
  exact stack_sup_geom σ _ W (by positivity) hq1 X _ c b hX
    (fun l i j => ((sinkhorn_exec_defect eps heps.le iters (Z l)).1 i j).le)
    (fun l k => sinkhorn_column_mass_le heps.le hiters (Z l) k) hW l

/-- The executed stack: Sinkhorn mixers with `eps > 0`, `iters ≥ 2` and any logits contract by `n/(n+eps)`. -/
theorem sinkhorn_stack_sup_le {iters : ℕ} {eps σ : ℝ} (heps : 0 < eps) (hiters : 2 ≤ iters)
    (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)) :
    ∀ l, ‖X l‖ ≤ ((n : ℝ) / (n + eps)) ^ l * ‖X 0‖ +
      ∑ j ∈ range l, ((n : ℝ) / (n + eps)) ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖ :=
  stack_sup_le σ _ (by positivity) X (fun l => Ops.sinkhorn iters eps (Z l)) c b hX
    (fun l i j => ((sinkhorn_exec_defect eps heps.le iters (Z l)).1 i j).le)
    (fun l k => sinkhorn_column_sum_le (Fin.pos k) heps hiters (Z l) k)

/-- Writes of sup norm at most `W` add at most `W (n+eps)/eps` in total (the geometric sum of the stack bound),
so the stream collapses for any depth-scaled write. -/
theorem sinkhorn_stack_sup_geom {iters : ℕ} {eps σ : ℝ} (heps : 0 < eps) (hiters : 2 ≤ iters)
    (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (W : ℝ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l))
    (hW : ∀ j, ‖fun k r => σ * (c j k * b j r)‖ ≤ W) :
    ∀ l, ‖X l‖ ≤ ((n : ℝ) / (n + eps)) ^ l * ‖X 0‖ + W * ((n + eps) / eps) := by
  have hpos : (0 : ℝ) < n + eps := by positivity
  have hq1 : (n : ℝ) / (n + eps) < 1 := by rw [div_lt_one hpos]; linarith
  have he : W / (1 - (n : ℝ) / (n + eps)) = W * ((n + eps) / eps) := by
    rw [show 1 - (n : ℝ) / (n + eps) = eps / (n + eps) by field_simp; ring, div_div_eq_mul_div, mul_div_assoc]
  intro l
  rw [← he]
  exact stack_sup_geom σ _ W (by positivity) hq1 X _ c b hX
    (fun l i j => ((sinkhorn_exec_defect eps heps.le iters (Z l)).1 i j).le)
    (fun l k => sinkhorn_column_sum_le (Fin.pos k) heps hiters (Z l) k) hW l

end TensorEngine.HyperDepth
