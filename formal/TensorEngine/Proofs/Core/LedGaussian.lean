/- Transfer the lead gate's Gram bound to the executed value projection and average,
   integrating only the fresh Gaussian row. The empirical Gram approximation is a hypothesis. -/
import TensorEngine.Core.Cert
import TensorEngine.OpsReal
import TensorEngine.Proofs.Core.LedGram
import TensorEngine.Proofs.Programs.Kernel

namespace TensorEngine.Core.Cert

open Finset MeasureTheory Programs

/-- Conditional second moment of one output coordinate of the executed value projection
    and average. H is in RMS units, so its Gram is H Hᵀ / n. -/
theorem gaussian_value_gram {m n : ℕ} (hn : 0 < n) (p : Fin m → ℝ) (H : Fin m → Fin n → ℝ) (σ : ℝ) :
    ∫ w, (Ops.attend p fun i => Ops.linear (σ / Real.sqrt n) (fun _ : Fin 1 => w) (H i) 0) ^ 2 ∂stdPi n =
      σ ^ 2 * quad p (fun i j => (∑ k, H i k * H j k) / n) := by
  let z := fun k => ∑ i, p i * H i k
  let u : Fin n := ⟨0, hn⟩
  have he : ∀ w, (Ops.attend p fun i => Ops.linear (σ / Real.sqrt n) (fun _ : Fin 1 => w) (H i) 0) =
      σ / Real.sqrt n * mv (fun _ => z) w u := by
    intro w
    simp only [Ops.attend_eq, Ops.linear_apply, mv, z, sum_mul, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun k _ => sum_congr rfl fun i _ => by ring
  have hg : quad p (fun i j => (∑ k, H i k * H j k) / n) =
      quad p (fun i j => ∑ k, H i k * H j k) / n := by
    simp only [quad, sum_div, mul_div_assoc]
  simp_rw [he, mul_pow, sq (mv _ _ _)]
  rw [integral_const_mul, integral_mv_mul, hg, quad_gram, div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  simp only [z, sq]
  ring

/-- A passing lead gives the lower value moment under the local row laws, power realization
    and entrywise Gram error. The weights and inputs are fixed under the fresh value draw. -/
theorem led_gaussian_lower {c : Cert} {j : ℕ} {x : String} {los : List String} {T : String → ℚ}
    (laws : RowLaws c (replays c) (exacts c) x T)
    (gate : ledFault c (replays c) (scales c (replays c) (exacts c)) = none)
    (hl : c.leads.getD j none = some (x, los)) (ha : c.divisorAverage j = some true)
    {m n d : ℕ} (σ factor : String → ℝ) (p : Fin m → ℝ) (B : String → Fin m → Fin m → Bool)
    (R : Fin m → Fin d → ℝ) (H : Fin m → Fin n → ℝ) (σv : ℝ) {a f b ε : ℝ}
    (hn : 0 < n) (ha0 : 0 < a) (hf0 : 0 < f) (hb : 0 < b)
    (table : ∀ o ∈ los, ∀ g, c.ops.find? (·.out == o) = some g → ∀ name i,
      g.param = some name → varOf c "sigma" name = some i → a * (n : ℝ) ^ (c.lp.at i : ℝ) ≤ σ o)
    (mult : ∀ o ∈ los, ∀ g, c.ops.find? (·.out == o) = some g → ∀ q,
      c.lookupFactor g = some q → f * (n : ℝ) ^ (q : ℝ) ≤ |factor o|)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (hB : ∀ k i, B k i i = true) :
    let A := fun k => σ k * |factor k|
    let D := fun i => leadRMS los.toFinset A (R i)
    (∀ i, D i ≤ b * (n : ℝ) ^ (T x : ℝ)) →
    (∀ i j, |(∑ k, H i k * H j k) / n -
      ((∑ k ∈ los.toFinset, A k ^ 2 * (if B k i j then 1 else 0)) / (D i * D j) +
        ∑ u, R i u / D i * (R j u / D j))| ≤ ε) →
    σv ^ 2 * ((a * f / b) ^ 2 / m - ε) ≤
      ∫ w, (Ops.attend p fun i => Ops.linear (σv / Real.sqrt n) (fun _ : Fin 1 => w) (H i) 0) ^ 2 ∂stdPi n := by
  intro A D hD gram
  rw [gaussian_value_gram hn]
  have h := led_gram_scale laws gate hl ha σ factor p B R
    (fun i j => (∑ k, H i k * H j k) / n) (n := n) (by exact_mod_cast hn)
    ha0 hf0 hb table mult hp hs hB hD gram
  exact mul_le_mul_of_nonneg_left h.2 (sq_nonneg _)

end TensorEngine.Core.Cert
