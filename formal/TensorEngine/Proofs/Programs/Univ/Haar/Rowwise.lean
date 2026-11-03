/- A pseudo-Lipschitz input map preserves closeness in mean square (task 41), under any law P: if the columns of two
   arrays are close in mean square and the (2d+2)-th powers of their rows are weakly empirically uniformly
   integrable, then φ(a_i) − φ(b_i) → 0 in mean square, φ pseudo-Lipschitz of degree d (`msToZero_rowwise_pl`).
   Clip split as in `StableDeg.avg_transfer_deg`: φ ∘ clip_R is Lipschitz, and (φ − φ ∘ clip_R)² lives in the
   empirical tail of the (2d+2)-th power. -/
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.StableDegree.Clip

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

open Limits (PseudoLipschitz)
open Stab (ms MsToZero)
open StableDeg (tailPow WeakTailUI clip)

variable {M k : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-- a² ≤ 3 (x² + y² + z²) when |a| ≤ x + y + z. -/
lemma sq_le_three_of_le {a x y z : ℝ} (h : |a| ≤ x + y + z) :
    a ^ 2 ≤ 3 * (x ^ 2 + y ^ 2 + z ^ 2) := by
  have h1 : a ^ 2 ≤ (x + y + z) ^ 2 := by
    rw [← sq_abs a]
    exact pow_le_pow_left₀ (abs_nonneg _) h 2
  nlinarith [sq_nonneg (x - y), sq_nonneg (y - z), sq_nonneg (x - z)]

lemma sq_tail_term (c a : ℝ) (b : Prop) [Decidable b] (d : ℕ) :
    (if b then c * a ^ (d + 1) else 0) ^ 2 = c ^ 2 * if b then a ^ (2 * d + 2) else 0 := by
  split_ifs
  · ring
  · simp

/-- The clipped part moves by at most K_R times the row distance, the rest is in the squared tails. -/
lemma sq_sub_le_clip {d : ℕ} {φ : (Fin k → ℝ) → ℝ} {L : ℝ} (hφ : PseudoLipschitz φ L d) {R : ℝ} (hR : 1 ≤ R)
    (g g' : Fin k → ℝ) :
    (φ g - φ g') ^ 2 ≤ 3 * (|L| * 3 ^ d) ^ 2 * (if R < ‖g‖ then ‖g‖ ^ (2 * d + 2) else 0)
      + 3 * (|L| * 3 ^ d) ^ 2 * (if R < ‖g'‖ then ‖g'‖ ^ (2 * d + 2) else 0)
      + 3 * (|L| * (1 + 2 * R) ^ d) ^ 2 * ‖g - g'‖ ^ 2 := by
  have hR0 : 0 ≤ R := by linarith
  set c : ℝ := |L| * 3 ^ d
  set K : ℝ := |L| * (1 + 2 * R) ^ d
  have h1 := StableDeg.tail_bound hφ hR g
  have h2 := StableDeg.tail_bound hφ hR g'
  have h3 := StableDeg.lipschitz_clip hφ hR0 g g'
  have htri : |φ g - φ g'| ≤ (if R < ‖g‖ then c * ‖g‖ ^ (d + 1) else 0) + K * ‖g - g'‖
      + (if R < ‖g'‖ then c * ‖g'‖ ^ (d + 1) else 0) := by
    have e1 := abs_sub_le (φ g) (φ (clip R g)) (φ g')
    have e2 := abs_sub_le (φ (clip R g)) (φ (clip R g')) (φ g')
    rw [abs_sub_comm (φ (clip R g')) (φ g')] at e2
    linarith
  have := sq_le_three_of_le htri
  rw [sq_tail_term, sq_tail_term, mul_pow] at this
  linarith

/-- (1/n) Σ_i ‖g_i − g'_i‖² is at most the sum of the column mean squares. -/
lemma avg_norm_sq_le_sum_ms {n : ℕ} (g g' : Fin n → Fin k → ℝ) :
    (∑ i, ‖g i - g' i‖ ^ 2) / n ≤ ∑ s, ms (fun i => g i s - g' i s) := by
  have : ∑ i, ‖g i - g' i‖ ^ 2 ≤ ∑ i, ∑ s, (g i s - g' i s) ^ 2 :=
    sum_le_sum fun i _ => Stab.norm_sq_le_sum_sq (g i - g' i)
  rw [sum_comm] at this
  simp only [Stab.ms, ← sum_div]
  exact div_le_div_of_nonneg_right this (Nat.cast_nonneg n)

lemma ms_rowwise_pl_le {d : ℕ} {φ : (Fin k → ℝ) → ℝ} {L : ℝ} (hφ : PseudoLipschitz φ L d) {R : ℝ} (hR : 1 ≤ R)
    {n : ℕ} (g g' : Fin n → Fin k → ℝ) :
    ms (fun i => φ (g i) - φ (g' i)) ≤ 3 * (|L| * 3 ^ d) ^ 2
        * (tailPow (2 * d + 2) (R ^ (2 * d + 2)) g + tailPow (2 * d + 2) (R ^ (2 * d + 2)) g')
      + 3 * (|L| * (1 + 2 * R) ^ d) ^ 2 * ∑ s, ms (fun i => g i s - g' i s) := by
  have hR0 : 0 ≤ R := by linarith
  have hq : 2 * d + 2 ≠ 0 := by omega
  have hpt := fun i => sq_sub_le_clip hφ hR (g i) (g' i)
  have hs := avg_norm_sq_le_sum_ms g g'
  rw [StableDeg.tailPow_pow_eq hq hR0, StableDeg.tailPow_pow_eq hq hR0]
  calc ms (fun i => φ (g i) - φ (g' i))
      ≤ (∑ i, (3 * (|L| * 3 ^ d) ^ 2 * (if R < ‖g i‖ then ‖g i‖ ^ (2 * d + 2) else 0)
        + 3 * (|L| * 3 ^ d) ^ 2 * (if R < ‖g' i‖ then ‖g' i‖ ^ (2 * d + 2) else 0)
        + 3 * (|L| * (1 + 2 * R) ^ d) ^ 2 * ‖g i - g' i‖ ^ 2)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) (Nat.cast_nonneg n)
    _ = 3 * (|L| * 3 ^ d) ^ 2 * ((∑ i, if R < ‖g i‖ then ‖g i‖ ^ (2 * d + 2) else 0) / n
          + (∑ i, if R < ‖g' i‖ then ‖g' i‖ ^ (2 * d + 2) else 0) / n)
        + 3 * (|L| * (1 + 2 * R) ^ d) ^ 2 * ((∑ i, ‖g i - g' i‖ ^ 2) / n) := by
        simp only [sum_add_distrib, ← mul_sum]
        ring
    _ ≤ _ := by
        gcongr

/-- **A pseudo-Lipschitz input map preserves closeness in mean square.** -/
theorem msToZero_rowwise_pl {d : ℕ} {φ : (Fin k → ℝ) → ℝ} {L : ℝ} (hφ : PseudoLipschitz φ L d)
    (a b : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (hd : ∀ s : Fin k, MsToZero (fun n W i => a n W i s - b n W i s) P)
    (ha : WeakTailUI (2 * d + 2) a P) (hb : WeakTailUI (2 * d + 2) b P) :
    MsToZero (fun n W i => φ (a n W i) - φ (b n W i)) P := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  set q := 2 * d + 2
  set c : ℝ := 3 * (|L| * 3 ^ d) ^ 2 with hc
  have hc0 : 0 ≤ c := by positivity
  set η : ℝ := ε / (4 * (c + 1)) with hη
  have hη0 : 0 < η := by positivity
  have hδ2 : 0 < δ / 2 / 2 := ENNReal.half_pos (ENNReal.half_pos hδ.ne').ne'
  obtain ⟨R1, h1⟩ := ha η hη0 (δ / 2 / 2) hδ2
  obtain ⟨R2, h2⟩ := hb η hη0 (δ / 2 / 2) hδ2
  set R : ℝ := max 1 (max R1 R2) with hRdef
  have hR1 : 1 ≤ R := le_max_left _ _
  have hRq : R ≤ R ^ q := le_self_pow₀ hR1 (by omega)
  have hRa : R1 ≤ R ^ q := ((le_max_left _ _).trans (le_max_right _ _)).trans hRq
  have hRb : R2 ≤ R ^ q := ((le_max_right _ _).trans (le_max_right _ _)).trans hRq
  set K : ℝ := 3 * (|L| * (1 + 2 * R) ^ d) ^ 2 with hK
  have hK0 : 0 ≤ K := by positivity
  set τ : ℝ := ε / (2 * (K + 1)) with hτ
  have hτ0 : 0 < τ := by positivity
  have hΔ := Stab.sum_msToZero (P := P) (V := fun s n W i => a n W i s - b n W i s) hd τ hτ0
  filter_upwards [h1, h2, ENNReal.tendsto_nhds_zero.1 hΔ (δ / 2) (ENNReal.half_pos hδ.ne')] with n n1 n2 n3
  refine (measure_mono (t := {W | η ≤ tailPow q (R1) (a n W)} ∪ {W | η ≤ tailPow q R2 (b n W)} ∪
    {W | τ ≤ ∑ s, ms (fun i => a n W i s - b n W i s)}) fun W hW => ?_).trans
    ((measure_union_le _ _).trans ((add_le_add ((measure_union_le _ _).trans (add_le_add n1 n2)) n3).trans_eq ?_))
  · by_contra hcon
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
    obtain ⟨⟨hA, hB⟩, hC⟩ := hcon
    have hw : ε ≤ ms fun i => φ (a n W i) - φ (b n W i) := hW
    have hA' := (StableDeg.tailPow_anti q hRa (a n W)).trans_lt hA
    have hB' := (StableDeg.tailPow_anti q hRb (b n W)).trans_lt hB
    have hdet := ms_rowwise_pl_le hφ hR1 (a n W) (b n W)
    have h5 : K * ∑ s, ms (fun i => a n W i s - b n W i s) ≤ K * τ :=
      mul_le_mul_of_nonneg_left hC.le hK0
    have h6 : K * τ < ε / 2 := by
      rw [hτ, mul_div_assoc', div_lt_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    have h7 : c * (tailPow q (R ^ q) (a n W) + tailPow q (R ^ q) (b n W)) ≤ c * (2 * η) :=
      mul_le_mul_of_nonneg_left (by linarith) hc0
    have h8 : c * (2 * η) < ε / 2 := by
      have e : c * (2 * η) = ε / 2 * (c / (c + 1)) := by
        rw [hη]
        field_simp
        ring
      have hlt : c / (c + 1) < 1 := by
        rw [div_lt_one (by positivity)]
        linarith
      rw [e]
      exact mul_lt_of_lt_one_right (by positivity) hlt
    linarith
  · rw [ENNReal.add_halves (δ / 2), ENNReal.add_halves]
end TensorEngine.Programs.Univ.Haar
