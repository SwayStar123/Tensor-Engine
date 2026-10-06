/- Proof of the claim `weight_decay_equilibrium` (area Schedules, `tensor_engine/claims/schedules.py`): weight decay from
   the principle "equilibrium radius = the weight's own scale". (a) the exact norm recursion of coupled decay with
   orthogonal updates of constant norm and its limit, (b) the decay that puts the equilibrium at a given radius and its
   two-sided bound, (c) on a sphere coupled decay is a pure lr rescaling. Imported by `Proofs/Schedules.lean`. -/
import TensorEngine.Generated.Schedules
import TensorEngine.Proofs.Common

open Filter Topology

namespace TensorEngine
namespace SchedWd

/-- One step of coupled decay with an orthogonal update: |a W - η u|² = a² |W|² + η² |u|². -/
lemma norm_step {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (a η : ℝ) (W u : E)
    (h : inner ℝ W u = 0) : ‖a • W - η • u‖ ^ 2 = a ^ 2 * ‖W‖ ^ 2 + η ^ 2 * ‖u‖ ^ 2 := by
  rw [norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right, h, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
  ring

theorem part_a : ∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (η wd U : ℝ) (W u : ℕ → E),
    (∀ t, W (t + 1) = (1 - η * wd) • W t - η • u t) →
    (∀ t, inner ℝ (W t) (u t) = 0) →
    (∀ t, ‖u t‖ = U) →
    0 < η * wd → η * wd < 2 →
    (∀ t : ℕ, ‖W t‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2)
        = (1 - η * wd) ^ (2 * t) * (‖W 0‖ ^ 2 - η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2))) ∧
    Tendsto (fun t => ‖W t‖ ^ 2) atTop (𝓝 (η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2))) := by
  intro E _ _ η wd U W u hW horth hU h0 h2
  set q := 1 - η * wd with hq
  set c := η ^ 2 * U ^ 2 / (1 - q ^ 2) with hc
  have hq2 : q ^ 2 < 1 := by nlinarith
  have hden : 1 - q ^ 2 ≠ 0 := by linarith
  have hstep : ∀ t, ‖W (t + 1)‖ ^ 2 - c = q ^ 2 * (‖W t‖ ^ 2 - c) := by
    intro t
    rw [hW t, norm_step q η (W t) (u t) (horth t), hU t, hc]
    field_simp
    ring
  have hclosed : ∀ t : ℕ, ‖W t‖ ^ 2 - c = q ^ (2 * t) * (‖W 0‖ ^ 2 - c) := by
    intro t
    induction t with
    | zero => simp
    | succ k ih =>
      rw [hstep k, ih, Nat.mul_succ, pow_add]
      ring
  refine ⟨hclosed, ?_⟩
  have hpow : Tendsto (fun t : ℕ => (q ^ 2) ^ t) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg q) hq2
  have hlim : Tendsto (fun t : ℕ => c + (q ^ 2) ^ t * (‖W 0‖ ^ 2 - c)) atTop (𝓝 (c + 0 * (‖W 0‖ ^ 2 - c))) :=
    tendsto_const_nhds.add (hpow.mul_const _)
  rw [zero_mul, add_zero] at hlim
  refine hlim.congr fun t => ?_
  have := hclosed t
  rw [pow_mul] at this
  linarith

theorem part_b : ∀ (η U r0 wd : ℝ), 0 < η → 0 < U → 0 < r0 → η * U < r0 →
    wd = (1 - Real.sqrt (1 - (η * U / r0) ^ 2)) / η →
    η ^ 2 * U ^ 2 / (1 - (1 - η * wd) ^ 2) = r0 ^ 2 ∧
    (η * U / r0) ^ 2 / 2 ≤ η * wd ∧ η * wd ≤ (η * U / r0) ^ 2 ∧ 0 < η * wd ∧ η * wd < 2 := by
  intro η U r0 wd hη hU hr hlt hwd
  set x := (η * U / r0) ^ 2 with hx
  have hx0 : 0 < x := by positivity
  have hx1 : x < 1 := by
    have h1 : η * U / r0 < 1 := (div_lt_one hr).mpr hlt
    have h2 : 0 < η * U / r0 := by positivity
    nlinarith
  set s := Real.sqrt (1 - x) with hs
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hs2 : s ^ 2 = 1 - x := Real.sq_sqrt (by linarith)
  have hs1 : s < 1 := by nlinarith
  have hηwd : η * wd = 1 - s := by
    rw [hwd]
    field_simp
  rw [hηwd]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · have h1 : 1 - (1 - (1 - s)) ^ 2 = x := by nlinarith
    rw [h1, hx]
    field_simp
  · nlinarith
  · nlinarith
  · linarith
  · linarith

theorem part_c : ∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (W u : E) (η wd r : ℝ),
    0 ≤ η * wd → η * wd < 1 →
    (r / ‖W - η • (u + wd • W)‖) • (W - η • (u + wd • W))
      = (r / ‖W - (η / (1 - η * wd)) • u‖) • (W - (η / (1 - η * wd)) • u) := by
  intro E _ _ W u η wd r h0 h1
  have ha : 0 < 1 - η * wd := by linarith
  have hv : W - η • (u + wd • W) = (1 - η * wd) • (W - (η / (1 - η * wd)) • u) := by
    rw [smul_sub, smul_smul, mul_div_cancel₀ _ ha.ne', smul_add, smul_smul, sub_smul, one_smul]
    abel
  rw [hv, norm_smul, Real.norm_of_nonneg ha.le, smul_smul]
  congr 1
  by_cases hn : ‖W - (η / (1 - η * wd)) • u‖ = 0
  · simp [hn]
  · field_simp

theorem part_d :
    (∀ (a η U : ℝ) (W : ℕ → ℝ) (ρ : ℕ → ℝ),
      Summable (fun d : ℕ => a ^ (d + 1) * ρ (d + 1)) →
      (∀ t, W t = a ^ (2 * t) * W 0 + η ^ 2 * U ^ 2 *
        ∑ p ∈ Finset.range t, ∑ q ∈ Finset.range t,
          a ^ (p + q) * ρ (Int.natAbs ((p : ℤ) - q))) →
      Tendsto (fun t => ∑ p ∈ Finset.range t, ∑ q ∈ Finset.range t,
          a ^ (p + q) * ρ (Int.natAbs ((p : ℤ) - q))) atTop
          (𝓝 ((1 + 2 * ∑' d : ℕ, a ^ (d + 1) * ρ (d + 1)) / (1 - a ^ 2))) →
      |a| < 1 → Tendsto W atTop
        (𝓝 (η ^ 2 * U ^ 2 * (1 + 2 * ∑' d : ℕ, a ^ (d + 1) * ρ (d + 1)) / (1 - a ^ 2)))) ∧
    (∀ (a κ r : ℝ), |a * r| < 1 →
      1 + 2 * ∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1)) =
        1 + 2 * κ * a * r / (1 - a * r)) := by
  constructor
  · intro a η U W ρ _ hW hsum ha
    have hp : Tendsto (fun t : ℕ => a ^ (2 * t)) atTop (𝓝 0) := by
      rw [show (fun t : ℕ => a ^ (2 * t)) = fun t => (a ^ 2) ^ t by funext t; rw [pow_mul]]
      apply tendsto_pow_atTop_nhds_zero_of_abs_lt_one
      rw [abs_pow]
      nlinarith [abs_nonneg a]
    have h := hp.mul_const (W 0) |>.add (hsum.const_mul (η ^ 2 * U ^ 2))
    convert h.congr (fun t => (hW t).symm) using 1 <;> simp <;> ring
  · intro a κ r har
    have hgeom : HasSum (fun d : ℕ => (a * r) ^ d) (1 / (1 - a * r)) := by
      simpa [one_div] using hasSum_geometric_of_norm_lt_one har
    have hterms : (∑' d : ℕ, a ^ (d + 1) * (κ * r ^ (d + 1))) =
        κ * a * r * ∑' d : ℕ, (a * r) ^ d := by
      rw [← tsum_mul_left]
      apply tsum_congr
      intro d
      rw [pow_succ a, pow_succ r, mul_pow]
      ring
    rw [hterms, hgeom.tsum_eq]
    field_simp

theorem identity : weight_decay_equilibrium_identity :=
  ⟨part_a, part_b, part_c, part_d⟩

theorem scaling : weight_decay_equilibrium_scaling := by
  intro N q l hN
  rw [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1
  ring

end SchedWd
end TensorEngine
