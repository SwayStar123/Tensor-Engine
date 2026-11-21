import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import TensorEngine.Proofs.Programs.Outer.Lang
import TensorEngine.Proofs.Programs.OuterRate.Complete

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- The one common uniform draw in P74 §8. -/
def uniformCopyLaw : Measure ℝ := volume.restrict (Set.Ioc 0 1)

def rareScalar (n : ℕ) (u : ℝ) : ℝ := if u ≤ 1 / (n : ℝ) then 1 else 0

/-- The globally Lipschitz scalar projection, used as an order-zero register then averaged. -/
def copyReadout (n : ℕ) (t : ℝ) : ℝ :=
  let ψ : Outer.Kern (fun _ => 0) := fun _ _ _ => t
  (∑ i : Fin n, Outer.reg (fun _ => 0) ψ (fun _ : Fin n => (0 : Fin 0 → ℝ)) 0 i) / n

theorem copyReadout_eq {n : ℕ} (hn : 0 < n) (t : ℝ) : copyReadout n t = t := by
  let ψ : Outer.Kern (fun _ => 0) := fun _ _ _ => t
  let G : Fin n → Fin 0 → ℝ := fun _ => 0
  have hreg (i : Fin n) : Outer.reg (fun _ => 0) ψ G 0 i = t := by
    rw [Outer.reg_of_le _ _ _ le_rfl]
    simp [ψ]
  change (∑ i, Outer.reg (fun _ => 0) ψ G 0 i) / n = t
  simp_rw [hreg]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ t (Nat.cast_ne_zero.mpr hn.ne')]

/-- The nested exceptional intervals leave each positive sample point after finitely many widths. -/
theorem rareScalar_ae_rate :
    ∀ᵐ u ∂uniformCopyLaw, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * rareScalar n u) atTop (𝓝 0) := by
  have hmem : ∀ᵐ u ∂uniformCopyLaw, u ∈ Set.Ioc (0 : ℝ) 1 :=
    ae_restrict_mem measurableSet_Ioc
  filter_upwards [hmem] with u hu
  -- Once the cutoff drops below this positive draw, every scaled scalar is zero.
  have hcut : ∀ᶠ n : ℕ in atTop, 1 / (n : ℝ) < u :=
    (tendsto_one_div_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually (gt_mem_nhds hu.1)
  intro ε _
  refine tendsto_const_nhds.congr' ?_
  filter_upwards [hcut] with n hn
  simp only [rareScalar, if_neg (not_le.mpr hn), mul_zero]

/-- At positive widths the copy output equals one on an interval of length exactly 1/n. -/
theorem copyReadout_fails_complete :
    ¬ RootRate (fun _ => uniformCopyLaw) (fun n u => copyReadout n (rareScalar n u)) := by
  intro h
  let bad (n : ℕ) : Set ℝ := {u | 1 ≤ |copyReadout n (rareScalar n u)|}
  -- At ε = 1/2 and δ = 1 the complete-rate threshold is exactly one.
  have hsum : Rate.SummableRate (fun m => uniformCopyLaw (bad (m + 1))) := by
    simpa only [bad, neg_add_cancel, Real.rpow_zero, one_mul] using
      h (1 / 2) (by norm_num) 1 zero_lt_one
  have hmass (n : ℕ) (hn : 0 < n) : (uniformCopyLaw (bad n)).toReal = 1 / (n : ℝ) := by
    -- The copy reaches one precisely on the lower half-line ending at the cutoff.
    have hevent : bad n = Set.Iic (1 / (n : ℝ)) := by
      ext u
      change (1 ≤ |copyReadout n (rareScalar n u)|) ↔ u ≤ 1 / (n : ℝ)
      rw [copyReadout_eq hn, rareScalar]
      -- Evaluate the indicator at its defining cutoff, including equality in the one case.
      by_cases hu : u ≤ 1 / (n : ℝ)
      · rw [ite_eq_left hu, abs_one]
        exact iff_of_true le_rfl hu
      · rw [ite_eq_right hu, abs_zero]
        exact iff_of_false (not_le.mpr zero_lt_one) hu
    have hle : 1 / (n : ℝ) ≤ 1 := by
      apply (div_le_one (Nat.cast_pos.mpr hn)).2
      exact_mod_cast Nat.succ_le_of_lt hn
    -- Restriction to the uniform interval cuts this half-line down to (0, 1/n].
    rw [hevent, uniformCopyLaw, Measure.restrict_apply measurableSet_Iic,
      Set.Iic_inter_Ioc_of_le hle, Real.volume_Ioc, sub_zero,
      ENNReal.toReal_ofReal (by positivity : 0 ≤ 1 / (n : ℝ))]
  -- Summability of the positive-width probabilities would sum the harmonic series.
  apply Real.not_summable_one_div_natCast
  apply (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 1).mp
  exact (ENNReal.summable_toReal hsum).congr fun m => hmass (m + 1) (Nat.succ_pos m)

/-- P74 Prop 8.1 refutes coupling-free strengthening of TP4b Thm 2.6.10 [TP4b:1219-1239] under Def 1.2.5 [TP4b:433]. -/
theorem nexort_as_init_counterexample :
    (∀ᵐ u ∂uniformCopyLaw, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * rareScalar n u) atTop (𝓝 0)) ∧
    ¬ RootRate (fun _ => uniformCopyLaw) (fun n u => copyReadout n (rareScalar n u)) :=
  ⟨rareScalar_ae_rate, copyReadout_fails_complete⟩

end TensorEngine.Programs.OuterRate
