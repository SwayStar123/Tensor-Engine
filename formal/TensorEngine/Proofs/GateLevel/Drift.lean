/- Gate 2.1's drift bound: a union bound over the widths with a_k != 0, plus a nondegenerate witness. -/
import TensorEngine.Generated.GateLevel
open MeasureTheory ProbabilityTheory Matrix
namespace TensorEngine.GateLevel

theorem drift_level : TensorEngine.drift_level_identity := by
  intro Ω _ _ W a mstar t s reach hW hreach ht hs
  set F : Finset (Fin W) := Finset.univ.filter fun k => a k ≠ 0 with hF
  have hsub : {ω | ∑ k, a k * reach ω k < ∑ k, a k * mstar k} ⊆
      ⋃ k ∈ F, ({ω | a k * t ω k < a k * mstar k} ∪ {ω | a k * s ω k < a k * mstar k}) := by
    intro ω hω
    by_contra hnot
    simp only [Set.mem_iUnion, Set.mem_union, Set.mem_ofPred_eq, not_exists, not_or, not_lt] at hnot
    refine absurd (show ∑ k, a k * reach ω k < ∑ k, a k * mstar k from hω) (not_lt.mpr (Finset.sum_le_sum fun k _ => ?_))
    by_cases hk : a k = 0
    · simp [hk]
    · have h := hnot k (by simp [hF, hk])
      exact (le_min h.1 h.2).trans (hreach ω k)
  calc volume {ω | ∑ k, a k * reach ω k < ∑ k, a k * mstar k}
      ≤ volume (⋃ k ∈ F, ({ω | a k * t ω k < a k * mstar k} ∪ {ω | a k * s ω k < a k * mstar k})) :=
        measure_mono hsub
    _ ≤ ∑ k ∈ F, volume ({ω | a k * t ω k < a k * mstar k} ∪ {ω | a k * s ω k < a k * mstar k}) :=
        measure_biUnion_finset_le _ _
    _ ≤ ∑ k ∈ F, (ENNReal.ofReal (((9 : ℝ) / 200) / F.card) + ENNReal.ofReal (((1 : ℝ) / 200) / F.card)) :=
        Finset.sum_le_sum fun k hk => (measure_union_le _ _).trans <|
          add_le_add (ht k (by simpa [hF] using hk)) (hs k (by simpa [hF] using hk))
    _ = ENNReal.ofReal (((9 : ℝ) / 200) + ((1 : ℝ) / 200)) := by
        have hc : (0 : ℝ) < F.card := by exact_mod_cast hW
        rw [Finset.sum_const, nsmul_eq_mul, ← ENNReal.ofReal_add (by positivity) (by positivity),
          ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
        congr 1
        field_simp

/-- The uniform probability measure on `Fin 400`. -/
noncomputable local instance : MeasureSpace (Fin 400) := ⟨(400 : ENNReal)⁻¹ • Measure.count⟩

local instance : IsProbabilityMeasure (volume : Measure (Fin 400)) := by
  constructor
  simp [volume, Measure.count_univ, ENNReal.inv_mul_cancel]

private theorem vol_single (x : Fin 400) : (volume : Measure (Fin 400)) {x} = (400 : ENNReal)⁻¹ := by
  simp [volume]

private theorem vol_eq : (400 : ENNReal)⁻¹ = ENNReal.ofReal (1 / 400) := by
  rw [ENNReal.ofReal_div_of_pos (by norm_num), ENNReal.ofReal_one, ENNReal.ofReal_ofNat, one_div]

private theorem a_ne (k : Fin 2) : (![-1, 1] : Fin 2 → ℝ) k ≠ 0 := by
  fin_cases k <;> simp

/-- Two widths, a = (-1, 1), t and s each missing on one atom: the miss event has positive probability within its bound. -/
theorem drift_level_witness :
    let a : Fin 2 → ℝ := ![-1, 1]
    let t : Fin 400 → Fin 2 → ℝ := fun ω k => if ω = 0 then -a k else a k
    let s : Fin 400 → Fin 2 → ℝ := fun ω k => if ω = 1 then -a k else a k
    let reach : Fin 400 → Fin 2 → ℝ := fun ω k => min (a k * t ω k) (a k * s ω k) / a k
    0 < volume {ω : Fin 400 | ∑ k, a k * reach ω k < ∑ k, a k * (0 : ℝ)} ∧
      volume {ω : Fin 400 | ∑ k, a k * reach ω k < ∑ k, a k * (0 : ℝ)}
        ≤ ENNReal.ofReal (9 / 200 + 1 / 200) := by
  intro a t s reach
  have hF : (Finset.univ.filter fun k => a k ≠ 0) = Finset.univ :=
    Finset.filter_true_of_mem fun k _ => a_ne k
  have hcard : (Finset.univ.filter fun k => a k ≠ 0).card = 2 := by simp [hF]
  have hreach : ∀ ω k, min (a k * t ω k) (a k * s ω k) ≤ a k * reach ω k := fun ω k => by
    have := a_ne k
    simp only [reach]
    rw [mul_div_cancel₀ _ this]
  have hmiss : ∀ (u : Fin 400 → Fin 2 → ℝ) (x : Fin 400), (u = fun ω k => if ω = x then -a k else a k) →
      ∀ k, {ω | a k * u ω k < a k * (0 : ℝ)} ⊆ {x} := by
    intro u x hu k ω hω
    subst hu
    by_contra hne
    have hne' : ω ≠ x := hne
    simp only [Set.mem_ofPred_eq, mul_zero, hne', ite_false] at hω
    nlinarith [mul_self_nonneg (a k)]
  refine ⟨?_, drift_level (Ω := Fin 400) 2 a (fun _ => 0) t s reach (by rw [hcard]; norm_num) hreach ?_ ?_⟩
  · refine lt_of_lt_of_le ?_ (measure_mono (s := {0}) ?_)
    · rw [vol_single]
      simp
    · intro ω hω
      have : ω = 0 := hω
      subst this
      simp only [Set.mem_ofPred_eq, reach, t, s, Fin.sum_univ_two]
      simp [a]
  · intro k _
    refine (measure_mono (hmiss t 0 rfl k)).trans ?_
    rw [vol_single, hcard, vol_eq]
    exact ENNReal.ofReal_le_ofReal (by norm_num)
  · intro k _
    refine (measure_mono (hmiss s 1 rfl k)).trans ?_
    rw [vol_single, hcard, vol_eq]
    exact ENNReal.ofReal_le_ofReal (by norm_num)

end TensorEngine.GateLevel
