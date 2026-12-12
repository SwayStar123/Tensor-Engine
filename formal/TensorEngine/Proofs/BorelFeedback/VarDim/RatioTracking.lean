import TensorEngine.Proofs.BorelFeedback.VarDim.Schedules
import TensorEngine.Proofs.BorelFeedback.VarDim.BoundedModeTransfer

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward VardimRate

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
  {P : Program C M L} {c : C} {f : Row K × Row L → ℝ}
  {n : ℕ → PosProfile C} {w : ℕ → ℝ} {ρ : C → ℝ}

/-- The finite initial part of a ratio schedule can be included in the tail constant. -/
lemma schedule_range_tails (hρ : ∀ c, 0 < ρ c) (hs : RatioSchedule n w ρ)
    (ht : LocalTails P ρ c f (allDraws M)) :
    P.Tails (Filter.principal (Set.range n)) .source K c f (fun _ => P.balanced ρ) (allDraws M) := by
  have hn : Tendsto n atTop (ratioFilter C (normalise ρ)) := by
    apply tendsto_comap_iff.2
    have h := (continuousAt_normalise hρ).tendsto.comp (tendsto_pi_nhds.2 hs.2)
    exact h.congr (fun j => by
      simp only [Function.comp_apply,minimumRatios_eq,normalise_div (hs.1 j)])
  intro ε hε s
  obtain ⟨A,hA,h⟩ := ht ε hε s
  obtain ⟨N,hN⟩ := Filter.eventually_atTop.1 (hn.eventually h)
  let a (j : ℕ) := (minDim (n j).1 : ℝ≥0∞)^s
  let B := ∑ j ∈ Finset.range N, a j
  have hB : B ≠ ⊤ := ENNReal.sum_ne_top.2 fun j _ => ENNReal.pow_ne_top (by simp)
  refine ⟨A+B,ENNReal.add_ne_top.2 ⟨hA,hB⟩,Filter.eventually_principal.2 ?_⟩
  rintro _ ⟨j,rfl⟩
  by_cases hj : N ≤ j
  · exact (hN j hj).trans (ENNReal.div_le_div_right le_self_add _)
  · have hJ : a j ≤ B := Finset.single_le_sum (f := a) (fun _ _ => bot_le)
      (Finset.mem_range.2 (lt_of_not_ge hj))
    have ha : a j ≠ 0 := pow_ne_zero _ (Nat.cast_ne_zero.mpr (minDim_pos (n j).2).ne')
    have hfin : a j ≠ ⊤ := ENNReal.pow_ne_top (by simp)
    exact (prob_le_one).trans ((ENNReal.div_self ha hfin).symm.trans_le
      (ENNReal.div_le_div_right (hJ.trans (le_add_self)) _))

/-- The schedule has one global width budget, including the finitely many early profiles. -/
lemma schedule_global_bounds (hρ : ∀ c, 0 < ρ c) (hs : RatioSchedule n w ρ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ j, 1 + (Width (n j) : ℝ) ≤ B * (minDim (n j).1 : ℝ)^1 ∧
      w j ≤ B * (minDim (n j).1 : ℝ) := by
  obtain ⟨R,a,ha,hev⟩ := eventually_balanced_minDim hρ hs.2
  let m (j : ℕ) := (minDim (n j).1 : ℝ)
  let W (j : ℕ) := 1 + (Width (n j) : ℝ)
  have hm (j : ℕ) : 0 < m j := Nat.cast_pos.2 (minDim_pos (n j).2)
  have hb : IsBoundedUnder (· ≤ ·) atTop (fun j => max (W j) (w j) / m j) := by
    refine ⟨max (1+R) (1/a), Filter.eventually_map.2 ?_⟩
    filter_upwards [hev] with j hj
    refine (div_le_iff₀ (hm j)).2 ?_
    rw [max_mul_of_nonneg _ _ (hm j).le]
    apply max_le_max
    · obtain ⟨i,_,hi⟩ := Finset.exists_mem_eq_sup Finset.univ Finset.univ_nonempty (n j).1
      unfold W
      rw [show Width (n j) = (n j).1 i from hi,add_mul,one_mul]
      exact add_le_add hj.1.one_le (hj.1.upper i)
    · rw [one_div, ← div_eq_inv_mul, le_div_iff₀ ha, mul_comm]
      exact hj.2.2
  obtain ⟨B,hB⟩ := hb.bddAbove_range
  refine ⟨|B|,abs_nonneg _,fun j => ?_⟩
  rw [pow_one]
  exact max_le_iff.1 ((div_le_iff₀ (hm j)).1
    ((hB (Set.mem_range_self j)).trans (le_abs_self B)))

lemma schedule_min_summable (hρ : ∀ c, 0 < ρ c) (hs : RatioSchedule n w ρ)
    {s : ℕ} (h : Summable (fun j => (w j)⁻¹ ^ s)) :
    Summable (fun j => ((minDim (n j).1 : ℝ)⁻¹) ^ s) := by
  obtain ⟨B,hB,hb⟩ := schedule_global_bounds hρ hs
  refine Summable.of_nonneg_of_le (fun _ => by positivity) (fun j => ?_) (h.mul_left (B^s))
  rw [← mul_pow,← div_eq_mul_inv]
  refine pow_le_pow_left₀ (by positivity) ?_ _
  rw [le_div_iff₀ (hs.1 j),← div_eq_inv_mul,div_le_iff₀ (Nat.cast_pos.2 (minDim_pos (n j).2))]
  exact (hb j).2

end TensorEngine.BorelFeedback.VarDim
