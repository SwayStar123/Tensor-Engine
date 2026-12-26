import TensorEngine.Proofs.RouteFlips.Gaussian
import TensorEngine.Proofs.RouteFlips.TwoScale
import TensorEngine.Proofs.Blocks.MqaG
import TensorEngine.Proofs.Programs.OddGauss

/-!
# Exposure at init and reversed rankings
Under a measure-preserving action of the member permutations on the draw that permutes the ranking keys, with an
almost surely strict cutoff, each member is selected by the executed top-`k` with probability exactly `k / N`
(`exact_rate`); a Gaussian router's read, through any permutation-equivariant injective map, is such a draw
(`linear_rate`). This is the expected share only: its
concentration over positions is not claimed. A fresh read's negation is fresh (`neg_fresh`), so a decreasing map
of it is ranked by a fresh read.
-/

open MeasureTheory ProbabilityTheory Finset

noncomputable section
namespace TensorEngine.RouteFlips.Exposure
open TensorEngine.Programs TensorEngine.RouteFlips.Gaussian

variable {N k : ℕ} {Ω : Type*} [MeasurableSpace Ω]

/-- The draws at which member `i` is selected. -/
def hit (K : Ω → Fin N → ℝ) (k : ℕ) (i : Fin N) : Set Ω :=
  {w | i ∈ Ops.routeSel (K w) k none}

theorem hit_meas {K : Ω → Fin N → ℝ} (hm : Measurable K) (k : ℕ) (i : Fin N) :
    MeasurableSet (hit K k i) := by
  let C := fun w a b => decide (¬ K w a + 0 < K w b + 0)
  let S : Set (Fin N → Fin N → Bool) :=
    {c | i ∈ (((List.finRange N).mergeSort c).take k).toFinset}
  have mc : Measurable C := by
    refine measurable_pi_iff.mpr fun a => measurable_pi_iff.mpr fun b => ?_
    have h : (fun w => C w a b) = fun w => if K w a < K w b then false else true := by
      funext w
      by_cases hw : K w a < K w b
      · simp [C, hw]
      · simp [C, hw, not_lt.mp hw]
    rw [h]
    exact Measurable.ite (measurableSet_lt ((measurable_pi_apply a).comp hm)
      ((measurable_pi_apply b).comp hm)) measurable_const measurable_const
  change MeasurableSet (C ⁻¹' S)
  exact mc (Set.to_countable S).measurableSet

/-- A strict cutoff: some `k`-set beats every other entry. -/
def Clear (k : ℕ) (s : Fin N → ℝ) : Prop := ∃ A, StrictTopK k A s

theorem clear_of_injective {s : Fin N → ℝ} (hk : k ≤ N) (hs : Function.Injective s) : Clear k s := by
  refine ⟨Ops.routeSel s k none, (Ops.routeSel_card _ _ _).trans (min_eq_left hk), ?_⟩
  intro i hi j hj
  have h := Ops.routeSel_key_ge s k none i hi j hj
  simp only [add_zero] at h
  exact lt_of_le_of_ne h (fun he => hj ((hs he).symm ▸ hi))

theorem selected_perm {s : Fin N → ℝ} (hc : Clear k s) (π : Equiv.Perm (Fin N)) (i : Fin N) :
    i ∈ Ops.routeSel (s ∘ π) k none ↔ π i ∈ Ops.routeSel s k none := by
  obtain ⟨A, ha⟩ := hc
  let B := A.map π.symm.toEmbedding
  have mem (j : Fin N) : j ∈ B ↔ π j ∈ A := by
    constructor
    · intro hj
      obtain ⟨a, h, rfl⟩ := Finset.mem_map.mp hj
      simpa using h
    · intro h
      exact Finset.mem_map.mpr ⟨π j, h, π.symm_apply_apply j⟩
  have hb : StrictTopK k B (s ∘ π) :=
    ⟨by simpa [B] using ha.1, fun a h b h' => ha.2 _ ((mem a).mp h) _ (fun he => h' ((mem b).mpr he))⟩
  have eqA : Ops.routeSel s k none = A := routeSel_comp_eq_of_strictTopK k A s id strictMono_id ha
  have eqB : Ops.routeSel (s ∘ π) k none = B := routeSel_comp_eq_of_strictTopK k B (s ∘ π) id strictMono_id hb
  rw [eqA, eqB]
  exact mem i

variable {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Exchangeable keys with an almost surely strict cutoff: every member is selected with probability `k / N`. -/
theorem exact_rate {K : Ω → Fin N → ℝ} (hk : k ≤ N) (τ : Equiv.Perm (Fin N) → Ω → Ω)
    (hp_law : ∀ π, MeasurePreserving (τ π) μ μ) (hd_keys : ∀ π w, K (τ π w) = K w ∘ π)
    (hr_meas : Measurable K) (hp_gap : ∀ᵐ w ∂μ, Clear k (K w)) (i : Fin N) :
    μ.real (hit K k i) = (k : ℝ) / N := by
  have same (j : Fin N) : μ.real (hit K k j) = μ.real (hit K k i) := by
    let π := Equiv.swap j i
    have hji : π j = i := Equiv.swap_apply_left j i
    have pre := (hp_law π).measure_preimage (hit_meas hr_meas k j).nullMeasurableSet
    have pr : μ.real (τ π ⁻¹' hit K k j) = μ.real (hit K k j) := congrArg ENNReal.toReal pre
    rw [← pr]
    apply measureReal_congr
    filter_upwards [hp_gap] with w hw
    apply propext
    change j ∈ Ops.routeSel (K (τ π w)) k none ↔ i ∈ Ops.routeSel (K w) k none
    rw [hd_keys, selected_perm hw, hji]
  have mass (w : Ω) : (∑ j, (hit K k j).indicator (1 : Ω → ℝ) w) = (k : ℝ) := by
    have term (j : Fin N) : (hit K k j).indicator (1 : Ω → ℝ) w =
        if j ∈ Ops.routeSel (K w) k none then (1 : ℝ) else 0 := by
      by_cases h : j ∈ Ops.routeSel (K w) k none <;> simp [Set.indicator, hit, h]
    simp_rw [term]
    rw [sum_ite_mem, univ_inter, sum_const, Ops.routeSel_card, min_eq_left hk]
    simp
  have total : (∑ j, μ.real (hit K k j)) = (k : ℝ) := by
    calc
      _ = ∑ j, ∫ w, (hit K k j).indicator (1 : Ω → ℝ) w ∂μ :=
        sum_congr rfl fun j _ => (integral_indicator_one (hit_meas hr_meas k j)).symm
      _ = ∫ w, ∑ j, (hit K k j).indicator (1 : Ω → ℝ) w ∂μ :=
        (integral_finsetSum _ fun j _ => (integrable_const (1 : ℝ)).indicator (hit_meas hr_meas k j)).symm
      _ = _ := by simp [mass]
  have hN : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr i.pos.ne'
  have eq : (N : ℝ) * μ.real (hit K k i) = k := by
    rw [← total, sum_congr rfl fun j _ => same j]
    simp
  field_simp
  linarith

lemma inj_meas : MeasurableSet {y : Fin N → ℝ | Function.Injective y} := by
  have e : {y : Fin N → ℝ | Function.Injective y} = ⋂ i, ⋂ j, {y | y i = y j → i = j} := by
    ext y
    simp [Function.Injective]
  rw [e]
  refine MeasurableSet.iInter fun i => MeasurableSet.iInter fun j => ?_
  by_cases h : i = j
  · simp [h]
  · have e' : {y : Fin N → ℝ | y i = y j → i = j} = {y | y i = y j}ᶜ := by
      ext y
      simp [h]
    rw [e']
    exact (measurableSet_eq_fun (measurable_pi_apply i) (measurable_pi_apply j)).compl

/-- A Gaussian router read on a nonzero input (`linear_fresh`), through any measurable map of the scores that commutes
with the member permutations and keeps distinct scores distinct (an elementwise strictly monotone map, a softmax),
selects each member with probability `k / N`. -/
theorem linear_rate {n : ℕ} {σ : ℝ} (hσ : 0 < σ) {x : Fin n → ℝ} (hx : x ≠ 0) (hk : k ≤ N)
    (F : (Fin N → ℝ) → Fin N → ℝ) (hF : Measurable F) (hF_perm : ∀ (π : Equiv.Perm (Fin N)) y, F (y ∘ π) = F y ∘ π)
    (hF_inj : ∀ y, Function.Injective y → Function.Injective (F y)) (i : Fin N) :
    (Measure.pi fun _ : Fin N => stdPi n).real (hit (fun W => F (Ops.linear σ W x)) k i) = (k : ℝ) / N := by
  have hf := linear_fresh (N := N) σ x
  have hS : 0 < σ * Real.sqrt (∑ j, x j ^ 2) := by
    obtain ⟨j, hj⟩ := Function.ne_iff.mp hx
    have hj2 : 0 < x j ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hj))
    exact mul_pos hσ (Real.sqrt_pos.2 (lt_of_lt_of_le hj2
      (single_le_sum (fun i _ => sq_nonneg (x i)) (mem_univ j))))
  refine exact_rate hk (fun π W => W ∘ π) (fun π => ⟨measurable_pi_iff.mpr fun i => measurable_pi_apply (π i),
    Blocks.pi_map_inj (stdPi n) π.injective⟩) (fun π W => by
      simp only [Function.comp_apply]
      rw [show Ops.linear σ (W ∘ π) x = Ops.linear σ W x ∘ π by funext e; simp [Ops.linear_apply], hF_perm])
    (hF.comp hf.1) ?_ i
  have hinj : ∀ᵐ y ∂(stdPi N).map (scale (σ * Real.sqrt (∑ j, x j ^ 2))), Function.Injective y := by
    rw [ae_map_iff (scale_meas _).aemeasurable inj_meas]
    filter_upwards [distinct_ae N] with z hz a b hab
    exact hz (mul_left_cancel₀ hS.ne' (by simpa [scale] using hab))
  rw [← hf.2] at hinj
  filter_upwards [ae_of_ae_map hf.1.aemeasurable hinj] with W hW
  exact clear_of_injective hk (hF_inj _ hW)

omit [IsProbabilityMeasure μ] in
/-- The negation of a fresh read is a fresh read at the same scale. -/
theorem neg_fresh {s : Ω → Fin N → ℝ} {S : ℝ} (hs : Fresh μ s S) : Fresh μ (fun w => -s w) S := by
  have hneg : (stdPi N).map (fun z => -z) = stdPi N := by
    have h := (flipA_measurePreserving (univ : Finset (Fin N))).map_eq
    have e : flipA (univ : Finset (Fin N)) = fun z => -z := by
      funext z i
      simp [flipA]
    rwa [e] at h
  refine ⟨hs.1.neg, ?_⟩
  have hc : (fun w => -s w) = (fun z : Fin N → ℝ => -z) ∘ s := rfl
  have hcomm : (fun z : Fin N → ℝ => -z) ∘ scale S = scale S ∘ (fun z => -z) := by
    funext z i
    simp [scale]
  rw [hc, ← Measure.map_map measurable_neg hs.1, hs.2, Measure.map_map measurable_neg (scale_meas S), hcomm,
    ← Measure.map_map (scale_meas S) measurable_neg, hneg]

end TensorEngine.RouteFlips.Exposure
