/- Gate 1a.1's group-sequential looks: spending alpha / 2^(k+1) at look k, composed with the per-look levels. -/
import TensorEngine.Proofs.GateLevel.Compose
import TensorEngine.Proofs.GateLevel.Drift
open MeasureTheory ProbabilityTheory Matrix
namespace TensorEngine.GateLevel

private lemma spent_sum (α : ℝ) (m : ℕ) : ∑ k ∈ Finset.range m, α / 2 ^ (k + 1) = α - α / 2 ^ m := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ, ih]
    field_simp
    ring

theorem spent_level : TensorEngine.spent_level_identity := by
  intro Ω _ _ looks α E hα hE
  refine ⟨?_, by norm_num⟩
  rw [show (⋃ k < looks, E k) = ⋃ k ∈ Finset.range looks, E k by ext; simp]
  calc volume (⋃ k ∈ Finset.range looks, E k)
      ≤ ∑ k ∈ Finset.range looks, volume (E k) := measure_biUnion_finset_le _ _
    _ ≤ ∑ k ∈ Finset.range looks, ENNReal.ofReal (α / 2 ^ (k + 1)) :=
        Finset.sum_le_sum fun k hk => hE k (Finset.mem_range.mp hk)
    _ = ENNReal.ofReal (∑ k ∈ Finset.range looks, α / 2 ^ (k + 1)) :=
        (ENNReal.ofReal_sum_of_nonneg fun k _ => by positivity).symm
    _ ≤ ENNReal.ofReal α := by
        rw [spent_sum]
        exact ENNReal.ofReal_le_ofReal (sub_le_self _ (by positivity))

/-- The uniform probability measure on `Fin 4`. -/
noncomputable local instance fin4Space : MeasureSpace (Fin 4) := ⟨(4 : ENNReal)⁻¹ • Measure.count⟩

local instance fin4Prob : IsProbabilityMeasure (volume : Measure (Fin 4)) := by
  constructor
  simp [volume, Measure.count_univ, ENNReal.inv_mul_cancel]

private theorem vol_card (s : Finset (Fin 4)) : volume (↑s : Set (Fin 4)) = ENNReal.ofReal (s.card / 4) := by
  simp only [volume, Measure.smul_apply, Measure.count_apply_finset, smul_eq_mul]
  rw [ENNReal.ofReal_div_of_pos (by norm_num), ENNReal.ofReal_natCast, ENNReal.ofReal_ofNat, div_eq_mul_inv,
    mul_comm]

/-- Two looks at alpha = 1 with events of probability 1/2 and 1/4 (each spending exactly its share): the union has
    positive probability, within alpha. -/
theorem spent_level_witness :
    let E : ℕ → Set (Fin 4) := fun k => ↑(if k = 0 then {0, 1} else {2} : Finset (Fin 4))
    (∀ k < 2, volume (E k) ≤ ENNReal.ofReal (1 / 2 ^ (k + 1))) ∧
      0 < volume (⋃ k < 2, E k) ∧ volume (⋃ k < 2, E k) ≤ ENNReal.ofReal 1 := by
  intro E
  have hE : ∀ k < 2, volume (E k) ≤ ENNReal.ofReal (1 / 2 ^ (k + 1)) := by
    intro k hk
    interval_cases k
    · simp only [E, ite_true, vol_card]
      exact ENNReal.ofReal_le_ofReal (by norm_num)
    · simp only [E, vol_card]
      exact ENNReal.ofReal_le_ofReal (by norm_num)
  refine ⟨hE, lt_of_lt_of_le ?_ (measure_mono (Set.subset_iUnion₂ (s := fun k (_ : k < 2) => E k) 0 (by norm_num))),
    (spent_level 2 1 E zero_le_one hE).1⟩
  simp only [E, ite_true, vol_card]
  simp

/-- A rejection at some look k < looks, each look's event within alpha / 2^(k+1). -/
private lemma some_look {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {looks : ℕ} {α : ℝ} (P : ℕ → Ω → Prop) (hα : 0 ≤ α)
    (h : ∀ k < looks, volume {ω | P k ω} ≤ ENNReal.ofReal (α / 2 ^ (k + 1))) :
    volume {ω | ∃ k < looks, P k ω} ≤ ENNReal.ofReal α :=
  (measure_mono (by rintro ω ⟨k, hk, hP⟩; exact Set.mem_biUnion hk hP)).trans
    (spent_level looks α (fun k => {ω | P k ω}) hα h).1

/-- `certified_rejection_level` at each look, on the first n_k seeds. -/
theorem sequential_rejection_level : TensorEngine.sequential_rejection_level_identity := by
  intro Ω _ _ W d looks n thr q α v M last amp G θ y Sinv hα hv hcol hθ hnq Z zbar S hI hP hSI hlev
  exact some_look _ hα fun k hk => certified_rejection_level W d (n k) (thr k) (q k) (α / 2 ^ (k + 1)) v M last
    amp G θ (fun ω s => y ω s) (Sinv k) (hnq k hk).1 (hnq k hk).2 hv hcol hθ (hI k hk) (hP k hk) (hSI k hk)
    (hlev k hk)

/-- `exact_law_level` at each look. -/
theorem sequential_exact_level : TensorEngine.sequential_exact_level_identity := by
  intro Ω _ _ d looks n thr q α z Sinv hα hq hlev
  exact some_look _ hα fun k hk => exact_law_level d (n k) (thr k) (q k) _ (z k) (Sinv k) (hq k hk) (hlev k hk)

/-- `drift_level` at each look, the shares scaled by 2^-(k+1). -/
theorem sequential_drift_level : TensorEngine.sequential_drift_level_identity := by
  intro Ω _ _ W looks a mstar t s reach bound J hW hreach hjoint ht hs hJ
  refine some_look _ (by norm_num) fun k hk => ?_
  refine (drift_level_shares W a mstar (t k) (s k) (reach k) (bound k) (J k) (3 / 500 / 2 ^ (k + 1))
    (3 / 125 / 2 ^ (k + 1)) (1 / 200 / 2 ^ (k + 1)) (3 / 200 / 2 ^ (k + 1)) (by positivity) (by positivity)
    (by positivity) (by positivity) hW (hreach k hk) (hjoint k hk) (ht k hk) (hs k hk) (hJ k hk)).trans
    (le_of_eq (congrArg ENNReal.ofReal ?_))
  ring

end TensorEngine.GateLevel
