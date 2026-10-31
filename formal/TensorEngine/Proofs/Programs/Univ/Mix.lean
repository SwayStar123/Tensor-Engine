/- Mixed matrix laws (task 41): `mixLaw μ S` draws the matrices in S iid μ and the others iid N(0, 1). It is `iidLaw μ`
   for S = univ and `matsLaw` for S = ∅; entries stay standardised and in a common `InClass`, and for a sub-Gaussian μ
   every matrix has operator norm ≤ 8 √(max c 1) with probability → 1. -/
import TensorEngine.Proofs.Programs.Univ.OpNorm
import TensorEngine.Proofs.Programs.Univ.Laws

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ}

/-- The matrices in S iid μ, the others iid N(0, 1). -/
def mixLaw (μ : Measure ℝ) (S : Finset (Fin M)) (n : ℕ) : Measure (Idx M n → ℝ) :=
  prodLaw fun e => if e.1 ∈ S then μ else gaussianReal 0 1

@[simp] theorem mixLaw_univ (μ : Measure ℝ) (n : ℕ) : mixLaw μ (Finset.univ : Finset (Fin M)) n = iidLaw μ M n := by
  simp [mixLaw, prodLaw, iidLaw]

@[simp] theorem mixLaw_empty (μ : Measure ℝ) (n : ℕ) : mixLaw μ (∅ : Finset (Fin M)) n = matsLaw M n := by
  simp [mixLaw, prodLaw]
  rfl

instance isProbabilityMeasure_mixLaw (μ : Measure ℝ) [IsProbabilityMeasure μ] (S : Finset (Fin M)) (n : ℕ) :
    IsProbabilityMeasure (mixLaw μ S n) := by
  have : ∀ e : Idx M n, IsProbabilityMeasure (if e.1 ∈ S then μ else gaussianReal 0 1) := fun e => by
    split_ifs <;> infer_instance
  unfold mixLaw
  infer_instance

/-- Every entry law of `mixLaw` lies in a class containing μ and N(0, 1). -/
theorem inClass_mix {m : ℕ → ℝ} {μ : Measure ℝ} (hμ : InClass m μ) (hγ : InClass m (gaussianReal 0 1))
    (S : Finset (Fin M)) {n : ℕ} (e : Idx M n) : InClass m (if e.1 ∈ S then μ else gaussianReal 0 1) := by
  split_ifs
  exacts [hμ, hγ]

/-- Every entry law of `mixLaw` is standardised. -/
theorem std_mix {μ : Measure ℝ} (hμ : Std μ) (S : Finset (Fin M)) {n : ℕ} (e : Idx M n) :
    Std (if e.1 ∈ S then μ else gaussianReal 0 1) := by
  split_ifs
  exacts [hμ, std_gaussian]

theorem hasSubgaussianMGF_gaussian : HasSubgaussianMGF id 1 (gaussianReal 0 1) :=
  ⟨fun t => by simpa using integrable_exp_mul_gaussianReal (μ := 0) (v := 1) t, fun t => by simp [mgf_id_gaussianReal]⟩

/-- Sub-Gaussian μ: every matrix of `mixLaw`, scaled by 1/√n, has operator norm ≤ 8 √(max c 1) w.p. → 1. -/
theorem opNormBound_mixLaw {μ : Measure ℝ} [IsProbabilityMeasure μ] {c : NNReal}
    (hμ : HasSubgaussianMGF id c μ) (S : Finset (Fin M)) : Stab.OpNormBound M (fun n => mixLaw μ S n) := by
  refine ⟨8 * Real.sqrt ((max c 1 : NNReal) : ℝ), fun w => ?_⟩
  have hpow : Tendsto (fun n : ℕ => ENNReal.ofReal ((81 * Real.exp (-8)) ^ n)) atTop (𝓝 0) := by
    have := ENNReal.tendsto_ofReal
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by positivity : 0 ≤ 81 * Real.exp (-8)) Stab.eighty_one_exp_lt_one)
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hpow (fun _ => zero_le) fun n => ?_
  have : ∀ e : Idx M n, IsProbabilityMeasure (if e.1 ∈ S then μ else gaussianReal 0 1) := fun e => by
    split_ifs <;> infer_instance
  refine opNorm_bad_le_subG (c := max c 1) (ν := fun e : Idx M n => if e.1 ∈ S then μ else gaussianReal 0 1)
    (fun e => ?_) w
  split_ifs
  · exact subG_mono (le_max_left _ _) hμ
  · exact subG_mono (le_max_right _ _) hasSubgaussianMGF_gaussian

end TensorEngine.Programs.Univ
