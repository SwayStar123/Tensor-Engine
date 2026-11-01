/- Genuine iid Gaussian initial data for the deep linear, three-layer μP network.
   The input and readout vectors remain random, as does the full hidden matrix. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.NetLaw.Sgd
import TensorEngine.Proofs.NetLaw.Sym
import TensorEngine.Proofs.LongTraining.RateHorizon

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section
namespace TensorEngine.LongTraining
open Programs Programs.GenX Programs.Stab

abbrev GaussianNetwork (n : ℕ) :=
  (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)

/-- The actual SGD output, with all three layers updated and squared-loss target `y`. -/
def gaussianLinearOutput (η y : ℝ) (n : ℕ) (θ : GaussianNetwork n) (t : ℕ) : ℝ :=
  let S := sgdRun id (fun _ => 1) (fun f => f - y) η θ t
  netOut id S.2.1 S.1 S.2.2 ![1, 0]

/-- The canonical tensor-program output limit at time `t`. -/
def gaussianLinearLimit (η y : ℝ) (t : ℕ) : ℝ :=
  limitOutput id (fun _ => 1) (fun f => f - y) η t t

lemma gaussianLinearOutput_fixed (η y : ℝ) (t : ℕ) :
    CvP (fun n => netLawD 2 n) (fun n θ => gaussianLinearOutput η y n θ t)
      (gaussianLinearLimit η y t) := by
  apply sgd_out_limit_netLaw id (fun _ => 1) (fun f => f - y)
    measurable_id measurable_const (by fun_prop) η t t
  exact tExec_out_limit_free ⟨1, zero_le_one, by simp⟩
    ⟨0, le_rfl, by simp⟩ (B := 1) (by simp) ⟨1, zero_le_one, by simp⟩ le_rfl

lemma gaussianLinearOutput_zero (η y : ℝ) (n : ℕ) (θ : GaussianNetwork n) :
    gaussianLinearOutput η y n θ 0 = netOut id θ.2.1 θ.1 θ.2.2 ![1, 0] := rfl

/-- The Gaussian output at initialization tends to zero by the exact readout-sign symmetry. -/
lemma gaussianLinearOutput_init (η y : ℝ) :
    CvP (fun n => netLawD 2 n) (fun n θ => gaussianLinearOutput η y n θ 0) 0 := by
  have h := gaussianLinearOutput_fixed η y 0
  have hz := CvP.eq_zero_of_odd (fun n => measurable_netOut measurable_id n)
    (fun n (θ : GaussianNetwork n) => (θ.1, θ.2.1, -θ.2.2))
    (fun n => netLawD_flipV 2 n)
    (fun n θ => netOut_neg_v id θ.2.1 θ.1 θ.2.2 _) h
  rwa [hz] at h

lemma measurableSet_opNormLe (n : ℕ) (C : ℝ) :
    MeasurableSet {W : Fin n → Fin n → ℝ | OpNormLe W C} := by
  have he : {W : Fin n → Fin n → ℝ | OpNormLe W C} =
      ⋂ v : Fin n → ℝ, {W | (∑ i, (∑ j, W i j * v j) ^ 2) ≤ C ^ 2 * ∑ j, v j ^ 2} := by
    ext W
    simp only [Set.mem_setOf_eq, Set.mem_iInter, OpNormLe]
  rw [he]
  exact (isClosed_iInter fun v => isClosed_le (by fun_prop) continuous_const).measurableSet

lemma netLawD_map_W (d n : ℕ) :
    (netLawD d n).map (fun θ => θ.2.1) = Limits.weightLaw n n :=
  ((measurePreserving_fst (μ := Limits.weightLaw n n) (ν := stdPi n)).comp
    (measurePreserving_snd (μ := Limits.weightLaw n d)
      (ν := (Limits.weightLaw n n).prod (stdPi n)))).map_eq

/-- A full iid Gaussian hidden matrix has bounded normalized operator norm with probability tending to one. -/
lemma gaussianNetwork_opNorm :
    Tendsto (fun n => netLawD 2 n {θ | ¬ OpNormLe
      (fun i j => θ.2.1 i j / Real.sqrt n) 8}) atTop (𝓝 0) := by
  have h := opNormBoundC_eight 1 (0 : Fin 1)
  apply h.congr
  intro n
  have hS : MeasurableSet {W : Fin n → Fin n → ℝ |
      ¬ OpNormLe (fun i j => W i j / Real.sqrt n) 8} :=
    ((measurableSet_opNormLe n 8).preimage (by fun_prop)).compl
  change matsLaw 1 n ((fun Ws => blk Ws (0 : Fin 1)) ⁻¹'
    {W : Fin n → Fin n → ℝ | ¬ OpNormLe (fun i j => W i j / Real.sqrt n) 8}) =
    netLawD 2 n ((fun θ => θ.2.1) ⁻¹'
    {W : Fin n → Fin n → ℝ | ¬ OpNormLe (fun i j => W i j / Real.sqrt n) 8})
  rw [← Measure.map_apply (measurable_blk (0 : Fin 1)) hS, matsLaw_map_blk]
  rw [← netLawD_map_W 2 n, Measure.map_apply (by fun_prop) hS]

/-- An initial event with dimension-independent bounds and a prescribed small output. -/
def GaussianLinearInit (δ : ℝ) {n : ℕ} (θ : GaussianNetwork n) : Prop :=
  (9 / 16 : ℝ) ≤ ms (fun i => θ.1 i 0) ∧ ms (fun i => θ.1 i 0) ≤ 25 / 16 ∧
  (9 / 16 : ℝ) ≤ ms θ.2.2 ∧ ms θ.2.2 ≤ 25 / 16 ∧
  OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8 ∧
  |netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]| ≤ δ

lemma measure_zero_of_subset_two {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {S A B : ∀ n, Set (Ω n)}
    (hS : ∀ n, S n ⊆ A n ∪ B n)
    (hA : Tendsto (fun n => μ n (A n)) atTop (𝓝 0))
    (hB : Tendsto (fun n => μ n (B n)) atTop (𝓝 0)) :
    Tendsto (fun n => μ n (S n)) atTop (𝓝 0) := by
  have hAB := hA.add hB
  rw [add_zero] at hAB
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hAB (fun _ => zero_le)
    (fun n => (measure_mono (hS n)).trans (measure_union_le _ _))

/-- The explicit small-output, nondegenerate-vector, full-matrix initialization event has probability → 1. -/
theorem gaussianLinearInit_high_probability {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n => netLawD 2 n {θ | ¬ GaussianLinearInit δ θ}) atTop (𝓝 0) := by
  have hU := cvp_H (7 / 16) (by norm_num)
  have hV := cvp_V 2 (7 / 16) (by norm_num)
  have hF := gaussianLinearOutput_init 0 0 δ hδ
  have hUV : Tendsto (fun n => netLawD 2 n {θ : GaussianNetwork n |
      ¬ ((9 / 16 : ℝ) ≤ ms (fun i => θ.1 i 0) ∧ ms (fun i => θ.1 i 0) ≤ 25 / 16 ∧
        (9 / 16 : ℝ) ≤ ms θ.2.2 ∧ ms θ.2.2 ≤ 25 / 16)}) atTop (𝓝 0) := by
    apply measure_zero_of_subset_two (hA := hU) (hB := hV)
    intro n θ hθ
    by_contra hc
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hc
    apply hθ
    dsimp [ms] at *
    rcases abs_lt.1 hc.1 with ⟨h1, h2⟩
    rcases abs_lt.1 hc.2 with ⟨h3, h4⟩
    constructor
    · linarith
    constructor
    · linarith
    constructor <;> linarith
  have hOF : Tendsto (fun n => netLawD 2 n {θ : GaussianNetwork n |
      ¬ (OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8 ∧
        |netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]| ≤ δ)}) atTop (𝓝 0) := by
    apply measure_zero_of_subset_two (hA := gaussianNetwork_opNorm) (hB := hF)
    intro n θ hθ
    by_cases hO : OpNormLe (fun i j => θ.2.1 i j / Real.sqrt n) 8
    · right
      change δ ≤ |gaussianLinearOutput 0 0 n θ 0 - 0|
      rw [sub_zero, gaussianLinearOutput_zero]
      exact (lt_of_not_ge fun h => hθ ⟨hO, h⟩).le
    · exact Or.inl hO
  apply measure_zero_of_subset_two (hA := hUV) (hB := hOF)
  intro n θ hθ
  change ¬ GaussianLinearInit δ θ at hθ
  simp only [Set.mem_union, Set.mem_setOf_eq]
  unfold GaussianLinearInit at hθ
  tauto

#print axioms gaussianLinearInit_high_probability

end TensorEngine.LongTraining
