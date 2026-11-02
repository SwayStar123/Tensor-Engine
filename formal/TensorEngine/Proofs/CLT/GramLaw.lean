/- A Gaussian layer over several inputs: given its inputs, the rows of preactivations are iid N(0, σ² G),
   G the input Gram matrix, represented exactly as √(σ² G) times fresh standard rows. -/
import TensorEngine.Proofs.CLT.LayeredLaw
import TensorEngine.Proofs.CLT.GaussianCovDerivative
import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.Blocks.GaussRows

open MeasureTheory ProbabilityTheory Matrix Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- The empirical Gram matrix (1/d) Σ_j a_aj a_bj of k vectors of length d. -/
def gram {k : ℕ} (d : ℕ) (a : Fin k → Fin d → ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  Matrix.of fun i j => (∑ m, a i m * a j m) / d

lemma gram_eq_smul {k : ℕ} (d : ℕ) (a : Fin k → Fin d → ℝ) :
    gram d a = (d : ℝ)⁻¹ • (Matrix.of a * (Matrix.of a).transpose) := by
  ext i j
  simp [gram, Matrix.mul_apply, div_eq_inv_mul]

lemma gram_posSemidef {k : ℕ} (d : ℕ) (a : Fin k → Fin d → ℝ) : (gram d a).PosSemidef := by
  rw [gram_eq_smul]
  exact (Matrix.posSemidef_self_mul_conjTranspose _).smul (inv_nonneg.2 (Nat.cast_nonneg d))

lemma measurable_gram_comp {Ω : Type*} [MeasurableSpace Ω] {k d : ℕ} {a : Ω → Fin k → Fin d → ℝ}
    (ha : Measurable a) : Measurable (fun ω => gram d (a ω)) := by
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  simp only [gram, Matrix.of_apply]
  exact (Finset.measurable_sum _ fun m _ =>
    (((measurable_pi_apply m).comp ((measurable_pi_apply i).comp ha))).mul
      ((measurable_pi_apply m).comp ((measurable_pi_apply j).comp ha))).div_const _

private lemma measurable_sqrt_matrix {k : ℕ} :
    Measurable (CFC.sqrt : Matrix (Fin k) (Fin k) ℝ → Matrix (Fin k) (Fin k) ℝ) := by
  open scoped Matrix.Norms.L2Operator in exact CFC.measurable_sqrt

private lemma continuousOn_sqrt_matrix {k : ℕ} :
    ContinuousOn (CFC.sqrt : Matrix (Fin k) (Fin k) ℝ → Matrix (Fin k) (Fin k) ℝ)
      {S | S.PosSemidef} := by
  have h : {S : Matrix (Fin k) (Fin k) ℝ | S.PosSemidef} = {S | 0 ≤ S} := by
    ext S
    exact Matrix.nonneg_iff_posSemidef.symm
  rw [h]
  open scoped Matrix.Norms.L2Operator in exact CFC.continuousOn_sqrt

lemma measurable_sqrt_mulVec {k : ℕ} :
    Measurable (fun p : Matrix (Fin k) (Fin k) ℝ × (Fin k → ℝ) => CFC.sqrt p.1 *ᵥ p.2) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [Matrix.mulVec, dotProduct]
  exact Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp
      (measurable_sqrt_matrix.comp measurable_fst))).mul ((measurable_pi_apply j).comp measurable_snd)

private lemma sqrt_mul_transpose {k : ℕ} {S : Matrix (Fin k) (Fin k) ℝ} (hS : S.PosSemidef) :
    CFC.sqrt S * (CFC.sqrt S).transpose = S := by
  have hsa : IsSelfAdjoint (CFC.sqrt S) := (CFC.sqrt_nonneg S).isSelfAdjoint
  rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
  change CFC.sqrt S * star (CFC.sqrt S) = S
  rw [hsa.star_eq]
  exact CFC.sqrt_mul_sqrt_self S (Matrix.nonneg_iff_posSemidef.2 hS)

/-- Standard rows through a matrix A have law N(0, A Aᵀ). -/
private lemma map_mulVec_stdPi {k m : ℕ} (A : Matrix (Fin k) (Fin m) ℝ) :
    (stdPi m).map (fun z => A *ᵥ z) =
      (multivariateGaussian 0 (A * A.transpose)).map WithLp.ofLp := by
  have hA : (fun z : Fin m → ℝ => A *ᵥ z) = WithLp.ofLp ∘ Blocks.matCLM A ∘ WithLp.toLp 2 := rfl
  have hm : Measurable (Blocks.matCLM A) := (Blocks.matCLM A).continuous.measurable
  rw [hA, ← Measure.map_map (by fun_prop) (hm.comp (by fun_prop)),
    ← Measure.map_map hm (by fun_prop)]
  change (((stdG (Fin m)).map _).map _).map _ = _
  rw [Blocks.stdG_map_toLp, Blocks.rows_gauss]

/-- The actual layer over k inputs and the inputs' Gram matrix equal, jointly, fresh standard rows
    multiplied by √(σ² Gram). No width limit, rank, or positivity is assumed. -/
theorem gram_layer_joint_law {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {n d k : ℕ} (a : Ω → Fin k → Fin d → ℝ) (ha : Measurable a) (σ : ℝ) :
    (μ.prod (weightLaw n d)).map (fun p =>
      (gram d (a p.1), fun i b => Ops.linear (σ / Real.sqrt d) p.2 (a p.1 b) i)) =
      (μ.prod (Measure.pi fun _ : Fin n => stdPi k)).map (fun p =>
        (gram d (a p.1), fun i => CFC.sqrt (σ ^ 2 • gram d (a p.1)) *ᵥ p.2 i)) := by
  have hG := measurable_gram_comp ha
  apply Programs.map_prod_congr
  · refine (hG.comp measurable_fst).prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun b => ?_)
    simp only [Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
        ((measurable_pi_apply j).comp ((measurable_pi_apply b).comp (ha.comp measurable_fst)))).mul_const _
  · refine (hG.comp measurable_fst).prodMk (measurable_pi_iff.2 fun i => ?_)
    exact measurable_sqrt_mulVec.comp
      (((hG.comp measurable_fst).const_smul (σ ^ 2)).prodMk ((measurable_pi_apply i).comp measurable_snd))
  · intro ω
    set A : Matrix (Fin k) (Fin d) ℝ := Matrix.of fun b j => σ / Real.sqrt d * a ω b j with hAdef
    set S := σ ^ 2 • gram d (a ω) with hSdef
    have hS : S.PosSemidef := (gram_posSemidef d (a ω)).smul (sq_nonneg σ)
    have hAA : A * A.transpose = (CFC.sqrt S) * (CFC.sqrt S).transpose := by
      rw [sqrt_mul_transpose hS]
      ext b b'
      simp only [hAdef, hSdef, gram, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
        Matrix.smul_apply, smul_eq_mul]
      have hc : (σ / Real.sqrt d) ^ 2 = σ ^ 2 / d := by
        rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg d)]
      rw [show σ ^ 2 * ((∑ m, a ω b m * a ω b' m) / d) = (σ / Real.sqrt d) ^ 2 * ∑ m, a ω b m * a ω b' m by
        rw [hc]
        ring, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hrow : (weightLaw n d).map (fun W i b => Ops.linear (σ / Real.sqrt d) W (a ω b) i) =
        (Measure.pi fun _ : Fin n => stdPi k).map (fun Z i => CFC.sqrt S *ᵥ Z i) := by
      have h1 := Measure.pi_map_pi (μ := fun _ : Fin n => stdPi d)
        (f := fun _ w => A *ᵥ w) (fun _ => (Blocks.measurable_mulVec A).aemeasurable)
      have h2 := Measure.pi_map_pi (μ := fun _ : Fin n => stdPi k)
        (f := fun _ z => CFC.sqrt S *ᵥ z) (fun _ => (Blocks.measurable_mulVec _).aemeasurable)
      have e : (stdPi d).map (fun w => A *ᵥ w) = (stdPi k).map (fun z => CFC.sqrt S *ᵥ z) :=
        Blocks.map_rows_eq A _ hAA
      simp_rw [e] at h1
      have hf : (fun (W : Fin n → Fin d → ℝ) i b => Ops.linear (σ / Real.sqrt d) W (a ω b) i) =
          fun W i => A *ᵥ W i := by
        funext W i b
        simp only [Ops.linear_apply, Matrix.mulVec, dotProduct, hAdef, Matrix.of_apply, Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [hf, show weightLaw n d = Measure.pi fun _ => stdPi d from rfl, h1, ← h2]
    have hp : Measurable (Prod.mk (gram d (a ω)) : (Fin n → Fin k → ℝ) → _) := measurable_prodMk_left
    have hm1 : Measurable fun W : Fin n → Fin d → ℝ =>
        fun i b => Ops.linear (σ / Real.sqrt d) W (a ω b) i := by
      refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun b => ?_
      simp only [Ops.linear_apply]
      exact (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _).mul_const _
    have hm2 : Measurable fun Z : Fin n → Fin k → ℝ => fun i => CFC.sqrt S *ᵥ Z i :=
      measurable_pi_iff.2 fun i => (Blocks.measurable_mulVec _).comp (measurable_pi_apply i)
    exact (Measure.map_map hp hm1).symm.trans
      ((congrArg (fun ν : Measure (Fin n → Fin k → ℝ) => ν.map (Prod.mk (gram d (a ω)))) hrow).trans
        (Measure.map_map hp hm2))

/-- Standard rows through √S have law N(0, S). -/
lemma integral_sqrt_stdPi {k : ℕ} {S : Matrix (Fin k) (Fin k) ℝ} (hS : S.PosSemidef)
    (ψ : (Fin k → ℝ) → ℝ) (hψ : Measurable ψ) :
    ∫ z, ψ (CFC.sqrt S *ᵥ z) ∂stdPi k = gaussMean ψ S := by
  have h := Blocks.integral_mulVec_stdG (CFC.sqrt S) ψ hψ
  rw [sqrt_mul_transpose hS] at h
  exact h

lemma testCov_sqrt_stdPi {k : ℕ} {T : Type*} {S : Matrix (Fin k) (Fin k) ℝ} (hS : S.PosSemidef)
    {ψ : T → (Fin k → ℝ) → ℝ} (hψ : ∀ t, Measurable (ψ t)) :
    testCov (stdPi k) (fun t z => ψ t (CFC.sqrt S *ᵥ z)) =
      testCov (multivariateGaussian 0 S) (fun t y => ψ t y.ofLp) := by
  have hm : Measurable (fun z : Fin k → ℝ => CFC.sqrt S *ᵥ z) := Blocks.measurable_mulVec _
  have hlaw := map_mulVec_stdPi (CFC.sqrt S)
  rw [sqrt_mul_transpose hS] at hlaw
  ext i j
  have h1 := covariance_map (X := ψ i) (Y := ψ j) (μ := stdPi k) (Z := fun z => CFC.sqrt S *ᵥ z)
    (hψ i).aestronglyMeasurable (hψ j).aestronglyMeasurable hm.aemeasurable
  have h2 := covariance_map (X := ψ i) (Y := ψ j) (μ := multivariateGaussian 0 S)
    (Z := WithLp.ofLp) (hψ i).aestronglyMeasurable (hψ j).aestronglyMeasurable
    (by fun_prop)
  rw [hlaw] at h1
  exact h1.symm.trans h2

private lemma norm_mulVec_le {k : ℕ} (A : Matrix (Fin k) (Fin k) ℝ) (z : Fin k → ℝ) :
    ‖A *ᵥ z‖ ≤ (∑ i, ∑ j, |A i j|) * ‖z‖ := by
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (by positivity) (norm_nonneg z))).2 fun i => ?_
  rw [Real.norm_eq_abs]
  calc |(A *ᵥ z) i| ≤ ∑ j, |A i j| * ‖z‖ := by
        refine (Finset.abs_sum_le_sum_abs (fun j => A i j * z j) Finset.univ).trans
          (Finset.sum_le_sum fun j _ => ?_)
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm z j) (abs_nonneg _)
    _ = (∑ j, |A i j|) * ‖z‖ := (Finset.sum_mul _ _ _).symm
    _ ≤ (∑ i, ∑ j, |A i j|) * ‖z‖ := by
        exact mul_le_mul_of_nonneg_right
          (Finset.single_le_sum (f := fun i => ∑ j, |A i j|) (fun i _ => by positivity) (Finset.mem_univ i))
          (norm_nonneg z)

private lemma growth_mulVec {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} {C : ℝ} {p : ℕ}
    (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p)) {A : Matrix (Fin k) (Fin k) ℝ} {M : ℝ}
    (hM : ∑ i, ∑ j, |A i j| ≤ M) (z : Fin k → ℝ) :
    |ψ (A *ᵥ z)| ≤ |C| * (1 + M ^ p) * (1 + ‖z‖) ^ (p + 1) := by
  have hM0 : 0 ≤ M := (by positivity : (0 : ℝ) ≤ ∑ i, ∑ j, |A i j|).trans hM
  have hn : ‖A *ᵥ z‖ ≤ M * ‖z‖ := (norm_mulVec_le A z).trans (by gcongr)
  have h1 : ‖A *ᵥ z‖ ^ p ≤ M ^ p * (1 + ‖z‖) ^ p := by
    calc ‖A *ᵥ z‖ ^ p ≤ (M * ‖z‖) ^ p := by gcongr
      _ = M ^ p * ‖z‖ ^ p := mul_pow _ _ _
      _ ≤ M ^ p * (1 + ‖z‖) ^ p := by gcongr; linarith
  have h2 : (1 : ℝ) ≤ (1 + ‖z‖) ^ p := one_le_pow₀ (by linarith [norm_nonneg z])
  have h3 : (1 + ‖z‖) ^ p ≤ (1 + ‖z‖) ^ (p + 1) :=
    pow_le_pow_right₀ (by linarith [norm_nonneg z]) (Nat.le_succ p)
  calc |ψ (A *ᵥ z)| ≤ |C| * (1 + ‖A *ᵥ z‖ ^ p) :=
        (hψ _).trans (mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity))
    _ ≤ |C| * ((1 + M ^ p) * (1 + ‖z‖) ^ (p + 1)) := by
        gcongr
        nlinarith [pow_nonneg hM0 p]
    _ = |C| * (1 + M ^ p) * (1 + ‖z‖) ^ (p + 1) := by ring

private lemma memLp_envelope {k : ℕ} (p : ℕ) :
    MemLp (fun z : Fin k → ℝ => (1 + ‖z‖) ^ (p + 1)) 2 (stdPi k) :=
  Programs.memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow p)

private lemma isClosed_posSemidef {k : ℕ} : IsClosed {S : Matrix (Fin k) (Fin k) ℝ | S.PosSemidef} := by
  have h : {S : Matrix (Fin k) (Fin k) ℝ | S.PosSemidef} = {S | 0 ≤ S} := by
    ext S
    exact Matrix.nonneg_iff_posSemidef.symm
  rw [h]
  open scoped Matrix.Norms.L2Operator in exact isClosed_le continuous_const continuous_id

lemma memLp_sqrt_stdPi {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψm : Measurable ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p)) (S : Matrix (Fin k) (Fin k) ℝ) :
    MemLp (fun z => ψ (CFC.sqrt S *ᵥ z)) 2 (stdPi k) :=
  ((memLp_envelope p).const_mul (|C| * (1 + (∑ i, ∑ j, |CFC.sqrt S i j|) ^ p))).of_le
    (hψm.comp (Blocks.measurable_mulVec _)).aestronglyMeasurable
    (Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, Real.norm_eq_abs]
      exact (growth_mulVec hψ le_rfl z).trans (le_abs_self _))

/-- The square-root representation is L²-continuous in the covariance over positive semidefinite
    matrices (singular ones included). -/
theorem continuousWithinAt_sqrt_L2 {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p)) (S₀ : Matrix (Fin k) (Fin k) ℝ) :
    ContinuousWithinAt (fun S => ∫ z, (ψ (CFC.sqrt S *ᵥ z) - ψ (CFC.sqrt S₀ *ᵥ z)) ^ 2 ∂stdPi k)
      {S | S.PosSemidef} S₀ := by
  by_cases hS₀ : S₀.PosSemidef
  swap
  · exact continuousWithinAt_of_notMem_closure (by rwa [isClosed_posSemidef.closure_eq])
  have hsq := continuousOn_sqrt_matrix S₀ hS₀
  set M₀ : ℝ := (∑ i, ∑ j, |CFC.sqrt S₀ i j|) + 1
  set K : ℝ := |C| * (1 + M₀ ^ p)
  have hMcont : Continuous fun B : Matrix (Fin k) (Fin k) ℝ => ∑ i, ∑ j, |B i j| := by fun_prop
  have hM : ∀ᶠ S : Matrix (Fin k) (Fin k) ℝ in 𝓝[{S | S.PosSemidef}] S₀,
      ∑ i, ∑ j, |CFC.sqrt S i j| ≤ M₀ :=
    ((hMcont.continuousAt.tendsto.comp hsq.tendsto).eventually
      (Iio_mem_nhds (lt_add_one (∑ i, ∑ j, |CFC.sqrt S₀ i j|)))).mono fun S hS => hS.le
  have : (𝓝[{S : Matrix (Fin k) (Fin k) ℝ | S.PosSemidef}] S₀).IsCountablyGenerated :=
    haveI : FirstCountableTopology (Matrix (Fin k) (Fin k) ℝ) :=
      inferInstanceAs (FirstCountableTopology (Fin k → Fin k → ℝ))
    inferInstance
  have h := tendsto_integral_filter_of_dominated_convergence
    (l := 𝓝[{S | S.PosSemidef}] S₀) (μ := stdPi k)
    (F := fun S z => (ψ (CFC.sqrt S *ᵥ z) - ψ (CFC.sqrt S₀ *ᵥ z)) ^ 2) (f := fun _ => 0)
    (fun z => (2 * K) ^ 2 * ((1 + ‖z‖) ^ (p + 1)) ^ 2)
    (Eventually.of_forall fun S =>
      (((hψc.measurable.comp (Blocks.measurable_mulVec _)).sub
        (hψc.measurable.comp (Blocks.measurable_mulVec _))).pow_const 2).aestronglyMeasurable)
    (hM.mono fun S hS => Eventually.of_forall fun z => by
      have h1 := growth_mulVec hψ hS z
      have h2 := growth_mulVec hψ (M := M₀) (by linarith) z
      have hd : |ψ (CFC.sqrt S *ᵥ z) - ψ (CFC.sqrt S₀ *ᵥ z)| ≤ 2 * K * (1 + ‖z‖) ^ (p + 1) := by
        linarith [abs_sub (ψ (CFC.sqrt S *ᵥ z)) (ψ (CFC.sqrt S₀ *ᵥ z))]
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      calc _ = |ψ (CFC.sqrt S *ᵥ z) - ψ (CFC.sqrt S₀ *ᵥ z)| ^ 2 := (sq_abs _).symm
        _ ≤ (2 * K * (1 + ‖z‖) ^ (p + 1)) ^ 2 := by gcongr
        _ = _ := by rw [mul_pow])
    ((memLp_envelope p).integrable_sq.const_mul _)
    (Eventually.of_forall fun z => by
      have hv : Tendsto (fun S => CFC.sqrt S *ᵥ z) (𝓝[{S | S.PosSemidef}] S₀) (𝓝 (CFC.sqrt S₀ *ᵥ z)) :=
        ((by fun_prop : Continuous fun B : Matrix (Fin k) (Fin k) ℝ => B *ᵥ z).continuousAt.tendsto.comp
          hsq.tendsto)
      simpa using (((hψc.tendsto _).comp hv).sub_const (ψ (CFC.sqrt S₀ *ᵥ z))).pow 2)
  simpa [ContinuousWithinAt] using h

#print axioms gram_layer_joint_law
#print axioms integral_sqrt_stdPi
#print axioms testCov_sqrt_stdPi
#print axioms memLp_sqrt_stdPi
#print axioms continuousWithinAt_sqrt_L2

end TensorEngine.CLT
