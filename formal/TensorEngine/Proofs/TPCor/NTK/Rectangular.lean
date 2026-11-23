import Mathlib.Analysis.Calculus.FDeriv.Pow
import TensorEngine.Proofs.TPCor.NTK.VariableWidth

open MeasureTheory ProbabilityTheory Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor.NTK.Rectangular

open Programs VardimReal VariableWidth

/-- A single trained matrix sends the source-class ones vector to the target class. -/
abbrev spec : Spec Bool where
  M := 1
  source := fun _ => false
  target := fun _ => true
  mat := fun _ => 0
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun _ _ _ => 1
  ψ := fun _ _ _ => 0
  momentClass := fun _ => true

abbrev seeds : ClassSeeds spec 0 1 where
  prefix_le := Nat.zero_le _
  dim := fun _ => 0
  slot := Equiv.equivOfIsEmpty _ _
  source_eq := fun s => s.elim0
  target_eq := fun s => s.elim0
  forward := fun s => s.elim0
  distinct := by
    intro i
    exact Fin.elim0 i
  reserved := fun _ _ s => s.elim0
  mean := fun _ => 0
  cov := fun _ => 0
  psd := fun _ => Matrix.PosSemidef.zero

private theorem constant_pl {k : ℕ} (c : ℝ) :
    Limits.PseudoLipschitz (fun _ : Fin k → ℝ => c) 1 0 := by
  intro u v
  rw [sub_self, abs_zero]
  positivity

private def sourceRead : Read 1 := ⟨fun _ _ => 1, 1, 0, constant_pl 1⟩
private def targetRead : Read 1 :=
  ⟨fun _ z => z 0, 1, 0, pseudoLipschitz_coord (Fin.natAdd 1 (0 : Fin 1))⟩

private abbrev tape : BackwardPass (Read 1) 1 where
  matrices := 1
  uses := 1
  vectors := 0
  owner := id
  source := fun _ _ => sourceRead
  adjoint := fun _ _ => targetRead
  vector := fun _ => Fin.elim0

private abbrev axes : Axes Bool 1 0 := ⟨fun _ => true, fun _ => false, Fin.elim0⟩

abbrev Param (N : Bool → ℕ) := axes.Parameter N

def parameters (N : Bool → ℕ) (q : seeds.Sample N) : Param N → ℝ
  | .inl ⟨w, i, j⟩ => q.2 ⟨⟨w, i, j⟩, fun s => s.elim0⟩
  | .inr ⟨v, _⟩ => Fin.elim0 v

private def pre (N : Bool → ℕ) (i : Fin (N true)) : (Param N → ℝ) →L[ℝ] ℝ :=
  (1 / Real.sqrt (N false)) • ∑ j : Fin (N false),
    ContinuousLinearMap.proj (.inl ⟨0, i, j⟩ : Param N)

/-- A fixed normalized readout sums the centered quadratic features of the trained rectangular layer. -/
def output (N : Bool → ℕ) (w : Param N → ℝ) (_ : Fin 1) : ℝ :=
  (1 / Real.sqrt (N true)) * ∑ i, (1 / 2 : ℝ) * ((pre N i w) ^ 2 - 1)

private theorem target_execution (N : Bool → ℕ) (q : seeds.Sample N) (i : Fin (N true)) :
    signalAt seeds N q true i targetRead = pre N i (parameters N q) := by
  classical
  change seeds.run N q 1 (Fin.last 0) i = _
  rw [ClassSeeds.run, Fin.snoc_last, dif_neg (Nat.lt_irrefl 0)]
  change eg (Ops.linear _ _ _) i = _
  rw [eg, dif_pos (show (i : ℕ) < N (seeds.body.target (seeds.body.mat 0)) from i.isLt)]
  simp only [Ops.linear_apply, pre, ContinuousLinearMap.smul_apply, ContinuousLinearMap.sum_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul]
  let entry (j : Fin (N false)) : WIdx spec N := ⟨0, i, j⟩
  have keep (j : Fin (N false)) : ∀ s : Fin 0, (entry j).1 ≠ spec.mat s := fun s => s.elim0
  change (∑ j : Fin (N false), (if h : ∀ s : Fin 0, (entry j).1 ≠ spec.mat s then
      q.2 ⟨entry j, h⟩ else 0) * (1 * 1)) * (1 / Real.sqrt (N false)) =
      (1 / Real.sqrt (N false)) * ∑ j, q.2 ⟨entry j, keep j⟩
  simp only [dif_pos (keep _), mul_one, one_mul, mul_comm]

private theorem pre_single (N : Bool → ℕ) (i r : Fin (N true)) (j : Fin (N false)) :
    pre N i (Pi.single (.inl ⟨0, r, j⟩) 1) =
      if i = r then 1 / Real.sqrt (N false) else 0 := by
  classical
  simp only [pre, ContinuousLinearMap.smul_apply, ContinuousLinearMap.sum_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul]
  rw [Finset.sum_eq_single j]
  · by_cases hi : i = r
    · subst r
      simp
    · simp [hi]
  · intro k _ hk
    simp [hk]
  · simp

private theorem output_coordinates (N : Bool → ℕ) (q : seeds.Sample N) (a : Fin 1) :
    HasCoordinates (fun w => output N w a) (parameters N q)
      (Axes.coordinate tape axes N (signalAt seeds N q) a) := by
  classical
  let w := parameters N q
  let F := fun i : Fin (N true) => pre N i
  have hterm (i : Fin (N true)) := ((((F i).hasFDerivAt (x := w)).pow 2).sub
    (hasFDerivAt_const (𝕜 := ℝ) (1 : ℝ) w)).const_mul (1 / 2 : ℝ)
  have h := (HasFDerivAt.fun_sum (u := Finset.univ) (fun i _ => hterm i)).const_mul (1 / Real.sqrt (N true))
  refine ⟨_, h, ?_⟩
  rintro (⟨k, r, j⟩ | ⟨v, _⟩)
  · obtain rfl : k = 0 := Subsingleton.elim _ _
    have hcoord : Axes.coordinate tape axes N (signalAt seeds N q) a (.inl ⟨0, r, j⟩ : Param N) =
        pre N r w / (Real.sqrt (N true) * Real.sqrt (N false)) := by
      change (∑ t : Fin 1, if t = (0 : Fin 1) then signalAt seeds N q true r targetRead *
        signalAt seeds N q false j sourceRead else 0) / _ = _
      rw [Fin.sum_univ_one, if_pos rfl, target_execution]
      change (pre N r w * 1) / _ = _
      rw [mul_one]
    rw [hcoord]
    simp only [F, sub_zero, ContinuousLinearMap.smul_apply, ContinuousLinearMap.sum_apply,
      smul_eq_mul, nsmul_eq_mul, Nat.cast_ofNat, pre_single, mul_ite, mul_zero,
      Finset.sum_ite_eq', Finset.mem_univ, if_true, pow_one, Nat.reduceSub]
    ring
  · exact Fin.elim0 v

private theorem body_regular : FeedbackPLProgram seeds.body 1 1 0 :=
  ⟨zero_le_one, fun k _ => by simpa [ClassSeeds.body, spec] using constant_pl (k := k + k) 1,
    fun k _ => by simpa [ClassSeeds.body, spec] using constant_pl (k := k + k) 0⟩

private theorem moment_regular : seeds.body.MomentPL 1 :=
  ⟨1, 0, constant_pl 0⟩

private theorem backprop : seeds.BPLike (fun _ => false) := by
  refine seeds.bplike_of_signed (fun _ => false) (fun _ => false) (fun _ i => absurd i.isLt (by simp))
    (fun _ i => absurd i.isLt (by simp)) (fun _ _ _ _ => rfl) ⟨?_, ?_⟩
  · intro k hk m u
    have hk0 : k = 0 := by omega
    subst k
    exact (one_mul (1 : ℝ)).symm
  · intro k hk m u
    simp [ClassSeeds.body, spec]

/-- At every positive limiting aspect ratio the physical parameter NTK of the quadratic layer tends to one. -/
theorem rectangular_quadratic_ntk (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c)
    (N : ℕ → Bool → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hN : ∀ c, Tendsto (fun m => (N m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    CvP (fun m => seeds.sampleLaw (N m))
      (fun m q => tangentKernel (output (N m)) (parameters (N m) q) 0 0) 1 := by
  have ht := ntk_at_real_ratios seeds tape axes ρ body_regular moment_regular hρ _ backprop
    N w hw hN (fun m => output (N m)) (fun m => parameters (N m))
    (fun m => ae_of_all _ (fun q => output_coordinates (N m) q)) 0 0
  have hc := (cdc_bplike_plus_master_real_ratios seeds ρ body_regular moment_regular hρ _
    backprop N w hw hN).1
  have (c : Bool) : IsProbabilityMeasure (seeds.rowLaw ρ c) := by
    unfold ClassSeeds.rowLaw IV.ivRow
    exact (Measure.isProbabilityMeasure_map_iff
      (WithLp.measurable_ofLp 2 (Fin 1 → ℝ)).aemeasurable).2 inferInstance
  have hm : seeds.rowMean true = 0 := funext fun j => hc.mean_outputs true j (Nat.zero_le _)
  have hS : seeds.rowCov ρ true = 1 := by
    ext i j
    rw [Subsingleton.elim i 0, Subsingleton.elim j 0, hc.matmuls true 0 0 (Nat.zero_le _) (Nat.zero_le _)]
    simp [Spec.sameClass, Spec.hatScale, Spec.outputClass, Spec.inputClass, spec, (hρ false).ne']
  have hlaw : seeds.rowLaw ρ true = stdPi 1 := by
    rw [ClassSeeds.rowLaw, hm, hS, IV.ivRow_eq, CFC.sqrt_one]
    simp only [Matrix.one_mulVec, zero_add]
    exact Measure.map_id
  have hsq : (∫ z : Fin 1 → ℝ, z 0 * z 0 ∂stdPi 1) = 1 := by
    have H : (∫ z : ℝ, z ^ 2 ∂gaussianReal 0 1) = 1 := Limits.gaussAvg_sq 1
    have he : (stdPi 1).map (fun z => z 0) = gaussianReal 0 1 :=
      (measurePreserving_eval (μ := fun _ : Fin 1 => gaussianReal 0 1) 0).map_eq
    have hf : Measurable (fun z : ℝ => z ^ 2) := by fun_prop
    rw [← he, integral_map (measurable_pi_apply (0 : Fin 1)).aemeasurable hf.aestronglyMeasurable] at H
    simpa only [sq] using H
  simpa [VariableWidth.kernel, Axes.contraction, assemble, tape, axes, sourceRead, targetRead,
    productTest, hlaw, hsq, Fin.sum_univ_one] using ht

end TensorEngine.TPCor.NTK.Rectangular
