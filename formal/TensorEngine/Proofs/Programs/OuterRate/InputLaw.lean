import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.OuterRate.Program

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- P74 Lem 4.4, attach a second realization conditionally on the common observed array. -/
theorem couple_over_image {A B T : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace T] [StandardBorelSpace B] [Nonempty B] [StandardBorelSpace T]
    (μ : Measure A) (ν : Measure B) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {f : A → T} {g : B → T} (hf : Measurable f) (hg : Measurable g) (hlaw : μ.map f = ν.map g) :
    ∃ π : Measure (A × B), π.map Prod.fst = μ ∧ π.map Prod.snd = ν ∧
      ∀ᵐ v ∂π, f v.1 = g v.2 := by
  let graph : B → T × B := fun b => (g b, b)
  have hgraph : Measurable graph := hg.prodMk measurable_id
  let ρ := ν.map graph
  have hfirst : ρ.fst = μ.map f :=
    (Measure.fst_map_prodMk (μ := ν) hg measurable_id).trans hlaw.symm
  -- Sample from the conditional law of b at the observation f a.
  let π := μ.compProd (ρ.condKernel.comap f hf)
  let q : A × B → T × B := Prod.map f id
  have hq : Measurable q := hf.prodMap measurable_id
  -- The observed pair has the graph law, by change of variables in the outer integral.
  have hjoint : π.map q = ρ := by
    calc
      π.map q = (μ.map f).compProd ρ.condKernel := by
        ext s hs
        calc
          (π.map q) s = ∫⁻ a, ρ.condKernel (f a) (Prod.mk (f a) ⁻¹' s) ∂μ := by
            rw [Measure.map_apply hq hs]
            exact Measure.compProd_apply (μ := μ) (κ := ρ.condKernel.comap f hf) (hq hs)
          _ = ∫⁻ t, ρ.condKernel t (Prod.mk t ⁻¹' s) ∂(μ.map f) :=
            (lintegral_map
              (ProbabilityTheory.Kernel.measurable_kernel_prodMk_left (κ := ρ.condKernel) hs) hf).symm
          _ = ((μ.map f).compProd ρ.condKernel) s := (Measure.compProd_apply hs).symm
      _ = ρ := by rw [← hfirst, ρ.disintegrate ρ.condKernel]
  refine ⟨π, Measure.fst_compProd μ (ρ.condKernel.comap f hf), ?_, ?_⟩
  · calc
      π.map Prod.snd = (π.map q).map Prod.snd := (Measure.map_map measurable_snd hq).symm
      _ = ρ.snd := congrArg (fun m : Measure (T × B) => m.map Prod.snd) hjoint
      _ = ν.map id := Measure.snd_map_prodMk hg measurable_id
      _ = ν := Measure.map_id
  · -- Pull the defining graph equality back to the coupled pair.
    have heq : ∀ᵐ t ∂ρ, t.1 = g t.2 :=
      (ae_map_iff hgraph.aemeasurable (measurableSet_eq_fun measurable_fst (hg.comp measurable_snd))).2
        (Filter.Eventually.of_forall fun _ => rfl)
    rw [← hjoint] at heq
    exact ae_of_ae_map hq.aemeasurable heq

abbrev VectorInput (M v d n : ℕ) := (Rows n v × (Idx M n → ℝ)) × (Fin d → ℝ)

/-- Read the real matrices, fresh Gaussian columns and realized scalars, dropping any padding matrices. -/
def decodeVectorInput {M v d n : ℕ} (pad : ℕ) (x : Input (M + v + pad) d n) : VectorInput M v d n :=
  let W := IV.restr (M := M + v) (d := pad) x.1
  ((IV.xiOf (M := M) (d := v) W, IV.restr (M := M) (d := v) W), x.2)

private lemma measurePreserving_xiOf_restr {M v n : ℕ} :
    MeasurePreserving (fun W : Idx (M + v) n → ℝ =>
      (IV.xiOf (M := M) (d := v) W, IV.restr (M := M) (d := v) W))
      (matsLaw (M + v) n) ((Limits.weightLaw n v).prod (matsLaw M n)) := by
  -- Zero mean and the identity matrix leave each fresh Gaussian row unchanged.
  have hrows (W : Idx (M + v) n → ℝ) :
      IV.vOf (M := M) (0 : Fin v → ℝ) 1 W = IV.xiOf (M := M) (d := v) W := by
    funext j
    change (0 : Fin v → ℝ) + Matrix.mulVec 1 (IV.xiOf (M := M) (d := v) W j) = _
    rw [Matrix.one_mulVec, zero_add]
  constructor
  · simpa only [hrows] using
      (IV.measurable_encSplit (M := M) (n := n) (0 : Fin v → ℝ) 1)
  · -- Each standard Gaussian row is pushed forward by the identity.
    simpa only [hrows, Matrix.one_mulVec, zero_add, Measure.map_id', Limits.weightLaw, stdPi] using
      (IV.map_encSplit (M := M) (n := n) (0 : Fin v → ℝ) 1)

/-- Fresh matrices encode the vectors while preserving their entire joint law with the scalars. -/
theorem lift_gaussian_vector_inputs {M v d n : ℕ}
    (ν : Measure (VectorInput M v d n)) [IsProbabilityMeasure ν]
    (hν : ν.map Prod.fst = (Limits.weightLaw n v).prod (matsLaw M n)) (pad : ℕ := 0) :
    ∃ μ : Measure (Input (M + v + pad) d n), μ.map Prod.fst = matsLaw (M + v + pad) n ∧
      μ.map (decodeVectorInput (M := M) (v := v) pad) = ν := by
  -- Project away the fresh rows of the padding block to obtain the unpadded matrix law.
  have hdrop : MeasurePreserving (IV.restr (M := M + v) (d := pad) (n := n))
      (matsLaw (M + v + pad) n) (matsLaw (M + v) n) :=
    (measurePreserving_snd (μ := Limits.weightLaw n pad) (ν := matsLaw (M + v) n)).comp
      (measurePreserving_xiOf_restr (M := M + v) (v := pad) (n := n))
  have hobs := (measurePreserving_xiOf_restr (M := M) (v := v) (n := n)).comp hdrop
  -- Match the joint vector and matrix observation before copying the scalar tuple.
  obtain ⟨π, hmat, hinput, hmatch⟩ := couple_over_image (matsLaw (M + v + pad) n) ν
    hobs.measurable measurable_fst (hobs.map_eq.trans hν.symm)
  let pack : ((Idx (M + v + pad) n → ℝ) × VectorInput M v d n) → Input (M + v + pad) d n :=
    fun p => (p.1, p.2.2)
  have hpack : Measurable pack := measurable_fst.prodMk (measurable_snd.comp measurable_snd)
  refine ⟨π.map pack, (Measure.map_map measurable_fst hpack).trans hmat, ?_⟩
  have hdecode : Measurable (decodeVectorInput (M := M) (v := v) (d := d) (n := n) pad) :=
    (hobs.measurable.comp measurable_fst).prodMk measurable_snd
  -- On the matching event, decoding recovers the entire original input.
  calc
    (π.map pack).map _ = π.map (decodeVectorInput (M := M) (v := v) pad ∘ pack) :=
      Measure.map_map hdecode hpack
    _ = π.map Prod.snd := by
      apply Measure.map_congr
      filter_upwards [hmatch] with p hp
      exact Prod.ext hp rfl
    _ = ν := hinput

end TensorEngine.Programs.OuterRate
