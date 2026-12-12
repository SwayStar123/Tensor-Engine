import Mathlib.MeasureTheory.Integral.Pi
import TensorEngine.Proofs.BorelFeedback.VarDim.ProductTracking
import TensorEngine.Proofs.BorelFeedback.VarDim.TupleTests
import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport

open MeasureTheory Filter Topology Finset
open scoped ENNReal BoundedContinuousFunction Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
    {P : Program C M L} {v : Convention} {p : Scales} {n : ℕ → PosProfile C}

/-- Product sampling and tightness upgrade the class limits to the full weak law. -/
lemma distinct_rows_of_class_limits (hp : P.jointBorel K) (h : ClassLimits P v K n p)
    (hn : Tendsto (fun j => minDim (n j).1) atTop atTop) :
    DistinctRows (K := K) P v n p := by
  intro d e he g hg hb
  let X (j : ℕ) (W : Draw M (n j)) : RowTuple d K L :=
    let z := jointRows P v (K := K) (n j) W
    (fun b i => z.1 b (e j b i),z.2)
  have hm (j : ℕ) : Measurable (X j) := by
    have hz := measurable_jointRows P v hp (n j)
    exact (measurable_pi_iff.2 fun b => measurable_pi_iff.2 fun i =>
      (measurable_pi_apply _).comp ((measurable_pi_apply b).comp hz.fst)).prodMk hz.snd
  let μ (j : ℕ) : ProbabilityMeasure (RowTuple d K L) :=
    ⟨(matsLaw M (Width (n j))).map (X j),
      (Measure.isProbabilityMeasure_map_iff (hm j).aemeasurable).2 inferInstance⟩
  let Y (x : ∀ b, Fin (d b) → Row K) : RowTuple d K L := (x,(P.pop p K).θ)
  have hY : Measurable Y := measurable_id.prodMk measurable_const
  letI : IsProbabilityMeasure (P.pop p K).law := population_probability hp le_rfl
  letI (b : C) : IsProbabilityMeasure (P.classLaw p K b) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_mask b).aemeasurable).2 inferInstance
  let ρ (b : C) := Measure.pi (fun _ : Fin (d b) => P.classLaw p K b)
  let ν : ProbabilityMeasure (RowTuple d K L) :=
    ⟨(Measure.pi ρ).map Y,(Measure.isProbabilityMeasure_map_iff hY.aemeasurable).2 inferInstance⟩
  have hμ (G : RowTuple d K L →ᵇ ℝ) (j : ℕ) :
      (∫ z, G z ∂(μ j : Measure _)) = ∫ W, G (X j W) ∂matsLaw M (Width (n j)) :=
    integral_map (hm j).aemeasurable G.continuous.aestronglyMeasurable
  have hν (G : RowTuple d K L →ᵇ ℝ) :
      (∫ z, G z ∂(ν : Measure _)) = ∫ x, G (Y x) ∂Measure.pi ρ :=
    integral_map hY.aemeasurable G.continuous.aestronglyMeasurable
  have hw : Tendsto μ atTop (𝓝 ν) := by
    apply weak_of_tuple_tests
    rintro G ⟨f₀,f,hf₀,hb₀,hf,hb,hG⟩
    simp_rw [hμ,hν,hG]
    dsimp only [Y]
    rw [integral_const_mul,integral_fintype_prod_eq_prod
      (μ := ρ) (fun b (u : Fin (d b) → Row K) => ∏ i, f b i (u i))]
    have hπ (b : C) : (∫ u, ∏ i, f b i (u i) ∂ρ b) = ∏ i, ∫ z, f b i z ∂P.classLaw p K b :=
      integral_fintype_prod_eq_prod (μ := fun _ : Fin (d b) => P.classLaw p K b) (f b)
    simp_rw [hπ]
    exact product_tracking hp h hn e he hf₀ ⟨1,hb₀⟩ hf ⟨1,hb⟩
  obtain ⟨B,hB⟩ := hb
  let G := BoundedContinuousFunction.ofNormedAddCommGroup g hg B
    (fun x => by rw [Real.norm_eq_abs]; exact hB x)
  have hlim := (ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.1 hw) G
  simp_rw [hμ,hν] at hlim
  exact hlim

end TensorEngine.BorelFeedback.VarDim
