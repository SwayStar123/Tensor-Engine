/- Exact Gaussian representation of an executed two-layer MLP, jointly retaining the random
   first-layer feature energy used by the second layer. -/
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- A Gaussian layer can be represented using one fresh standard Gaussian vector. -/
theorem linear_std_law {n d : ℕ} (σ : ℝ) (a : Fin d → ℝ) :
    (weightLaw n d).map (fun W => Ops.linear (σ / Real.sqrt d) W a) =
      (stdPi n).map (fun z i => σ * Real.sqrt (Ops.meanSquare d a) * z i) := by
  have hc : (σ * Real.sqrt (Ops.meanSquare d a)) ^ 2 = σ ^ 2 * Ops.meanSquare d a := by
    rw [mul_pow, Real.sq_sqrt (Ops.meanSquare_nonneg _ _)]
  have hp := Measure.pi_map_pi (μ := fun _ : Fin n => gaussianReal 0 1)
    (f := fun _ z => σ * Real.sqrt (Ops.meanSquare d a) * z)
    (fun _ => (measurable_const_mul _).aemeasurable)
  simp_rw [gaussianReal_map_const_mul] at hp
  simp only [mul_zero, mul_one] at hp
  rw [map_linear_gaussian, factor_sq_sum]
  change _ = (Measure.pi fun _ : Fin n => gaussianReal 0 1).map _
  rw [hp]
  congr 2
  funext i
  congr 1
  ext
  simp only [Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _)), hc]
  rfl

lemma measurable_linear_weights {n d : ℕ} (σ : ℝ) (a : Fin d → ℝ) :
    Measurable (fun W : Fin n → Fin d → ℝ => Ops.linear (σ / Real.sqrt d) W a) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _).mul_const _

/-- The first-layer feature energy in the independent representation. -/
def firstFeatureEnergy (φ : ℝ → ℝ) (a : ℝ) {n : ℕ} (u : Fin n → ℝ) : ℝ :=
  Ops.meanSquare n (fun i => φ (a * u i))

lemma firstFeatureEnergy_eq (φ : ℝ → ℝ) (a : ℝ) {n : ℕ} (u : Fin n → ℝ) :
    firstFeatureEnergy φ a u = (∑ i, φ (a * u i) ^ 2) / n :=
  Ops.meanSquare_eq _ _

lemma measurable_meanSquare_comp {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    {h : Ω → Fin n → ℝ} (hh : Measurable h) :
    Measurable (fun ω => Ops.meanSquare n (h ω)) := by
  have he : (fun ω => Ops.meanSquare n (h ω)) = fun ω => (∑ i, h ω i ^ 2) / n :=
    funext fun ω => Ops.meanSquare_eq _ _
  rw [he]
  exact (Finset.measurable_sum _ fun i _ =>
    ((measurable_pi_apply i).comp hh).pow_const 2).div_const _

lemma measurable_firstFeatureEnergy {φ : ℝ → ℝ} (hφ : Measurable φ) (a : ℝ) (n : ℕ) :
    Measurable (firstFeatureEnergy φ a (n := n)) := by
  unfold firstFeatureEnergy
  apply measurable_meanSquare_comp
  fun_prop

/-- Independent Gaussian first-layer coordinates and second-layer noise, with their shared energy. -/
def twoLayerSurrogate (σ : ℝ) (φ : ℝ → ℝ) (a : ℝ) {n : ℕ}
    (p : (Fin n → ℝ) × (Fin n → ℝ)) : ℝ × (Fin n → ℝ) :=
  (firstFeatureEnergy φ a p.1, fun i => σ * Real.sqrt (firstFeatureEnergy φ a p.1) * p.2 i)

lemma measurable_twoLayerSurrogate {φ : ℝ → ℝ} (hφ : Measurable φ) (σ a : ℝ) (n : ℕ) :
    Measurable (twoLayerSurrogate σ φ a (n := n)) := by
  have hq : Measurable (fun p : (Fin n → ℝ) × (Fin n → ℝ) => firstFeatureEnergy φ a p.1) :=
    (measurable_firstFeatureEnergy hφ a n).comp measurable_fst
  exact hq.prodMk (measurable_pi_iff.2 fun i =>
    (hq.sqrt.const_mul σ).mul ((measurable_pi_apply i).comp measurable_snd))

set_option backward.isDefEq.respectTransparency false in
/-- The executed two-layer pre-activation and its random input energy have an exact representation
    using two independent standard Gaussian vectors. This also includes zero width and variance. -/
theorem two_layer_joint_law {φ : ℝ → ℝ} (hφ : Measurable φ)
    (d0 n : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) :
    (law d0 n 2).map (fun ω =>
      (Ops.meanSquare n (post d0 n σ φ x 1 ω.1), pre d0 n σ φ x 1 ω)) =
      ((stdPi n).prod (stdPi n)).map
        (twoLayerSurrogate σ φ (σ * Real.sqrt (Ops.meanSquare d0 x))) := by
  let A : Space d0 n 1 → Fin n → ℝ := pre d0 n σ φ x 0
  let S : (Fin n → ℝ) → (Fin n → ℝ) := fun u i => σ * Real.sqrt (Ops.meanSquare d0 x) * u i
  let F : (Fin n → ℝ) × (Fin n → ℝ) → ℝ × (Fin n → ℝ) :=
    twoLayerSurrogate σ φ 1
  have hA : Measurable A := (measurable_linear_weights σ x).comp measurable_snd
  have hS : Measurable S := measurable_pi_iff.2 fun i => (measurable_pi_apply i).const_mul _
  have hF : Measurable F := measurable_twoLayerSurrogate hφ σ 1 n
  have hfirst : (law d0 n 1).map A = (stdPi n).map S := by
    change ((law d0 n 0).prod (weightLaw n d0)).map
      ((fun W => Ops.linear (σ / Real.sqrt d0) W x) ∘ Prod.snd) = _
    rw [← Measure.map_map (measurable_linear_weights σ x) measurable_snd,
      Measure.map_snd_prod, measure_univ, one_smul]
    exact linear_std_law σ x
  have henergy : ∀ ω, firstFeatureEnergy φ 1 (A ω) = Ops.meanSquare n (post d0 n σ φ x 1 ω) := by
    intro ω
    unfold firstFeatureEnergy
    congr 1
    funext i
    change φ (1 * A ω i) = φ (A ω i)
    simp only [one_mul]
  have hleft : (law d0 n 2).map (fun ω =>
      (Ops.meanSquare n (post d0 n σ φ x 1 ω.1), pre d0 n σ φ x 1 ω)) =
      ((law d0 n 1).prod (stdPi n)).map (F ∘ Prod.map A id) := by
    apply map_prod_congr
    · refine Measurable.prodMk ?_ ?_
      · exact measurable_meanSquare_comp ((measurable_post d0 n σ hφ x 1).comp measurable_fst)
      · refine measurable_pi_iff.2 fun i => ?_
        simp only [pre, Ops.linear_apply]
        exact (Finset.measurable_sum _ fun j _ =>
          ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
            ((measurable_pi_apply j).comp ((measurable_post d0 n σ hφ x 1).comp measurable_fst))).mul_const _
    · exact hF.comp (hA.prodMap measurable_id)
    · intro ω
      let q := Ops.meanSquare n (post d0 n σ φ x 1 ω)
      have hp : Measurable (fun y : Fin n → ℝ => (q, y)) := measurable_const.prodMk measurable_id
      have hscale : Measurable (fun z : Fin n → ℝ => fun i => σ * Real.sqrt q * z i) :=
        measurable_pi_iff.2 fun i => (measurable_pi_apply i).const_mul _
      have he := congrArg (fun ν : Measure (Fin n → ℝ) => ν.map (fun y => (q, y)))
        (linear_std_law σ (post d0 n σ φ x 1 ω))
      change ((weightLaw n n).map (fun W => Ops.linear (σ / Real.sqrt n) W (post d0 n σ φ x 1 ω))).map
        (fun y => (q, y)) = ((stdPi n).map (fun z i => σ * Real.sqrt q * z i)).map (fun y => (q, y)) at he
      have hlin : Measurable (fun W : Fin n → Fin n → ℝ =>
          Ops.linear (σ / Real.sqrt n) W (post d0 n σ φ x 1 ω)) :=
        measurable_linear_weights (n := n) (d := n) σ _
      have he' := (Measure.map_map hp hlin).symm.trans (he.trans (Measure.map_map hp hscale))
      simpa only [Function.comp_def, Prod.map, id_eq, F, twoLayerSurrogate, henergy, pre, fanIn, q] using he'
  rw [hleft, ← Measure.map_map hF (hA.prodMap measurable_id),
    ← Measure.map_prod_map _ _ hA measurable_id, Measure.map_id, hfirst]
  have hp := Measure.map_prod_map (stdPi n) (stdPi n) hS measurable_id
  rw [Measure.map_id] at hp
  rw [hp, Measure.map_map hF (hS.prodMap measurable_id)]
  congr 1
  funext p
  simp only [Function.comp_def, Prod.map, id_eq, F, twoLayerSurrogate, firstFeatureEnergy, S, one_mul]

#print axioms linear_std_law
#print axioms two_layer_joint_law

end TensorEngine.CLT
