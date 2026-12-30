/- Input conditioning on T positions: the T projections W x_0, …, W x_{T-1} of one i.i.d. Gaussian input table are
   jointly the Cholesky mix of T i.i.d. Gaussian rows with the Gram-Schmidt coefficients of the T features (`mixOf`, any
   Gram, rank-deficient included), at fixed T. Stated for the shipped input layer: slice s's draw is its program's input
   score (`Feature.score` of `featureOf`) under slice s's model, e.g. the conditioned model at `Data.slice`. -/
import TensorEngine.Proofs.Core.NetsorInputs
import TensorEngine.Proofs.Core.NetsorProjection
import TensorEngine.Proofs.Blocks.CondGauss

noncomputable section

namespace TensorEngine.Core.Netsor

open MeasureTheory ProbabilityTheory TensorEngine.Programs Matrix
open TensorEngine.Rules Cert

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {T D : ℕ}

/-- The Cholesky constants of T features in `Fin D`: a lower-triangular `L` with `L Lᵀ` their Gram matrix. -/
def mixOf (X : Fin T × Fin D → ℝ) (t s : Fin T) : ℝ := Real.sqrt D * Blocks.cholX X t s

theorem gram_mixOf (X : Fin T × Fin D → ℝ) (t t' : Fin T) :
    ∑ j, X (t, j) * X (t', j) = ∑ s, mixOf X t s * mixOf X t' s := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · simp [mixOf]
  have hD' : (D : ℝ) ≠ 0 := by exact_mod_cast hD.ne'
  have hs := Real.mul_self_sqrt (Nat.cast_nonneg (α := ℝ) D)
  have h := Blocks.gram_cholX X t t'
  simp_rw [div_mul_div_comm, hs, ← Finset.sum_div] at h
  calc ∑ j, X (t, j) * X (t', j) = D * ((∑ j, X (t, j) * X (t', j)) / D) := by field_simp
    _ = _ := by
      rw [h, Finset.mul_sum]
      refine Finset.sum_congr rfl fun s _ => ?_
      simp only [mixOf]
      linear_combination (Blocks.cholX X t s * Blocks.cholX X t' s) * hs.symm

/-- **Frame law.** Rows `r` of an i.i.d. N(0, 1) table `W` projected on T fixed features have the joint law of the
    Cholesky mix `Σ_s L_ts Z(r, s)` of i.i.d. N(0, 1) rows `Z`, for every Gram (zero pivots kill their columns). -/
theorem frame_law (X : Fin T × Fin D → ℝ) :
    (stdG (ι × Fin D)).map (fun W (rt : ι × Fin T) => ∑ j, W (rt.1, j) * X (rt.2, j)) =
      (stdG (ι × Fin T)).map (fun Z (rt : ι × Fin T) => ∑ s, mixOf X rt.2 s * Z (rt.1, s)) := by
  have hA : (fun W : ι × Fin D → ℝ => fun rt : ι × Fin T => ∑ j, W (rt.1, j) * X (rt.2, j)) =
      fun W => Blocks.bdMat (ι := ι) (fun t j => X (t, j)) *ᵥ W := by
    funext W rt
    rw [Blocks.bdMat_mulVec]
    exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  have hB : (fun Z : ι × Fin T → ℝ => fun rt : ι × Fin T => ∑ s, mixOf X rt.2 s * Z (rt.1, s)) =
      fun Z => Blocks.bdMat (ι := ι) (mixOf X) *ᵥ Z := by
    funext Z rt
    rw [Blocks.bdMat_mulVec]
  rw [hA, hB]
  apply Blocks.map_rows_eq
  funext rt rt'
  rw [Blocks.bdMat_gram, Blocks.bdMat_gram, gram_mixOf]

/-- The features of op `g` at T slices, each under its own model, in a common dimension `D`. -/
def sliceFeatures (c : Cert) (μs : Fin T → Model) (g : GOp) (D : ℕ) : Fin T × Fin D → ℝ :=
  fun sj => (featureOf c (μs sj.1) g).value sj.2

theorem Feature.score_cast (x : Feature) (hD : x.dim = D) (a : Fin D → ℝ) :
    x.score (fun j => a (Fin.cast hD j)) = (∑ j, a j * x.value j) / x.scale := by
  obtain ⟨dim, value, nz⟩ := x
  subst hD
  rfl

/-- **The shipped input layer at T slices.** The input scores slice s's program draws from one Gaussian table
    (`Projection.load`: row r's score on slice s's feature) are jointly the Cholesky mix of T i.i.d. rows on the
    slices' features, each divided by its slice's scale (the factor `Projection.model` moves into the base constant). -/
theorem slices_law (c : Cert) (μs : Fin T → Model) (g : GOp) (hD : ∀ s, (featureOf c (μs s) g).dim = D) :
    (stdG (ι × Fin D)).map (fun W (rs : ι × Fin T) =>
        (featureOf c (μs rs.2) g).score fun j => W (rs.1, Fin.cast (hD rs.2) j)) =
      (stdG (ι × Fin T)).map (fun Z (rs : ι × Fin T) =>
        (∑ s, mixOf (sliceFeatures c μs g D) rs.2 s * Z (rs.1, s)) / (featureOf c (μs rs.2) g).scale) := by
  let div : (ι × Fin T → ℝ) → ι × Fin T → ℝ := fun v rs => v rs / (featureOf c (μs rs.2) g).scale
  have hdiv : Measurable div := by fun_prop
  have hl : (fun W : ι × Fin D → ℝ => fun rs : ι × Fin T =>
      (featureOf c (μs rs.2) g).score fun j => W (rs.1, Fin.cast (hD rs.2) j)) =
      div ∘ fun W rs => ∑ j, W (rs.1, j) * sliceFeatures c μs g D (rs.2, j) := by
    funext W rs
    exact Feature.score_cast _ (hD rs.2) fun j => W (rs.1, j)
  have hr : (fun Z : ι × Fin T → ℝ => fun rs : ι × Fin T =>
      (∑ s, mixOf (sliceFeatures c μs g D) rs.2 s * Z (rs.1, s)) / (featureOf c (μs rs.2) g).scale) =
      div ∘ fun Z rs => ∑ s, mixOf (sliceFeatures c μs g D) rs.2 s * Z (rs.1, s) := rfl
  rw [hl, hr, ← Measure.map_map hdiv (by fun_prop), ← Measure.map_map hdiv (by fun_prop), frame_law]

namespace Inputs.Data

variable (d : Data)

/-- The data read at slice `s`: the full stationary box, the width boundary selecting coordinates `s`. -/
def slice (s : List ℕ) : Data := {d with position := s}

/-- A projected port fed by a fixed output has that output's column as its conditioned feature. -/
theorem condition_feature {c : Cert} {p : Prog} {μ : Model} (hl : d.Live c p) {u : String} {g : GOp}
    {t : _root_.TensorEngine.Core.Term.Valued} (he : producer c p u = some (g, t)) :
    (d.condition c p μ hl).feature u = ⟨d.size c g t, d.column c g t, hl u g t he⟩ := by
  simp only [condition]
  split
  · rename_i hnone
    rw [he] at hnone
    contradiction
  · rename_i a b he'
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (he'.symm.trans he))
    rfl

/-- The conditioned model at each slice. -/
def models (c : Cert) (p : Prog) (μ : Model) (ss : Fin T → List ℕ) (hl : ∀ s, (d.slice (ss s)).Live c p) (s : Fin T) :
    Model :=
  (d.slice (ss s)).condition c p μ (hl s)

/-- **All positions of the data.** A body op projecting a fixed output: its conditioned input scores at slices
    `ss 0, …, ss (T-1)` of one Gaussian table are jointly the Cholesky mix of T i.i.d. rows on the T slices' columns of
    that output (`slices_law` at the shipped conditioned models). -/
theorem slices_law {c : Cert} {p : Prog} (μ : Model) (ss : Fin T → List ℕ) (hl : ∀ s, (d.slice (ss s)).Live c p)
    {b g : GOp} {t : _root_.TensorEngine.Core.Term.Valued}
    (hs : source (inputCut c).body b = some g.out) (he : producer c p g.out = some (g, t)) :
    ∃ hD : ∀ s, (featureOf (inputCut c).body (d.models c p μ ss hl s) b).dim = d.size c g t,
      (∀ s j, sliceFeatures (inputCut c).body (d.models c p μ ss hl) b (d.size c g t) (s, j) = (d.slice (ss s)).column c g t j) ∧
      (stdG (ι × Fin (d.size c g t))).map (fun W (rs : ι × Fin T) =>
          (featureOf (inputCut c).body (d.models c p μ ss hl rs.2) b).score fun j => W (rs.1, Fin.cast (hD rs.2) j)) =
        (stdG (ι × Fin T)).map (fun Z (rs : ι × Fin T) =>
          (∑ s, mixOf (sliceFeatures (inputCut c).body (d.models c p μ ss hl) b (d.size c g t)) rs.2 s * Z (rs.1, s)) /
            (featureOf (inputCut c).body (d.models c p μ ss hl rs.2) b).scale) := by
  let μs := d.models c p μ ss hl
  have hf (s : Fin T) : featureOf (inputCut c).body (μs s) b =
      ⟨d.size c g t, (d.slice (ss s)).column c g t, hl s g.out g t he⟩ := by
    simp only [featureOf, hs, Option.getD_some, μs, models]
    exact condition_feature (d.slice (ss s)) (hl s) he
  have hD (s : Fin T) : (featureOf (inputCut c).body (μs s) b).dim = d.size c g t := by
    rw [hf s]
  refine ⟨hD, fun s j => ?_, _root_.TensorEngine.Core.Netsor.slices_law _ μs b hD⟩
  exact congrArg (fun x : Feature => x.value j) (hf s)

end Inputs.Data

end TensorEngine.Core.Netsor
