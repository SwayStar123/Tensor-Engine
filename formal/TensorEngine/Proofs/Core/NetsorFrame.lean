/- Input conditioning on T positions: the T projections W x_0, …, W x_{T-1} of one i.i.d. Gaussian input table are
   jointly the Cholesky mix of T i.i.d. Gaussian rows with the Gram-Schmidt coefficients of the T features
   (`Blocks.map_yRows`, any Gram, rank-deficient included), at fixed T. Stated for the shipped input score
   (`Feature.score` of `featureOf`) under each slice's model, e.g. the conditioned model at `Data.slice`. -/
import TensorEngine.Proofs.Core.NetsorInputs
import TensorEngine.Proofs.Core.NetsorProjection
import TensorEngine.Proofs.Blocks.CondGauss

noncomputable section

namespace TensorEngine.Core.Netsor

open MeasureTheory ProbabilityTheory TensorEngine.Programs Matrix
open TensorEngine.Rules Cert

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {T D : ℕ}

/-- The features of op `g` at T slices, each under its own model, in a common dimension `D`. -/
def sliceFeatures (c : Cert) (μs : Fin T → Model) (g : GOp) (D : ℕ) : Fin T × Fin D → ℝ :=
  fun sj => (featureOf c (μs sj.1) g).value sj.2

theorem Feature.score_cast (x : Feature) (hD : x.dim = D) (a : Fin D → ℝ) :
    x.score (fun j => a (Fin.cast hD j)) = (∑ j, a j * x.value j) / x.scale := by
  obtain ⟨dim, value, nz⟩ := x
  subst hD
  rfl

/-- **The shipped input score at T slices.** The input scores `Feature.score` of the T slices' features on one Gaussian
    table are jointly the Cholesky mix of T i.i.d. rows on those features (`Blocks.map_yRows`), each row scaled by
    √D / (its slice's scale); the factor `Projection.model` moves into the base constant. No compiled program reads
    more than one slice yet. -/
theorem slices_law (c : Cert) (μs : Fin T → Model) (g : GOp) (hD : ∀ s, (featureOf c (μs s) g).dim = D) :
    (stdG (ι × Fin D)).map (fun W (rs : ι × Fin T) =>
        (featureOf c (μs rs.2) g).score fun j => W (rs.1, Fin.cast (hD rs.2) j)) =
      (stdG (ι × Fin T)).map (fun Z (rs : ι × Fin T) =>
        Blocks.lmix (Blocks.cholX (sliceFeatures c μs g D)) Z rs * (Real.sqrt D / (featureOf c (μs rs.2) g).scale)) := by
  let mulk : (ι × Fin T → ℝ) → ι × Fin T → ℝ := fun v rs => v rs * (Real.sqrt D / (featureOf c (μs rs.2) g).scale)
  have hk : Measurable mulk := by fun_prop
  have hy := Blocks.measurable_yRows (ι := ι) (sliceFeatures c μs g D)
  have hm := Blocks.measurable_lmix (ι := ι) (Blocks.cholX (sliceFeatures c μs g D))
  have hl : (fun W : ι × Fin D → ℝ => fun rs : ι × Fin T =>
      (featureOf c (μs rs.2) g).score fun j => W (rs.1, Fin.cast (hD rs.2) j)) =
      mulk ∘ fun W => Blocks.yRows W (sliceFeatures c μs g D) := by
    funext W rs
    refine (Feature.score_cast _ (hD rs.2) fun j => W (rs.1, j)).trans ?_
    simp only [mulk, Function.comp, Blocks.yRows, sliceFeatures]
    rcases Nat.eq_zero_or_pos D with rfl | hD0
    · simp
    · have : Real.sqrt D ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hD0)).ne'
      field_simp
  rw [hl, ← Measure.map_map hk hy, Blocks.map_yRows, Measure.map_map hk hm]
  rfl

namespace Inputs.Data

variable (d : Data)

/-- The data read at slice `s`: the full stationary box, the width boundary selecting coordinates `s`. -/
def slice (s : List ℕ) : Data := {d with position := s}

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
          Blocks.lmix (Blocks.cholX (sliceFeatures (inputCut c).body (d.models c p μ ss hl) b (d.size c g t))) Z rs *
            (Real.sqrt (d.size c g t) / (featureOf (inputCut c).body (d.models c p μ ss hl rs.2) b).scale)) := by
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
