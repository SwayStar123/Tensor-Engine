import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.VardimRate.BetaStar.Nagaev
import TensorEngine.Proofs.VardimRate.BetaStar.Rows

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The class row of all innovations, padded by zero off class. -/
def gaussianRow (n : C → ℕ) (x : P.Sample n) (c : C) (i : Fin (n c)) (t : Fin P.T) : ℝ :=
  (P.G n x t).ofLp ⟨c, i⟩

/-- Class row masking on the abstract Gaussian space. -/
def mask (c : C) (z : Fin P.T → ℝ) (t : Fin P.T) : ℝ :=
  if P.spec.outputClass t = c then z t else 0

/-- Exact i.i.d. Gaussian law of the rows in each width class. -/
theorem gaussian_rows_law (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c)
    (hobs : ∀ t : Fin P.T, ∃ f : (Fin (t.val+1) → Vec (Coord n) × Vec (Coord n)) → Vec (Coord n),
      Measurable f ∧ ∀ x, P.G n x t = f (P.observations n x.1 (P.noise n x) (t.val+1)))
    (hi : ∀ t : Fin P.T, let c := P.spec.outputClass t
      let g := fun x : P.Sample n => fun i : Fin (n c) => (P.G n x t).ofLp ⟨c, i⟩
      Measurable g ∧ (P.sampleLaw n).map g = (Measure.pi fun _ : Fin (n c) => gaussianReal 0 1) ∧
        IndepFun g (fun x => P.observations n x.1 (P.noise n x) t) (P.sampleLaw n)) (c : C) :
    (P.sampleLaw n).map (fun x => P.gaussianRow n x c) =
      (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T).map
        (fun z i => P.mask c (z i)) := by
  sorry

/-- Empirical average of a row function on one class. -/
def rowAverage (n : C → ℕ) (x : P.Sample n) (c : C) (F : (Fin P.T → ℝ) → ℝ) : ℝ :=
  (∑ i, F (P.gaussianRow n x c i)) / n c

/-- Population average on that class's standard Gaussian row. -/
def rowMean (c : C) (F : (Fin P.T → ℝ) → ℝ) : ℝ :=
  ∫ z, F (P.mask c z) ∂Programs.stdPi P.T

/-- Five good-event bounds of Lemma 4, with distinct quantifiers for each scalar projection. -/
structure Good (n : C → ℕ) (x : P.Sample n) (p q : ℕ) (K M δ Y : ℝ) : Prop where
  max_row : ∀ c i, ‖P.gaussianRow n x c i‖ ≤ M * Real.sqrt Y
  gram_envelope : ∀ c, P.rowAverage n x c (fun z => 1 + ‖z‖ ^ (2 * (p+1) ^ (P.depth / 2))) ≤ M
  output_envelope : ∀ c, P.rowAverage n x c
    (fun z => 1 + ‖z‖ ^ ((P.outDegree p q + 1) * (p+1) ^ ((P.depth-1) / 2))) ≤ M
  gram : ∀ θ : P.Params, θ.Bounded K → ∀ t, ∀ r ∈ insert t (P.same t),
    |P.rowAverage n x (P.spec.inputClass t) (fun z => P.rowH θ z r * P.rowH θ z t) -
      P.rowMean (P.spec.inputClass t) (fun z => P.rowH θ z r * P.rowH θ z t)| ≤ δ
  moment : ∀ θ : P.Params, θ.Bounded K → ∀ t : Fin P.T,
    P.keptMoment t →
    |P.rowAverage n x (P.spec.momentClass t) (fun z => P.rowMoment θ z t) -
      P.rowMean (P.spec.momentClass t) (fun z => P.rowMoment θ z t)| ≤ δ
  test : ∀ θ : P.Params, θ.Bounded K →
    |P.rowAverage n x P.testClass (P.rowTest θ) - P.rowMean P.testClass (P.rowTest θ)| ≤ δ
  stein_fluctuation : ∀ θ : P.Params, θ.Bounded K → ∀ t, ∀ s ∈ P.opposite t,
    |(n (P.spec.inputClass t) / Real.sqrt (n (P.spec.source (P.spec.mat t)))) *
      (P.rowAverage n x (P.spec.inputClass t) (fun z => z s * P.rowH θ z t) -
       P.rowMean (P.spec.inputClass t) (fun z => z s * P.rowH θ z t))| ≤ M * Real.sqrt Y
  projection_earlier : ∀ t, ∀ s ∈ P.opposite t, ∀ r ∈ P.opposite s,
    |⟪(P.queries n).unit (P.inputs n x.1) r, P.G n x s⟫_ℝ| ≤ M * Real.sqrt Y
  projection_later : ∀ t, ∀ s ∈ P.opposite t, ∀ r ∈ insert t (P.same t), s < r →
    |⟪(P.queries n).unit (P.inputs n x.1) s, P.G n x r⟫_ℝ| ≤ M * Real.sqrt Y

/-- The uniform estimates of Lemma 4; take the ball radius before tolerances and Y. -/
theorem good_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K)
    (hav : ∀ r, 0 < r → ∀ A δ : ℝ, 0 < δ → δ ≤ 1 → AverageLaw P.T r A δ)
    (hfluct : ∀ r, 2 ≤ r → ∀ A : ℝ, RootLaw P.T r A)
    (hrows : ∀ n, (∀ c, 0 < n c) → ∀ c : C,
      (P.sampleLaw n).map (fun x => P.gaussianRow n x c) =
        (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T).map (fun z i => P.mask c (z i))) :
    ∃ M > (0 : ℝ), ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
    ∃ B > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ n,
      Balanced n R (minDim n) → N ≤ minDim n →
      let scale := (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q)
      (P.sampleLaw n) {x | ¬P.Good n x p q K M δ (c₀ * scale)} ≤
        ENNReal.ofReal (B * Real.exp (-(a * scale))) := by
  sorry

end TensorEngine.VardimReal.BetaStar.Program
