import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.Univ.PolySmooth

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS

/-- Width zero gets a probability law too; every positive width counts rows with multiplicity. -/
def empiricalLaw {n j : ℕ} (rows : Fin n → Fin j → ℝ) : Measure (Fin j → ℝ) :=
  if n = 0 then Measure.dirac 0
  else ((n : ℝ≥0∞)⁻¹) • ∑ i, Measure.dirac (rows i)

instance {n j : ℕ} (rows : Fin n → Fin j → ℝ) : IsProbabilityMeasure (empiricalLaw rows) := by
  by_cases hn : n = 0
  · rw [empiricalLaw, if_pos hn]
    infer_instance
  · constructor
    simp only [empiricalLaw, if_neg hn, Measure.smul_apply, smul_eq_mul, Measure.finsetSum_apply,
      measure_univ, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact ENNReal.inv_mul_cancel (by exact_mod_cast hn) (ENNReal.natCast_ne_top n)

/-- Use the Euclidean ground distance of P73 §2.4 on the coordinates of a row. -/
def rowDistance {j : ℕ} (x y : Fin j → ℝ) : ℝ≥0∞ :=
  edist (WithLp.toLp 2 x : EuclideanSpace ℝ (Fin j)) (WithLp.toLp 2 y)

/-- Kantorovich's primal formula, with extended cost so infinite transport cost stays infinite. -/
def wasserstein {j : ℕ} (q : ℝ) (μ ν : Measure (Fin j → ℝ)) : ℝ≥0∞ :=
  ⨅ (π : Measure ((Fin j → ℝ) × (Fin j → ℝ))) (_ : π.fst = μ) (_ : π.snd = ν),
    (∫⁻ z, rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q)

/-- A chosen collection of columns inherits joint-row convergence, even with repeated reads (P73 §1). -/
theorem wasserstein_selected_rows {j b k n m : ℕ} (sel : Fin k → Fin j)
    (hm : ∀ a, (Finset.univ.filter (fun i => sel i = a)).card ≤ m) (R : Fin n → Fin j → ℝ)
    {Z : (Fin b → ℝ) → Fin j → ℝ} (hZ : Measurable Z) {q : ℝ} (hq : 1 ≤ q) :
    wasserstein q (empiricalLaw (fun i t => R i (sel t)))
        ((stdPi b).map (fun x t => Z x (sel t))) ≤
      ENNReal.ofReal (Real.sqrt m) * wasserstein q (empiricalLaw R) ((stdPi b).map Z) := by
  sorry

/-- Lyapunov's inequality on each probability coupling orders the transport costs (P73 §2.4). -/
theorem wasserstein_mono_order {j : ℕ} (μ ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure μ]
    {q r : ℝ} (hq : 1 ≤ q) (hqr : q ≤ r) : wasserstein q μ ν ≤ wasserstein r μ ν := by
  sorry

/-- Match the common weights first, then couple the two residual probability vectors (P73 (6)). -/
theorem finite_matching {t : ℕ} (a b : Fin t → ℝ≥0∞) (ha : ∑ i, a i = 1) (hb : ∑ i, b i = 1) :
    ∃ h : Fin t → Fin t → ℝ≥0∞, (∀ i, ∑ j, h i j = a i) ∧ (∀ j, ∑ i, h i j = b j) ∧
      (∑ i, ∑ j, if i = j then 0 else h i j) = ∑ i, (a i - b i) := by
  sorry

/-- P73 (6): rounding both laws to a common mesh leaves only unmatched mass to transport. -/
theorem wasserstein_le_rounding {j t : ℕ} (q : ℝ) (hq : 1 ≤ q)
    (μ ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (grid : Fin t → Fin j → ℝ) (w : Fin t → (Fin j → ℝ) → ℝ≥0∞)
    (hw : ∀ a, Measurable (w a)) (hs : ∀ x, ∑ a, w a x = 1)
    (D : ℝ≥0∞) (hD : ∀ a b, rowDistance (grid a) (grid b) ≤ D) :
    wasserstein q μ ν ≤
      (∫⁻ x, ∑ a, w a x * rowDistance x (grid a) ^ q ∂μ) ^ (1 / q) +
      D * (∑ a, ((∫⁻ x, w a x ∂μ) - (∫⁻ x, w a x ∂ν))) ^ (1 / q) +
      (∫⁻ x, ∑ a, w a x * rowDistance x (grid a) ^ q ∂ν) ^ (1 / q) := by
  sorry

/-- Smooth mesh weights round the clipped cube with arbitrary resolution, as in P73 (6). -/
theorem smooth_box_rounding (j : ℕ) {R η : ℝ} (hR : 0 < R) (hη : 0 < η) :
    ∃ (t : ℕ) (g : Fin t → Fin j → ℝ) (w : Fin t → (Fin j → ℝ) → ℝ),
      (∀ a, ‖g a‖ ≤ R) ∧ (∀ a, Univ.PolySmooth (w a)) ∧
      (∀ a x, 0 ≤ w a x) ∧ (∀ x, ∑ a, w a x = 1) ∧
      ∀ a x, 0 < w a x → rowDistance x (g a) ≤
        ENNReal.ofReal (η + Real.sqrt j * max (‖x‖ - R) 0) := by
  sorry

/-- P73 (6)–(7): a finite list of smooth tests detects every fixed transport deviation. -/
theorem finite_transport_tests {j b : ℕ} {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z) {q ε : ℝ} (hq : 1 ≤ q) (hε : 0 < ε) :
    ∃ (t : ℕ) (f : Fin t → (Fin j → ℝ) → ℝ) (δ : ℝ), 0 < δ ∧
      (∀ a, Univ.PolySmooth (f a)) ∧ ∀ (n : ℕ), 0 < n → ∀ R : Fin n → Fin j → ℝ,
        ENNReal.ofReal ε ≤ wasserstein q (empiricalLaw R) ((stdPi b).map Z) →
          ∃ a, δ ≤ |(∑ i, f a (R i)) / n - ∫ ξ, f a (Z ξ) ∂stdPi b| := by
  sorry

/-- Fixed-tolerance deviation probabilities of an extended distance. -/
def TransportConvergence {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (I : (ℕ → ℝ≥0∞) → Prop) (μ : ∀ n, Measure (Ω n)) (W : ∀ n, Ω n → ℝ≥0∞) : Prop :=
  ∀ ε : ℝ, 0 < ε → I (fun n => μ n {ω | ENNReal.ofReal ε ≤ W n ω})

/-- P73 (7) transfers convergence of smooth empirical tests through a finite union. -/
theorem transport_of_tests {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] {j b : ℕ}
    (R : ∀ n, Ω n → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z) {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I)
    (h : ∀ f, Univ.PolySmooth f →
      CvI I μ (fun n ω => (∑ i, f (R n ω i)) / n) (∫ ξ, f (Z ξ) ∂stdPi b))
    {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence I μ (fun n ω => wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z)) := by
  sorry

/-- P73 (7) on a shared space needs only countably many finite test lists. -/
theorem transport_ae_of_tests {S : Type*} [MeasurableSpace S] {μ : Measure S} {j b : ℕ}
    (R : ∀ n : ℕ, S → Fin n → Fin j → ℝ) {Z : (Fin b → ℝ) → Fin j → ℝ}
    (hZ : Outer.CoordPL Z)
    (h : ∀ f, Univ.PolySmooth f → ∀ᵐ ω ∂μ, Tendsto
      (fun n => (∑ i, f (R n ω i)) / n) atTop (𝓝 (∫ ξ, f (Z ξ) ∂stdPi b))) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q → Tendsto (fun n => wasserstein q (empiricalLaw (R n ω)) ((stdPi b).map Z))
      atTop (𝓝 0) := by
  sorry

variable {M V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ)

/-- The comparison law is the same joint ket as in Lemma 4.8.2, at the limiting scalar tuple. -/
abbrev empiricalKetDistance (q : ℝ) (c₀ c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :=
  wasserstein q (empiricalLaw (P.rows K c x)) ((stdPi K).map (P.encoded.ketRow c₀ K K))

theorem ketRow_coordPL (c₀ : Fin d → ℝ) : Outer.CoordPL (P.encoded.ketRow c₀ K K) :=
  (Outer.frRows_good (mat := P.encoded.mat) (tr := P.encoded.tr) (σ := P.encoded.scale)
    (K := K) (kernPL_at P.encoded c₀) le_rfl).1

section WidthLaws

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → PrimitiveDraw M V n}
    {θ : ∀ n, Ω n → Fin d → ℝ} {c₀ : Fin d → ℝ}

/-- Gaussian empirical convergence in probability, P73 §1, §2.4 extending [TP4b:1219-1246]. -/
theorem gaussian_empirical_probability (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence ProbRate μ (fun n ω => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) := by
  refine transport_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀) rateIdeal_probRate ?_ hq
  intro f hf
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz hf
  exact nexort_in_probability P hpl hX hθ

/-- Gaussian empirical convergence completely, P73 §1, §2.4 extending [TP4b:1219-1246]. -/
theorem gaussian_empirical_complete (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    (hθ : ∀ a, CvI SummableRate μ (fun n ω => θ n ω a) (c₀ a)) {q : ℝ} (hq : 1 ≤ q) :
    TransportConvergence SummableRate μ (fun n ω => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) := by
  refine transport_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀) rateIdeal_summableRate ?_ hq
  intro f hf
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz hf
  exact nexort_complete P hpl hX hθ

end WidthLaws

/-- Gaussian empirical convergence on the given space, P73 E1 extending [TP4b:1219-1246]. -/
theorem gaussian_empirical_ae {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun n => empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) atTop (𝓝 0) := by
  refine transport_ae_of_tests (fun n ω => P.rows K (θ n ω) (X n ω)) (ketRow_coordPL P K c₀) ?_
  intro f hf
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz hf
  filter_upwards [nexort_ae P K hX hθ] with ω hω
  exact hω f L p hpl

end TensorEngine.Programs.OuterNG
