import TensorEngine.Proofs.Programs.OuterNG.Partials
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Entry

open MeasureTheory Filter Topology
open scoped ENNReal ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

/-- The squared L²ᵏ norm grows by at most 2k−1 times the squared norm of a martingale increment. -/
theorem even_moment_increment {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (k : ℕ) (hk : 0 < k) (S D : Ω → ℝ) (hS : Measurable S) (hD : Measurable D)
    (hs : Integrable (fun ω => |S ω| ^ (2 * k)) μ) (hd : Integrable (fun ω => |D ω| ^ (2 * k)) μ)
    (hc : ∫ ω, S ω ^ (2 * k - 1) * D ω ∂μ = 0) :
    (∫ ω, |S ω + D ω| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) ≤
      (∫ ω, |S ω| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) +
        (2 * (k : ℝ) - 1) * (∫ ω, |D ω| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) := by
  sorry

/-- A product martingale turns single-entry replacement costs into centered moments. -/
theorem centered_moment_of_replacements {M n : ℕ} (ν : Idx M n → Measure ℝ)
    [∀ e, IsProbabilityMeasure (ν e)] (F : (Idx M n → ℝ) → ℝ) (hF : Measurable F)
    (k : ℕ) (hk : 0 < k) (hi : Integrable (fun W => |F W| ^ (2 * k)) (prodLaw ν))
    (B : ℝ) (hB : 0 ≤ B)
    (h : ∀ e, ∫ z, |F z.1 - F (Function.update z.1 e z.2)| ^ (2 * k)
      ∂((prodLaw ν).prod (ν e)) ≤ B) :
    ∫ W, |F W - ∫ U, F U ∂prodLaw ν| ^ (2 * k) ∂prodLaw ν ≤
      ((2 * (k : ℝ) - 1) * Fintype.card (Idx M n)) ^ k * B := by
  sorry

/-- Resample via the zero entry so the other entries retain their product law. -/
theorem replacement_moment {M d : ℕ} {m : ℕ → ℝ}
    (F : (n : ℕ) → (Fin d → ℝ) → (Idx M n → ℝ) → ℝ)
    (hF : ParamTame m (fun n (_ : Unit) c W => F n c W))
    (hD : ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (F n c) W))
    (l : List (Fin d)) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ n, 0 < n → ∀ (ν : Idx M n → Measure ℝ),
      (∀ e, InClass m (ν e)) → ∀ e c,
      let G := fun W => scalarPartial l (fun u => F n u W) c
      ∫ z, |G z.1 - G (Function.update z.1 e z.2)| ^ (2 * k) ∂((prodLaw ν).prod (ν e))
        ≤ C * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := by
  sorry

variable {M V d K : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M)
    {f : (Fin (K + K) → ℝ) → ℝ}

/-- Center the executed scalar at its own expectation with the scalar parameters held fixed. -/
def readoutMean (f : (Fin (K + K) → ℝ) → ℝ) (n : ℕ) (c : Fin d → ℝ) : ℝ :=
  ∫ x, P.avg f c x ∂drawLaw E V n

/-- Finite-width expectation commutes with scalar differentiation and has uniform polynomial slope. -/
theorem mean_scalar_stability (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) :
    (∀ n, ContDiff ℝ ∞ (readoutMean P E f n)) ∧
    (∀ n (l : List (Fin d)) c, scalarPartial l (readoutMean P E f n) c =
      ∫ x, scalarPartial l (fun u => P.avg f u x) c ∂drawLaw E V n) ∧
    ∃ (B : ℝ) (D : ℕ), ∀ n c c',
      |readoutMean P E f n c - readoutMean P E f n c'| ≤ B * (1 + ‖c‖ + ‖c'‖) ^ D * ‖c - c'‖ := by
  sorry

/-- Mixed scalar derivatives of the centered readout have Gaussian-order even moments. -/
theorem centered_scalar_jets (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (l : List (Fin d)) (k : ℕ) (hk : 0 < k) :
    ∃ (C : ℝ) (D : ℕ), ∀ n c,
      Integrable (fun x => |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k))
        (drawLaw E V n) ∧
      ∫ x, |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k)
        ∂drawLaw E V n ≤ C * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ k := by
  sorry

/-- Iterated one-dimensional FTC bounds a cube supremum by integrals of its mixed partials. -/
theorem unit_cube_jet_bound {d : ℕ} (F : (Fin d → ℝ) → ℝ) (hF : ContDiff ℝ ∞ F)
    (b x : Fin d → ℝ) (hx : x ∈ Set.Icc b (b + 1)) :
    |F x| ≤ ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d,
      ∫ u in Set.Icc b (b + 1), |scalarPartial (List.ofFn t) F u| := by
  sorry

/-- One envelope controls the centered field at all scalar parameters, including draw-dependent ones. -/
theorem uniform_fluctuations (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (k : ℕ) (hk : 0 < k) :
    ∃ (D : ℕ) (C : ℝ) (Z : (n : ℕ) → PrimitiveDraw M V n → ℝ),
      (∀ n, Measurable (Z n)) ∧
      (∀ n, Integrable (fun x => |Z n x| ^ (2 * k)) (drawLaw E V n) ∧
        ∫ x, |Z n x| ^ (2 * k) ∂drawLaw E V n ≤ C / ((n : ℝ) + 1) ^ k) ∧
      ∀ n c x, |P.avg f c x - readoutMean P E f n c| ≤ |Z n x| * (1 + ‖c‖) ^ D := by
  sorry

/-- The smooth scalar bias changes by O(1/√n) in the Lindeberg swap [TP4b:lemma:dc_bound]. -/
theorem mean_gaussian_comparison (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∃ C : ℝ, ∀ n, 0 < n →
      |readoutMean P E f n c₀ - ∫ x, P.avg f c₀ x ∂primitiveLaw M V n| ≤ C / Real.sqrt n := by
  sorry

/-- The Gaussian scalar comparison gives the deterministic centering error at a frozen input [TP4b:1219-1239]. -/
theorem mean_ket_bias (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) *
      (readoutMean P E f n c₀ - P.encoded.ketAvg f c₀)) atTop (𝓝 0) := by
  sorry

end TensorEngine.Programs.OuterNG
