import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

/-- Each standardized entry may have its own law, including across widths [TP4b:1073-1090]. -/
structure EntryLaws (M : ℕ) where
  law : (n : ℕ) → Idx M n → Measure ℝ
  std : ∀ n e, Univ.Std (law n e)
  moments : ∃ m : ℕ → ℝ, ∀ n e, Univ.InClass m (law n e)

/-- Independent random signs give an admissible non-Gaussian draw at every positive width. -/
def rademacherEntries (M : ℕ) : EntryLaws M where
  law _ _ := Univ.rademacher
  std _ _ := Univ.std_subG_rademacher.1
  moments := ⟨_, fun _ _ => Univ.inClass_of_std Univ.std_subG_rademacher.1
    Univ.std_subG_rademacher.2.integrable_abs_pow⟩

/-- Only the matrix factor changes in the primitive draw of Setup 2.6.4. -/
def drawLaw {M : ℕ} (E : EntryLaws M) (V n : ℕ) : Measure (PrimitiveDraw M V n) :=
  (Measure.pi fun _ : Fin n => stdPi V).prod (Univ.prodLaw (E.law n))

instance {M : ℕ} (E : EntryLaws M) (V n : ℕ) : IsProbabilityMeasure (drawLaw E V n) := by
  letI : ∀ e, IsProbabilityMeasure (E.law n e) := fun e => (E.std n e).prob
  unfold drawLaw
  infer_instance

/-- The fresh blocks encoding initial vectors have Gaussian entries even in a hybrid draw. -/
def encodedEntry {M : ℕ} (E : EntryLaws M) (V n : ℕ) (e : Idx ((M + 1) + V) n) : Measure ℝ :=
  if h : e.1.val < M then E.law n (⟨e.1.val, h⟩, e.2) else gaussianReal 0 1

abbrev readDraw {M V n : ℕ} (W : Idx ((M + 1) + V) n → ℝ) : PrimitiveDraw M V n :=
  (OuterRate.decodeVectorInput (M := M) (V := V) (d := 0) (W, 0)).1

theorem readDraw_preserving {M : ℕ} (E : EntryLaws M) (V n : ℕ) :
    MeasurePreserving (readDraw (M := M) (V := V) (n := n))
      (Univ.prodLaw (encodedEntry E V n)) (drawLaw E V n) := by
  sorry

theorem avg_readDraw {M V d K n : ℕ} (P : PrimitiveProgram M V d) (f : (Fin (K + K) → ℝ) → ℝ)
    (c : Fin d → ℝ) (W : Idx ((M + 1) + V) n → ℝ) :
    P.encoded.avg f c n W = P.avg f c (readDraw W) :=
  avg_of_completion P ⟨fun _ => rfl, rfl⟩ f c

/-- Flatten scalar, anchor and inner slots only at the interface to Univ.PolySmooth. -/
abbrev KernelIndex (d k r : ℕ) := Fin d ⊕ ((Option (Fin r)) × Fin (k + k))

def flatKernel {d : ℕ} (P : ScalarKernels d) (k : ℕ)
    (x : Fin (Fintype.card (KernelIndex d k (P.order k))) → ℝ) : ℝ :=
  let v := fun a : KernelIndex d k (P.order k) => x (Fintype.equivFin _ a)
  P.kernel (fun i => v (.inl i)) k (fun j => v (.inr (none, j)))
    (fun t j => v (.inr (some t, j)))

/-- Check only the executed lines, using the constant companion on primitive input lines. -/
def SmoothPrefix {M d : ℕ} (P : ScalarProgram M d) (K : ℕ) : Prop :=
  ∀ k < K, Univ.PolySmooth (flatKernel P.toScalarKernels k)

/-- All orders have a width-uniform bound, with a separate constant for each order. -/
def ScalarMoments {d : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (θ : ∀ n, Ω n → Fin d → ℝ) : Prop :=
  ∀ k : ℕ, ∃ C : ℝ, ∀ n, 0 < n → Integrable (fun w => ‖θ n w‖ ^ k) (μ n) ∧
    ∫ w, ‖θ n w‖ ^ k ∂μ n ≤ C

end TensorEngine.Programs.OuterNG
