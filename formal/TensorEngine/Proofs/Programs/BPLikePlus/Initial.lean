import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.Programs.Initial.Law

open MeasureTheory ProbabilityTheory
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ}

/-- The first D slots reserve one fresh square forward matrix per input coordinate across all CDCs. -/
structure ClassSeeds (S : Spec C) (D T : ℕ) where
  prefix_le : D ≤ T
  dim : C → ℕ
  slot : (Σ c, Fin (dim c)) ≃ Fin D
  source_eq : ∀ s : Fin D, S.source (S.mat s) = (slot.symm s).1
  target_eq : ∀ s : Fin D, S.target (S.mat s) = (slot.symm s).1
  forward : ∀ s : Fin D, S.tr s = false
  distinct : Function.Injective (fun s : Fin D => S.mat s)
  reserved : ∀ (k : Fin T), D ≤ k.val → ∀ s : Fin D, S.mat k ≠ S.mat s
  mean : (c : C) → Fin (dim c) → ℝ
  cov : (c : C) → Matrix (Fin (dim c)) (Fin (dim c)) ℝ
  psd : ∀ c, (cov c).PosSemidef

namespace ClassSeeds

variable (E : ClassSeeds S D T)

/-- The classwise affine read in the user's padded G-var coordinates. -/
def decode {k : ℕ} (c : C) (u : Fin k → ℝ) : Fin k → ℝ := fun i =>
  if hi : i.val < D then
    let s := E.slot.symm ⟨i, hi⟩
    if s.1 = c then E.mean s.1 s.2 + ∑ l, CFC.sqrt (E.cov s.1) s.2 l * eg u (E.slot ⟨s.1, l⟩) else 0
  else u i

/-- Input slots precede the first computed scalar and the first program MatMul. -/
def body (_E : ClassSeeds S D T) : Spec C := { S with
  σ := fun k => if k < D then 1 else S.σ k
  φ := fun k m u => if k < D then 1 else S.φ k m u
  ψ := fun k m u => if k < D then 0 else S.ψ k m u }

/-- The constant-input evaluator decodes the input block at every actual Nonlin⁺ and Moment read. -/
def encoded : Spec C := { E.body with
  φ := fun k m u => if k < D then 1 else S.φ k m (E.decode (S.inputClass k) u)
  ψ := fun k m u => if k < D then 0 else S.ψ k m (E.decode (S.momentClass k) u) }

abbrev Rows (N : C → ℕ) := (c : C) → Fin (N c) → Fin (E.dim c) → ℝ

/-- All entries of every weight available to a program MatMul. -/
abbrev Weight (N : C → ℕ) := {i : WIdx S N // ∀ s : Fin D, i.1 ≠ S.mat s}

abbrev Sample (N : C → ℕ) := E.Rows N × (Weight (S := S) (D := D) N → ℝ)

variable [Fintype C]

def sampleLaw (N : C → ℕ) : Measure (E.Sample N) :=
  (Measure.pi fun c => Measure.pi fun _ : Fin (N c) => IV.ivRow (E.mean c) (E.cov c)).prod
    (Measure.pi fun _ => gaussianReal 0 1)

def rawRows (N : C → ℕ) (W : WIdx S N → ℝ) : E.Rows N :=
  fun c j i => execute E.encoded N W D (E.slot ⟨c, i⟩) j

def sample (N : C → ℕ) (W : WIdx S N → ℝ) : E.Sample N :=
  (fun c j => E.mean c + CFC.sqrt (E.cov c) *ᵥ E.rawRows N W c j, fun z => W z.val)

/-- The orthonormal seed row sums and all untouched entries have their full product law. -/
theorem fresh_class_seed_law (N : C → ℕ) (hN : ∀ c, 0 < N c) :
    MeasurePreserving (fun W : WIdx S N → ℝ =>
      (E.rawRows N W, fun z : Weight (S := S) (D := D) N => W z.val)) (law S N)
      ((Measure.pi fun c => Measure.pi fun _ : Fin (N c) => stdPi (E.dim c)).prod
        (Measure.pi fun _ => gaussianReal 0 1)) := by
  sorry

end ClassSeeds

/-- TP2 [F:511–517] joint sampling of all Gaussian inputs and all program weights, including singular inputs. -/
theorem gaussian_class_inputs [Fintype C] (E : ClassSeeds S D T) (N : C → ℕ) (hN : ∀ c, 0 < N c) :
    MeasurePreserving (E.sample N) (law S N) (E.sampleLaw N) := by
  have hrow (c : C) : MeasurePreserving (fun u => E.mean c + CFC.sqrt (E.cov c) *ᵥ u)
      (stdPi (E.dim c)) (IV.ivRow (E.mean c) (E.cov c)) :=
    ⟨IV.measurable_mulVec_add _ _, (IV.ivRow_eq _ _).symm⟩
  letI : ∀ c : C, IsProbabilityMeasure (IV.ivRow (E.mean c) (E.cov c)) := fun c => by
    unfold IV.ivRow
    infer_instance
  have hrows : MeasurePreserving (fun u : E.Rows N => fun c j => E.mean c + CFC.sqrt (E.cov c) *ᵥ u c j)
      (Measure.pi fun c => Measure.pi fun _ : Fin (N c) => stdPi (E.dim c))
      (Measure.pi fun c => Measure.pi fun _ : Fin (N c) => IV.ivRow (E.mean c) (E.cov c)) :=
    measurePreserving_pi _ _ (fun c : C => measurePreserving_pi _ _ (fun _ : Fin (N c) => hrow c))
  exact (hrows.prod (MeasurePreserving.id _)).comp (E.fresh_class_seed_law N hN)

end TensorEngine.VardimReal
