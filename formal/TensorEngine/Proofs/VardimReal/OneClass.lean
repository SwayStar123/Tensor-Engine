/- One-class specs at a common width n: the seed of `S : Spec Unit` is M square n × n matrices. `toIdx` relabels it
   and carries the seed law onto `matsLaw` (`toIdx_measurePreserving`). -/
import TensorEngine.Proofs.Programs.Defs
import TensorEngine.Proofs.VardimReal.Profile

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable (S : Spec Unit)

/-- The constant width profile. -/
abbrev wd (n : ℕ) : Unit → ℕ := fun _ => n

/-- The seed of a one-class spec, read as M square matrices. -/
def toIdx (n : ℕ) (W : WIdx S (wd n) → ℝ) : Idx S.M n → ℝ := fun x => W ⟨x.1, x.2.1, x.2.2⟩

/-- The index equivalence behind `toIdx`. -/
def idxEquiv (n : ℕ) : WIdx S (wd n) ≃ Idx S.M n where
  toFun x := (x.1, x.2.1, x.2.2)
  invFun x := ⟨x.1, x.2.1, x.2.2⟩
  left_inv := fun _ => rfl
  right_inv := fun _ => rfl

theorem toIdx_eq (n : ℕ) : (MeasurableEquiv.piCongrLeft (fun _ : Idx S.M n => ℝ) (idxEquiv S n) :
    (WIdx S (wd n) → ℝ) → (Idx S.M n → ℝ)) = toIdx S n := by
  funext W x
  have h := MeasurableEquiv.piCongrLeft_apply_apply
    (β := fun _ : Idx S.M n => ℝ) (idxEquiv S n) W ((idxEquiv S n).symm x)
  rw [Equiv.apply_symm_apply] at h
  exact h

theorem toIdx_measurableEmbedding (n : ℕ) : MeasurableEmbedding (toIdx S n) :=
  toIdx_eq S n ▸ MeasurableEquiv.measurableEmbedding _

theorem toIdx_measurePreserving (n : ℕ) : MeasurePreserving (toIdx S n) (law S (wd n)) (matsLaw S.M n) := by
  simpa only [toIdx_eq, law, matsLaw] using
    measurePreserving_piCongrLeft (fun _ : Idx S.M n => gaussianReal 0 1) (idxEquiv S n)

end TensorEngine.VardimReal
