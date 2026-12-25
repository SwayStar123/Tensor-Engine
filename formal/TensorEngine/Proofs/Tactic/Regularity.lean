/- `fun_prop` for the project's regularity predicates: each predicate and its closure lemmas are registered, so a
   regularity side goal about a composite row function is closed by `fun_prop` from the leaves.

   Registered: `GenX.Lip`, `GenX.Plx`, `GenX.Muon.PlxM`, `GenX.NonSmooth.PB`, `Measurable.PolyBounded`,
   `Measurable.Controlled`, `DriftHalf.Mom` / `MomV` / `MomM`. Mathlib already registers `Measurable`,
   `AEMeasurable`, `StronglyMeasurable`, `AEStronglyMeasurable`, `Continuous`, `Differentiable`, ...; it does not
   register `Integrable` or `MemLp`. `PseudoLipschitz f L p` and `LocPL` carry constants or a base point that a
   composite does not share with its parts, so they are not `fun_prop` predicates: go through `Plx` and `Plx.pl`. -/
import Mathlib.Tactic.FunProp
import TensorEngine.Proofs.DepthRay.DriftHalf
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.Measurable.Controlled
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Muon.PL
import TensorEngine.Proofs.Programs.NonSmooth.PB

namespace TensorEngine.Programs.GenX

/-! ### Lipschitz scalar maps and pseudo-Lipschitz row functions -/

attribute [fun_prop] Lip lip_relu lip_const_mul lip_neg lip_sub

attribute [fun_prop] Plx plx_const plx_coord Plx.add Plx.sub Plx.mul Plx.comp

variable {m : ℕ}

/-- Finite sums, in the form `fun_prop` applies. -/
@[fun_prop]
lemma Plx.finset_sum {ι : Type*} (S : Finset ι) {f : ι → (Fin m → ℝ) → ℝ} (hf : ∀ i ∈ S, Plx (f i)) :
    Plx fun v => ∑ i ∈ S, f i v :=
  LocPL.finset_sum S (F := fun i _ v => f i v) hf

/-- A zero-padded coordinate read `eg (u v) b` of a vector with pseudo-Lipschitz coordinates. -/
@[fun_prop]
lemma Plx.eg {a : ℕ} {u : (Fin m → ℝ) → Fin a → ℝ} (hu : ∀ c, Plx fun v => u v c) (b : ℕ) :
    Plx fun v => eg (u v) b := by
  by_cases hb : b < a
  · simpa only [Programs.eg, dite_eq_left hb] using hu ⟨b, hb⟩
  · simpa only [Programs.eg, dite_eq_right hb] using plx_const (m := m) 0

namespace Muon

attribute [fun_prop] PlxM PlxM.const PlxM.add PlxM.mul PlxM.transpose PlxM.smul plx_trace

/-- An entry of a pseudo-Lipschitz matrix. -/
lemma PlxM.entry {K : ℕ} {F : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hF : PlxM F) (i j : Fin K) :
    Plx fun v => F v i j := hF i j

end Muon

namespace NonSmooth

attribute [fun_prop] PB PB.const PB.coord PB.add PB.sub PB.mul PB.finset_sum PB.ite_const PB.heav

end NonSmooth

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.Measurable

attribute [fun_prop] PolyBounded PolyBounded.const PolyBounded.add PolyBounded.sub PolyBounded.mul PolyBounded.pow
  PolyBounded.sum

attribute [fun_prop] Controlled controlled_const controlled_norm Controlled.add Controlled.mul

end TensorEngine.Programs.Measurable

namespace TensorEngine.DepthRay.DriftHalf

attribute [fun_prop] Mom Mom.const Mom.coord Mom.add Mom.sub Mom.mul Mom.sum

attribute [fun_prop] MomV MomV.add MomV.sub MomV.smul MomV.fun_smul MomV.dot

attribute [fun_prop] MomM MomM.const MomM.add MomM.sub MomM.mul MomM.transpose MomM.smul MomM.mulVec
  MomM.fun_smul_one

end TensorEngine.DepthRay.DriftHalf
