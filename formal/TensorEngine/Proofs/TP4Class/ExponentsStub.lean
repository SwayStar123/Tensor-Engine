import Mathlib.Data.Fintype.Order
import Mathlib.Data.Real.Basic

noncomputable section

namespace TensorEngine.TP4Class

/-- TP4 [MP:25–27], with the readout separated from the hidden layers. -/
structure AbcParam (L : ℕ) where
  a : Fin L → ℝ
  b : Fin L → ℝ
  aOut : ℝ
  bOut : ℝ
  c : ℝ

namespace AbcParam

variable {k : ℕ} (p : AbcParam (k + 1))

def initOut := p.aOut + p.bOut
def updateOut := 2 * p.aOut + p.c

/-- TP4 [TP4:990], including the updated-readout scale after the first step. -/
def r_l (l : Fin (k + 1)) : ℝ :=
  min p.initOut p.updateOut + p.c - 1 + 2 * p.a l + (if l = 0 then 1 else 0)

/-- TP4 [MP:49–53], over a nonempty body. -/
noncomputable def r : ℝ := Finset.univ.inf' Finset.univ_nonempty p.r_l

def InitConditions : Prop :=
  (∀ l, p.a l + p.b l = if l = 0 then 0 else 1 / 2) ∧ 1 / 2 ≤ p.initOut

def Conditions : Prop :=
  p.InitConditions ∧ 0 ≤ p.r ∧ 1 ≤ p.updateOut ∧ 1 ≤ p.initOut + p.r

def OnOutputFacet : Prop := p.updateOut = 1 ∨ p.initOut + p.r = 1

def standard (k : ℕ) (c : ℝ) : AbcParam (k + 1) :=
  ⟨fun _ => 0, fun l => if l = 0 then 0 else 1 / 2, 0, 1 / 2, c⟩

end AbcParam
end TensorEngine.TP4Class
