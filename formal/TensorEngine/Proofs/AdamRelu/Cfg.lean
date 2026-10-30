/- T μP Adam steps of the relu MLP: the configuration (act = relu, act' = relu' = 1[· > 0], torch's backward with
   relu'(0) = 0) and the regularity hypotheses shared by all files of this area.

   The executed identities of `Programs/Adam/Exec.lean` hold for every configuration (`AdamMlp.run_identity`), so
   they apply to `rcfg` as they are; what changes for relu is the limit: relu' is the unit step step(var 0)
   (`RegR.hde`), so the row functions of the ideal program are piecewise (`NonSmooth.PExpr`), not pseudo-Lipschitz, and
   act is unbounded: the act-generic limit (`AdamMlp.RegA`, `RegR.regA`). -/
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.NonSmooth.TrainEval

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth

/-- The relu network: act = relu (`Ops.relu`), act' = 1[· > 0], loss derivative ℓ', learning rate η, Adam β₁, β₂, ε. -/
def rcfg (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) : Cfg := ⟨Ops.relu, heav, dl, η, β₁, β₂, ε⟩

/-- Regularity of a relu configuration: ℓ' Lipschitz, 0 < β₂ < 1, ε > 0. -/
structure RegR (c : Cfg) : Prop where
  act : c.act = Ops.relu
  dact : c.dact = heav
  dl : Lip c.dl
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε

lemma regR_rcfg {dl : ℝ → ℝ} (hdl : Lip dl) {η β₁ β₂ ε : ℝ} (h1 : 0 < β₂) (h2 : β₂ < 1) (h3 : 0 < ε) :
    RegR (rcfg dl η β₁ β₂ ε) :=
  ⟨rfl, rfl, hdl, h1, h2, h3⟩

variable {c : Cfg}

lemma RegR.regA (hc : RegR c) : RegA c := ⟨hc.act ▸ lip_relu, hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos⟩

lemma RegR.dactB (hc : RegR c) : ∃ B, ∀ x, |c.dact x| ≤ B := ⟨1, fun x => hc.dact ▸ abs_heav_le x⟩

/-- relu' = 1[· > 0] is the expression step(var 0). -/
lemma RegR.hde (hc : RegR c) (x : ℝ) : (PExpr.step (.var 0) : PExpr 1).eval ![x] = c.dact x := by
  rw [hc.dact]
  rfl

end TensorEngine.Programs.AdamRelu
