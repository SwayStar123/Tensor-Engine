/- T μP Adam steps of the relu MLP: the configuration (act = relu, act' = relu' = 1[· > 0], torch's backward with
   relu'(0) = 0) and the regularity hypotheses shared by all files of this area.

   The executed identities of `Programs/Adam/Exec.lean` hold for every configuration (`AdamMlp.run_identity`), so
   they apply to `rcfg` as they are; what changes for relu is the limit: relu' is a unit step, so the row functions
   of the ideal program are piecewise (`NonSmooth.PExpr`), not pseudo-Lipschitz, and act is unbounded. -/
import TensorEngine.Proofs.Programs.Adam.Defs
import TensorEngine.Proofs.Programs.Adam.AdamMap
import TensorEngine.Proofs.Programs.Adam.OuterClose
import TensorEngine.Proofs.Programs.Adam.TanhAdam
import TensorEngine.Proofs.Programs.NonSmooth.Defs
import TensorEngine.OpsReal.Elementwise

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

lemma lip_relu : Lip Ops.relu :=
  ⟨1, zero_le_one, fun x y => by
    simpa [Ops.relu_real] using abs_max_sub_max_le_abs x y 0⟩

lemma regR_rcfg {dl : ℝ → ℝ} (hdl : Lip dl) {η β₁ β₂ ε : ℝ} (h1 : 0 < β₂) (h2 : β₂ < 1) (h3 : 0 < ε) :
    RegR (rcfg dl η β₁ β₂ ε) :=
  ⟨rfl, rfl, hdl, h1, h2, h3⟩

variable {c : Cfg}

/-- A tame configuration with the same Adam parameters, for the lemmas of the Adam files that need `Reg`
    (they read only η, β₁, β₂, ε through `adS`). -/
abbrev tame (c : Cfg) : Cfg := tanhCfg c.η c.β₁ c.β₂ c.ε

lemma RegR.reg (hc : RegR c) : Reg (tame c) := reg_tanhCfg hc.β₂pos hc.β₂lt hc.εpos

lemma adS_tame {t : ℕ} (g : Fin t → ℝ) : adS (tame c) g = adS c g := rfl

lemma Uf_tame (t : ℕ) (p : Fin t → ℝ) : Uf (tame c) t p = Uf c t p := rfl

lemma QF_tame (t : ℕ) : QF (tame c) t = QF c t := rfl

lemma QG_tame (t : ℕ) : QG (tame c) t = QG c t := rfl

/-- Adam's update of a history is a pseudo-Lipschitz function of degree 0 (globally Lipschitz). -/
lemma RegR.adS_pl (hc : RegR c) (t : ℕ) : ∃ L, Limits.PseudoLipschitz (fun g : Fin t → ℝ => adS c g) L 0 := by
  obtain ⟨L, -, hL⟩ := adS_lip hc.β₂pos hc.β₂lt hc.εpos (c := c) t
  exact ⟨L, fun g g' => by simpa using hL g g'⟩

end TensorEngine.Programs.AdamRelu
