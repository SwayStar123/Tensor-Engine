/- The configuration of the normalised MLP with a trained RMSNorm gain, and its Adam part (`AdamMlp.Cfg`). No RMS op:
   the ideal program and its limits import only this; the executed state is `Defs.lean`. -/
import TensorEngine.Proofs.Programs.Adam.Defs

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs

/-- γ is the gain's initial value, ηG its learning rate. -/
structure Cfg where
  act : ℝ → ℝ
  dact : ℝ → ℝ
  dl : ℝ → ℝ
  η : ℝ
  β₁ : ℝ
  β₂ : ℝ
  εAdam : ℝ
  εNorm : ℝ
  γ : ℝ
  ηG : ℝ

/-- The Adam part of the configuration (ε = the Adam epsilon), in the form of `AdamMlp.Cfg`. -/
def Cfg.adam (c : Cfg) : AdamMlp.Cfg := ⟨c.act, c.dact, c.dl, c.η, c.β₁, c.β₂, c.εAdam⟩

@[simp] lemma Cfg.adam_act (c : Cfg) : c.adam.act = c.act := rfl
@[simp] lemma Cfg.adam_dact (c : Cfg) : c.adam.dact = c.dact := rfl
@[simp] lemma Cfg.adam_dl (c : Cfg) : c.adam.dl = c.dl := rfl
@[simp] lemma Cfg.adam_η (c : Cfg) : c.adam.η = c.η := rfl
@[simp] lemma Cfg.adam_β₁ (c : Cfg) : c.adam.β₁ = c.β₁ := rfl
@[simp] lemma Cfg.adam_β₂ (c : Cfg) : c.adam.β₂ = c.β₂ := rfl
@[simp] lemma Cfg.adam_ε (c : Cfg) : c.adam.ε = c.εAdam := rfl

end TensorEngine.Programs.NormAdam
