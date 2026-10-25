/- The executed Adam state for the normalised MLP of `NormLimit`.

   This module deliberately uses `NormNet.netGradUN/WN/VN`: the gradients are therefore the
   already-proved derivatives through the executed RMS normalisation, rather than a second
   transcription of its backward pass.  The scalar gain is frozen. -/
import TensorEngine.Proofs.NormLimit.NetDefs
import TensorEngine.Proofs.Programs.Adam.Defs

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs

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

/-- The Adam part of the configuration (ε = the Adam epsilon), in the form of `AdamMlp.Cfg`. -/
def Cfg.adam (c : Cfg) : AdamMlp.Cfg := ⟨c.act, c.dact, c.dl, c.η, c.β₁, c.β₂, c.εAdam⟩

@[simp] lemma Cfg.adam_act (c : Cfg) : c.adam.act = c.act := rfl
@[simp] lemma Cfg.adam_dact (c : Cfg) : c.adam.dact = c.dact := rfl
@[simp] lemma Cfg.adam_dl (c : Cfg) : c.adam.dl = c.dl := rfl
@[simp] lemma Cfg.adam_η (c : Cfg) : c.adam.η = c.η := rfl
@[simp] lemma Cfg.adam_β₁ (c : Cfg) : c.adam.β₁ = c.β₁ := rfl
@[simp] lemma Cfg.adam_β₂ (c : Cfg) : c.adam.β₂ = c.β₂ := rfl
@[simp] lemma Cfg.adam_ε (c : Cfg) : c.adam.ε = c.εAdam := rfl

abbrev Net := AdamMlp.Net

variable (c : Cfg) {n : ℕ}

abbrev x0 : Fin 2 → ℝ := ![1, 0]

def gradU (S : Net n) := NormNet.netGradUN c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v x0
def gradW (S : Net n) := NormNet.netGradWN c.act c.dact c.dl c.εNorm c.γ S.W S.U S.v x0
def gradV (S : Net n) := NormNet.netGradVN c.act c.dl c.εNorm c.γ S.W S.U S.v x0

/-- One shipped-Adam step, with the same μP learning rates and epsilons as `AdamMlp.step`.
    In particular the normaliser gain is not part of the state and cannot move. -/
def step (S : Net n) (t : ℕ) : Net n :=
  let gU := gradU c S
  let gW := gradW c S
  let gv := gradV c S
  let mU := fun i j => c.β₁ * S.mU i j + (1 - c.β₁) * gU i j
  let wU := fun i j => c.β₂ * S.wU i j + (1 - c.β₂) * (gU i j * gU i j)
  let mW := fun i j => c.β₁ * S.mW i j + (1 - c.β₁) * gW i j
  let wW := fun i j => c.β₂ * S.wW i j + (1 - c.β₂) * (gW i j * gW i j)
  let mv := fun i => c.β₁ * S.mv i + (1 - c.β₁) * gv i
  let wv := fun i => c.β₂ * S.wv i + (1 - c.β₂) * (gv i * gv i)
  { U := fun i j => S.U i j - c.η * Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (t + 1) (mU i j) (wU i j)
    W := fun i j => S.W i j - c.η / Real.sqrt n *
      Training.adamUpd c.β₁ c.β₂ (c.εAdam / (n * Real.sqrt n)) (t + 1) (mW i j) (wW i j)
    v := fun i => S.v i - c.η * Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (t + 1) (mv i) (wv i)
    mU := mU
    wU := wU
    mW := mW
    wW := wW
    mv := mv
    wv := wv }

def run (S₀ : Net n) : ℕ → Net n
  | 0 => S₀
  | t + 1 => step c (run S₀ t) t

end TensorEngine.Programs.NormAdam
