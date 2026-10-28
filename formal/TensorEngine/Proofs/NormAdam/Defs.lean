/- The executed Adam state of the normalised MLP with a trained RMSNorm gain.

   Forward at x0 through the executed ops: h1 = `netH1 U x0`, a = act(h1), x1 = `Ops.rmsnormGain ε_norm g a` (g the
   per-coordinate gain, a parameter), h2 = `Ops.linear (1/√n) W x1`, f = `Ops.linear (1/n) [v] act(h2)`; backward
   (n times the gradients): δh2 = ℓ'(f) v act'(h2), δx1 = `Ops.linearT (1/√n) W δh2`, dA = `Ops.rmsnormGainVjp`.
   Adam trains U, W, v and g; the gain starts at γ with learning rate ηG (ηG = 0: a frozen gain). -/
import TensorEngine.Proofs.NormLimit.NetDefs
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

/-- The weights and Adam moments of `AdamMlp.Net`, and the gain g with its moments. -/
structure Net (n : ℕ) extends AdamMlp.Net n where
  g : Fin n → ℝ
  mg : Fin n → ℝ
  wg : Fin n → ℝ

variable (c : Cfg) {n : ℕ}

abbrev x0 : Fin 2 → ℝ := ![1, 0]

/-- a = act(h1). -/
abbrev actN (S : Net n) : Fin n → ℝ := NormNet.netAN c.act S.U x0
def x1N (S : Net n) : Fin n → ℝ := Ops.rmsnormGain c.εNorm S.g (actN c S)
def h2N (S : Net n) : Fin n → ℝ := Ops.linear (1 / Real.sqrt n) S.W (x1N c S)
def outN (S : Net n) : ℝ := Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => S.v) (fun i => c.act (h2N c S i)) 0
def delta2N (S : Net n) : Fin n → ℝ := fun i => c.dl (outN c S) * S.v i * c.dact (h2N c S i)
def dx1N (S : Net n) : Fin n → ℝ := Ops.linearT (1 / Real.sqrt n) S.W (delta2N c S)
def dAN (S : Net n) : Fin n → ℝ := Ops.rmsnormGainVjp c.εNorm S.g (dx1N c S) (actN c S)

def gradU (S : Net n) (i : Fin n) (j : Fin 2) : ℝ :=
  1 / (n : ℝ) * (c.dact (GenX.netH1 S.U x0 i) * dAN c S i) * x0 j
def gradW (S : Net n) (i j : Fin n) : ℝ := 1 / (n : ℝ) * delta2N c S i * x1N c S j * (1 / Real.sqrt n)
def gradV (S : Net n) (i : Fin n) : ℝ := c.dl (outN c S) * (1 / (n : ℝ)) * c.act (h2N c S i)
def gradG (S : Net n) (i : Fin n) : ℝ := 1 / (n : ℝ) * dx1N c S i * Ops.rmsnorm c.εNorm (actN c S) i

/-- One shipped-Adam step, with the μP learning rates and epsilons of `AdamMlp.step` and, for the gain, learning
    rate ηG and epsilon ε_Adam/n. -/
def step (S : Net n) (t : ℕ) : Net n :=
  let gU := gradU c S
  let gW := gradW c S
  let gv := gradV c S
  let gg := gradG c S
  let mU := fun i j => c.β₁ * S.mU i j + (1 - c.β₁) * gU i j
  let wU := fun i j => c.β₂ * S.wU i j + (1 - c.β₂) * (gU i j * gU i j)
  let mW := fun i j => c.β₁ * S.mW i j + (1 - c.β₁) * gW i j
  let wW := fun i j => c.β₂ * S.wW i j + (1 - c.β₂) * (gW i j * gW i j)
  let mv := fun i => c.β₁ * S.mv i + (1 - c.β₁) * gv i
  let wv := fun i => c.β₂ * S.wv i + (1 - c.β₂) * (gv i * gv i)
  let mg := fun i => c.β₁ * S.mg i + (1 - c.β₁) * gg i
  let wg := fun i => c.β₂ * S.wg i + (1 - c.β₂) * (gg i * gg i)
  { U := fun i j => S.U i j - c.η * Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (t + 1) (mU i j) (wU i j)
    W := fun i j => S.W i j - c.η / Real.sqrt n *
      Training.adamUpd c.β₁ c.β₂ (c.εAdam / (n * Real.sqrt n)) (t + 1) (mW i j) (wW i j)
    v := fun i => S.v i - c.η * Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (t + 1) (mv i) (wv i)
    g := fun i => S.g i - c.ηG * Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (t + 1) (mg i) (wg i)
    mU := mU
    wU := wU
    mW := mW
    wW := wW
    mv := mv
    wv := wv
    mg := mg
    wg := wg }

def run (S₀ : Net n) : ℕ → Net n
  | 0 => S₀
  | t + 1 => step c (run S₀ t) t

/-- The start from weights θ: gain γ, zero moments. -/
def netState (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : Net n :=
  { U := θ.1, W := θ.2.1, v := θ.2.2, mU := 0, wU := 0, mW := 0, wW := 0, mv := 0, wv := 0, g := fun _ => c.γ,
    mg := 0, wg := 0 }

end TensorEngine.Programs.NormAdam
