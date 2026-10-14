/- The part of `Proofs/RuleCheck/LinkNode.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link7
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- A linear layer: multiplier kf, init W0 (entries of second moment sd²), grown part G (the past steps' sum) and
    step ΔW, all along the ray. -/
structure LinLayer (Ω : ℝ → Type) (m nn : ℝ → ℕ) where
  kf : ℝ → ℝ
  sd : ℝ → ℝ
  W0 : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ
  G : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ
  ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ

namespace LinLayer

variable {m nn : ℝ → ℕ}

/-- The init matrix at a draw. -/
def W0' (L : LinLayer Ω m nn) : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ := fun N ω i j => L.W0 N i j ω

/-- The layer's output at init. -/
noncomputable def out (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) :
    ∀ N, Ω N → Fin (m N) → ℝ :=
  linRV m nn L.kf L.W0' X

/-- The layer's change per channel (the model's decomposition, `linearChange`). -/
noncomputable def chg (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) : Fin 3 → ∀ N, Ω N → Fin (m N) → ℝ :=
  linearChange m nn L.kf L.W0' L.G L.ΔW X DX

/-- The claims' hypotheses for a linear layer on input X with channel changes DX, and the scales it is derived with
    (init σ, step μ, grown gr, multiplier k, fan-in fi, update gains gs, propagation gain pg):
    * claims.LINEAR_INIT_FORWARD's hypotheses at init: each row of W0 has orthogonal entries of second moment sd²
      (in L²) and is independent of the input x and of each channel's change dx_c (independent propagation, which
      gives the propagation gain P = fan_in: `propAction_of_claim`); the independence of the changes is the
      gradient-independence assumption (GIA), false for a network trained by backpropagation;
    * the entries of x and of each dx_c in L² (`hX2`, `hD2`);
    * the scales: sd² ~ σ, kf² ~ k, fan_in of order N^fi (`SizeTheta`: between two positive multiples of N^fi, an
      integer, never an exact power);
    * the update structure's actions (not derived here: the update structure's claim): for some qmu ~ μ (the step's
      entry scale), qG ~ gr (the grown part's), Gq ~ gs (the update gain) and Ka ≥ 1, the step on x and on dx_S and
      the grown part on each dx_c act at most Ka times their model value;
    * integrability of the mean squares involved. -/
structure Claims (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (σ μ gr k fi pg : Exp) (gs : List Exp) : Prop where
  hm : ∀ N, 0 < m N
  hnn : ∀ N, 0 < nn N
  hn : SizeTheta A r nn fi
  hW2 : ∀ N i j, MemLp (L.W0 N i j) 2
  hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2
  hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2
  horth : ∀ N i j j', j ≠ j' → ∫ ω, L.W0 N i j ω * L.W0 N i j' ω = 0
  hsd : ∀ N i j, ∫ ω, (L.W0 N i j ω) ^ 2 = L.sd N ^ 2
  hind : ∀ N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => X N ω j)
  hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j)
  hs : Upper A r (fun N => L.sd N ^ 2) σ
  hk2 : Upper A r (fun N => L.kf N ^ 2) k
  actions : ∃ (qmu qG Gq : ℝ → ℝ) (Ka : ℝ), Upper A r qmu μ ∧ Upper A r qG gr ∧ UpperSum A r Gq gs ∧ 1 ≤ Ka ∧
    (Nonneg qmu ∧ Nonneg qG ∧ Nonneg Gq) ∧
    MsInt Ω m (linRV m nn L.kf L.ΔW X) ∧ MsInt Ω m (linRV m nn L.kf L.ΔW (DX 0)) ∧
    (∀ c, MsInt Ω m (linRV m nn L.kf L.G (DX c))) ∧ (∀ c, MsInt Ω m (linRV m nn L.kf L.W0' (DX c))) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn L.kf L.ΔW X) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qmu N * EQ Ω nn X N))) ∧
    (∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.ΔW (DX 0)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX 0) N))) ∧
    (∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.G (DX c)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))

end LinLayer

end TensorEngine.Rules
