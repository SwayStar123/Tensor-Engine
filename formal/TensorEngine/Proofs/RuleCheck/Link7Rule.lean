/- The part of `Proofs/RuleCheck/Link7.lean` with the results about the rule model's records and helpers. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.ChannelBridgeRule
import TensorEngine.Proofs.RuleCheck.Link5Basic
import TensorEngine.Proofs.RuleCheck.Link7

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- **The linear op's change from its parts' actions** (`DeltaHyp.linear`). Hypotheses: the actions, each at most a
    constant Ka times its model value (N ≥ 1): the step on the input (`hUA`: Gq kk qmu ms x) and on the shared change
    (`hUA2`: the step no larger than the grown part, Gq kk qG ms dx_S), the grown part on each channel's change
    (`hGA`: Gq kk qG ms dx_c), the init part on each channel's change (`hPA`: kk s2 P ms dx_c); the actions' mean
    squares integrable; the model's side conditions (structure, update gains gs, propagation gain pg) as computed.
    The `∀ d` share hypothesis covers unlisted and `derivedAt`-pinned uses, not a size read at its given
    change (`shareOf`). -/
theorem deltaHyp_linear_of_actions {op : OpInfo} (hk : op.kind = "linear") {σ : Exp} {mu gr : Option Exp}
    {ctx : Ctx} {rest : List ChangeQ} {st : String} {rk : Option RankSetting} {gs : List Exp} {pg k : Exp}
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (hf : ctx.factor = some k)
    (hpg : ∀ d, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (m nn : ℝ → ℕ) (kf : ℝ → ℝ) (W0 G ΔW : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (qmu qG s2 P Gq : ℝ → ℝ) (hmu : OptScale A r qmu mu) (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ)
    (hkk : Upper A r (fun N => kf N ^ 2) k) (hP : Upper A r P pg) (hGq : UpperSum A r Gq gs)
    (h0 : Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg Gq ∧ Nonneg P)
    (iUA : MsInt Ω m (linRV m nn kf ΔW X)) (iUA2 : MsInt Ω m (linRV m nn kf ΔW (DX 0)))
    (iGA : ∀ c, MsInt Ω m (linRV m nn kf G (DX c))) (iPA : ∀ c, MsInt Ω m (linRV m nn kf W0 (DX c)))
    (Ka : ℝ) (hKa : 0 ≤ Ka)
    (hUA : ∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn kf ΔW X) N ≤ Ka * (Gq N * (kf N ^ 2 * qmu N * EQ Ω nn X N)))
    (hUA2 : ∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn kf ΔW (DX 0)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX 0) N)))
    (hGA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf G (DX c)) N ≤ Ka * (Gq N * (kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))
    (hPA : ∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn kf W0 (DX c)) N ≤ Ka * (kf N ^ 2 * s2 N * P N * EQ Ω nn (DX c) N))
    (hplain : Plain op) :
    DeltaHyp A r op (some ⟨some σ, mu, gr⟩) ctx (CQ Ω nn X DX :: rest)
      (CQ Ω m (linRV m nn kf W0 X) (linearChange m nn kf W0 G ΔW X DX)) := by
  obtain ⟨hbS, hbL, hbP, hbG⟩ := linearChange_bounds m nn kf W0 G ΔW X DX qmu qG s2 P Gq h0 iUA iUA2 iGA iPA Ka hKa
    hUA hUA2 hGA hPA
  obtain ⟨nmu, nG, ns2, nGq, nP⟩ := h0
  exact DeltaHyp.linear hk hst hrank hug hf hpg hmu hG hs2 hkk hP hGq
    ⟨EQ_nonneg nn X, CQ_nonneg nn X DX, nmu, nG, ns2, fun N _ => sq_nonneg _, nGq, nP⟩ (6 * Ka) hbS hbL hbP hbG hplain

end TensorEngine.Rules
