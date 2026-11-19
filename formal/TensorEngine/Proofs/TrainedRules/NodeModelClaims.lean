/- The part of `Proofs/TrainedRules/Node.lean` with the results that evaluate the rule model, from proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleCheck.Link7Rule
import TensorEngine.Proofs.RuleCheck.SweepHyp
import TensorEngine.Proofs.TrainedRules.Gain
import TensorEngine.Proofs.TrainedRules.LinearNode
import TensorEngine.Proofs.TrainedRules.Node

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Defs

variable {m nn : ℝ → ℕ}

end Defs

/-- **A trained linear layer's node hypotheses**: as `nodeHyp_linear_real`, but the init part's propagation on each
    channel's change is bounded by the operator norm (no independence of the change from W0), so the propagation
    gain is the spectral 64 (n + n^2/m), which the model's `propagationGain` dominates when it is the spectral
    reading (`propagationGain_ge_one`: pg >= fan_in/2 and pg >= fan_in - fan_out/2 when the share of the change built
    through W^T is 0, the whole change).
    The `∀ d` share hypothesis covers unlisted and `derivedAt`-pinned uses, not a size read at its given
    change (`shareOf`). -/
theorem nodeHyp_linear_trained {op : OpInfo} {i : Nat} {σ μ gr k pg : Exp} {ctx : Ctx} {st : String}
    {rk : Option RankSetting} {gs : List Exp} {m nn : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (hk : op.kind = "linear")
    (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs)
    (hpgc : ∀ d, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (hsh : ∀ d, shareOf op ctx.assumptions d = some Exp.one) (hr : ∀ a, 0 ≤ r a)
    (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hDz : ∀ c N ω, ω ∉ E N → DX c N ω = 0)
    (hL : TClaims L A r E X DX σ μ gr k (fans op).1 (fans op).2 gs)
    (hplain : Plain op) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [CQ Ω nn X DX]
      (CQ Ω m (L.out X) (L.chg X DX)) := by
  obtain ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, ⟨nmu, nG, nGq⟩, iUA, iUA2, iGA, iPA, hUA, hUA2, hGA⟩ := hL.actions
  have hP : Upper A r (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) pg :=
    upper_spectral_gain hr hL.hn hL.hmN (propagationGain_ge_one (by simpa [hsh] using hpgc Exp.one)).1
      (propagationGain_ge_one (by simpa [hsh] using hpgc Exp.one)).2
  have hP0 : Nonneg (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) := fun N _ => by positivity
  refine ⟨FwdHyp.prim (fwdHyp_linearInit_theta hk hf hcoh m nn hL.hm L.kf L.sd L.W0 X hL.hW2 hL.hX2 hL.horth hL.hsd
    hL.hind hL.hn hL.hs hL.hk2) rfl, ?_, CQ_nonneg m _ _ 0, CQ_nonneg m _ _ 1, CQ_nonneg m _ _ 2, CQ_nonneg m _ _ 3⟩
  refine deltaHyp_linear_of_actions hk hst hrank hug hf hpgc m nn L.kf L.W0' L.G L.ΔW X DX qmu qG
    (fun N => L.sd N ^ 2) (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) Gq hmu hG hL.hs hL.hk2 hP hGq
    ⟨nmu, nG, fun N _ => sq_nonneg _, nGq, hP0⟩ iUA iUA2 iGA iPA Ka (by linarith)
    hUA hUA2 hGA (fun c N hN => ?_) hplain
  have h := EQ_linRV_le_opBound m nn L.kf L.sd L.W0' (DX c) E N (hL.hm N) (hL.hnn N) (hL.hDi c)
    (fun ω hω => hop N ω hω) (fun ω hω => hDz c N ω hω)
  have h0 : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) * EQ Ω nn (DX c) N :=
    mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (by positivity)) (EQ_nonneg nn (DX c) N hN)
  calc EQ Ω m (linRV m nn L.kf L.W0' (DX c)) N
      ≤ 1 * (L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) * EQ Ω nn (DX c) N) := by
        rw [one_mul]; exact h
    _ ≤ Ka * (L.kf N ^ 2 * (fun N => L.sd N ^ 2) N * (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) N
        * EQ Ω nn (DX c) N) := mul_le_mul_of_nonneg_right hKa h0

end TensorEngine.Rules.Trained
