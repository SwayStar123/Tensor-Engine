/- The trained linear layer's node hypotheses (`NodeHyp`): the claims' hypotheses WITHOUT gradient independence.
   Compared with `LinLayer.Claims` (LinkNode.lean): the field `hindD` (init rows independent of each channel's change:
   false after training) is replaced by an operator-norm event (`hop`: on E the init matrix W0 has
   |W0 v|^2 <= 64 sd^2 (m + n) |v|^2 for all v) and the channel changes vanishing off E; the propagation gain is then
   the spectral n + n^2/m instead of n. The forward fields (`hind`: the base point's input independent of the init
   rows) are unchanged: they describe the layer at its initial point. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.LinearNode

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Defs

variable {m nn : ℝ → ℕ}

/-- The update structure's actions, the exact shape of `LinLayer.Claims.actions` (the step on the input and on the
    shared change, the grown part on each channel's change, each at most Ka times its model value): the interface
    to the lemma deriving them from the optimizers' claims. -/
def ActionsHyp (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (μ gr : Exp) (gs : List Exp) : Prop :=
  ∃ (qmu qG Gq : ℝ → ℝ) (Ka : ℝ), Upper A r qmu μ ∧ Upper A r qG gr ∧ UpperSum A r Gq gs ∧ 1 ≤ Ka ∧
    (Nonneg qmu ∧ Nonneg qG ∧ Nonneg Gq) ∧
    MsInt Ω m (linRV m nn L.kf L.ΔW X) ∧ MsInt Ω m (linRV m nn L.kf L.ΔW (DX 0)) ∧
    (∀ c, MsInt Ω m (linRV m nn L.kf L.G (DX c))) ∧ (∀ c, MsInt Ω m (linRV m nn L.kf L.W0' (DX c))) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn L.kf L.ΔW X) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qmu N * EQ Ω nn X N))) ∧
    (∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.ΔW (DX 0)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX 0) N))) ∧
    (∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.G (DX c)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))

/-- The hypotheses of a TRAINED linear layer on input X (base point) with channel changes DX, and its scales (init σ,
    step μ, grown gr, multiplier k, fan-in fi, fan-out fo, update gains gs):
    * the base point's forward (claims.LINEAR_INIT_FORWARD, as in `LinLayer.Claims`);
    * (the operator-norm event E, on which the init matrix has squared operator norm at most 64 sd^2 (m + n), is an
      argument `hop` of the node lemma; for Gaussian entries its complement has probability at most
      (9 e^-8)^(m+n): `transpose_reuse_spectral`);
    * `hDi`: the channel changes' mean squares are integrable; nothing is assumed about how they depend on W0
      (trained by backpropagation through W0 included); that they vanish off E is an argument of the node lemma;
    * the sizes n = cn N^fi, m = cm N^fo, the scales, the actions. -/
structure TClaims (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ) (E : ∀ N, Set (Ω N))
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) (σ μ gr k fi fo : Exp)
    (gs : List Exp) : Prop where
  hm : ∀ N, 0 < m N
  hnn : ∀ N, 0 < nn N
  hn : ThetaSize A r nn fi
  hmN : ThetaSize A r m fo
  hW2 : ∀ N i j, MemLp (L.W0 N i j) 2
  hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2
  horth : ∀ N i j j', j ≠ j' → ∫ ω, L.W0 N i j ω * L.W0 N i j' ω = 0
  hsd : ∀ N i j, ∫ ω, (L.W0 N i j ω) ^ 2 = L.sd N ^ 2
  hind : ∀ N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => X N ω j)
  hs : Upper A r (fun N => L.sd N ^ 2) σ
  hk2 : Upper A r (fun N => L.kf N ^ 2) k
  hDi : ∀ c, MsInt Ω nn (DX c)
  actions : ActionsHyp L A r X DX μ gr gs

end Defs

/-- **A trained linear layer's node hypotheses**: as `nodeHyp_linear_real`, but the init part's propagation on each
    channel's change is bounded by the operator norm (no independence of the change from W0), so the propagation
    gain is the spectral 64 (n + n^2/m), which the model's `propagationGain` dominates when it is the spectral
    reading (`propagationGain_ge_one`: pg >= fan_in/2 and pg >= fan_in - fan_out/2 when the share of the change built
    through W^T is 0, the whole change). -/
theorem nodeHyp_linear_trained {op : OpInfo} {i : Nat} {σ μ gr k pg : Exp} {ctx : Ctx} {st : String}
    {rk : Option Exp} {gs : List Exp} {m nn : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (hk : op.kind = "linear")
    (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs)
    (hpgc : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (hsh : shareOf op ctx.assumptions = some Exp.one) (hr : ∀ a, 0 ≤ r a)
    (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hDz : ∀ c N ω, ω ∉ E N → DX c N ω = 0)
    (hL : TClaims L A r E X DX σ μ gr k (fans op).1 (fans op).2 gs) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [CQ Ω nn X DX]
      (CQ Ω m (L.out X) (L.chg X DX)) := by
  obtain ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, ⟨nmu, nG, nGq⟩, iUA, iUA2, iGA, iPA, hUA, hUA2, hGA⟩ := hL.actions
  have hP : Upper A r (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) pg :=
    upper_spectral_gain hr hL.hn hL.hmN (propagationGain_ge_one (by rw [hsh] at hpgc; exact hpgc)).1
      (propagationGain_ge_one (by rw [hsh] at hpgc; exact hpgc)).2
  have hP0 : Nonneg (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) := fun N _ => by positivity
  refine ⟨FwdHyp.prim (fwdHyp_linearInit_theta hk hf hcoh m nn hL.hm L.kf L.sd L.W0 X hL.hW2 hL.hX2 hL.horth hL.hsd
    hL.hind hL.hn hL.hs hL.hk2) rfl, ?_, CQ_nonneg m _ _ 0, CQ_nonneg m _ _ 1, CQ_nonneg m _ _ 2⟩
  refine deltaHyp_linear_of_actions hk hst hrank hug hf hpgc m nn L.kf L.W0' L.G L.ΔW X DX qmu qG
    (fun N => L.sd N ^ 2) (fun N => 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) Gq hmu hG hL.hs hL.hk2 hP hGq
    ⟨nmu, nG, fun N _ => sq_nonneg _, nGq, hP0⟩ iUA iUA2 iGA iPA Ka (by linarith)
    hUA hUA2 hGA (fun c N hN => ?_)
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
