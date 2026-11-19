/- The part of `Proofs/TrainedRules/Split.lean` with the results that evaluate the rule model, from proven claims. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.Link7Rule
import TensorEngine.Proofs.RuleCheck.SweepHyp
import TensorEngine.Proofs.TrainedRules.Gain
import TensorEngine.Proofs.TrainedRules.LinearNode
import TensorEngine.Proofs.TrainedRules.Node
import TensorEngine.Proofs.TrainedRules.Split

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **A linear layer's node hypotheses when its input changes split into a part built through W0^T and an independent
    part** (claims.PROPAGATION_SPLIT, share s of the built part): as `nodeHyp_linear_trained`, with the operator-norm
    bound applied only to the built part `B` and the independence of the rest `Ee` from W0 used for the rest. The change
    of each channel is the truncation to E of B + Ee (`hdec`); the built part is at most a share qs (scale s <= 0) of the
    change (`hshare`) and the rest at most a constant times it (`hrest`). The model's gain is the engine's
    `propagationGain` at the share s. With s = 0, B = dx and Ee = 0 this is `nodeHyp_linear_trained`.
    The `∀ d` share hypothesis covers unlisted and `derivedAt`-pinned uses, not a size read at its given
    change (`shareOf`). -/
theorem nodeHyp_linear_split {op : OpInfo} {i : Nat} {σ μ gr k pg s : Exp} {ctx : Ctx} {st : String}
    {rk : Option RankSetting} {gs : List Exp} {m nn : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (hk : op.kind = "linear")
    (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs)
    (hpgc : ∀ d, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (hsh : ∀ d, shareOf op ctx.assumptions d = some s) (hs0 : ∀ x, get s x ≤ 0) (hr : ∀ a, 0 ≤ r a)
    (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (B Ee : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hEm : ∀ N, MeasurableSet (E N))
    (hdec : ∀ c N ω j, DX c N ω j = (E N).indicator (fun ω => B c N ω j + Ee c N ω j) ω)
    (hB2 : ∀ c N j, MemLp (fun ω => B c N ω j) 2) (hE2 : ∀ c N j, MemLp (fun ω => Ee c N ω j) 2)
    (hEind : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => Ee c N ω j))
    (hshare : ∀ c, ∃ qs, Upper A r qs s ∧ Nonneg qs ∧ ∀ N : ℝ, 1 ≤ N →
      EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B c N ω j) ω) N ≤ qs N * EQ Ω nn (DX c) N)
    (hrest : ∀ c, ∃ Ke : ℝ, 0 ≤ Ke ∧ ∀ N : ℝ, 1 ≤ N → EQ Ω nn (Ee c) N ≤ Ke * EQ Ω nn (DX c) N)
    (hL : TClaims L A r E X DX σ μ gr k (fans op).1 (fans op).2 gs)
    (hplain : Plain op) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [CQ Ω nn X DX]
      (CQ Ω m (L.out X) (L.chg X DX)) := by
  obtain ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, ⟨nmu, nG, nGq⟩, iUA, iUA2, iGA, iPA, hUA, hUA2, hGA⟩ := hL.actions
  have hpgs := hpgc Exp.one
  rw [hsh] at hpgs
  obtain ⟨hg1, hg2, -⟩ := propagationGain_ge hpgs
  have hg2' := hg2 s rfl
  -- one share function and one constant for every channel: take the largest of the four channels' (they are four
  -- numbers each); `Upper` and `Nonneg` are closed under the sum
  choose qs hqsU hqsN hqsB using hshare
  choose Ke hKe0 hKeB using hrest
  set qS : ℝ → ℝ := fun N => qs 0 N + qs 1 N + qs 2 N + qs 3 N with hqS
  have hqS_N : Nonneg qS := fun N hN =>
    add_nonneg (add_nonneg (add_nonneg (hqsN 0 N hN) (hqsN 1 N hN)) (hqsN 2 N hN)) (hqsN 3 N hN)
  have hqS_U : Upper A r qS s := by
    obtain ⟨C0, h0⟩ := hqsU 0
    obtain ⟨C1, h1⟩ := hqsU 1
    obtain ⟨C2, h2⟩ := hqsU 2
    obtain ⟨C3, h3⟩ := hqsU 3
    exact ⟨C0 + C1 + C2 + C3, fun N hN => by
      have := add_le_add (add_le_add (add_le_add (h0 N hN) (h1 N hN)) (h2 N hN)) (h3 N hN)
      simp only [hqS]; linarith⟩
  set KE : ℝ := Ke 0 + Ke 1 + Ke 2 + Ke 3 with hKE
  have hKE0 : 0 ≤ KE := add_nonneg (add_nonneg (add_nonneg (hKe0 0) (hKe0 1)) (hKe0 2)) (hKe0 3)
  have hP : Upper A r (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) pg :=
    upper_split_gain hr hL.hn hL.hmN hqS_U hqS_N hs0 KE hKE0 hg1 hg2'
  have hP0 : Nonneg (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) := by
    intro N hN
    have := hqS_N N hN
    have : (0 : ℝ) ≤ (nn N : ℝ) := Nat.cast_nonneg _
    have : (0 : ℝ) ≤ (nn N : ℝ) ^ 2 / m N := by positivity
    positivity
  refine ⟨FwdHyp.prim (fwdHyp_linearInit_theta hk hf hcoh m nn hL.hm L.kf L.sd L.W0 X hL.hW2 hL.hX2 hL.horth hL.hsd hL.hind
    hL.hn hL.hs hL.hk2) rfl, ?_, CQ_nonneg m _ _ 0, CQ_nonneg m _ _ 1, CQ_nonneg m _ _ 2, CQ_nonneg m _ _ 3⟩
  refine deltaHyp_linear_of_actions hk hst hrank hug hf hpgc m nn L.kf L.W0' L.G L.ΔW X DX qmu qG
    (fun N => L.sd N ^ 2)
    (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) Gq hmu hG hL.hs hL.hk2 hP hGq
    ⟨nmu, nG, fun N _ => sq_nonneg _, nGq, hP0⟩ iUA iUA2 iGA iPA Ka (by linarith) hUA hUA2 hGA (fun c N hN => ?_) hplain
  -- the init part's action on channel c's change
  have hDX : DX c = fun N ω j => (E N).indicator (fun ω => B c N ω j + Ee c N ω j) ω :=
    funext fun N => funext fun ω => funext fun j => hdec c N ω j
  have hsplit := EQ_linRV_split_le L.kf L.sd L.W0 (B c) (Ee c) E N (by exact_mod_cast hL.hm N)
    (by exact_mod_cast hL.hnn N) (hEm N) (hop N) (hL.hW2 N) (hB2 c N) (hE2 c N) (hL.horth N) (hL.hsd N) (hEind c N)
  rw [← hDX] at hsplit
  have hqB : EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B c N ω j) ω) N ≤ qS N * EQ Ω nn (DX c) N := by
    refine (hqsB c N hN).trans ?_
    have hD0 := EQ_nonneg nn (DX c) N hN
    have : qs c N ≤ qS N := by
      simp only [hqS]
      fin_cases c <;> simp <;> linarith [hqsN 0 N hN, hqsN 1 N hN, hqsN 2 N hN, hqsN 3 N hN]
    exact mul_le_mul_of_nonneg_right this hD0
  have hqE : EQ Ω nn (Ee c) N ≤ KE * EQ Ω nn (DX c) N := by
    refine (hKeB c N hN).trans ?_
    have hD0 := EQ_nonneg nn (DX c) N hN
    have : Ke c ≤ KE := by
      simp only [hKE]
      fin_cases c <;> simp <;> linarith [hKe0 0, hKe0 1, hKe0 2, hKe0 3]
    exact mul_le_mul_of_nonneg_right this hD0
  have hk2 : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 := by positivity
  have hG0 : 0 ≤ (nn N : ℝ) + (nn N : ℝ) ^ 2 / m N := by
    have : (0 : ℝ) ≤ (nn N : ℝ) := Nat.cast_nonneg _
    positivity
  have hD0 := EQ_nonneg nn (DX c) N hN
  have hnn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  calc EQ Ω m (linRV m nn L.kf L.W0' (DX c)) N
      ≤ 2 * (L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N))
            * EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B c N ω j) ω) N)
        + 2 * (L.kf N ^ 2 * L.sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn (Ee c) N)) := hsplit
    _ ≤ 2 * (L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) * (qS N * EQ Ω nn (DX c) N))
        + 2 * (L.kf N ^ 2 * L.sd N ^ 2 * ((nn N : ℝ) * (KE * EQ Ω nn (DX c) N))) := by
        have a1 := mul_le_mul_of_nonneg_left hqB (by positivity : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)))
        have a2 := mul_le_mul_of_nonneg_left hqE (by positivity : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (nn N : ℝ))
        nlinarith
    _ = 1 * (L.kf N ^ 2 * (fun N => L.sd N ^ 2) N *
          (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) N * EQ Ω nn (DX c) N) := by
        simp only []
        ring
    _ ≤ Ka * (L.kf N ^ 2 * (fun N => L.sd N ^ 2) N *
          (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) N * EQ Ω nn (DX c) N) := by
        have h0 : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)
            + 2 * KE * (nn N : ℝ)) * EQ Ω nn (DX c) N := by
          have := hqS_N N hN
          positivity
        simp only []
        nlinarith [mul_le_mul_of_nonneg_right hKa h0]

end TensorEngine.Rules.Trained
