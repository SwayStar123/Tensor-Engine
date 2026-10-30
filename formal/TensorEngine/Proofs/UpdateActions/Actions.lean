/- The `actions` field of `LinLayer.Claims` (Proofs/RuleCheck/LinkNode.lean) from an operator-norm bound on the step
   and on the grown part, for every draw (so with no independence between the step and the layer's input or changes:
   the step may depend on them in any way). `ActionsField` is that field as a Prop; `actions_of_opBound` produces it from
   `OpBound` of ΔW and of G and the model's scales. The optimizers' lemmas (Adam / sign, Muon, SGD) supply the bounds. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.Link4Basic
import TensorEngine.Proofs.RuleCheck.LinkNodeBasic
import TensorEngine.Proofs.UpdateActions.Core

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The `actions` field of `LinLayer.Claims`: for some qmu ~ μ (the step's entry scale), qG ~ gr (the grown part's),
    Gq ~ gs (the update gain) and Ka ≥ 1, the step on the input x and on the shared change, and the grown part on
    each channel's change, act at most Ka times their model value. -/
def ActionsField {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (A : Finset String) (r : String → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) (μ gr : Exp) (gs : List Exp) :
    Prop :=
  ∃ (qmu qG Gq : ℝ → ℝ) (Ka : ℝ), Upper A r qmu μ ∧ Upper A r qG gr ∧ UpperSum A r Gq gs ∧ 1 ≤ Ka ∧
    (Nonneg qmu ∧ Nonneg qG ∧ Nonneg Gq) ∧
    MsInt Ω m (linRV m nn L.kf L.ΔW X) ∧ MsInt Ω m (linRV m nn L.kf L.ΔW (DX 0)) ∧
    (∀ c, MsInt Ω m (linRV m nn L.kf L.G (DX c))) ∧ (∀ c, MsInt Ω m (linRV m nn L.kf L.W0' (DX c))) ∧
    (∀ N : ℝ, 1 ≤ N → EQ Ω m (linRV m nn L.kf L.ΔW X) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qmu N * EQ Ω nn X N))) ∧
    (∀ N : ℝ, 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.ΔW (DX 0)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX 0) N))) ∧
    (∀ c (N : ℝ), 1 ≤ N →
      EQ Ω m (linRV m nn L.kf L.G (DX c)) N ≤ Ka * (Gq N * (L.kf N ^ 2 * qG N * EQ Ω nn (DX c) N)))

/-- `ActionsField` is exactly the `actions` field of `LinLayer.Claims`: a layer's claims with `actions` replaced by it. -/
theorem actions_field {m nn : ℝ → ℕ} {L : LinLayer Ω m nn} {X : ∀ N, Ω N → Fin (nn N) → ℝ}
    {DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ} {σ μ gr k fi pg : Exp} {gs : List Exp}
    (hL : L.Claims A r X DX σ μ gr k fi pg gs) : ActionsField L A r X DX μ gr gs := hL.actions

section Integrability

variable {m nn : ℝ → ℕ}

/-- Every output entry of the init part acting on an input independent of its rows is in L² (a finite sum of
    products of independent L² variables), so its mean square is integrable. -/
theorem msInt_linRV_init (kf : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (V : ∀ N, Ω N → Fin (nn N) → ℝ) (hW2 : ∀ N i j, MemLp (W N i j) 2)
    (hV2 : ∀ N j, MemLp (fun ω => V N ω j) 2)
    (hind : ∀ N i, IndepFun (fun ω j => W N i j ω) (fun ω j => V N ω j)) :
    MsInt Ω m (linRV m nn kf (fun N ω i j => W N i j ω) V) := by
  refine msInt_of_memLp m _ fun N i => ?_
  have hprod : ∀ j, MemLp (fun ω => W N i j ω * V N ω j) 2 := fun j =>
    memLp_two_mul_of_indep (hW2 N i j) (hV2 N j) ((hind N i).comp
      (φ := fun y : Fin (nn N) → ℝ => y j) (ψ := fun y : Fin (nn N) → ℝ => y j) (by fun_prop) (by fun_prop))
  have hs := (memLp_finset_sum Finset.univ fun j _ => hprod j).mul_const (kf N)
  have he : (fun ω => linRV m nn kf (fun N ω i j => W N i j ω) V N ω i)
      = fun ω => (∑ j, W N i j ω * V N ω j) * kf N := by
    funext ω; simp [linRV, Ops.linear_apply]
  rw [he]; exact hs

/-- A matrix-valued random variable with an operator-norm bound for every draw and measurable entries acts on an
    L² vector with integrable mean square. -/
theorem msInt_linRV_of_opBound (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N) (kf : ℝ → ℝ)
    (W : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ) (V : ∀ N, Ω N → Fin (nn N) → ℝ)
    (hV2 : ∀ N j, MemLp (fun ω => V N ω j) 2) (hWm : ∀ N i j, AEStronglyMeasurable (fun ω => W N ω i j) volume)
    (s2 : ℝ → ℝ) (hb : ∀ N ω, OpBound (W N ω) (s2 N)) : MsInt Ω m (linRV m nn kf W V) := by
  intro N
  have hint : Integrable (fun ω => Ops.meanSquare (nn N) (V N ω)) := msInt_of_memLp nn V hV2 N
  refine (hint.const_mul (kf N ^ 2 * (s2 N * ((nn N : ℝ) / m N)))).mono' ?_ (ae_of_all _ fun ω => ?_)
  · have hrow : ∀ i, AEStronglyMeasurable (fun ω => ((∑ j, W N ω i j * V N ω j) * kf N) ^ 2) volume := by
      intro i
      have hs : AEStronglyMeasurable (fun ω => ∑ j, W N ω i j * V N ω j) volume :=
        Finset.aestronglyMeasurable_fun_sum _ fun j _ => (hWm N i j).mul (hV2 N j).aestronglyMeasurable
      have h2 := hs.mul_const (kf N)
      exact (h2.mul h2).congr (Filter.Eventually.of_forall fun ω => by simp only [Pi.mul_apply, sq])
    have hsum : AEStronglyMeasurable (fun ω => ∑ i, ((∑ j, W N ω i j * V N ω j) * kf N) ^ 2) volume :=
      Finset.aestronglyMeasurable_fun_sum _ fun i _ => hrow i
    simp only [linRV, Ops.meanSquare_eq, Ops.linear_apply, div_eq_mul_inv]
    exact hsum.mul_const _
  · rw [Real.norm_of_nonneg (Ops.meanSquare_nonneg _ _)]
    exact meanSquare_linear_le (hb N ω) (hm N) (hn N) (kf N) (V N ω)

/-- E ms(k W V) ≤ k² s2 (n/m) E ms(V) when W has the operator-norm bound s2 for every draw. -/
theorem EQ_linRV_le (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N) (kf : ℝ → ℝ)
    (W : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ) (V : ∀ N, Ω N → Fin (nn N) → ℝ) (hV : MsInt Ω nn V)
    (s2 : ℝ → ℝ) (hb : ∀ N ω, OpBound (W N ω) (s2 N)) (N : ℝ) :
    EQ Ω m (linRV m nn kf W V) N ≤ kf N ^ 2 * (s2 N * ((nn N : ℝ) / m N)) * EQ Ω nn V N :=
  EQ_le_one (linRV m nn kf W V) V hV _ N fun ω => meanSquare_linear_le (hb N ω) (hm N) (hn N) (kf N) (V N ω)

end Integrability

/-- **The `actions` field from operator-norm bounds** (no independence between the step and the layer's input or
    changes: the bounds hold for every draw). Hypotheses:
    * the step ΔW has `OpBound` s2 and the grown part G has `OpBound` sG for every draw, the step no larger than the
      grown part (s2 ≤ sG: the grown part is the sum of at least one step), entries measurable, the input's and the
      changes' entries in L²;
    * the model's values: qmu ~ μ, qG ~ gr, Gq ~ gs (the update gains), Ka ≥ 1, with the worst-case action s2 n/m
      (resp. sG n/m) at most Ka Gq qmu (resp. Ka Gq qG) (`hprod`, `hprodG`);
    * the init part W0's hypotheses only for the integrability of its action on each change (L² entries, rows
      independent of the changes, as in `LinLayer.Claims`). -/
theorem actions_of_opBound {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    (s2 sG : ℝ → ℝ) (hΔ : ∀ N ω, OpBound (L.ΔW N ω) (s2 N)) (hG : ∀ N ω, OpBound (L.G N ω) (sG N))
    (hsG : ∀ N : ℝ, 1 ≤ N → s2 N ≤ sG N)
    (qmu qG Gq : ℝ → ℝ) (Ka : ℝ) (hmu : Upper A r qmu μ) (hgr : Upper A r qG gr) (hGq : UpperSum A r Gq gs)
    (hKa : 1 ≤ Ka) (nmu : Nonneg qmu) (nG : Nonneg qG) (nGq : Nonneg Gq)
    (hprod : ∀ N : ℝ, 1 ≤ N → s2 N * ((nn N : ℝ) / m N) ≤ Ka * (Gq N * qmu N))
    (hprodG : ∀ N : ℝ, 1 ≤ N → sG N * ((nn N : ℝ) / m N) ≤ Ka * (Gq N * qG N)) :
    ActionsField L A r X DX μ gr gs := by
  have iX : MsInt Ω nn X := msInt_of_memLp nn X hX2
  have iD : ∀ c, MsInt Ω nn (DX c) := fun c => msInt_of_memLp nn (DX c) (hD2 c)
  refine ⟨qmu, qG, Gq, Ka, hmu, hgr, hGq, hKa, ⟨nmu, nG, nGq⟩,
    msInt_linRV_of_opBound hm hn L.kf L.ΔW X hX2 hΔm s2 hΔ,
    msInt_linRV_of_opBound hm hn L.kf L.ΔW (DX 0) (hD2 0) hΔm s2 hΔ,
    fun c => msInt_linRV_of_opBound hm hn L.kf L.G (DX c) (hD2 c) hGm sG hG,
    fun c => msInt_linRV_init L.kf L.W0 (DX c) hW2 (hD2 c) (hindD c), ?_, ?_, ?_⟩
  · intro N hN
    refine (EQ_linRV_le hm hn L.kf L.ΔW X iX s2 hΔ N).trans ?_
    have h1 := mul_le_mul_of_nonneg_left (hprod N hN) (sq_nonneg (L.kf N))
    have h2 := mul_le_mul_of_nonneg_right h1 (EQ_nonneg nn X N hN)
    calc _ ≤ L.kf N ^ 2 * (Ka * (Gq N * qmu N)) * EQ Ω nn X N := h2
      _ = _ := by ring
  · intro N hN
    refine (EQ_linRV_le hm hn L.kf L.ΔW (DX 0) (iD 0) s2 hΔ N).trans ?_
    have h1 := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_right (hsG N hN)
      (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))).trans (hprodG N hN)) (sq_nonneg (L.kf N))
    have h2 := mul_le_mul_of_nonneg_right h1 (EQ_nonneg nn (DX 0) N hN)
    calc _ ≤ L.kf N ^ 2 * (Ka * (Gq N * qG N)) * EQ Ω nn (DX 0) N := h2
      _ = _ := by ring
  · intro c N hN
    refine (EQ_linRV_le hm hn L.kf L.G (DX c) (iD c) sG hG N).trans ?_
    have h1 := mul_le_mul_of_nonneg_left (hprodG N hN) (sq_nonneg (L.kf N))
    have h2 := mul_le_mul_of_nonneg_right h1 (EQ_nonneg nn (DX c) N hN)
    calc _ ≤ L.kf N ^ 2 * (Ka * (Gq N * qG N)) * EQ Ω nn (DX c) N := h2
      _ = _ := by ring

end TensorEngine.Rules.Actions
