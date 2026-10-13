/- The update structure's actions for a TRAINED layer: the optimizers' lemmas of area UpdateActions
   (`actions_of_adam`, `actions_of_muon`, ...) conclude `ActionsField` = `LinLayer.Claims.actions`, but take the
   init rows' independence from each change (`hindD`) for one purpose only: the integrability of the init part's
   action on the changes (`iPA`, a conjunct of the field). Applied to the layer with its init matrix replaced by
   zero (`zeroInit`: the independence is then trivial) they give every other conjunct (they do not mention W0), and
   `iPA` is supplied here from the operator-norm event instead (`msInt_init_of_event`). So the actions of the
   trained layer come with no independence at all. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.Node
import TensorEngine.Proofs.UpdateActions.Adam
import TensorEngine.Proofs.UpdateActions.AdamSharp
import TensorEngine.Proofs.UpdateActions.Muon

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

section Actions

variable {m nn : ℝ → ℕ}

/-- The layer with its init matrix replaced by zero (its other fields unchanged). -/
def zeroInit (L : LinLayer Ω m nn) : LinLayer Ω m nn := { L with W0 := fun _ _ _ _ => 0 }

theorem zeroInit_memLp (L : LinLayer Ω m nn) : ∀ N i j, MemLp ((zeroInit L).W0 N i j) 2 :=
  fun _ _ _ => MemLp.zero

theorem zeroInit_indep (L : LinLayer Ω m nn) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) :
    ∀ c N i, IndepFun (fun ω j => (zeroInit L).W0 N i j ω) (fun ω j => DX c N ω j) :=
  fun _ _ _ => indepFun_const_left (fun _ : Fin (nn _) => (0 : ℝ)) _

/-- The init part's action on a change that vanishes off E (where W0 has the operator-norm bound) has integrable
    mean square. -/
theorem msInt_init_of_event (L : LinLayer Ω m nn) (E : ∀ N, Set (Ω N)) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hDz : ∀ c N ω, ω ∉ E N → DX c N ω = 0) (c : Fin 3) : MsInt Ω m (linRV m nn L.kf L.W0' (DX c)) := by
  intro N
  have hint : Integrable (fun ω => Ops.meanSquare (nn N) (DX c N ω)) := msInt_of_memLp nn (DX c) (hD2 c) N
  have hK : 0 ≤ L.kf N ^ 2 * (64 * L.sd N ^ 2) * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) := by positivity
  refine (hint.const_mul (L.kf N ^ 2 * (64 * L.sd N ^ 2) * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N))).mono' ?_
    (ae_of_all _ fun ω => ?_)
  · have hrow : ∀ i, AEStronglyMeasurable
        (fun ω => ((∑ j, L.W0 N i j ω * DX c N ω j) * L.kf N) ^ 2) volume := by
      intro i
      have hs : AEStronglyMeasurable (fun ω => ∑ j, L.W0 N i j ω * DX c N ω j) volume :=
        Finset.aestronglyMeasurable_fun_sum _ fun j _ => (hW2 N i j).aestronglyMeasurable.mul
          (hD2 c N j).aestronglyMeasurable
      have h2 := hs.mul_const (L.kf N)
      exact (h2.mul h2).congr (Filter.Eventually.of_forall fun ω => by simp only [Pi.mul_apply, sq])
    have hsum : AEStronglyMeasurable (fun ω => ∑ i, ((∑ j, L.W0 N i j ω * DX c N ω j) * L.kf N) ^ 2) volume :=
      Finset.aestronglyMeasurable_fun_sum _ fun i _ => hrow i
    simp only [linRV, LinLayer.W0', Ops.meanSquare_eq, Ops.linear_apply, div_eq_mul_inv]
    exact hsum.mul_const _
  · rw [Real.norm_of_nonneg (Ops.meanSquare_nonneg _ _)]
    by_cases hω : ω ∈ E N
    · exact ms_linear_le_of_opBound (hm N) (hn N) (L.kf N) _ _ (hop N ω hω) (DX c N ω)
    · have h0 := hDz c N ω hω
      have : linRV m nn L.kf L.W0' (DX c) N ω = fun _ => 0 := by
        funext i; simp [linRV, h0]
      simp only [this, h0, ms_zero]
      exact mul_nonneg hK (Ops.meanSquare_nonneg _ _)

/-- **The trained layer's actions from an optimizer's lemma applied to the layer with a zero init matrix**: given
    the field for `zeroInit L` (which does not involve W0) and the integrability of the init part's action, the
    field for L. The shape is that of `LinLayer.Claims.actions`. -/
theorem actionsHyp_of_zeroInit (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (h : Actions.ActionsField (zeroInit L) A r X DX μ gr gs)
    (iPA : ∀ c, MsInt Ω m (linRV m nn L.kf L.W0' (DX c))) : ActionsHyp L A r X DX μ gr gs := by
  obtain ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, hn, iUA, iUA2, iGA, -, hUA, hUA2, hGA⟩ := h
  exact ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, hn, iUA, iUA2, iGA, iPA, hUA, hUA2, hGA⟩

/-- The model's aligned / sign update gain of a layer with fan-in n = cn N^fi: n^2 has the scale of `[fi]`. -/
theorem upperSum_sq_fanin {fi : Exp} (hn : ThetaSize A r nn fi) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) [fi] := by
  obtain ⟨cn, hcn, hnu⟩ := hn.upper
  refine ⟨cn ^ 2, fun N hN => ?_⟩
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
  have e : (N ^ val A r fi) ^ 2 = N ^ (2 * val A r fi) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
    norm_num [mul_comm]
  have h1 : (nn N : ℝ) ^ 2 ≤ (cn * N ^ val A r fi) ^ 2 :=
    pow_le_pow_left₀ (Nat.cast_nonneg _) (hnu N hN) 2
  rw [mul_pow, e] at h1
  exact h1

end Actions

end TensorEngine.Rules.Trained
