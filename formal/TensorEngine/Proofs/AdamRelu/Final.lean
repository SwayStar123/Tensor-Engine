/- The infinite-width limit of T executed μP Adam steps of the relu MLP: assembly.

   For the relu configuration `rcfg dl η β₁ β₂ ε` (act = relu, act' = 1[· > 0] = step(var 0), ℓ' = dl), the
   constructed pair of limit outer functions (`Fstar`, `Gstar`) is Lipschitz and consistent (`relu_pair`); the ideal
   program's limit pivots are all nonzero (`relu_nondegenerate`, ℓ' never 0, η ≠ 0, 0 ≤ β₁ < 1), so the limit
   pre-activations h2*_t have no atom at 0 (`relu_null_h2`); h1*_s have none either when β₁ = 0
   (`relu_null_h1_beta0`), and for β₁ > 0 this is a hypothesis of `relu_adam_limit` here (discharged for every
   0 ≤ β₁ < 1 in `Momentum.lean`, `relu_adam_limit_momentum`); then the executed outputs and trained averages converge
   (`relu_adam_limit`, `relu_adam_limit_beta0`: the act-generic limit `AdamMlp.adam_pw_out_limit` with
   e = step(var 0), whose no-atom hypothesis `AdamMlp.KinkFree` is exactly these null sets, `noKink_step_var`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.NullRelu
import TensorEngine.Proofs.AdamRelu.PivRelu
import TensorEngine.Proofs.Programs.Adam.Limit

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX.NonSmooth InProb
open Limits (PseudoLipschitz)

section Assembly

variable {dl : ℝ → ℝ} {η β₁ β₂ ε : ℝ}

lemma relu_H0 (hdl : GenX.Lip dl) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (T : ℕ) :
    Hyp0 (rcfg dl η β₁ β₂ ε) (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) :=
  have hc := regR_rcfg (η := η) (β₁ := β₁) hdl hβ₂ hβ₂' hε
  have hO := outerPL_star (e := .step (.var 0)) hc.regA trivial hc.hde T
  ⟨hc, hO.1, hO.2⟩

/-- **A consistent pair of Lipschitz limit outer functions exists** (relu). -/
theorem relu_pair (hdl : GenX.Lip dl) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (T : ℕ) :
    OuterPL (Fstar (rcfg dl η β₁ β₂ ε) T) ∧ OuterPL (Gstar (rcfg dl η β₁ β₂ ε) T) ∧
      Consistent (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) :=
  ⟨(relu_H0 hdl hβ₂ hβ₂' hε T).hF, (relu_H0 hdl hβ₂ hβ₂' hε T).hG, consistent_star _ T⟩

/-- The conclusion: the executed output after t ≤ T steps, and every degree-1 pseudo-Lipschitz average of the
    network's trained quantities, converge in probability to their limits over the limit rows. -/
def ReluConcl (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) (T : ℕ) : Prop :=
    (∀ t ≤ T, ToConst (M := K T + 1) (fun n Ws => GenX.netOut (rcfg dl η β₁ β₂ ε).act
      (run (rcfg dl η β₁ β₂ ε) (init (rcfg dl η β₁ β₂ ε) T Ws) t).W
      (run (rcfg dl η β₁ β₂ ε) (init (rcfg dl η β₁ β₂ ε) T Ws) t).U
      (run (rcfg dl η β₁ β₂ ε) (init (rcfg dl η β₁ β₂ ε) T Ws) t).v x0)
    (∫ ξ, vv (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) t
      * (rcfg dl η β₁ β₂ ε).act (h2 (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T
        (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T
        (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) t) ∂(stdPi (K T)))) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    PseudoLipschitz f L 1 →
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ (rcfg dl η β₁ β₂ ε) T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ (rcfg dl η β₁ β₂ ε) (sel d).1 (sel d).2
        (uStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) ξ)
        (zStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) ξ))
        ∂(stdPi (K T)))) 

variable (hdl : GenX.Lip dl) (hne : ∀ f, dl f ≠ 0) (hη : η ≠ 0) (hβ0 : 0 ≤ β₁) (hβ1 : β₁ < 1)
  (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (T : ℕ)

include hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε

/-- **Every limit pivot of the relu Adam program is nonzero** (`NonDegenerateG`). -/
theorem relu_nondegenerate :
    GenX.NonDegenerateG (aMat T) aTr (fun _ => 1)
      (idealPhi (rcfg dl η β₁ β₂ ε) (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T))
      (idealPsi (rcfg dl η β₁ β₂ ε) (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T)) (K T) :=
  relu_nonDegenerate (relu_H0 hdl hβ₂ hβ₂' hε T) (c := rcfg dl η β₁ β₂ ε) hη hβ0 hβ1 hne

/-- **No atom at 0 for the limit pre-activation h2*_t** (t ≤ T). -/
theorem relu_null_h2 {t : ℕ} (ht : t ≤ T) :
    stdPi (K T) {ξ | h2 (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) t = 0} = 0 := by
  have H0 := relu_H0 (η := η) (β₁ := β₁) hdl hβ₂ hβ₂' hε T
  refine null_h2 H0 ht ?_
  rcases ht.lt_or_eq with h | rfl
  · exact (relu_piv_all H0 hη hβ0 hβ1 hne t h).1
  · exact relu_piv_last H0 hη hβ0 hβ1 hne

/-- **No atom at 0 for the limit pre-activation h1*_s without momentum** (β₁ = 0). -/
theorem relu_null_h1_beta0 (hβ : β₁ = 0) {s : ℕ} (hs : s ≤ T) :
    stdPi (K T) {ξ | h1 (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T (Fstar (rcfg dl η β₁ β₂ ε) T)
        (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) s = 0} = 0 := by
  have H0 := relu_H0 (η := η) (β₁ := β₁) hdl hβ₂ hβ₂' hε T
  exact null_h1_beta0 H0 hβ hη (fun t ht => (relu_piv_all H0 hη hβ0 hβ1 hne t ht).2) s hs

/-- **The infinite-width limit of T executed μP Adam steps of the relu MLP**, under the no-atom hypothesis on
    the limit h1* (a theorem for β₁ = 0, `relu_adam_limit_beta0`). -/
theorem relu_adam_limit
    (hN1 : ∀ r < T, stdPi (K T) {ξ | h1 (rcfg dl η β₁ β₂ ε) (uStar (rcfg dl η β₁ β₂ ε) T
        (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) (zStar (rcfg dl η β₁ β₂ ε) T
        (Fstar (rcfg dl η β₁ β₂ ε) T) (Gstar (rcfg dl η β₁ β₂ ε) T) ξ) r = 0} = 0) :
    ReluConcl dl η β₁ β₂ ε T := by
  have hc := regR_rcfg (η := η) (β₁ := β₁) hdl hβ₂ hβ₂' hε
  have hk : KinkFree (rcfg dl η β₁ β₂ ε) T (.step (.var 0)) (Fstar (rcfg dl η β₁ β₂ ε) T)
      (Gstar (rcfg dl η β₁ β₂ ε) T) :=
    ⟨fun r hr => noKink_step_var.2 (hN1 r hr),
      fun t ht => noKink_step_var.2 (relu_null_h2 hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T ht)⟩
  exact ⟨fun t ht => adam_pw_out_limit (e := .step (.var 0)) hc.regA hc.dactB trivial hc.hde hk ht,
    fun sel hsel f L hf => adam_pw_net_avg_limit (e := .step (.var 0)) hc.regA hc.dactB trivial hc.hde hk sel hsel hf⟩

/-- **The same without momentum** (β₁ = 0): no hypothesis on the limit h1*. -/
theorem relu_adam_limit_beta0 (hβ : β₁ = 0) : ReluConcl dl η β₁ β₂ ε T :=
  relu_adam_limit hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T fun _ hr =>
    relu_null_h1_beta0 hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε T hβ hr.le

end Assembly

end TensorEngine.Programs.AdamRelu
