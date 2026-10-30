/- Degree p test functions for the executed Adam network (round 4).

   `adam_net_avg_limit`: under `Reg c` every degree-1 average of the executed network's trained quantities (h1_t,
   act(h1_t), h2_t, v_t, δh2_t; e.g. ms(h1_t − h1_0) and ms(h2_t − h2_0), growth ‖u‖²) converges to its expectation
   under the limit rows. Here: every degree-p average
   converges if and only if the (p+1)-th powers of the selected executed quantities are empirically uniformly
   integrable (`adam_net_avg_degree`); the limit row map's coordinates are pseudo-Lipschitz (`limit_row_pl`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Adam.Limit
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter Topology Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)

section Limit

variable {c : AdamMlp.Cfg} (hc : AdamMlp.Reg c) (T : ℕ) {Fs Gs : AdamMlp.OuterFns} (hF : AdamMlp.OuterPL Fs)
  (hG : AdamMlp.OuterPL Gs)

include hc

/-- The trained quantities are pseudo-Lipschitz through the events. -/
lemma genPL_trainQ (k : Fin 5) (t : ℕ) : GenX.GenPL (AdamMlp.trainQ c k t) := by
  fin_cases k
  · exact fun _ _ _ hU hZ => AdamMlp.plx_h1 hc hU (E := 3 * t) (fun e _ => hZ e) t le_rfl
  · exact fun _ _ _ hU hZ => AdamMlp.plx_x1 hc hU (E := 3 * t) (fun e _ => hZ e) le_rfl
  · exact fun _ _ _ hU hZ => AdamMlp.plx_h2 hc hU (E := 3 * t + 1) (fun e _ => hZ e) (by omega)
  · exact fun _ _ _ hU hZ => AdamMlp.plx_vv hc hU (E := 3 * t) (fun e _ => hZ e) le_rfl
  · exact fun _ _ _ hU hZ => AdamMlp.plx_dd hc hU (E := 3 * t + 2) (fun e _ => hZ e) (by omega)

include hF hG in
/-- A row functional that is pseudo-Lipschitz through the events is a pseudo-Lipschitz function of the Gaussian row
    ξ at the limit rows (`uStar`, `zStar`). -/
lemma limit_row_pl (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : GenX.GenPL q) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => q (AdamMlp.uStar c T Fs Gs ξ) (AdamMlp.zStar c T Fs Gs ξ)) L p :=
  (hq _ _ _ (AdamMlp.plx_uStar hc T hF hG) (AdamMlp.plx_zStar hc T hF hG)).pl

end Limit

section Net

variable {c : AdamMlp.Cfg} {T : ℕ} (hc : AdamMlp.Reg c)

include hc

/-- **Degree p from a weak integrability bound.** Under `Reg c`, if the (p+1)-th powers of the selected trained
    quantities of the executed network are weakly empirically uniformly integrable (e.g. a bounded 2(p+1)-th
    empirical moment), every degree-p average converges to its expectation under the limit rows. -/
theorem adam_net_avg_of_weakTailUI {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) (p : ℕ)
    (hUI : WeakTailUI (p + 1) (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)) :
    ConvDeg p (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => AdamMlp.trainQ c (sel d).1 (sel d).2
        (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
        (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)) := by
  have hF := (AdamMlp.outerPL_star T hc).1
  have hG := (AdamMlp.outerPL_star T hc).2
  have hZ : ∀ d, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => AdamMlp.trainQ c (sel d).1 (sel d).2
      (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
      (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)) L p := fun d =>
    limit_row_pl hc T hF hG _ (AdamMlp.genPL_trainQ hc _ _)
  exact convDeg_of_weakTailUI hZ (fun f L hf ε hε => AdamMlp.adam_net_avg_limit hc sel hsel hf ε hε) p hUI

/-- **The executed Adam network, degree p.** Under `Reg c`, for
    the selected trained quantities of the executed network after t ≤ T steps: every degree-p average converges to
    its expectation under the limit rows if and only if the (p+1)-th powers of the selected quantities are
    empirically uniformly integrable in probability. -/
theorem adam_net_avg_degree {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) (p : ℕ) :
    ConvDeg p (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)
        (fun ξ d => AdamMlp.trainQ c (sel d).1 (sel d).2
          (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
          (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ))
      ↔ TailUI (p + 1) (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i) := by
  have hO := AdamMlp.outerPL_star hc.regA (GenX.NonSmooth.lipWF_fnE hc.dact).wf (fun _ => rfl) T
  have hZ : ∀ d, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => AdamMlp.trainQ c (sel d).1 (sel d).2
      (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
      (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)) L p := fun d =>
    limit_row_pl hc T hO.1 hO.2 _ (genPL_trainQ hc _ _)
  exact ⟨fun h => tailUI_of_convDeg hZ p h,
    fun h => adam_net_avg_of_weakTailUI hc sel hsel p (weakTailUI_of_tailUI h)⟩

end Net

end TensorEngine.Programs.StableDeg
