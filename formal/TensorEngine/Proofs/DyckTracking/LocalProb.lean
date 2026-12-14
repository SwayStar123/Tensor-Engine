/- The local sampling event of one step as an explicit bound on the seed law of a sample, conditionally on the
   earlier seeds satisfying the moment, scale and leverage conditions. -/
import TensorEngine.Proofs.DyckTracking.CubeSup
import TensorEngine.Proofs.DyckTracking.Telescope
import TensorEngine.Proofs.DyckTracking.LocalEvent

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward Matrix

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
  {p q : ℕ} {A : ℝ} {w : Mask p → ℕ → ℝ} {F : Row (k+1) → Jet p}

/-- The local floor event of a step, with the seeds before it conditioned to satisfy the hypotheses of the floor. -/
theorem local_bad_prob (h : Admissible U K) (hk : k < K) (ht : Link U k t) (i : Region U K R)
    (hF : POsc A q w F) (hr : ∀ a y, inside y → Reads U (U.skeleton.outputClass k) fun u => F u a y)
    {s m d : ℕ} (hm : 0 < m) {η V a S E : ℝ} (hη : 0 < η) (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t u| ≤ V * (1 + ‖u‖)^d) (G : Set (StageSeed i k))
    (hG : ∀ e ∈ G, (∀ j, proj (⟨i, e⟩ : Sample U K R k) t j j ≤ 1/2) ∧ |slopeHat (⟨i, e⟩ : Sample U K R k) t| ≤ a ∧
      (∀ j, 0 ≤ rowScale (⟨i, e⟩ : Sample U K R k) t j ∧ rowScale (⟨i, e⟩ : Sample U K R k) t j ≤ S) ∧
      emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k) (energy U (U.skeleton.outputClass k) ((4*s+4)*d*q)) ≤ E) :
    seedLaw i (k+1) {e | η * √((m : ℝ) / width i (U.skeleton.outputClass k)) ≤
        ⨆ y : {y : Param p // inside y}, |emp (⟨i, e⟩ : Sample U K R (k+1)) (U.skeleton.outputClass k)
          (fun u => F u (base p) y) - predict (⟨i, initCol e⟩ : Sample U K R k) t (fun u => F u (base p) y)|} ≤
      seedLaw i k Gᶜ + ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) +
        tailCost p * (rawMoment A a V S q (4*s+4) * E) / η^2) / m^s) := by
  have hlast : Measurable (lastCol (n := Width i.val) (k := k)) :=
    measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp (measurable_pi_apply j)
  have hJ := (measurableSet_local_bad_joint h hk ht i hF hr
    (η * √((m : ℝ) / width i (U.skeleton.outputClass k)))).preimage ((measurable_initCol _ _).prodMk hlast)
  have e1 (e : StageSeed i (k+1)) : push (⟨i, initCol e⟩ : Sample U K R k) (lastCol e) = ⟨i, e⟩ :=
    push_prev (⟨i, e⟩ : Sample U K R (k+1))
  refine seedLaw_cond i ?_ G fun e he => ?_
  · simpa only [Set.preimage_ofPred_eq, e1] using hJ
  · have H := local_floor_energy ht h hk (x := (⟨i, e⟩ : Sample U K R k)) hF hr (hG e he).1 hm hη hd hV hv
      (hG e he).2.1 (hG e he).2.2.1 (hG e he).2.2.2
    convert H using 2
    ext z
    simp only [Set.mem_ofPred_eq, initCol_snocCol]
    rfl

end TensorEngine.DyckTracking
