-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.ExternalDefs
import TensorEngine.Proofs.Programs.Degenerate.Cvp

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

/-- Rank failure up to k on the resampled Gaussian space. -/
def resampledRank (θ : Fin l → ℝ) (k n : ℕ) : Set (Fin n → Fin k → ℝ) :=
  {E | ∃ a : Fin k, usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
    thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E a a 0 ≠ 0}

/-- Final readout from the resampled rows, including the terminal moment. -/
def resampledAverage (f : e.Test) (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin e.K → ℝ) : ℝ :=
  let p := e.atParam θ
  let rows := resGen e.mat e.tr (xM e.σ p.φ p.ψ) e.K E
  (∑ i, f ((fun b => momF p.ψ rows b), θ) (rows i)) / n

/-- One deviation-minus-rank event in row space, shared by both preimages. -/
def rowEvent (f : e.Test) (θ : Fin l → ℝ) (n : ℕ) (ε : ℝ) :
    Set (Fin n → Fin e.K → ℝ) :=
  {G | ε ≤ |(∑ i, f ((fun b => momF (e.atParam θ).ψ G b), θ) (G i)) / n - e.expect f|} \
  {G | ∃ a < e.K, usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
    cholRec (cls e.mat e.tr) (empGram (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) G) a a ≠ 0}

/-- The two representations of the single Borel row event as preimages. -/
lemma off_rank_preimages (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f)
    (θ : Fin l → ℝ) (n : ℕ) (ε : ℝ) :
    MeasurableSet (rowEvent e f θ n ε) ∧
    (e.atParam θ).rows e.K n ⁻¹' rowEvent e f θ n ε =
      ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n) ∧
    resGen e.mat e.tr (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) e.K ⁻¹' rowEvent e f θ n ε =
      ({E | ε ≤ |resampledAverage e f θ n E - e.expect f|} \ resampledRank e θ e.K n) := by
  let p := e.atParam θ
  have hslice {d : ℕ} {g : (Fin d → ℝ) × (Fin l → ℝ) → (Fin d → ℝ) → ℝ}
      (hg : Measurable (Function.uncurry g)) :
      Measurable (fun x : (Fin d → ℝ) × (Fin d → ℝ) => g (x.1, θ) x.2) :=
    hg.comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have hψ (a : ℕ) : Measurable (fun x : (Fin a → ℝ) × (Fin a → ℝ) => p.ψ a x.1 x.2) :=
    hslice (he.measPsi a)
  have hX : Meas (xM e.σ p.φ p.ψ) := meas_xM_of_meas e.σ (fun a => hslice (he.measPhi a)) hψ
  refine ⟨?_, ?_, ?_⟩
  · unfold rowEvent
    refine MeasurableSet.diff (measurableSet_le measurable_const ?_) ?_
    · apply Measurable.abs
      refine Measurable.sub_const ((Finset.measurable_sum _ fun i _ => ?_).div_const _) _
      have hm : Measurable fun G : Fin n → Fin e.K → ℝ => fun b : Fin (e.K + 1) => momF p.ψ G b :=
        measurable_pi_iff.2 fun b => measurable_momF_of_meas hψ b
      exact hf.measurable.comp
        ((hm.prodMk (measurable_const (a := θ))).prodMk (measurable_pi_apply i))
    · have hset : {G : Fin n → Fin e.K → ℝ | ∃ a < e.K, usedLater e.mat e.K a ∧
          e.limit.pivotStar a = 0 ∧ cholRec (cls e.mat e.tr) (empGram (xM e.σ p.φ p.ψ) G) a a ≠ 0}
          = ⋃ a : Fin e.K, {G | usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
            cholRec (cls e.mat e.tr) (empGram (xM e.σ p.φ p.ψ) G) a a ≠ 0} := by
        ext G
        simp only [Set.mem_ofPred_eq, Set.mem_iUnion]
        exact ⟨fun ⟨a, ha, h⟩ => ⟨⟨a, ha⟩, h⟩, fun ⟨a, h⟩ => ⟨a, a.isLt, h⟩⟩
      rw [hset]
      refine MeasurableSet.iUnion fun a => ?_
      by_cases ha : usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0
      · have hm := measurable_cholRec (cls e.mat e.tr)
          (Γ := fun G : Fin n → Fin e.K → ℝ => empGram (xM e.σ p.φ p.ψ) G)
          (fun b c => measurable_empGram_of _ hX measurable_id b c) a a
        have hne : MeasurableSet {G : Fin n → Fin e.K → ℝ |
            cholRec (cls e.mat e.tr) (empGram (xM e.σ p.φ p.ψ) G) a a ≠ 0} :=
          (measurableSet_singleton (0 : ℝ)).compl.preimage hm
        simpa [ha.1, ha.2] using hne
      · convert MeasurableSet.empty using 1
        ext G
        exact ⟨fun h => (ha ⟨h.1, h.2.1⟩).elim, fun h => h.elim⟩
  · ext W
    have hp (a : ℕ) (ha : a < e.K) :=
      empPivot_stage e.mat e.tr e.σ p.φ p.ψ ha.le W
    simp only [Set.mem_preimage, rowEvent, Set.mem_sdiff, ExtSpec.badRank, Set.mem_ofPred_eq]
    apply and_congr_right
    intro _
    apply not_congr
    exact ⟨fun ⟨a, ha, hl, hz, hn⟩ => ⟨a, ha, hl, hz, fun heq => hn ((hp a ha).trans heq)⟩,
      fun ⟨a, ha, hl, hz, hn⟩ => ⟨a, ha, hl, hz, fun heq => hn ((hp a ha).symm.trans heq)⟩⟩
  · ext E
    have h := rowInv_all e.mat e.tr e.σ p.φ p.ψ e.K le_rfl E
    have hp (a : Fin e.K) :
        cholRec (cls e.mat e.tr) (empGram (xM e.σ p.φ p.ψ)
          (resGen e.mat e.tr (xM e.σ p.φ p.ψ) e.K E)) a a =
          thetaHatG e.mat e.tr e.σ p.φ p.ψ e.K e.K E a a 0 := by
      rw [h.1, ← h.2.2.2.1 a a.isLt, pg, dite_eq_left a.isLt, dite_eq_left a.isLt]
    simp only [Set.mem_preimage, rowEvent, resampledAverage, resampledRank, Set.mem_sdiff, Set.mem_ofPred_eq]
    apply and_congr_right
    intro _
    apply not_congr
    exact ⟨fun ⟨a, ha, hL, hz, hn⟩ => ⟨⟨a, ha⟩, hL, hz, fun heq => hn ((hp ⟨a, ha⟩).trans heq)⟩,
      fun ⟨a, hL, hz, hn⟩ => ⟨a, a.isLt, hL, hz, fun heq => hn ((hp a).symm.trans heq)⟩⟩

/-- Transport one Borel difference set, rather than estimating the two marginals separately. -/
lemma single_preimage_transport (he : ExtLocal e) (f : e.Test) (hf : e.LocalTest f)
    (θ : Fin l → ℝ) (n : ℕ) (ε : ℝ) :
    matsLaw M n ({W | ε ≤ |e.average f θ n W - e.expect f|} \ e.badRank θ e.K n) =
    Limits.weightLaw n e.K
      ({E | ε ≤ |resampledAverage e f θ n E - e.expect f|} \ resampledRank e θ e.K n) := by
  let p := e.atParam θ
  have hX : Meas (xM e.σ p.φ p.ψ) := meas_xM_of_meas e.σ
    (fun a => (he.measPhi a).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd))
    (fun b => (he.measPsi b).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd))
  obtain ⟨hm, hW, hE⟩ := off_rank_preimages e he f hf θ n ε
  rw [← hW, ← hE]
  change matsLaw M n (gvarsT e.mat e.tr (xM e.σ p.φ p.ψ) n e.K ⁻¹' rowEvent e f θ n ε) =
    Limits.weightLaw n e.K (resGen e.mat e.tr (xM e.σ p.φ p.ψ) e.K ⁻¹' rowEvent e f θ n ε)
  calc
    _ = ((matsLaw M n).map (gvarsT e.mat e.tr (xM e.σ p.φ p.ψ) n e.K)) (rowEvent e f θ n ε) :=
      (Measure.map_apply (measurable_gvarsTM e.mat e.tr e.σ hX e.K) hm).symm
    _ = ((Limits.weightLaw n e.K).map (resGen e.mat e.tr (xM e.σ p.φ p.ψ) e.K)) (rowEvent e f θ n ε) :=
      congrArg (fun μ : Measure _ => μ (rowEvent e f θ n ε)) (resampleGen_law e.mat e.tr _ hX e.K)
    _ = _ := Measure.map_apply (measurable_resGen e.mat e.tr _ hX e.K) hm

/-- Growth uniform locally in θ and polynomial in the entire (moment,row) vector. -/
def GlobalNear (δ : ℝ) : Prop :=
  (∀ a < e.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖θ - e.center‖ ≤ δ →
    |e.φ a (m, θ) u| ≤ C * (1 + ‖(m, u)‖)^q) ∧
  ∀ b ≤ e.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖θ - e.center‖ ≤ δ →
    |e.ψ b (m, θ) u| ≤ C * (1 + ‖(m, u)‖)^q

end TensorEngine.Programs.GenX.ParamControlled
