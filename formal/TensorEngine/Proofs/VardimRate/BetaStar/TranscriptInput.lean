-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.VardimRate.Resampling
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- Unpad the output half of a rectangular program transcript into natural-coordinate history. -/
def transcriptHistory {k : ℕ} (o : Fin k → Vec (Coord n) × Vec (Coord n)) (t : Fin k) (i : ℕ) : ℝ :=
  if hi : i < n (P.spec.outputClass t) then (o t).1.ofLp ⟨_,⟨i,hi⟩⟩ else 0

/-- Inputs, including the empirical feedback scalars, are computed from observed outputs alone. -/
def transcriptInput {k : ℕ} (o : Fin k → Vec (Coord n) × Vec (Coord n)) : Vec (Coord n) :=
  embed n (P.spec.inputClass k) fun i => input P.spec n (P.transcriptHistory n o) i

theorem transcriptHistory_observations (W : WIdx P.spec n → ℝ) (ξ : ℕ → Vec (Coord n)) (k : ℕ) :
    P.transcriptHistory n (P.observations n W ξ k) = execute P.spec n W k := by
  funext t i
  rw [transcriptHistory, execute_at]
  by_cases hi : i < n (P.spec.outputClass t)
  · simp only [dif_pos hi, observations, P.output_execute, embed,WithLp.ofLp_toLp,dif_pos rfl]
    rw [execute,Fin.snoc_last]
    rfl
  · rw [dif_neg hi]
    unfold next
    cases h : P.spec.tr t
    · have hz : ¬i < n (P.spec.target (P.spec.mat t)) := by simpa [Spec.outputClass,h] using hi
      simp [h,Programs.eg,hz]
    · have hz : ¬i < n (P.spec.source (P.spec.mat t)) := by simpa [Spec.outputClass,h] using hi
      simp [h,Programs.eg,hz]

theorem transcriptInput_observations (W : WIdx P.spec n → ℝ) (ξ : ℕ → Vec (Coord n)) (k : ℕ) :
    P.transcriptInput n (P.observations n W ξ k) = P.inputs n W k := by
  rw [transcriptInput,P.transcriptHistory_observations]
  rfl

theorem transcriptInput_measurable (p q : ℕ) (hp : P.Valid p q) {k : ℕ} (hk : k < P.T) :
    Measurable (P.transcriptInput n (k := k)) := by
  obtain ⟨L,hL⟩ := hp.regularity
  have hg := hL.toMeasFb
  have hH (t : Fin k) (i : ℕ) : Measurable fun o => P.transcriptHistory n o t i := by
    unfold transcriptHistory
    split
    · exact ((measurable_pi_apply _).comp (WithLp.measurable_ofLp 2 _)).comp
        (measurable_fst.comp (measurable_pi_apply t))
    · exact measurable_const
  unfold transcriptInput embed
  refine (WithLp.measurable_toLp 2 _).comp (Measurable.of_eval fun i => ?_)
  by_cases hi : i.1 = P.spec.inputClass k
  · simp only [dif_pos hi,input]
    refine (hg.input k hk).comp ((Measurable.of_eval fun (b : Fin k) =>
      hg.measurable_moments n hH b (b.isLt.trans hk)).prodMk
        (Measurable.of_eval fun t => ?_))
    let j : Fin (n (P.spec.inputClass k)) := hi ▸ i.2
    change Measurable (fun o => if P.spec.outputClass t = P.spec.inputClass k then
      P.transcriptHistory n o t j.val else 0)
    by_cases he : P.spec.outputClass t = P.spec.inputClass k
    · simpa only [if_pos he] using hH t j.val
    · simp only [if_neg he]
      exact measurable_const
  · simp [hi]

/-- The enlarged program transcript is a Borel function of the sampled matrices and auxiliary rows. -/
theorem observations_measurable (p q : ℕ) (hp : P.Valid p q) {k : ℕ} (hk : k ≤ P.T) :
    Measurable (fun x : P.Sample n => P.observations n x.1 (P.noise n x) k) := by
  obtain ⟨L,hL⟩ := hp.regularity
  refine Measurable.of_eval fun t => ?_
  apply Measurable.prodMk
  · change Measurable (fun x : P.Sample n => P.outputs n x.1 t)
    simp_rw [P.output_execute]
    unfold embed
    refine (WithLp.measurable_toLp 2 _).comp (Measurable.of_eval fun i => ?_)
    by_cases hi : i.1 = P.spec.outputClass t
    · simp only [dif_pos hi]
      exact (continuous_execute_feedback P.spec n (fun j hj => hL.continuous_input hj)
        (fun j hj => hL.continuous_moment hj) (t.val+1) (t.isLt.trans_le hk)
        (Fin.last t.val) (((hi ▸ i.2) : Fin (n (P.spec.outputClass t))) : ℕ)).measurable.comp measurable_fst
    · simp only [dif_neg hi]
      exact measurable_const
  · simp only [observations,noise,dif_pos (t.isLt.trans_le hk),embed]
    refine (WithLp.measurable_toLp 2 _).comp (Measurable.of_eval fun i => ?_)
    split
    · rename_i hi
      let j : Coord n := ⟨P.spec.outputClass t,hi ▸ i.2⟩
      let u : Fin P.T := ⟨t.val,t.isLt.trans_le hk⟩
      change Measurable (fun x : P.Sample n => x.2 u j)
      exact (measurable_pi_apply j).comp ((measurable_pi_apply u).comp measurable_snd)
    · exact measurable_const

end TensorEngine.VardimReal.BetaStar.Program
