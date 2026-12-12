import TensorEngine.Proofs.VardimRate.BorelTails.JointResponse
import TensorEngine.Proofs.VardimRate.BorelTails.JointSection
import TensorEngine.Proofs.VardimRate.BorelTails.KernelCost
import TensorEngine.Proofs.VardimRate.BorelTails.TrialRate

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

open ProbabilityTheory

abbrev StepTest (k : ℕ) :=
  Multipliers → ((Fin (k+1) → ℝ) → ℝ) → (Fin k → ℝ) → ℝ

def advance (Z : Predictor k) (G : StepTest k) : Predictor (k+1) :=
  fun p f => Z p (G p f)

/-- A single conditional comparison, including the admissibility and common bound for the old test. -/
def LiftGood (A : Design mat tr σ φ θ) (Z : Predictor k) (G : StepTest k)
    (d : ℕ → ℝ) (B L C : ℝ) (H : (Fin k → ℝ) × ℝ → ℝ) (D : ℝ)
    (z : A.ι) (t : ℝ) (e : Fin (A.N z) → Fin k → ℝ) : Prop :=
  ∀ o f, Measurable f → A.Adm o f → RowBound d B L f →
    let g := G (A.factors z) f
    Measurable g ∧ A.Adm o g ∧ RowBound d B C g ∧
    (e ∉ movingEvent A k Z z o g (1/2*t) → ∀ U, TrialBound (A.r z (A.oOut k)) H D (1/4*t) e U →
      stdPi (A.N z) {w | snocCol (e,w) ∈ movingEvent A (k+1) (advance Z G) z o f t} ≤ U)

variable {Z : Predictor k} {G : StepTest k} {d : ℕ → ℝ} {B : ℝ}

lemma JointTests.lift (h : JointTests A β d B k Z) (hβ : (TailScale.power β).Valid)
    (hl : ∀ L > (0:ℝ), ∃ C > (0:ℝ), ∃ H : (Fin k → ℝ) × ℝ → ℝ,
      Measurable H ∧ (∀ x, 0 ≤ H x) ∧ (∃ a > (0:ℝ),
        Integrable (fun x => Real.exp (a*H x^β)) ((stdPi k).prod (gaussianReal 0 1))) ∧
      ∃ D, JointEvent A β k (LiftGood A Z G d B L C H D)) :
    JointTests A β d B (k+1) (advance Z G) := by
  intro L hL
  obtain ⟨C,hC,H,hH,hH₀,⟨a,ha,hi⟩,D,hg⟩ := hl L hL
  obtain ⟨b,hb,hb'⟩ := h C hC
  obtain ⟨K,hK,c,hc,hsec⟩ := conditional_trials_two_scale (D := D) k hβ.1 hβ.2 ha H hH hH₀ hi
  have hp := hb.scale hβ.1.le (by norm_num : (0:ℝ) < 1/2) (by norm_num)
  refine ⟨_,(JointRate.add hg hp).add (JointRate.window A (A.oOut k) hβ.1.le hK hc (by norm_num : (0:ℝ) < 1/4)),?_⟩
  filter_upwards [hb'] with z hz t ht hu o f hf had hfL
  obtain ⟨U,hU,hU'⟩ := hsec _ _ (A.r_pos z (A.oOut k)) (A.r_le z _) _ (by positivity : 0 < 1/4*t)
  let S := {e | ¬ LiftGood A Z G d B L C H D z t e}
  let g := G (A.factors z) f
  let T := movingEvent A k Z z o g (1/2*t)
  by_cases hs : ∃ e, e ∉ S
  case neg =>
    have he : S = Set.univ := Set.eq_univ_of_forall fun e => not_not.mp fun h => hs ⟨e,h⟩
    have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
      unfold Limits.weightLaw
      infer_instance
    have : IsProbabilityMeasure (Limits.weightLaw (A.N z) (k+1)) := by
      unfold Limits.weightLaw
      infer_instance
    refine prob_le_one.trans (le_trans ?_ (le_add_right (le_add_right le_rfl)))
    change 1 ≤ Limits.weightLaw (A.N z) k S
    rw [he,measure_univ]
  obtain ⟨e,he⟩ := hs
  have hgood (w) (hw : w ∉ S) := (show LiftGood A Z G d B L C H D z t w from
    not_not.mp hw) o f hf had hfL
  obtain ⟨hgm,hga,hgb,_⟩ := hgood e he
  have ht' : 0 < 1/2*t := by positivity
  have ht₁ : 1/2*t ≤ 1 := by linarith
  have hT := hz _ ht' ht₁ o g hgm hga hgb
  refine le_trans (joint_section (S := S ∪ T) (U := U) (measurable_moving _ _ _ hf _) ?_)
    (add_le_add ((measure_union_le _ _).trans (add_le_add le_rfl hT)) hU)
  filter_upwards [hU'] with w hw hn
  obtain ⟨h₁,h₂⟩ := not_or.mp hn
  exact (hgood w h₁).2.2.2 h₂ (U w) hw

end TensorEngine.Programs.Measurable
