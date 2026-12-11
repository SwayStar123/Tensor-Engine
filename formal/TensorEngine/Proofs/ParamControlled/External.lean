-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.Clamp
import TensorEngine.Proofs.ParamControlled.OffRank
import TensorEngine.Proofs.Programs.NonSmooth.Osc
import TensorEngine.Proofs.Programs.NonSmooth.PB

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l k : ℕ} {I : (ℕ → ℝ≥0∞) → Prop}

/-- A final-test problem, allowing arbitrary dependence between Θ and the rows. -/
structure TestData (Ω : Type*) (k l : ℕ) where
  rows : ∀ n, Ω → Fin n → Fin k → ℝ
  limit : (Fin k → ℝ) → Fin k → ℝ
  measurableLimit : Measurable limit
  Θ : ℕ → Ω → Fin l → ℝ
  center : Fin l → ℝ

variable (d : TestData Ω k l)

/-- Average holding the parameter fixed for a row-only test. -/
def TestData.read (h : (Fin k → ℝ) → ℝ) (n : ℕ) (ω : Ω) :=
  (∑ i, h (d.rows n ω i)) / n

/-- Anticipative final test average. -/
def TestData.readExt (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ) (n : ℕ) (ω : Ω) :=
  (∑ i, f (d.Θ n ω) (d.rows n ω i)) / n

/-- Parameter control at Θ₀ in the sense of P70, with the polynomial row envelope. -/
def ParamControl (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ) (θ₀ : Fin l → ℝ) : Prop :=
  ∃ (g : (Fin l → ℝ) → ℝ) (C : ℝ) (q : ℕ), g θ₀ = 0 ∧ ContinuousAt g θ₀ ∧ 0 ≤ C ∧
    ∀ᶠ θ in 𝓝 θ₀, ∀ u, |f θ u - f θ₀ u| ≤ g θ * (C * (1 + ‖u‖)^q)

/-- Clamp Θ before averaging open-ball oscillation over a row cube. -/
def cubeOsc (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ) (θ₀ : Fin l → ℝ)
    (δ r : ℝ) (u : Fin k → ℝ) : ℝ :=
  (∫ w in Metric.closedBall (0 : Fin k → ℝ) r,
    osc (fun v => f (clampBox θ₀ δ (fun i => v (Fin.castAdd k i)))
      (fun j => v (Fin.natAdd l j))) (Fin.append θ₀ (u + w)) (2*r)) / (2*r)^k

lemma cubeOsc_spec {f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ} (hf : LocalRegAt f d.center d.limit)
    {δ : ℝ} (hδ : 0 < δ) (hG : ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ θ u, ‖θ - d.center‖ ≤ δ →
      |f θ u| ≤ C * (1 + ‖u‖)^q)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k)) :
    (∀ r, 0 < r → r ≤ δ / 3 → Continuous (cubeOsc f d.center δ r) ∧
      PB (cubeOsc f d.center δ r) ∧ ∀ θ u, ‖θ - d.center‖ < r →
        |f θ u - f d.center u| ≤ cubeOsc f d.center δ r u) ∧
    Tendsto (fun r => ∫ ξ, cubeOsc f d.center δ r (d.limit ξ) ∂(stdPi k)) (𝓝[>] 0) (𝓝 0) := by
  sorry

/-- Transfer via a countable family of envelopes, for either a rate ideal or pathwise convergence. -/
lemma transfer_test_envelopes (hI : RateIdeal I 2)
    (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hF : Measurable (f d.center) ∧ RegAt (f d.center) d.limit)
    (hE : ∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) := by
  sorry

lemma ext_envelopes (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    (Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∧
    (∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) := by
  sorry

/-- P447b Prop 1.8: states the integrability of the limit rows explicitly for generic TestData. -/
theorem external_test_transfer (hI : RateIdeal I 2) (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) :=
  let h := ext_envelopes d f hMom hf
  transfer_test_envelopes d hI f h.1 h.2

variable (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

lemma moment_projection_local (he : ExtLocal e) (b : Fin (e.K+1)) :
    e.LocalTest (fun x _ => x.1 b) := by
  sorry

/-- Rate transfer from the off-rank and off-parameter-tail estimate. -/
lemma rate_of_independent_bound (hI : RateIdeal I 2) (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n})
    (f : e.Test)
    (hb : ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      P ({ω | ε ≤ |e.average f (Θ n ω) n (W.weights n ω) - e.expect f|} \
        ({ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n} ∪ {ω | δ ≤ ‖Θ n ω - e.center‖}))
        ≤ C / (n : ℝ≥0∞)^2) :
    CvI I (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  sorry

lemma moments_of_ext_tests {J : (ℕ → ℝ≥0∞) → Prop} (hJ : RateIdeal J 2) (he : ExtLocal e)
    (h : ∀ f : e.Test, e.LocalTest f → CvI J (fun _ => P)
      (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f)) :
    ExtConclusion e J W Θ := by
  sorry

/-- P447b Prop 1.9(1), rate version with the driven-program rank-failure event. -/
theorem internal_independent_rate (he : ExtLocal e) (hI : RateIdeal I 2)
    (hm : ∀ n, Measurable (Θ n)) (hi : ∀ n, IndepFun (Θ n) (W.weights n) P)
    (hΘ : ParamCvI I P Θ e.center)
    (hR : I fun n => P {ω | W.weights n ω ∈ e.badRank (Θ n ω) e.K n}) :
    ExtConclusion e I W Θ :=
  moments_of_ext_tests e W Θ hI he fun f hf =>
    rate_of_independent_bound e W Θ hI hΘ hR f (independent_off_rank e W Θ he hm hi f hf)

/-- Insert the stage's external parameter as a continuous function of earlier moments. -/
def ExtSpec.internalize (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) : Spec M :=
  { e.limit with φ := fun a m => e.φ a (m, H a m), ψ := fun a m => e.ψ a (m, H a m) }

lemma internalize_local (he : ExtLocal e) (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ)
    (hm : ∀ a, Measurable (H a))
    (hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center) :
    ClassALoc (e.internalize H) ∧
    ∀ k ≤ e.K, (e.internalize H).star k = e.limit.star k ∧ (e.internalize H).row k = e.limit.row k := by
  sorry

/-- P447b Prop 1.9(2), one Borel parameter function per stage with the same frozen center. -/
theorem internal_moments_rate (he : ExtLocal e) (hI : RateIdeal I 2)
    (H : (k : ℕ) → (Fin k → ℝ) → Fin l → ℝ) (hm : ∀ a, Measurable (H a))
    (hH : ∀ a ≤ e.K, ContinuousAt (H a) (fun b => e.limit.mstar b) ∧
      H a (fun b => e.limit.mstar b) = e.center)
    (hR : (e.internalize H).rank I) :
    LocalConclusion (e.internalize H) I :=
  local_master_rate _ hI (internalize_local e he H hm hH).1 hR

#print axioms external_test_transfer
#print axioms internal_independent_rate
#print axioms internal_moments_rate

end TensorEngine.Programs.GenX.ParamControlled
