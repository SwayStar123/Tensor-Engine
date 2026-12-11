import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.BorelTails.Concentration
import TensorEngine.Proofs.VardimRate.BorelTails.Sharp

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open VardimRate Forward

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Ratio schedules need not be monotone or injective; the real reference width must diverge. -/
structure RatioSchedule (n : ℕ → C → ℕ) (w : ℕ → ℝ) (r : C → ℝ) : Prop where
  pos : ∀ c, 0 < r c
  width : Tendsto w atTop atTop
  ratio : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (r c))

/-- Exact summability at every positive exponent constant. -/
def CostSum (H : ℝ → ℝ) (w : ℕ → ℝ) : Prop :=
  ∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * H (w m)))

/-- First Borel–Cantelli on the actual marginal deviations. -/
def CompleteOn (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ ε > (0 : ℝ), (∑' m, tail P (n m) (center P r) ε) ≠ ∞

/-- Fresh independent draws at occurrence m, even when an earlier occurrence has the same profile. -/
def ProductAS (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ᵐ W ∂Measure.infinitePi (fun m => law P.spec (n m)),
    Tendsto (fun m => average P (n m) (W m) - center P r) atTop (𝓝 0)

/-- Every occurrence-wise coupling, using the existing moving-centre coupling predicate with a constant centre. -/
abbrev AllAS (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ProgramsAS.EveryCouplingAS (fun m => law P.spec (n m)) (fun m => average P (n m)) (fun _ => center P r)

omit [Fintype C] [Nonempty C] in
/-- First and second BC give the exact fixed-observable criterion; no use of a class-optimal upper exponent. -/
theorem vardim_borel_actual_tail_iff (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ)
    (hX : ∀ m, Measurable (average P (n m))) :
    (AllAS P n r ↔ CompleteOn P n r) ∧ (ProductAS P n r ↔ CompleteOn P n r) := by
  have h := ProgramsAS.every_coupling_equivalence (fun m => law P.spec (n m)) hX (fun _ => center P r)
  exact ⟨h.2, h.1.symm.trans h.2⟩

/-- Local width and reference width are comparable in either scale on a ratio schedule. -/
lemma scale_ratio_compare (H : TailScale) (hH : H.Valid) (n : ℕ → C → ℕ) (w : ℕ → ℝ) (r : C → ℝ)
    (hn : RatioSchedule n w r) (c : C) :
    ∃ a > (0 : ℝ), ∃ b > (0 : ℝ), ∀ᶠ m in atTop,
      a * H.eval (w m) ≤ H.eval (minDim (n m)) ∧ H.eval (n m c) ≤ b * H.eval (w m) := by
  sorry

/-- Shift the deterministic moving centre using its continuity, then sum the tails. -/
lemma complete_of_upper (P : Observable C) {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ}
    (hn : RatioSchedule n w r) (H : TailScale) (hH : H.Valid) (hs : CostSum H.eval w)
    (z : (C → ℕ) → ℝ) (hz : Tendsto (fun m => z (n m)) atTop (𝓝 (center P r))) (D : Set (C → ℕ))
    (hdom : ∀ᶠ m in atTop, n m ∈ D) (hu : ∀ ε > (0 : ℝ), Upper P D z H.eval ε) :
    CompleteOn P n r := by
  sorry

/-- Arbitrarily small lower exponent constants imply necessity for complete convergence. -/
lemma cost_of_complete (K : Observable C → Prop) {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ}
    (hn : RatioSchedule n w r) (H : TailScale) (hH : H.Valid)
    (hl : ∀ a > (0 : ℝ), ∃ P, K P ∧ ∃ ε > (0 : ℝ), LocalLower P r H.eval a ε)
    (hc : ∀ P, K P → CompleteOn P n r) :
    CostSum H.eval w := by
  sorry

/-- A class converges in both coupling conventions exactly when the same schedule criterion holds. -/
def ScheduleIffs (K : Observable C → Prop) (n : ℕ → C → ℕ) (r : C → ℝ) (S : Prop) : Prop :=
  ((∀ P, K P → AllAS P n r) ↔ S) ∧ ((∀ P, K P → ProductAS P n r) ↔ S)

/-- Choice of the class criterion used to instantiate the generic coupling iff. -/
def ClassComplete (K : Observable C → Prop) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ P, K P → CompleteOn P n r

omit [Fintype C] [Nonempty C] in
/-- Package any complete-convergence class criterion in both coupling conventions. -/
theorem class_coupling_iffs (K : Observable C → Prop) (n : ℕ → C → ℕ) (r : C → ℝ) (S : Prop)
    (hm : ∀ P, K P → ∀ m, Measurable (average P (n m)))
    (hc : ClassComplete K n r ↔ S) : ScheduleIffs K n r S := by
  exact ⟨Iff.trans ⟨fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).1.1 (h P hp),
      fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).1.2 (h P hp)⟩ hc,
    Iff.trans ⟨fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).2.1 (h P hp),
      fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).2.2 (h P hp)⟩ hc⟩

/-- The program marginals are measurable, including any finite zero-width prefix before the positive tail. -/
lemma observable_average_measurable (P : Observable C)
    (hp : MeasProgram P.spec P.D) (hm : Measurable P.test) (n : C → ℕ) :
    Measurable (average P n) := by
  sorry

/-- Polynomial class sufficiency: eventual balance, minimum-width conversion and moving-centre convergence. -/
lemma depth_complete_suff (f : Bool) (D q b : ℕ) (hq : 1 ≤ q) {n : ℕ → C → ℕ} {w : ℕ → ℝ}
    {r : C → ℝ} (hn : RatioSchedule n w r)
    (hs : CostSum (fun x => x ^ orientedExponent f D q b) w) :
    ∀ P : Observable C, DepthClass f D q b P → CompleteOn P n r := by
  sorry

/-- Integer class exponent is positive and ≤ 1 at admissible labels. -/
lemma oriented_exponent_valid (f : Bool) (D q b : ℕ) (hq : 1 ≤ q) :
    (TailScale.power (orientedExponent f D q b)).Valid := by
  sorry

/-- Use the local, tunable lower bounds at the reference ratio of the schedule. -/
lemma depth_witness_for_schedule (f : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    ∀ a > (0 : ℝ), ∃ P : Observable C, DepthClass f D q b P ∧ ∃ ε > (0 : ℝ),
      LocalLower P r (TailScale.power (orientedExponent f D q b)).eval a ε := by
  intro a ha
  obtain ⟨P, _, hp, _, ε, hε, hl⟩ := depth_witness f D q b hD hq r hr (Classical.arbitrary C) a ha
  exact ⟨P, hp, ε, hε, hl⟩

/-- Polynomial schedule iff at integer growth labels, with the sharp depth exponent in each orientation regime. -/
theorem vardim_borel_depth_schedule_iff (f : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ScheduleIffs (DepthClass f D q b) n r (CostSum (fun x => x ^ orientedExponent f D q b) w) :=
  class_coupling_iffs (DepthClass f D q b) n r (CostSum (fun x => x ^ orientedExponent f D q b) w)
    (fun P hp m => observable_average_measurable P hp.2.2.1.1 hp.2.2.1.2.2.1 (n m))
    ⟨cost_of_complete (DepthClass f D q b) hn (.power (orientedExponent f D q b))
      (oriented_exponent_valid f D q b hq) (depth_witness_for_schedule f D q b hD hq r hn.pos),
      depth_complete_suff f D q b hq hn⟩

/-- The fixed-control-power class is restricted to actual forward source normalization. -/
def ForwardControl (h : ℝ) (P : Observable C) : Prop :=
  ControlledAt P h ∧ P.spec.Forward P.D

/-- Use the one-layer controlled witness and take the exponential coefficient large enough. -/
lemma controlled_tunable (h : ℝ) (hh : 0 < h) (hh₂ : h < 2) (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    ∀ a > (0 : ℝ), ∃ P : Observable C, ForwardControl h P ∧ LocalLower P r (logScale (2/h)) a 1 := by
  sorry

/-- TP1 upper rate summed on ratio schedules. -/
lemma controlled_complete_suff (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r)
    (hs : CostSum (logScale (2/h)) w) :
    ∀ P : Observable C, ForwardControl h P → CompleteOn P n r := by
  sorry

/-- Supply the prescribed unit deviation and the valid log-scale label to the generic tail argument. -/
lemma controlled_witness_for_schedule (h : ℝ) (hh : 0 < h) (hh₂ : h < 2) (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    ∀ a > (0 : ℝ), ∃ P : Observable C, ForwardControl h P ∧
      ∃ ε > (0 : ℝ), LocalLower P r (TailScale.logarithmic (2/h)).eval a ε := by
  intro a ha
  obtain ⟨P, hp, hl⟩ := controlled_tunable h hh hh₂ r hr a ha
  exact ⟨P, hp, 1, one_pos, hl⟩

/-- Exact schedule condition for a common TP1 control power; fresh draws and all couplings are equivalent. -/
theorem vardim_borel_controlled_schedule_iff (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ScheduleIffs (ForwardControl h) n r (CostSum (logScale (2/h)) w) :=
  class_coupling_iffs (ForwardControl h) n r (CostSum (logScale (2/h)) w)
    (fun P hp m => observable_average_measurable P hp.1.1 hp.1.2.2.1 (n m))
    ⟨cost_of_complete (ForwardControl h) hn (.logarithmic (2/h))
        ((lt_div_iff₀ hh).2 (by simpa using hh₂))
        (controlled_witness_for_schedule h hh hh₂ r hn.pos),
      controlled_complete_suff h hh hh₂ hn⟩

#print axioms vardim_borel_actual_tail_iff
#print axioms vardim_borel_depth_schedule_iff
#print axioms vardim_borel_controlled_schedule_iff

end TensorEngine.VardimReal.BorelTails
