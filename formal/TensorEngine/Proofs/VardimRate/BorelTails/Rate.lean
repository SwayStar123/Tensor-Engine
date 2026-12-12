import TensorEngine.Proofs.VardimRate.BorelTails.PrefixStep
import TensorEngine.Proofs.VardimRate.BorelWitness

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Real power labels embed into the existing polynomial-bounded class by rounding up. -/
lemma Growth.polyBounded {k : ℕ} {b : ℝ} {f : (Fin k → ℝ) → ℝ} (_hb : 0 ≤ b)
    (h : Growth b f) : PolyBounded f := by
  obtain ⟨K, hK, hKf⟩ := h
  obtain ⟨q, hq⟩ := exists_nat_ge b
  refine ⟨K, q, fun u => (hKf u).trans ?_⟩
  rw [← Real.rpow_natCast]
  exact mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow_of_exponent_le (by linarith [norm_nonneg u]) hq) hK.le

/-- The native-window regression design at a fixed positive reference ratio. -/
abbrev localDesign (P : Observable C) (hp : MeasProgram P.spec P.D) (r : C → ℝ) (hr : ∀ c, 0 < r c) :=
  vardimDesign (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hp
    (fun c => (localScale_pos (S := P.spec) hr c).ne') (localLimits (S := P.spec) hr)

/-- Bookkeeping for same/opposite seeds and weighted output tests at the fixed reference ratio. -/
lemma polynomial_local_budget (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    let A := localDesign P hP.1 r hr
    let H := TailScale.power (exponent P.D q b)
    H.Valid ∧ ∃ (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ),
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  sorry

/-- Polynomially bounded gates give the population-law identification at a positive reference ratio. -/
lemma local_dev_transfer (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ)
    (z : PosProfile C) :
    tail P z.1 (center P r) ε =
      Limits.weightLaw ((localDesign P hP.1 r hr).N z) P.D
        (devEvent (localDesign P hP.1 r hr) P.D z P.cls (classTest P.spec P.cls P.test) ε) := by
  sorry

/-- Local fixed-centre tail, with a minimum-normalised ratio neighbourhood. -/
theorem polynomial_local_tail (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (r : C → ℝ) (hr : ∀ c, 0 < r c)
    (ε : ℝ) (hε : 0 < ε) :
    Cheap (localDesign P hP.1 r hr) (.power (exponent P.D q b))
      (fun z : PosProfile C => tail P z.1 (center P r) ε) := by
  obtain ⟨hH, G, R, X, hbase, hB, hT⟩ := polynomial_local_budget P q b hq hb hP hD r hr
  have hI := borel_tail_prefix_all (localDesign P hP.1 r hr) _ G R X hH
    (measurable_rowGate P.spec hP.1) P.D hbase hB
  have ha := adm_classTest (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hP.1
    (fun c => (localScale_pos (S := P.spec) hr c).ne') (localLimits (S := P.spec) hr) P.cls P.test
  have h := hI.growth _ (measurable_classTest P.spec P.cls hP.2.2.1) hT P.cls ha ε hε
  obtain ⟨K, hK, a, ha', hev⟩ := h
  refine ⟨K, hK, a, ha', hev.mono fun z hz => ?_⟩
  exact (local_dev_transfer P q b hq hb hP r hr ε z).le.trans hz

/-- Finite subcover, centre continuity, and sum of prefactors at the minimum local exponent constant. -/
lemma local_tails_to_box (P : Observable C) (hp : MeasProgram P.spec P.D) (H : TailScale)
    (hpos : ∀ x ≥ 1, 0 ≤ H.eval x)
    (hc : ContinuousOn (center P) {r | ∀ c, 0 < r c}) {R : ℝ} (hR : 1 ≤ R)
    (hl : ∀ (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ), 0 < ε →
      Cheap (localDesign P hp r hr) H (fun z : PosProfile C => tail P z.1 (center P r) ε))
    (ε : ℝ) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) H.eval ε := by
  sorry

/-- P453 moment-free Borel rate with transposes; real labels for the upper bound and a moving box centre. -/
theorem vardim_borel_stretched_balanced (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) (fun x => x ^ exponent P.D q b) ε := by
  have hc := continuousOn_realLimit P.spec hP.1
    (fun k hk => (hP.2.1 k hk).polyBounded (le_trans zero_le_one hq))
    P.cls hP.2.2.1 (hP.2.2.2.polyBounded hb)
  exact local_tails_to_box P hP.1 (.power _) (fun x hx => Real.rpow_nonneg (by linarith) _)
    hc hR (polynomial_local_tail P q b hq hb hP hD) ε hε

omit [Nonempty C] in
/-- In forward mode all Gram width factors are one and no opposite block is active. -/
lemma allPositiveLimits (P : Observable C) :
    WeightLimits P.spec (fun _ => false) (fun _ => 1) (fun _ => 1) ⊤ := by
  exact ⟨fun a => tendsto_const_nhds.congr fun z => by
    rw [sq, padScale_mul_div (fun _ => one_ne_zero) z.2 rfl, classWin_cls, classMat_cls,
      ite_eq_right Bool.false_ne_true]
    field_simp [(Nat.cast_pos.2 (z.2 (P.spec.source (P.spec.mat a)))).ne'],
    fun k ⟨j, _, h⟩ => absurd h (not_opp_false P.spec.mat k j),
    fun k ⟨j, _, h⟩ => absurd h (not_opp_false P.spec.mat k j)⟩

/-- Forward design with no ratio constraints, using each original matrix's source normalization. -/
abbrev allPositiveDesign (P : Observable C) (hp : MeasProgram P.spec P.D) (hf : P.spec.Forward P.D) :=
  vardimDesign (S := P.spec) (tr := fun _ => false) (fun k hk => (hf k hk).symm) hp
    (fun _ => one_ne_zero) (allPositiveLimits P)

/-- Polynomial forward seed degree budget: the first input is constant and all output degrees are one. -/
lemma polynomial_forward_budget (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (hf : P.spec.Forward P.D) :
    let A := allPositiveDesign P hP.1 hf
    let H := TailScale.power (forwardExponent P.D q b)
    H.Valid ∧ ∃ (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ),
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  sorry

/-- Controlled forward seed budget: finite products preserve the control power on linear row envelopes. -/
lemma controlled_forward_budget (P : Observable C) (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hP : ControlledAt P h) (hf : P.spec.Forward P.D) :
    let A := allPositiveDesign P hP.1 hf
    let H := TailScale.logarithmic (2 / h)
    H.Valid ∧ ∃ (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ),
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  sorry

/-- Turn the forward design's resampled invariant into the native all-profile tail. -/
lemma forward_transfer (P : Observable C) (hp : MeasProgram P.spec P.D) (hf : P.spec.Forward P.D)
    (hm : Measurable P.test) (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop)
    (R X : ℕ → ℝ → ℝ) (hI : BorelTailInvariant (allPositiveDesign P hp hf) H G R X P.D)
    (hT : G P.D (classTest P.spec P.cls P.test)) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1)) H.eval ε := by
  sorry

/-- P453 polynomial Borel forward upper bound at every positive profile. -/
theorem vardim_borel_stretched_forward (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1))
      (fun x => x ^ forwardExponent P.D q b) ε := by
  obtain ⟨hH, G, R, X, hbase, hB, hT⟩ := polynomial_forward_budget P q b hq hb hP hD hf
  exact forward_transfer P hP.1 hf hP.2.2.1 _ G R X
    (borel_tail_prefix_all _ _ G R X hH (measurable_rowGate P.spec hP.1) P.D hbase hB) hT ε hε

/-- P453 controlled forward upper bound at every positive profile. -/
theorem vardim_borel_controlled_log_rate (P : Observable C) (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hP : ControlledAt P h) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1)) (logScale (2 / h)) ε := by
  obtain ⟨hH, G, R, X, hbase, hB, hT⟩ := controlled_forward_budget P h hh hh₂ hP hf
  exact forward_transfer P hP.1 hf hP.2.2.1 _ G R X
    (borel_tail_prefix_all _ _ G R X hH (measurable_rowGate P.spec hP.1) P.D hbase hB) hT ε hε

/-- Bounded polynomial gates and bounded readout give the exponential scale at every depth. -/
theorem vardim_borel_bounded_rate (P : Observable C) (hP : Polynomial P 0 0)
    (hD : 1 ≤ P.D) (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) id ε := by
  have hg (k : ℕ) (hk : k < P.D) :
      Growth 1 fun u : Fin k → ℝ => P.spec.σ k * P.spec.φ k 0 u := by
    obtain ⟨A, hA, hg⟩ := hP.2.1 k hk
    refine ⟨A, hA, fun u => (hg u).trans ?_⟩
    rw [Real.rpow_zero, Real.rpow_one]
    exact mul_le_mul_of_nonneg_left (by linarith [norm_nonneg u]) hA.le
  have hP' : Polynomial P 1 0 := ⟨hP.1, hg, hP.2.2⟩
  change Upper P (box R) (fun n => center P (minimumRatios n)) (fun x : ℝ => x) ε
  simpa [exponent, id] using vardim_borel_stretched_balanced P 1 0 le_rfl le_rfl hP' hD R ε hR hε

/-- Existing non-PL step gates give a nonconstant instance of the forward, bounded and controlled assumptions. -/
lemma step_tail_instances (h : ℝ) (hh : 0 < h) (hh₂ : h < 2) :
    let P : Observable Bool := ⟨stepSpec, 2, false, stepTest⟩
    Polynomial P 0 0 ∧ Polynomial P 1 0 ∧ ControlledAt P h ∧ P.spec.Forward P.D := by
  sorry

/-- The transposed step witness gives a genuine rectangular box instance of the hypotheses. -/
lemma transpose_tail_instance :
    Polynomial (⟨transposeSpec, 2, false, fun u => u 1⟩ : Observable Bool) 1 1 := by
  sorry

#print axioms vardim_borel_stretched_balanced
#print axioms vardim_borel_stretched_forward
#print axioms vardim_borel_controlled_log_rate
#print axioms vardim_borel_bounded_rate

end TensorEngine.VardimReal.BorelTails
