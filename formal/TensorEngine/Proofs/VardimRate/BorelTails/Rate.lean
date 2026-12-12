import TensorEngine.Proofs.VardimRate.BorelTails.ForwardBudget
import TensorEngine.Proofs.VardimRate.BorelTails.Tolerance
import TensorEngine.Proofs.VardimRate.BorelWitness

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Moment-free Borel rate with transposes; real labels for the upper bound and a moving box centre. -/
theorem vardim_borel_stretched_balanced (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) (fun x => x ^ exponent P.D q b) ε := by
  exact fixed_box_rate (polynomial_exponent_valid P.D hq hb) hε
    (vardim_borel_two_scale P q b hq hb hP hD R hR)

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

omit [Fintype C] [Nonempty C] in
/-- Polynomial forward seed degree budget: the first input is constant and all output degrees are one. -/
lemma polynomial_forward_budget (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) :
    let β := forwardExponent P.D q b
    let B := 2/β
    (TailScale.power β).Valid ∧ (∀ j, PolyBounded (rowGate P.spec P.D j)) ∧
      (∃ x, DegreePlan P.spec.mat (fun _ => false) (rowGate P.spec P.D) P.D (fun _ => 1) x B) ∧
      WeightedTest (fun _ => 1) B P.D (classTest P.spec P.cls P.test) := by
  let β := forwardExponent P.D q b
  let d := if P.D ≤ 1 then 1 else q
  have hd : 0 < d := by
    unfold d
    split
    · exact one_pos
    · exact zero_lt_one.trans_le hq
  have hβ : (TailScale.power β).Valid := forward_exponent_valid P.D hq hb
  have hb' : b*β ≤ 2 := by
    rcases hb.eq_or_lt with he|hp
    · rw [← he, zero_mul]
      norm_num
    · rw [mul_comm, ← le_div_iff₀ hp]
      unfold β forwardExponent
      rw [ite_eq_right hp.ne']
      exact min_le_right _ _
  have hd' : 2*d*β ≤ 2 := by
    have hu : β ≤ 1/d := by
      unfold d
      split
      · rw [div_one]
        exact hβ.2
      · rename_i h
        unfold β forwardExponent
        rw [ite_eq_right h]
        exact (min_le_left _ _).trans (min_le_right _ _)
    linarith [(le_div_iff₀ hd).1 hu]
  have hg (k : ℕ) (hk : k < P.D) : Growth d
      (fun u : Fin k → ℝ => P.spec.σ k * P.spec.φ k 0 u) := by
    by_cases h : P.D ≤ 1
    · have he : k = 0 := by omega
      subst k
      let F := fun u : Fin 0 → ℝ => P.spec.σ 0 * P.spec.φ 0 0 u
      refine ⟨|F 0|+1,by positivity,fun u => ?_⟩
      rw [show u = 0 from Subsingleton.elim _ _, norm_zero, add_zero, Real.one_rpow, mul_one]
      exact le_add_of_nonneg_right zero_le_one
    · rw [show d = q from ite_eq_right h]
      exact hP.2.1 k hk
  have hcomp : ∀ {i j} {f : (Fin j → ℝ) → ℝ}, Growth d f →
      ∀ r : (Fin i → ℝ) → Fin j → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) → Growth d (fun u => f (r u)) :=
    fun h => h.comp hd.le
  have hr := rowGate_mem P.spec (Tc := fun _ => Growth d)
    (fun _ => ⟨1,one_pos,fun _ => by
      rw [abs_zero]
      positivity⟩) hcomp hg
  have hw {k : ℕ} {a : ℝ} {f : (Fin k → ℝ) → ℝ} (ha : 0 ≤ a) (h : Growth a f) :
      WeightedTest (fun _ => 1) a k f := by
    obtain ⟨C,hC,hf⟩ := h
    refine ⟨C*2^a,by positivity,fun r h₁ u hu => (hf u).trans ?_⟩
    have hu' : ‖u‖ ≤ r := (pi_norm_le_iff_of_nonneg (zero_le_one.trans h₁)).2 fun i => by
      simpa only [Real.norm_eq_abs, Real.rpow_one] using hu i
    rw [mul_assoc, ← Real.mul_rpow (by norm_num) (zero_le_one.trans h₁)]
    exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity) (by linarith) ha) hC.le
  have hn := not_opp_false P.spec.mat
  refine ⟨hβ, fun j => (hr j).polyBounded hd.le,⟨fun _ => d,fun _ => le_rfl,fun _ => hd.le,
    fun _ _ _ _ _ => le_rfl,fun j _ i _ he => (hn j i he).elim,fun j _ => hw hd.le (hr j),
    fun _ _ => (le_div_iff₀ hβ.1).2 hd',fun j _ i _ he => (hn j i he).elim⟩,?_⟩
  exact (hw hb (hP.2.2.2.comp hb _ (norm_classTest_arg_le P.spec P.cls))).mono
    ((le_div_iff₀ hβ.1).2 hb')

/-- Controlled forward seed budget: finite products preserve the control power on linear row envelopes. -/
lemma controlled_forward_budget (P : Observable C) (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hP : ControlledAt P h) (hf : P.spec.Forward P.D) :
    let A := allPositiveDesign P hP.1 hf
    let H := TailScale.logarithmic (2 / h)
    H.Valid ∧ TestClass P.spec.mat (fun _ => false) (fun _ => 1) (rowGate P.spec P.D) 1 (fun _ => Controlled) ∧
      ∃ X : ℕ → ℝ → ℝ, SeedEnvelope (fun _ => 1) (rowGate P.spec P.D) X ∧
        (∀ k < P.D, StageBudget A H (LinearTest H) (fun _ => id) X k) ∧ LinearTest H P.D (classTest P.spec P.cls P.test) := by
  have hH : (TailScale.logarithmic (2/h)).Valid := (one_lt_div hh).2 hh₂
  have hcomp : ∀ {i j} {f : (Fin j → ℝ) → ℝ}, Control h f →
      ∀ r : (Fin i → ℝ) → Fin j → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) → Control h (fun u => f (r u)) :=
    fun hF => hF.comp hh
  have hr := rowGate_mem P.spec (Tc := fun _ => Control h)
    (fun _ => ⟨1,one_pos,1,one_pos,fun _ => by
      rw [abs_zero]
      positivity⟩) hcomp hP.2.1
  have hi {k j} (hj : j ≤ k) := unit_inp_mem (T := fun _ => Control h) hcomp hr hj
  obtain ⟨hpop,X,hs,hbgt⟩ := one_orientation_budget (allPositiveDesign P hP.1 hf)
    (fun _ _ _ => rfl) (measurable_rowGate P.spec hP.1) (fun i => (hr i).controlled hh hh₂)
    P.D (fun _ _ _ hj _ hl => ((hi hj).mul (hi hl)).linearTest hh hh₂)
  exact ⟨hH, hpop, X, hs, hbgt,
    (hP.2.2.2.comp hh _ (norm_classTest_arg_le P.spec P.cls)).linearTest hh hh₂⟩

/-- Turn the forward design's resampled invariant into the native all-profile tail. -/
lemma forward_transfer (P : Observable C) (hp : MeasProgram P.spec P.D) (hf : P.spec.Forward P.D)
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hpop : TestClass P.spec.mat (fun _ => false) (fun _ => 1) (rowGate P.spec P.D) 1 Tc)
    (hm : Measurable P.test) (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop)
    (R X : ℕ → ℝ → ℝ) (hI : LocalControl (allPositiveDesign P hp hf) H G R X P.D)
    (hT : G P.D (classTest P.spec P.cls P.test)) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1)) H.eval ε := by
  have htr : ∀ k < P.D, false = P.spec.tr k := fun k hk => (hf k hk).symm
  have hc := integral_limLaw_one_eq_realLimit P.spec htr hp hpop P.cls hm
  have had := adm_classTest (S := P.spec) (tr := fun _ => false) htr hp
    (fun _ => one_ne_zero) (allPositiveLimits P) P.cls P.test
  obtain ⟨K,hK,a,ha,hu⟩ := hI.tests.growth _ (measurable_classTest P.spec P.cls hm) hT P.cls had ε hε
  refine ⟨K,hK,a,ha,fun n hn => ?_⟩
  dsimp only
  rw [executed_tail_eq_resampled P hp hm _ htr n hn,center,← hc]
  exact eventually_top.1 hu ⟨n,hn⟩

/-- Polynomial Borel forward upper bound at every positive profile. -/
theorem vardim_borel_stretched_forward (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1))
      (fun x => x ^ forwardExponent P.D q b) ε := by
  obtain ⟨hβ,hg,⟨x,plan⟩,ht⟩ := polynomial_forward_budget P q b hq hb hP hD
  have hm := measurable_rowGate P.spec hP.1
  let A := allPositiveDesign P hP.1 hf
  have hb₀ := div_nonneg zero_le_two hβ.1.le
  have hi := joint_prefix A hβ hb₀ (div_mul_cancel₀ _ hβ.1.ne').le plan hm hg P.D le_rfl
  obtain ⟨Z,hZ⟩ := hi.tests
  exact forward_transfer P hP.1 hf (polyClass hm hg) hP.2.2.1 _ _ _ _
    ⟨hi.good,hZ.tracking hβ hb₀ plan.row hm hg⟩ ht ε hε

/-- Controlled forward upper bound at every positive profile. -/
theorem vardim_borel_controlled_log_rate (P : Observable C) (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hP : ControlledAt P h) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε) :
    Upper P {n | ∀ c, 0 < n c} (fun _ => center P (fun _ => 1)) (logScale (2 / h)) ε := by
  obtain ⟨hH, hpop, X, hbase, hB, hT⟩ := controlled_forward_budget P h hh hh₂ hP hf
  have hi := forward_prefix (allPositiveDesign P hP.1 hf) _ X (fun _ _ _ => rfl) rfl hH
    (measurable_rowGate P.spec hP.1) hpop P.D hbase hB
  exact forward_transfer P hP.1 hf hpop hP.2.2.1 _ (LinearTest _) (fun _ => id) X
    ⟨hi.good,hi.tests.fixed⟩ hT ε hε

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

lemma stepGate_growth (k : ℕ) (q : ℝ) (hq : 0 ≤ q) :
    Growth q (fun u : Fin k → ℝ => 1 * stepGate k u) := by
  refine ⟨1, one_pos, fun u => ?_⟩
  simp only [one_mul]
  refine le_trans ?_ (Real.one_le_rpow (by linarith [norm_nonneg u]) hq)
  cases k
  · exact abs_one.le
  · change |if 0 < u 0 then (1 : ℝ) else 0| ≤ 1
    split_ifs <;> norm_num

private lemma control_of_bounded {k : ℕ} {f : (Fin k → ℝ) → ℝ} (h : ℝ) (hg : Growth 0 f) :
    Control h f := by
  obtain ⟨A, hA, hbound⟩ := hg
  refine ⟨A, hA, 1, one_pos, fun u => (hbound u).trans ?_⟩
  rw [Real.rpow_zero]
  exact mul_le_mul_of_nonneg_left (Real.one_le_exp (by positivity)) hA.le

/-- Non-PL step gates give a nonconstant instance of the forward, bounded and controlled assumptions. -/
lemma step_tail_instances (h : ℝ) (_hh : 0 < h) (_hh₂ : h < 2) :
    let P : Observable Bool := ⟨stepSpec, 2, false, stepTest⟩
    Polynomial P 0 0 ∧ Polynomial P 1 0 ∧ ControlledAt P h ∧ P.spec.Forward P.D := by
  have hp := (stepGate_program (S := stepSpec) (fun _ => rfl) rfl).1
  have hm : Measurable stepTest := (measurable_step 1).comp (measurable_pi_apply 1)
  have hg : Growth 0 stepTest := by
    refine ⟨1, one_pos, fun u => ?_⟩
    unfold stepTest
    split_ifs <;> norm_num
  exact ⟨⟨hp, fun k _ => stepGate_growth k 0 le_rfl, hm, hg⟩,
    ⟨hp, fun k _ => stepGate_growth k 1 zero_le_one, hm, hg⟩,
    ⟨hp, fun k _ => control_of_bounded h (stepGate_growth k 0 le_rfl), hm, control_of_bounded h hg⟩,
    fun _ _ => rfl⟩

/-- The transposed step witness gives a genuine rectangular box instance of the hypotheses. -/
lemma transpose_tail_instance :
    Polynomial (⟨transposeSpec, 2, false, fun u => u 1⟩ : Observable Bool) 1 1 := by
  refine ⟨transpose_hyps.1, fun k _ => stepGate_growth k 1 zero_le_one,
    measurable_pi_apply 1, 1, one_pos, fun u => ?_⟩
  rw [one_mul, Real.rpow_one]
  exact (Real.norm_eq_abs (u 1) ▸ norm_le_pi_norm u 1).trans (by linarith)

#print axioms vardim_borel_stretched_balanced
#print axioms vardim_borel_stretched_forward
#print axioms vardim_borel_controlled_log_rate
#print axioms vardim_borel_bounded_rate

end TensorEngine.VardimReal.BorelTails
