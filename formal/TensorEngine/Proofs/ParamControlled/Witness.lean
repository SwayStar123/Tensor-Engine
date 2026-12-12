import TensorEngine.Proofs.ParamControlled.WitnessFixed

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS NoRank

/-- The final transposed use has an external coefficient near one. -/
def externalExample : ExtSpec 1 1 :=
  ⟨transposeExample.mat, transposeExample.tr, transposeExample.σ,
    fun a x u => if a = 2 then x.2 0 * eg u 0 else 1,
    fun b x => transposeExample.ψ b x.1, transposeExample.K, fun _ => 1⟩

/-- Nonconstant parameter sequence selected from the current Gaussian matrix entry. -/
def anticipatingExample (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + Real.sin (∑ j, ω n j) / (n + 1)

/-- Use the next, independent width's draw to randomize the parameter. -/
def independentExample (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + Real.sin (ω (n+1) (0, 0, 0)) / (n + 1)

lemma independentExample_nonconstant (n : ℕ) :
    ∃ ω ω', independentExample n ω ≠ independentExample n ω' := by
  refine ⟨fun _ _ => 0, fun _ _ => Real.pi / 2, ?_⟩
  intro h
  have he := congrFun h (0 : Fin 1)
  simp only [independentExample, Real.sin_zero, zero_div, add_zero, Real.sin_pi_div_two] at he
  have hpos : (0 : ℝ) < 1 / (n + 1) := by positivity
  linarith

lemma independentExample_measurable (n : ℕ) : Measurable (independentExample n) := by
  unfold independentExample
  fun_prop

lemma independentExample_indep (n : ℕ) :
    IndepFun (independentExample n) ((productCoupling 1).weights n) (productLaw 1) := by
  let f : (Idx 1 (n+1) → ℝ) → Fin 1 → ℝ :=
    fun x _ => 1 + Real.sin (x (0, 0, 0)) / (n + 1)
  have hi := (iIndepFun_infinitePi (P := matsLaw 1) (X := fun _ x => x)
    (fun _ => measurable_id)).indepFun (Nat.succ_ne_self n)
  exact hi.comp (show Measurable f by dsimp [f]; fun_prop) measurable_id

lemma independentExample_bound (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) :
    ‖independentExample n ω - externalExample.center‖ ≤ (1 : ℝ) / (n + 1) := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  change ‖1 + Real.sin (ω (n+1) (0, 0, 0)) / (n + 1) - 1‖ ≤ _
  rw [add_sub_cancel_left, Real.norm_eq_abs, abs_div, abs_of_pos (by positivity : (0 : ℝ) < n + 1)]
  exact div_le_div_of_nonneg_right (abs_le.2 ⟨Real.neg_one_le_sin _, Real.sin_le_one _⟩) (by positivity)

lemma independentExample_as :
    ConvergesAS (productLaw 1) independentExample externalExample.center := by
  exact ae_of_all _ fun ω => tendsto_iff_norm_sub_tendsto_zero.mpr
    (tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
      tendsto_one_div_add_atTop_nhds_zero_nat (fun _ => norm_nonneg _) (fun n => independentExample_bound n ω))

lemma independentExample_rate (I : (ℕ → ENNReal) → Prop) (hI : RateIdeal I 2) :
    ParamCvI I (productLaw 1) independentExample externalExample.center := by
  intro ε hε
  refine hI.mono_eventually (b := fun _ => 0) (fun _ => (measure_mono (Set.subset_univ _)).trans_eq measure_univ) ?_ hI.zero
  · filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually_lt_const hε]
      with n hn
    have hz : {ω | ε ≤ ‖independentExample n ω - externalExample.center‖} = ∅ :=
      Set.eq_empty_iff_forall_notMem.mpr fun ω hω =>
        (not_lt_of_ge hω) ((independentExample_bound n ω).trans_lt hn)
    rw [hz, measure_empty]

lemma externalExample_no_rank_failure (θ : Fin 1 → ℝ) (n : ℕ) (W : Idx 1 n → ℝ) :
    W ∉ externalExample.badRank θ externalExample.K n := by
  rintro ⟨a, ha, hl, hz, hp⟩
  change a < 3 at ha
  interval_cases a
  · have h0 : externalExample.limit.pivotStar 0 = 1 := by
      change cholRec _ _ 0 0 = 1
      rw [cholRec_diag]
      norm_num [gramG, inpM, externalExample, ExtSpec.atParam, transposeExample]
    rw [h0] at hz
    norm_num at hz
  · apply hp
    refine empPivot_eq_zero_of_rel _ _ _ _ _ W (fun _ => 1) fun j => ?_
    simp [xin, xM, externalExample, ExtSpec.atParam, transposeExample, cls]
  · obtain ⟨j, hj, _⟩ := hl
    have hj' := Finset.mem_Ioo.mp hj
    change 2 < j ∧ j < 3 at hj'
    omega

lemma independentExample_eventualRank :
    EventualRank externalExample (productCoupling 1) independentExample :=
  ae_of_all _ fun ω => Eventually.of_forall fun n =>
    externalExample_no_rank_failure (independentExample n ω) n ((productCoupling 1).weights n ω)

/-- The independent parameter is always in the good-rank event, even before taking limits. -/
lemma independentExample_rank_rate (I : (ℕ → ENNReal) → Prop) (hI : RateIdeal I 2) :
    I (fun n => productLaw 1 {ω | ω n ∈ externalExample.badRank
      (independentExample n ω) externalExample.K n}) := by
  refine hI.mono (b := fun _ => 0) (fun n => ?_) hI.zero
  have hz : {ω | ω n ∈ externalExample.badRank (independentExample n ω) externalExample.K n} = ∅ :=
    Set.eq_empty_iff_forall_notMem.mpr fun ω => externalExample_no_rank_failure (independentExample n ω) n (ω n)
  rw [hz, measure_empty]

private lemma degree_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A]
    {a q d : ℕ} {f : A → (Fin a → ℝ) → ℝ} {c : A} {z : (Fin a → ℝ) → Fin a → ℝ}
    (S : Set ℕ) (hq : q = 1 ∨ q = 2) (hd : q*d = 2)
    (hR : LocalRegAt f c z) (hD : DegreeAtMost d f c) : Admissible S q f c z := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := hD
  have hexp : (d : ℝ) = 2 / (q : ℝ) := by
    have hq0 : (q : ℝ) ≠ 0 := by rcases hq with rfl | rfl <;> norm_num
    apply (eq_div_iff hq0).2
    rw [mul_comm, ← Nat.cast_mul, hd]
    norm_num
  refine ⟨hR, δ, hδ, C, 0, d, 0, hC, le_rfl, ?_, ?_⟩
  · rcases hq with rfl | rfl <;> norm_num
  intro m u hm
  classical
  have hpos (T : Set ℕ) : 0 ≤ maskedNorm T u := norm_nonneg _
  have hcoord (T : Set ℕ) (i : Fin a) (hi : (i : ℕ) ∈ T) : ‖u i‖ ≤ maskedNorm T u := by
    let v (j : Fin a) : ℝ := if (j : ℕ) ∈ T then u j else 0
    have hv : v i = u i := ite_eq_left hi
    calc
      ‖u i‖ = ‖v i‖ := congrArg norm hv.symm
      _ ≤ maskedNorm T u := norm_le_pi_norm v i
  have hs : ‖u‖ ≤ max (maskedNorm S u) (maskedNorm Sᶜ u) := by
    refine (pi_norm_le_iff_of_nonneg ((hpos S).trans (le_max_left _ _))).2 fun i => ?_
    by_cases hi : (i : ℕ) ∈ S
    · exact (hcoord S i hi).trans (le_max_left _ _)
    · exact (hcoord Sᶜ i hi).trans (le_max_right _ _)
  have hp : (1 + ‖u‖)^d ≤ (1 + maskedNorm S u)^d + (1 + maskedNorm Sᶜ u)^d := by
    rcases le_total (maskedNorm S u) (maskedNorm Sᶜ u) with h | h
    · rw [max_eq_right h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) d).trans
        (le_add_of_nonneg_left (pow_nonneg (add_nonneg zero_le_one (hpos S)) d))
    · rw [max_eq_left h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) d).trans
        (le_add_of_nonneg_right (pow_nonneg (add_nonneg zero_le_one (hpos Sᶜ)) d))
  have hz : Real.rpow (1 + maskedNorm Sᶜ u) 0 = 1 := Real.rpow_zero _
  have ht : Real.rpow (1 + maskedNorm Sᶜ u) (2 / (q : ℝ)) = (1 + maskedNorm Sᶜ u)^d := by
    rw [← hexp]
    exact Real.rpow_natCast _ _
  exact (hb m u hm).trans (mul_le_mul_of_nonneg_left
    (by rw [hz, ht, pow_zero, one_mul]; linarith) hC)

/-- A joint mixed-growth witness with an anticipative parameter and a parameter-free prefix. -/
lemma external_hypotheses :
    ExtLocal externalExample ∧
    (∀ a < externalExample.K, DegreeAtMost 1 (externalExample.φ a)
      ((fun b => externalExample.limit.mstar b), externalExample.center)) ∧
    (∀ b ≤ externalExample.K, DegreeAtMost 2 (externalExample.ψ b)
      ((fun c => externalExample.limit.mstar c), externalExample.center)) ∧
    (∀ n, Measurable (anticipatingExample n)) ∧
    ParamCvI ProbRate (productLaw 1) anticipatingExample externalExample.center ∧
    ConvergesAS (productLaw 1) anticipatingExample externalExample.center ∧
    (∀ a < externalExample.K, Admissible {0, 1} 2 (externalExample.φ a)
      ((fun b => externalExample.limit.mstar b), externalExample.center) (externalExample.limit.row a)) ∧
    (∀ b ≤ externalExample.K, Admissible {0, 1} 1 (externalExample.ψ b)
      ((fun c => externalExample.limit.mstar c), externalExample.center) (externalExample.limit.row b)) ∧
    DrivenOpp externalExample (productCoupling 1) anticipatingExample {0, 1} ∧
    PrefixFree externalExample {0, 1} := by
  let p := transposeExample
  let e := externalExample
  have hp := transpose_hypotheses.2.1
  have hlim : e.limit = p := by
    have hφ : e.limit.φ = p.φ := by
      funext a m u
      simp [e, p, externalExample, ExtSpec.atParam, transposeExample]
    change (Spec.mk p.mat p.tr p.σ e.limit.φ p.ψ p.K : Spec 1) = p
    rw [hφ] <;> rfl
  let c (a : ℕ) : (Fin a → ℝ) × (Fin 1 → ℝ) := ((fun b => e.limit.mstar b), e.center)
  have hφC (a : ℕ) : Continuous (Function.uncurry (e.φ a)) := by
    change Continuous (fun x : ((Fin a → ℝ) × (Fin 1 → ℝ)) × (Fin a → ℝ) =>
      if a = 2 then x.1.2 0 * eg x.2 0 else 1)
    by_cases ha : a = 2
    · simp only [ite_eq_left ha]
      exact ((continuous_apply _).comp (continuous_snd.comp continuous_fst)).mul
        ((continuous_eg _).comp continuous_snd)
    · simp only [ite_eq_right ha]
      exact continuous_const
  have hφD (a : ℕ) : DegreeAtMost 1 (e.φ a) (c a) := by
    refine ⟨1, one_pos, 2, by norm_num, ?_⟩
    intro x u hx
    have ht := (norm_le_pi_norm (x.2 - (c a).2) (0 : Fin 1)).trans
      ((norm_snd_le (x-c a)).trans hx)
    change ‖x.2 0 - 1‖ ≤ 1 at ht
    rw [Real.norm_eq_abs, abs_le] at ht
    have h2 : |x.2 0| ≤ 2 := by rw [abs_le]; constructor <;> linarith [ht.1, ht.2]
    by_cases ha : a = 2
    · change |(if a = 2 then x.2 0 * eg u 0 else 1)| ≤ _
      rw [if_pos ha, abs_mul, pow_one]
      calc
        _ ≤ 2 * ‖u‖ := mul_le_mul h2 (abs_eg_le_norm u 0) (abs_nonneg _) (by norm_num)
        _ ≤ _ := by linarith
    · simp only [e, externalExample, if_neg ha, abs_one, pow_one]
      linarith [norm_nonneg u]
  have hψD (b : ℕ) : DegreeAtMost 2 (e.ψ b) (c b) := by
    refine ⟨1, one_pos, 1, zero_le_one, ?_⟩
    intro x u _
    have hs := pow_le_pow_left₀ (abs_nonneg _) (abs_eg_le_norm u 0) 2
    rw [sq_abs] at hs
    have hz : e.ψ b x u = if b = 3 ∨ b = 1 then (eg u 0)^2 else 0 := by
      by_cases h : b = 3
      · simp [e, externalExample, transposeExample, h]
      · by_cases h' : b = 1
        · subst b
          simp [e, externalExample, transposeExample, ywPsi, eg, sq]
        · simp [e, externalExample, transposeExample, ywPsi, h, h']
    rw [hz, one_mul]
    by_cases h : b = 3 ∨ b = 1
    · rw [if_pos h, abs_of_nonneg (sq_nonneg _)]
      nlinarith [norm_nonneg u]
    · rw [if_neg h, abs_zero]
      positivity
  have hφR (a : ℕ) : LocalRegAt (e.φ a) (c a) (e.limit.row a) := by
    obtain ⟨δ, hδ, C, hC, hb⟩ := hφD a
    exact ⟨(hφC a).measurable, ae_of_all _ fun _ => (hφC a).continuousAt, δ, hδ, C, 1, hC, hb⟩
  have hψR (b : ℕ) (hb : b ≤ e.K) : LocalRegAt (e.ψ b) (c b) (e.limit.row b) := by
    dsimp only [c]
    rw [hlim]
    exact localRegAt_prod_ignore e.center (hp.moment b hb)
  have he : ExtLocal e :=
    ⟨fun a => (hφC a).measurable,
      fun b => ((classA_measurable_maps p hp).2 b).comp
        ((measurable_fst.comp measurable_fst).prodMk measurable_snd),
      fun a _ => hφR a, hψR⟩
  have hΘm (n : ℕ) : Measurable (anticipatingExample n) := by
    refine measurable_pi_iff.2 fun i => ?_
    exact measurable_const.add
      (((Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).comp (measurable_pi_apply n)).sin).div_const _)
  have hΘb (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) :
      ‖anticipatingExample n ω - e.center‖ ≤ 1 / ((n : ℝ)+1) := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    rw [Real.norm_eq_abs]
    change |1 + Real.sin (∑ j, ω n j) / ((n : ℝ)+1) - 1| ≤ _
    rw [add_sub_cancel_left, abs_div, abs_of_nonneg (by positivity : 0 ≤ (n : ℝ)+1)]
    exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) (by positivity)
  have hΘp : ParamCvI ProbRate (productLaw 1) anticipatingExample e.center := by
    intro ε hε
    refine rateIdeal_probRate.mono_eventually (b := fun _ => 0) (fun _ => prob_le_one) ?_ rateIdeal_probRate.zero
    filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually_lt_const hε] with n hn
    have hz : {ω | ε ≤ ‖anticipatingExample n ω - e.center‖} = ∅ :=
      Set.eq_empty_iff_forall_notMem.mpr fun ω hw => (not_lt_of_ge hw) ((hΘb n ω).trans_lt hn)
    rw [hz, measure_empty]
  have hΘas : ConvergesAS (productLaw 1) anticipatingExample e.center :=
    ae_of_all _ fun ω => tendsto_iff_norm_sub_tendsto_zero.mpr
      (tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
        tendsto_one_div_add_atTop_nhds_zero_nat (fun _ => norm_nonneg _) (fun n => hΘb n ω))
  refine ⟨he, fun a _ => hφD a, fun b _ => hψD b, hΘm, hΘp, hΘas,
    fun a _ => degree_admissible _ (Or.inr rfl) rfl (hφR a) (hφD a),
    fun b hb => degree_admissible _ (Or.inl rfl) rfl (hψR b hb) (hψD b), ?_, ?_⟩
  · intro a ha ha' t ht hc
    have ha1 : a = 1 := by
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at ha'
      omega
    have ht0 : t = 0 := by omega
    subst t
    subst a
    exfalso
    simpa [e, externalExample, transposeExample, cls, oppClass, fClass, bClass] using hc
  · intro a ha ha' b hb θ n G i
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at ha'
    have hb2 : b ≠ 2 := by omega
    simp [e, externalExample, ExtSpec.atParam, transposeExample, xin, xM, hb2]

/-- The external readout combines the coefficient with a polynomial row statistic. -/
def exampleReadout : externalExample.Test := fun x u => x.2 0 * (1 + ‖u‖^2) + x.1 (Fin.last _)

/-- The external test appearing in the deterministic, independent and anticipative instances. -/
lemma example_readout_hypotheses :
    externalExample.LocalTest exampleReadout ∧
    DegreeAtMost 2 exampleReadout ((fun b => externalExample.limit.mstar b), externalExample.center) ∧
    Admissible {0, 1} 1 exampleReadout ((fun b => externalExample.limit.mstar b), externalExample.center)
      (externalExample.limit.row externalExample.K) := by
  let c : (Fin (externalExample.K + 1) → ℝ) × (Fin 1 → ℝ) :=
    ((fun b => externalExample.limit.mstar b), externalExample.center)
  let C : ℝ := 3 + ‖c.1‖
  have hC : 0 ≤ C := by positivity
  have hgrowth (x : (Fin (externalExample.K + 1) → ℝ) × (Fin 1 → ℝ))
      (u : Fin externalExample.K → ℝ) (hx : ‖x - c‖ ≤ 1) :
      |exampleReadout x u| ≤ C * (1 + ‖u‖)^2 := by
    have hθ := (norm_le_pi_norm (x.2 - c.2) (0 : Fin 1)).trans ((norm_snd_le (x-c)).trans hx)
    change ‖x.2 0 - 1‖ ≤ 1 at hθ
    have hθ' : |x.2 0| ≤ 2 := by
      rw [Real.norm_eq_abs, abs_le] at hθ
      rw [abs_le]
      constructor <;> linarith [hθ.1, hθ.2]
    have hm : |x.1 (Fin.last _)| ≤ 1 + ‖c.1‖ := by
      rw [← Real.norm_eq_abs]
      refine (norm_le_pi_norm _ _).trans ?_
      have h := (norm_add_le (x.1 - c.1) c.1).trans
        (add_le_add ((norm_fst_le (x-c)).trans hx) le_rfl)
      simpa only [sub_add_cancel] using h
    calc
      _ ≤ |x.2 0| * (1 + ‖u‖^2) + |x.1 (Fin.last _)| := by
        unfold exampleReadout
        exact (abs_add_le (x.2 0 * (1 + ‖u‖^2)) (x.1 (Fin.last _))).trans_eq (by
          rw [abs_mul, abs_of_nonneg (show 0 ≤ 1 + ‖u‖^2 by positivity)])
      _ ≤ 2 * (1 + ‖u‖^2) + (1 + ‖c.1‖) :=
        add_le_add (mul_le_mul_of_nonneg_right hθ' (by positivity)) hm
      _ ≤ C * (1 + ‖u‖)^2 := by
        dsimp [C]
        nlinarith [norm_nonneg u, norm_nonneg c.1, mul_nonneg (norm_nonneg u) (norm_nonneg c.1),
          mul_nonneg (sq_nonneg ‖u‖) (norm_nonneg c.1)]
  have hcont : Continuous (Function.uncurry exampleReadout) := by
    change Continuous (fun x : ((Fin (externalExample.K + 1) → ℝ) × (Fin 1 → ℝ)) ×
      (Fin externalExample.K → ℝ) => x.1.2 0 * (1 + ‖x.2‖^2) + x.1.1 (Fin.last _))
    fun_prop
  have hreg : externalExample.LocalTest exampleReadout :=
    ⟨hcont.measurable, ae_of_all _ fun _ => hcont.continuousAt, 1, one_pos, C, 2, hC, hgrowth⟩
  have hdeg : DegreeAtMost 2 exampleReadout c := ⟨1, one_pos, C, hC, hgrowth⟩
  exact ⟨hreg, hdeg, degree_admissible _ (Or.inl rfl) rfl hreg hdeg⟩

/-- Borel parameter feedback that varies with the first nonconstant moment. -/
def exampleFeedback (a : ℕ) (m : Fin a → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + (eg m 1 - externalExample.limit.mstar 1) * (if 1 < a then 1 else 0)

/-- Witness for encoding the external coefficient via internal moments. -/
lemma example_feedback_hypotheses :
    (∀ a, Measurable (exampleFeedback a)) ∧
    (∀ a ≤ externalExample.K,
      ContinuousAt (exampleFeedback a) (fun b => externalExample.limit.mstar b) ∧
      exampleFeedback a (fun b => externalExample.limit.mstar b) = externalExample.center) ∧
    (externalExample.internalize exampleFeedback).rank ProbRate := by
  have hc (a : ℕ) : Continuous (exampleFeedback a) := by
    refine continuous_pi fun _ => ?_
    exact continuous_const.add (((continuous_eg 1).sub continuous_const).mul continuous_const)
  refine ⟨fun a => (hc a).measurable, fun a _ => ⟨(hc a).continuousAt, ?_⟩, ?_⟩
  · funext i
    change 1 + (eg (fun b : Fin a => externalExample.limit.mstar b) 1 - externalExample.limit.mstar 1)
      * (if 1 < a then 1 else 0) = (1 : ℝ)
    by_cases ha : 1 < a
    · have he : eg (fun b : Fin a => externalExample.limit.mstar b) 1 = externalExample.limit.mstar 1 :=
        eg_of_lt _ ⟨1, ha⟩
      rw [he, sub_self, zero_mul, add_zero]
    · rw [ite_eq_right ha, mul_zero, add_zero]
  · let q := externalExample.internalize exampleFeedback
    intro u j hu hj _ hz
    change j < 3 at hj
    have hu' : u = 0 ∨ u = 1 := by omega
    rcases hu' with rfl | rfl
    · have hzero : q.pivotStar 0 = 1 := by
        unfold Spec.pivotStar
        rw [cholRec_diag]
        simp [gramG, inpM, q, ExtSpec.internalize, ExtSpec.atParam, externalExample, transposeExample]
      exact (one_ne_zero (hzero.symm.trans hz)).elim
    · refine rateIdeal_probRate.of_eq_zero fun n => ?_
      have hzero (W : Idx 1 n → ℝ) : q.pivot n 1 W = 0 := by
        refine empPivot_eq_zero_of_rel q.mat q.tr q.σ q.φ q.ψ W (fun _ => 1) fun i => ?_
        rw [Fin.sum_univ_one]
        let G := q.rows 1 n W
        change xin (xM q.σ q.φ q.ψ) G 1 i =
          if cls q.mat q.tr 0 = cls q.mat q.tr 1 then 1 * xin (xM q.σ q.φ q.ψ) G 0 i else 0
        rw [xin_xM _ _ _ G le_rfl, xin_xM _ _ _ G (Nat.zero_le 1)]
        simp [q, cls, ExtSpec.internalize, ExtSpec.atParam, externalExample, transposeExample]
      change matsLaw 1 n {W | q.pivot n 1 W ≠ 0} = 0
      have hempty : {W : Idx 1 n → ℝ | q.pivot n 1 W ≠ 0} = ∅ :=
        Set.eq_empty_of_forall_notMem fun W hW => hW (hzero W)
      rw [hempty, measure_empty]

#print axioms independentExample_nonconstant
#print axioms independentExample_indep
#print axioms independentExample_rate
#print axioms independentExample_as
#print axioms independentExample_eventualRank
#print axioms independentExample_rank_rate

end TensorEngine.Programs.GenX.ParamControlled
