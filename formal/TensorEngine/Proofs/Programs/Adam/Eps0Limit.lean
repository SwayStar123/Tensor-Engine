/- Adam at ε = 0 has no limit in probability, while the limits for ε > 0 exist and are 0: the limits ε → 0 and
   n → ∞ do not commute.

   The test is the average of (v_0 − v_1) tanh(h2_0) over the neurons (v_t the readout weight after t steps) for tanh
   with the squared loss ℓ' = id and the muP rules of `AdamMlp.step`:
   * at ε = 0 it is η sign(f_0) ⟨|tanh h2_0|⟩_n (`eps0Avg_eq`), the sign of the output at init, which is
     almost surely nonzero (`netLawD_out0_null`) and tends to 0 at the CLT scale, times a positive average
     (`absTanh_cvp`); the iid network law is invariant under v ↦ −v and the test is odd under it, so a limit would be
     0 (`CvP.eq_zero_of_odd`), which |test| ≥ |η| L0 / 2 with probability → 1 contradicts (`eps0_no_limit_netLaw`);
   * for ε > 0 the limit exists (`adam_net_avg_limit`) and is 0 by the same oddness (`eps0_pos_limit_matsLaw`);
   * the statements for the program's arrays (`matsLaw`, `netQ`) follow by `avg_netLaw`. -/
import TensorEngine.Proofs.NetLaw.Sym
import TensorEngine.Proofs.Programs.Adam.Eps0Pos

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

/-! ### The readout flip commutes with the Adam run (ℓ' odd) -/

/-- The network with the readout weights and their first moment negated. -/
def flipV {n : ℕ} (S : Net n) : Net n := { S with v := -S.v, mv := -S.mv }

section Flip

lemma adamUpd_neg (β₁ β₂ ε : ℝ) (t : ℕ) (m w : ℝ) :
    Training.adamUpd β₁ β₂ ε t (-m) w = -Training.adamUpd β₁ β₂ ε t m w := by
  unfold Training.adamUpd
  rw [neg_div, neg_div]

variable {c : Cfg} (hdl : ∀ x, c.dl (-x) = -c.dl x) {n : ℕ}

lemma netOut_neg_v (act : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) :
    netOut act W U (-v) x0 = -netOut act W U v x0 := by
  simp [netOut, Ops.linear_apply, Finset.sum_neg_distrib]

include hdl

lemma netDelta2_neg_v (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) :
    netDelta2 c.act c.dact c.dl W U (-v) x0 = netDelta2 c.act c.dact c.dl W U v x0 := by
  funext i
  simp [netDelta2, netOut_neg_v, hdl]

lemma step_flipV (S : Net n) (t : ℕ) : step c (flipV S) t = flipV (step c S t) := by
  simp only [step, flipV, netGradU, netGradW, netGradV, netDx1, netDelta2_neg_v hdl, netOut_neg_v, hdl, Pi.neg_apply,
    neg_mul, mul_neg, ← neg_add, neg_neg, adamUpd_neg, Net.mk.injEq, true_and, and_true]
  refine ⟨funext fun i => ?_, funext fun i => ?_⟩
  · simp only [Pi.neg_apply]
    ring
  · simp only [Pi.neg_apply]

lemma run_flipV (S : Net n) (t : ℕ) : run c (flipV S) t = flipV (run c S t) := by
  induction t with
  | zero => rfl
  | succ t ih => rw [run, run, ih, step_flipV hdl]

/-- Flipping the readout of the network commutes with the run (zero moments are flipped to zero moments). -/
lemma run_flipV_networkState (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (t : ℕ) :
    run c (networkState (θ.1, θ.2.1, -θ.2.2)) t = flipV (run c (networkState θ) t) := by
  rw [← run_flipV hdl]
  simp [networkState, flipV]

/-- The test average is odd under the readout flip. -/
lemma eps0Avg_flip (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    eps0Avg c (θ.1, θ.2.1, -θ.2.2) = -eps0Avg c θ := by
  have h : ∀ i, (eps0Test fun d => stateQ c (run c (networkState (θ.1, θ.2.1, -θ.2.2)) (eps0Sel d).2)
      (eps0Sel d).1 i) = -(eps0Test fun d => stateQ c (run c (networkState θ) (eps0Sel d).2) (eps0Sel d).1 i) := by
    intro i
    simp only [run_flipV_networkState hdl]
    simp [eps0Test, eps0Sel, stateQ, flipV]
    ring
  simp only [eps0Avg, h, Finset.sum_neg_distrib, neg_div]

end Flip

/-! ### Measurability, pseudo-Lipschitz test -/

lemma continuous_eps0Test : Continuous eps0Test :=
  ((continuous_apply 0).sub (continuous_apply 1)).mul (lip_tanh.continuous.comp (continuous_apply 2))

lemma measurable_eps0Avg {c : Cfg} (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl) (n : ℕ) :
    Measurable (eps0Avg (n := n) c) :=
  (Finset.measurable_sum _ fun i _ => continuous_eps0Test.measurable.comp
    (measurable_pi_iff.2 fun d => measurable_stateQ c ha hd hl (eps0Sel d).2 (eps0Sel d).1 i)).div_const _

lemma pl_eps0Test : ∃ L, PseudoLipschitz eps0Test L 1 := by
  have hs : PseudoLipschitz (fun u : Fin 3 → ℝ => u 0 - u 1) 2 0 := by
    intro u u'
    have h0 : |u 0 - u' 0| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') 0
    have h1 : |u 1 - u' 1| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') 1
    rw [pow_zero, mul_one]
    calc |(u 0 - u 1) - (u' 0 - u' 1)| = |(u 0 - u' 0) - (u 1 - u' 1)| := by ring_nf
      _ ≤ |u 0 - u' 0| + |u 1 - u' 1| := abs_sub _ _
      _ ≤ 2 * ‖u - u'‖ := by linarith
  obtain ⟨L, hL0, hL⟩ := lip_tanh
  have ht : PseudoLipschitz (fun u : Fin 3 → ℝ => Real.tanh (u 2)) L 0 := by
    intro u u'
    have h2 : |u 2 - u' 2| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') 2
    rw [pow_zero, mul_one]
    exact (hL _ _).trans (mul_le_mul_of_nonneg_left h2 hL0)
  exact ⟨_, PseudoLipschitz.mul' hs ht⟩

/-! ### No limit at ε = 0 -/

/-- If X_n → 0 in probability then |X_n| ≥ δ cannot hold with probability tending to 1. -/
lemma CvP.false_of_ge {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {δ : ℝ} (hδ : 0 < δ) (h : CvP μ X 0)
    (hlow : Tendsto (fun n => μ n {ω | ¬ δ ≤ |X n ω|}) atTop (𝓝 0)) : False := by
  have hone : ∀ n, 1 ≤ μ n {ω | δ ≤ |X n ω - 0|} + μ n {ω | ¬ δ ≤ |X n ω|} := fun n =>
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ μ n ({ω | δ ≤ |X n ω - 0|} ∪ {ω | ¬ δ ≤ |X n ω|}) :=
          measure_mono fun ω _ => by
            by_cases hω : δ ≤ |X n ω|
            · exact Or.inl (by simpa using hω)
            · exact Or.inr hω
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto ((h δ hδ).add hlow) (Eventually.of_forall hone)
  simp at this

variable {η β₁ β₂ : ℝ}

/-- **Adam at ε = 0 has no limit in probability under the iid network law.** -/
theorem eps0_no_limit_netLaw (hη : η ≠ 0) (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (L : ℝ) :
    ¬ CvP (fun n => netLawD 2 n) (fun _ θ => eps0Avg (eps0Cfg η β₁ β₂ 0) θ) L := by
  intro h
  have hL : L = 0 := CvP.eq_zero_of_odd (fun n => measurable_eps0Avg lip_tanh.continuous.measurable
    lip_dtanh.continuous.measurable measurable_id n) (fun n θ => (θ.1, θ.2.1, -θ.2.2))
    (fun n => netLawD_flipV 2 n) (fun n θ => eps0Avg_flip (c := eps0Cfg η β₁ β₂ 0) (fun x => rfl) θ) h
  subst hL
  obtain ⟨L0, hL0, hA⟩ := absTanh_cvp
  have hnull : Tendsto (fun n => netLawD 2 n {θ | netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0 = 0}) atTop (𝓝 0) :=
    tendsto_const_nhds.congr' (by
      filter_upwards [eventually_ge_atTop 1] with n hn
      exact (netLawD_out0_null lip_tanh.continuous.measurable
        (fun x hx => Real.tanh_injective (hx.trans Real.tanh_zero.symm)) hn).symm)
  refine CvP.false_of_ge (δ := |η| * (L0 / 2)) (by positivity) h ?_
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using (hA (L0 / 2) (half_pos hL0)).add hnull) (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono fun θ hθ => ?_).trans (measure_union_le _ _))
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hθ hcon
  obtain ⟨hA', hf⟩ := hcon
  rw [eps0Avg_eq hβ₁ hβ₂, abs_mul, abs_mul] at hθ
  have hs : |(netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0).sign| = 1 := by
    rcases Real.sign_apply_eq_of_ne_zero _ hf with h | h <;> rw [h] <;> simp
  have hA2 : L0 / 2 < |absTanhAvg θ| := by
    have := (abs_lt.1 hA').1
    exact lt_of_lt_of_le (by linarith) (le_abs_self _)
  rw [hs, mul_one] at hθ
  nlinarith [abs_pos.2 hη]

/-- **The test average at ε = 0 is ±|η| L0 with the sign of the output at init**: for some L0 > 0 it differs from
    η sign(f_0) L0 by a quantity tending to 0 in probability. -/
theorem eps0_test_sign (hη : η ≠ 0) (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) :
    ∃ L0 : ℝ, 0 < L0 ∧ ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n {θ | ε ≤ |eps0Avg (eps0Cfg η β₁ β₂ 0) θ
      - η * Real.sign (netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0) * L0|}) atTop (𝓝 0) := by
  obtain ⟨L0, hL0, hA⟩ := absTanh_cvp
  refine ⟨L0, hL0, fun ε hε => ?_⟩
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hA (ε / |η|) (div_pos hε (abs_pos.2 hη)))
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => measure_mono fun θ hθ => ?_)
  simp only [Set.mem_ofPred_eq] at hθ ⊢
  rw [eps0Avg_eq hβ₁ hβ₂, mul_assoc, mul_assoc, ← mul_sub, ← mul_sub, abs_mul, abs_mul] at hθ
  have hs : |(netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0).sign| ≤ 1 := by
    rcases Real.sign_apply_eq _ with h | h | h <;> rw [h] <;> simp
  rw [div_le_iff₀ (abs_pos.2 hη)]
  nlinarith [abs_nonneg η, abs_nonneg (absTanhAvg θ - L0), abs_nonneg (netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0).sign,
    mul_nonneg (abs_nonneg η) (abs_nonneg (absTanhAvg θ - L0))]

/-- **No limit in probability at ε = 0 for the network read from the program's arrays** (`netQ` of the run from
    `init`, T = 1). -/
theorem eps0_no_limit_matsLaw (hη : η ≠ 0) (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (L : ℝ) :
    ¬ CvP (fun n => matsLaw (K 1 + 1) n)
      (fun n Ws => (∑ i, eps0Test fun d => netQ (eps0Cfg η β₁ β₂ 0) 1 Ws (eps0Sel d).1 (eps0Sel d).2 i) / n) L :=
  fun h => eps0_no_limit_netLaw hη hβ₁ hβ₂ L
    (avg_netLaw lip_tanh.continuous.measurable lip_dtanh.continuous.measurable measurable_id eps0Sel
      continuous_eps0Test h)

/-- **For every ε > 0 the test average converges in probability to 0** (the limit of `adam_net_avg_limit` is 0 by
    the readout flip). -/
theorem eps0_pos_limit_matsLaw (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) {ε : ℝ} (hε : 0 < ε) :
    CvP (fun n => matsLaw (K 1 + 1) n)
      (fun n Ws => (∑ i, eps0Test fun d => netQ (eps0Cfg η β₁ β₂ ε) 1 Ws (eps0Sel d).1 (eps0Sel d).2 i) / n) 0 := by
  obtain ⟨Lp, hLp⟩ := pl_eps0Test
  have h := adam_net_avg_limit (reg_eps0Cfg (η := η) (β₁ := β₁) hβ₂ hβ₂' hε) (T := 1) eps0Sel
    (fun d => by fin_cases d <;> simp [eps0Sel]) hLp
  have hz := CvP.eq_zero_of_odd (fun n => measurable_eps0Avg lip_tanh.continuous.measurable
    lip_dtanh.continuous.measurable measurable_id n) (fun n θ => (θ.1, θ.2.1, -θ.2.2))
    (fun n => netLawD_flipV 2 n) (fun n θ => eps0Avg_flip (c := eps0Cfg η β₁ β₂ ε) (fun x => rfl) θ)
    (avg_netLaw lip_tanh.continuous.measurable lip_dtanh.continuous.measurable measurable_id eps0Sel
      continuous_eps0Test h)
  rw [hz] at h
  exact h

/-- The same limit under the iid network law. -/
theorem eps0_pos_limit_netLaw (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) {ε : ℝ} (hε : 0 < ε) :
    CvP (fun n => netLawD 2 n) (fun _ θ => eps0Avg (eps0Cfg η β₁ β₂ ε) θ) 0 :=
  avg_netLaw lip_tanh.continuous.measurable lip_dtanh.continuous.measurable measurable_id eps0Sel
    continuous_eps0Test (eps0_pos_limit_matsLaw hβ₂ hβ₂' hε)

end TensorEngine.Programs.AdamMlp
