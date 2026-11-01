import TensorEngine.Proofs.VardimReal.Propagate
import TensorEngine.Proofs.Composition3.RectOpNorm

open MeasureTheory ProbabilityTheory Finset Filter

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {n N : C → ℕ}

/-- Normalized history norms in their declared classes. -/
def historySize (N : C → ℕ) {k : ℕ} (H : Fin k → ℕ → ℝ) (j : Fin k) : ℝ :=
  ‖(WithLp.toLp 2 fun i : Fin (N (S.outputClass j)) => H j i)‖ /
    Real.sqrt (N (S.outputClass j))

/-- Pseudo-Lipschitz φ/tests need the source's §2 moments and are not covered. -/
theorem input_norm_bound (hN : ∀ c, 0 < N c) {k : ℕ} (H : Fin k → ℕ → ℝ)
    {L : ℝ} (hL : 0 ≤ L)
    (hMF : ∀ μ μ' u, S.φ k μ u = S.φ k μ' u)
    (hLip : ∀ u v, |S.σ k * S.φ k 0 u - S.σ k * S.φ k 0 v| ≤ L * ∑ j, |u j - v j|) :
    ‖inputE S N H‖ / Real.sqrt (N (S.inputClass k)) ≤
      |S.σ k * S.φ k 0 0| + L * ∑ j, historySize S N H j := by
  let c := S.inputClass k
  let b := S.σ k * S.φ k 0 0
  let z : Vec (N c) := WithLp.toLp 2 fun _ => b
  let g : Fin k → Vec (N c) := fun j => WithLp.toLp 2 fun i => history S c H i j
  have hd : 0 < Real.sqrt (N c) := Real.sqrt_pos.2 (by exact_mod_cast hN c)
  have hg : ∀ j, ‖g j‖ ≤ Real.sqrt (N c) * historySize S N H j := by
    intro j
    by_cases hc : S.outputClass j = c
    · simp only [g, history, hc, ite_true, historySize]
      rw [hc, mul_div_cancel₀ _ hd.ne']
    · have hz : g j = 0 := by
        ext i
        simp [g, history, hc]
      rw [hz, norm_zero]
      exact mul_nonneg hd.le (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))
  have hf : ‖inputE S N H - z‖ ≤ L * ∑ j, ‖g j‖ := by
    apply norm_le_sum _ g hL
    intro i
    simpa only [inputE, PiLp.sub_apply, PiLp.toLp_apply, z, input,
      hMF _ 0 _, b, g, Pi.zero_apply, sub_zero, c] using hLip (history S c H i) 0
  have hz : ‖z‖ = |b| * Real.sqrt (N c) := by
    apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).1
    simp [EuclideanSpace.real_norm_sq_eq, z, mul_pow, Real.sq_sqrt, sq_abs, mul_comm]
  apply (div_le_iff₀ hd).2
  have hh : ∑ j, ‖g j‖ ≤ Real.sqrt (N c) * ∑ j, historySize S N H j := by
    simpa only [mul_sum] using sum_le_sum (fun j _ => hg j)
  have ht := norm_add_le (inputE S N H - z) z
  rw [sub_add_cancel, hz] at ht
  have hm := mul_le_mul_of_nonneg_left hh hL
  dsimp [b] at *
  nlinarith

/-- One operator event controls both executed orientations. -/
theorem next_norm_bound_event (W : WIdx S N → ℝ) {k : ℕ} (H : Fin k → ℕ → ℝ)
    {K : ℝ} (hK0 : 0 ≤ K)
    (hK : ∀ v, ‖linearE (factor S N (S.mat k)) (matrix S W (S.mat k)) v‖ ≤ K * ‖v‖) :
    ‖nextE S N W H‖ ≤ K * ‖inputE S N H‖ := by
  unfold nextE inputE Spec.outputClass Spec.inputClass
  cases ht : S.tr k
  · convert hK (WithLp.toLp 2 fun i => input S N H i) using 1
    · congr 1
      ext i
      simp [next, ht, extend, linearE]
    · rfl
  · convert transpose_operator_bound (factor S N (S.mat k)) (matrix S W (S.mat k))
      hK0 hK (WithLp.toLp 2 fun i => input S N H i) using 1
    · congr 1
      ext i
      simp [next, ht, extend]
    · rfl

/-- Bias budget for the evaluator's empty initial history. -/
def biasBudget (T : ℕ) : ℝ := ∑ j : Fin T, |S.σ j * S.φ j 0 0|

/-- Closed dimension-independent bound for the first k+1 instructions. -/
def normBudget (T : ℕ) (K L R : ℝ) (k : ℕ) : ℝ :=
  (1 + K * R * L) ^ (k + 1) * ((k + 1) * (K * R * biasBudget S T))

/-- Normalized output sizes satisfy a finite history recursion. -/
theorem execution_size_recursion {W : WIdx S N → ℝ} {T : ℕ} {K L R δ : ℝ}
    (P : PropagationAssumptions S n N W T K L R δ) {k : ℕ} (hk : k < T) :
    ‖nextE S N W (execute S N W k)‖ / Real.sqrt (N (S.outputClass k)) ≤
      K * R * L * ∑ j : Fin k,
        (‖nextE S N W (execute S N W j)‖ / Real.sqrt (N (S.outputClass j))) +
        K * R * biasBudget S T := by
  let H := execute S N W k
  let d := Real.sqrt (N (S.outputClass k))
  let b := Real.sqrt (N (S.inputClass k))
  have hd : 0 < d := Real.sqrt_pos.2 (by exact_mod_cast P.large_pos _)
  have hb : 0 < b := Real.sqrt_pos.2 (by exact_mod_cast P.large_pos _)
  have hI := input_norm_bound S P.large_pos H P.L_nonneg (P.momentFree k hk) (P.lipschitz k hk)
  have hO := next_norm_bound_event S W H P.K_nonneg (P.operator (S.mat k))
  have hh : ∀ j : Fin k, historySize S N H j =
      ‖nextE S N W (execute S N W j)‖ / Real.sqrt (N (S.outputClass j)) := by
    intro j
    unfold historySize H nextE
    rw [execute_at]
  simp only [hh] at hI
  have hB : |S.σ k * S.φ k 0 0| ≤ biasBudget S T :=
    single_le_sum (f := fun j : Fin T => |S.σ j * S.φ j 0 0|) (fun j _ => abs_nonneg _) (mem_univ (⟨k, hk⟩ : Fin T))
  have hI' := (div_le_iff₀ hb).1 hI
  have hn : 0 ≤ |S.σ k * S.φ k 0 0| + L * ∑ j : Fin k,
      ‖nextE S N W (execute S N W j)‖ / Real.sqrt (N (S.outputClass j)) :=
    add_nonneg (abs_nonneg _) (mul_nonneg P.L_nonneg
      (sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)))
  have hR := mul_le_mul_of_nonneg_left (P.aspect k hk) hn
  have hmul := mul_le_mul_of_nonneg_left (hI'.trans hR) P.K_nonneg
  apply (div_le_iff₀ hd).2
  have hKB := mul_le_mul_of_nonneg_left hB (mul_nonneg P.K_nonneg (P.R_nonneg hk))
  have hlast := mul_le_mul_of_nonneg_right hKB hd.le
  dsimp [H, d, b] at *
  nlinarith

/-- Every large executed vector has an explicit norm bound on the operator event. -/
theorem execution_norm_bound {W : WIdx S N → ℝ} {T : ℕ} {K L R δ : ℝ}
    (P : PropagationAssumptions S n N W T K L R δ) {k : ℕ} (hk : k < T) :
    ‖nextE S N W (execute S N W k)‖ / Real.sqrt (N (S.outputClass k)) ≤ normBudget S T K L R k := by
  let e := fun j => ‖nextE S N W (execute S N W j)‖ / Real.sqrt (N (S.outputClass j))
  let f := fun _ : ℕ => K * R * biasBudget S T
  have hR := P.R_nonneg hk
  have hK := P.K_nonneg
  have hB : 0 ≤ biasBudget S T := sum_nonneg fun j _ => abs_nonneg _
  have hb := sum_recursion_bound (mul_nonneg (mul_nonneg hK hR) P.L_nonneg)
    (e := e) (f := f) (fun _ _ => by
      dsimp [f]
      positivity)
    (fun j hj => by simpa only [← Fin.sum_univ_eq_sum_range] using execution_size_recursion S P hj)
    (k + 1) (Nat.succ_le_iff.2 hk)
  have he : e k ≤ ∑ j ∈ range (k + 1), e j :=
    single_le_sum (f := e) (fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))
      (mem_range.2 (Nat.lt_succ_self k))
  simpa [e, f, normBudget] using he.trans hb

/-- The shared event uses the fused factor from the original fan-in. -/
def operatorEvent (N : C → ℕ) (K : ℝ) : Set (WIdx S N → ℝ) :=
  {W | ∀ w v, ‖linearE (factor S N w) (matrix S W w) v‖ ≤ K * ‖v‖}

omit [DecidableEq C] in
private theorem raw_operator_tail (N : C → ℕ) (w : Fin S.M) :
    law S N {W | ¬ ∀ u : Fin (N (S.source w)) → ℝ,
      ∑ i, (∑ j, matrix S W w i j * u j) ^ 2 ≤
        64 * ((N (S.source w) : ℝ) + N (S.target w)) * ∑ j, u j ^ 2} ≤
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (N (S.source w) + N (S.target w))) := by
  let : MeasureSpace (WIdx S N → ℝ) := ⟨law S N⟩
  have : IsProbabilityMeasure (volume : Measure (WIdx S N → ℝ)) := by
    change IsProbabilityMeasure (law S N)
    unfold law
    infer_instance
  have hind : iIndepFun (fun q : Fin (N (S.target w)) × Fin (N (S.source w)) =>
      fun W : WIdx S N → ℝ => W ⟨w, q⟩) (law S N) := by
    apply (iIndepFun_pi (X := fun _ => id) (μ := fun _ : WIdx S N => gaussianReal 0 1)
      (fun _ => aemeasurable_id)).precomp
    intro q r he
    exact eq_of_heq (Sigma.mk.inj he).2
  have hlaw : ∀ i j, HasLaw (fun W : WIdx S N → ℝ => W ⟨w, i, j⟩) (gaussianReal 0 1) (law S N) := by
    intro i j
    exact ⟨(measurable_pi_apply _).aemeasurable,
      (measurePreserving_eval (fun _ : WIdx S N => gaussianReal 0 1) ⟨w, i, j⟩).map_eq⟩
  exact Comp3.gaussian_rect_opNorm (fun i j W => matrix S W w i j) hind hlaw

private theorem fused_operator_bound {m p : ℕ} (hm : 0 < m) (A : Fin p → Fin m → ℝ)
    (hA : ∀ u : Fin m → ℝ, ∑ i, (∑ j, A i j * u j) ^ 2 ≤
      64 * ((m : ℝ) + p) * ∑ j, u j ^ 2)
    {Q : ℝ} (hQ : (p : ℝ) / m ≤ Q) (v : Vec m) :
    ‖linearE (1 / Real.sqrt m) A v‖ ≤ (8 * Real.sqrt (1 + Q)) * ‖v‖ := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hq0 : 0 ≤ Q := (div_nonneg (Nat.cast_nonneg _) hm'.le).trans hQ
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
  have he : ‖linearE (1 / Real.sqrt m) A v‖ ^ 2 =
      (1 / (m : ℝ)) * ∑ i, (∑ j, A i j * v j) ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
    simp_rw [linearE_apply, mul_pow]
    rw [← sum_mul, div_pow, one_pow, Real.sq_sqrt hm'.le]
    ring
  rw [he, mul_pow, mul_pow, Real.sq_sqrt (by linarith), EuclideanSpace.real_norm_sq_eq]
  have h := mul_le_mul_of_nonneg_left (hA v) (show 0 ≤ 1 / (m : ℝ) by positivity)
  have hc : (1 / (m : ℝ)) * (64 * ((m : ℝ) + p)) ≤ 64 * (1 + Q) := by
    have he' : (1 / (m : ℝ)) * (64 * ((m : ℝ) + p)) = 64 * (1 + (p : ℝ) / m) := by
      field_simp
    rw [he']
    linarith
  have hh := mul_le_mul_of_nonneg_right hc (show 0 ≤ ∑ j : Fin m, v j ^ 2 from sum_nonneg fun j _ => sq_nonneg (v j))
  calc
    _ ≤ (1 / (m : ℝ)) * (64 * ((m : ℝ) + p) * ∑ j, v j ^ 2) := h
    _ = ((1 / (m : ℝ)) * (64 * ((m : ℝ) + p))) * ∑ j, v j ^ 2 := by ring
    _ ≤ _ := by simpa only [show (8 : ℝ) ^ 2 = 64 by norm_num] using hh

omit [DecidableEq C] in
/-- A bounded profile ratio gives one uniform K and the explicit finite Gaussian failure sum. -/
theorem gaussian_operator_event (N : C → ℕ) (hN : ∀ c, 0 < N c) {Q : ℝ}
    (hQ : ∀ w, (N (S.target w) : ℝ) / N (S.source w) ≤ Q) :
    law S N (operatorEvent S N (8 * Real.sqrt (1 + Q)))ᶜ ≤
      ∑ w : Fin S.M, ENNReal.ofReal ((9 * Real.exp (-8)) ^ (N (S.source w) + N (S.target w))) := by
  let bad := fun w : Fin S.M => {W : WIdx S N → ℝ | ¬ ∀ u : Fin (N (S.source w)) → ℝ,
      ∑ i, (∑ j, matrix S W w i j * u j) ^ 2 ≤
        64 * ((N (S.source w) : ℝ) + N (S.target w)) * ∑ j, u j ^ 2}
  have hs : (operatorEvent S N (8 * Real.sqrt (1 + Q)))ᶜ ⊆ ⋃ w, bad w := by
    intro W hW
    by_contra hn
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_not, bad] at hn
    apply hW
    intro w v
    exact fused_operator_bound (hN _) (matrix S W w) (hn w) (hQ w) v
  exact (measure_mono hs).trans ((measure_iUnion_fintype_le _ _).trans
    (sum_le_sum fun w _ => raw_operator_tail S N w))

omit [DecidableEq C] in
/-- Growing profiles with bounded matrix aspect ratios have operator-event probability tending to one. -/
theorem operator_event_probability (N : ℕ → C → ℕ) (hN : ∀ᶠ m in atTop, ∀ c, 0 < N m c) {Q : ℝ}
    (hQ : ∀ᶠ m in atTop, ∀ w, (N m (S.target w) : ℝ) / N m (S.source w) ≤ Q)
    (hgrowth : ∀ w, Tendsto (fun m => N m (S.source w) + N m (S.target w)) atTop atTop) :
    Tendsto (fun m => law S (N m) (operatorEvent S (N m) (8 * Real.sqrt (1 + Q)))ᶜ)
      atTop (nhds 0) := by
  have hp := tendsto_pow_atTop_nhds_zero_of_lt_one
    (show (0 : ℝ) ≤ 9 * Real.exp (-8) by positivity) Comp3.nine_exp_lt_one
  have ht : Tendsto (fun m => ∑ w : Fin S.M,
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (N m (S.source w) + N m (S.target w)))) atTop (nhds 0) := by
    have hh := tendsto_finsetSum Finset.univ (fun w (_ : w ∈ Finset.univ) =>
      ENNReal.continuous_ofReal.continuousAt.tendsto.comp (hp.comp (hgrowth w)))
    simpa using hh
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => bot_le)
  filter_upwards [hN, hQ] with m hm hqm
  exact gaussian_operator_event S (N m) hm hqm

/-- The solved norm budget bounds every nonlinear input as well as every matrix output. -/
theorem execution_input_norm_bound {W : WIdx S N → ℝ} {T : ℕ} {K L R δ : ℝ}
    (P : PropagationAssumptions S n N W T K L R δ) {k : ℕ} (hk : k < T) :
    ‖inputE S N (execute S N W k)‖ / Real.sqrt (N (S.inputClass k)) ≤
      |S.σ k * S.φ k 0 0| + L * ∑ j : Fin k, normBudget S T K L R j := by
  have hh : ∀ j : Fin k, historySize S N (execute S N W k) j ≤ normBudget S T K L R j := by
    intro j
    have he := execution_norm_bound S P (j.isLt.trans hk)
    simpa only [historySize, execute_at, nextE] using he
  exact (input_norm_bound S P.large_pos (execute S N W k) P.L_nonneg
    (P.momentFree k hk) (P.lipschitz k hk)).trans
      (add_le_add le_rfl (mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => hh j) P.L_nonneg))

omit [DecidableEq C] in
/-- Each matrix has its own exact aspect-ratio threshold under the original fused factor. -/
theorem gaussian_matrix_operator_tail (N : C → ℕ) (hN : ∀ c, 0 < N c) (w : Fin S.M) :
    law S N {W | ¬ ∀ v, ‖linearE (factor S N w) (matrix S W w) v‖ ≤
      (8 * Real.sqrt (1 + (N (S.target w) : ℝ) / N (S.source w))) * ‖v‖} ≤
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (N (S.source w) + N (S.target w))) := by
  refine le_trans ?_ (raw_operator_tail S N w)
  apply measure_mono
  intro W hW hraw
  exact hW (fun v => fused_operator_bound (hN _) (matrix S W w) hraw le_rfl v)

/-- A nonzero linear history test accompanies the strict rectangular tanh witness. -/
theorem tanh_lipschitz_test_witness :
    ∃ (P : PropagationAssumptions tanhSpec tanhSmall tanhLarge tanhWeights 2 1 1 2 (1 / 3))
      (test : (Fin 2 → ℝ) → ℝ),
      test (fun _ => 1) ≠ 0 ∧
      (∀ u v, |test u - test v| ≤ ∑ j, |u j - v j|) ∧
      0 < forcing tanhSpec P.le tanhWeights 1 2 (1 / 3) 0 := by
  obtain ⟨_, _, _, _, _, _, P, hforce, _⟩ := tanh_propagation_witness
  refine ⟨P, (fun u => ∑ j, u j), ?_, ?_, hforce⟩
  · norm_num
  · intro u v
    rw [← Finset.sum_sub_distrib]
    exact Finset.abs_sum_le_sum_abs _ _

omit [DecidableEq C] in
/-- The operator event is measurable despite quantifying over all adaptive inputs. -/
theorem measurableSet_operatorEvent (N : C → ℕ) (K : ℝ) : MeasurableSet (operatorEvent S N K) := by
  have hc : ∀ w v, Continuous (fun W : WIdx S N → ℝ => linearE (factor S N w) (matrix S W w) v) := by
    intro w v
    unfold linearE
    apply (PiLp.continuous_toLp 2 _).comp
    apply continuous_pi
    intro i
    simp only [Ops.linear_apply]
    apply Continuous.mul _ continuous_const
    apply continuous_finsetSum
    intro j _
    exact (continuous_apply _).mul continuous_const
  have hs : operatorEvent S N K = ⋂ w, ⋂ v, {W : WIdx S N → ℝ |
      ‖linearE (factor S N w) (matrix S W w) v‖ ≤ K * ‖v‖} := by
    ext W
    simp only [operatorEvent, Set.mem_ofPred_eq, Set.mem_iInter]
  rw [hs]
  exact (isClosed_iInter fun w => isClosed_iInter fun v =>
    isClosed_le (hc w v).norm continuous_const).measurableSet

#print axioms measurableSet_operatorEvent
#print axioms execution_input_norm_bound
#print axioms gaussian_matrix_operator_tail
#print axioms tanh_lipschitz_test_witness
#print axioms operator_event_probability
#print axioms gaussian_operator_event
#print axioms execution_norm_bound

end TensorEngine.VardimReal