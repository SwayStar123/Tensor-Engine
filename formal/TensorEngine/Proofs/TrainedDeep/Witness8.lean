/- Non-vacuity witness, part 8: a Gaussian width-n member of `zero_last_half_unstable`'s class at the engine's
   independent-end scales (branch multiplier depth^-1/2, blocks' step width^-1). `cohNet`: widths and block count
   ⌈N⌉ + 1, input and embedding 1, the blocks' first matrices N^(-1/2) Z with Z iid standard Gaussian (`layA`), their
   second matrices zero at init and stepped once by -(1/m) σ τ_lᵀ, σ the signs of the readout's Gaussian row and τ_l
   the block's active set: Adam's first step (ε = 1, learning rate 2/m) on the rank-one gradient σ τ_lᵀ
   (`cohNet_base0`). Every block reads the same normed stream u0, so its own change in the model is
   -(mean relu of N^(-1/2) Z_l u0) σ: parallel across blocks. On every event of probability at least 3/4 from
   N = 12800 on, the model's stream change is unbounded (`cohNet_unbounded`); the amplitude event `cohEvent` (every
   block's mean relu above 1/64) fails with probability at most L exp(-m / 40) (`cohEvent_compl_le`).
   The model evaluates each own change at the base stream: it drops ΔW times the relu's change through the moved
   stream, so this is a statement about the model. The executed stepped network on this witness also grows
   (numerical, `tests/test_claims_trained_deep.py`); with σ = 1, along the stream, it stays bounded while the model
   grows. The gradient is data: no loss or backward pass is formalised. -/
import TensorEngine.Proofs.TrainedDeep.HalfUnstable
import TensorEngine.Proofs.TrainedDeep.HorthGauss
import TensorEngine.Proofs.TrainedDeep.ReluTail
import TensorEngine.Proofs.TrainedDeep.Witness5

set_option linter.unusedSimpArgs false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-- The normed stream every block reads: N(1, …, 1). -/
noncomputable def u0 (N : ℝ) : Fin (n N) → ℝ := Ops.rmsnorm 1 fun _ => 1

/-- Block l's preactivation N^(-1/2) Z_a,l u0. -/
noncomputable def aPre (l : ℕ) (N : ℝ) (ω : Om N) : Fin (m N) → ℝ :=
  Ops.linear 1 (fun i j => N ^ (-(1 / 2 : ℝ)) * Za l N i j ω) (u0 N)

/-- Block l's active set. -/
noncomputable def act (l : ℕ) (N : ℝ) (ω : Om N) (j : Fin (m N)) : ℝ := if 0 < aPre l N ω j then 1 else 0

/-- The step's left factor: the signs of the readout's Gaussian row. -/
noncomputable def sg (N : ℝ) (ω : Om N) (i : Fin (n N)) : ℝ := if 0 ≤ Zo N ⟨0, Nat.one_pos⟩ i ω then 1 else -1

/-- The embedding: every entry 1, not trained. -/
def layE1 : LinLayer Om n d0 :=
  { kf := fun _ => 1, sd := fun _ => 1, W0 := fun _ _ _ _ => 1, G := fun _ _ _ _ => 0, ΔW := fun _ _ _ _ => 0 }

/-- Block l's second layer: zero at init, no grown part, the step -(1/m) σ τ_lᵀ. -/
noncomputable def layB0 (l : ℕ) : LinLayer Om n m :=
  { kf := fun _ => 1, sd := fun _ => 0, W0 := fun _ _ _ _ => 0, G := fun _ _ _ _ => 0,
    ΔW := fun N ω i j => -(1 / (m N : ℝ)) * sg N ω i * act l N ω j }

/-- The witness: `netH` with the embedding 1, zero second init matrices and their first sign step. -/
noncomputable def cohNet : PNNet Om d0 n m d3 :=
  { X0 := fun _ _ _ => 1, We := layE1, Wa := layA Hist.zero, Wb := layB0, Wo := layO Hist.zero,
    kres := fun N => N ^ (-(1 / 2 : ℝ)), eps := 1 }

variable (N : ℝ) (ω : Om N) (l : ℕ)

theorem coh_xs : cohNet.xs N ω l = fun _ => 1 := by
  rw [PNNet.xs_eq]
  funext i
  have hb : ∀ l', cohNet.b N ω l' i = 0 := fun l' => by
    simp [PNNet.b, PNNet.bb, PNNet.linAt, Ops.linear_apply, LinLayer.W0', cohNet, layB0]
  have h0 : cohNet.xs N ω 0 i = 1 := by
    show Ops.linear 1 (fun _ _ => (1 : ℝ)) (fun _ : Fin (d0 N) => (1 : ℝ)) i = 1
    rw [Ops.linear_apply]
    show (∑ _j : Fin 1, (1 : ℝ) * 1) * 1 = 1
    simp
  simp only [hb, h0, Finset.sum_const_zero, mul_zero, add_zero]

theorem coh_ss0 : cohNet.ss N ω 0 = fun _ => 0 := by
  funext i
  simp [PNNet.ss, PNNet.state, PNNet.demb, PNNet.chgAt, linChg, propSum, Ops.linear_apply, LinLayer.W0', cohNet,
    layE1]

theorem coh_f (L : ℕ) : cohNet.f L N ω = u0 N := by
  simp only [PNNet.f, coh_xs]
  rfl

theorem coh_a : cohNet.a N ω l = aPre l N ω := by
  simp only [PNNet.a, PNNet.ba, PNNet.bu, coh_xs]
  rfl

theorem coh_da (j : Fin (m N)) : cohNet.da N ω l 0 j = 0 := by
  simp [PNNet.da, PNNet.bda, PNNet.chgAt, linChg, Ops.linear_apply, cohNet, layA, Hist.zero]

/-- The witness's data: Gaussian first matrices; second matrices zero at init, no grown part, and the step
    -(1/m) σ τ_lᵀ, σ the readout row's signs and τ_l the indicator of the block's positive preactivations. -/
theorem cohNet_data (i : Fin (n N)) (j : Fin (m N)) :
    (cohNet.Wa l).W0 N j i ω = N ^ (-(1 / 2 : ℝ)) * Za l N j i ω ∧ (cohNet.Wb l).W0 N i j ω = 0 ∧
      (cohNet.Wb l).G N ω i j = 0 ∧
      (cohNet.Wb l).ΔW N ω i j = -(1 / (m N : ℝ)) * (if 0 ≤ Zo N ⟨0, Nat.one_pos⟩ i ω then 1 else -1)
        * (if 0 < cohNet.a N ω l j then 1 else 0) := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  rw [coh_a]
  rfl

theorem sg_sq (i : Fin (n N)) : sg N ω i ^ 2 = 1 := by
  unfold sg
  split_ifs <;> norm_num

theorem ms_sg : ms (n N) (sg N ω) = 1 := by
  have h : (n N : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.succ_ne_zero _)
  simp [ms, Ops.meanSquare_eq, sg_sq, h]

theorem measurable_sg (i : Fin (n N)) : Measurable fun ω : Om N => sg N ω i :=
  Measurable.ite (measurableSet_le measurable_const (measurable_Zo N _ i)) measurable_const measurable_const

/-- Block l's amplitude: the mean relu of its preactivation. -/
noncomputable def amp : ℝ := 1 / (m N : ℝ) * ∑ j, Ops.relu (aPre l N ω j)

theorem coh_amp : 1 / (m N : ℝ) * (cohNet.Wb l).kf N
    * ∑ j, act l N ω j * Ops.relu (cohNet.a N ω l j + cohNet.da N ω l 0 j) = amp N ω l := by
  have e : ∀ j, act l N ω j * Ops.relu (aPre l N ω j) = Ops.relu (aPre l N ω j) := fun j => by
    unfold act Ops.relu
    split_ifs with h
    · rw [one_mul]
    · rw [max_eq_right (not_lt.1 h), mul_zero]
  simp only [coh_a, coh_da, add_zero, e, amp]
  show 1 / (m N : ℝ) * 1 * _ = _
  rw [mul_one]

theorem n_ne (N : ℝ) : (n N : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.succ_ne_zero _)

theorem u0_apply (i : Fin (n N)) : u0 N i = 1 / Real.sqrt 2 := by
  have e : Ops.meanSquare (n N) (fun _ => (1 : ℝ)) = 1 := by
    rw [Ops.meanSquare_eq]
    simp [n_ne N]
  rw [u0, Ops.rmsnorm_apply, e]
  norm_num

theorem sumSq_u0 : Ops.sumSq (n N) (u0 N) = (n N : ℝ) / 2 := by
  rw [Ops.sumSq_eq]
  simp only [u0_apply, div_pow, one_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

theorem measurable_aPre (j : Fin (m N)) : Measurable fun ω : Om N => aPre l N ω j := by
  simp only [aPre, Ops.linear_apply]
  exact (Finset.measurable_sum _ fun i _ =>
    (measurable_const.mul (measurable_Za l N j i)).mul measurable_const).mul measurable_const

theorem measurable_amp : Measurable fun ω : Om N => amp N ω l := by
  unfold amp Ops.relu
  exact measurable_const.mul (Finset.measurable_sum _ fun j _ => (measurable_aPre N l j).max measurable_const)

theorem relu_mul_of_nonneg {s : ℝ} (hs : 0 ≤ s) (x : ℝ) : Ops.relu (s * x) = s * Ops.relu x := by
  unfold Ops.relu
  rcases le_total x 0 with h | h
  · rw [max_eq_right h, max_eq_right (mul_nonpos_of_nonneg_of_nonpos hs h), mul_zero]
  · rw [max_eq_left h, max_eq_left (mul_nonneg hs h)]

variable {N} {l}

/-- **A block's mean relu is rarely small**: P(amp_l ≤ 1/64) ≤ exp(-m / 40) (Z_l u0 is |u0| g, `act_law`; the
    lower tail of the mean relu, `stdPi_relu_tail`). -/
theorem amp_tail (hN : 1 ≤ N) (hl : l < Lb N) :
    (volume : Measure (Om N)).real {ω | amp N ω l ≤ 1 / 64} ≤ Real.exp (-((m N : ℝ) / 40)) := by
  classical
  have hN0 : (0 : ℝ) < N := by linarith
  let e : Fin (m N) × Fin (n N) → Idx N := fun q => Sum.inr (Sum.inl (⟨l, hl⟩, q.1, q.2))
  have he : Function.Injective e := fun q q' h => by
    simp only [e, Sum.inr.injEq, Sum.inl.injEq, Prod.mk.injEq] at h
    exact Prod.ext h.2.1 h.2.2
  let R : Om N → Fin (m N) × Fin (n N) → ℝ := fun ω q => ω (e q)
  have hR : Measurable R := measurable_pi_iff.2 fun q => measurable_pi_apply (e q)
  have hG : HasLaw R (gaussPi (Fin (m N) × Fin (n N))) volume :=
    hasLaw_gaussPi_restrict (Z := fun ω : Om N => ω) ⟨aemeasurable_id, Measure.map_id⟩ he
  let T : (Fin (m N) × Fin (n N) → ℝ) → Fin (m N) → ℝ := fun G j => ∑ i, G (j, i) * u0 N i
  have hT : Measurable T := measurable_pi_iff.2 fun j =>
    Finset.measurable_sum _ fun i _ => (measurable_pi_apply (j, i)).mul measurable_const
  set c : ℝ := Real.sqrt (Ops.sumSq (n N) (u0 N)) with hc
  set s : ℝ := N ^ (-(1 / 2 : ℝ)) * c with hs
  have hr0 : 0 ≤ N ^ (-(1 / 2 : ℝ)) := Real.rpow_nonneg hN0.le _
  have hs0 : 0 ≤ s := mul_nonneg hr0 (Real.sqrt_nonneg _)
  have hs2 : 1 / 2 ≤ s ^ 2 := by
    have e1 : (N ^ (-(1 / 2 : ℝ))) ^ 2 = N⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hN0.le]
      norm_num [Real.rpow_neg_one]
    rw [hs, mul_pow, e1, hc, Real.sq_sqrt (by rw [sumSq_u0]; positivity), sumSq_u0]
    have hn : N ≤ (n N : ℝ) := by
      simp only [n, Nat.cast_add, Nat.cast_one]
      linarith [Nat.le_ceil N]
    rw [inv_mul_eq_div, le_div_iff₀ hN0]
    linarith
  have hsh : 1 / 2 ≤ s := by
    by_contra h
    rw [not_le] at h
    nlinarith
  set S : Set (Fin (m N) → ℝ) := {v | 1 / (m N : ℝ) * ∑ j, Ops.relu (N ^ (-(1 / 2 : ℝ)) * v j) ≤ 1 / 64} with hS
  have hSm : MeasurableSet S := by
    refine measurableSet_le ?_ measurable_const
    unfold Ops.relu
    exact measurable_const.mul (Finset.measurable_sum _ fun j _ =>
      (measurable_const.mul (measurable_pi_apply j)).max measurable_const)
  have hpre : {ω : Om N | amp N ω l ≤ 1 / 64} = (fun ω => T (R ω)) ⁻¹' S := by
    ext ω
    simp only [Set.mem_ofPred_eq, Set.mem_preimage, hS, amp, T, R, aPre, Ops.linear_apply, e]
    have e1 : ∀ j, (∑ i, N ^ (-(1 / 2 : ℝ)) * Za l N j i ω * u0 N i) * 1
        = N ^ (-(1 / 2 : ℝ)) * ∑ i, ω (Sum.inr (Sum.inl (⟨l, hl⟩, j, i))) * u0 N i := fun j => by
      rw [mul_one, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Za_eq hl, mul_assoc]
    simp only [e1]
  have hmap : (volume : Measure (Om N)).map (fun ω => T (R ω)) = (Programs.stdPi (m N)).map fun g => c • g :=
    calc (volume : Measure (Om N)).map (fun ω => T (R ω)) = ((volume : Measure (Om N)).map R).map T :=
        (Measure.map_map hT hR).symm
      _ = (gaussPi (Fin (m N) × Fin (n N))).map T := by rw [hG.map_eq]
      _ = _ := act_law (u0 N)
  have hcm : Measurable fun g : Fin (m N) → ℝ => c • g := measurable_const_smul c
  have hm := map_measureReal_apply (μ := (volume : Measure (Om N))) (f := fun ω => T (R ω)) (hT.comp hR) hSm
  rw [hpre, ← hm, hmap, map_measureReal_apply hcm hSm]
  refine (measureReal_mono (fun g hg => ?_)).trans (stdPi_relu_tail (m N))
  have hm0 : (0 : ℝ) < m N := Nat.cast_pos.2 (Nat.succ_pos _)
  have e2 : ∀ j, Ops.relu (N ^ (-(1 / 2 : ℝ)) * (c • g) j) = s * Ops.relu (g j) := fun j => by
    rw [Pi.smul_apply, smul_eq_mul, ← mul_assoc, relu_mul_of_nonneg hs0]
  have h1 : 1 / (m N : ℝ) * ∑ j, s * Ops.relu (g j) ≤ 1 / 64 := by
    have := hg
    simp only [Set.mem_preimage, hS, Set.mem_ofPred_eq, e2] at this
    exact this
  rw [← Finset.mul_sum, one_div, inv_mul_le_iff₀ hm0] at h1
  have hsum0 : 0 ≤ ∑ j, Ops.relu (g j) := Finset.sum_nonneg fun j _ => le_max_right _ _
  show ∑ j, Ops.relu (g j) ≤ (m N : ℝ) / 32
  nlinarith

variable (N)

/-- The amplitude event: every block's mean relu is above 1/64. -/
def cohEvent : Set (Om N) := {ω | ∀ l < Lb N, 1 / 64 < amp N ω l}

theorem measurableSet_cohEvent : MeasurableSet (cohEvent N) := by
  have e : cohEvent N = ⋂ l ∈ Finset.range (Lb N), {ω | 1 / 64 < amp N ω l} := by
    ext ω
    simp [cohEvent]
  rw [e]
  exact Finset.measurableSet_biInter _ fun l _ => measurableSet_lt measurable_const (measurable_amp N l)

variable {N}

/-- **The amplitude event is likely**: P(cohEventᶜ) ≤ L exp(-m / 40), the union bound over the blocks. -/
theorem cohEvent_compl_le (hN : 1 ≤ N) :
    (volume : Measure (Om N)).real (cohEvent N)ᶜ ≤ (Lb N : ℝ) * Real.exp (-((m N : ℝ) / 40)) := by
  have e : (cohEvent N)ᶜ = ⋃ l ∈ Finset.range (Lb N), {ω | amp N ω l ≤ 1 / 64} := by
    ext ω
    simp [cohEvent]
  rw [e]
  refine (measureReal_biUnion_finset_le _ _).trans ?_
  have := Finset.sum_le_sum fun l (hl : l ∈ Finset.range (Lb N)) => amp_tail hN (Finset.mem_range.1 hl)
  simpa using this

/-- From N = 12800 on the amplitude event has probability at least 3/4. -/
theorem cohEvent_compl_le_quarter (hN : 12800 ≤ N) : (volume : Measure (Om N)).real (cohEvent N)ᶜ ≤ 1 / 4 := by
  refine (cohEvent_compl_le (by linarith)).trans ?_
  have hL : N ≤ (Lb N : ℝ) := by
    simp only [Lb, Nat.cast_add, Nat.cast_one]
    linarith [Nat.le_ceil N]
  have hm : (m N : ℝ) = Lb N := by simp [m, n, Lb]
  rw [hm]
  set x : ℝ := (Lb N : ℝ) with hx
  have hx0 : 0 < x := by linarith
  have hq := Real.quadratic_le_exp_of_nonneg (show 0 ≤ x / 40 by positivity)
  have hpos : 0 < Real.exp (x / 40) := Real.exp_pos _
  rw [Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ hpos]
  nlinarith

/-! ### the stream's change is unbounded -/

theorem coh_own (i : Fin (n N)) : cohNet.ownFam N l ω i = amp N ω l * (-sg N ω i) := by
  have h := (cohNet.own_of_zero_last (N := N) (ω := ω) (l := l) (η := 1 / (m N : ℝ)) (σ := sg N ω)
    (τ := act l N ω) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)).2
  rw [h, coh_amp]

theorem memLp_amp (l : ℕ) : MemLp (fun ω : Om N => amp N ω l) 2 := by
  classical
  have hZ : ∀ j i, MemLp (fun ω : Om N => Za l N j i ω) 2 := fun j i => by
    unfold Za
    split_ifs
    · exact memLp_coord (ι := Idx N) _
    · exact MemLp.zero
  have ha : ∀ j, MemLp (fun ω : Om N => aPre l N ω j) 2 := fun j => by
    simp only [aPre, Ops.linear_apply]
    exact (memLp_finsetSum _ fun i _ => ((hZ j i).const_mul _).mul_const _).mul_const _
  have hr : ∀ j, MemLp (fun ω : Om N => Ops.relu (aPre l N ω j)) 2 := fun j =>
    (ha j).mono (((measurable_aPre N l j).max measurable_const).aestronglyMeasurable) (ae_of_all _ fun ω => by
      rw [Real.norm_eq_abs, Real.norm_eq_abs]
      unfold Ops.relu
      rcases le_total (aPre l N ω j) 0 with h | h
      · rw [max_eq_right h, abs_zero]
        exact abs_nonneg _
      · rw [max_eq_left h])
  unfold amp
  exact (memLp_finsetSum _ fun j _ => hr j).const_mul _

/-- **The witness's stream change is unbounded on every likely event**: for measurable events E' with
    P(E'ᶜ) ≤ 1/4 from N = 12800 on (the whole space, an operator-norm event), no constant bounds E[1_E' ms s_L]. -/
theorem cohNet_unbounded {E' : ∀ N, Set (Om N)} (hE : ∀ N, MeasurableSet (E' N))
    (hP : ∀ N : ℝ, 12800 ≤ N → (volume : Measure (Om N)).real (E' N)ᶜ ≤ 1 / 4) :
    ¬ ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → EQT E' (fun N ω => cohNet.ss N ω (Lb N)) N ≤ C := by
  set E : ∀ N, Set (Om N) := fun N => E' N ∩ cohEvent N with hEdef
  have hEm : ∀ N, MeasurableSet (E N) := fun N => (hE N).inter (measurableSet_cohEvent N)
  have hreg : ∀ (F : ∀ N, Set (Om N)), (∀ N, MeasurableSet (F N)) → ∀ N : ℝ,
      PoolReg (F N) (Lb N) (cohNet.ownFam N) := fun F hF N l _ i => by
    have e : (fun ω : Om N => cohNet.ownFam N l ω i) = fun ω => amp N ω l * (-sg N ω i) :=
      funext fun ω => coh_own ω i
    rw [e]
    refine ((memLp_amp l).mono ((measurable_amp N l).mul (measurable_sg N i).neg).aestronglyMeasurable
      (ae_of_all _ fun ω => ?_)).indicator (hF N)
    have h1 : |sg N ω i| = 1 := by
      unfold sg
      split_ifs <;> norm_num
    show ‖amp N ω l * -sg N ω i‖ ≤ ‖amp N ω l‖
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_neg, h1, mul_one]
  have hprop : ∀ (F : ∀ N, Set (Om N)) (N : ℝ), PoolReg (F N) (Lb N) (cohNet.propFam N) := fun F N l _ i => by
    have e : (fun ω : Om N => cohNet.propFam N l ω i) = fun _ => 0 := funext fun ω => congrFun
      (cohNet.own_of_zero_last (N := N) (ω := ω) (l := l) (η := 1 / (m N : ℝ)) (σ := sg N ω)
        (τ := act l N ω) (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)).1 i
    rw [e]
    simp
  have hIL : ∀ (F : ∀ N, Set (Om N)), (∀ N, MeasurableSet (F N)) → ∀ N : ℝ,
      Integrable ((F N).indicator fun ω => ms (n N) (cohNet.ss N ω (Lb N))) := fun F hF N => by
    have e : ((F N).indicator fun ω => ms (n N) (cohNet.ss N ω (Lb N)))
        = (F N).indicator fun ω => ms (n N) (fun i => cohNet.ss N ω (Lb N) i - cohNet.ss N ω 0 i) := by
      simp only [coh_ss0, sub_zero]
    rw [e, ind_ss_sub]
    exact (integrable_ind_ms_sum ((hprop F N).add (hreg F hF N))).const_mul _
  have hz : ∀ (F : ∀ N, Set (Om N)) (N : ℝ), EQT F (fun N ω => cohNet.ss N ω 0) N = 0 := fun F N => by
    simp only [EQT, coh_ss0, ms_zero', Set.indicator_zero, integral_zero]
  have hmain := zero_last_half_unstable (M := cohNet) (Lb := Lb) (E := E) (η := fun N => 1 / (m N : ℝ))
    (κmin := 1 / 64) (s0 := 1 / 2) (k0 := 1) (N0 := 12800) (σ := fun N ω => sg N ω) (τ := fun N l ω => act l N ω)
    (fun N _ => hreg E hEm N) (fun N _ => hIL E hEm N)
    (fun N _ => by simp only [coh_ss0, ms_zero', Set.indicator_zero]; exact integrable_zero _ _ _)
    (fun N _ => by simp only [ms_sg]; exact (integrable_const (1 : ℝ)).indicator (hEm N))
    (fun N hN => by
      have e1 : (fun ω : Om N => ms (n N) (sg N ω)) = 1 := funext fun ω => ms_sg N ω
      rw [e1, integral_indicator_one (μ := (volume : Measure (Om N))) (hEm N)]
      have h1 := probReal_compl_eq_one_sub (μ := (volume : Measure (Om N))) (hEm N)
      have h2 : (volume : Measure (Om N)).real (E N)ᶜ
          ≤ (volume : Measure (Om N)).real (E' N)ᶜ + (volume : Measure (Om N)).real (cohEvent N)ᶜ := by
        rw [hEdef, Set.compl_inter]
        exact measureReal_union_le _ _
      have := hP N hN
      have := cohEvent_compl_le_quarter hN
      linarith)
    (by norm_num) (fun _ _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ _ => rfl) (fun _ _ _ _ _ _ _ _ => rfl)
    (by norm_num)
    (fun N _ ω hω l hl => by
      rw [coh_amp]
      exact (hω.2 l hl).le)
    one_pos
    (fun N hN => by
      have hN0 : (0 : ℝ) < N := by linarith
      have e1 : (N ^ (-(1 / 2 : ℝ))) ^ 2 = N⁻¹ := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul hN0.le]
        norm_num [Real.rpow_neg_one]
      have hL : N ≤ (Lb N : ℝ) := by
        simp only [Lb, Nat.cast_add, Nat.cast_one]
        linarith [Nat.le_ceil N]
      show (1 : ℝ) ^ 2 ≤ (N ^ (-(1 / 2 : ℝ))) ^ 2 * Lb N
      rw [e1, one_pow, inv_mul_eq_div, le_div_iff₀ hN0]
      linarith)
    (fun B => ⟨max B 12800, le_max_of_le_right (by norm_num), le_max_right _ _, by
      have : max B 12800 ≤ (Lb (max B 12800) : ℝ) := by
        simp only [Lb, Nat.cast_add, Nat.cast_one]
        linarith [Nat.le_ceil (max B 12800)]
      exact (le_max_left _ _).trans this⟩)
  rintro ⟨C, hC⟩
  refine hmain ⟨max C 0, fun N hN => ⟨?_, by rw [hz]; exact le_max_right _ _⟩⟩
  refine le_trans ?_ ((hC N hN).trans (le_max_left _ _))
  refine integral_mono (hIL E hEm N) (hIL E' hE N) fun ω => ?_
  by_cases h : ω ∈ E N
  · rw [Set.indicator_of_mem h, Set.indicator_of_mem h.1]
  · rw [Set.indicator_of_notMem h]
    exact Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) _

/-- The stream entry of the witness's quantities is not bounded by an evaluation that gives the final stream's
    accumulated change exponent 0. -/
theorem cohNet_not_changeR {E' : ∀ N, Set (Om N)} (hE : ∀ N, MeasurableSet (E' N))
    (hP : ∀ N : ℝ, 12800 ≤ N → (volume : Measure (Om N)).real (E' N)ᶜ ≤ 1 / 4) (f : Exp) (p : Option Exp) :
    ¬ ChangeR A r (cohNet.q E' Lb 7) (f, none, none, p, some Exp.one) := by
  rintro ⟨-, -, -, -, C, hC⟩
  refine cohNet_unbounded hE hP ⟨C, fun N hN => ?_⟩
  have h : EQT E' (fun N ω => cohNet.ss N ω (Lb N)) N ≤ C * N ^ (2 * val A r Exp.one) := hC N hN
  simpa using h

/-! ### the base hypotheses at the independent end's scales -/

/-- **The witness satisfies `PNBase0` with the blocks' learning-rate scale width^-1 and the branch multiplier
    depth^-1/2**: sizes, init scales, and Adam's step form (one step, ε = 1, learning rate 2/m on the second layers'
    gradient σ τ_lᵀ, 0 elsewhere). -/
theorem cohNet_base0 : PNBase0 cohNet Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1/2)) := by
  have up0 : ∀ e : Exp, Upper A r (fun N => (fun _ : ℝ => (0 : ℝ)) N ^ 2) e := fun e => ⟨0, fun N _ => by simp⟩
  have hsd : Upper A r (fun N => ((fun N : ℝ => N ^ (-(1 / 2 : ℝ))) N) ^ 2) (PreNorm.width (-1/2)) :=
    upper_rpow_sq (-(1 / 2)) _ (by rw [val_width]; push_cast; ring)
  have hso : Upper A r (fun N => ((fun N : ℝ => N ^ (-1 : ℝ)) N) ^ 2) (PreNorm.width (-1)) :=
    upper_rpow_sq (-1) _ (by rw [val_width]; push_cast; ring)
  have hmB : Upper A r (fun N => (2 / (m N : ℝ)) ^ 2) (PreNorm.width (-1)) := by
    refine ⟨4, fun N hN => ?_⟩
    have hN0 : (0 : ℝ) < N := by linarith
    have hm : N ≤ (m N : ℝ) := by
      simp only [m, n, Nat.cast_add, Nat.cast_one]
      linarith [Nat.le_ceil N]
    have e1 : N ^ (2 * val A r (PreNorm.width (-1))) = (N ^ 2)⁻¹ := by
      rw [val_width]
      push_cast
      rw [show (2 : ℝ) * -1 = -(2 : ℝ) by ring, Real.rpow_neg hN0.le]
      norm_num
    show (2 / (m N : ℝ)) ^ 2 ≤ 4 * N ^ (2 * val A r (PreNorm.width (-1)))
    rw [e1, div_pow, div_eq_mul_inv]
    have := inv_anti₀ (by positivity : (0 : ℝ) < N ^ 2) (pow_le_pow_left₀ hN0.le hm 2)
    linarith
  have hadam : PNAdam cohNet A r (PreNorm.width (-1)) := by
    refine ⟨0, 1 / 2, 1, 1, fun _ _ => 0, fun _ _ => 0, fun _ N => 2 / (m N : ℝ), fun _ _ => 0, fun _ => 0,
      fun _ => 0, fun N => 2 / (m N : ℝ), fun _ => 0, le_rfl, by norm_num, by norm_num, by norm_num, zero_le_one,
      le_rfl,
      fun s _ _ N => ⟨by simp, by simp, by rw [abs_of_nonneg (by positivity)], by simp⟩,
      adamStep_zero layE1 (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _ _ _,
      fun l => adamStep_zero (layA Hist.zero l) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _ _ _,
      fun l => ⟨fun N ω i j _ => sg N ω i * act l N ω j, fun N ω i j => ?_, fun N ω i j => by simp [cohNet, layB0]⟩,
      adamStep_zero (layO Hist.zero) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _ _ _, up0 _, up0 _, hmB, up0 _⟩
    rw [adamDir_frozen le_rfl (by norm_num) (by norm_num) (by norm_num) le_rfl]
    show -(1 / (m N : ℝ)) * sg N ω i * act l N ω j = _
    unfold sg act
    split_ifs <;> norm_num
  have hf : ∀ N : ℝ, (fun ω : Om N => fun j => cohNet.f (Lb N) N ω j) = fun _ => u0 N := fun N =>
    funext fun ω => coh_f N ω (Lb N)
  exact
    { pos := fun N => by simp [d0, n, m, d3, Lb]
      hd0 := theta_d0, hn := theta_n, hm := theta_m, hd3 := theta_d3, hL := theta_L
      blkA := fun l => ⟨rfl, rfl⟩, blkB := fun l => ⟨rfl, rfl⟩
      kE := upper_const_sq 1, kA := upper_const_sq 1, kB := upper_const_sq 1, kO := upper_const_sq 1
      sE := upper_const_sq 1, sA := hsd, sB := (up0 _), sO := hso
      kres := upper_kres_half
      heps := one_pos
      hX := ⟨1, fun N ω => by simp [ms, Ops.meanSquare_eq, cohNet, d0]⟩
      adam := hadam
      hWo2 := (netH_base0).hWo2
      horthO := (netH_base0).horthO
      hsdO := (netH_base0).hsdO
      hindO := fun N i => by
        rw [hf N]
        exact indepFun_const_right _ _
      hfm := fun N j => by
        simp only [coh_f]
        exact aestronglyMeasurable_const }

end TensorEngine.Rules.TrainedDeep.Witness
