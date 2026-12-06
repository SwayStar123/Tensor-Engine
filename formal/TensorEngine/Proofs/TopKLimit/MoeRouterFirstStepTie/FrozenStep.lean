import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Comparison
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Optimizer
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.StepData

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

open Programs

variable {B N : ℕ}

/-- At fixed selections, replace each gate by its value at tied logits and each loss
    derivative by its value at zero output. The resulting stream does not use Q.
    The actual stream differs by a vanishing RMS error; Cauchy–Schwarz handles both
    this error against the old row and the small row update against the new stream. -/
theorem frozen_step_small {act dact φ dφ ρ : ℝ → ℝ}
    (hreg : MoeReg act dact φ dφ) {K : NNReal} (hρ : LipschitzWith K ρ) (hρ0 : ρ 0 = 0)
    (dl : Fin B → ℝ → ℝ) (hdl : ∀ b, Continuous (dl b)) (xs : Fin B → Fin 2 → ℝ)
    (S : Fin B → Finset (Fin N)) (x : Fin 2 → ℝ) (e : Fin N) :
    Programs.CvP (moeLaw N) (fun n θ =>
      moeLogit act (1 / (n : ℝ)) (routerUpdate act dact φ dφ dl xs S θ ρ) x e) 0 := by
  obtain ⟨L, hL⟩ := hreg.act_lip
  obtain ⟨_, hLd⟩ := hreg.dact_lip
  obtain ⟨C, hC⟩ := hreg.dact_bdd
  have hC0 := (abs_nonneg _).trans (hC 0)
  have ha := hL.continuous.measurable
  have hd := hLd.continuous.measurable
  have hρm := hρ.continuous.measurable
  let U₀ (n) (θ : MoeW N n) := u0Grad act dact dl xs S θ
  let U₁ (n) (θ : MoeW N n) := uGrad act dact φ dφ dl xs S θ
  let Q₁ (n) (θ : MoeW N n) := qGrad act φ dφ dl xs S θ e
  let h₀ (n) (θ : MoeW N n) := streamStep act ρ (wU θ) (U₀ n θ) x
  let h₁ (n) (θ : MoeW N n) := streamStep act ρ (wU θ) (U₁ n θ) x
  let β (b : Fin B) (j : Fin N) (n) (θ : MoeW N n) :=
    routerCoeff act φ dφ (dl b) (S b) θ (xs b) j
  let α (b : Fin B) (j : Fin N) (n) (θ : MoeW N n) :=
    expertCoeff act φ (dl b) (S b) θ (xs b) j - dl b 0 * gateZero (S b) j
  have hβ (b j) : Programs.CvP (moeLaw N) (β b j) 0 :=
    (fixed_coefficients hreg (hdl b) (S b) (xs b) j).2
  have hα (b j) : Programs.CvP (moeLaw N) (α b j) 0 :=
    (fixed_coefficients hreg (hdl b) (S b) (xs b) j).1
  let V (b : Fin B) (j : Fin N) (l : Fin 2) (n) (θ : MoeW N n) (i : Fin n) :=
    backward act dact θ (xs b) j i * preFactor dact xs θ b i l
  let R (b : Fin B) (j : Fin N) (l : Fin 2) (n) (θ : MoeW N n) (i : Fin n) :=
    wQ θ j i * preFactor dact xs θ b i l
  have hpf (b : Fin B) (l : Fin 2) (n) (θ : MoeW N n) (i : Fin n) :
      |preFactor dact xs θ b i l| ≤ C * |xs b l| := by
    rw [preFactor, abs_mul]
    gcongr
    exact hC _
  have hV (b j l) : Tight (moeLaw N) (fun n θ => rms (V b j l n θ)) :=
    tight_rms_bdd_mul (mul_nonneg hC0 (abs_nonneg _)) (hpf b l)
      (backward_tight ha hd hC (xs b) j)
  have hR (b j l) : Tight (moeLaw N) (fun n θ => rms (R b j l n θ)) :=
    tight_rms_bdd_mul (mul_nonneg hC0 (abs_nonneg _)) (hpf b l) (router_row_tight j)
  have hUt (l : Fin 2) : Tight (moeLaw N) (fun n θ => rms (fun i => U₀ n θ i l)) := by
    let T (b : Fin B) (n) (θ : MoeW N n) (i : Fin n) :=
      ∑ j, (dl b 0 * gateZero (S b) j) * V b j l n θ i
    have hT (b) : Tight (moeLaw N) (fun n θ => rms (T b n θ)) :=
      tight_rms_combination (c := fun j _ _ => dl b 0 * gateZero (S b) j)
        (v := fun j => V b j l) Finset.univ (fun j _ => tight_const _) (fun j _ => hV b j l)
    simpa only [one_mul, T, V, U₀, u0Grad] using
      tight_rms_combination (v := T) Finset.univ (c := fun _ _ _ => 1)
        (fun _ _ => by simpa only [abs_one] using tight_const 1) (fun b _ => hT b)
  have hUs (l : Fin 2) :
      Programs.CvP (moeLaw N) (fun n θ => rms (fun i => U₁ n θ i l - U₀ n θ i l)) 0 := by
    have hu (n) (θ : MoeW N n) (i : Fin n) :
        U₁ n θ i l - U₀ n θ i l =
          (∑ b, ∑ j, β b j n θ * R b j l n θ i) + (∑ b, ∑ j, α b j n θ * V b j l n θ i) := by
      simp only [U₁, U₀, α, β, R, V, uGrad, u0Grad, Finset.sum_add_distrib, add_sub_assoc,
        ← Finset.sum_sub_distrib, sub_mul]
    simp_rw [hu]
    have hsR : Programs.CvP (moeLaw N)
        (fun n θ => rms (fun i => ∑ b, ∑ j, β b j n θ * R b j l n θ i)) 0 := by
      let c (bj : Fin B × Fin N) := β bj.1 bj.2
      let v (bj : Fin B × Fin N) := R bj.1 bj.2 l
      simpa only [c, v, ← Finset.univ_product_univ, Finset.sum_product] using
        small_rms_combination (c := c) (v := v) Finset.univ
          (fun bj _ => hβ bj.1 bj.2) (fun bj _ => hR bj.1 bj.2 l)
    have hsV : Programs.CvP (moeLaw N)
        (fun n θ => rms (fun i => ∑ b, ∑ j, α b j n θ * V b j l n θ i)) 0 := by
      let c (bj : Fin B × Fin N) := α bj.1 bj.2
      let v (bj : Fin B × Fin N) := V bj.1 bj.2 l
      simpa only [c, v, ← Finset.univ_product_univ, Finset.sum_product] using
        small_rms_combination (c := c) (v := v) Finset.univ
          (fun bj _ => hα bj.1 bj.2) (fun bj _ => hV bj.1 bj.2 l)
    have hs := hsR.add hsV
    rw [add_zero] at hs
    apply small_mono hs
    exact .of_forall fun _ _ => by
      rw [abs_of_nonneg (rms_nonneg _), abs_of_nonneg (add_nonneg (rms_nonneg _) (rms_nonneg _))]
      exact rms_add_le _ _
  have hQs : Programs.CvP (moeLaw N) (fun n θ => rms (Q₁ n θ)) 0 :=
    small_rms_combination (v := fun b _ θ => moeH act θ (xs b)) Finset.univ (fun b _ => hβ b e)
      (fun b _ => tight_rms (input_tight hL (xs b)))
  have hh_diff : Programs.CvP (moeLaw N) (fun n θ => rms (fun i => h₁ n θ i - h₀ n θ i)) 0 := by
    have hs (l : Fin 2) : Programs.CvP (moeLaw N)
        (fun n θ => |x l| * rms (fun i => U₁ n θ i l - U₀ n θ i l)) 0 := by
      simpa only [mul_comm] using small_mul_tight (hUs l) (tight_const |x l|) (fun _ _ => abs_nonneg _)
    have hh := small_sum Finset.univ (fun l _ => hs l)
    apply small_mono (show Programs.CvP (moeLaw N)
      (fun n θ => ((L : ℝ) * K) * ∑ l, |x l| * rms (fun i => U₁ n θ i l - U₀ n θ i l)) 0 from
        by simpa only [mul_comm] using small_mul_tight hh (tight_const ((L : ℝ) * K)) (fun _ _ => by positivity))
    exact .of_forall fun n θ => by
      rw [abs_of_nonneg (rms_nonneg _)]
      exact (rms_streamStep_sub hL hρ _ _ _ _).trans (le_abs_self _)
  have hh₀ : Tight (moeLaw N) (fun n θ => rms (h₀ n θ)) := by
    have hd₀ (n) (θ : MoeW N n) :
        streamStep act ρ (wU θ) 0 x = moeH act θ x := by
      funext i
      simp [streamStep, hρ0, moeH, moeH1, Ops.linear_apply]
    have hb (l : Fin 2) : Tight (moeLaw N)
        (fun n θ => |x l| * rms (fun i => U₀ n θ i l)) :=
      (hUt l).const_mul (abs_nonneg _)
    refine Tight.mono ?_ ((tight_rms (input_tight hL x)).add
      ((Tight.sum Finset.univ (fun l _ => hb l)).const_mul (a := (L : ℝ) * K) (by positivity)))
    refine .of_forall fun n θ => ?_
    have he : h₀ n θ = fun i => moeH act θ x i + (h₀ n θ i - moeH act θ x i) := by
      funext i; ring
    rw [he]
    apply (rms_add_le _ _).trans
    apply add_le_add (le_refl _)
    simpa only [hd₀, Pi.zero_apply, sub_zero, h₀] using
      rms_streamStep_sub hL hρ (wU θ) (U₀ n θ) 0 x
  have hh₁ : Tight (moeLaw N) (fun n θ => rms (h₁ n θ)) := by
    refine Tight.mono ?_ (hh₀.add (small_tight hh_diff))
    refine .of_forall fun n θ => ?_
    have he : h₁ n θ = fun i => h₀ n θ i + (h₁ n θ i - h₀ n θ i) := by funext i; ring
    nth_rw 1 [he]
    exact rms_add_le _ _
  let a (n) (p : Core N n) := h₀ n (p.1, 0, p.2)
  have ha₀ (n) : Measurable (a n) := by
    have hUg : Measurable (fun p : Core N n => u0Grad act dact dl xs S (p.1, 0, p.2)) := by
      refine measurable_pi_lambda fun i => measurable_pi_lambda fun l => ?_
      unfold u0Grad preFactor backward moeH2 moeH moeH1
      fun_prop
    exact measurable_streamStep (U := fun p : Core N n => p.1) ha hρm measurable_fst hUg x
  have ha_eq (n) (θ : MoeW N n) : a n (θ.1, θ.2.2) = h₀ n θ := rfl
  have ha_tight : Tight (coreLaw N) (fun n p => energy (a n p)) := by
    have hfst (n) :
        MeasurePreserving (fun θ : MoeW N n => (θ.1, θ.2.2)) (moeLaw N n) (coreLaw N n) :=
      measurePreserving_fst.comp (router_last_preserving N n)
    apply (tight_measurePreserving hfst (fun n => measurable_energy.comp (ha₀ n))).mp
    have he (n) (θ : MoeW N n) : energy (h₀ n θ) = rms (h₀ n θ) * rms (h₀ n θ) :=
      (Real.mul_self_sqrt (energy_nonneg _)).symm
    try simp only [Function.comp_apply]
    simp_rw [ha_eq, he]
    exact hh₀.mul hh₀ fun _ _ => rms_nonneg _
  have hmain : Programs.CvP (moeLaw N) (fun n θ =>
      (1 / (n : ℝ)) * ∑ i, wQ θ e i * h₀ n θ i) 0 := by
    have hs := independent_router_small (coreLaw N) ha₀ ha_tight e
    have ht := hs.transport (fun n => (router_last_preserving N n).measurable)
      (fun n => (router_last_preserving N n).map_eq)
    convert ht using 1
    funext n θ
    simp only [Ops.linear_apply, ha_eq, wQ]
    exact mul_comm _ _
  have hdiff : Programs.CvP (moeLaw N) (fun n θ =>
      (1 / (n : ℝ)) * ∑ i, wQ θ e i * (h₁ n θ i - h₀ n θ i)) 0 := by
    apply small_mono (show Programs.CvP (moeLaw N)
      (fun n θ => rms (wQ θ e) * rms (fun i => h₁ n θ i - h₀ n θ i)) 0 from
        by simpa only [mul_comm] using small_mul_tight hh_diff (router_row_tight e) (fun _ _ => rms_nonneg _))
    exact .of_forall fun n θ => by
      rw [one_div, ← div_eq_inv_mul]
      exact (abs_average_mul_le _ _).trans (le_abs_self _)
  have hrow : Programs.CvP (moeLaw N) (fun n θ =>
      (1 / (n : ℝ)) * ∑ i, (-ρ (Q₁ n θ i)) * h₁ n θ i) 0 := by
    apply small_mono (small_mul_tight hQs (hh₁.const_mul K.coe_nonneg)
      (fun _ _ => mul_nonneg K.coe_nonneg (rms_nonneg _)))
    refine .of_forall fun n θ => ?_
    rw [one_div, ← div_eq_inv_mul]
    refine (abs_average_mul_le _ _).trans ?_
    have hr : rms (fun i => -ρ (Q₁ n θ i)) ≤ (K : ℝ) * rms (Q₁ n θ) := by
      have hneg : (fun i => -ρ (Q₁ n θ i)) = fun i => (-1 : ℝ) * ρ (Q₁ n θ i) := by
        funext i; simp
      rw [hneg, rms_smul, abs_neg, abs_one, one_mul]
      exact rms_step_row hρ hρ0 (Q₁ n θ)
    calc
      _ ≤ ((K : ℝ) * rms (Q₁ n θ)) * rms (h₁ n θ) :=
        mul_le_mul_of_nonneg_right hr (rms_nonneg _)
      _ = rms (Q₁ n θ) * ((K : ℝ) * rms (h₁ n θ)) := by ring
      _ ≤ _ := le_abs_self _
  have hs := (hmain.add hdiff).add hrow
  simp only [add_zero] at hs
  apply small_mono hs
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  intro θ
  apply le_of_eq
  congr 1
  let g := moeBatchGrad act dact φ dφ (1 / (n : ℝ)) dl xs S θ
  simp only [moeLogit, routerUpdate, moeH, moeH1, Ops.linear_apply, mul_one]
  change (1 / (n : ℝ)) * (∑ i, (wQ θ e i - ρ (n * wQ g e i)) *
    streamStep act ρ (wU θ) (fun j l => n * wU g j l) x i) = _
  dsimp only [g]
  simp_rw [qGrad_eq act dact φ dφ dl xs S θ hn, uGrad_eq act dact φ dφ dl xs S θ hn]
  change (1 / (n : ℝ)) * (∑ i, (wQ θ e i - ρ (Q₁ n θ i)) * h₁ n θ i) = _
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

end TensorEngine.TopKLimit.FirstStepTie
