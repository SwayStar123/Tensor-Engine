import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.GlobalBudget
import TensorEngine.Proofs.ProgramsModes.MeasurablePoly

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- The operator-norm recursion gives finite moments with at most polynomial width growth. -/
lemma joint_growth_coarse (h : HybridHyp P K ∅ c) (hg : GlobalProgram P K)
    (hp : IsProbabilityMeasure (P.pop K).law) (p q : ℕ) :
    let D := P.modeModel K hp
    ∃ C : ℝ, ∃ m : ℕ, ∀ n, 1 ≤ n →
      Integrable (fun W => D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q) (D.law n) ∧
      (∫ W, D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q ∂D.law n) ≤ C * (n : ℝ) ^ m := by
  let D := P.modeModel K hp
  let f (u : Row (K+L)) := (1+‖u‖)^p
  have hf : Measurable f := by
    dsimp [f]
    fun_prop
  obtain ⟨C,hC,m,hrows⟩ := global_augmented_budget hg
  obtain ⟨H,hH,hM⟩ := ProgramsModes.exists_lintegral_le_of_opGood M (m*(p*q))
  refine ⟨(C^p)^q*H,m*(p*q),fun n hn => ?_⟩
  have hmeas := (D.measurable_average hf n (packed_rows_measurable h.standing hp n)).pow_const q
  have hnonneg (W : Idx M n → ℝ) : 0 ≤ D.average f n W :=
    div_nonneg (sum_nonneg fun i _ => by
      dsimp [f]
      positivity) (Nat.cast_nonneg n)
  refine VardimReal.integrable_integral_le hmeas (fun W => pow_nonneg (hnonneg W) q) (by positivity) ?_
  refine (hM n hn _ ((C^p)^q*(n:ℝ)^(m*(p*q))) (by positivity) fun j W hW => ?_).trans_eq
    (congrArg ENNReal.ofReal (by ring))
  let t : ℝ := 8+(j:ℝ)
  have ht : 1 ≤ t := by
    dsimp [t]
    linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
  have hrow (i : Fin n) : f (D.row n W i) ≤ (C*((n:ℝ)*t)^m)^p :=
    pow_le_pow_left₀ (by positivity) (hrows n (by omega) t ht W hW i) p
  have havg : D.average f n W ≤ (C*((n:ℝ)*t)^m)^p := by
    unfold ProgramsModes.RowModel.average
    have hn' : (0:ℝ) < n := by exact_mod_cast hn
    change (∑ i, f (D.row n W i)) / (n:ℝ) ≤ _
    apply (div_le_iff₀ hn').2
    calc
      _ ≤ ∑ _ : Fin n, (C*((n:ℝ)*t)^m)^p := sum_le_sum fun i _ => hrow i
      _ = _ := by simp [mul_comm]
  calc
    _ ≤ ((C*((n:ℝ)*t)^m)^p)^q := pow_le_pow_left₀ (hnonneg W) havg q
    _ = _ := by
      change _ = ((C^p)^q*(n:ℝ)^(m*(p*q)))*t^(m*(p*q))
      simp only [mul_pow,pow_mul]
      ring

/-- The deterministic augmented norm test is admitted by parameter continuity of the exact reconstruction. -/
lemma joint_growth_envelope_admitted (h : HybridHyp P K ∅ c) (p : ℕ) :
    H1 (P.reducedLaw K) (P.pop K).θ
      (P.comp c (fun x => (1 + ‖Fin.append x.1 x.2‖) ^ p)) := by
  cases p with
  | zero =>
    simp only [pow_zero]
    change H1 (P.reducedLaw K) (P.pop K).θ (fun _ => 1)
    exact h1_const _ _ _
  | succ p => exact packed_pseudoLipschitz_comp h (Limits.pseudoLipschitz_one_add_norm_pow p)

/-- Tail truncation upgrades coarse growth and every-order concentration to the shared moment property. -/
lemma joint_growth_upgrade (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law) (p : ℕ)
    (hcoarse : ∀ q : ℕ,
      let D := P.modeModel K hp
      ∃ C : ℝ, ∃ m : ℕ, ∀ n, 1 ≤ n →
        Integrable (fun W => D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q) (D.law n) ∧
        (∫ W, D.average (fun u => (1 + ‖u‖) ^ p) n W ^ q ∂D.law n) ≤ C * (n : ℝ) ^ m)
    (hr : TestRate (k := K) P (fun _ => Set.univ) (fun x => (1 + ‖Fin.append x.1 x.2‖) ^ p)) :
    (P.modeModel K hp).PolyRowMoments p := by
  let D := P.modeModel K hp
  let f (u : Row (K+L)) := (1 + ‖u‖) ^ p
  let Y := D.average f
  let z := D.expectation f
  have hf : Measurable f := by
    dsimp [f]
    fun_prop
  have hY (n : ℕ) : Measurable (Y n) := D.measurable_average hf n (packed_rows_measurable h hp n)
  have hY0 (n : ℕ) (W : Idx M n → ℝ) : 0 ≤ Y n W := by
    unfold Y ProgramsModes.RowModel.average
    refine div_nonneg (sum_nonneg fun j _ => ?_) (Nat.cast_nonneg n)
    dsimp [f]
    positivity
  have hint (q n : ℕ) (hn : 1 ≤ n) : Integrable (fun W => Y n W ^ q) (D.law n) := by
    obtain ⟨_, _, hb⟩ := hcoarse q
    exact (hb n hn).1
  refine ⟨?_, ?_⟩
  · intro n i
    have hn : 1 ≤ n := Nat.one_le_iff_ne_zero.2 fun hz => (hz ▸ i).elim0
    have hi := hf.comp ((measurable_pi_apply i).comp (packed_rows_measurable h hp n))
    refine ((hint 1 n hn).const_mul (n : ℝ)).mono' hi.aestronglyMeasurable (ae_of_all _ fun W => ?_)
    have hnonneg : 0 ≤ f (D.row n W i) := by
      dsimp [f]
      positivity
    rw [pow_one, Real.norm_of_nonneg hnonneg]
    change f (D.row n W i) ≤ (n : ℝ) * ((∑ j, f (D.row n W j)) / n)
    rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.2 (Nat.one_le_iff_ne_zero.mp hn))]
    refine single_le_sum (f := fun j : Fin n => f (D.row n W j)) (fun j _ => ?_) (mem_univ i)
    dsimp [f]
    positivity
  · intro q
    obtain ⟨B, b, hb⟩ := hcoarse (2*q)
    let dev (n : ℕ) := {W : Idx M n → ℝ | 1 ≤ |Y n W - z|}
    let F (x : Row K × Row L) := (1 + ‖Fin.append x.1 x.2‖)^p
    have hYeq (n : ℕ) (W : Idx M n → ℝ) : Y n W = P.stat F (P.run n K W) :=
      packed_average_eq_stat hp f n W
    have hz : z = P.center F := rfl
    obtain ⟨C, hC, htail⟩ : ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n, 1 ≤ n →
        D.law n (dev n) ≤ C / (n : ℝ≥0∞) ^ b := by
      simp only [dev, hYeq, hz, D, Program.modeModel]
      simpa only [Program.badRate, Set.univ_inter, Set.preimage_ofPred_eq, F]
        using hr 1 zero_lt_one b
    refine ⟨(|z|+1)^q + C.toReal + B, (eventually_ge_atTop 1).mono fun n hn => ⟨hint q n hn, ?_⟩⟩
    let L' := (n : ℝ)^b
    have hL : 0 < L' := pow_pos (by exact_mod_cast hn) b
    haveI := D.law_prob n
    have hd : MeasurableSet (dev n) := measurableSet_le measurable_const ((hY n).sub measurable_const).abs
    have hdev : L' * (D.law n).real (dev n) ≤ C.toReal := by
      have htop : C / (n : ℝ≥0∞)^b ≠ ∞ := ENNReal.div_ne_top hC (pow_ne_zero _ (by exact_mod_cast (Nat.one_le_iff_ne_zero.mp hn)))
      have hle := (ENNReal.toReal_le_toReal (measure_ne_top _ _) htop).2 (htail n hn)
      rw [mul_comm]
      apply (le_div_iff₀ hL).1
      simpa [Measure.real, ENNReal.toReal_div, ENNReal.toReal_pow, L'] using hle
    have hpnt (W : Idx M n → ℝ) :
        Y n W ^ q ≤ (|z|+1)^q + (dev n).indicator (fun _ => L') W + L'⁻¹ * Y n W ^ (2*q) := by
      have hy := hY0 n W
      by_cases hd' : W ∈ dev n
      · rw [Set.indicator_of_mem hd', pow_mul']
        rcases le_total (Y n W ^ q) L' with hsmall | hlarge
        · exact hsmall.trans (by
            linarith [pow_nonneg (by positivity : 0 ≤ |z|+1) q,
              mul_nonneg (inv_nonneg.mpr hL.le) (sq_nonneg (Y n W ^ q))])
        · have hr' : 1 ≤ L'⁻¹ * Y n W ^ q := by
            rw [inv_mul_eq_div]
            exact (one_le_div hL).2 hlarge
          have hsq := le_mul_of_one_le_left (pow_nonneg hy q) hr'
          nlinarith [pow_nonneg (by positivity : 0 ≤ |z|+1) q]
      · rw [Set.indicator_of_notMem hd', add_zero]
        have hsmall : |Y n W - z| < 1 := not_le.mp hd'
        have hle : Y n W ≤ |z| + 1 := by linarith [le_abs_self (Y n W - z), le_abs_self z]
        exact (pow_le_pow_left₀ hy hle q).trans (le_add_of_nonneg_right (by positivity))
    have hA : Integrable ((dev n).indicator (fun _ => L')) (D.law n) :=
      (integrable_const L').indicator hd
    have hB : Integrable (fun W => L'⁻¹ * Y n W ^ (2*q)) (D.law n) :=
      (hint (2*q) n hn).const_mul L'⁻¹
    calc
      _ ≤ ∫ W, (|z|+1)^q + (dev n).indicator (fun _ => L') W + L'⁻¹ * Y n W ^ (2*q) ∂D.law n :=
        integral_mono (hint q n hn) (((integrable_const _).add hA).add hB) hpnt
      _ = (|z|+1)^q + L' * (D.law n).real (dev n) + L'⁻¹ * (∫ W, Y n W ^ (2*q) ∂D.law n) := by
        have hC₀ : Integrable (fun _ : Idx M n → ℝ => (|z|+1)^q) (D.law n) :=
          integrable_const _
        have hs₁ := integral_add (hC₀.add hA) hB
        have hs₂ := integral_add hC₀ hA
        simp only [Pi.add_apply] at hs₁ hs₂
        rw [hs₁, hs₂, integral_const_mul, integral_const, probReal_univ, one_smul,
          integral_indicator_const L' hd, smul_eq_mul, mul_comm ((D.law n).real (dev n))]
      _ ≤ (|z|+1)^q + C.toReal + B := by
        refine add_le_add (add_le_add le_rfl hdev) ?_
        exact (mul_le_mul_of_nonneg_left (hb n hn).2 (inv_nonneg.mpr hL.le)).trans_eq
          (by
            change L'⁻¹ * (B * L') = B
            rw [mul_comm B L', inv_mul_cancel_left₀ hL.ne'])

lemma packed_norm_test_measurable (p : ℕ) :
    Measurable (fun x : Row K × Row L => (1 + ‖Fin.append x.1 x.2‖)^p) := by
  fun_prop

end TensorEngine.BorelFeedback
