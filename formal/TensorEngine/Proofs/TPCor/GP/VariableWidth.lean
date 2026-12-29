import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.VardimRate.Initial

open MeasureTheory ProbabilityTheory Matrix Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TPCor.GP.VariableWidth

open Programs VardimReal

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {T b r : ℕ}
  (I : GaussianInputs C) (S : Spec C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ)
  (cls : Fin r → C) (reader : Fin b → Fin r) (scale : Fin r → ℝ)
  (F : Fin b → (Fin (I.d + T) → ℝ) → ℝ)

abbrev Sample (N : C → ℕ) := I.Rows N × (WIdx S N → ℝ)

def coefficients (N : C → ℕ) (q : Sample I S N) :
    Matrix (Fin b) (Σ j : Fin r, Fin (N (cls j))) ℝ := fun a ji =>
  let c := cls ji.1
  let u := Fin.append (q.1 c ji.2) (history S c (I.executeWithInputs S φ N q.1 q.2 T) ji.2)
  if reader a = ji.1 then scale ji.1 * F a u / Real.sqrt (N c) else 0

def kernel : Matrix (Fin b) (Fin b) ℝ := fun a a' =>
  let j := reader a
  if j = reader a' then scale j ^ 2 * (I.encoded S φ).realLimit (fun _ => 1) (cls j)
    (I.encodedTest (cls j) (fun u => F a u * F a' u)) else 0

local notation "A" => coefficients I S φ cls reader scale F
local notation "G" => kernel I S φ cls reader scale F

theorem coefficients_measurable
    (hm : ∀ j < T, Measurable (fun u => S.σ j * φ j u)) (hF : ∀ a, Measurable (F a)) (N : C → ℕ) :
    Measurable (A N) := by
  let run (k : ℕ) (q : Sample I S N) := I.executeWithInputs S φ N q.1 q.2 k
  have hrow {k : ℕ} {g : Sample I S N → Fin k → ℕ → ℝ}
      (hg : ∀ (j : Fin k) (i : ℕ), Measurable (fun q => g q j i))
      (c : C) (i : Fin (N c)) :
      Measurable (fun q : Sample I S N => Fin.append (q.1 c i) (history S c (g q) i)) := by
    refine measurable_pi_iff.2 fun t => Fin.addCases (fun j => ?_) (fun j => ?_) t
    · simp only [Fin.append_left]
      exact (measurable_pi_apply j).comp
        ((measurable_pi_apply i).comp ((measurable_pi_apply c).comp measurable_fst))
    · simp only [Fin.append_right, history]
      by_cases hj : S.outputClass j = c
      · simpa only [if_pos hj] using hg j i
      · simp only [if_neg hj]
        exact measurable_const
  have hrun : ∀ k ≤ T, ∀ (j : Fin k) (i : ℕ), Measurable (fun q => run k q j i) := by
    intro k
    induction k with
    | zero => exact fun _ j => j.elim0
    | succ k ih =>
      intro hk j i
      have hkT : k < T := Nat.lt_of_succ_le hk
      let c := S.source (S.mat k)
      have hgate (v : Fin (N c)) : Measurable (fun q : Sample I S N =>
          S.σ k * φ k (Fin.append (q.1 c v) (history S c (run k q) v))) :=
        (hm k hkT).comp (hrow (g := run k) (ih hkT.le) c v)
      refine Fin.lastCases ?_ (fun j => ?_) j
      · simp only [run, GaussianInputs.executeWithInputs, Fin.snoc_last]
        by_cases hi : i < N (S.target (S.mat k))
        · simp only [eg, dif_pos hi, Ops.linear_apply]
          refine (Finset.measurable_sum _ fun v _ => ?_).mul_const _
          exact ((measurable_pi_apply (⟨S.mat k, ⟨i, hi⟩, v⟩ : WIdx S N)).comp
            measurable_snd).mul (hgate v)
        · simp only [eg, dif_neg hi]
          exact measurable_const
      · simpa only [run, GaussianInputs.executeWithInputs, Fin.snoc_castSucc] using ih hkT.le j i
  refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun ji => ?_
  by_cases h : reader a = ji.1
  · simp only [coefficients, if_pos h]
    exact (measurable_const.mul ((hF a).comp (hrow (g := run T) (hrun T le_rfl) (cls ji.1) ji.2))).div_const _
  · simp only [coefficients, if_neg h]
    exact measurable_const

/-- Each reader contributes a Gram block on the rows of its own class. -/
private theorem gram_eq (N : C → ℕ) (q : Sample I S N) (a a' : Fin b) :
    (A N q * (A N q).transpose) a a' =
      if reader a = reader a' then scale (reader a) ^ 2 *
        I.inputAverage S φ N (cls (reader a)) (fun u => F a u * F a' u) q else 0 := by
  classical
  rw [Matrix.mul_apply, Fintype.sum_sigma]
  simp only [Matrix.transpose_apply]
  by_cases h : reader a = reader a'
  · simp only [if_pos h]
    rw [Finset.sum_eq_single (reader a)]
    · unfold GaussianInputs.inputAverage
      rw [Finset.sum_div, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [coefficients, if_pos h.symm, if_true]
      rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg _)]
      simp only [div_eq_mul_inv]
      ring
    · intro j _ hj
      simp only [coefficients, if_neg (Ne.symm hj), zero_mul, Finset.sum_const_zero]
    · intro hj
      exact (hj (Finset.mem_univ _)).elim
  · simp only [if_neg h]
    refine Finset.sum_eq_zero fun j _ => Finset.sum_eq_zero fun i _ => ?_
    by_cases hj : reader a = j
    · have hj' : reader a' ≠ j := fun he => h (hj.trans he.symm)
      simp only [coefficients, if_neg hj', mul_zero]
    · simp only [coefficients, if_neg hj, zero_mul]

variable (hf : S.Forward T) (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (hF : ∀ a, ∃ L p, Limits.PseudoLipschitz (F a) L p)
include hf hφ hF

/-- The PL rate with Gaussian initial rows transfers its profile bounds to the full conditional covariance
    [L:3763-3786]. -/
theorem gram_profile (a a' : Fin b) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun N => I.inputLaw S N {q | ε ≤ |(A N q * (A N q).transpose) a a' - G a a'|} := by
  by_cases h : reader a = reader a'
  · let c := cls (reader a)
    let ψ (u : Fin (I.d + T) → ℝ) := F a u * F a' u
    let z := (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)
    let k := scale (reader a) ^ 2
    have hk : 0 ≤ k := sq_nonneg _
    have hpos : 0 < 1 + k := by linarith
    obtain ⟨_, _, ha⟩ := hF a
    obtain ⟨_, _, ha'⟩ := hF a'
    obtain ⟨K, hK⟩ := I.forward_rate S φ hf hφ c ψ (Programs.PseudoLipschitz.mul' ha ha')
      (ε / (1 + k)) (div_pos hε hpos) s
    refine ⟨K, fun N hn => (measure_mono ?_).trans (hK N hn)⟩
    intro q hq
    simp only [Set.mem_setOf_eq, gram_eq, kernel, if_pos h] at hq
    change ε ≤ |k * I.inputAverage S φ N c ψ q - k * z| at hq
    rw [← mul_sub, abs_mul, abs_of_nonneg hk] at hq
    change ε / (1 + k) ≤ |I.inputAverage S φ N c ψ q - z|
    apply (div_le_iff₀ hpos).2
    calc
      ε ≤ k * |I.inputAverage S φ N c ψ q - z| := hq
      _ ≤ (1 + k) * |I.inputAverage S φ N c ψ q - z| :=
        mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _)
      _ = _ := mul_comm _ _
  · refine ⟨0, fun N _ => ?_⟩
    have hempty :
        {q : Sample I S N | ε ≤ |(A N q * (A N q).transpose) a a' - G a a'|} = ∅ := by
      ext q
      simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, gram_eq, kernel, if_neg h,
        sub_self, abs_zero, not_le_of_gt hε]
    change I.inputLaw S N {q | ε ≤ |(A N q * (A N q).transpose) a a' - G a a'|} ≤ _
    rw [hempty, measure_empty]
    exact zero_le

variable (N : ℕ → C → ℕ) (hN : ∀ m c, 0 < N m c)
include hN

theorem gram_cvp (hmin : Tendsto (fun m => minDim (N m)) atTop atTop) (a a' : Fin b) :
    CvP (fun m => I.inputLaw S (N m)) (fun m q => (A (N m) q * (A (N m) q).transpose) a a') (G a a') := by
  intro ε hε
  obtain ⟨K, hK⟩ := gram_profile I S φ cls reader scale F hf hφ hF a a' hε 1
  have hinv : Tendsto (fun m => (minDim (N m) : ℝ≥0∞)⁻¹) atTop (𝓝 0) :=
    ENNReal.tendsto_inv_nat_nhds_zero.comp hmin
  have hbound : Tendsto (fun m => (K : ℝ≥0∞) * (minDim (N m) : ℝ≥0∞)⁻¹) atTop (𝓝 0) := by
    simpa only [mul_zero, Function.comp_def] using
      (ENNReal.continuousAt_const_mul (a := (K : ℝ≥0∞)) (b := 0)
        (Or.inl ENNReal.coe_ne_top)).tendsto.comp hinv
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hbound
    (Eventually.of_forall fun _ => bot_le) (Eventually.of_forall fun m => by
      simpa only [pow_one] using hK (N m) (hN m))

/-- TP1 `cor:GPConvergence` [L:538,3771,3873], PL networks and arbitrary diverging class widths. -/
theorem gp_marginal (hmin : Tendsto (fun m => minDim (N m)) atTop atTop) :
    Matrix.PosSemidef G ∧
    TendstoInDistribution (fun m (p : Sample I S (N m) × ((Σ j : Fin r, Fin (N m (cls j))) → ℝ)) =>
      A (N m) p.1 *ᵥ p.2) atTop WithLp.ofLp
      (fun m => (I.inputLaw S (N m)).prod (stdG (Σ j : Fin r, Fin (N m (cls j)))))
      (multivariateGaussian 0 G) := by
  have hg := gram_cvp I S φ cls reader scale F hf hφ hF N hN hmin
  refine ⟨CLT.gram_limit_posSemidef (fun m => A (N m)) hg, ?_⟩
  exact CLT.gaussian_matrix_clt _ _ (fun m => coefficients_measurable I S φ cls reader scale F
    (fun j hj => by
      obtain ⟨_, _, h⟩ := hφ j hj
      exact h.continuous.measurable)
    (fun a => by
      obtain ⟨_, _, h⟩ := hF a
      exact h.continuous.measurable) (N m)) _
    hg

/-- Corrected TP1 [L:3811], all kernel entries converge a.s. on summable schedules. -/
theorem kernel_ae {s : ℕ} (hs : (∑' m, ((minDim (N m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (q : ∀ m, Ω → Sample I S (N m))
    (hq : ∀ m, MeasurePreserving (q m) ν (I.inputLaw S (N m))) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun m => (A (N m) (q m ω) * (A (N m) (q m ω)).transpose) a a')
      atTop (𝓝 (G a a')) := by
  apply ae_all_iff.2
  intro a
  apply ae_all_iff.2
  intro a'
  exact ProgramsAS.ae_tendsto_of_summable (fun ε hε =>
    (gram_profile I S φ cls reader scale F hf hφ hF a a' hε s).tsum_ne_top N hN hs)
    ν q (fun m => (hq m).measurable) (fun m => (hq m).map_eq)

end TensorEngine.TPCor.GP.VariableWidth
