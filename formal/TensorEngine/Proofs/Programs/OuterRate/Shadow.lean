import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.Rate.Master

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- P74 (1), a locally PL Gaussian row average can read its own root-rate parameter. -/
theorem locPL_mean_rootRate {T : Type*} [SeminormedAddCommGroup T] {k : ℕ}
    {F : T → (Fin k → ℝ) → ℝ} {t : T} (hF : LocPL F t)
    {θ : ∀ n, Rows n k → T}
    (hθ : RootRate (fun n => Limits.weightLaw n k) fun n E => ‖θ n E - t‖) :
    RootRate (fun n => Limits.weightLaw n k) fun n E =>
      (∑ i, F (θ n E) (E i)) / n - ∫ ξ, F t ξ ∂(stdPi k) := by
  sorry

/-- P74 (7)–(8) in Gram–Schmidt coordinates, including the diagonal of the last use. -/
theorem cholesky_row_rootRate {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {m : ℕ} (c : ℕ → Fin m)
    (G : ∀ n, Ω n → ℕ → ℕ → ℝ) (S : ℕ → ℕ → ℝ) (k : ℕ)
    (hg : ∀ a ≤ k, ∀ b ≤ k, RootRate μ fun n ω => G n ω a b - S a b)
    (hz : ∀ u ≤ k, c u = c k → cholRec c S u u = 0 →
      Rate.SummableRate fun n => μ n {ω | cholRec c (G n ω) u u ≠ 0}) :
    ∀ t, RootRate μ fun n ω => cholRec c (G n ω) k t - cholRec c S k t := by
  sorry

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

abbrev parameterRate (K k : ℕ) :=
  RootRate (fun n => Limits.weightLaw n k) fun _ E =>
    ‖GenX.thetaHatG mat tr σ φ Outer.psi0 K k E - GenX.thetaStarG mat tr σ φ Outer.psi0 K k‖

/-- A single slot of the new row in the exact conditional Gaussian simulation. -/
abbrev newSlotRate (K k : ℕ) (t : Fin (k + 1)) (q : Fin 5) :=
  RootRate (fun n => Limits.weightLaw n (k + 1)) fun _ E =>
    GenX.newRowHat mat tr σ φ Outer.psi0 K k
      (GenX.thetaHatG mat tr σ φ Outer.psi0 K k (initCol E)) E t q -
    GenX.newRowStar mat tr σ φ Outer.psi0 K k
      (GenX.thetaStarG mat tr σ φ Outer.psi0 K k) t q

/-- The empirical Cholesky slots of the new resampling row use only moment-free pivots. -/
theorem momentFree_cholesky_slots (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k) :
    ∀ t, newSlotRate mat tr σ φ K k t 0 := by
  sorry

/-- P74 (4)–(7), the projected innovation and the transpose correction in empirical row coordinates. -/
theorem opposite_class_slots_rate (hφ : GenX.JointPL φ) {K k : ℕ}
    (ih : parameterRate mat tr σ φ K k) (hc : ∀ t, newSlotRate mat tr σ φ K k t 0) :
    ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q := by
  sorry

/-- P74 (7)–(8), append the parameter row including the reciprocal on reused pivots. -/
theorem momentFree_parameters_succ (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ)
    {K k : ℕ} (hk : k < K) (ih : parameterRate mat tr σ φ K k)
    (hc : ∀ t, newSlotRate mat tr σ φ K k t 0)
    (ho : ∀ t q, q = 1 ∨ q = 2 → newSlotRate mat tr σ φ K k t q) :
    parameterRate mat tr σ φ K (k + 1) := by
  sorry

/-- P74 §4, empirical parameters and their deterministic counterparts on the same innovations. -/
theorem momentFree_parameters_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    ∀ k, k ≤ K → parameterRate mat tr σ φ K k := by
  intro k
  induction k with
  | zero =>
    intro hk
    simpa only [parameterRate, GenX.thetaHatG, GenX.thetaStarG, sub_self, norm_zero] using
      (rootRate_zero (fun n => Limits.weightLaw n 0))
  | succ k ih =>
    intro hk
    have h := ih (Nat.le_of_succ_le hk)
    have hc := momentFree_cholesky_slots mat tr σ φ hφ hm hk h
    exact momentFree_parameters_succ mat tr σ φ hφ hm hk h hc
      (opposite_class_slots_rate mat tr σ φ hφ h hc)

/-- P74 §4.5, the empirical and limiting row maps use the very same Gaussian row. -/
theorem resampled_trace_of_parameterRate (hφ : GenX.JointPL φ) (K : ℕ)
    (hθ : parameterRate mat tr σ φ K K) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) := by
  classical
  let t := GenX.thetaStarG mat tr σ φ Outer.psi0 K K
  let θ (n : ℕ) (E : Rows n K) := GenX.thetaHatG mat tr σ φ Outer.psi0 K K E
  let err (n : ℕ) (E : Rows n K) := ‖θ n E - t‖
  let Z := GenX.zG mat tr σ φ K
  let gap (n : ℕ) (E : Rows n K) := traceDistance
    (fun i => Z (θ n E) (E i)) (fun i => Z t (E i))
  change RootRate (fun n => Limits.weightLaw n K) err at hθ
  -- Each simulated column uses the same innovation as its limiting column.
  have hrow (n : ℕ) (E : Rows n K) : GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E =
      fun i => Z (θ n E) (E i) := funext (GenX.resGenM_eq_rowmap mat tr σ φ Outer.psi0 K E)
  simp only [TraceRate, hrow]
  change RootRate (fun n => Limits.weightLaw n K) gap
  choose L p hL hloc using fun c : Fin K => (GenX.locPL_stGM mat tr σ φ hφ K t c 0).abs
  let w (c : Fin K) (u : Fin K → ℝ) := (L c * 2 ^ p c) * (1 + ‖u‖) ^ (p c + 1)
  let W (u : Fin K → ℝ) := ∑ c, (w c u) ^ 2
  let avg (n : ℕ) (E : Rows n K) := (∑ i, W (E i)) / n
  let b := ∫ u, W u ∂(stdPi K)
  -- The sum of squared column multipliers is a fixed Gaussian PL test.
  have hw (c : Fin K) : LocPL (fun (_ : ℝ) u => w c u) 0 :=
    (LocPL.const (L c * 2 ^ p c)).mul
      (LocPL.of_pl (Limits.pseudoLipschitz_one_add_norm_pow (p c)))
  have hW : LocPL (fun (_ : ℝ) u => W u) 0 := by
    simpa only [W, sq] using LocPL.finset_sum Finset.univ (F := fun c (_ : ℝ) u =>
      w c u * w c u) (fun c _ => (hw c).mul (hw c))
  obtain ⟨_, _, hpl⟩ := hW.pl_at
  let weightBad (n : ℕ) := {E : Rows n K | 1 ≤ |avg n E - b|}
  have hweight : Rate.SummableRate fun m => Limits.weightLaw (m + 1) K (weightBad (m + 1)) := by
    exact ne_top_of_le_ne_top (Rate.lln_rows_I Rate.rateIdeal_summableRate hpl 1 one_pos)
      (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective
        (fun n => Limits.weightLaw n K (weightBad n)))
  let C := Real.sqrt (|b| + 1)
  have hC : 0 < C := Real.sqrt_pos.2 (by positivity)
  have bound (n : ℕ) (E : Rows n K) (he : err n E < 1) (hb : E ∉ weightBad n) :
      gap n E ≤ C * err n E := by
    have havg : avg n E ≤ |b| + 1 := by
      have h := (abs_lt.mp (lt_of_not_ge (show ¬ 1 ≤ |avg n E - b| from hb))).2
      linarith [le_abs_self b]
    have hpt (c : Fin K) (u : Fin K → ℝ) :
        |Z (θ n E) u c - Z t u c| ≤ w c u * err n E := by
      have h := hloc c (θ n E) t u u he.le (by simp)
      have hbase : 1 + ‖u‖ + ‖u‖ ≤ 2 * (1 + ‖u‖) := by linarith
      calc
        _ ≤ L c * (1 + ‖u‖ + ‖u‖) ^ p c * err n E := by
          simpa only [sub_self, norm_zero, add_zero] using h
        _ ≤ L c * (2 * (1 + ‖u‖)) ^ p c * err n E := by
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (by positivity) hbase _) (hL c)) (norm_nonneg _)
        _ ≤ w c u * err n E := by
          rw [mul_pow, ← mul_assoc]
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
            (pow_le_pow_right₀ (by linarith [norm_nonneg u]) (Nat.le_succ (p c)))
            (mul_nonneg (hL c) (by positivity))) (norm_nonneg _)
    -- Sum the squared bounds before taking the square root, keeping the full parameter rate.
    apply Real.sqrt_le_iff.mpr
    refine ⟨mul_nonneg hC.le (norm_nonneg _), ?_⟩
    calc
      _ = (∑ i, ∑ c, (Z (θ n E) (E i) c - Z t (E i) c) ^ 2) / n := by
        simp only [Stab.ms, ← Finset.sum_div]
        rw [Finset.sum_comm]
      _ ≤ (∑ i, W (E i) * err n E ^ 2) / n := by
        refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
        simp only [W, Finset.sum_mul]
        refine Finset.sum_le_sum fun c _ => ?_
        simpa only [sq_abs, mul_pow] using
          pow_le_pow_left₀ (abs_nonneg _) (hpt c (E i)) 2
      _ = avg n E * err n E ^ 2 := by
        rw [← Finset.sum_mul]
        dsimp only [avg]
        ring
      _ ≤ (|b| + 1) * err n E ^ 2 := mul_le_mul_of_nonneg_right havg (sq_nonneg _)
      _ = (C * err n E) ^ 2 := by rw [mul_pow, Real.sq_sqrt (show 0 ≤ |b| + 1 by positivity)]
  -- Pay separately for leaving the local ball and for the Gaussian weight exceeding its bound.
  intro ε hε δ hδ
  let ballBad (n : ℕ) := {E : Rows n K | 1 ≤ err n E}
  have hball : Rate.SummableRate fun m => Limits.weightLaw (m + 1) K (ballBad (m + 1)) := by
    simpa only [ballBad, err, neg_add_cancel, Real.rpow_zero, one_mul,
      abs_of_nonneg (norm_nonneg _)] using hθ (1 / 2) (by norm_num) 1 one_pos
  let tail (n : ℕ) := {E : Rows n K | δ / C * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |err n E|}
  have htail : Rate.SummableRate fun m => Limits.weightLaw (m + 1) K (tail (m + 1)) :=
    hθ ε hε (δ / C) (div_pos hδ hC)
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.add (Rate.rateIdeal_summableRate.add hball hweight) htail)
  refine (measure_mono (t := ballBad (m + 1) ∪ weightBad (m + 1) ∪ tail (m + 1)) ?_).trans
    ((measure_union_le _ _).trans (add_le_add_right (measure_union_le _ _) _))
  intro E hE
  by_contra hout
  simp only [Set.mem_union, not_or] at hout
  obtain ⟨⟨h1, h2⟩, h3⟩ := hout
  have he := bound (m + 1) E (lt_of_not_ge h1) h2
  have ht : err (m + 1) E < δ / C * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
    simpa only [abs_of_nonneg (norm_nonneg _), err] using lt_of_not_ge h3
  have hlt := mul_lt_mul_of_pos_left ht hC
  rw [← mul_assoc, mul_div_cancel₀ _ hC.ne'] at hlt
  exact (not_lt_of_ge (show _ ≤ |gap (m + 1) E| from hE))
    (by simpa only [gap, traceDistance, abs_of_nonneg (Real.sqrt_nonneg _)] using he.trans_lt hlt)

/-- P74 Prop 5.2 and Lem 4.3 give the shadow coupling for TP4b Thm 4.7.2 (`thm:scalarless_vMT`). -/
theorem momentFree_resampled_trace_rate (hφ : GenX.JointPL φ) (hm : GenX.MomentFree φ) (K : ℕ) :
    TraceRate (fun n => Limits.weightLaw n K)
      (fun _ E => GenX.resGen mat tr (GenX.xM σ φ Outer.psi0) K E)
      (fun _ E i => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ Outer.psi0 K K) (E i)) :=
  resampled_trace_of_parameterRate mat tr σ φ hφ K
    (momentFree_parameters_rate mat tr σ φ hφ hm K K le_rfl)

end TensorEngine.Programs.OuterRate
