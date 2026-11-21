import TensorEngine.Proofs.Programs.Outer.ClipReg
import TensorEngine.Proofs.Programs.OuterRate.Sampling
import TensorEngine.Proofs.ProgramsAS.StableLip

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {d j k r : ℕ}

/-- P74 §8 and referee R2, the root-rate trace error supplies the executed coordinate envelope. -/
theorem coupled_coordinate_envelope {E : ∀ n, Ω n → Rows n j} (hm : ∀ n, Measurable (E n))
    (hlaw : ∀ n, (μ n).map (E n) = Limits.weightLaw n j)
    {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : Outer.CoordPL Φ) {R : ∀ n, Ω n → Rows n k}
    (hR : TraceRate μ R (fun n ω i => Φ (E n ω i))) :
    CompleteOrder μ 0 (fun n ω => ‖R n ω‖) := by
  sorry

private lemma mean_affine {ι : Type*} [Fintype ι] {N : ℝ}
    (hcard : (Fintype.card ι : ℝ) = N) (hN : 0 < N) (C b : ℝ) (u : ι → ℝ) :
    (∑ i, C * (b + u i)) / N = C * (b + (∑ i, u i) / N) := by
  rw [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul, hcard, mul_div_assoc, add_div, mul_div_cancel_left₀ _ hN.ne']

private lemma vstat_sub_sq_bound {n : ℕ} (hn : 0 < n) (A B : Rows n k)
    (f g : Rows r k → ℝ) (u : Fin n → ℝ) (C b : ℝ)
    (h : ∀ β : Fin r → Fin n,
      (f (fun l => A (β l)) - g (fun l => B (β l))) ^ 2 ≤ C * (b + ∑ l, u (β l))) :
    (Outer.vstat f A - Outer.vstat g B) ^ 2 ≤ C * (b + (r : ℝ) * ((∑ i, u i) / n)) := by
  let D (β : Fin r → Fin n) := f (fun l => A (β l)) - g (fun l => B (β l))
  have hcard : (Fintype.card (Fin r → Fin n) : ℝ) = (n : ℝ) ^ r := by simp [Fintype.card_fun]
  have hN : 0 < (n : ℝ) ^ r := pow_pos (Nat.cast_pos.mpr hn) r
  -- Cauchy–Schwarz on all n^r tuples bounds the squared mean by the mean square.
  have hj : (∑ β, D β) ^ 2 ≤ (n : ℝ) ^ r * ∑ β, D β ^ 2 := by
    simpa only [Finset.card_univ, hcard] using
      (sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := D))
  calc
    _ = ((∑ β, D β) / (n : ℝ) ^ r) ^ 2 := by
      rw [Outer.vstat, Outer.vstat, ← sub_div, ← Finset.sum_sub_distrib]
    _ ≤ (∑ β, D β ^ 2) / (n : ℝ) ^ r := by
      rw [div_pow, div_le_div_iff₀ (pow_pos hN 2) hN]
      nlinarith only [mul_le_mul_of_nonneg_right hj hN.le]
    _ ≤ (∑ β : Fin r → Fin n, C * (b + ∑ l, u (β l))) / (n : ℝ) ^ r :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun β _ => h β) hN.le
    _ = _ := by rw [mean_affine hcard hN, Outer.avg_sum_coord u r hn]

private lemma empirical_outer_bound {n : ℕ} (hn : 0 < n)
    {q : (Fin d → ℝ) × ((Fin k → ℝ) × Rows r k) → ℝ} {L : ℝ} {p : ℕ}
    (hq : Limits.PLn q L p) (t : Fin d → ℝ) (A B : Rows n k) {R : ℝ}
    (ht : ‖t‖ ≤ R) (hA : ‖A‖ ≤ R) (hB : ‖B‖ ≤ R) :
    Real.sqrt (Stab.ms fun i => Outer.vstat (fun w => q (t, A i, w)) A -
      Outer.vstat (fun w => q (0, B i, w)) B) ≤
      |L| * 2 ^ p * ((r : ℝ) + 1) * (1 + R) ^ p * (‖t‖ + traceDistance A B) := by
  let K := |L| * (2 * (1 + R)) ^ p
  let u (i : Fin n) := ‖A i - B i‖ ^ 2
  let m := (∑ i, u i) / n
  let err (i : Fin n) := Outer.vstat (fun w => q (t, A i, w)) A -
    Outer.vstat (fun w => q (0, B i, w)) B
  have hR := (norm_nonneg t).trans ht
  have hK : 0 ≤ K := by
    dsimp [K]
    positivity
  have hu (i : Fin n) : 0 ≤ u i := sq_nonneg _
  let args (s : Fin d → ℝ) (V : Rows n k) (i : Fin n) (β : Fin r → Fin n) :=
    (s, V i, fun l => V (β l))
  have hargs {s : Fin d → ℝ} {V : Rows n k} (hs : ‖s‖ ≤ R) (hV : ‖V‖ ≤ R)
      (i : Fin n) (β : Fin r → Fin n) : ‖args s V i β‖ ≤ R :=
    max_le hs (max_le ((norm_le_pi_norm V i).trans hV)
      ((pi_norm_le_iff_of_nonneg hR).2 fun l => (norm_le_pi_norm V (β l)).trans hV))
  have hi (i : Fin n) : err i ^ 2 ≤ K ^ 2 * ((‖t‖ ^ 2 + r * m) + u i) := by
    rw [add_right_comm (‖t‖ ^ 2)]
    apply vstat_sub_sq_bound hn A B (fun w => q (t, A i, w)) (fun w => q (0, B i, w))
      u (K ^ 2) (‖t‖ ^ 2 + u i)
    intro β
    let S := (‖t‖ ^ 2 + u i) + ∑ l, u (β l)
    have hsum : 0 ≤ ∑ l, u (β l) := Finset.sum_nonneg fun l _ => hu (β l)
    have hS : 0 ≤ S := add_nonneg (add_nonneg (sq_nonneg _) (hu i)) hsum
    -- Every component of the product sup norm is bounded by the same square root.
    have hdiff : ‖args t A i β - args 0 B i β‖ ≤ Real.sqrt S := by
      change max ‖t - 0‖ (max ‖A i - B i‖ ‖fun l => A (β l) - B (β l)‖) ≤ _
      rw [sub_zero]
      refine max_le (Real.le_sqrt_of_sq_le ?_) (max_le (Real.le_sqrt_of_sq_le ?_) ?_)
      · exact (le_add_of_nonneg_right (hu i)).trans (le_add_of_nonneg_right hsum)
      · exact (le_add_of_nonneg_left (sq_nonneg ‖t‖)).trans (le_add_of_nonneg_right hsum)
      · refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg S)).2 fun l => ?_
        exact Real.le_sqrt_of_sq_le ((Finset.single_le_sum (f := fun j => u (β j))
          (fun j _ => hu (β j)) (Finset.mem_univ l)).trans
          (le_add_of_nonneg_left (add_nonneg (sq_nonneg _) (hu i))))
    have hbase : 1 + ‖args t A i β‖ + ‖args 0 B i β‖ ≤ 2 * (1 + R) := by
      linarith [hargs ht hA i β, hargs (s := 0) (by simpa using hR) hB i β]
    have hpoint : |q (args t A i β) - q (args 0 B i β)| ≤ K * Real.sqrt S :=
      (hq.abs _ _).trans (mul_le_mul (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) hbase p) (abs_nonneg L)) hdiff (norm_nonneg _) hK)
    simpa only [sq_abs, mul_pow, Real.sq_sqrt hS] using
      pow_le_pow_left₀ (abs_nonneg _) hpoint 2
  -- Averaging the anchor adds one more copy of the mean squared row discrepancy.
  have hm : m ≤ (traceDistance A B) ^ 2 := by
    rw [traceDistance, Real.sq_sqrt (Finset.sum_nonneg fun c _ =>
      Stab.ms_nonneg (fun i => A i c - B i c))]
    exact ProgramsAS.avgNormSq_le_sum_ms A B
  have hms : Stab.ms err ≤ K ^ 2 * (‖t‖ ^ 2 + ((r : ℝ) + 1) * traceDistance A B ^ 2) := calc
    _ ≤ (∑ i, K ^ 2 * ((‖t‖ ^ 2 + r * m) + u i)) / n :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hi i) (Nat.cast_nonneg n)
    _ = K ^ 2 * (‖t‖ ^ 2 + ((r : ℝ) + 1) * m) := by
      rw [mean_affine (ι := Fin n) (N := (n : ℝ)) (by simp) (Nat.cast_pos.mpr hn)]
      dsimp [m]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (mul_le_mul_of_nonneg_left hm (by positivity))) (sq_nonneg K)
  have hT : 0 ≤ traceDistance A B := Real.sqrt_nonneg _
  have hscale : ‖t‖ ^ 2 + ((r : ℝ) + 1) * traceDistance A B ^ 2 ≤
      (((r : ℝ) + 1) * (‖t‖ + traceDistance A B)) ^ 2 := by
    apply sub_nonneg.mp
    ring_nf
    positivity
  calc
    _ ≤ K * (((r : ℝ) + 1) * (‖t‖ + traceDistance A B)) := by
      apply (Real.sqrt_le_iff).2
      refine ⟨by positivity, ?_⟩
      rw [mul_pow]
      exact hms.trans (mul_le_mul_of_nonneg_left hscale (sq_nonneg K))
    _ = _ := by
      dsimp [K]
      rw [mul_pow]
      ring

/-- P74 (9), diagonal-inclusive empirical evaluation with two different scalar and row inputs. -/
theorem empirical_outer_perturbation {q : (Fin d → ℝ) × ((Fin k → ℝ) × Rows r k) → ℝ}
    {L : ℝ} {p : ℕ} (hq : Limits.PLn q L p) {t : ∀ n, Ω n → Fin d → ℝ}
    (ht : RootRate μ fun n ω => ‖t n ω‖) {A B : ∀ n, Ω n → Rows n k}
    (hA : CompleteOrder μ 0 fun n ω => ‖A n ω‖) (hB : CompleteOrder μ 0 fun n ω => ‖B n ω‖)
    (hAB : TraceRate μ A B) :
    RootRate μ fun n ω => Real.sqrt (Stab.ms fun i =>
      Outer.vstat (fun w => q (t n ω, A n ω i, w)) (A n ω) -
      Outer.vstat (fun w => q (0, B n ω i, w)) (B n ω)) := by
  have ht₀ : CompleteOrder μ 0 (fun n ω => ‖t n ω‖) := by
    intro ε hε δ hδ
    simpa only [show -(1 / 2 : ℝ) + (ε + 1 / 2) = 0 + ε by ring] using
      ht (ε + 1 / 2) (by linarith) δ hδ
  -- A maximum exceeds its threshold only if one of its two inputs does.
  have hmax {X Y : ∀ n, Ω n → ℝ} (hX : CompleteOrder μ 0 X) (hY : CompleteOrder μ 0 Y) :
      CompleteOrder μ 0 (fun n ω => max (X n ω) (Y n ω)) := by
    intro ε hε δ hδ
    refine Rate.rateIdeal_summableRate.mono
      (fun m => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
      (Rate.rateIdeal_summableRate.add (hX ε hε δ hδ) (hY ε hε δ hδ))
    by_cases hxy : X (m + 1) ω ≤ Y (m + 1) ω
    · exact Or.inr (by simpa only [Set.mem_setOf_eq, max_eq_right hxy] using hω)
    · exact Or.inl (by simpa only [Set.mem_setOf_eq, max_eq_left (le_of_not_ge hxy)] using hω)
  let R (n : ℕ) (ω : Ω n) := max ‖t n ω‖ (max ‖A n ω‖ ‖B n ω‖)
  have hR : CompleteOrder μ 0 R := hmax ht₀ (hmax hA hB)
  let e (j : Fin 2) (n : ℕ) (ω : Ω n) :=
    if j = 0 then ‖t n ω‖ else traceDistance (A n ω) (B n ω)
  -- The polynomial envelope multiplies just the scalar error and the trace distance.
  refine rootRate_of_polynomial_bound (e := e) (bad := fun _ => ∅)
    (C := |L| * 2 ^ p * ((r : ℝ) + 1)) (q := p)
    (Rate.rateIdeal_summableRate.measure_zero fun _ => by simp only [measure_empty]) hR ?_ ?_
  · intro j
    by_cases hj : j = 0
    · simpa only [e, if_pos hj] using ht
    · simpa only [e, if_neg hj] using hAB
  · intro n hn ω _
    have htr : ‖t n ω‖ ≤ R n ω := le_max_left _ _
    have har : ‖A n ω‖ ≤ R n ω := (le_max_left _ _).trans (le_max_right _ _)
    have hbr : ‖B n ω‖ ≤ R n ω := (le_max_right _ _).trans (le_max_right _ _)
    have hr₀ := (norm_nonneg _).trans htr
    have hd₀ : 0 ≤ traceDistance (A n ω) (B n ω) := Real.sqrt_nonneg _
    rw [abs_of_nonneg (Real.sqrt_nonneg _), abs_of_nonneg hr₀, Fin.sum_univ_two]
    simpa [e, abs_of_nonneg (norm_nonneg (t n ω)), abs_of_nonneg hd₀] using
      empirical_outer_bound hn hq (t n ω) (A n ω) (B n ω) htr har hbr

/-- P74 §5 (11), comparison with the integrated ket against the same iid anchor. -/
theorem coupled_outer_register_rate {E : ∀ n, Ω n → Rows n j} (hm : ∀ n, Measurable (E n))
    (hlaw : ∀ n, (μ n).map (E n) = Limits.weightLaw n j)
    {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : Outer.CoordPL Φ) {R : ∀ n, Ω n → Rows n k}
    (hR : TraceRate μ R (fun n ω i => Φ (E n ω i))) {t : ∀ n, Ω n → Fin d → ℝ}
    (ht : RootRate μ fun n ω => ‖t n ω‖)
    {q : (Fin d → ℝ) × ((Fin k → ℝ) × Rows r k) → ℝ} {L : ℝ} {p : ℕ} (hq : Limits.PLn q L p) :
    RootRate μ fun n ω => Real.sqrt (Stab.ms fun i =>
      Outer.vstat (fun w => q (t n ω, R n ω i, w)) (R n ω) -
      Outer.vlim Φ r (fun w => q (0, Φ (E n ω i), w))) := by
  sorry

end TensorEngine.Programs.OuterRate
