/- Empirical moments of a Haar rotation of a fixed vector (task 41). For O coupled with the single input x,
   O x = (‖x‖/‖A u‖) A u with u = x/‖x‖ (`couple_single`), so mom_{2r}(O x) = (‖x‖²/n)^r mom_{2r}(A u)/(‖A u‖²/n)^r.
   A u has iid N(0, 1) coordinates: its empirical 2r-th moment is bounded in expectation (sub-Gaussian moments,
   Markov) and its mean square is ≥ 1/2 outside probability O(1/n) (`gram_dev_le`). So under `haarLaw n` the moment is
   ≤ B (‖x‖²/n)^r outside probability ε, uniformly in x (`haar_mom_le`); `tight_of_bad` turns such a bound against a
   tight Y into tightness. -/
import TensorEngine.Proofs.Programs.Univ.Haar.Defect
import TensorEngine.Proofs.Programs.Univ.Haar.Layered
import TensorEngine.Proofs.StableDegree.Moments.Alg

open MeasureTheory ProbabilityTheory InnerProductSpace Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

open StableDeg (mom)

/-- The N(0, 1) entry law. -/
local notation "γ" => gaussianReal 0 1

variable {n : ℕ}

/-! ### One input -/

lemma gramSchmidt_castAdd_zero (f : Fin (1 + n) → E n) : gramSchmidt ℝ f (Fin.castAdd n 0) = f (Fin.castAdd n 0) := by
  rw [gramSchmidt_eq, sum_eq_zero fun j hj => absurd (mem_Iio.1 hj) (by simp [Fin.lt_def]), sub_zero]

/-- O x for O coupled with the single input x: the image of the direction u = x/‖x‖, rescaled to the norm of x. -/
lemma couple_single (A : Matrix (Fin n) (Fin n) ℝ) (x : E n) :
    Matrix.toEuclideanLin (couple A fun _ : Fin 1 => x) x
      = (‖x‖ / ‖Matrix.toEuclideanLin A (‖x‖⁻¹ • x)‖) • Matrix.toEuclideanLin A (‖x‖⁻¹ • x) := by
  set X : Fin 1 → E n := fun _ => x
  have hu : adapted X (Fin.castAdd n 0) = ‖x‖⁻¹ • x := by
    simp [adapted, gramSchmidtNormed, gramSchmidt_castAdd_zero, fam, X]
  have hg : gsImages A X (Fin.castAdd n 0)
      = ‖Matrix.toEuclideanLin A (‖x‖⁻¹ • x)‖⁻¹ • Matrix.toEuclideanLin A (‖x‖⁻¹ • x) := by
    simp [gsImages, gramSchmidtNormed, gramSchmidt_castAdd_zero, images, hu]
  have hin : ⟪adapted X (Fin.castAdd n 0), x⟫_ℝ = ‖x‖ := by
    rw [hu, real_inner_smul_left, real_inner_self_eq_norm_sq]
    rcases eq_or_ne ‖x‖ 0 with h | h
    · simp [h]
    · field_simp
  have htail : ∑ i : Fin n, ⟪adapted X (Fin.natAdd 1 i), x⟫_ℝ • gsImages A X (Fin.natAdd 1 i) = 0 :=
    sum_eq_zero fun i _ => by rw [inner_adapted_input X 0 (by simp [Fin.lt_def]), zero_smul]
  rw [toEuclideanLin_couple, Fin.sum_univ_add, Fin.sum_univ_one, htail, add_zero, hin, hg, smul_smul,
    div_eq_mul_inv]

lemma mom_coord_smul (q : ℕ) (c : ℝ) (v : E n) : mom q (fun i => (c • v) i) = |c| ^ q * mom q fun i => v i :=
  StableDeg.mom_smul q c fun i => v i

/-! ### The moment bound -/

lemma measurable_mom_mulVec {α : Type*} [MeasurableSpace α] {O : α → Matrix (Fin n) (Fin n) ℝ} {x : α → E n}
    (hO : Measurable O) (hx : Measurable x) (q : ℕ) :
    Measurable fun a => mom q fun i => Matrix.toEuclideanLin (O a) (x a) i := by
  have h : ∀ i, Measurable fun a => Matrix.toEuclideanLin (O a) (x a) i := fun i => by
    simp only [Matrix.toLpLin_apply, Matrix.mulVec, dotProduct]
    exact measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hO)).mul (measurable_coord hx j)
  exact (measurable_sum _ fun i _ => (continuous_abs.measurable.comp (h i)).pow_const q).div_const _

lemma measurableSet_lt_mom (c : ℝ) (q : ℕ) (x : E n) :
    MeasurableSet {O : Matrix (Fin n) (Fin n) ℝ | c < mom q fun i => Matrix.toEuclideanLin O x i} :=
  measurableSet_lt measurable_const (measurable_mom_mulVec measurable_id measurable_const q)

/-- The empirical 2r-th moment of the coordinates of A u, u a unit vector and A iid N(0, 1), has expectation at most
    2 (2r)! e^{1/2}. -/
lemma integral_mom_le (hn : 0 < n) (u : E n) (hu : ‖u‖ ≤ 1) (r : ℕ) :
    Integrable (fun a => mom (2 * r) fun i => Matrix.toEuclideanLin (Matrix.of a) u i) (blockLaw γ n) ∧
      ∫ a, (mom (2 * r) fun i => Matrix.toEuclideanLin (Matrix.of a) u i) ∂blockLaw γ n
        ≤ 2 * (2 * r).factorial * Real.exp (1 / 2) := by
  set X : Fin n → Fin 1 → ℝ := fun j _ => u j
  set C : ℝ := 2 * (2 * r).factorial * Real.exp (1 / 2)
  have hsg := hasSubgaussianMGF_rowS hasSubgaussianMGF_gaussian X 0
  have hrow : ∀ a : Fin n → Fin n → ℝ, (mom (2 * r) fun i => Matrix.toEuclideanLin (Matrix.of a) u i)
      = (∑ i, |rowS X (a i) 0| ^ (2 * r)) / n := fun a => by
    simp only [mom, toEuclideanLin_apply, rowS, X]
  have hm : Measurable fun w : Fin n → ℝ => |rowS X w 0| ^ (2 * r) :=
    (continuous_abs.measurable.comp ((measurable_pi_apply 0).comp (measurable_rowS X))).pow_const _
  have hint : ∀ i : Fin n, Integrable (fun a : Fin n → Fin n → ℝ => |rowS X (a i) 0| ^ (2 * r)) (blockLaw γ n) :=
    fun i => (integrable_row γ i hm).2 (hsg.integrable_abs_pow (2 * r))
  have hc : Real.sqrt (((1 : NNReal) * ∑ j, ‖X j 0‖₊ ^ 2 : NNReal) : ℝ) ^ (2 * r) ≤ 1 := by
    refine pow_le_one₀ (Real.sqrt_nonneg _) (Real.sqrt_le_one.2 ?_)
    have := EuclideanSpace.norm_sq_eq u
    simp only [one_mul, NNReal.coe_sum, NNReal.coe_pow, coe_nnnorm, X]
    rw [← this]
    exact pow_le_one₀ (norm_nonneg _) hu
  have hE : ∀ i : Fin n, ∫ a, |rowS X (a i) 0| ^ (2 * r) ∂blockLaw γ n ≤ C := fun i => by
    rw [integral_row γ i hm]
    exact (integral_abs_pow_le hsg (2 * r)).trans (mul_le_of_le_one_right (by positivity) hc)
  simp_rw [hrow]
  refine ⟨(integrable_finsetSum _ fun i _ => hint i).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun i _ => hint i, div_le_iff₀ (Nat.cast_pos.2 hn)]
  calc ∑ i, ∫ a, |rowS X (a i) 0| ^ (2 * r) ∂blockLaw γ n ≤ ∑ _i : Fin n, C := sum_le_sum fun i _ => hE i
    _ = C * n := by simp [mul_comm]

/-- **Haar rotations of a vector have bounded empirical moments**: outside probability ε, uniformly in x and for
    all large n, mom_{2r}(O x) ≤ B (‖x‖²/n)^r under the Haar law. -/
theorem haar_mom_le {r : ℕ} (hr : r ≠ 0) {ε : ℝ} (hε : 0 < ε) : ∃ B : ℝ, 0 ≤ B ∧ ∀ᶠ n in atTop, ∀ x : E n,
    haarLaw n {O | B * (‖x‖ ^ 2 / n) ^ r < mom (2 * r) fun i => Matrix.toEuclideanLin O x i}
      ≤ ENNReal.ofReal ε := by
  set C : ℝ := 2 * (2 * r).factorial * Real.exp (1 / 2)
  set B1 : ℝ := 2 * C / ε
  set Cg : ℝ := 48 * Real.exp (1 / 2) * ((1 : NNReal) : ℝ) ^ 2 / (1 / 2) ^ 2
  have hC : 0 < C := by positivity
  have hB1 : 0 < B1 := by positivity
  refine ⟨2 ^ r * B1, by positivity, ?_⟩
  have hlim : Tendsto (fun n : ℕ => Cg / n) atTop (𝓝 0) := tendsto_const_div_atTop_nhds_zero_nat Cg
  filter_upwards [eventually_gt_atTop 0, hlim.eventually (ge_mem_nhds (show 0 < ε / 2 by positivity))]
    with n hn hCg x
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set S := {O : Matrix (Fin n) (Fin n) ℝ | 2 ^ r * B1 * (‖x‖ ^ 2 / n) ^ r
    < mom (2 * r) fun i => Matrix.toEuclideanLin O x i}
  have hS : MeasurableSet S := measurableSet_lt_mom _ _ x
  rcases eq_or_ne x 0 with rfl | hx
  · refine (measure_mono (μ := haarLaw n) (s := S) (t := ∅) fun O hO => ?_).trans
      (by rw [measure_empty]; exact zero_le)
    have hO' : 2 ^ r * B1 * (‖(0 : E n)‖ ^ 2 / n) ^ r < mom (2 * r) fun i => Matrix.toEuclideanLin O 0 i := hO
    simp [StableDeg.mom, zero_pow hr, show 2 * r ≠ 0 by omega] at hO'
  set u : E n := ‖x‖⁻¹ • x
  have hu1 : ‖u‖ = 1 := by simp [u, norm_smul, norm_ne_zero_iff.2 hx]
  set v : (Fin n → Fin n → ℝ) → E n := fun a => Matrix.toEuclideanLin (Matrix.of a) u
  obtain ⟨hint, hE⟩ := integral_mom_le hn u hu1.le r
  -- the bad event: a small mean square of A u, or a large moment
  have hsub : {a : Fin n → Fin n → ℝ | couple (Matrix.of a) (fun _ : Fin 1 => x) ∈ S}
      ⊆ {a | 1 / 2 ≤ |⟪(Real.sqrt n)⁻¹ • v a, (Real.sqrt n)⁻¹ • v a⟫_ℝ - ⟪u, u⟫_ℝ|}
        ∪ {a | B1 ≤ mom (2 * r) fun i => v a i} := by
    intro a ha
    have ha' : 2 ^ r * B1 * (‖x‖ ^ 2 / n) ^ r < mom (2 * r) fun i => Matrix.toEuclideanLin
        (couple (Matrix.of a) fun _ : Fin 1 => x) x i := ha
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
    obtain ⟨h1, h2⟩ := hc
    have hS2 : 1 / 2 ≤ ‖v a‖ ^ 2 / n := by
      rw [real_inner_smul_left, real_inner_smul_right, ← mul_assoc, ← sq, inv_pow, Real.sq_sqrt hnr.le,
        real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, hu1] at h1
      rw [abs_lt] at h1
      linarith [h1.1, div_eq_inv_mul (‖v a‖ ^ 2) n]
    set t := ‖x‖ ^ 2 / n
    have ht : 0 ≤ t := by positivity
    have hmom : (mom (2 * r) fun i => Matrix.toEuclideanLin (couple (Matrix.of a) fun _ : Fin 1 => x) x i)
        = (t / (‖v a‖ ^ 2 / n)) ^ r * mom (2 * r) fun i => v a i := by
      rw [couple_single, mom_coord_smul, abs_div, abs_norm, abs_norm, pow_mul, div_pow,
        div_div_div_cancel_right₀ hnr.ne']
    have hq := StableDeg.mom_nonneg (2 * r) fun i => v a i
    have hts : t / (‖v a‖ ^ 2 / n) ≤ 2 * t := by
      rw [div_le_iff₀ (by linarith)]
      nlinarith [mul_le_mul_of_nonneg_left hS2 ht]
    have : (t / (‖v a‖ ^ 2 / n)) ^ r * mom (2 * r) (fun i => v a i) ≤ 2 ^ r * B1 * t ^ r := by
      calc _ ≤ (2 * t) ^ r * B1 :=
            mul_le_mul (pow_le_pow_left₀ (by positivity) hts r) h2.le hq (by positivity)
        _ = _ := by ring
    rw [hmom] at ha'
    linarith
  rw [← blockLaw_couple_mem _ hS]
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
  have hP1 : blockLaw γ n {a | 1 / 2 ≤ |⟪(Real.sqrt n)⁻¹ • v a, (Real.sqrt n)⁻¹ • v a⟫_ℝ - ⟪u, u⟫_ℝ|}
      ≤ ENNReal.ofReal (ε / 2) := by
    rw [← ofReal_measureReal]
    refine ENNReal.ofReal_le_ofReal ((gram_dev_le hasSubgaussianMGF_gaussian hn (fun _ : Fin 1 => u)
      (fun _ => hu1.le) 0 0 (by norm_num : (0 : ℝ) < 1 / 2)).trans (le_of_eq_of_le ?_ hCg))
    simp only [Cg, NNReal.coe_one]
    field_simp
  have hP2 : blockLaw γ n {a | B1 ≤ mom (2 * r) fun i => v a i} ≤ ENNReal.ofReal (ε / 2) := by
    rw [← ofReal_measureReal]
    refine ENNReal.ofReal_le_ofReal ?_
    have hmk := mul_meas_ge_le_integral_of_nonneg (Eventually.of_forall fun a => StableDeg.mom_nonneg (2 * r)
      fun i => v a i) hint B1
    rw [← le_div_iff₀' hB1] at hmk
    refine hmk.trans ((div_le_div_of_nonneg_right hE hB1.le).trans (le_of_eq ?_))
    simp only [B1, C]
    field_simp
  calc _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) := add_le_add hP1 hP2
    _ = ENNReal.ofReal ε := by rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_halves]

/-- X ≤ B Y^r outside probability ε (for every ε, some B), with Y ≥ 0 tight: X is tight. -/
lemma tight_of_bad {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {X Y : ∀ n, Ω n → ℝ}
    (hY : Tight μ Y) (hY0 : ∀ n ω, 0 ≤ Y n ω) (r : ℕ)
    (h : ∀ ε : ℝ, 0 < ε → ∃ B : ℝ, 0 ≤ B ∧ ∀ᶠ n in atTop, μ n {ω | B * Y n ω ^ r < X n ω} ≤ ENNReal.ofReal ε) :
    Tight μ X := by
  refine tight_of_tail fun ε hε => ?_
  obtain ⟨B, hB0, hB⟩ := h (ε / 2) (by positivity)
  obtain ⟨B', hB'⟩ := hY (ENNReal.ofReal (ε / 2)) (by simp [hε])
  refine ⟨B * |B'| ^ r, ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {ω | B * Y n ω ^ r < X n ω} ∪ {ω | B' < Y n ω}) fun ω hω => ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans_eq ?_))
  · by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
    have hYB : Y n ω ^ r ≤ |B'| ^ r := pow_le_pow_left₀ (hY0 n ω) (hc.2.trans (le_abs_self B')) r
    have hω' : B * |B'| ^ r < X n ω := hω
    nlinarith [mul_le_mul_of_nonneg_left hYB hB0]
  · rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_halves]

end TensorEngine.Programs.Univ.Haar
