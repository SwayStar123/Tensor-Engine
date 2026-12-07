/- The rank-free engine for P72's shared-innovation coupling (gap G9). On one test-free event of the innovation
   sequence (`Typical`: grid-cell frequencies and the envelopes e^{m‖u‖^β} have their Gaussian limits) prefix
   averages of a continuous test family with a uniform controlled envelope converge jointly in the prefix length
   and the parameter (`Typical.tendsto_param`). Averages of f(Λu) along any Λ whose ΛΛᵀ converges then reach
   E f(Aξ) for every A with that limit AAᵀ (`Typical.tendsto_mv`): ΛΛᵀ bounds Λ, every cluster point has the same
   Gaussian image (`integral_mv_congr`), and no pivot or rank condition enters. -/
import Mathlib.MeasureTheory.Function.Floor
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.TPCor.Rows
import TensorEngine.Proofs.VardimRate.Empirical

open MeasureTheory Filter Finset
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable

variable {T k : ℕ}

/-- The envelope exponents 2 − 1/(j+1) ∈ [1, 2). -/
def envExp (j : ℕ) : ℝ := 2 - 1 / ((j : ℝ) + 1)

/-- The countable envelope family e^{m‖u‖^{2 − 1/(j+1)}}. -/
def expEnv (m j : ℕ) (u : Fin k → ℝ) : ℝ := Real.exp (m * ‖u‖ ^ envExp j)

lemma one_le_envExp (j : ℕ) : 1 ≤ envExp j := by
  have h : 1 / ((j : ℝ) + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith [j.cast_nonneg (α := ℝ)])
  unfold envExp
  linarith

lemma envExp_lt_two (j : ℕ) : envExp j < 2 := by
  have h : 0 < 1 / ((j : ℝ) + 1) := by positivity
  unfold envExp
  linarith

lemma continuous_expEnv (m j : ℕ) : Continuous (expEnv (k := k) m j) :=
  Real.continuous_exp.comp (continuous_const.mul
    (continuous_norm.rpow_const fun _ => Or.inr (zero_le_one.trans (one_le_envExp j))))

lemma integrable_expEnv (m j : ℕ) : Integrable (expEnv (k := k) m j) (stdPi k) :=
  TPCor.RowProgram.controlled_integrable_stdPi (continuous_expEnv m j).measurable
    (controlled_exp _ (zero_lt_one.trans_le (one_le_envExp j)) (envExp_lt_two j))

lemma one_le_expEnv (m j : ℕ) (u : Fin k → ℝ) : 1 ≤ expEnv m j u :=
  Real.one_le_exp (mul_nonneg (Nat.cast_nonneg m) (Real.rpow_nonneg (norm_nonneg u) _))

/-- A controlled bound with nonnegative constants is dominated by one envelope of the family. -/
lemma le_expEnv {A B β : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hβ0 : 0 ≤ β) (hβ : β < 2) :
    ∃ (A' : ℝ) (m j : ℕ), ∀ u : Fin k → ℝ, A * Real.exp (B * ‖u‖ ^ β) ≤ A' * expEnv m j u := by
  obtain ⟨j, hj⟩ := exists_nat_one_div_lt (sub_pos.2 hβ)
  have hβj : β ≤ envExp j := by
    unfold envExp
    linarith
  refine ⟨A * Real.exp B, ⌈B⌉₊, j, fun u => ?_⟩
  have hr := rpow_le_one_add_rpow (norm_nonneg u) hβ0 hβj
  have hpos : 0 ≤ ‖u‖ ^ envExp j := Real.rpow_nonneg (norm_nonneg u) _
  unfold expEnv
  rw [mul_assoc, ← Real.exp_add]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hA
  linarith [mul_le_mul_of_nonneg_left hr hB, mul_le_mul_of_nonneg_right (Nat.le_ceil B) hpos]

/-- ‖Λu‖ ≤ k‖Λ‖‖u‖ in the sup norms. -/
lemma norm_mv_le (Λ : Fin k → Fin k → ℝ) (u : Fin k → ℝ) : ‖mv Λ u‖ ≤ k * ‖Λ‖ * ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun a => ?_
  calc
    ‖mv Λ u a‖ ≤ ∑ b, ‖Λ a b * u b‖ := norm_sum_le _ _
    _ ≤ ∑ _b : Fin k, ‖Λ‖ * ‖u‖ := sum_le_sum fun b _ => by
      rw [norm_mul]
      exact mul_le_mul ((norm_le_pi_norm (Λ a) b).trans (norm_le_pi_norm Λ a)) (norm_le_pi_norm u b)
        (norm_nonneg _) (norm_nonneg _)
    _ = k * ‖Λ‖ * ‖u‖ := by
      rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc]

lemma _root_.TensorEngine.Programs.Measurable.Controlled.comp_mv {f : (Fin k → ℝ) → ℝ} (hf : Controlled f)
    (Λ : Fin k → Fin k → ℝ) :
    Controlled fun u => f (mv Λ u) :=
  TPCor.controlled_comp_of_growth hf (by positivity) fun u => (norm_mv_le Λ u).trans
    (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (by positivity))

lemma _root_.TensorEngine.Programs.Measurable.Controlled.memLp_two {f : (Fin k → ℝ) → ℝ} (hm : Measurable f)
    (hf : Controlled f) : MemLp f 2 (stdPi k) :=
  (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2 (by
    simpa only [sq] using TPCor.RowProgram.controlled_integrable_stdPi (f := fun u => f u * f u) (hm.mul hm)
      (hf.mul hf))

/-- Pseudo-Lipschitz functions are controlled, with β = 1. -/
lemma _root_.TensorEngine.Limits.PseudoLipschitz.controlled {g : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : Limits.PseudoLipschitz g L p) : Controlled g := by
  refine ⟨(|g 0| + |L|) * (p + 1).factorial * Real.exp 1, 1, 1, one_pos, one_lt_two, fun u => ?_⟩
  have hfac := Real.pow_div_factorial_le_exp (x := 1 + ‖u‖) (by positivity) (p + 1)
  rw [div_le_iff₀ (by positivity)] at hfac
  calc
    |g u| ≤ (|g 0| + |L|) * (1 + ‖u‖) ^ (p + 1) := hg.growth u
    _ ≤ (|g 0| + |L|) * (Real.exp (1 + ‖u‖) * (p + 1).factorial) := mul_le_mul_of_nonneg_left hfac (by positivity)
    _ = _ := by
      rw [Real.rpow_one, one_mul, Real.exp_add]
      ring

/-- E g(Λξ) depends on Λ only through ΛΛᵀ (`map_rows_eq`). -/
lemma integral_mv_congr {Λ A : Fin k → Fin k → ℝ} (h : ∀ a b, ∑ t, Λ a t * Λ b t = ∑ t, A a t * A b t)
    {g : (Fin k → ℝ) → ℝ} (hg : Measurable g) : ∫ ξ, g (mv Λ ξ) ∂stdPi k = ∫ ξ, g (mv A ξ) ∂stdPi k := by
  have hm : (stdPi k).map (mv Λ) = (stdPi k).map (mv A) :=
    Blocks.map_rows_eq (Matrix.of Λ) (Matrix.of A) (Matrix.ext fun a b => by
      simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply] using h a b)
  rw [← integral_map (continuous_mv Λ).measurable.aemeasurable hg.aestronglyMeasurable, hm,
    integral_map (continuous_mv A).measurable.aemeasurable hg.aestronglyMeasurable]

/-- The Cholesky identity Σ_t L_at L_bt = [mat a = mat b] E[X_a X_b] for square-integrable X, any pivots. -/
lemma cholRec_l2_sum {M : ℕ} (mat : ℕ → Fin M) {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {X : ℕ → Ω → ℝ} (hX : ∀ a, MemLp (X a) 2 μ) {a b K : ℕ} (ha : a < K) (hb : b < K) :
    ∑ t : Fin K, cholRec mat (fun a b => ∫ ω, X a ω * X b ω ∂μ) a t *
        cholRec mat (fun a b => ∫ ω, X a ω * X b ω ∂μ) b t =
      if mat a = mat b then ∫ ω, X a ω * X b ω ∂μ else 0 := by
  have hΓ : (fun a b => ∫ ω, X a ω * X b ω ∂μ) = gramB (innerₗ (Lp ℝ 2 μ)) fun a => (hX a).toLp (X a) :=
    funext₂ fun a b => (inner_toLp (hX a) (hX b)).symm
  have h := cholRec_gram_sum mat (innerₗ (Lp ℝ 2 μ)) (fun a => (hX a).toLp (X a)) innerₗ_symm innerₗ_self_nonneg ha hb
  rwa [← hΓ] at h

/-- A sequence converges if, for every ε, it is eventually ε-close to a convergent one relative to a convergent
bound. -/
lemma tendsto_of_approx {ι : Type*} {l : Filter ι} {F B : ι → ℝ} {x b : ℝ} (hB : Tendsto B l (𝓝 b))
    (h : ∀ ε > 0, ∃ (Y : ι → ℝ) (y : ℝ), Tendsto Y l (𝓝 y) ∧ (∀ᶠ z in l, |F z - Y z| ≤ ε * B z) ∧
      |x - y| ≤ ε * b) :
    Tendsto F l (𝓝 x) := by
  refine Metric.tendsto_nhds.2 fun δ hδ => ?_
  let ε := δ / (3 * (|b| + 1))
  have hε : 0 < ε := by positivity
  have hεb : ε * (|b| + 1) = δ / 3 := by
    simp only [ε]
    field_simp
  obtain ⟨Y, y, hY, hFY, hxy⟩ := h ε hε
  filter_upwards [Metric.tendsto_nhds.1 hY (δ / 3) (by positivity), Metric.tendsto_nhds.1 hB 1 one_pos, hFY]
    with z h1 h2 h3
  rw [Real.dist_eq] at h1 h2 ⊢
  have hBz : ε * B z ≤ δ / 3 := by
    rw [← hεb]
    exact mul_le_mul_of_nonneg_left (by linarith [(abs_lt.mp h2).2, le_abs_self b]) hε.le
  have hyb : ε * b ≤ δ / 3 := by
    rw [← hεb]
    exact mul_le_mul_of_nonneg_left (by linarith [le_abs_self b]) hε.le
  have t1 := abs_sub_le (F z) (Y z) x
  have t2 := abs_sub_le (Y z) y x
  rw [abs_sub_comm y x] at t2
  linarith

/-- F converges along l if it does along l restricted near each point of a compact set that Λ eventually enters. -/
lemma tendsto_of_clusterPt {ι X : Type*} [TopologicalSpace X] {l : Filter ι} {Λ : ι → X} {K : Set X}
    (hK : IsCompact K) (hΛ : ∀ᶠ z in l, Λ z ∈ K) {F : ι → ℝ} {y : ℝ}
    (h : ∀ x ∈ K, Tendsto F (l ⊓ comap Λ (𝓝 x)) (𝓝 y)) : Tendsto F l (𝓝 y) := by
  refine tendsto_def.2 fun U hU => ?_
  by_contra hnot
  -- Some cluster point of Λ along the bad set would carry convergence into U.
  obtain ⟨x, hxK, hx⟩ := hK.exists_mapClusterPt_of_frequently (l := l ⊓ 𝓟 {z | F z ∉ U}) (f := Λ)
    (frequently_inf_principal.2 ((not_eventually.1 hnot).and_eventually hΛ))
  obtain ⟨s, hs, t, ht, hst⟩ := eventually_inf.1 ((h x hxK).eventually hU)
  obtain ⟨V, hV, hVt⟩ := mem_comap.1 ht
  have h1 : ∀ᶠ z in l ⊓ 𝓟 {z | F z ∉ U}, z ∈ s := mem_inf_of_left hs
  have h2 : ∀ᶠ z in l ⊓ 𝓟 {z | F z ∉ U}, F z ∉ U := mem_inf_of_right (mem_principal_self _)
  obtain ⟨z, hzV, hzs, hzU⟩ := ((hx.frequently hV).and_eventually (h1.and h2)).exists
  exact hzU (hst z ⟨hzs, hVt hzV⟩)

/-- The grid cell of mesh 1/q whose coordinatewise floors are z. -/
def cell (q : ℕ) (z : Fin k → ℤ) : Set (Fin k → ℝ) := {u | ∀ t, ⌊(q : ℝ) * u t⌋ = z t}

lemma measurableSet_cell (q : ℕ) (z : Fin k → ℤ) : MeasurableSet (cell q z) := by
  simp only [cell, Set.ofPred_forall]
  exact MeasurableSet.iInter fun t =>
    (Int.measurable_floor.comp ((measurable_pi_apply t).const_mul _)) (measurableSet_singleton (z t))

/-- A grid sum reads its value at the cell of u when that cell is in the box, and 0 otherwise. -/
lemma sum_cell_indicator (q : ℕ) (Z : Finset (Fin k → ℤ)) (v : (Fin k → ℤ) → ℝ) (u : Fin k → ℝ) :
    ∑ z ∈ Z, v z * (cell q z).indicator 1 u =
      if (fun t => ⌊(q : ℝ) * u t⌋) ∈ Z then v fun t => ⌊(q : ℝ) * u t⌋ else 0 := by
  have hind (z : Fin k → ℤ) : (cell q z).indicator (1 : (Fin k → ℝ) → ℝ) u =
      if (fun t => ⌊(q : ℝ) * u t⌋) = z then 1 else 0 := by
    simp only [Set.indicator_apply, cell, Set.mem_ofPred_eq, funext_iff, Pi.one_apply]
  simp only [hind, mul_ite, mul_one, mul_zero]
  exact sum_ite_eq Z _ _

lemma norm_sub_grid_le {q : ℕ} (hq : 0 < q) (u : Fin k → ℝ) :
    ‖u - fun t => (⌊(q : ℝ) * u t⌋ : ℝ) / q‖ ≤ 1 / q := by
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun t => ?_
  have h1 : (⌊(q : ℝ) * u t⌋ : ℝ) ≤ q * u t := Int.floor_le _
  have h2 : (q : ℝ) * u t < ⌊(q : ℝ) * u t⌋ + 1 := Int.lt_floor_add_one _
  have heq : u t - ⌊(q : ℝ) * u t⌋ / q = (q * u t - ⌊(q : ℝ) * u t⌋) / q := by field_simp
  simp only [Pi.sub_apply, Real.norm_eq_abs]
  rw [heq, abs_div, abs_of_pos hqR, abs_of_nonneg (by linarith)]
  exact div_le_div_of_nonneg_right (by linarith) hqR.le

/-- The box of grid points of mesh 1/q in the sup ball of radius R. -/
abbrev gridBox (k q R : ℕ) : Finset (Fin k → ℤ) := Fintype.piFinset fun _ => Icc (-((q : ℤ) * R)) (q * R)

lemma norm_grid_le {q R : ℕ} (hq : 0 < q) {w : Fin k → ℤ} (hw : w ∈ gridBox k q R) :
    ‖fun t => (w t : ℝ) / q‖ ≤ R := by
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  refine (pi_norm_le_iff_of_nonneg (Nat.cast_nonneg R)).2 fun t => ?_
  obtain ⟨h1, h2⟩ := mem_Icc.1 (Fintype.mem_piFinset.1 hw t)
  have h1' : -((q : ℝ) * R) ≤ w t := by exact_mod_cast h1
  have h2' : (w t : ℝ) ≤ q * R := by exact_mod_cast h2
  rw [Real.norm_eq_abs, abs_div, abs_of_pos hqR, div_le_iff₀ hqR, abs_le]
  constructor <;> nlinarith

lemma le_norm_of_grid_not_mem {q R : ℕ} (hq : 0 < q) {u : Fin k → ℝ}
    (hw : (fun t => ⌊(q : ℝ) * u t⌋) ∉ gridBox k q R) : (R : ℝ) ≤ ‖u‖ := by
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  simp only [Fintype.mem_piFinset, mem_Icc, not_forall, not_and_or, not_le] at hw
  obtain ⟨t, ht⟩ := hw
  have h1 : (⌊(q : ℝ) * u t⌋ : ℝ) ≤ q * u t := Int.floor_le _
  have h2 : (q : ℝ) * u t < ⌊(q : ℝ) * u t⌋ + 1 := Int.lt_floor_add_one _
  have hR : (0 : ℝ) ≤ R := Nat.cast_nonneg R
  refine le_trans ?_ (norm_le_pi_norm u t)
  rw [Real.norm_eq_abs]
  rcases ht with ht | ht
  · have hw' : (⌊(q : ℝ) * u t⌋ : ℝ) + 1 ≤ -((q : ℝ) * R) := by
      have : ⌊(q : ℝ) * u t⌋ + 1 ≤ -((q : ℤ) * R) := ht
      exact_mod_cast this
    have : u t < -(R : ℝ) := by nlinarith
    rw [abs_of_neg (by linarith)]
    linarith
  · have hw' : (q : ℝ) * R + 1 ≤ ⌊(q : ℝ) * u t⌋ := by
      have : (q : ℤ) * R + 1 ≤ ⌊(q : ℝ) * u t⌋ := ht
      exact_mod_cast this
    have : (R : ℝ) < u t := by nlinarith
    rw [abs_of_pos (by linarith)]
    linarith

/-- The innovation prefix is typical: grid-cell frequencies and envelope averages have their Gaussian limits. -/
def Typical (k : ℕ) (E : ℕ → Fin T → ℝ) : Prop :=
  (∀ (q : ℕ) (z : Fin k → ℤ), Tendsto (prefixAverage k ((cell q z).indicator 1) E) atTop
    (𝓝 (∫ ξ, (cell q z).indicator 1 ξ ∂stdPi k))) ∧
  ∀ m j : ℕ, Tendsto (prefixAverage k (expEnv m j) E) atTop (𝓝 (∫ ξ, expEnv m j ξ ∂stdPi k))

/-- Almost surely every innovation prefix is typical. -/
theorem ae_typical : ∀ᵐ E ∂sharedLaw T, ∀ k ≤ T, Typical k E := by
  refine ae_all_iff.2 fun k => ?_
  by_cases hk : k ≤ T
  · have hcell : ∀ᵐ E ∂sharedLaw T, ∀ (q : ℕ) (z : Fin k → ℤ),
        Tendsto (prefixAverage k ((cell q z).indicator 1) E) atTop
          (𝓝 (∫ ξ, (cell q z).indicator 1 ξ ∂stdPi k)) := ae_all_iff.2 fun q => ae_all_iff.2 fun z =>
      ae_prefixAverage_tendsto hk (measurable_one.indicator (measurableSet_cell q z))
        ((integrable_const (1 : ℝ)).indicator (measurableSet_cell q z))
    have henv : ∀ᵐ E ∂sharedLaw T, ∀ m j : ℕ, Tendsto (prefixAverage k (expEnv m j) E) atTop
        (𝓝 (∫ ξ, expEnv m j ξ ∂stdPi k)) := ae_all_iff.2 fun m => ae_all_iff.2 fun j =>
      ae_prefixAverage_tendsto hk (continuous_expEnv m j).measurable (integrable_expEnv m j)
    filter_upwards [hcell, henv] with E h1 h2
    exact fun _ => ⟨h1, h2⟩
  · exact ae_of_all _ fun E h => absurd h hk

variable {E : ℕ → Fin T → ℝ}

/-- **Lemma AB.** On a typical prefix, averages of a continuous test family with an envelope bound uniform near x
converge jointly as the prefix length grows and the parameter tends to x. -/
theorem Typical.tendsto_param (hE : Typical k E) {X : Type*} [PseudoMetricSpace X] [ProperSpace X]
    {G : X → (Fin k → ℝ) → ℝ} (hG : Continuous (Function.uncurry G)) {x : X} {A : ℝ} {m j : ℕ}
    (hA : ∀ y ∈ Metric.closedBall x 1, ∀ u, |G y u| ≤ A * expEnv m j u) {ι : Type*} {l : Filter ι}
    {N : ι → ℕ} {θ : ι → X} (hN : Tendsto N l atTop) (hθ : Tendsto θ l (𝓝 x)) :
    Tendsto (fun z => prefixAverage k (G (θ z)) E (N z)) l (𝓝 (∫ ξ, G x ξ ∂stdPi k)) := by
  let H : (Fin k → ℝ) → ℝ := expEnv (m + 1) j
  have hx1 : x ∈ Metric.closedBall x 1 := Metric.mem_closedBall_self zero_le_one
  have hGi : Integrable (G x) (stdPi k) :=
    ((integrable_expEnv m j).const_mul A).mono' (hG.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
      (Eventually.of_forall fun u => (Real.norm_eq_abs _).trans_le (hA x hx1 u))
  refine tendsto_of_approx ((hE.2 (m + 1) j).comp hN) fun ε hε => ?_
  -- Beyond the radius R the envelope bound is ε-small against H.
  obtain ⟨R₀, hR₀⟩ := exists_nat_ge (A / ε)
  let R := R₀ + 1
  have htail (y : X) (hy : y ∈ Metric.closedBall x 1) (u : Fin k → ℝ) (hu : (R : ℝ) ≤ ‖u‖) :
      |G y u| ≤ ε * H u := by
    have h1 : 1 ≤ ‖u‖ := (Nat.one_le_cast.2 (Nat.succ_pos R₀)).trans hu
    have hpow := Real.self_le_rpow_of_one_le h1 (one_le_envExp j)
    have hexp := Real.add_one_le_exp (‖u‖ ^ envExp j)
    have hAε : A ≤ ε * Real.exp (‖u‖ ^ envExp j) := by
      have hAR : A ≤ ε * R₀ := by
        rw [div_le_iff₀ hε] at hR₀
        linarith
      have hRu : (R₀ : ℝ) ≤ Real.exp (‖u‖ ^ envExp j) := by
        simp only [R, Nat.cast_succ] at hu
        linarith
      linarith [mul_le_mul_of_nonneg_left hRu hε.le]
    calc
      |G y u| ≤ A * expEnv m j u := hA y hy u
      _ ≤ ε * Real.exp (‖u‖ ^ envExp j) * expEnv m j u := mul_le_mul_of_nonneg_right hAε (Real.exp_pos _).le
      _ = ε * H u := by
        simp only [H, expEnv, Nat.cast_succ]
        rw [mul_assoc, ← Real.exp_add]
        ring_nf
  -- Uniform continuity on the compact window gives the mesh.
  have hK : IsCompact (Metric.closedBall x 1 ×ˢ Metric.closedBall (0 : Fin k → ℝ) (R + 1)) :=
    (isCompact_closedBall x 1).prod (isCompact_closedBall 0 _)
  obtain ⟨δ, hδ, hδG⟩ := Metric.uniformContinuousOn_iff.1 (hK.uniformContinuousOn_of_continuous hG.continuousOn) ε hε
  obtain ⟨q₀, hq₀⟩ := exists_nat_one_div_lt hδ
  let q := q₀ + 1
  have hq : 0 < q := Nat.succ_pos q₀
  have hqδ : 1 / (q : ℝ) < δ := by simpa only [q, Nat.cast_succ] using hq₀
  have hq1 : 1 / (q : ℝ) ≤ 1 := (div_le_one (by positivity)).2 (by simp [q])
  let a (u : Fin k → ℝ) := ∑ z ∈ gridBox k q R, G x (fun t => z t / q) * (cell q z).indicator 1 u
  have hpt (y : X) (hy : dist y x < min δ 1) (u : Fin k → ℝ) : |G y u - a u| ≤ ε * H u := by
    have hy1 : y ∈ Metric.closedBall x 1 := (hy.trans_le (min_le_right _ _)).le
    simp only [a, sum_cell_indicator]
    split_ifs with hw
    · -- Inside the box, u and its grid point are δ-close in the compact window.
      have hd := norm_sub_grid_le hq u
      have hv := norm_grid_le hq hw
      have hu : ‖u‖ ≤ R + 1 := by
        have := norm_sub_norm_le u fun t => (⌊(q : ℝ) * u t⌋ : ℝ) / q
        linarith
      have hclose := hδG (y, u) ⟨hy1, mem_closedBall_zero_iff.2 hu⟩ (x, fun t => (⌊(q : ℝ) * u t⌋ : ℝ) / q)
        ⟨hx1, mem_closedBall_zero_iff.2 (hv.trans (by linarith))⟩
        (by
          rw [Prod.dist_eq, dist_eq_norm u]
          exact max_lt (hy.trans_le (min_le_left _ _)) (hd.trans_lt hqδ))
      rw [Real.dist_eq] at hclose
      exact hclose.le.trans (le_mul_of_one_le_right hε.le (one_le_expEnv _ _ u))
    · rw [sub_zero]
      exact htail y hy1 u (le_norm_of_grid_not_mem hq hw)
  have hci (z : Fin k → ℤ) : Integrable ((cell q z).indicator (1 : (Fin k → ℝ) → ℝ)) (stdPi k) :=
    (integrable_const (1 : ℝ)).indicator (measurableSet_cell q z)
  have hai : Integrable a (stdPi k) := integrable_finsetSum _ fun z _ => (hci z).const_mul _
  refine ⟨fun z => prefixAverage k a E (N z), ∫ ξ, a ξ ∂stdPi k, ?_, ?_, ?_⟩
  · -- The approximant is a finite combination of cell frequencies.
    have hsplit (M : ℕ) : prefixAverage k a E M =
        ∑ z ∈ gridBox k q R, G x (fun t => z t / q) * prefixAverage k ((cell q z).indicator 1) E M := by
      simp only [prefixAverage, a, mul_sum, ← sum_div, mul_div_assoc']
      rw [sum_comm]
    simp only [hsplit]
    rw [integral_finsetSum _ fun z _ => (hci z).const_mul _]
    simp only [integral_const_mul]
    exact tendsto_finsetSum _ fun z _ => ((hE.1 q z).comp hN).const_mul _
  · filter_upwards [Metric.tendsto_nhds.1 hθ (min δ 1) (lt_min hδ one_pos)] with z hz
    simp only [prefixAverage, Function.comp_apply]
    exact Outer.avg_sub_le_mul _ _ _ fun i => hpt (θ z) hz _
  · rw [← integral_sub hGi hai, ← integral_const_mul]
    exact abs_integral_le_integral_abs.trans (integral_mono (hGi.sub hai).abs
      ((integrable_expEnv (m + 1) j).const_mul ε) fun u => hpt x (by simpa only [dist_self] using lt_min hδ one_pos) u)

/-- On a typical prefix, averages of f(Λu) for continuous controlled f converge to E f(Aξ) along any Λ whose ΛΛᵀ
tends to AAᵀ: no convergence of Λ itself and no pivot condition. -/
theorem Typical.tendsto_mv (hE : Typical k E) {ι : Type*} {l : Filter ι} {N : ι → ℕ} (hN : Tendsto N l atTop)
    {Λ : ι → Fin k → Fin k → ℝ} {A : Fin k → Fin k → ℝ}
    (hg : ∀ a b, Tendsto (fun z => ∑ t, Λ z a t * Λ z b t) l (𝓝 (∑ t, A a t * A b t)))
    {f : (Fin k → ℝ) → ℝ} (hc : Continuous f) (hf : Controlled f) :
    Tendsto (fun z => prefixAverage k (fun u => f (mv (Λ z) u)) E (N z)) l (𝓝 (∫ ξ, f (mv A ξ) ∂stdPi k)) := by
  have hsq (B : Fin k → Fin k → ℝ) (a s : Fin k) : B a s ^ 2 ≤ ∑ t, B a t * B a t := by
    rw [sq]
    exact single_le_sum (f := fun t => B a t * B a t) (fun t _ => mul_self_nonneg _) (mem_univ s)
  -- The diagonal of ΛΛᵀ bounds Λ.
  let D := 2 + ∑ a, ∑ t, A a t * A a t
  have hD : 0 ≤ D := add_nonneg zero_le_two (sum_nonneg fun a _ => sum_nonneg fun t _ => mul_self_nonneg _)
  have hb : ∀ᶠ z in l, ‖Λ z‖ ≤ D := by
    filter_upwards [eventually_all.2 fun a => (hg a a).eventually (eventually_le_nhds (lt_add_one _))] with z hz
    refine (pi_norm_le_iff_of_nonneg hD).2 fun a => (pi_norm_le_iff_of_nonneg hD).2 fun s => ?_
    have hA : ∑ t, A a t * A a t ≤ ∑ a, ∑ t, A a t * A a t :=
      single_le_sum (f := fun a => ∑ t, A a t * A a t) (fun a _ => sum_nonneg fun t _ => mul_self_nonneg _)
        (mem_univ a)
    rw [Real.norm_eq_abs]
    nlinarith [hsq (Λ z) a s, hz a, sq_nonneg (|Λ z a s| - 1), sq_abs (Λ z a s)]
  refine tendsto_of_clusterPt (isCompact_closedBall (0 : Fin k → Fin k → ℝ) D)
    (hb.mono fun z h => mem_closedBall_zero_iff.2 h) fun x _ => ?_
  rcases (l ⊓ comap Λ (𝓝 x)).eq_or_neBot with h | h
  · rw [h]
    exact tendsto_bot
  have hθ : Tendsto Λ (l ⊓ comap Λ (𝓝 x)) (𝓝 x) := tendsto_comap.mono_left inf_le_right
  -- A cluster point has the limit Gram matrix, hence the target Gaussian image.
  have hx (a b : Fin k) : ∑ t, x a t * x b t = ∑ t, A a t * A b t :=
    tendsto_nhds_unique ((((continuous_finsetSum _ fun t _ => ((continuous_apply t).comp (continuous_apply a)).mul
      ((continuous_apply t).comp (continuous_apply b))).tendsto x).comp hθ))
      ((hg a b).mono_left inf_le_left)
  rw [← integral_mv_congr hx hc.measurable]
  obtain ⟨β, h0, h2, hβ⟩ := hf.exists_bound
  obtain ⟨A₁, B, hA₁, hB, hfb⟩ := hβ β le_rfl
  let R := (k : ℝ) * (‖x‖ + 1)
  obtain ⟨A', m, j, hle⟩ := le_expEnv (k := k) (B := B * R ^ β) hA₁
    (mul_nonneg hB (Real.rpow_nonneg (by positivity) β)) h0.le h2
  refine hE.tendsto_param (G := fun θ u => f (mv θ u)) (A := A') (m := m) (j := j) (hc.comp (continuous_pi fun a =>
    continuous_finsetSum _ fun b _ => ((continuous_apply b).comp ((continuous_apply a).comp continuous_fst)).mul
      ((continuous_apply b).comp continuous_snd))) (fun y hy u => ?_) (hN.mono_left inf_le_left) hθ
  have hmv : ‖mv y u‖ ≤ R * ‖u‖ := (norm_mv_le y u).trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (norm_le_of_mem_closedBall hy) (Nat.cast_nonneg k)) (norm_nonneg u))
  calc
    |f (mv y u)| ≤ A₁ * Real.exp (B * ‖mv y u‖ ^ β) := hfb _
    _ ≤ A₁ * Real.exp (B * R ^ β * ‖u‖ ^ β) := by
      rw [mul_assoc, ← Real.mul_rpow (by positivity) (norm_nonneg u)]
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left
        (Real.rpow_le_rpow (norm_nonneg _) hmv h0.le) hB)) hA₁
    _ ≤ A' * expEnv m j u := hle u

end TensorEngine.VardimReal.Forward
