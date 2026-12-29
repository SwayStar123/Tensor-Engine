/- The rank-free engine for the shared-innovation coupling (every profile's history built from the same
   innovation rows). On one test-free event of the innovation
   sequence (`Typical`: grid-cell frequencies and the envelopes e^{m‖u‖^β} have their Gaussian limits), or along any
   filter where they do (`TypicalAlong`), prefix averages of a measurable test family with a uniform controlled
   envelope, jointly continuous at almost every point, converge as the parameter converges
   (`TypicalAlong.tendsto_param`). Averages of f(θ, Λu) along any Λ whose ΛΛᵀ converges and θ → x then reach
   E f(x, Aξ) for every A with that limit AAᵀ and f jointly continuous at a.e. point (x, Aξ)
   (`TypicalAlong.tendsto_mv`): ΛΛᵀ bounds Λ, every cluster point has the same Gaussian image (`map_mv_congr`), and no
   pivot or rank condition enters. -/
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
  Programs.Measurable.Controlled.comp_growth hf (by positivity) fun u => (norm_mv_le Λ u).trans
    (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (by positivity))

lemma _root_.TensorEngine.Programs.Measurable.Controlled.memLp_two {f : (Fin k → ℝ) → ℝ} (hm : Measurable f)
    (hf : Controlled f) : MemLp f 2 (stdPi k) :=
  (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2 (by
    simpa only [sq] using TPCor.RowProgram.controlled_integrable_stdPi (f := fun u => f u * f u) (hm.mul hm)
      (hf.mul hf))

/-- Borel controlled functions have Gaussian moments of every order. -/
lemma _root_.TensorEngine.Programs.Measurable.Controlled.memLp_nat {f : (Fin k → ℝ) → ℝ} (hf : Controlled f)
    (hm : Measurable f) (q : ℕ) : MemLp f q (stdPi k) := by
  have hpow (r : ℕ) : Controlled fun u => |f u| ^ r := by
    induction r with
    | zero => simpa only [pow_zero] using controlled_const (k := k) 1
    | succ r ih =>
      have habs : Controlled fun u => |f u| := hf.of_abs_le fun u => (abs_abs (f u)).le
      simpa only [pow_succ] using ih.mul habs
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · simpa using hm.aestronglyMeasurable
  refine (integrable_norm_rpow_iff hm.aestronglyMeasurable (by exact_mod_cast hq.ne')
    (ENNReal.natCast_ne_top q)).1 ?_
  simp only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_eq_abs]
  exact TPCor.RowProgram.controlled_integrable_stdPi (hm.abs.pow_const q) (hpow q)

/-- (1 + ‖u‖)^q is controlled. -/
lemma controlled_one_add_norm_pow (q : ℕ) : Controlled fun u : Fin k → ℝ => (1 + ‖u‖) ^ q := by
  induction q with
  | zero => simpa only [pow_zero] using controlled_const (k := k) 1
  | succ q ih => simpa only [pow_succ] using ih.mul ((controlled_const 1).add controlled_norm)

/-- Pseudo-Lipschitz functions are controlled. -/
lemma _root_.TensorEngine.Limits.PseudoLipschitz.controlled {g : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : Limits.PseudoLipschitz g L p) : Controlled g :=
  ((controlled_const (|g 0| + |L|)).mul (controlled_one_add_norm_pow (p + 1))).of_abs_le fun u =>
    (hg.growth u).trans (le_abs_self _)

/-- The Gaussian image Λξ depends on Λ only through ΛΛᵀ (`map_rows_eq`). -/
lemma map_mv_congr {Λ A : Fin k → Fin k → ℝ} (h : ∀ a b, ∑ t, Λ a t * Λ b t = ∑ t, A a t * A b t) :
    (stdPi k).map (mv Λ) = (stdPi k).map (mv A) :=
  Blocks.map_rows_eq (Matrix.of Λ) (Matrix.of A) (Matrix.ext fun a b => by
    simpa only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply] using h a b)

lemma integral_mv_congr {Λ A : Fin k → Fin k → ℝ} (h : ∀ a b, ∑ t, Λ a t * Λ b t = ∑ t, A a t * A b t)
    {g : (Fin k → ℝ) → ℝ} (hg : Measurable g) : ∫ ξ, g (mv Λ ξ) ∂stdPi k = ∫ ξ, g (mv A ξ) ∂stdPi k := by
  rw [← integral_map (continuous_mv Λ).measurable.aemeasurable hg.aestronglyMeasurable, map_mv_congr h,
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

/-- F converges to x if, for every ε, it is eventually squeezed between two convergent sequences up to ε times a
convergent bound, and their limits are within ε times the bound's limit of x. -/
lemma tendsto_of_sandwich {ι : Type*} {l : Filter ι} {F B : ι → ℝ} {x b : ℝ} (hB : Tendsto B l (𝓝 b))
    (h : ∀ ε > 0, ∃ (Y Z : ι → ℝ) (y w : ℝ), Tendsto Y l (𝓝 y) ∧ Tendsto Z l (𝓝 w) ∧
      (∀ᶠ z in l, Y z - ε * B z ≤ F z ∧ F z ≤ Z z + ε * B z) ∧ x - ε * b ≤ y ∧ w ≤ x + ε * b) :
    Tendsto F l (𝓝 x) := by
  refine Metric.tendsto_nhds.2 fun δ hδ => ?_
  let ε := δ / (3 * (|b| + 1))
  have hε : 0 < ε := by positivity
  have hεb : ε * (|b| + 1) = δ / 3 := by
    simp only [ε]
    field_simp
  obtain ⟨Y, Z, y, w, hY, hZ, hF, hy, hw⟩ := h ε hε
  filter_upwards [Metric.tendsto_nhds.1 hY (δ / 3) (by positivity), Metric.tendsto_nhds.1 hZ (δ / 3) (by positivity),
    Metric.tendsto_nhds.1 hB 1 one_pos, hF] with z h1 h2 h3 h4
  rw [Real.dist_eq] at h1 h2 h3 ⊢
  have hBz : ε * B z ≤ δ / 3 := by
    rw [← hεb]
    exact mul_le_mul_of_nonneg_left (by linarith [(abs_lt.mp h3).2, le_abs_self b]) hε.le
  have hyb : ε * b ≤ δ / 3 := by
    rw [← hεb]
    exact mul_le_mul_of_nonneg_left (by linarith [le_abs_self b]) hε.le
  rw [abs_lt]
  constructor <;> linarith [(abs_lt.mp h1).1, (abs_lt.mp h2).2, h4.1, h4.2]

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

/-- Along l, prefix averages of length N of the innovation sequences E reach the Gaussian grid-cell frequencies and
envelope means. -/
def TypicalAlong (k : ℕ) {ι : Type*} (l : Filter ι) (E : ι → ℕ → Fin T → ℝ) (N : ι → ℕ) : Prop :=
  (∀ (q : ℕ) (z : Fin k → ℤ), Tendsto (fun i => prefixAverage k ((cell q z).indicator 1) (E i) (N i)) l
    (𝓝 (∫ ξ, (cell q z).indicator 1 ξ ∂stdPi k))) ∧
  ∀ m j : ℕ, Tendsto (fun i => prefixAverage k (expEnv m j) (E i) (N i)) l (𝓝 (∫ ξ, expEnv m j ξ ∂stdPi k))

/-- The innovation prefix is typical: grid-cell frequencies and envelope averages have their Gaussian limits. -/
def Typical (k : ℕ) (E : ℕ → Fin T → ℝ) : Prop := TypicalAlong k atTop (fun _ => E) id

lemma TypicalAlong.mono {ι : Type*} {l l' : Filter ι} {E : ι → ℕ → Fin T → ℝ} {N : ι → ℕ}
    (hE : TypicalAlong k l E N) (hl : l' ≤ l) : TypicalAlong k l' E N :=
  ⟨fun q z => (hE.1 q z).mono_left hl, fun m j => (hE.2 m j).mono_left hl⟩

lemma Typical.along {E : ℕ → Fin T → ℝ} (hE : Typical k E) {ι : Type*} {l : Filter ι} {N : ι → ℕ}
    (hN : Tendsto N l atTop) : TypicalAlong k l (fun _ => E) N :=
  ⟨fun q z => (hE.1 q z).comp hN, fun m j => (hE.2 m j).comp hN⟩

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

lemma prefixAverage_le_add {f g h : (Fin k → ℝ) → ℝ} {c : ℝ} (hle : ∀ u, f u ≤ g u + c * h u)
    (E : ℕ → Fin T → ℝ) (M : ℕ) :
    prefixAverage k f E M ≤ prefixAverage k g E M + c * prefixAverage k h E M := by
  simp only [prefixAverage]
  rw [mul_div_assoc', ← add_div, mul_sum, ← sum_add_distrib]
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => hle _) (Nat.cast_nonneg M)

/-- The values of G at parameters within 1/q of x and points within 2/q of the grid point w/q. -/
def nearValues {X : Type*} [PseudoMetricSpace X] (G : X → (Fin k → ℝ) → ℝ) (x : X) (q : ℕ) (w : Fin k → ℤ) :
    Set ℝ :=
  {r | ∃ y v, dist y x ≤ 1 / q ∧ ‖v - fun t => (w t : ℝ) / q‖ ≤ 2 / q ∧ G y v = r}

variable {ι : Type*} {l : Filter ι} {E : ι → ℕ → Fin T → ℝ} {N : ι → ℕ}

/-- **Lemma AB.** Along a typical filter, averages of a measurable test family with an envelope bound uniform near x,
jointly continuous at (x, u) for almost every u, converge as the parameter tends to x (a Riemann sandwich between
cell-wise sup and inf step functions). -/
theorem TypicalAlong.tendsto_param (hE : TypicalAlong k l E N) {X : Type*} [PseudoMetricSpace X]
    {G : X → (Fin k → ℝ) → ℝ} {x : X} (hm : Measurable (G x))
    (hc : ∀ᵐ u ∂stdPi k, ContinuousAt (Function.uncurry G) (x, u)) {A : ℝ} {m j : ℕ}
    (hA : ∀ y ∈ Metric.closedBall x 1, ∀ u, |G y u| ≤ A * expEnv m j u) {θ : ι → X} (hθ : Tendsto θ l (𝓝 x)) :
    Tendsto (fun z => prefixAverage k (G (θ z)) (E z) (N z)) l (𝓝 (∫ ξ, G x ξ ∂stdPi k)) := by
  have hH (u : Fin k → ℝ) : 0 ≤ expEnv (m + 1) j u := (Real.exp_pos _).le
  have hHi : Integrable (expEnv (m + 1) j) (stdPi k) := integrable_expEnv (m + 1) j
  have hx1 : x ∈ Metric.closedBall x 1 := Metric.mem_closedBall_self zero_le_one
  have hGi : Integrable (G x) (stdPi k) :=
    ((integrable_expEnv m j).const_mul A).mono' hm.aestronglyMeasurable
      (Eventually.of_forall fun u => (Real.norm_eq_abs _).trans_le (hA x hx1 u))
  refine tendsto_of_sandwich ((hE.2 (m + 1) j).add_const 1) fun ε hε => ?_
  -- Beyond the radius R the envelope bound is ε-small against e^{(m+1)‖u‖^β}.
  obtain ⟨R₀, hR₀⟩ := exists_nat_ge (A / ε)
  let R := R₀ + 1
  have htail (y : X) (hy : y ∈ Metric.closedBall x 1) (u : Fin k → ℝ) (hu : (R : ℝ) ≤ ‖u‖) :
      |G y u| ≤ ε * expEnv (m + 1) j u := by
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
      _ = ε * expEnv (m + 1) j u := by
        simp only [expEnv, Nat.cast_succ]
        rw [mul_assoc, ← Real.exp_add]
        ring_nf
  have hq1 {q : ℕ} (hq : 0 < q) : 1 / (q : ℝ) ≤ 1 := (div_le_one (Nat.cast_pos.2 hq)).2 (Nat.one_le_cast.2 hq)
  have hnb (q : ℕ) (w : Fin k → ℤ) : G x (fun t => (w t : ℝ) / q) ∈ nearValues G x q w :=
    ⟨x, _, by rw [dist_self]; positivity, by rw [sub_self, norm_zero]; positivity, rfl⟩
  -- On the box the near values are bounded by the envelope at radius R + 2.
  let M := |A| * Real.exp (m * ((R : ℝ) + 2) ^ envExp j)
  have hM : 0 ≤ M := mul_nonneg (abs_nonneg A) (Real.exp_pos _).le
  have hbound {q : ℕ} (hq : 0 < q) {w : Fin k → ℤ} (hw : w ∈ gridBox k q R) {r : ℝ} (hr : r ∈ nearValues G x q w) :
      |r| ≤ M := by
    obtain ⟨y, v, hy, hv, rfl⟩ := hr
    have hv' : ‖v‖ ≤ R + 2 := by
      have h1 := norm_sub_norm_le v fun t => (w t : ℝ) / q
      have h2 := norm_grid_le hq hw
      have h3 : 2 / (q : ℝ) ≤ 2 := div_le_self zero_le_two (Nat.one_le_cast.2 hq)
      linarith
    calc
      |G y v| ≤ A * expEnv m j v := hA y (Metric.mem_closedBall.2 (hy.trans (hq1 hq))) v
      _ ≤ |A| * expEnv m j v := mul_le_mul_of_nonneg_right (le_abs_self A) (Real.exp_pos _).le
      _ ≤ M := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left
          (Real.rpow_le_rpow (norm_nonneg v) hv' (by linarith [one_le_envExp j])) (Nat.cast_nonneg m)))
          (abs_nonneg A)
  have hbdd {q : ℕ} (hq : 0 < q) {w : Fin k → ℤ} (hw : w ∈ gridBox k q R) :
      BddAbove (nearValues G x q w) ∧ BddBelow (nearValues G x q w) :=
    ⟨⟨M, fun r hr => (abs_le.1 (hbound hq hw hr)).2⟩, ⟨-M, fun r hr => (abs_le.1 (hbound hq hw hr)).1⟩⟩
  have hmem {q : ℕ} (hq : 0 < q) {w : Fin k → ℤ} (hw : w ∈ gridBox k q R) {r : ℝ}
      (hr : r ∈ nearValues G x q w) : sInf (nearValues G x q w) ≤ r ∧ r ≤ sSup (nearValues G x q w) :=
    ⟨csInf_le (hbdd hq hw).2 hr, le_csSup (hbdd hq hw).1 hr⟩
  have henv {q : ℕ} (hq : 0 < q) {w : Fin k → ℤ} (hw : w ∈ gridBox k q R) :
      sInf (nearValues G x q w) ≤ sSup (nearValues G x q w) ∧ sSup (nearValues G x q w) ≤ M ∧
        -M ≤ sInf (nearValues G x q w) :=
    ⟨(hmem hq hw (hnb q w)).1.trans (hmem hq hw (hnb q w)).2,
      csSup_le ⟨_, hnb q w⟩ fun r hr => (abs_le.1 (hbound hq hw hr)).2,
      le_csInf ⟨_, hnb q w⟩ fun r hr => (abs_le.1 (hbound hq hw hr)).1⟩
  -- The upper and lower step functions, and their cell-frequency limits.
  let U (q : ℕ) (u : Fin k → ℝ) := ∑ w ∈ gridBox k q R, sSup (nearValues G x q w) * (cell q w).indicator 1 u
  let L (q : ℕ) (u : Fin k → ℝ) := ∑ w ∈ gridBox k q R, sInf (nearValues G x q w) * (cell q w).indicator 1 u
  have hci (q : ℕ) (w : Fin k → ℤ) : Integrable ((cell q w).indicator (1 : (Fin k → ℝ) → ℝ)) (stdPi k) :=
    (integrable_const (1 : ℝ)).indicator (measurableSet_cell q w)
  have hgi (q : ℕ) (v : (Fin k → ℤ) → ℝ) :
      Integrable (fun u => ∑ w ∈ gridBox k q R, v w * (cell q w).indicator 1 u) (stdPi k) :=
    integrable_finsetSum _ fun w _ => (hci q w).const_mul _
  have hgrid (q : ℕ) (v : (Fin k → ℤ) → ℝ) :
      Tendsto (fun z => prefixAverage k (fun u => ∑ w ∈ gridBox k q R, v w * (cell q w).indicator 1 u) (E z) (N z)) l
        (𝓝 (∫ u, ∑ w ∈ gridBox k q R, v w * (cell q w).indicator 1 u ∂stdPi k)) := by
    have hsplit (E' : ℕ → Fin T → ℝ) (M : ℕ) :
        prefixAverage k (fun u => ∑ w ∈ gridBox k q R, v w * (cell q w).indicator 1 u) E' M =
          ∑ w ∈ gridBox k q R, v w * prefixAverage k ((cell q w).indicator 1) E' M := by
      simp only [prefixAverage, mul_sum, ← sum_div, mul_div_assoc']
      rw [sum_comm]
    simp only [hsplit]
    rw [integral_finsetSum _ fun w _ => (hci q w).const_mul _]
    simp only [integral_const_mul]
    exact tendsto_finsetSum _ fun w _ => (hE.1 q w).const_mul _
  -- Every parameter 1/q-near x is sandwiched, up to the tail.
  have hsand {q : ℕ} (hq : 0 < q) {y : X} (hy : dist y x ≤ 1 / q) (u : Fin k → ℝ) :
      L q u - ε * expEnv (m + 1) j u ≤ G y u ∧ G y u ≤ U q u + ε * expEnv (m + 1) j u := by
    have hεH := mul_nonneg hε.le (hH u)
    simp only [U, L, sum_cell_indicator]
    split_ifs with hw
    · have h := hmem hq hw (r := G y u) ⟨y, u, hy, (norm_sub_grid_le hq u).trans
        (div_le_div_of_nonneg_right (by norm_num) (Nat.cast_nonneg q)), rfl⟩
      constructor <;> linarith [h.1, h.2]
    · have h := abs_le.1 (htail y (Metric.mem_closedBall.2 (hy.trans (hq1 hq))) u (le_norm_of_grid_not_mem hq hw))
      constructor <;> linarith [h.1, h.2]
  -- The sandwich closes in mean: U_q - L_q → 0 at every continuity point, dominated by 2M.
  have hgap : Tendsto (fun q : ℕ => ∫ u, (U (q + 1) u - L (q + 1) u) ∂stdPi k) atTop (𝓝 0) := by
    have hb (q : ℕ) (u : Fin k → ℝ) : ‖U (q + 1) u - L (q + 1) u‖ ≤ 2 * M := by
      simp only [U, L, sum_cell_indicator, Real.norm_eq_abs]
      split_ifs with hw
      · obtain ⟨h1, h2, h3⟩ := henv (by omega) hw
        rw [abs_le]
        constructor <;> linarith
      · simp only [sub_self, abs_zero]
        linarith
    have hl : ∀ᵐ u ∂stdPi k, Tendsto (fun q : ℕ => U (q + 1) u - L (q + 1) u) atTop (𝓝 0) := by
      filter_upwards [hc] with u hu
      refine Metric.tendsto_atTop.2 fun η hη => ?_
      obtain ⟨δ, hδ, hδG⟩ := Metric.continuousAt_iff.1 hu (η / 3) (by positivity)
      obtain ⟨q₀, hq₀⟩ := exists_nat_one_div_lt (show 0 < δ / 3 by positivity)
      refine ⟨q₀, fun q hq => ?_⟩
      have hqδ : 1 / ((q + 1 : ℕ) : ℝ) < δ / 3 := lt_of_le_of_lt (one_div_le_one_div_of_le (by positivity)
        (by push_cast; linarith [(Nat.cast_le.2 hq : (q₀ : ℝ) ≤ q)])) hq₀
      have hnear {g : Fin k → ℝ} (hg : ‖u - g‖ ≤ 1 / ((q + 1 : ℕ) : ℝ)) {y : X} {v : Fin k → ℝ}
          (hy : dist y x ≤ 1 / ((q + 1 : ℕ) : ℝ)) (hv : ‖v - g‖ ≤ 2 / ((q + 1 : ℕ) : ℝ)) :
          |G y v - G x u| < η / 3 := by
        have h1 := norm_sub_le_norm_sub_add_norm_sub v g u
        rw [norm_sub_rev g u] at h1
        have h2 : 2 / ((q + 1 : ℕ) : ℝ) = 2 * (1 / ((q + 1 : ℕ) : ℝ)) := by ring
        have h3 : dist (y, v) (x, u) < δ := by
          rw [Prod.dist_eq, dist_eq_norm v u]
          exact max_lt (by linarith) (by linarith)
        simpa only [Real.dist_eq, Function.uncurry_apply_pair] using hδG h3
      simp only [U, L, sum_cell_indicator, Real.dist_eq, sub_zero]
      split_ifs with hw
      · have hg := norm_sub_grid_le (by omega : 0 < q + 1) u
        have hup : sSup (nearValues G x (q + 1) fun t => ⌊((q + 1 : ℕ) : ℝ) * u t⌋) ≤ G x u + η / 3 :=
          csSup_le ⟨_, hnb _ _⟩ fun r hr => by
            obtain ⟨y, v, hy, hv, rfl⟩ := hr
            linarith [(abs_lt.1 (hnear hg hy hv)).2]
        have hlo : G x u - η / 3 ≤ sInf (nearValues G x (q + 1) fun t => ⌊((q + 1 : ℕ) : ℝ) * u t⌋) :=
          le_csInf ⟨_, hnb _ _⟩ fun r hr => by
            obtain ⟨y, v, hy, hv, rfl⟩ := hr
            linarith [(abs_lt.1 (hnear hg hy hv)).1]
        have h := (henv (by omega) hw).1
        rw [abs_lt]
        constructor <;> linarith
      · simpa using hη
    simpa only [integral_zero] using tendsto_integral_of_dominated_convergence (μ := stdPi k)
      (F := fun q u => U (q + 1) u - L (q + 1) u) (f := fun _ => 0) (fun _ => 2 * M)
      (fun q => ((hgi _ _).sub (hgi _ _)).aestronglyMeasurable) (integrable_const _)
      (fun q => ae_of_all _ (hb q)) hl
  obtain ⟨q₀, hq₀⟩ := (hgap.eventually (Iic_mem_nhds hε)).exists
  have hq : 0 < q₀ + 1 := by omega
  have hUi : Integrable (U (q₀ + 1)) (stdPi k) := hgi _ _
  have hLi : Integrable (L (q₀ + 1)) (stdPi k) := hgi _ _
  have hint : ∫ u, U (q₀ + 1) u ∂stdPi k - ∫ u, L (q₀ + 1) u ∂stdPi k ≤ ε := by
    rw [← integral_sub hUi hLi]
    exact hq₀
  have hgx := hsand hq (y := x) (by rw [dist_self]; positivity)
  have hL := integral_mono hLi (hGi.add (hHi.const_mul ε)) fun u => by
    simp only [Pi.add_apply]
    linarith [(hgx u).1]
  have hU := integral_mono (hGi.sub (hHi.const_mul ε)) hUi fun u => by
    simp only [Pi.sub_apply]
    linarith [(hgx u).2]
  rw [integral_add' hGi (hHi.const_mul ε), integral_const_mul] at hL
  rw [integral_sub' hGi (hHi.const_mul ε), integral_const_mul] at hU
  refine ⟨fun z => prefixAverage k (L (q₀ + 1)) (E z) (N z), fun z => prefixAverage k (U (q₀ + 1)) (E z) (N z),
    ∫ u, L (q₀ + 1) u ∂stdPi k, ∫ u, U (q₀ + 1) u ∂stdPi k, hgrid (q₀ + 1) fun w => sInf (nearValues G x (q₀ + 1) w),
    hgrid (q₀ + 1) fun w => sSup (nearValues G x (q₀ + 1) w), ?_, by rw [mul_add_one]; linarith,
    by rw [mul_add_one]; linarith⟩
  filter_upwards [Metric.tendsto_nhds.1 hθ (1 / ((q₀ + 1 : ℕ) : ℝ)) (by positivity)] with z hz
  have h1 := prefixAverage_le_add (fun u => (hsand hq hz.le u).2) (E z) (N z)
  have h2 := prefixAverage_le_add (f := L (q₀ + 1)) (g := G (θ z)) (h := expEnv (m + 1) j) (c := ε)
    (fun u => by linarith [(hsand hq hz.le u).1]) (E z) (N z)
  rw [mul_add_one]
  constructor <;> linarith

/-- Along a typical filter, averages of f(θ, Λu) converge to E f(x, Aξ) as θ → x along any Λ whose ΛΛᵀ tends to
AAᵀ, for f(x, ·) Borel, f(y, ·) under one controlled envelope for y near x, and f jointly continuous at (x, Aξ) for
a.e. ξ: no convergence of Λ itself and no pivot condition. -/
theorem TypicalAlong.tendsto_mv (hE : TypicalAlong k l E N) {Λ : ι → Fin k → Fin k → ℝ} {A : Fin k → Fin k → ℝ}
    (hg : ∀ a b, Tendsto (fun z => ∑ t, Λ z a t * Λ z b t) l (𝓝 (∑ t, A a t * A b t)))
    {X : Type*} [PseudoMetricSpace X] {f : X → (Fin k → ℝ) → ℝ} {x : X} {θ : ι → X} (hθ : Tendsto θ l (𝓝 x))
    (hm : Measurable (f x)) (hf : ∃ g, Controlled g ∧ ∀ y ∈ Metric.closedBall x 1, ∀ v, |f y v| ≤ g v)
    (hc : ∀ᵐ ξ ∂stdPi k, ContinuousAt (Function.uncurry f) (x, mv A ξ)) :
    Tendsto (fun z => prefixAverage k (fun u => f (θ z) (mv (Λ z) u)) (E z) (N z)) l
      (𝓝 (∫ ξ, f x (mv A ξ) ∂stdPi k)) := by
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
    (hb.mono fun z h => mem_closedBall_zero_iff.2 h) fun B₀ _ => ?_
  rcases (l ⊓ comap Λ (𝓝 B₀)).eq_or_neBot with h | h
  · rw [h]
    exact tendsto_bot
  have hΛ : Tendsto Λ (l ⊓ comap Λ (𝓝 B₀)) (𝓝 B₀) := tendsto_comap.mono_left inf_le_right
  -- A cluster point has the limit Gram matrix, hence the target Gaussian image.
  have hx (a b : Fin k) : ∑ t, B₀ a t * B₀ b t = ∑ t, A a t * A b t :=
    tendsto_nhds_unique ((((continuous_finsetSum _ fun t _ => ((continuous_apply t).comp (continuous_apply a)).mul
      ((continuous_apply t).comp (continuous_apply b))).tendsto B₀).comp hΛ))
      ((hg a b).mono_left inf_le_left)
  rw [← integral_mv_congr hx hm]
  -- The discontinuity set is Borel, so continuity a.e. passes to the common Gaussian image of B₀.
  have hs : MeasurableSet {w | ContinuousAt (Function.uncurry f) (x, w)} :=
    ((IsGδ.setOfPred_continuousAt (Function.uncurry f)).preimage (continuous_const.prodMk continuous_id)).measurableSet
  have hcx : ∀ᵐ ξ ∂stdPi k, ContinuousAt (Function.uncurry f) (x, mv B₀ ξ) := by
    refine (ae_map_iff (continuous_mv B₀).measurable.aemeasurable hs).1 ?_
    rw [map_mv_congr hx]
    exact (ae_map_iff (continuous_mv A).measurable.aemeasurable hs).2 hc
  obtain ⟨g, hgc, hfg⟩ := hf
  obtain ⟨β, h0, h2, hβ⟩ := hgc.exists_bound
  obtain ⟨A₁, B, hA₁, hB, hgb⟩ := hβ β le_rfl
  let R := (k : ℝ) * (‖B₀‖ + 1)
  obtain ⟨A', m, j, hle⟩ := le_expEnv (k := k) (B := B * R ^ β) hA₁
    (mul_nonneg hB (Real.rpow_nonneg (by positivity) β)) h0.le h2
  have hmv : Continuous fun q : (X × (Fin k → Fin k → ℝ)) × (Fin k → ℝ) => (q.1.1, mv q.1.2 q.2) :=
    continuous_fst.fst.prodMk (continuous_pi fun a => continuous_finsetSum _ fun b _ =>
      ((continuous_apply b).comp ((continuous_apply a).comp continuous_fst.snd)).mul
        ((continuous_apply b).comp continuous_snd))
  have hcont : ∀ᵐ ξ ∂stdPi k, ContinuousAt (Function.uncurry fun (q : X × (Fin k → Fin k → ℝ)) u => f q.1 (mv q.2 u))
      ((x, B₀), ξ) :=
    hcx.mono fun ξ h => ContinuousAt.comp (g := Function.uncurry f) (x := ((x, B₀), ξ)) h hmv.continuousAt
  have hpar : Tendsto (fun z => (θ z, Λ z)) (l ⊓ comap Λ (𝓝 B₀)) (𝓝 (x, B₀)) :=
    (hθ.mono_left inf_le_left).prodMk_nhds hΛ
  refine (hE.mono (inf_le_left : l ⊓ comap Λ (𝓝 B₀) ≤ l)).tendsto_param
    (G := fun (q : X × (Fin k → Fin k → ℝ)) u => f q.1 (mv q.2 u))
    (x := (x, B₀)) (θ := fun z => (θ z, Λ z)) (A := A') (m := m) (j := j)
    (hm.comp (continuous_mv B₀).measurable) hcont (fun y hy u => ?_) hpar
  have hy' := Metric.mem_closedBall.1 hy
  rw [Prod.dist_eq, max_le_iff] at hy'
  have hmv : ‖mv y.2 u‖ ≤ R * ‖u‖ := (norm_mv_le y.2 u).trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (norm_le_of_mem_closedBall (Metric.mem_closedBall.2 hy'.2)) (Nat.cast_nonneg k))
      (norm_nonneg u))
  calc
    |f y.1 (mv y.2 u)| ≤ |g (mv y.2 u)| := (hfg y.1 (Metric.mem_closedBall.2 hy'.1) _).trans (le_abs_self _)
    _ ≤ A₁ * Real.exp (B * ‖mv y.2 u‖ ^ β) := hgb _
    _ ≤ A₁ * Real.exp (B * R ^ β * ‖u‖ ^ β) := by
      rw [mul_assoc, ← Real.mul_rpow (by positivity) (norm_nonneg u)]
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left
        (Real.rpow_le_rpow (norm_nonneg _) hmv h0.le) hB)) hA₁
    _ ≤ A' * expEnv m j u := hle u

/-- `TypicalAlong.tendsto_mv` with no parameter: a Borel controlled f, continuous at a.e. point Aξ. -/
theorem TypicalAlong.tendsto_mv_fixed (hE : TypicalAlong k l E N) {Λ : ι → Fin k → Fin k → ℝ}
    {A : Fin k → Fin k → ℝ}
    (hg : ∀ a b, Tendsto (fun z => ∑ t, Λ z a t * Λ z b t) l (𝓝 (∑ t, A a t * A b t)))
    {f : (Fin k → ℝ) → ℝ} (hm : Measurable f) (hf : Controlled f) (hc : ∀ᵐ ξ ∂stdPi k, ContinuousAt f (mv A ξ)) :
    Tendsto (fun z => prefixAverage k (fun u => f (mv (Λ z) u)) (E z) (N z)) l (𝓝 (∫ ξ, f (mv A ξ) ∂stdPi k)) :=
  hE.tendsto_mv hg (f := fun _ : Unit => f) (θ := fun _ => ()) tendsto_const_nhds hm
    ⟨fun v => |f v|, hf.of_abs_le fun _ => (abs_abs _).le, fun _ _ _ => le_rfl⟩
    (hc.mono fun _ h => ContinuousAt.comp (x := ((), _)) h continuousAt_snd)

end TensorEngine.VardimReal.Forward
