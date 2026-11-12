/- TP3's convergence in distribution (docs/papers/tp3.md [X:89-116]) for moment-free NETSOR⊤, uniformly over
   injective tuples of rows. `rows_prod`: E ∏_i f_i(row_(β_i)) → ∏_i E f_i(Z) for bounded pseudo-Lipschitz f_i (the
   row law is `Blocks.Exchangeable`, so `Blocks.exchangeable_sampling_error` compares with the product of the
   averages). `rows_dist`: the r×k matrix → r iid copies of Z (tightness from the rows' first moments; the algebra
   spanned by such products separates points: `ProbabilityMeasure.tendsto_of_tight_of_separatesPoints`). -/
import Mathlib.MeasureTheory.Measure.LevyConvergence
import TensorEngine.Proofs.ProgramsModes.Mean

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped BoundedContinuousFunction

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K : ℕ}

lemma pl_const_mul {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) (a : ℝ) :
    Limits.PseudoLipschitz (fun u => a * f u) (|a| * |L|) p := fun u v => by
  rw [← mul_sub, abs_mul, mul_assoc, mul_assoc]
  exact mul_le_mul_of_nonneg_left (by simpa only [mul_assoc] using hf.abs_const u v) (abs_nonneg _)

/-- **r distinct rows converge jointly to r iid copies of Z** on products of bounded pseudo-Lipschitz tests,
    uniformly over injective tuples. -/
theorem rows_prod (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {r : ℕ}
    {f : Fin r → (Fin K → ℝ) → ℝ} (hf : ∀ i, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (f i) L p)
    (hb : ∀ i, ∃ C, ∀ x, |f i x| ≤ C) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n in atTop, ∀ β : Fin r → Fin n, Function.Injective β →
      |∫ Ws, ∏ i, f i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∏ i, limT mat tr σ φ K (f i)| < ε := by
  have hφm := measurable_phi hφ
  choose Cs hCs using hb
  choose Ls ps hpl using hf
  set C : ℝ := 1 + ∑ i, |Cs i|
  have hC0 : 0 < C := by linarith [sum_nonneg fun i (_ : i ∈ univ) => abs_nonneg (Cs i)]
  have hfC : ∀ i x, |f i x| ≤ C := fun i x => (hCs i x).trans ((le_abs_self _).trans (by
    linarith [single_le_sum (f := fun i => |Cs i|) (fun _ _ => abs_nonneg _) (mem_univ i)]))
  -- the tests scaled into [-1, 1]
  set g : Fin r → (Fin K → ℝ) → ℝ := fun i x => C⁻¹ * f i x
  have hg1 : ∀ i x, |g i x| ≤ 1 := fun i x => by
    rw [abs_mul, abs_inv, abs_of_pos hC0, inv_mul_le_iff₀ hC0, mul_one]
    exact hfC i x
  have hgpl : ∀ i, Limits.PseudoLipschitz (g i) (|C⁻¹| * |Ls i|) (ps i) := fun i => pl_const_mul (hpl i) _
  have hgm : ∀ i, Measurable (g i) := fun i => (hgpl i).continuous.measurable
  have hG : ∀ n, Measurable (gvarsT mat tr σ φ n K) := fun n =>
    measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K
  -- the row law is exchangeable
  set μ : ∀ n, Measure (Fin n → Fin K → ℝ) := fun n => (matsLaw M n).map (gvarsT mat tr σ φ n K)
  have hex : ∀ n, Blocks.Exchangeable (μ n) := fun n π => by
    rw [Measure.map_map (measurable_pi_iff.2 fun i => measurable_pi_apply _) (hG n)]
    exact rows_exchangeable mat tr σ φ hφm π K
  set c : Fin r → ℝ := fun i => limT mat tr σ φ K (g i)
  have havg : ∀ i, CvP μ (fun n x => (∑ j, g i (x j)) / n) (c i) := fun i ε hε =>
    ((master_lr (mat := mat) (tr := tr) (σ := σ) hφ (hgpl i)).1 ε hε).congr fun n =>
      (Measure.map_apply (hG n) (measurableSet_le measurable_const
        (((Finset.measurable_sum _ fun j _ => (hgm i).comp (measurable_pi_apply j)).div_const _).sub
          measurable_const).abs)).symm
  -- the product of the averages
  set A : ∀ n, (Fin n → Fin K → ℝ) → ℝ := fun n x => ∏ i, ((∑ j, g i (x j)) / n)
  have hAI : Tendsto (fun n => ∫ x, A n x ∂μ n) atTop (𝓝 (∏ i, c i)) :=
    Blocks.integral_tendsto_of_cvp μ A (fun n => Finset.measurable_prod _ fun i _ =>
        (Finset.measurable_sum _ fun j _ => (hgm i).comp (measurable_pi_apply j)).div_const _) zero_le_one
      (fun n x => Blocks.abs_prod_le_one _ fun i => Blocks.abs_average_le_one _ fun j => hg1 i _)
      (Blocks.cvp_finset_prod univ fun i _ => havg i)
  have hpow : 0 < C ^ r := pow_pos hC0 r
  have hlimf : ∀ i, limT mat tr σ φ K (f i) = C * c i := fun i => by
    simp only [c, g, limT, integral_const_mul]
    field_simp
  have hpf : ∀ {n : ℕ} (G : Fin n → Fin K → ℝ) (β : Fin r → Fin n),
      ∏ i, f i (G (β i)) = C ^ r * ∏ i, g i (G (β i)) := fun G β => by
    simp only [g, prod_mul_distrib, prod_const, card_univ, Fintype.card_fin, inv_pow]
    field_simp
  filter_upwards [(tendsto_order.1 ((Blocks.sampling_error_tendsto r).const_mul (C ^ r))).2 (ε / 2)
      (by simpa using half_pos hε),
    (tendsto_order.1 (((hAI.sub_const (∏ i, c i)).abs).const_mul (C ^ r))).2 (ε / 2)
      (by simpa using half_pos hε), eventually_ge_atTop 1] with n h1 h2 hn β hβ
  have herr := Blocks.exchangeable_sampling_error hn (μ n) (hex n) g hgm hg1 ⟨β, hβ⟩
  have hint : ∫ x, ∏ i, g i (x ((⟨β, hβ⟩ : Fin r ↪ Fin n) i)) ∂μ n =
      ∫ Ws, ∏ i, g i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n :=
    integral_map (hG n).aemeasurable (Finset.measurable_prod _ fun i _ =>
      (hgm i).comp (measurable_pi_apply _)).aestronglyMeasurable
  rw [hint] at herr
  have hval : ∫ Ws, ∏ i, f i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∏ i, limT mat tr σ φ K (f i) =
      C ^ r * ((∫ Ws, ∏ i, g i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∫ x, A n x ∂μ n)
        + (∫ x, A n x ∂μ n - ∏ i, c i)) := by
    simp_rw [hpf, hlimf, prod_mul_distrib, prod_const, card_univ, Fintype.card_fin, integral_const_mul]
    ring
  rw [hval, abs_mul, abs_of_pos hpow]
  calc C ^ r * |(∫ Ws, ∏ i, g i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∫ x, A n x ∂μ n)
        + (∫ x, A n x ∂μ n - ∏ i, c i)|
      ≤ C ^ r * (2 * (1 - (n.descFactorial r : ℝ) / (n : ℝ) ^ r)) + C ^ r * |∫ x, A n x ∂μ n - ∏ i, c i| := by
        rw [← mul_add]
        refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add ?_ le_rfl)) hpow.le
        rw [abs_sub_comm]
        exact herr
    _ < ε / 2 + ε / 2 := add_lt_add h1 h2
    _ = ε := add_halves ε

lemma pl_mul {k : ℕ} {f h : (Fin k → ℝ) → ℝ} {Lf Lh Cf Ch : ℝ} {pf ph : ℕ} (hf : Limits.PseudoLipschitz f Lf pf)
    (hh : Limits.PseudoLipschitz h Lh ph) (hCf : ∀ x, |f x| ≤ Cf) (hCh : ∀ x, |h x| ≤ Ch) :
    Limits.PseudoLipschitz (fun u => f u * h u) (|Cf| * |Lh| + |Ch| * |Lf|) (pf + ph) := fun u v => by
  have hB : (1 : ℝ) ≤ 1 + ‖u‖ + ‖v‖ := by linarith [norm_nonneg u, norm_nonneg v]
  set B := 1 + ‖u‖ + ‖v‖
  set d := ‖u - v‖
  have hd : 0 ≤ d := norm_nonneg _
  have q1 : |Cf| * (|Lh| * B ^ ph * d) ≤ |Cf| * |Lh| * B ^ (pf + ph) * d := by
    calc |Cf| * (|Lh| * B ^ ph * d) = (|Cf| * |Lh| * d) * B ^ ph := by ring
      _ ≤ (|Cf| * |Lh| * d) * B ^ (pf + ph) :=
          mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hB (by omega)) (by positivity)
      _ = _ := by ring
  have q2 : |Ch| * (|Lf| * B ^ pf * d) ≤ |Ch| * |Lf| * B ^ (pf + ph) * d := by
    calc |Ch| * (|Lf| * B ^ pf * d) = (|Ch| * |Lf| * d) * B ^ pf := by ring
      _ ≤ (|Ch| * |Lf| * d) * B ^ (pf + ph) :=
          mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hB (by omega)) (by positivity)
      _ = _ := by ring
  calc |f u * h u - f v * h v| = |f u * (h u - h v) + h v * (f u - f v)| := by ring_nf
    _ ≤ |f u| * |h u - h v| + |h v| * |f u - f v| := by
        rw [← abs_mul, ← abs_mul]
        exact abs_add_le _ _
    _ ≤ |Cf| * (|Lh| * B ^ ph * d) + |Ch| * (|Lf| * B ^ pf * d) :=
        add_le_add (mul_le_mul ((hCf u).trans (le_abs_self _)) (hh.abs_const u v) (abs_nonneg _) (abs_nonneg _))
          (mul_le_mul ((hCh v).trans (le_abs_self _)) (hf.abs_const u v) (abs_nonneg _) (abs_nonneg _))
    _ ≤ _ := by linarith

/-- Products of bounded pseudo-Lipschitz tests of the r rows. -/
def prodTests (r K : ℕ) : Set ((Fin r → Fin K → ℝ) →ᵇ ℝ) :=
  {G | ∃ g : Fin r → (Fin K → ℝ) → ℝ, (∀ i, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (g i) L p) ∧
    (∀ i, ∃ C, ∀ x, |g i x| ≤ C) ∧ ∀ x, G x = ∏ i, g i (x i)}

lemma one_mem_prodTests (r K : ℕ) : (1 : (Fin r → Fin K → ℝ) →ᵇ ℝ) ∈ prodTests r K :=
  ⟨fun _ _ => 1, fun _ => ⟨0, 0, fun u v => by simp⟩, fun _ => ⟨1, fun _ => by simp⟩, fun _ => by simp⟩

lemma mul_mem_prodTests {r K : ℕ} {G H : (Fin r → Fin K → ℝ) →ᵇ ℝ} (hG : G ∈ prodTests r K)
    (hH : H ∈ prodTests r K) : G * H ∈ prodTests r K := by
  obtain ⟨g, hgpl, hgb, hgG⟩ := hG
  obtain ⟨h, hhpl, hhb, hhH⟩ := hH
  choose Lg pg hLg using hgpl
  choose Lh ph hLh using hhpl
  choose Cg hCg using hgb
  choose Ch hCh using hhb
  refine ⟨fun i u => g i u * h i u, fun i => ⟨_, _, pl_mul (hLg i) (hLh i) (hCg i) (hCh i)⟩,
    fun i => ⟨Cg i * Ch i, fun x => ?_⟩, fun x => ?_⟩
  · rw [abs_mul]
    exact mul_le_mul (hCg i x) (hCh i x) (abs_nonneg _) ((abs_nonneg _).trans (hCg i x))
  · simp only [BoundedContinuousFunction.coe_mul, Pi.mul_apply, hgG, hhH, prod_mul_distrib]

lemma mem_span_prodTests {r K : ℕ} {G : (Fin r → Fin K → ℝ) →ᵇ ℝ} (hG : G ∈ StarAlgebra.adjoin ℝ (prodTests r K)) :
    G ∈ Submodule.span ℝ (prodTests r K) := by
  induction hG using StarAlgebra.adjoin_induction with
  | mem x hx => exact Submodule.subset_span hx
  | algebraMap a =>
    rw [Algebra.algebraMap_eq_smul_one]
    exact Submodule.smul_mem _ a (Submodule.subset_span (one_mem_prodTests r K))
  | add x y _ _ hx hy => exact Submodule.add_mem _ hx hy
  | mul x y _ _ hx hy =>
    have h := Submodule.mul_mem_mul hx hy
    rw [Submodule.span_mul_span] at h
    exact Submodule.span_mono (by rintro _ ⟨a, ha, b, hb, rfl⟩; exact mul_mem_prodTests ha hb) h
  | star x _ hx =>
    have : star x = x := by
      ext z
      simp
    rwa [this]

/-- The clipped coordinate x_(i,s), a product test separating any two matrices that differ there. -/
lemma exists_prodTest_ne {r K : ℕ} {x y : Fin r → Fin K → ℝ} (hxy : x ≠ y) :
    ∃ G ∈ prodTests r K, G x ≠ G y := by
  classical
  obtain ⟨i, hi⟩ := Function.ne_iff.1 hxy
  obtain ⟨s, hs⟩ := Function.ne_iff.1 hi
  set D := |x i s| + |y i s|
  have hD : 0 ≤ D := by positivity
  set cl : ℝ → ℝ := fun t => max (min t D) (-D)
  have hcl : ∀ t, |t| ≤ D → cl t = t := fun t ht => by
    simp only [cl, min_eq_left (abs_le.1 ht).2, max_eq_left (abs_le.1 ht).1]
  have hclb : ∀ t, |cl t| ≤ D := fun t =>
    abs_le.2 ⟨le_max_right _ _, max_le (min_le_right _ _) (by linarith)⟩
  have hclL : ∀ a b, |cl a - cl b| ≤ |a - b| := fun a b =>
    (abs_max_sub_max_le_abs _ _ _).trans ((abs_min_sub_min_le_max _ _ _ _).trans (by simp))
  have hc : Continuous fun z : Fin r → Fin K → ℝ => cl (z i s) :=
    (((continuous_apply s).comp (continuous_apply i)).min continuous_const).max continuous_const
  refine ⟨BoundedContinuousFunction.ofNormedAddCommGroup _ hc D fun z => (Real.norm_eq_abs _).trans_le (hclb _),
    ⟨fun j u => if j = i then cl (u s) else 1, fun j => ⟨1, 0, fun u v => ?_⟩,
      fun j => ⟨max D 1, fun u => ?_⟩, fun z => ?_⟩, ?_⟩
  · dsimp only
    split_ifs
    · simpa [Real.norm_eq_abs] using (hclL _ _).trans (norm_le_pi_norm (u - v) s)
    · simp
  · dsimp only
    split_ifs
    · exact (hclb _).trans (le_max_left _ _)
    · simp
  · simp
  · simp only [BoundedContinuousFunction.ofNormedAddCommGroup, BoundedContinuousFunction.coe_mk]
    rw [hcl _ (le_add_of_nonneg_right (abs_nonneg _)), hcl _ (le_add_of_nonneg_left (abs_nonneg _))]
    exact hs

/-- **r distinct rows converge in distribution to r iid copies of Z**, uniformly over injective tuples:
    E F(row_(β_1), ..., row_(β_r)) → E F(Z_1, ..., Z_r) for every bounded continuous F of the r×k matrix. -/
theorem rows_dist (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {r : ℕ}
    (F : BoundedContinuousFunction (Fin r → Fin K → ℝ) ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n in atTop, ∀ β : Fin r → Fin n, Function.Injective β →
      |∫ Ws, F (fun i => gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n -
        ∫ ξ, F (fun i => zG mat tr σ φ K (thetaStarG mat tr σ φ K K) (ξ i)) ∂Measure.pi fun _ : Fin r => stdPi K|
        < ε := by
  have hφm := measurable_phi hφ
  have hzG : Measurable (zG mat tr σ φ K (thetaStarG mat tr σ φ K K)) := (continuous_zG mat tr σ φ hφ _).measurable
  have hZ : Measurable fun (ξ : Fin r → Fin K → ℝ) (i : Fin r) => zG mat tr σ φ K (thetaStarG mat tr σ φ K K) (ξ i) :=
    measurable_pi_iff.2 fun i => hzG.comp (measurable_pi_apply i)
  by_contra hne
  obtain ⟨ns, hns, hbad⟩ := extraction_of_frequently_atTop (not_eventually.1 hne)
  choose β hβi hβ using fun j => by simpa only [not_forall, exists_prop] using hbad j
  have hX : ∀ j, Measurable fun Ws (i : Fin r) => gvarsT mat tr σ φ (ns j) K Ws (β j i) := fun j =>
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp
      (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := ns j) K)
  let μs : ℕ → ProbabilityMeasure (Fin r → Fin K → ℝ) := fun j =>
    ⟨(matsLaw M (ns j)).map fun Ws i => gvarsT mat tr σ φ (ns j) K Ws (β j i), inferInstance⟩
  let ν : ProbabilityMeasure (Fin r → Fin K → ℝ) :=
    ⟨(Measure.pi fun _ : Fin r => stdPi K).map fun ξ i => zG mat tr σ φ K (thetaStarG mat tr σ φ K K) (ξ i),
      inferInstance⟩
  have hint : ∀ G : (Fin r → Fin K → ℝ) →ᵇ ℝ,
      (∀ j, ∫ x, G x ∂(μs j : Measure _) =
        ∫ Ws, G (fun i => gvarsT mat tr σ φ (ns j) K Ws (β j i)) ∂matsLaw M (ns j)) ∧
      ∫ x, G x ∂(ν : Measure _) =
        ∫ ξ, G (fun i => zG mat tr σ φ K (thetaStarG mat tr σ φ K K) (ξ i)) ∂Measure.pi fun _ : Fin r => stdPi K :=
    fun G => ⟨fun j => integral_map (hX j).aemeasurable G.continuous.aestronglyMeasurable,
      integral_map hZ.aemeasurable G.continuous.aestronglyMeasurable⟩
  -- products of bounded pseudo-Lipschitz tests converge, hence so does their span
  have hprod : ∀ G ∈ prodTests r K, Tendsto (fun j => ∫ x, G x ∂(μs j : Measure _)) atTop
      (𝓝 (∫ x, G x ∂(ν : Measure _))) := by
    rintro G ⟨g, hgpl, hgb, hgG⟩
    have e1 : ∀ j, ∫ Ws, ∏ i, g i (gvarsT mat tr σ φ (ns j) K Ws (β j i)) ∂matsLaw M (ns j) =
        ∫ x, G x ∂(μs j : Measure _) := fun j => by
      rw [(hint G).1 j]
      simp only [hgG]
    have e2 : ∫ x, G x ∂(ν : Measure _) = ∏ i, limT mat tr σ φ K (g i) := by
      rw [(hint G).2]
      simp only [hgG]
      exact integral_fintype_prod_eq_prod (fun i ξ => g i (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ))
    rw [e2]
    refine Tendsto.congr e1 (Metric.tendsto_atTop.2 fun δ hδ => ?_)
    obtain ⟨N, hN⟩ := eventually_atTop.1 (rows_prod (mat := mat) (tr := tr) (σ := σ) hφ hgpl hgb hδ)
    obtain ⟨J, hJ⟩ := eventually_atTop.1 (hns.tendsto_atTop.eventually_ge_atTop N)
    exact ⟨J, fun j hj => by rw [Real.dist_eq]; exact hN _ (hJ j hj) (β j) (hβi j)⟩
  have hspan : ∀ G ∈ Submodule.span ℝ (prodTests r K), Tendsto (fun j => ∫ x, G x ∂(μs j : Measure _)) atTop
      (𝓝 (∫ x, G x ∂(ν : Measure _))) := by
    intro G hG
    induction hG using Submodule.span_induction with
    | mem x hx => exact hprod x hx
    | zero => simp
    | add x y _ _ hx hy =>
      simp only [BoundedContinuousFunction.coe_add, Pi.add_apply]
      simp_rw [integral_add (x.integrable _) (y.integrable _)]
      exact hx.add hy
    | smul a x _ hx =>
      simp only [BoundedContinuousFunction.coe_smul, smul_eq_mul, integral_const_mul]
      exact hx.const_mul a
  -- tightness from the rows' first moments
  have hnpl : Limits.PseudoLipschitz (fun u : Fin K → ℝ => ‖u‖) 1 0 := fun u v => by
    simpa using abs_norm_sub_norm_le u v
  set Bd := limT mat tr σ φ K (fun u => ‖u‖) + 1
  have hmom : ∀ᶠ j in atTop, ∀ i, ∀ R : ℝ, 0 < R →
      matsLaw M (ns j) {Ws | R < ‖gvarsT mat tr σ φ (ns j) K Ws (β j i)‖} ≤ ENNReal.ofReal (Bd / R) := by
    filter_upwards [hns.tendsto_atTop.eventually (row_mean (mat := mat) (tr := tr) (σ := σ) hφ hnpl one_pos)]
      with j hj i R hR
    obtain ⟨hI, hlt⟩ := hj (β j i)
    have hm := mul_meas_ge_le_integral_of_nonneg (Eventually.of_forall fun _ => norm_nonneg _) hI R
    have hle : (matsLaw M (ns j)).real {Ws | R ≤ ‖gvarsT mat tr σ φ (ns j) K Ws (β j i)‖} ≤ Bd / R := by
      rw [le_div_iff₀ hR, mul_comm]
      linarith [(abs_lt.1 hlt).2]
    calc matsLaw M (ns j) {Ws | R < ‖gvarsT mat tr σ φ (ns j) K Ws (β j i)‖}
        ≤ matsLaw M (ns j) {Ws | R ≤ ‖gvarsT mat tr σ φ (ns j) K Ws (β j i)‖} :=
          measure_mono fun _ h => le_of_lt (show R < _ from h)
      _ = ENNReal.ofReal ((matsLaw M (ns j)).real {Ws | R ≤ ‖gvarsT mat tr σ φ (ns j) K Ws (β j i)‖}) :=
          (ofReal_measureReal).symm
      _ ≤ _ := ENNReal.ofReal_le_ofReal hle
  have htight : IsTightMeasureSet {(μs j : Measure (Fin r → Fin K → ℝ)) | j} := by
    refine isTightMeasureSet_range_of_tendsto_limsup_measure_norm_gt ?_
    have hup : Tendsto (fun R : ℝ => (r : ENNReal) * ENNReal.ofReal (Bd / R)) atTop (𝓝 0) := by
      have h0 : Tendsto (fun R : ℝ => ENNReal.ofReal (Bd / R)) atTop (𝓝 0) := by
        simpa using ENNReal.tendsto_ofReal (tendsto_const_nhds.div_atTop tendsto_id)
      simpa using ENNReal.Tendsto.const_mul h0 (Or.inr (ENNReal.natCast_ne_top r))
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup
      (Eventually.of_forall fun _ => zero_le) ((eventually_gt_atTop 0).mono fun R hR => ?_)
    refine limsup_le_of_le (by isBoundedDefault) (hmom.mono fun j hj => ?_)
    show (matsLaw M (ns j)).map _ {x | R < ‖x‖} ≤ _
    rw [Measure.map_apply (hX j) (measurableSet_lt measurable_const measurable_norm)]
    calc matsLaw M (ns j) ((fun Ws i => gvarsT mat tr σ φ (ns j) K Ws (β j i)) ⁻¹' {x | R < ‖x‖})
        ≤ matsLaw M (ns j) (⋃ i, {Ws | R < ‖gvarsT mat tr σ φ (ns j) K Ws (β j i)‖}) := by
          refine measure_mono fun Ws hWs => ?_
          by_contra h
          simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_lt] at h
          exact absurd hWs (not_lt.2 ((pi_norm_le_iff_of_nonneg hR.le).2 h))
      _ ≤ ∑ i, matsLaw M (ns j) {Ws | R < ‖gvarsT mat tr σ φ (ns j) K Ws (β j i)‖} := measure_iUnion_fintype_le _ _
      _ ≤ ∑ _i : Fin r, ENNReal.ofReal (Bd / R) := sum_le_sum fun i _ => hj i R hR
      _ = _ := by simp
  -- the algebra generated by the product tests separates points
  have hsep : ((StarAlgebra.adjoin ℝ (prodTests r K)).map
      (BoundedContinuousFunction.toContinuousMapStarₐ ℝ)).SeparatesPoints := fun x y hxy => by
    obtain ⟨G, hG, hne⟩ := exists_prodTest_ne hxy
    exact ⟨_, ⟨_, StarSubalgebra.mem_map.2 ⟨G, StarAlgebra.subset_adjoin ℝ _ hG, rfl⟩, rfl⟩, hne⟩
  have hlim : Tendsto μs atTop (𝓝 ν) := ProbabilityMeasure.tendsto_of_tight_of_separatesPoints ℝ htight hsep
    fun G hG => hspan G (mem_span_prodTests hG)
  have hF := (ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.1 hlim) F
  rw [(hint F).2] at hF
  obtain ⟨J, hJ⟩ := Metric.tendsto_atTop.1 hF ε hε
  have := hJ J le_rfl
  rw [Real.dist_eq, (hint F).1 J] at this
  exact (hβ J) this

end TensorEngine.ProgramsModes
