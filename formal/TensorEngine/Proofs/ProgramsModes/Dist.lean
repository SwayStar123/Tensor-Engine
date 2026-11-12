/- TP3's convergence in distribution (docs/papers/tp3.md [X:89-116]) for moment-free NETSOR⊤. One row:
   `row_dist`, weak convergence to the law of Z uniformly in the row (Portmanteau's Lipschitz criterion from
   `row_mean`). r distinct rows: `rows_prod`, E ∏_i f_i(row_(β_i)) → ∏_i E f_i(Z) for bounded pseudo-Lipschitz f_i,
   uniformly over injective β (the product of the averages converges in L¹; its mean is the mean over r-tuples of rows,
   all injective tuples have the same mean by exchangeability, and the others are a vanishing fraction). -/
import Mathlib.MeasureTheory.Measure.Portmanteau
import TensorEngine.Proofs.ProgramsModes.Mean

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K : ℕ}

/-- **One row converges in distribution**, uniformly in the row: E f(row_β) → E f(Z) for bounded continuous f. -/
theorem row_dist (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p)
    (f : BoundedContinuousFunction (Fin K → ℝ) ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n in atTop, ∀ β : Fin n, |∫ Ws, f (gvarsT mat tr σ φ n K Ws β) ∂matsLaw M n - limT mat tr σ φ K f| < ε := by
  have hφm := measurable_phi hφ
  have hZ : Measurable (zG mat tr σ φ K (thetaStarG mat tr σ φ K K)) := (continuous_zG mat tr σ φ hφ _).measurable
  by_contra hne
  obtain ⟨ns, hns, hbad⟩ := extraction_of_frequently_atTop (not_eventually.1 hne)
  choose β hβ using fun j => not_forall.1 (hbad j)
  have hrow : ∀ j, Measurable fun Ws => gvarsT mat tr σ φ (ns j) K Ws (β j) := fun j =>
    (measurable_pi_apply _).comp (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := ns j) K)
  let μs : ℕ → ProbabilityMeasure (Fin K → ℝ) := fun j =>
    ⟨(matsLaw M (ns j)).map fun Ws => gvarsT mat tr σ φ (ns j) K Ws (β j),
      inferInstance⟩
  let μ : ProbabilityMeasure (Fin K → ℝ) := ⟨(stdPi K).map (zG mat tr σ φ K (thetaStarG mat tr σ φ K K)),
    inferInstance⟩
  have hint : ∀ (g : (Fin K → ℝ) → ℝ), Continuous g →
      (∀ j, ∫ x, g x ∂(μs j : Measure (Fin K → ℝ)) = ∫ Ws, g (gvarsT mat tr σ φ (ns j) K Ws (β j)) ∂matsLaw M (ns j))
        ∧ ∫ x, g x ∂(μ : Measure (Fin K → ℝ)) = limT mat tr σ φ K g := fun g hg =>
    ⟨fun j => integral_map (hrow j).aemeasurable hg.aestronglyMeasurable,
      integral_map hZ.aemeasurable hg.aestronglyMeasurable⟩
  have hlim : Tendsto μs atTop (𝓝 μ) := by
    refine tendsto_iff_forall_lipschitz_integral_tendsto.2 fun g _ ⟨L, hL⟩ => ?_
    have hpl : Limits.PseudoLipschitz g L 0 := fun u v => by
      simpa [Real.dist_eq, dist_eq_norm] using hL.dist_le_mul u v
    rw [(hint g hL.continuous).2]
    refine Metric.tendsto_atTop.2 fun δ hδ => ?_
    obtain ⟨N, hN⟩ := eventually_atTop.1 (row_mean (mat := mat) (tr := tr) (σ := σ) hφ hpl hδ)
    obtain ⟨J, hJ⟩ := eventually_atTop.1 (hns.tendsto_atTop.eventually_ge_atTop N)
    exact ⟨J, fun j hj => by rw [Real.dist_eq, (hint g hL.continuous).1 j]; exact (hN _ (hJ j hj) (β j)).2⟩
  have hf := (ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.1 hlim) f
  rw [(hint f f.continuous).2] at hf
  obtain ⟨J, hJ⟩ := Metric.tendsto_atTop.1 hf ε hε
  have := hJ J le_rfl
  rw [Real.dist_eq, (hint f f.continuous).1 J] at this
  exact (hβ J) this

lemma abs_prod_sub_prod_le {C : ℝ} (hC : 1 ≤ C) : ∀ {r : ℕ} {a b : Fin r → ℝ}, (∀ i, |a i| ≤ C) →
    (∀ i, |b i| ≤ C) → |∏ i, a i - ∏ i, b i| ≤ C ^ r * ∑ i, |a i - b i|
  | 0, _, _, _, _ => by simp
  | r + 1, a, b, ha, hb => by
    rw [Fin.prod_univ_succ, Fin.prod_univ_succ, Fin.sum_univ_succ]
    have ih := abs_prod_sub_prod_le hC (r := r) (a := fun i => a i.succ) (b := fun i => b i.succ)
      (fun i => ha _) (fun i => hb _)
    have hB : |∏ i : Fin r, b i.succ| ≤ C ^ r := by
      rw [Finset.abs_prod]
      calc ∏ i : Fin r, |b i.succ| ≤ ∏ _i : Fin r, C :=
            Finset.prod_le_prod₀ (fun _ _ => abs_nonneg _) (fun i _ => hb _)
        _ = C ^ r := by simp
    have hC0 : 0 ≤ C := by linarith
    have hd := mul_le_mul_of_nonneg_left (le_mul_of_one_le_right (pow_nonneg hC0 r) hC) (abs_nonneg (a 0 - b 0))
    calc |a 0 * ∏ i : Fin r, a i.succ - b 0 * ∏ i : Fin r, b i.succ|
        = |a 0 * (∏ i : Fin r, a i.succ - ∏ i : Fin r, b i.succ) + (a 0 - b 0) * ∏ i : Fin r, b i.succ| := by
          ring_nf
      _ ≤ |a 0| * |∏ i : Fin r, a i.succ - ∏ i : Fin r, b i.succ| + |a 0 - b 0| * |∏ i : Fin r, b i.succ| := by
          rw [← abs_mul, ← abs_mul]
          exact abs_add_le _ _
      _ ≤ C * (C ^ r * ∑ i : Fin r, |a i.succ - b i.succ|) + |a 0 - b 0| * C ^ r :=
          add_le_add (mul_le_mul (ha 0) ih (abs_nonneg _) hC0) (mul_le_mul_of_nonneg_left hB (abs_nonneg _))
      _ ≤ _ := by
          rw [pow_succ]
          nlinarith

/-- The injective r-tuples of rows. -/
lemma card_injective (r n : ℕ) :
    (univ.filter fun α : Fin r → Fin n => Function.Injective α).card = n.descFactorial r := by
  rw [← Fintype.card_subtype, Fintype.card_congr (Equiv.subtypeInjectiveEquivEmbedding _ _),
    Fintype.card_embedding_eq, Fintype.card_fin, Fintype.card_fin]

/-- Almost every r-tuple of rows is injective. -/
lemma tendsto_descFactorial_div (r : ℕ) :
    Tendsto (fun n : ℕ => (n.descFactorial r : ℝ) / (n : ℝ) ^ r) atTop (𝓝 1) := by
  have hlow : Tendsto (fun n : ℕ => (1 + (1 - (r : ℝ)) / n) ^ r) atTop (𝓝 1) := by
    have := ((tendsto_const_nhds (x := (1 : ℝ))).add
      (tendsto_const_div_atTop_nhds_zero_nat (1 - (r : ℝ)))).pow r
    simpa only [add_zero, one_pow] using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hlow tendsto_const_nhds ?_ ?_
  · filter_upwards [eventually_ge_atTop (r + 1)] with n hn
    have hn0 : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
    have h1 : ((n + 1 - r : ℕ) : ℝ) = n + 1 - r := by
      rw [Nat.cast_sub (by omega : r ≤ n + 1)]
      push_cast
      ring
    have h2 : 1 + (1 - (r : ℝ)) / n = ((n + 1 - r : ℕ) : ℝ) / n := by
      rw [h1]
      field_simp
      ring
    rw [h2, div_pow, div_le_div_iff_of_pos_right (pow_pos hn0 r)]
    exact_mod_cast Nat.pow_sub_le_descFactorial n r
  · filter_upwards [eventually_ge_atTop 1] with n hn
    rw [div_le_one (pow_pos (by exact_mod_cast hn) r)]
    exact_mod_cast Nat.descFactorial_le_pow n r

lemma exists_perm_of_injective {r n : ℕ} {α β : Fin r → Fin n} (hα : Function.Injective α)
    (hβ : Function.Injective β) : ∃ π : Equiv.Perm (Fin n), ∀ i, π (β i) = α i := by
  classical
  let e : {x // x ∈ Set.range β} ≃ {x // x ∈ Set.range α} :=
    (Equiv.ofInjective β hβ).symm.trans (Equiv.ofInjective α hα)
  refine ⟨e.extendSubtype, fun i => ?_⟩
  rw [Equiv.extendSubtype_apply_of_mem e _ ⟨i, rfl⟩]
  simp [e]

/-- The law of the rows is invariant under coordinate permutations, as integrals. -/
lemma integral_perm (hφm : ∀ k, Measurable (φ k)) {n : ℕ} {F : (Fin n → Fin K → ℝ) → ℝ} (hF : Measurable F)
    (π : Equiv.Perm (Fin n)) :
    ∫ Ws, F (fun i => gvarsT mat tr σ φ n K Ws (π i)) ∂matsLaw M n =
      ∫ Ws, F (gvarsT mat tr σ φ n K Ws) ∂matsLaw M n := by
  have hm := measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K
  have hp : Measurable (fun Ws i => gvarsT mat tr σ φ n K Ws (π i)) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp hm
  rw [← integral_map hp.aemeasurable hF.aestronglyMeasurable, rows_exchangeable mat tr σ φ hφm π K,
    integral_map hm.aemeasurable hF.aestronglyMeasurable]

/-- **r distinct rows converge jointly to r iid copies of Z**, on products of bounded pseudo-Lipschitz tests,
    uniformly over injective tuples. -/
theorem rows_prod (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {r : ℕ}
    {f : Fin r → (Fin K → ℝ) → ℝ} (hf : ∀ i, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (f i) L p)
    (hb : ∀ i, ∃ C, ∀ x, |f i x| ≤ C) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n in atTop, ∀ β : Fin r → Fin n, Function.Injective β →
      |∫ Ws, ∏ i, f i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∏ i, limT mat tr σ φ K (f i)| < ε := by
  have hφm := measurable_phi hφ
  choose Cs hCs using hb
  choose Ls ps hpl using hf
  have hfc : ∀ i, Continuous (f i) := fun i => (hpl i).continuous
  set C : ℝ := 1 + ∑ i, |Cs i|
  have hC1 : 1 ≤ C := by linarith [sum_nonneg fun i (_ : i ∈ univ) => abs_nonneg (Cs i)]
  have hfC : ∀ i x, |f i x| ≤ C := fun i x => (hCs i x).trans ((le_abs_self _).trans (by
    linarith [single_le_sum (f := fun i => |Cs i|) (fun _ _ => abs_nonneg _) (mem_univ i)]))
  have hgv := fun n => measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K
  set A : Fin r → (n : ℕ) → (Idx M n → ℝ) → ℝ := fun i => avgT mat tr σ φ K (f i)
  set c : Fin r → ℝ := fun i => limT mat tr σ φ K (f i)
  have hAC : ∀ i n Ws, |A i n Ws| ≤ C := by
    intro i n Ws
    simp only [A, avgT]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simpa using hC1.trans' zero_le_one
    · rw [abs_div, Nat.abs_cast, div_le_iff₀ (Nat.cast_pos.2 hn)]
      calc |∑ j, f i (gvarsT mat tr σ φ n K Ws j)| ≤ ∑ j, |f i (gvarsT mat tr σ φ n K Ws j)| :=
            abs_sum_le_sum_abs _ _
        _ ≤ ∑ _j : Fin n, C := sum_le_sum fun j _ => hfC i _
        _ = C * n := by simp [mul_comm]
  have hcC : ∀ i, |c i| ≤ C := fun i => by
    have := norm_integral_le_of_norm_le_const (μ := stdPi K)
      (f := fun ξ => f i (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ)) (C := C)
      (Eventually.of_forall fun ξ => by rw [Real.norm_eq_abs]; exact hfC i _)
    simpa [c, limT] using this
  have hmA : ∀ i n, Measurable (A i n) := fun i n => (Finset.measurable_sum _ fun j _ =>
    (hfc i).measurable.comp ((measurable_pi_apply j).comp (hgv n))).div_const _
  have hbdd : ∀ {n : ℕ} {g : (Idx M n → ℝ) → ℝ} {B : ℝ}, Measurable g → (∀ Ws, |g Ws| ≤ B) →
      Integrable g (matsLaw M n) := fun hg hB => (integrable_const _).mono' hg.aestronglyMeasurable
        (Eventually.of_forall fun Ws => by rw [Real.norm_eq_abs]; exact hB Ws)
  -- the product of the averages converges in L¹
  have hL1 : Tendsto (fun n => C ^ r * ∑ i, ∫ Ws, |A i n Ws - c i| ∂matsLaw M n) atTop (𝓝 0) := by
    have := (tendsto_finsetSum univ fun i _ =>
      ((master_lr (mat := mat) (tr := tr) (σ := σ) hφ (hpl i)).2 1 le_rfl).2).const_mul (C ^ r)
    simpa using this
  have hprod : ∀ n, |∫ Ws, ∏ i, A i n Ws ∂matsLaw M n - ∏ i, c i| ≤
      C ^ r * ∑ i, ∫ Ws, |A i n Ws - c i| ∂matsLaw M n := by
    intro n
    have hPi : Integrable (fun Ws => ∏ i, A i n Ws) (matsLaw M n) :=
      hbdd (B := C ^ r) (Finset.measurable_prod _ fun i _ => hmA i n) fun Ws => by
        rw [Finset.abs_prod]
        exact (Finset.prod_le_prod₀ (fun _ _ => abs_nonneg _) fun i _ => hAC i n Ws).trans_eq (by simp)
    have hsub : ∫ Ws, (∏ i, A i n Ws - ∏ i, c i) ∂matsLaw M n = ∫ Ws, ∏ i, A i n Ws ∂matsLaw M n - ∏ i, c i := by
      rw [integral_sub hPi (integrable_const _)]
      simp
    have hint : ∀ i, Integrable (fun Ws => |A i n Ws - c i|) (matsLaw M n) := fun i =>
      hbdd ((hmA i n).sub measurable_const).abs fun Ws => by
        rw [abs_abs]
        exact (abs_sub _ _).trans (add_le_add (hAC i n Ws) (hcC i))
    rw [← hsub]
    calc |∫ Ws, (∏ i, A i n Ws - ∏ i, c i) ∂matsLaw M n| ≤ ∫ Ws, |∏ i, A i n Ws - ∏ i, c i| ∂matsLaw M n :=
          abs_integral_le_integral_abs
      _ ≤ ∫ Ws, C ^ r * ∑ i, |A i n Ws - c i| ∂matsLaw M n :=
          integral_mono_of_nonneg (Eventually.of_forall fun _ => abs_nonneg _)
            ((integrable_finsetSum _ fun i _ => hint i).const_mul _)
            (Eventually.of_forall fun Ws => abs_prod_sub_prod_le hC1 (fun i => hAC i n Ws) hcC)
      _ = _ := by rw [integral_const_mul, integral_finsetSum _ fun i _ => hint i]
  -- its mean is the mean over r-tuples of rows
  have htup : ∀ n, 0 < n → ∀ β : Fin r → Fin n, Function.Injective β →
      |∫ Ws, ∏ i, f i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∫ Ws, ∏ i, A i n Ws ∂matsLaw M n| ≤
        2 * C ^ r * (1 - (n.descFactorial r : ℝ) / (n : ℝ) ^ r) := by
    intro n hn β hβ
    have hn0 : (0 : ℝ) < (n : ℝ) ^ r := pow_pos (Nat.cast_pos.2 hn) r
    set g : (Fin r → Fin n) → ℝ := fun α => ∫ Ws, ∏ i, f i (gvarsT mat tr σ φ n K Ws (α i)) ∂matsLaw M n
    set m := g β
    have hmg : ∀ α : Fin r → Fin n, Measurable fun Ws => ∏ i, f i (gvarsT mat tr σ φ n K Ws (α i)) := fun α =>
      Finset.measurable_prod _ fun i _ => (hfc i).measurable.comp ((measurable_pi_apply _).comp (hgv n))
    have hgb : ∀ (α : Fin r → Fin n) Ws, |∏ i, f i (gvarsT mat tr σ φ n K Ws (α i))| ≤ C ^ r := fun α Ws => by
      rw [Finset.abs_prod]
      exact (Finset.prod_le_prod₀ (fun _ _ => abs_nonneg _) fun i _ => hfC i _).trans_eq (by simp)
    have hgα : ∀ α, |g α| ≤ C ^ r := fun α => by
      have := norm_integral_le_of_norm_le_const (μ := matsLaw M n) (C := C ^ r)
        (Eventually.of_forall fun Ws => by rw [Real.norm_eq_abs]; exact hgb α Ws)
      simpa using this
    have hinj : ∀ α, Function.Injective α → g α = m := fun α hα => by
      obtain ⟨π, hπ⟩ := exists_perm_of_injective hα hβ
      have hF : Measurable fun G : Fin n → Fin K → ℝ => ∏ i, f i (G (β i)) :=
        Finset.measurable_prod _ fun i _ => (hfc i).measurable.comp (measurable_pi_apply _)
      have := integral_perm (mat := mat) (tr := tr) (σ := σ) hφm hF π
      simp only [hπ] at this
      exact this
    have hmean : ∫ Ws, ∏ i, A i n Ws ∂matsLaw M n = (∑ α, g α) / (n : ℝ) ^ r := by
      have hpt : ∀ Ws, ∏ i, A i n Ws = (∑ α : Fin r → Fin n, ∏ i, f i (gvarsT mat tr σ φ n K Ws (α i))) /
          (n : ℝ) ^ r := fun Ws => by
        simp only [A, avgT]
        rw [Finset.prod_div_distrib, Fintype.prod_sum]
        simp
      simp_rw [hpt]
      rw [integral_div, integral_finsetSum _ fun α _ => hbdd (hmg α) (hgb α)]
    have hsplit : ∑ α, g α - (n : ℝ) ^ r * m = ∑ α ∈ univ.filter fun α => ¬ Function.Injective α, (g α - m) := by
      have hcard : (Fintype.card (Fin r → Fin n) : ℝ) = (n : ℝ) ^ r := by simp
      rw [← hcard, ← nsmul_eq_mul, ← Finset.card_univ, ← sum_const, ← sum_sub_distrib,
        ← sum_filter_add_sum_filter_not univ fun α => Function.Injective α,
        sum_eq_zero fun α hα => by rw [hinj α (mem_filter.1 hα).2, sub_self], zero_add]
    have hnon : ((univ.filter fun α : Fin r → Fin n => ¬ Function.Injective α).card : ℝ) =
        (n : ℝ) ^ r - n.descFactorial r := by
      have := card_filter_add_card_filter_not (s := (univ : Finset (Fin r → Fin n))) fun α => Function.Injective α
      rw [card_injective, card_univ, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin] at this
      rw [eq_sub_iff_add_eq]
      exact_mod_cast (by omega : _)
    rw [hmean, abs_sub_comm, div_sub' hn0.ne', abs_div, abs_of_pos hn0, div_le_iff₀ hn0]
    show |∑ α, g α - (n : ℝ) ^ r * m| ≤ _
    rw [hsplit]
    calc |∑ α ∈ univ.filter fun α => ¬ Function.Injective α, (g α - m)|
        ≤ ∑ α ∈ univ.filter fun α => ¬ Function.Injective α, |g α - m| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ _α ∈ univ.filter fun α : Fin r → Fin n => ¬ Function.Injective α, 2 * C ^ r :=
          sum_le_sum fun α _ => (abs_sub _ _).trans (by linarith [hgα α, hgα β])
      _ = _ := by
          rw [sum_const, nsmul_eq_mul, hnon]
          field_simp
  -- conclude
  have hD := (tendsto_descFactorial_div r).const_sub 1
  rw [sub_self] at hD
  have hD2 := hD.const_mul (2 * C ^ r)
  rw [mul_zero] at hD2
  filter_upwards [(tendsto_order.1 hD2).2 (ε / 2) (half_pos hε), (tendsto_order.1 hL1).2 (ε / 2) (half_pos hε),
    eventually_ge_atTop 1] with n h1 h2 hn β hβ
  calc |∫ Ws, ∏ i, f i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∏ i, c i|
      ≤ |∫ Ws, ∏ i, f i (gvarsT mat tr σ φ n K Ws (β i)) ∂matsLaw M n - ∫ Ws, ∏ i, A i n Ws ∂matsLaw M n|
        + |∫ Ws, ∏ i, A i n Ws ∂matsLaw M n - ∏ i, c i| := abs_sub_le _ _ _
    _ < ε / 2 + ε / 2 := by linarith [htup n hn β hβ, (hprod n).trans_lt h2, h1]
    _ = ε := add_halves ε

end TensorEngine.ProgramsModes
