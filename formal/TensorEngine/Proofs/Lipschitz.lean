/- Proofs of the generated claim statements of area Lipschitz (`TensorEngine/Generated/Lipschitz.lean`, generated
   from `tensor_engine/claims/lipschitz.py`): l1-combined Lipschitz bounds compose by the matrix product; upper
   exponents and exponents (limits of log f / log n) combine by +, max and min; products of residual factors 1 + c lie
   between 1 + sum c, exp(sum min(c, 1) / 2) and exp(sum c), so past every power once sum min(c, 1) >= 2 a n^eps. -/
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Generated.Lipschitz

namespace TensorEngine

open Filter Topology

theorem lipschitz_composition_identity_holds : lipschitz_composition_identity := by
  intro ι σ _ _ X _ Z _ Y _ f u L K S T hL hf hu hS z hz z' hz'
  refine (hf _ (hS z hz) _ (hS z' hz')).trans ?_
  calc ∑ i, L i * dist (u i z) (u i z')
      ≤ ∑ i, L i * ∑ s, K i s * dist (z s) (z' s) :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hu i z hz z' hz') (hL i)
    _ = ∑ s, (∑ i, L i * K i s) * dist (z s) (z' s) := by
        simp_rw [Finset.mul_sum, Finset.sum_mul, mul_assoc]
        exact Finset.sum_comm

/-! ### The exponent algebra -/

private lemma log_nat_pos : ∀ᶠ n : ℕ in atTop, 0 < Real.log (n : ℝ) := by
  filter_upwards [eventually_ge_atTop 2] with n hn
  exact Real.log_pos (by exact_mod_cast (show 1 < n by omega))

private lemma log_max_eq {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    Real.log (max x y) = max (Real.log x) (Real.log y) := by
  rcases le_total x y with h | h
  · rw [max_eq_right h, max_eq_right (Real.log_le_log hx h)]
  · rw [max_eq_left h, max_eq_left (Real.log_le_log hy h)]

private lemma log_min_eq {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    Real.log (min x y) = min (Real.log x) (Real.log y) := by
  rcases le_total x y with h | h
  · rw [min_eq_left h, min_eq_left (Real.log_le_log hx h)]
  · rw [min_eq_right h, min_eq_right (Real.log_le_log hy h)]

/-- log max(x, y) <= log (x + y) <= log 2 + log max(x, y). -/
private lemma log_add_bounds {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    Real.log (max x y) ≤ Real.log (x + y) ∧ Real.log (x + y) ≤ Real.log 2 + Real.log (max x y) := by
  have hm : 0 < max x y := lt_max_of_lt_left hx
  refine ⟨Real.log_le_log hm (max_le (by linarith) (by linarith)), ?_⟩
  rw [← Real.log_mul (by norm_num) hm.ne']
  exact Real.log_le_log (by linarith) (by linarith [le_max_left x y, le_max_right x y])

/-- The ratios log h(n) / log n of a product, a max and a min are eventually the sum, max and min of the factors'. -/
private lemma ratio_splits {f g : ℕ → ℝ} (hf : ∀ᶠ n in atTop, 0 < f n) (hg : ∀ᶠ n in atTop, 0 < g n) :
    (fun n => Real.log (f n) / Real.log (n : ℝ) + Real.log (g n) / Real.log (n : ℝ)) =ᶠ[atTop]
        (fun n => Real.log (f n * g n) / Real.log (n : ℝ)) ∧
    (fun n => max (Real.log (f n) / Real.log (n : ℝ)) (Real.log (g n) / Real.log (n : ℝ))) =ᶠ[atTop]
        (fun n => Real.log (max (f n) (g n)) / Real.log (n : ℝ)) ∧
    (fun n => min (Real.log (f n) / Real.log (n : ℝ)) (Real.log (g n) / Real.log (n : ℝ))) =ᶠ[atTop]
        (fun n => Real.log (min (f n) (g n)) / Real.log (n : ℝ)) := by
  refine ⟨?_, ?_, ?_⟩
  · filter_upwards [hf, hg] with n hfn hgn
    rw [Real.log_mul hfn.ne' hgn.ne', add_div]
  · filter_upwards [hf, hg, log_nat_pos] with n hfn hgn hlog
    rw [log_max_eq hfn hgn, max_div_div_right hlog.le]
  · filter_upwards [hf, hg, log_nat_pos] with n hfn hgn hlog
    rw [log_min_eq hfn hgn, min_div_div_right hlog.le]

/-- A sum's ratio lies between the max's and log 2 / log n above it, eventually. -/
private lemma ratio_sum_bounds {f g : ℕ → ℝ} (hf : ∀ᶠ n in atTop, 0 < f n) (hg : ∀ᶠ n in atTop, 0 < g n) :
    (∀ᶠ n in atTop, Real.log (max (f n) (g n)) / Real.log (n : ℝ) ≤ Real.log (f n + g n) / Real.log (n : ℝ)) ∧
    ∀ᶠ n in atTop, Real.log (f n + g n) / Real.log (n : ℝ) ≤
        Real.log 2 / Real.log (n : ℝ) + Real.log (max (f n) (g n)) / Real.log (n : ℝ) := by
  refine ⟨?_, ?_⟩
  · filter_upwards [hf, hg, log_nat_pos] with n hfn hgn hlog
    exact div_le_div_of_nonneg_right (log_add_bounds hfn hgn).1 hlog.le
  · filter_upwards [hf, hg, log_nat_pos] with n hfn hgn hlog
    rw [← add_div]
    exact div_le_div_of_nonneg_right (log_add_bounds hfn hgn).2 hlog.le

private lemma log_two_ratio : Tendsto (fun n : ℕ => Real.log 2 / Real.log (n : ℝ)) atTop (𝓝 0) :=
  tendsto_const_nhds.div_atTop (Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop)

/-- A max's ratio is eventually at least the first factor's. -/
private lemma ratio_le_max {f g : ℕ → ℝ} (hf : ∀ᶠ n in atTop, 0 < f n) (hg : ∀ᶠ n in atTop, 0 < g n) :
    ∀ᶠ n in atTop, Real.log (f n) / Real.log (n : ℝ) ≤ Real.log (max (f n) (g n)) / Real.log (n : ℝ) :=
  Filter.Eventually.mono (ratio_splits hf hg).2.1 fun n h => by
    simp only at h
    rw [← h]
    exact le_max_left _ _

/-! ### Upper exponents: f n <= n ^ (a + eps) eventually, for every eps > 0 -/

private lemma one_le_nat : ∀ᶠ n : ℕ in atTop, (1 : ℝ) ≤ n := by
  filter_upwards [eventually_ge_atTop 1] with n hn
  exact_mod_cast hn

private lemma upper_mono {f : ℕ → ℝ} {a a' : ℝ} (h : a ≤ a')
    (hf : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n ≤ (n : ℝ) ^ (a + ε)) :
    ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n ≤ (n : ℝ) ^ (a' + ε) := fun ε hε => by
  filter_upwards [hf ε hε, one_le_nat] with n hn h1
  exact hn.trans (Real.rpow_le_rpow_of_exponent_le h1 (by linarith))

private lemma upper_mul {f g : ℕ → ℝ} {a b : ℝ} (hf0 : ∀ᶠ n in atTop, 0 ≤ f n) (hg0 : ∀ᶠ n in atTop, 0 ≤ g n)
    (hf : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n ≤ (n : ℝ) ^ (a + ε))
    (hg : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, g n ≤ (n : ℝ) ^ (b + ε)) :
    ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n * g n ≤ (n : ℝ) ^ ((a + b) + ε) := fun ε hε => by
  filter_upwards [hf (ε / 2) (by linarith), hg (ε / 2) (by linarith), hf0, hg0, one_le_nat]
    with n h1 h2 _ h4 h5
  have hn : (0 : ℝ) < n := by linarith
  calc f n * g n ≤ (n : ℝ) ^ (a + ε / 2) * (n : ℝ) ^ (b + ε / 2) :=
        mul_le_mul h1 h2 h4 (Real.rpow_nonneg hn.le _)
    _ = (n : ℝ) ^ ((a + b) + ε) := by rw [← Real.rpow_add hn]; congr 1; ring

private lemma upper_max {f g : ℕ → ℝ} {a b : ℝ}
    (hf : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n ≤ (n : ℝ) ^ (a + ε))
    (hg : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, g n ≤ (n : ℝ) ^ (b + ε)) :
    ∀ ε > 0, ∀ᶠ n : ℕ in atTop, max (f n) (g n) ≤ (n : ℝ) ^ (max a b + ε) := fun ε hε => by
  filter_upwards [upper_mono (le_max_left a b) hf ε hε, upper_mono (le_max_right a b) hg ε hε] with n h1 h2
  exact max_le h1 h2

private lemma upper_min {f g : ℕ → ℝ} {a b : ℝ}
    (hf : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n ≤ (n : ℝ) ^ (a + ε))
    (hg : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, g n ≤ (n : ℝ) ^ (b + ε)) :
    ∀ ε > 0, ∀ᶠ n : ℕ in atTop, min (f n) (g n) ≤ (n : ℝ) ^ (min a b + ε) := by
  rcases le_total a b with h | h
  · rw [min_eq_left h]
    exact fun ε hε => (hf ε hε).mono fun n hn => (min_le_left _ _).trans hn
  · rw [min_eq_right h]
    exact fun ε hε => (hg ε hε).mono fun n hn => (min_le_right _ _).trans hn

/-- f + g <= 2 n^(max + eps / 2) <= n^(eps / 2) n^(max + eps / 2) once n^(eps / 2) >= 2. -/
private lemma upper_add {f g : ℕ → ℝ} {a b : ℝ}
    (hf : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n ≤ (n : ℝ) ^ (a + ε))
    (hg : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, g n ≤ (n : ℝ) ^ (b + ε)) :
    ∀ ε > 0, ∀ᶠ n : ℕ in atTop, (f n + g n) ≤ (n : ℝ) ^ (max a b + ε) := fun ε hε => by
  have h2 : ∀ᶠ n : ℕ in atTop, (2 : ℝ) ≤ (n : ℝ) ^ (ε / 2) :=
    tendsto_atTop.1 ((tendsto_rpow_atTop (by linarith : 0 < ε / 2)).comp tendsto_natCast_atTop_atTop) 2
  filter_upwards [upper_mono (le_max_left a b) hf (ε / 2) (by linarith),
    upper_mono (le_max_right a b) hg (ε / 2) (by linarith), h2, one_le_nat] with n h1 h3 h4 h5
  have hn : (0 : ℝ) < n := by linarith
  have hsplit : (n : ℝ) ^ (max a b + ε) = (n : ℝ) ^ (ε / 2) * (n : ℝ) ^ (max a b + ε / 2) := by
    rw [← Real.rpow_add hn]; congr 1; ring
  rw [hsplit]
  nlinarith [mul_le_mul_of_nonneg_right h4 (Real.rpow_nonneg hn.le (max a b + ε / 2))]

theorem lipschitz_growth_algebra_identity_holds : lipschitz_growth_algebra_identity := by
  refine ⟨fun f g a b hf0 hg0 hf hg => ⟨upper_mul hf0 hg0 hf hg, upper_add hf hg, upper_min hf hg, upper_max hf hg⟩,
    ?_, ?_, ?_⟩
  · intro f g a b hf hg ha hb
    obtain ⟨hmul, hmax, hmin⟩ := ratio_splits hf hg
    obtain ⟨hlow, hup⟩ := ratio_sum_bounds hf hg
    have hM : Tendsto (fun n => Real.log (max (f n) (g n)) / Real.log (n : ℝ)) atTop (𝓝 (max a b)) :=
      (ha.max hb).congr' hmax
    have hU := log_two_ratio.add hM
    rw [zero_add] at hU
    exact ⟨(ha.add hb).congr' hmul, tendsto_of_tendsto_of_tendsto_of_le_of_le' hM hU hlow hup,
      (ha.min hb).congr' hmin, hM⟩
  · intro f g b hf hg ha hb
    obtain ⟨hmul, -, hmin⟩ := ratio_splits hf hg
    have hM := tendsto_atTop_mono' atTop (ratio_le_max hf hg) ha
    refine ⟨(ha.atTop_add hb).congr' hmul, tendsto_atTop_mono' atTop (ratio_sum_bounds hf hg).1 hM, ?_, hM⟩
    refine hb.congr' ?_
    filter_upwards [hmin, tendsto_atTop.1 ha (b + 1), hb.eventually (gt_mem_nhds (lt_add_one b))]
      with n h hfn hgn
    rw [← h, min_eq_right (le_of_lt (lt_of_lt_of_le hgn hfn))]
  · intro f g hf hg ha hb
    obtain ⟨hmul, -, hmin⟩ := ratio_splits hf hg
    have hM := tendsto_atTop_mono' atTop (ratio_le_max hf hg) ha
    have hm : Tendsto (fun n => min (Real.log (f n) / Real.log (n : ℝ)) (Real.log (g n) / Real.log (n : ℝ)))
        atTop atTop :=
      tendsto_atTop.2 fun c => ((tendsto_atTop.1 ha c).and (tendsto_atTop.1 hb c)).mono fun n h => le_min h.1 h.2
    exact ⟨(ha.atTop_add_atTop hb).congr' hmul, tendsto_atTop_mono' atTop (ratio_sum_bounds hf hg).1 hM,
      hm.congr' hmin, hM⟩

/-! ### Products of residual factors -/

private lemma one_add_sum_le_prod (s : Finset ℕ) (c : ℕ → ℝ) :
    (∀ i ∈ s, 0 ≤ c i) → 1 + ∑ i ∈ s, c i ≤ ∏ i ∈ s, (1 + c i) := by
  induction s using Finset.induction_on with
  | empty => intro _; simp
  | insert a s ha ih =>
    intro hc
    rw [Finset.sum_insert ha, Finset.prod_insert ha]
    have ha0 : 0 ≤ c a := hc a (Finset.mem_insert_self a s)
    have hs : ∀ i ∈ s, 0 ≤ c i := fun i hi => hc i (Finset.mem_insert_of_mem hi)
    have hsum : 0 ≤ ∑ i ∈ s, c i := Finset.sum_nonneg hs
    nlinarith [mul_le_mul_of_nonneg_left (ih hs) (by linarith : (0 : ℝ) ≤ 1 + c a), mul_nonneg ha0 hsum]

/-- exp(x / 2) <= 1 + x on [0, 1]: exp(x / 2) (1 - x / 2) <= exp(x / 2) exp(-x / 2) = 1 <= (1 + x) (1 - x / 2). -/
private lemma exp_half_le_one_add {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : Real.exp (x / 2) ≤ 1 + x := by
  have hneg := Real.add_one_le_exp (-(x / 2))
  have hprod : Real.exp (x / 2) * Real.exp (-(x / 2)) = 1 := by rw [← Real.exp_add]; simp
  have hpos := Real.exp_pos (x / 2)
  have hhalf : 0 < 1 - x / 2 := by linarith
  nlinarith [mul_le_mul_of_nonneg_left hneg hpos.le, mul_nonneg h0 (sub_nonneg.2 h1)]

/-- n^k = exp(k log n) <= exp(c n^eps) eventually, as log n = o(n^eps). -/
private lemma pow_le_exp_rpow {ε c k : ℝ} (hε : 0 < ε) (hc : 0 < c) :
    ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ k ≤ Real.exp (c * (n : ℝ) ^ ε) := by
  have hb := (isLittleO_log_rpow_atTop hε).def (div_pos hc (by positivity : (0 : ℝ) < |k| + 1))
  filter_upwards [tendsto_natCast_atTop_atTop.eventually hb,
    tendsto_natCast_atTop_atTop.eventually (eventually_gt_atTop (0 : ℝ))] with n h hpos
  simp only [Real.norm_eq_abs] at h
  rw [abs_of_nonneg (Real.rpow_nonneg hpos.le ε)] at h
  rw [Real.rpow_def_of_pos hpos]
  refine Real.exp_le_exp.2 ?_
  have hk : c / (|k| + 1) * |k| ≤ c := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith [abs_nonneg k]
  calc Real.log n * k ≤ |Real.log n| * |k| := by rw [← abs_mul]; exact le_abs_self _
    _ ≤ c / (|k| + 1) * (n : ℝ) ^ ε * |k| := mul_le_mul_of_nonneg_right h (abs_nonneg k)
    _ = c / (|k| + 1) * |k| * (n : ℝ) ^ ε := by ring
    _ ≤ c * (n : ℝ) ^ ε := mul_le_mul_of_nonneg_right hk (Real.rpow_nonneg hpos.le ε)

/-- The product of residual factors between its bounds. -/
private lemma residual_bounds (s : Finset ℕ) (c : ℕ → ℝ) (hc : ∀ i ∈ s, 0 ≤ c i) :
    1 + ∑ i ∈ s, c i ≤ ∏ i ∈ s, (1 + c i) ∧ ∏ i ∈ s, (1 + c i) ≤ Real.exp (∑ i ∈ s, c i) ∧
    Real.exp ((∑ i ∈ s, min (c i) 1) / 2) ≤ ∏ i ∈ s, (1 + c i) := by
  refine ⟨one_add_sum_le_prod s c hc, ?_, ?_⟩
  · rw [Real.exp_sum]
    exact Finset.prod_le_prod₀ (fun i hi => by linarith [hc i hi])
      fun i _ => (add_comm 1 (c i)).le.trans (Real.add_one_le_exp _)
  · rw [Finset.sum_div, Real.exp_sum]
    refine Finset.prod_le_prod₀ (fun i _ => (Real.exp_pos _).le) fun i hi => ?_
    have hm0 : 0 ≤ min (c i) 1 := le_min (hc i hi) zero_le_one
    exact (exp_half_le_one_add hm0 (min_le_right _ _)).trans (by linarith [min_le_left (c i) 1])

theorem lipschitz_residual_product_identity_holds : lipschitz_residual_product_identity := by
  refine ⟨residual_bounds, fun s c ε a k hε ha hc hsum => ?_⟩
  filter_upwards [hsum, pow_le_exp_rpow (k := k) hε ha] with n hn hk
  refine hk.trans ((Real.exp_le_exp.2 ?_).trans (residual_bounds (s n) (c n) (hc n)).2.2)
  linarith

end TensorEngine
