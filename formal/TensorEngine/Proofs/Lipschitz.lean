/- Proofs of the generated claim statements of area Lipschitz (`TensorEngine/Generated/Lipschitz.lean`, generated
   from `tensor_engine/claims/lipschitz.py`): l1-combined Lipschitz bounds compose by the matrix product; upper
   exponents and exponents (limits of log f / log n) combine by +, max and min, and e^f is bounded for f bounded
   above (or of upper exponent < 0) and past every power for a lower exponent > 0; products of residual factors
   1 + c lie between 1 + sum c, exp(sum min(c, 1) / 2) and exp(sum c), so past every power once
   sum min(c, 1) >= 2 a n^eps. -/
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

/-- A positive f is above every power of n iff its ratio tends to +infinity. -/
private lemma pow_le_iff_ratio {f : ℕ → ℝ} (hf : ∀ᶠ n in atTop, 0 < f n) :
    (∀ k : ℝ, ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ k ≤ f n) ↔
      Tendsto (fun n => Real.log (f n) / Real.log (n : ℝ)) atTop atTop := by
  constructor
  · intro h
    refine tendsto_atTop.2 fun M => ?_
    filter_upwards [h M, hf, log_nat_pos, one_le_nat] with n hn hfn hlog h1
    have hnpos : (0 : ℝ) < n := by linarith
    rw [le_div_iff₀ hlog]
    calc M * Real.log n = Real.log ((n : ℝ) ^ M) := (Real.log_rpow hnpos M).symm
      _ ≤ Real.log (f n) := Real.log_le_log (Real.rpow_pos_of_pos hnpos M) hn
  · intro h k
    filter_upwards [tendsto_atTop.1 h k, hf, log_nat_pos, one_le_nat] with n hn hfn hlog h1
    have hnpos : (0 : ℝ) < n := by linarith
    rw [le_div_iff₀ hlog] at hn
    rw [← Real.log_le_log_iff (Real.rpow_pos_of_pos hnpos k) hfn, Real.log_rpow hnpos]
    exact hn

/-- A term past every power absorbs any eventually nonnegative one in a sum and a max. -/
private lemma ratio_absorb {f g : ℕ → ℝ} (hf : ∀ᶠ n in atTop, 0 < f n) (hg : ∀ᶠ n in atTop, 0 ≤ g n)
    (ha : Tendsto (fun n => Real.log (f n) / Real.log (n : ℝ)) atTop atTop) :
    Tendsto (fun n => Real.log (f n + g n) / Real.log (n : ℝ)) atTop atTop ∧
    Tendsto (fun n => Real.log (max (f n) (g n)) / Real.log (n : ℝ)) atTop atTop := by
  have key : ∀ {h : ℕ → ℝ}, (∀ᶠ n in atTop, f n ≤ h n) →
      Tendsto (fun n => Real.log (h n) / Real.log (n : ℝ)) atTop atTop := fun {h} hh => by
    refine tendsto_atTop_mono' atTop ?_ ha
    filter_upwards [hh, hf, log_nat_pos] with n hn hfn hlog
    exact div_le_div_of_nonneg_right (Real.log_le_log hfn hn) hlog.le
  exact ⟨key (h := fun n => f n + g n) (by filter_upwards [hg] with n hn; linarith),
    key (h := fun n => max (f n) (g n)) (Filter.Eventually.of_forall fun n => le_max_left _ _)⟩

/-- A product with a function with a lower exponent b: log g >= (b - 1) log n. -/
private lemma ratio_mul_lower {f g : ℕ → ℝ} {b : ℝ} (hf : ∀ᶠ n in atTop, 0 < f n)
    (ha : Tendsto (fun n => Real.log (f n) / Real.log (n : ℝ)) atTop atTop)
    (hg : ∀ δ > 0, ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ (b - δ) ≤ g n) :
    Tendsto (fun n => Real.log (f n * g n) / Real.log (n : ℝ)) atTop atTop := by
  have hshift := tendsto_atTop_add_const_right atTop (b - 1) ha
  refine tendsto_atTop_mono' atTop ?_ hshift
  filter_upwards [hf, hg 1 one_pos, log_nat_pos, one_le_nat] with n hfn hgn hlog h1
  have hnpos : (0 : ℝ) < n := by linarith
  have hpow := Real.rpow_pos_of_pos hnpos (b - 1)
  have hlogg : (b - 1) * Real.log n ≤ Real.log (g n) := by
    calc (b - 1) * Real.log n = Real.log ((n : ℝ) ^ (b - 1)) := (Real.log_rpow hnpos _).symm
      _ ≤ Real.log (g n) := Real.log_le_log hpow hgn
  have hb : b - 1 ≤ Real.log (g n) / Real.log (n : ℝ) := by
    rw [le_div_iff₀ hlog]
    exact hlogg
  rw [Real.log_mul hfn.ne' (hpow.trans_le hgn).ne', add_div]
  linarith

/-- An exponent `a` (the limit of `log f / log n`) gives `n^(a - ε) ≤ f ≤ n^(a + ε)` eventually. -/
private lemma ratio_bounds {f : ℕ → ℝ} {a : ℝ} (hf : ∀ᶠ n in atTop, 0 < f n)
    (ha : Tendsto (fun n => Real.log (f n) / Real.log (n : ℝ)) atTop (𝓝 a)) (ε : ℝ) (hε : 0 < ε) :
    ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ (a - ε) ≤ f n ∧ f n ≤ (n : ℝ) ^ (a + ε) := by
  filter_upwards [ha.eventually (Ioo_mem_nhds (by linarith : a - ε < a) (by linarith : a < a + ε)), hf, log_nat_pos,
    one_le_nat] with n hn hfn hlog h1
  have hnpos : (0 : ℝ) < n := by linarith
  obtain ⟨hlo, hhi⟩ := hn
  rw [lt_div_iff₀ hlog] at hlo
  rw [div_lt_iff₀ hlog] at hhi
  constructor
  · rw [← Real.log_le_log_iff (Real.rpow_pos_of_pos hnpos _) hfn, Real.log_rpow hnpos]
    exact hlo.le
  · rw [← Real.log_le_log_iff hfn (Real.rpow_pos_of_pos hnpos _), Real.log_rpow hnpos]
    exact hhi.le

/-- e^f is bounded where f is bounded above. -/
private lemma exp_bounded {f : ℕ → ℝ} {C : ℝ} (h : ∀ᶠ n in atTop, f n ≤ C) :
    ∀ᶠ n in atTop, Real.exp (f n) ≤ Real.exp C :=
  h.mono fun _ hn => Real.exp_le_exp.mpr hn

/-- e^f is bounded where f has an upper exponent below 0 (f ≤ n^0 = 1 eventually). -/
private lemma exp_upper_neg {f : ℕ → ℝ} {a : ℝ} (ha : a < 0)
    (hf : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, f n ≤ (n : ℝ) ^ (a + ε)) :
    ∀ᶠ n in atTop, Real.exp (f n) ≤ Real.exp 1 :=
  exp_bounded ((hf (-a) (by linarith)).mono fun _ hn => by rwa [add_neg_cancel, Real.rpow_zero] at hn)

/-- e^f grows faster than every power where f has a lower exponent a > 0: e^m ≥ m^s for m = n^(a/2) large. -/
private lemma exp_faster {f : ℕ → ℝ} {a : ℝ} (ha : 0 < a)
    (hf : ∀ δ > 0, ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ (a - δ) ≤ f n) (k : ℝ) :
    ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ k ≤ Real.exp (f n) := by
  have hm : Tendsto (fun n : ℕ => (n : ℝ) ^ (a / 2)) atTop atTop :=
    (tendsto_rpow_atTop (by linarith)).comp tendsto_natCast_atTop_atTop
  have hexp := (tendsto_exp_div_rpow_atTop (2 * k / a)).comp hm
  filter_upwards [hf (a / 2) (by linarith), hexp.eventually_ge_atTop 1, eventually_gt_atTop 0] with n hn he hpos
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hpos
  have hx : 0 < (n : ℝ) ^ (a / 2) := Real.rpow_pos_of_pos hnpos _
  have hpow : ((n : ℝ) ^ (a / 2)) ^ (2 * k / a) = (n : ℝ) ^ k := by
    rw [← Real.rpow_mul hnpos.le]
    congr 1
    field_simp [ha.ne']
  simp only [Function.comp_apply] at he
  rw [le_div_iff₀ (Real.rpow_pos_of_pos hx _), one_mul, hpow] at he
  rw [show a - a / 2 = a / 2 by ring] at hn
  exact he.trans (Real.exp_le_exp.mpr hn)

theorem lipschitz_growth_algebra_identity_holds : lipschitz_growth_algebra_identity := by
  refine ⟨fun f g a b hf0 hg0 hf hg => ⟨upper_mul hf0 hg0 hf hg, upper_add hf hg, upper_min hf hg, upper_max hf hg⟩,
    ?_, ?_, ?_, fun f g hf hg ha => ratio_absorb hf hg ha, fun f g b hf ha hg => ratio_mul_lower hf ha hg,
    fun f hf => pow_le_iff_ratio hf, fun f a hf ha ε hε => ratio_bounds hf ha ε hε, fun f C h => exp_bounded h,
    fun f a ha hf => exp_upper_neg ha hf, fun f a ha hf k => exp_faster ha hf k⟩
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

/-- The product exceeds n^k once sum min(c, 1) >= 2 a n^eps. -/
private lemma residual_pow (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) {ε a : ℝ} (hε : 0 < ε) (ha : 0 < a)
    (hc : ∀ n, ∀ i ∈ s n, 0 ≤ c n i)
    (hsum : ∀ᶠ n : ℕ in atTop, 2 * a * (n : ℝ) ^ ε ≤ ∑ i ∈ s n, min (c n i) 1) (k : ℝ) :
    ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ k ≤ ∏ i ∈ s n, (1 + c n i) := by
  filter_upwards [hsum, pow_le_exp_rpow (k := k) hε ha] with n hn hk
  refine hk.trans ((Real.exp_le_exp.2 ?_).trans (residual_bounds (s n) (c n) (hc n)).2.2)
  linarith

private lemma residual_pos (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) (hc : ∀ n, ∀ i ∈ s n, 0 ≤ c n i) :
    ∀ᶠ n : ℕ in atTop, 0 < ∏ i ∈ s n, (1 + c n i) :=
  Filter.Eventually.of_forall fun n => Finset.prod_pos fun i hi => by linarith [hc n i hi]

/-- Count >= A n^d and c >= n^(e - delta) uniformly with d + e > 0: min(c, 1) >= n^min(e', 0), so
    sum min(c, 1) >= A n^(d + min(e', 0)) with a positive exponent (e' = e - (d + e) / 2). -/
private lemma residual_faster (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) {A d e : ℝ} (hA : 0 < A) (hd : 0 < d)
    (hde : 0 < d + e) (hc : ∀ n, ∀ i ∈ s n, 0 ≤ c n i)
    (hcard : ∀ᶠ n : ℕ in atTop, A * (n : ℝ) ^ d ≤ (s n).card)
    (hlow : ∀ δ > 0, ∀ᶠ n : ℕ in atTop, ∀ i ∈ s n, (n : ℝ) ^ (e - δ) ≤ c n i) :
    Tendsto (fun n => Real.log (∏ i ∈ s n, (1 + c n i)) / Real.log (n : ℝ)) atTop atTop := by
  rw [← pow_le_iff_ratio (residual_pos s c hc)]
  intro k
  set e' := e - (d + e) / 2 with he'
  have hη : 0 < d + min e' 0 := by
    rcases le_total e' 0 with h | h
    · rw [min_eq_left h]
      linarith
    · rw [min_eq_right h]
      linarith
  refine residual_pow s c hη (half_pos hA) hc ?_ k
  filter_upwards [hcard, hlow ((d + e) / 2) (by linarith), one_le_nat] with n hn hl h1
  have hnpos : (0 : ℝ) < n := by linarith
  have hmin : ∀ i ∈ s n, (n : ℝ) ^ (min e' 0) ≤ min (c n i) 1 := fun i hi =>
    le_min ((Real.rpow_le_rpow_of_exponent_le h1 (min_le_left _ _)).trans (hl i hi))
      (Real.rpow_le_one_of_one_le_of_nonpos h1 (min_le_right _ _))
  calc 2 * (A / 2) * (n : ℝ) ^ (d + min e' 0)
      = A * (n : ℝ) ^ d * (n : ℝ) ^ (min e' 0) := by rw [Real.rpow_add hnpos]; ring
    _ ≤ ((s n).card : ℝ) * (n : ℝ) ^ (min e' 0) :=
        mul_le_mul_of_nonneg_right hn (Real.rpow_nonneg hnpos.le _)
    _ = (s n).card • (n : ℝ) ^ (min e' 0) := (nsmul_eq_mul _ _).symm
    _ ≤ ∑ i ∈ s n, min (c n i) 1 := Finset.card_nsmul_le_sum _ _ _ hmin

private lemma residual_const (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) {A d γ : ℝ} (hA : 0 < A) (hd : 0 < d)
    (hγ : 0 < γ) (hc : ∀ n, ∀ i ∈ s n, 0 ≤ c n i) (hcard : ∀ᶠ n : ℕ in atTop, A * (n : ℝ) ^ d ≤ (s n).card)
    (hg : ∀ n, ∀ i ∈ s n, γ ≤ c n i) :
    Tendsto (fun n => Real.log (∏ i ∈ s n, (1 + c n i)) / Real.log (n : ℝ)) atTop atTop := by
  refine residual_faster s c (e := 0) hA hd (by linarith) hc hcard fun δ hδ => ?_
  filter_upwards [(tendsto_rpow_neg_atTop hδ).comp tendsto_natCast_atTop_atTop |>.eventually
    (gt_mem_nhds hγ)] with n hn i hi
  rw [zero_sub]
  exact (le_of_lt hn).trans (hg n i hi)

/-- 0 <= log prod <= sum c <= C, so the ratio is squeezed by C / log n. -/
private lemma residual_bounded_sum (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) {C : ℝ} (hc : ∀ n, ∀ i ∈ s n, 0 ≤ c n i)
    (hsum : ∀ᶠ n : ℕ in atTop, ∑ i ∈ s n, c n i ≤ C) :
    Tendsto (fun n => Real.log (∏ i ∈ s n, (1 + c n i)) / Real.log (n : ℝ)) atTop (𝓝 0) := by
  have hC : Tendsto (fun n : ℕ => C / Real.log (n : ℝ)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hC ?_ ?_
  · filter_upwards [log_nat_pos] with n hlog
    refine div_nonneg (Real.log_nonneg ?_) hlog.le
    linarith [(residual_bounds (s n) (c n) (hc n)).1, Finset.sum_nonneg (hc n)]
  · filter_upwards [hsum, residual_pos s c hc, log_nat_pos] with n hn hpos hlog
    refine div_le_div_of_nonneg_right ?_ hlog.le
    calc Real.log (∏ i ∈ s n, (1 + c n i)) ≤ Real.log (Real.exp (∑ i ∈ s n, c n i)) :=
          Real.log_le_log hpos (residual_bounds (s n) (c n) (hc n)).2.1
      _ = ∑ i ∈ s n, c n i := Real.log_exp _
      _ ≤ C := hn

/-- Count <= B n^d and c <= n^(e + delta) with d + e < 0 and delta = -(d + e) / 2: sum c <= B n^(-delta) <= 1. -/
private lemma residual_bounded (s : ℕ → Finset ℕ) (c : ℕ → ℕ → ℝ) {B d e : ℝ} (hde : d + e < 0)
    (hc : ∀ n, ∀ i ∈ s n, 0 ≤ c n i) (hcard : ∀ᶠ n : ℕ in atTop, ((s n).card : ℝ) ≤ B * (n : ℝ) ^ d)
    (hup : ∀ δ > 0, ∀ᶠ n : ℕ in atTop, ∀ i ∈ s n, c n i ≤ (n : ℝ) ^ (e + δ)) :
    Tendsto (fun n => Real.log (∏ i ∈ s n, (1 + c n i)) / Real.log (n : ℝ)) atTop (𝓝 0) := by
  have hδ : 0 < -(d + e) / 2 := by linarith
  have hsmall := ((tendsto_rpow_neg_atTop hδ).comp tendsto_natCast_atTop_atTop).const_mul B
  refine residual_bounded_sum s c (C := 1) hc ?_
  filter_upwards [hcard, hup _ hδ, hsmall.eventually (gt_mem_nhds (by simp : B * 0 < 1)), one_le_nat]
    with n hn hu hs h1
  have hnpos : (0 : ℝ) < n := by linarith
  have hpow : (0 : ℝ) ≤ (n : ℝ) ^ (e + -(d + e) / 2) := Real.rpow_nonneg hnpos.le _
  calc ∑ i ∈ s n, c n i ≤ (s n).card • (n : ℝ) ^ (e + -(d + e) / 2) := Finset.sum_le_card_nsmul _ _ _ hu
    _ = ((s n).card : ℝ) * (n : ℝ) ^ (e + -(d + e) / 2) := nsmul_eq_mul _ _
    _ ≤ B * (n : ℝ) ^ d * (n : ℝ) ^ (e + -(d + e) / 2) := mul_le_mul_of_nonneg_right hn hpow
    _ = B * (n : ℝ) ^ (-(-(d + e) / 2)) := by
        rw [mul_assoc, ← Real.rpow_add hnpos]
        congr 2
        ring
    _ ≤ 1 := le_of_lt hs

theorem lipschitz_residual_product_identity_holds : lipschitz_residual_product_identity :=
  ⟨residual_bounds, fun s c _ _ k hε ha hc hsum => residual_pow s c hε ha hc hsum k,
    fun s c _ _ _ hA hd hde hc hcard hlow => residual_faster s c hA hd hde hc hcard hlow,
    fun s c _ _ _ hA hd hγ hc hcard hg => residual_const s c hA hd hγ hc hcard hg,
    fun s c _ _ _ hde hc hcard hup => residual_bounded s c hde hc hcard hup,
    fun s c _ hc hsum => residual_bounded_sum s c hc hsum⟩

/-! ### The recurrence of a stream's blocks -/

/-- The solution of x_(l+1) = a_l x_l + b_l satisfies the same recurrence one step on. -/
private lemma rec_solution_succ (a b : ℕ → ℝ) (x0 : ℝ) (L : ℕ) :
    (∏ l ∈ Finset.range (L + 1), a l) * x0 +
        ∑ j ∈ Finset.range (L + 1), b j * ∏ l ∈ Finset.Ico (j + 1) (L + 1), a l =
      a L * ((∏ l ∈ Finset.range L, a l) * x0 + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l)
        + b L := by
  rw [Finset.prod_range_succ, Finset.sum_range_succ, Finset.Ico_self, Finset.prod_empty]
  have hsum : ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) (L + 1), a l =
      a L * ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [Finset.prod_Ico_succ_top (Nat.succ_le_of_lt (Finset.mem_range.1 hj))]
    ring
  rw [hsum]
  ring

private lemma rec_upper (x a b : ℕ → ℝ) (ha : ∀ l, 0 ≤ a l) (h : ∀ l, x (l + 1) ≤ a l * x l + b l) (L : ℕ) :
    x L ≤ (∏ l ∈ Finset.range L, a l) * x 0 + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [rec_solution_succ]
    exact (h L).trans (add_le_add_left (mul_le_mul_of_nonneg_left ih (ha L)) _)

private lemma rec_lower (x a b : ℕ → ℝ) (ha : ∀ l, 0 ≤ a l) (h : ∀ l, a l * x l + b l ≤ x (l + 1)) (L : ℕ) :
    (∏ l ∈ Finset.range L, a l) * x 0 + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ≤ x L := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [rec_solution_succ]
    exact (add_le_add_left (mul_le_mul_of_nonneg_left ih (ha L)) _).trans (h L)

private lemma one_le_prod_of_one_le {a : ℕ → ℝ} (ha : ∀ l, 1 ≤ a l) (s : Finset ℕ) : 1 ≤ ∏ l ∈ s, a l := by
  calc (1 : ℝ) = ∏ l ∈ s, (1 : ℝ) := by simp
    _ ≤ ∏ l ∈ s, a l := Finset.prod_le_prod₀ (fun _ _ => zero_le_one) fun l _ => ha l

/-- The tail product over (j, L) is at most the whole product, as the factors are at least 1. -/
private lemma prod_Ico_le_prod_range {a : ℕ → ℝ} (ha : ∀ l, 1 ≤ a l) {j L : ℕ} (hj : j < L) :
    ∏ l ∈ Finset.Ico (j + 1) L, a l ≤ ∏ l ∈ Finset.range L, a l := by
  rw [← Finset.prod_range_mul_prod_Ico a (Nat.succ_le_of_lt hj)]
  nlinarith [one_le_prod_of_one_le ha (Finset.range (j + 1)), one_le_prod_of_one_le ha (Finset.Ico (j + 1) L)]

private lemma rec_sandwich (a b : ℕ → ℝ) (x0 : ℝ) (L : ℕ) (ha : ∀ l, 1 ≤ a l) (hb : ∀ l, 0 ≤ b l)
    (hx : 0 ≤ x0) :
    (∏ l ∈ Finset.range L, a l) * x0 ≤
        (∏ l ∈ Finset.range L, a l) * x0 + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ∧
    x0 + ∑ j ∈ Finset.range L, b j ≤
        (∏ l ∈ Finset.range L, a l) * x0 + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ∧
    (∏ l ∈ Finset.range L, a l) * x0 + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ≤
        (∏ l ∈ Finset.range L, a l) * (x0 + ∑ j ∈ Finset.range L, b j) ∧
    ∀ j < L, b j ≤ b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ∧
      b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ≤
        (∏ l ∈ Finset.range L, a l) * x0 + ∑ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ∧
      b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ≤ (∏ l ∈ Finset.range L, a l) * b j := by
  have hP := one_le_prod_of_one_le ha (Finset.range L)
  have hterm : ∀ j ∈ Finset.range L, 0 ≤ b j * ∏ l ∈ Finset.Ico (j + 1) L, a l := fun j _ =>
    mul_nonneg (hb j) (zero_le_one.trans (one_le_prod_of_one_le ha _))
  have hS := Finset.sum_nonneg hterm
  have hlow : ∀ j ∈ Finset.range L, b j ≤ b j * ∏ l ∈ Finset.Ico (j + 1) L, a l := fun j _ => by
    nlinarith [hb j, one_le_prod_of_one_le ha (Finset.Ico (j + 1) L)]
  have hup : ∀ j ∈ Finset.range L, b j * ∏ l ∈ Finset.Ico (j + 1) L, a l ≤ (∏ l ∈ Finset.range L, a l) * b j :=
    fun j hj => by
      have := prod_Ico_le_prod_range ha (Finset.mem_range.1 hj)
      nlinarith [hb j]
  refine ⟨by linarith, ?_, ?_, fun j hj => ⟨?_, ?_, hup j (Finset.mem_range.2 hj)⟩⟩
  · nlinarith [Finset.sum_le_sum hlow]
  · rw [mul_add]
    linarith [Finset.sum_le_sum hup, Finset.mul_sum (Finset.range L) b (∏ l ∈ Finset.range L, a l)]
  · exact hlow j (Finset.mem_range.2 hj)
  · have := Finset.single_le_sum hterm (Finset.mem_range.2 hj)
    nlinarith

theorem lipschitz_stack_recurrence_identity_holds : lipschitz_stack_recurrence_identity :=
  ⟨fun x a b ha => ⟨fun h L => rec_upper x a b ha h L, fun h L => rec_lower x a b ha h L⟩,
    fun a b x0 L ha hb hx => rec_sandwich a b x0 L ha hb hx⟩

end TensorEngine
