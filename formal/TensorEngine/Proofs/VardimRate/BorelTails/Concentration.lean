import TensorEngine.Proofs.VardimRate.BorelTails.TailScale
import TensorEngine.Proofs.VardimRate.SubWeibull

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Convert the scale tail to an exponential moment, including a quadratic prefactor. -/
lemma scale_moment (H : TailScale) (hH : H.Valid) {Y : Ω → ℝ}
    (hY : Measurable Y) (hY₀ : ∀ x, 0 ≤ Y x)
    {K a : ℝ} (hK : 0 < K) (ha : 0 < a)
    (ht : ∀ t ≥ 0, μ {x | t < Y x} ≤ ENNReal.ofReal (K * Real.exp (-(a * H.eval t)))) :
    Integrable (fun x => Y x ^ 2 * Real.exp (a/8 * H.eval (Y x))) μ := by
  let Z := fun x => 1 + H.eval (Y x)
  have hz : Measurable Z := by
    unfold Z
    cases H <;> simp only [TailScale.eval, logScale] <;> fun_prop
  have hz₁ (x) : 1 ≤ Z x := le_add_of_nonneg_right (H.nonneg (hY₀ x))
  let C := max (K * Real.exp a) (Real.exp (a * (1 + H.eval 0)))
  have ht' (u : ℝ) (_ : 0 ≤ u) :
      μ {x | u ≤ |Z x|} ≤ ENNReal.ofReal (C * Real.exp (-(a/2 * u^(1:ℝ)))) := by
    rw [Real.rpow_one]
    by_cases hu : H.eval 0 ≤ u/2 - 1
    · obtain ⟨t,ht₀,he⟩ := H.attains hH hu
      have hpos : 0 < u := by linarith [H.nonneg (le_refl (0:ℝ))]
      have hsub : {x | u ≤ |Z x|} ⊆ {x | t < Y x} := by
        intro x hx
        change u ≤ |Z x| at hx
        rw [abs_of_nonneg (zero_le_one.trans (hz₁ x))] at hx
        change t < Y x
        refine lt_of_not_ge fun h => ?_
        have hle := H.eval_mono hH (hY₀ x) h
        unfold Z at hx
        linarith
      refine ((measure_mono hsub).trans (ht t ht₀)).trans (ENNReal.ofReal_le_ofReal ?_)
      rw [he, show -(a*(u/2-1)) = a + -(a/2*u) by ring, Real.exp_add, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (le_max_left _ _) (Real.exp_pos _).le
    · refine prob_le_one.trans ?_
      rw [← ENNReal.ofReal_one]
      refine ENNReal.ofReal_le_ofReal (le_trans ?_
        (mul_le_mul_of_nonneg_right (le_max_right _ _) (Real.exp_pos _).le))
      rw [← Real.exp_add, Real.one_le_exp_iff]
      nlinarith
  have hC : 0 ≤ C := le_trans (mul_nonneg hK.le (Real.exp_pos _).le) (le_max_left _ _)
  have hm := (BetaStar.tail_exponential_moment μ Z hz
    hC (half_pos ha) one_pos (j := 1) le_rfl ht').1
  obtain ⟨N,hN⟩ := eventually_atTop.1 ((H.eventually_log hH 2 (a/8) (by norm_num)
    (by positivity)).and (eventually_gt_atTop 0))
  refine (hm.const_mul (N^2+1)).mono' ?_ (ae_of_all _ fun x => ?_)
  · cases H <;> simp only [TailScale.eval, logScale] <;> fun_prop
  have hy : Y x ^ 2 ≤ (N^2+1) * Real.exp (a/8 * H.eval (Y x)) := by
    by_cases hn : N ≤ Y x
    · obtain ⟨hlog,hx⟩ := hN _ hn
      refine le_trans ?_ (le_mul_of_one_le_left (Real.exp_pos _).le
        (le_add_of_nonneg_left (sq_nonneg N)))
      rw [← Real.log_le_iff_le_exp (pow_pos hx 2), Real.log_pow]
      simpa using hlog
    · exact (show Y x ^ 2 ≤ N^2+1 by nlinarith [hY₀ x]).trans
        (le_mul_of_one_le_right (by positivity) (Real.one_le_exp_iff.2
          (mul_nonneg (by positivity) (H.nonneg (hY₀ x)))))
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), abs_of_nonneg (zero_le_one.trans (hz₁ x)),
    Real.rpow_one]
  refine (mul_le_mul_of_nonneg_right hy (Real.exp_pos _).le).trans ?_
  rw [mul_assoc, ← Real.exp_add]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  refine le_trans ?_ (le_mul_of_one_le_left (Real.exp_pos _).le (hz₁ x))
  apply Real.exp_le_exp.2
  unfold Z
  linarith

/-- Truncate before applying the product MGF; the full mean is an upper bound on the clipped mean. -/
private lemma tilt_bound {X Y V : Ω → ℝ} (hX : Measurable X) (hi : Integrable X μ)
    (hXY : ∀ x, 0 ≤ X x ∧ X x ≤ Y x) (hiV : Integrable V μ) (hV : ∀ x, Y x ^ 2 ≤ V x)
    {lam m : ℝ} (hlam : 0 ≤ lam)
    (hcut : ∀ x, X x ≤ m → X x ^ 2 * Real.exp (lam * X x) ≤ V x) :
    let U := {x | X x ≤ m}.indicator X
    Integrable (fun x => Real.exp (lam * U x)) μ ∧
      (∫ x, Real.exp (lam * U x) ∂μ) ≤ 1 + lam * (∫ x, X x ∂μ) + lam^2 * ∫ x, V x ∂μ := by
  let U := {x | X x ≤ m}.indicator X
  have hm : Measurable U := hX.indicator (measurableSet_le hX measurable_const)
  let F := fun x => 1 + lam * X x + lam^2 * V x
  have hf : Integrable F μ := ((integrable_const 1).add (hi.const_mul _)).add (hiV.const_mul _)
  have hle (x) : Real.exp (lam * U x) ≤ F x := by
    have hu : 0 ≤ U x ∧ U x ≤ X x ∧ U x^2 * Real.exp (lam * U x) ≤ V x := by
      by_cases hx : X x ≤ m
      · rw [show U x = X x from Set.indicator_of_mem (show x ∈ {y | X y ≤ m} from hx) X]
        exact ⟨(hXY x).1, le_rfl, hcut x hx⟩
      · rw [show U x = 0 from Set.indicator_of_notMem (show x ∉ {y | X y ≤ m} from hx) X]
        exact ⟨le_rfl, (hXY x).1, by simpa using (sq_nonneg _).trans (hV x)⟩
    refine (Forward.exp_le_one_add_add_sq_mul_exp_abs _).trans ?_
    rw [abs_of_nonneg (mul_nonneg hlam hu.1)]
    unfold F
    exact add_le_add (add_le_add_right (mul_le_mul_of_nonneg_left hu.2.1 hlam) _)
      (by linarith [mul_le_mul_of_nonneg_left hu.2.2 (sq_nonneg lam),
        mul_nonneg (sq_nonneg lam) ((sq_nonneg _).trans (hV x))])
  have hint : Integrable (fun x => Real.exp (lam * U x)) μ := hf.mono'
    (by fun_prop) (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      exact hle x)
  refine ⟨hint,(integral_mono hint hf hle).trans_eq ?_⟩
  unfold F
  rw [integral_add ((integrable_const _).fun_add (hi.const_mul _)) (hiV.const_mul _),
    integral_add (integrable_const _) (hi.const_mul _), integral_const_mul, integral_const_mul]
  simp
/-- Dominated one-sided concentration with constants uniform in the dominated observable. -/
lemma dominated_iid_tail {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (H : TailScale) (hH : H.Valid) (Y : Ω → ℝ) (hY : Measurable Y) (hY₀ : ∀ x, 0 ≤ Y x)
    (K a : ℝ) (hK : 0 < K) (ha : 0 < a)
    (hdom : ∀ t ≥ 0, μ {x | t < Y x} ≤ ENNReal.ofReal (K * Real.exp (-(a * H.eval t)))) :
    ∃ C > (0 : ℝ), ∃ c > (0 : ℝ), ∀ (X : Ω → ℝ), Measurable X →
      (∀ x, 0 ≤ X x ∧ X x ≤ Y x) → ∀ (m : ℕ), 0 < m → ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
        Measure.pi (fun _ : Fin m => μ)
          {x | (∫ z, X z ∂μ) + δ < (∑ i, X (x i)) / m} ≤
            ENNReal.ofReal (C * Real.exp (-(c * δ^2 * H.eval m))) := by
  let V := fun x => Y x ^ 2 * Real.exp (a/8 * H.eval (Y x))
  have hiV : Integrable V μ := scale_moment H hH hY hY₀ hK ha hdom
  have hV (x) : Y x ^ 2 ≤ V x := le_mul_of_one_le_right (sq_nonneg _)
    (Real.one_le_exp_iff.2 (mul_nonneg (by positivity) (H.nonneg (hY₀ x))))
  let v := ∫ x, V x ∂μ
  have hv : 0 ≤ v := integral_nonneg fun x => (sq_nonneg _).trans (hV x)
  obtain ⟨B,hB,hs⟩ := H.slope hH
  let R := B * H.eval 1
  have hr : 0 ≤ R := mul_nonneg hB.le (H.nonneg zero_le_one)
  let b := min (a/8/B) (1/(2*(R+1)*(v+1)))
  have hb : 0 < b := lt_min (by positivity) (by positivity)
  have hc : b*B ≤ a/8 := (le_div_iff₀ hB).1 (min_le_left _ _)
  have hvb : b*R*v ≤ 1/2 := by
    have hh := (le_div_iff₀ (by positivity : 0 < 2*(R+1)*(v+1))).1
      (show b ≤ 1/(2*(R+1)*(v+1)) from min_le_right _ _)
    linarith [mul_nonneg hb.le hr, mul_nonneg hb.le hv]
  obtain ⟨N,hN⟩ := eventually_atTop.1 (H.eventually_log hH 1 (a/2) one_pos (by positivity))
  let D := max 1 N
  have hD : 0 < D := zero_lt_one.trans_le (le_max_left _ _)
  let c := min (a/2) (b/2)
  refine ⟨D*K+1, by positivity, c, lt_min (by positivity) (by positivity),
    fun X hX hXY m hm δ hδ hδ₁ => ?_⟩
  let P := Measure.pi fun _ : Fin m => μ
  let z := H.eval m
  have hz : 0 ≤ z := H.nonneg (Nat.cast_nonneg _)
  have hm₀ : (0:ℝ) < m := Nat.cast_pos.2 hm
  have hm₁ : (1:ℝ) ≤ m := by exact_mod_cast hm
  have hcost : z ≤ R * m := by
    have hh := hs m hm₁ 1 zero_le_one hm₁
    unfold R z
    linarith
  let t := b*δ*z/m
  have ht : 0 ≤ t := by
    unfold t
    positivity
  have htm : t*m = b*δ*z := div_mul_cancel₀ _ hm₀.ne'
  have htv : t*v ≤ δ/2 := by
    have ht' : t ≤ b*δ*R := by
      apply (div_le_iff₀ hm₀).2
      exact (mul_le_mul_of_nonneg_left hcost (by positivity : 0 ≤ b*δ)).trans_eq (by ring)
    linarith [mul_le_mul_of_nonneg_right ht' hv, mul_le_mul_of_nonneg_right hvb hδ.le]
  have hi : Integrable X μ := ((integrable_const 1).add hiV).mono'
    hX.aestronglyMeasurable (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hXY x).1]
      change X x ≤ 1 + V x
      nlinarith [(hXY x).2,hV x])
  have hcut (x) (hx : X x ≤ m) : X x ^ 2 * Real.exp (t * X x) ≤ V x := by
    have hx₀ := (hXY x).1
    have h₁ : t * X x ≤ a/8 * H.eval (X x) := by
      apply le_of_mul_le_mul_right _ hm₀
      calc
        _ = b * δ * (H.eval m * X x) := by
          rw [mul_right_comm, htm]
          unfold z
          ring
        _ ≤ b * δ * (B * m * H.eval (X x)) :=
          mul_le_mul_of_nonneg_left (hs m hm₁ _ hx₀ hx) (by positivity)
        _ = b * B * δ * (H.eval (X x) * m) := by ring
        _ ≤ _ := by
          rw [mul_assoc (a/8)]
          exact mul_le_mul_of_nonneg_right
            ((mul_le_of_le_one_right (by positivity) hδ₁).trans hc)
            (mul_nonneg (H.nonneg hx₀) hm₀.le)
    exact mul_le_mul (pow_le_pow_left₀ hx₀ (hXY x).2 2) (Real.exp_le_exp.2
      (h₁.trans (mul_le_mul_of_nonneg_left (H.eval_mono hH hx₀ (hXY x).2) (by positivity))))
      (Real.exp_pos _).le (sq_nonneg _)
  let U := {x | X x ≤ (m:ℝ)}.indicator X
  let F := fun x => Real.exp (t * U x)
  let u := ∫ x, X x ∂μ
  obtain ⟨hf,hmf⟩ := tilt_bound hX hi hXY hiV hV ht hcut
  have hmgf : (∫ x, F x ∂μ) ≤ Real.exp (t*(u+δ/2)) := by
    refine hmf.trans (le_trans ?_ (Real.add_one_le_exp _))
    change 1 + t*u + t^2*v ≤ _
    linarith [mul_le_mul_of_nonneg_left htv ht]
  let E := ⋃ i : Fin m, {x : Fin m → Ω | (m:ℝ) < Y (x i)}
  let W := fun x : Fin m → Ω => ∏ i, F (x i)
  let T := Real.exp (t * m * (u+δ))
  have hsub : {x : Fin m → Ω | (∫ x, X x ∂μ) + δ < (∑ i, X (x i)) / m} ⊆
      E ∪ {x | T ≤ W x} := by
    intro x hx
    by_cases h : x ∈ E
    · exact Or.inl h
    right
    have hU (i) : U (x i) = X (x i) := Set.indicator_of_mem
      (show x i ∈ {y | X y ≤ (m:ℝ)} from (hXY _).2.trans
        (le_of_not_gt fun h' => h (Set.mem_iUnion.2 ⟨i,h'⟩))) X
    change T ≤ W x
    unfold W F T
    simp only [hU, ← Real.exp_sum, ← Finset.mul_sum]
    rw [mul_assoc]
    exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left ((lt_div_iff₀' hm₀).1 hx).le ht)
  let L := Real.exp (-(c * δ^2 * z))
  have hu : P {x | T ≤ W x} ≤ ENNReal.ofReal L := by
    have hiW : Integrable W P := Integrable.fintype_prod (μ := fun _ : Fin m => μ)
      (f := fun _ => F) fun _ => hf
    refine (Programs.Univ.meas_ge_le_ofReal_integral hiW
      (fun _ => Finset.prod_nonneg fun _ _ => (Real.exp_pos _).le) (Real.exp_pos _)).trans
      (ENNReal.ofReal_le_ofReal ?_)
    have he : (∫ x, W x ∂P) = (∫ y, F y ∂μ)^m := by
      simpa only [Fintype.card_fin] using integral_fintype_prod_eq_pow (ι := Fin m) (μ := μ) F
    rw [he, div_le_iff₀ (Real.exp_pos _)]
    refine (pow_le_pow_left₀ (integral_nonneg fun _ => (Real.exp_pos _).le) hmgf m).trans ?_
    unfold L
    rw [← Real.exp_nat_mul, ← Real.exp_add, ← mul_assoc, mul_comm (m:ℝ) t, htm]
    apply Real.exp_le_exp.2
    linarith [mul_le_mul_of_nonneg_right (show c ≤ b/2 from min_le_right _ _)
      (show 0 ≤ δ^2*z by positivity)]
  have he : P E ≤ ENNReal.ofReal (D*K*L) := by
    refine (measure_iUnion_fintype_le P _).trans ?_
    refine le_trans (b := ∑ _ : Fin m, ENNReal.ofReal (K*Real.exp (-(a*z)))) ?_ ?_
    · refine Finset.sum_le_sum fun i _ => ?_
      exact ((measurePreserving_eval (fun _ : Fin m => μ) i).measure_preimage
        (measurableSet_lt measurable_const hY).nullMeasurableSet).le.trans (hdom _ hm₀.le)
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
      ← ENNReal.ofReal_mul hm₀.le]
    have hwidth : (m:ℝ) ≤ D * Real.exp (a/2*z) := by
      by_cases h : N ≤ (m:ℝ)
      · exact ((Real.log_le_iff_le_exp hm₀).1 (by simpa using hN _ h)).trans
          (le_mul_of_one_le_left (Real.exp_pos _).le (le_max_left _ _))
      · exact ((not_le.mp h).le.trans (le_max_right _ _)).trans (le_mul_of_one_le_right hD.le
          (Real.one_le_exp_iff.2 (by positivity)))
    apply ENNReal.ofReal_le_ofReal
    calc
      _ ≤ D * Real.exp (a/2*z) * (K * Real.exp (-(a*z))) :=
        mul_le_mul_of_nonneg_right hwidth (by positivity)
      _ = D*K * Real.exp (a/2*z + -(a*z)) := by
        rw [Real.exp_add]
        ring
      _ ≤ _ := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        apply Real.exp_le_exp.2
        have hδ₂ : δ^2 ≤ 1 := pow_le_one₀ hδ.le hδ₁
        have hcz : c*δ^2 ≤ a/2 := (mul_le_of_le_one_right
          (show 0 ≤ c from le_min (by positivity) (by positivity)) hδ₂).trans (min_le_left _ _)
        linarith [mul_le_mul_of_nonneg_right hcz hz]
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add he hu).trans ?_))
  rw [← ENNReal.ofReal_add (by
      unfold L
      positivity) (Real.exp_pos _).le, add_mul, one_mul]

end TensorEngine.VardimReal.BorelTails
