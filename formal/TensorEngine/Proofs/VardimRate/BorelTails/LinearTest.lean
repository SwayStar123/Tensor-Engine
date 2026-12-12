import TensorEngine.Proofs.VardimRate.BorelTails.RowControl
import TensorEngine.Proofs.VardimRate.BorelTails.Concentration
import TensorEngine.Proofs.VardimRate.SubWeibull

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable

variable {k m : ℕ} {f : (Fin k → ℝ) → ℝ} {H : TailScale}

/-- A test with quadratic cost on linearly bounded rows of any fixed radius. -/
def LinearTest (H : TailScale) (k : ℕ) (f : (Fin k → ℝ) → ℝ) : Prop :=
  Controlled f ∧ ∀ K > (0:ℝ), ∃ Y : ℝ → ℝ, Measurable Y ∧
    (∀ r ≥ 1, 0 ≤ Y r) ∧ (∃ L > (0:ℝ), ∀ r ≥ 1, H.eval (Y r) ≤ L*r^2) ∧
    ∀ r ≥ 1, ∀ u, ‖u‖ ≤ K*r → |f u| ≤ Y r

lemma LinearTest.precomp (hf : LinearTest H k f) {L : ℝ} (hl : 0 < L)
    (g : (Fin m → ℝ) → Fin k → ℝ) (hg : ∀ u, ‖g u‖ ≤ L*‖u‖) :
    LinearTest H m (fun u => f (g u)) := by
  constructor
  · obtain ⟨β,hβ,hβ₂,hf⟩ := hf.1.exists_bound
    obtain ⟨A,B,hA,hB,hf⟩ := hf β le_rfl
    refine ⟨A,B*L^β,β,hβ,hβ₂,fun u => (hf _).trans ?_⟩
    rw [mul_assoc B, ← Real.mul_rpow hl.le (norm_nonneg _)]
    gcongr
    exact hg _
  · intro K hK
    obtain ⟨Y,hm,hn,hc,hy⟩ := hf.2 (L*K) (by positivity)
    refine ⟨Y,hm,hn,hc,fun r hr u hu => hy r hr _ ((hg u).trans ?_)⟩
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left hu hl.le

lemma Growth.linearTest {q β : ℝ} (hf : Growth q f) (hq : 0 ≤ q) (_hβ : 0 < β)
    (hbudget : q * β ≤ 2) : LinearTest (.power β) k f := by
  refine ⟨(hf.control hq one_pos).controlled one_pos one_lt_two, fun K hK => ?_⟩
  obtain ⟨A,hA,hf⟩ := hf
  let C := A * (1+K)^q
  have hc : 0 < C := by
    unfold C
    positivity
  refine ⟨fun r => C*r^q, by fun_prop, fun r hr => mul_nonneg hc.le
    (Real.rpow_nonneg (zero_le_one.trans hr) _), ⟨C^β, by positivity, fun r hr => ?_⟩,
    fun r hr u hu => (hf u).trans ?_⟩
  · change (C*r^q)^β ≤ _
    rw [Real.mul_rpow hc.le (Real.rpow_nonneg (zero_le_one.trans hr) q),
      ← Real.rpow_mul (zero_le_one.trans hr)]
    exact mul_le_mul_of_nonneg_left (by
      simpa only [Real.rpow_two] using Real.rpow_le_rpow_of_exponent_le hr hbudget) (by positivity)
  · unfold C
    dsimp only
    rw [mul_assoc, ← Real.mul_rpow (by positivity) (zero_le_one.trans hr)]
    exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity) (by linarith) hq) hA.le

lemma Control.linearTest {h : ℝ} (hf : Control h f) (hh : 0 < h) (hh₂ : h < 2) :
    LinearTest (.logarithmic (2/h)) k f := by
  refine ⟨hf.controlled hh hh₂, fun K hK => ?_⟩
  obtain ⟨A,hA,B,hB,hf⟩ := hf
  let C := B * (1+K)^h
  have hc : 0 < C := by
    unfold C
    positivity
  let Y := fun r : ℝ => A * Real.exp (C * r^h)
  have hy (r) : 0 < Y r := mul_pos hA (Real.exp_pos _)
  let L := Real.log (2+A) + C
  have hlog := Real.log_pos (by linarith : 1 < 2+A)
  have hl : 0 < L := add_pos hlog hc
  refine ⟨Y, by
    unfold Y
    fun_prop, fun r _ => (hy r).le, ⟨L^(2/h), by positivity,
    fun r hr => ?_⟩, fun r hr u hu => (hf u).trans ?_⟩
  · have hr' := zero_le_one.trans hr
    have hex := Real.one_le_exp_iff.2 (mul_nonneg hc.le (Real.rpow_nonneg hr' h))
    have hle : 2+Y r ≤ (2+A)*Real.exp (C * r^h) := by
      unfold Y
      linarith
    have ht := Real.log_le_log (show 0 < 2+Y r by linarith [hy r]) hle
    rw [Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp] at ht
    have he : Real.log (2+Y r) ≤ L*r^h := by
      unfold L
      linarith [mul_le_mul_of_nonneg_left (Real.one_le_rpow hr hh.le) hlog.le]
    refine (Real.rpow_le_rpow (Real.log_nonneg (by linarith [hy r])) he
      (show 0 ≤ 2/h by positivity)).trans_eq ?_
    rw [Real.mul_rpow hl.le (by positivity), ← Real.rpow_mul hr', mul_div_cancel₀ _ hh.ne',
      Real.rpow_two]
  · unfold Y C
    rw [mul_assoc B, ← Real.mul_rpow (by positivity) (zero_le_one.trans hr)]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (by positivity) (by linarith) hh.le) hB.le)) hA.le

/-- A quadratic Gaussian cost bound supplies both integrability and a scale tail. -/
lemma gaussian_cost (hH : H.Valid) {Y : (Fin k → ℝ) → ℝ} (hm : Measurable Y)
    (hn : ∀ z, 0 ≤ Y z) {L : ℝ} (hl : 0 < L)
    (hc : ∀ z, H.eval (Y z) ≤ L*(1+‖z‖)^2) :
    Integrable Y (stdPi k) ∧ ∃ C > (0:ℝ), ∃ c > (0:ℝ), ∀ t ≥ 0,
      stdPi k {z | t < Y z} ≤ ENNReal.ofReal (C * Real.exp (-(c * H.eval t))) := by
  obtain ⟨a,ha,hi⟩ := Forward.integrable_exp_rpow_of_growth
    (f := fun z : Fin k → ℝ => (1+‖z‖)^2) (by fun_prop)
    (q := 1) (A := 1) (fun z => by rw [abs_of_nonneg (by positivity), one_mul])
  have hi' : Integrable (fun z : Fin k → ℝ => Real.exp (a*(1+‖z‖)^2)) (stdPi k) := by
    norm_num [abs_of_nonneg (sq_nonneg (_:ℝ))] at hi
    exact hi
  let C := 1 + ∫ z : Fin k → ℝ, Real.exp (a*(1+‖z‖)^2) ∂stdPi k
  have hC : 0 < C := add_pos_of_pos_of_nonneg one_pos (integral_nonneg fun _ => (Real.exp_pos _).le)
  have ht (t : ℝ) (ht : 0 ≤ t) :
      stdPi k {z | t < Y z} ≤ ENNReal.ofReal (C * Real.exp (-(a/L * H.eval t))) := by
    rw [Real.exp_neg, ← div_eq_mul_inv]
    refine le_trans (measure_mono ?_) ((Univ.meas_ge_le_ofReal_integral hi'
      (fun _ => (Real.exp_pos _).le) (Real.exp_pos _)).trans (ENNReal.ofReal_le_ofReal
        (div_le_div_of_nonneg_right (le_add_of_nonneg_left zero_le_one) (Real.exp_pos _).le)))
    intro z hz
    change t < Y z at hz
    apply Real.exp_le_exp.2
    have hle := (H.eval_mono hH ht hz.le).trans (hc z)
    refine (mul_le_mul_of_nonneg_left hle (by positivity : 0 ≤ a/L)).trans_eq ?_
    rw [← mul_assoc, div_mul_cancel₀ _ hl.ne']
  refine ⟨?_, C,hC,a/L,by positivity,ht⟩
  have hv := scale_moment H hH hm hn hC (div_pos ha hl) ht
  refine ((integrable_const 1).add hv).mono' hm.aestronglyMeasurable (ae_of_all _ fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (hn z)]
  simp only [Pi.add_apply]
  have he := Real.one_le_exp_iff.2 (mul_nonneg (by positivity : 0 ≤ a/L/8) (H.nonneg (hn z)))
  nlinarith [mul_le_mul_of_nonneg_left he (sq_nonneg (Y z))]

end TensorEngine.VardimReal.BorelTails
