import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.VardimRate.BorelTails.WeightedBudget
import TensorEngine.Proofs.VardimRate.BorelTails.TrialMoment

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

open ProbabilityTheory

variable {B K C : ℝ}

def radius (K : ℝ) (e : Fin k → ℝ) := K * (1+‖e‖)

lemma radius_one (hK : 1 ≤ K) (e : Fin k → ℝ) : 1 ≤ radius K e :=
  one_le_mul_of_one_le_of_one_le hK (le_add_of_nonneg_right (norm_nonneg _))

lemma radius_bound {b : ℝ} (hb : 1 ≤ b) (hK : 1 ≤ K) (e : Fin k → ℝ) :
    K*(1+‖e‖)^b ≤ radius K e ^ b := by
  rw [radius,
    Real.mul_rpow (zero_le_one.trans hK) (by positivity)]
  have he := Real.rpow_le_rpow_of_exponent_le hK hb
  rw [Real.rpow_one] at he
  exact mul_le_mul_of_nonneg_right he (by positivity)

lemma radius_moment (hK : 1 ≤ K) (hc : 0 < C) (hβ : (TailScale.power β).Valid)
    (hB : B * β ≤ 2) (k : ℕ) :
    ∃ a > (0:ℝ), Integrable (fun e => trialWeight a β (C * radius K e ^ B)) (stdPi k) := by
  have hk := zero_lt_one.trans_le hK
  obtain ⟨_,L,hL,a,ha,ht⟩ := gaussian_power_cost hβ hB k (C*K^B) (by positivity)
  have he (e : Fin k → ℝ) : C * radius K e ^ B = C*K^B * (1+‖e‖)^B := by
    rw [radius,Real.mul_rpow hk.le (by positivity),mul_assoc]
  refine ⟨a/8,by positivity,?_⟩
  have hi := scale_moment (.power β) hβ (Y := fun e => C*K^B * (1+‖e‖)^B)
    (by fun_prop) (fun _ => by positivity) hL ha ht
  simp_rw [he,trialWeight,abs_of_nonneg (by positivity : 0 ≤ C*K^B * (1+‖(_ : Fin k → ℝ)‖)^B)]
  exact hi

lemma radius_integrable (hK : 1 ≤ K) (hc : 0 < C) (b : ℝ) (k : ℕ) :
    Integrable (fun e => C * radius K e ^ b) (stdPi k) := by
  obtain ⟨n,hn⟩ := exists_nat_ge b
  have hk := zero_lt_one.trans_le hK
  refine ((integrable_one_add_norm_pow_stdPi k n).const_mul (C*K^b)).mono' ?_ (ae_of_all _ fun e => ?_)
  · unfold radius
    exact (by fun_prop : Measurable _).aestronglyMeasurable
  rw [Real.norm_eq_abs,abs_of_nonneg (by positivity [show 0 ≤ radius K e from zero_le_one.trans (radius_one hK e)]),radius,Real.mul_rpow hk.le
    (by positivity),← mul_assoc,← Real.rpow_natCast]
  exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le (one_le_one_add_norm e) hn) (by positivity)

/-- Use the full innovation row, rather than a product of two polynomial envelopes. -/
lemma trial_envelope (hK : 1 ≤ K) (hc : 0 < C) (hβ : (TailScale.power β).Valid)
    (hb : 0 ≤ B) (hB : B * β ≤ 2) (k : ℕ) :
    ∃ H : (Fin k → ℝ) × ℝ → ℝ, Measurable H ∧ (∀ z, 0 ≤ H z) ∧
      (∀ e y, C * (radius K e + |y|)^B ≤ H (e,y)) ∧ ∃ a > (0:ℝ),
        Integrable (fun x => Real.exp (a*H x^β)) ((stdPi k).prod (gaussianReal 0 1)) := by
  let L := C+1
  have hl : 1 ≤ L := le_add_of_nonneg_left hc.le
  let Y := fun e : Fin (k+1) → ℝ => L * radius (2*K) e ^ B
  have hk : 1 ≤ 2*K := by linarith
  have hy (e) : 1 ≤ Y e := one_le_mul_of_one_le_of_one_le hl (Real.one_le_rpow (radius_one hk _) hb)
  have hm : Measurable Y := by
    unfold Y radius
    fun_prop
  obtain ⟨a,ha,hi⟩ := radius_moment hk (zero_lt_one.trans_le hl) hβ hB (k+1)
  have he : Integrable (fun e => Real.exp (a*Y e^β)) (stdPi (k+1)) := by
    refine hi.mono' (by exact (by fun_prop : Measurable _).aestronglyMeasurable) (ae_of_all _ fun e => ?_)
    rw [Real.norm_eq_abs,abs_of_pos (Real.exp_pos _)]
    change _ ≤ (Y e)^2*Real.exp (a*|Y e|^β)
    rw [abs_of_nonneg (zero_le_one.trans (hy e))]
    exact le_mul_of_one_le_left (Real.exp_pos _).le (one_le_pow₀ (hy e))
  let Z := fun q : (Fin k → ℝ) × ℝ => Fin.snoc (α := fun _ => ℝ) q.1 q.2
  have hz := measurePreserving_snocRow k
  refine ⟨Y ∘ Z,hm.comp hz.measurable,fun q => zero_le_one.trans (hy _),?_,a,ha,hz.integrable_comp_of_integrable he⟩
  intro e y
  let u := Z (e,y)
  have he' : ‖e‖ ≤ ‖u‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => by
    simpa only [u,Z,Fin.snoc_castSucc] using norm_le_pi_norm u i.castSucc
  have hy' : |y| ≤ ‖u‖ := by simpa only [u,Z,Fin.snoc_last,Real.norm_eq_abs] using norm_le_pi_norm u (Fin.last k)
  have hp := zero_lt_one.trans_le hK
  refine mul_le_mul (show C ≤ L from le_add_of_nonneg_right zero_le_one)
    (Real.rpow_le_rpow (by positivity [show 0 ≤ radius K e from zero_le_one.trans (radius_one hK e)]) ?_ hb) (by positivity [show 0 ≤ radius K e from zero_le_one.trans (radius_one hK e)]) (zero_le_one.trans hl)
  change K*(1+‖e‖)+|y| ≤ 2*K*(1+‖u‖)
  nlinarith [mul_le_mul_of_nonneg_left he' hp.le,le_mul_of_one_le_left (norm_nonneg u) hK]

end TensorEngine.Programs.Measurable
