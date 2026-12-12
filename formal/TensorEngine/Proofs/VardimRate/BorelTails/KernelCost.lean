import TensorEngine.Proofs.VardimRate.BorelTails.IidCost
import TensorEngine.Proofs.VardimRate.BorelTails.JointEnvelope
import TensorEngine.Proofs.VardimRate.BorelTails.JointEvent

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

/-- Each active width dominates the minimum, even without an aspect-ratio bound. -/
lemma JointRate.window (A : Design mat tr σ φ θ) (o : A.O) (hβ : 0 ≤ β) {K c s : ℝ}
    (hK : 0 < K) (hc : 0 < c) (hs : 0 < s) :
    JointRate A β (fun z t => ENNReal.ofReal (K*Real.exp (-(c*twoScale β (A.r z o) (s*t))))) := by
  refine ⟨K,hK,c*min (s^2) (s^β),by positivity,Eventually.of_forall fun z t ht _ => ?_⟩
  have hw : (A.m z:ℝ) ≤ A.r z o := Nat.cast_le.2 (A.m_le z o)
  rw [mul_assoc]
  exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
    (neg_le_neg (mul_le_mul_of_nonneg_left (twoScale_shrink (Nat.cast_nonneg _) hw ht.le hs hβ)
      hc.le))) hK.le)

def kernelCost (C B d K τ : ℝ) (e : Fin k → ℝ) :=
  C * min (radius K e ^ B) (τ * radius K e ^ (B+d))

/-- Only the mean sees the higher derivative degree. Fluctuations use the lower-degree cap. -/
lemma kernel_cost (A : Design mat tr σ φ θ) (k : ℕ) {B C K : ℝ} (d : ℝ)
    (hβ : (TailScale.power β).Valid) (hB : B * β ≤ 2)
    (hK : 1 ≤ K) (hc : 0 < C) :
    ∃ γ > (0:ℝ), JointEvent A β k fun z t e =>
      winAvg (A.r z (A.oOut k)) (fun i => kernelCost C B d K (γ*t) (e i)) ≤ t/4 := by
  obtain ⟨a,ha,hi⟩ := radius_moment hK hc hβ hB k
  obtain ⟨L,hL,b,hb,h⟩ := iid_two_scale hβ.1 hβ.2 ha (H := fun e => C * radius K e ^ B)
    (by
      unfold radius
      fun_prop) hi
  let G := fun e : Fin k → ℝ => C * radius K e ^ (B+d)
  let g := ∫ e, G e ∂stdPi k
  have hg (e) : 0 ≤ G e := mul_nonneg hc.le (Real.rpow_nonneg (zero_le_one.trans (radius_one hK _)) _)
  have hg₀ : 0 ≤ g := integral_nonneg hg
  let s := (1:ℝ)/8
  have hs : 0 < s := by norm_num [s]
  let γ := s/(g+1)
  have hp : 0 < γ := by
    unfold γ
    positivity
  refine ⟨γ,hp,(JointRate.window A (A.oOut k) hβ.1.le hL hb hs).mono ?_⟩
  refine Eventually.of_forall fun z t ht _ => ?_
  let F := fun e : Fin k → ℝ => kernelCost C B d K (γ*t) e
  have hf : Measurable F := by
    unfold F kernelCost radius
    fun_prop
  have hn (e) : 0 ≤ F e := by
    have := zero_lt_one.trans_le (radius_one hK e)
    unfold F kernelCost
    positivity
  have he : (∫ e, F e ∂stdPi k) ≤ s*t := by
    refine le_trans (integral_mono_of_nonneg (ae_of_all _ hn)
      ((radius_integrable hK hc (B+d) k).const_mul (γ*t)) (ae_of_all _ fun e => ?_)) ?_
    · change kernelCost C B d K (γ*t) e ≤ γ*t*G e
      exact (mul_le_mul_of_nonneg_left (min_le_right _ _) hc.le).trans_eq (mul_left_comm _ _ _)
    · rw [integral_const_mul]
      change γ*t*g ≤ s*t
      have hh : γ*(g+1) = s := div_mul_cancel₀ _ (by positivity)
      nlinarith [mul_le_mul_of_nonneg_right (show γ*g ≤ s by linarith) ht.le]
  have hdom (e) : |F e| ≤ C * radius K e ^ B := by
    rw [abs_of_nonneg (hn e)]
    exact mul_le_mul_of_nonneg_left (min_le_left _ _) hc.le
  let o := A.oOut k
  let r := A.r z o
  have hr := A.r_le z o
  have hr₀ : (0:ℝ) < r := Nat.cast_pos.2 (A.r_pos z o)
  let S := {v : Fin r → Fin k → ℝ | (r:ℝ)*(s*t) ≤ ∑ i, (F (v i) - ∫ x, F x ∂stdPi k)}
  have hm : MeasurableSet S := measurableSet_le measurable_const
    (Finset.measurable_sum _ fun i _ => (hf.comp (measurable_pi_apply i)).sub_const _)
  have heq := (trial_window (stdPi k) hr).measure_preimage hm.nullMeasurableSet
  refine le_trans (measure_mono ?_) (heq.le.trans (h _ (A.r_pos z o) F hf hdom _ (mul_pos hs ht)))
  intro e hne
  change ¬ winAvg r (fun i => F (e i)) ≤ t/4 at hne
  rw [winAvg_eq hr,not_le,lt_inv_mul_iff₀ hr₀] at hne
  change (r:ℝ)*(s*t) ≤ ∑ i : Fin r, (F (e (Fin.castLE hr i)) - ∫ x, F x ∂stdPi k)
  rw [Finset.sum_sub_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
  unfold s at *
  linarith [mul_le_mul_of_nonneg_left he hr₀.le]

end TensorEngine.Programs.Measurable
