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

/-- Use the complete padded array; only the tolerance is changed by a box-dependent factor. -/
lemma JointRate.outer (A : Design mat tr σ φ θ) (hβ : 0 ≤ β) {K c s : ℝ}
    (hK : 0 < K) (hc : 0 < c) (hs : 0 < s) :
    JointRate A β (fun z t => ENNReal.ofReal (K*Real.exp (-(c*twoScale β (A.N z) (s*t))))) := by
  refine ⟨K,hK,c*min (s^2) (s^β),by positivity,Eventually.of_forall fun z t ht _ => ?_⟩
  have hw : (A.m z:ℝ) ≤ A.N z :=
    Nat.cast_le.2 ((A.m_le z (A.oIn 0)).trans (A.r_le z _))
  rw [mul_assoc]
  exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
    (neg_le_neg (mul_le_mul_of_nonneg_left (twoScale_shrink (Nat.cast_nonneg _) hw ht.le hs hβ)
      hc.le))) hK.le)

def kernelCost (C B d K τ : ℝ) (e : Fin k → ℝ) :=
  C * min (radius K e ^ B) (τ * radius K e ^ (B+d))

lemma kernelCost_nonneg {C K τ : ℝ} (hc : 0 < C) (hK : 1 ≤ K) (ht : 0 < τ)
    (B d : ℝ) (e : Fin k → ℝ) : 0 ≤ kernelCost C B d K τ e := by
  have := zero_lt_one.trans_le (radius_one hK e)
  unfold kernelCost
  positivity

/-- Only the mean sees the higher derivative degree. Fluctuations use the lower-degree cap. -/
lemma kernel_cost (A : Design mat tr σ φ θ) (k : ℕ) {B C K η : ℝ} (d : ℝ)
    (hβ : (TailScale.power β).Valid) (hB : B * β ≤ 2)
    (hK : 1 ≤ K) (hc : 0 < C) (hη : 0 < η) :
    ∃ γ > (0:ℝ), JointEvent A β k fun z t e =>
      ∑ i, kernelCost C B d K (γ*t) (e i) ≤ (A.N z:ℝ) * (η*t) := by
  obtain ⟨a,ha,hi⟩ := radius_moment hK hc hβ hB k
  obtain ⟨L,hL,b,hb,h⟩ := iid_two_scale hβ.1 hβ.2 ha (H := fun e => C * radius K e ^ B)
    (by
      unfold radius
      fun_prop) hi
  let G := fun e : Fin k → ℝ => C * radius K e ^ (B+d)
  let g := ∫ e, G e ∂stdPi k
  have hg (e) : 0 ≤ G e := mul_nonneg hc.le (Real.rpow_nonneg (zero_le_one.trans (radius_one hK _)) _)
  have hg₀ : 0 ≤ g := integral_nonneg hg
  let s := η/2
  have hs : 0 < s := half_pos hη
  let γ := s/(g+1)
  have hp : 0 < γ := by
    unfold γ
    positivity
  refine ⟨γ,hp,(JointRate.outer A hβ.1.le hL hb hs).mono ?_⟩
  refine Eventually.of_forall fun z t ht _ => ?_
  let F := fun e : Fin k → ℝ => kernelCost C B d K (γ*t) e
  have hf : Measurable F := by
    unfold F kernelCost radius
    fun_prop
  have hn := kernelCost_nonneg hc hK (mul_pos hp ht) B d (k := k)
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
  refine le_trans (measure_mono ?_) (h _ (A.N_pos z) F hf hdom _ (mul_pos hs ht))
  intro e hne
  change ¬ ∑ i, F (e i) ≤ (A.N z:ℝ)*(η*t) at hne
  change (A.N z:ℝ)*(s*t) ≤ ∑ i, (F (e i) - ∫ x, F x ∂stdPi k)
  rw [Finset.sum_sub_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
  unfold s at *
  linarith [mul_le_mul_of_nonneg_left he (Nat.cast_nonneg (α := ℝ) (A.N z))]

end TensorEngine.Programs.Measurable
