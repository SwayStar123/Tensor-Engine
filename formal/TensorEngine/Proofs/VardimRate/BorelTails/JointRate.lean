import TensorEngine.Proofs.VardimRate.BorelTails.ClipTail
import TensorEngine.Proofs.VardimRate.BorelTails.TrialAverage

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

lemma twoScale_nonneg {x t : ℝ} (hx : 0 ≤ x) (ht : 0 ≤ t) :
    0 ≤ twoScale β x t := le_min (by positivity) (by positivity)

lemma twoScale_shrink {x y t s : ℝ} (hx : 0 ≤ x) (hy : x ≤ y) (ht : 0 ≤ t)
    (hs : 0 < s) (hβ : 0 ≤ β) :
    min (s^2) (s^β) * twoScale β x t ≤ twoScale β y (s*t) := by
  have hn := twoScale_nonneg (β := β) hx ht
  have hy₀ := hx.trans hy
  refine le_min ?_ ?_
  · refine (mul_le_mul (min_le_left _ _) ((min_le_left _ _).trans
      (mul_le_mul_of_nonneg_right hy (sq_nonneg t))) hn (sq_nonneg s)).trans_eq ?_
    ring
  · have hl := Real.rpow_le_rpow (mul_nonneg hx ht) (mul_le_mul_of_nonneg_right hy ht) hβ
    refine (mul_le_mul (min_le_right _ _) ((min_le_right _ _).trans hl) hn (by positivity)).trans_eq ?_
    rw [← Real.mul_rpow hs.le (by positivity),mul_left_comm]

lemma fixed_cost_lower (hβ : β ≤ 1) {x t : ℝ} (hm : 1 ≤ x) (ht : 0 < t) :
    min (t^2) (t^β) * x^β ≤ twoScale β x t := by
  have hm₀ := zero_le_one.trans hm
  have hl := Real.rpow_le_rpow_of_exponent_le hm hβ
  rw [Real.rpow_one] at hl
  refine le_min ((mul_le_mul (min_le_left _ _) hl (by positivity) (sq_nonneg t)).trans_eq
      (mul_comm _ _)) ?_
  rw [Real.mul_rpow hm₀ ht.le,mul_comm]
  exact mul_le_mul_of_nonneg_left (min_le_right _ _) (by positivity)

/-- Joint exceptional probability, with constants and the profile neighborhood outside the tolerance. -/
def JointRate (A : Design mat tr σ φ θ) (β : ℝ) (bad : A.ι → ℝ → ℝ≥0∞) : Prop :=
  ∃ K > (0:ℝ), ∃ a > (0:ℝ), ∀ᶠ z in A.F, ∀ t : ℝ, 0 < t → t ≤ 1 →
    bad z t ≤ ENNReal.ofReal (K*Real.exp (-(a*twoScale β (A.m z) t)))

namespace JointRate

variable {f g : A.ι → ℝ → ℝ≥0∞}

lemma mono (hf : JointRate A β f) (h : ∀ᶠ z in A.F, ∀ t, 0 < t → t ≤ 1 → g z t ≤ f z t) :
    JointRate A β g := by
  obtain ⟨K,hK,a,ha,he⟩ := hf
  exact ⟨K,hK,a,ha,(h.and he).mono fun _ hz t ht hu => (hz.1 t ht hu).trans (hz.2 t ht hu)⟩

lemma zero : JointRate A β (fun _ _ => 0) :=
  ⟨1,one_pos,1,one_pos,Eventually.of_forall fun _ _ _ _ => zero_le⟩

lemma add (hf : JointRate A β f) (hg : JointRate A β g) :
    JointRate A β fun z t => f z t + g z t := by
  obtain ⟨K,hK,a,ha,he⟩ := hf
  obtain ⟨L,hL,b,hb,he'⟩ := hg
  refine ⟨K+L, by positivity, min a b, lt_min ha hb, ?_⟩
  filter_upwards [he,he'] with z hz hz' t ht hu
  have hp := twoScale_nonneg (β := β) (Nat.cast_nonneg (α := ℝ) (A.m z)) ht.le
  refine (add_le_add (hz t ht hu) (hz' t ht hu)).trans ?_
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_mul]
  exact ENNReal.ofReal_le_ofReal (add_le_add
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
      (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_left _ _) hp))) hK.le)
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
      (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_right _ _) hp))) hL.le))

lemma of_fixed {p : A.ι → ℝ≥0∞} (hβ : 0 ≤ β) (h : Cheap A (.power β) p) :
    JointRate A β fun z _ => p z := by
  obtain ⟨K,hK,a,ha,he⟩ := h
  refine ⟨K,hK,a,ha,he.mono fun z hz t ht hu => hz.trans ?_⟩
  have h := (min_le_right ((A.m z:ℝ)*t^2) (((A.m z:ℝ)*t)^β)).trans
    (Real.rpow_le_rpow (by positivity) (mul_le_of_le_one_right (by positivity) hu) hβ)
  exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
    (neg_le_neg (mul_le_mul_of_nonneg_left h ha.le))) hK.le)

lemma scale (hβ : 0 ≤ β) (hf : JointRate A β f) {s : ℝ} (hs : 0 < s) (hu : s ≤ 1) :
    JointRate A β fun z t => f z (s*t) := by
  obtain ⟨K,hK,a,ha,he⟩ := hf
  refine ⟨K,hK,a*min (s^2) (s^β),by positivity,he.mono fun z hz t ht h₁ => ?_⟩
  refine (hz _ (mul_pos hs ht) ((mul_le_of_le_one_left ht.le hu).trans h₁)).trans (ENNReal.ofReal_le_ofReal ?_)
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left
    (twoScale_shrink (Nat.cast_nonneg _) le_rfl ht.le hs hβ) ha.le))) hK.le

lemma fixed (hβ : β ≤ 1) (hf : JointRate A β f) {t : ℝ} (ht : 0 < t) (hu : t ≤ 1) :
    Cheap A (.power β) (fun z => f z t) := by
  obtain ⟨K,hK,a,ha,he⟩ := hf
  refine ⟨K,hK,a*min (t^2) (t^β),by positivity,he.mono fun z hz => ?_⟩
  refine (hz t ht hu).trans (ENNReal.ofReal_le_ofReal ?_)
  have hm : 1 ≤ (A.m z:ℝ) := by exact_mod_cast A.m_pos z
  have h := fixed_cost_lower hβ hm ht
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg
    (mul_le_mul_of_nonneg_left h ha.le))) hK.le

end JointRate

end TensorEngine.Programs.Measurable
