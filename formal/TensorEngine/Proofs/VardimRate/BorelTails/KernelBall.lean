import TensorEngine.Proofs.Programs.Measurable.ParamEvent
import TensorEngine.Proofs.VardimRate.BorelTails.BoundedSmoothing
import TensorEngine.Proofs.VardimRate.BorelTails.RowBall

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

open ProbabilityTheory
open scoped RealInnerProductSpace

variable {B L : ℝ} {d : ℕ → ℝ} {f : (Fin (k+1) → ℝ) → ℝ}
    {ν : Measure (Fin k → ℝ)}

def averagedStep (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (j : ℕ) → (Fin j → ℝ) → ℝ) (ν : Measure (Fin k → ℝ))
    (a : EuclideanSpace ℝ (RegIdx mat tr σ φ ν)) (s : ℝ) (f : (Fin (k+1) → ℝ) → ℝ) :=
  fun u => rowSmooth f u ⟪a,regVec mat tr σ φ ν u⟫ s

lemma measurable_averagedStep (hφ : ∀ j, Measurable (φ j))
    (a : EuclideanSpace ℝ (RegIdx mat tr σ φ ν)) (s : ℝ) (hf : Measurable f) :
    Measurable (averagedStep mat tr σ φ ν a s f) :=
  measurable_smoothK (f := fun u y => f (Fin.snoc (α := fun _ => ℝ) u y)) (hf.comp (measurable_snoc k))
    (measurable_regVec hφ) _ _

lemma Design.Adm.averaged (hf : A.Adm (A.oOut k) f)
    (a : EuclideanSpace ℝ (RegIdx mat tr σ φ ν)) (s : ℝ) :
    A.Adm (A.oOut k) (averagedStep mat tr σ φ ν a s f) := fun u v h => by
  simp only [averagedStep,rowSmooth,regVec_congr A ν h,hf.snoc_congr h]

lemma mean_ball {ι : Type} [Fintype ι] {a v : EuclideanSpace ℝ ι} {M V r : ℝ}
    (ha : ‖a‖ ≤ M) (hv : ‖v‖ ≤ V*r) : |⟪a,v⟫| ≤ M*V*r := by
  rw [mul_assoc]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_mul ha hv (norm_nonneg _) ((norm_nonneg _).trans ha))

/-- The averaged test stays in a fixed weighted ball, including when its parameters move with the profile. -/
lemma averaged_ball (hd : ∀ j, 1 ≤ d j) (hB : 0 ≤ B) (hL : 0 < L)
    {V W : ℝ} (hV : 1 ≤ V) (hW : 1 ≤ W)
    (hv : ∀ r ≥ (1:ℝ), ∀ u, (∀ j : Fin k, |u j| ≤ r ^ d j) → ‖regVec mat tr σ φ ν u‖ ≤ V*r^d k) :
    ∃ C > (0:ℝ), ∀ (a : EuclideanSpace ℝ (RegIdx mat tr σ φ ν)) (s : ℝ),
      ‖a‖ ≤ W → |s| ≤ W → ∀ f, RowBound d B L f → RowBound d B C (averagedStep mat tr σ φ ν a s f) := by
  obtain ⟨n,hn⟩ := exists_nat_ge B
  let G := fun z : ℝ => (1+|z|)^n
  let γ := gaussianReal 0 1
  have hi : Integrable G γ := by
    have h : MemLp (fun x : ℝ => 1+|x|) ((n:ℕ) : ℝ≥0∞) γ :=
      (memLp_const (1:ℝ)).add (memLp_id_gaussianReal' _ (by finiteness)).abs
    have he (x : ℝ) : ‖1+|x|‖ = 1+|x| := by rw [Real.norm_eq_abs,abs_of_nonneg (by positivity)]
    simpa only [G,he] using h.integrable_norm_pow'
  let I := ∫ z, G z ∂γ
  have hi₀ : 0 ≤ I := integral_nonneg fun z => by
    unfold G
    positivity
  let K := L*(2*(W*V))^B
  have hK : 0 < K := by
    unfold K
    positivity
  refine ⟨K*I+1,by positivity,fun a s ha hs f hf r hr u hu => ?_⟩
  have hb := hf.trial hd hr (one_le_mul_of_one_le_of_one_le hW hV) hu
    (mean_ball ha (hv r hr u hu)) (hs.trans (le_mul_of_one_le_right (zero_le_one.trans hW) hV))
  have hr₀ := zero_lt_one.trans_le hr
  have he (z : ℝ) : (r+|z|)^B ≤ r^B * G z := by
    have hh : r+|z| ≤ r*(1+|z|) := by nlinarith [abs_nonneg z]
    refine (Real.rpow_le_rpow (by positivity) hh hB).trans ?_
    rw [Real.mul_rpow hr₀.le (by positivity)]
    exact mul_le_mul_of_nonneg_left (by
      simpa only [G,Real.rpow_natCast] using Real.rpow_le_rpow_of_exponent_le
        (le_add_of_nonneg_right (a := 1) (abs_nonneg z)) hn) (by positivity)
  unfold averagedStep rowSmooth
  rw [← Real.norm_eq_abs]
  refine (norm_integral_le_of_norm_le (hi.const_mul (K*r^B)) (ae_of_all _ fun z => ?_)).trans ?_
  rotate_left
  · rw [integral_const_mul]
    change K*r^B*I ≤ _
    nlinarith [Real.rpow_nonneg hr₀.le B]
  · rw [Real.norm_eq_abs,mul_assoc]
    exact (hb z).trans (mul_le_mul_of_nonneg_left (he z) hK.le)

end TensorEngine.Programs.Measurable
