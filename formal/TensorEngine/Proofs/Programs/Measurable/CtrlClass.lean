/- Controlled tests form a test class when each matrix is used in one orientation (P76 §6.1–§6.3; gap G5a, Theorem B).

   With one orientation per matrix no input is retained in the opposite class, so the regressors are the retained
   same-class G-vars and ‖v(u)‖ ≤ V‖u‖ (`norm_regVec_le`). The limit law then has every moment E e^{a‖u‖^β}
   (`integrable_exp_limLaw`, by (6.10) along the recursion (6.6)), so Borel controlled tests are μ_k-integrable;
   F_* is controlled by (6.16); and a controlled f at k + 1 has the controlled envelopes H_f = A¹²e^{12D‖u‖^β}M₀(12E, β)
   and L_f = A e^{D‖u‖^β}(V‖u‖M₁ + M₀ + M₂)/s₀ of (6.11)–(6.14) (`ctrlClass`). -/
import TensorEngine.Proofs.Programs.Measurable.TestClass
import TensorEngine.Proofs.Programs.Measurable.Controlled
import TensorEngine.Proofs.Programs.Measurable.ControlledSmoothing

open Finset MeasureTheory ProbabilityTheory Filter Real
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- Each matrix is used in one orientation only. -/
def OneOrientation {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) : Prop := ∀ j k, mat j = mat k → tr j = tr k

/-- A Borel g with |g(x)| ≤ C e^{E|x|^β} (E ≥ 0, 0 < β < 2) is in L¹²(N(0, 1)). -/
lemma memLp_twelve_of_ctrl {g : ℝ → ℝ} (hg : Measurable g) {C E β : ℝ} (hE : 0 ≤ E) (hβ0 : 0 < β) (hβ2 : β < 2)
    (h : ∀ x, |g x| ≤ C * exp (E * |x| ^ β)) : MemLp g 12 (gaussianReal 0 1) := by
  have hc : Continuous fun x : ℝ => exp (E * |x| ^ β) :=
    continuous_exp.comp (continuous_const.mul (continuous_abs.rpow_const fun _ => Or.inr hβ0.le))
  have hm : MemLp (fun x : ℝ => exp (E * |x| ^ β)) 12 (gaussianReal 0 1) := by
    refine (integrable_norm_rpow_iff hc.aestronglyMeasurable (by norm_num) (by norm_num)).1 ?_
    refine (integrable_subquad 0 (by positivity : 0 ≤ 12 * E) hβ0 hβ2).congr (Eventually.of_forall fun x => ?_)
    have h12 : (12 : ℝ≥0∞).toReal = 12 := by norm_num
    show |x| ^ 0 * exp (12 * E * |x| ^ β) = ‖exp (E * |x| ^ β)‖ ^ (12 : ℝ≥0∞).toReal
    rw [pow_zero, one_mul, Real.norm_eq_abs, abs_of_pos (exp_pos _), h12, ← exp_mul]
    ring_nf
  exact (hm.const_mul C).of_le hg.aestronglyMeasurable (Eventually.of_forall fun x => by
    rw [Real.norm_eq_abs, Real.norm_eq_abs]
    exact (h x).trans (le_abs_self _))

lemma abs_eg_le {k : ℕ} (u : Fin k → ℝ) (j : ℕ) : |eg u j| ≤ ‖u‖ := by
  unfold eg
  split_ifs
  · exact norm_le_pi_norm u _
  · simp

/-- |f(u, y)| ≤ A e^{B(‖u‖ + |y|)^β} from |f(w)| ≤ A e^{B‖w‖^β}. -/
lemma abs_snoc_ctrl_le {k : ℕ} {f : (Fin (k + 1) → ℝ) → ℝ} {A B β : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hβ : 0 ≤ β)
    (h : ∀ w, |f w| ≤ A * exp (B * ‖w‖ ^ β)) (u : Fin k → ℝ) (y : ℝ) :
    |f (Fin.snoc (α := fun _ => ℝ) u y)| ≤ A * exp (B * (‖u‖ + |y|) ^ β) :=
  (h _).trans (by gcongr; exact norm_snoc_le u y)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (h1 : OneOrientation mat tr)
include h1

lemma cls_ne_oppClass (j k : ℕ) : cls mat tr j ≠ oppClass mat tr k := by
  intro h
  have hv := congrArg Fin.val h
  cases hj : tr j <;> cases hk : tr k <;> simp only [cls, oppClass, fClass, bClass, hj, hk] at hv <;> simp at hv <;>
    first | omega | exact absurd (h1 j k (Fin.ext hv)) (by simp [hj, hk])

/-- ‖v(u)‖ ≤ V‖u‖: no input is retained in the opposite class. -/
lemma norm_regVec_le {k : ℕ} (ν : Measure (Fin k → ℝ)) (u : Fin k → ℝ) :
    ‖regVec mat tr σ φ ν u‖ ≤ Fintype.card (RegIdx mat tr σ φ ν) * ‖u‖ := by
  have hi : ∀ i, |(regVec mat tr σ φ ν u) i| ≤ ‖u‖ := fun i => by
    cases i with
    | inl j => exact abs_eg_le u j
    | inr t =>
      have ht := t.2
      simp only [retained, mem_filter] at ht
      exact absurd ht.2.1 (cls_ne_oppClass h1 t k)
  refine (norm_le_sum_abs _).trans ((sum_le_sum fun i _ => hi i).trans_eq ?_)
  simp

variable (hφm : ∀ a, Measurable (φ a))
include hφm

/-- **Subquadratic-exponential moments of the limit law**: E_μ_k e^{a‖u‖^β} < ∞ for a ≥ 0 and 0 < β < 2. -/
theorem integrable_exp_limLaw (k : ℕ) : ∀ {a β : ℝ}, 0 ≤ a → 0 < β → β < 2 →
    Integrable (fun u => exp (a * ‖u‖ ^ β)) (limLaw mat tr σ φ k) := by
  induction k with
  | zero =>
    intro a β _ _ _
    have h : (fun u : Fin 0 → ℝ => exp (a * ‖u‖ ^ β)) = fun _ => exp (a * ‖(0 : Fin 0 → ℝ)‖ ^ β) :=
      funext fun u => by rw [Subsingleton.elim u 0]
    rw [h, limLaw]
    exact integrable_const _
  | succ k ih =>
    intro a β ha hβ0 hβ2
    set ν := limLaw mat tr σ φ k
    set a₀ := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ ν)
    set s := √(qStar mat tr σ φ ν)
    have hc : ∀ m, Continuous fun y : Fin m → ℝ => exp (a * ‖y‖ ^ β) := fun m =>
      continuous_exp.comp (continuous_const.mul (continuous_norm.rpow_const fun _ => Or.inr hβ0.le))
    have hD : 0 ≤ a * cBeta β * (1 + ‖a₀‖ * (Fintype.card (RegIdx mat tr σ φ ν) : ℝ)) ^ β :=
      mul_nonneg (mul_nonneg ha (cBeta_nonneg β)) (rpow_nonneg (by positivity) _)
    have hE : 0 ≤ a * cBeta β * s ^ β := mul_nonneg (mul_nonneg ha (cBeta_nonneg β)) (rpow_nonneg (by positivity) _)
    have hf : ∀ (u : Fin k → ℝ) (y : ℝ), |exp (a * ‖Fin.snoc (α := fun _ => ℝ) u y‖ ^ β)| ≤
        1 * exp (a * (‖u‖ + |y|) ^ β) := abs_snoc_ctrl_le zero_le_one ha hβ0.le fun w => by
      rw [abs_of_pos (exp_pos _), one_mul]
    rw [limLaw]
    refine (integrable_map_measure (hc _).aestronglyMeasurable (measurable_stepRow hφm ν).aemeasurable).2 ?_
    refine Integrable.mono' ((ih hD hβ0 hβ2).mul_prod (integrable_subquad 0 hE hβ0 hβ2))
      ((hc _).measurable.comp (measurable_stepRow hφm ν)).aestronglyMeasurable (Eventually.of_forall fun x => ?_)
    have hb := abs_ctrl_integrand_le (a := a₀) (s := s) hf ha hβ0.le (Nat.cast_nonneg _)
      (norm_regVec_le (σ := σ) (φ := φ) h1 ν) le_rfl (Real.sqrt_nonneg _) le_rfl x.1 x.2
    rw [← meanStar_eq_inner, one_mul] at hb
    rw [pow_zero, one_mul, Real.norm_eq_abs]
    exact hb

/-- **Controlled tests form a test class** for Borel controlled φ with one orientation per matrix. -/
theorem ctrlClass (hφ : ∀ a, Controlled (φ a)) : TestClass mat tr σ φ fun _ => Controlled where
  const_mem := controlled_const
  add_mem := Controlled.add
  mul_mem := Controlled.mul
  eg_mem j := controlled_norm.of_abs_le fun u => (abs_eg_le u j).trans (abs_norm u).ge
  inp_mem {k} a := by
    by_cases h : a ≤ k
    · have hr : ∀ u : Fin k → ℝ, ‖fun i => u (Fin.castLE h i)‖ ≤ ‖u‖ := fun u =>
        (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _
      exact ((controlled_const (σ a)).mul ((hφ a).comp _ hr)).of_abs_le fun u => by simp [inp, h]
    · exact (controlled_const (k := k) 0).of_abs_le fun u => by simp [inp, h]
  integrable {k f} hf hfc := by
    obtain ⟨β, h0, h2, hb⟩ := hfc.exists_bound
    obtain ⟨A, B, -, hB, h⟩ := hb β le_rfl
    exact ((integrable_exp_limLaw h1 hφm k hB h0 h2).const_mul A).mono' hf.aestronglyMeasurable
      (Eventually.of_forall fun u => by simpa [Real.norm_eq_abs] using h u)
  smoothStar_mem {k f} _ hfc := by
    obtain ⟨β, h0, h2, hb⟩ := hfc.exists_bound
    obtain ⟨A, Bf, hA, hBf, h⟩ := hb β le_rfl
    exact ⟨A * subquadM 0 (Bf * cBeta β * √(qStar mat tr σ φ (limLaw mat tr σ φ k)) ^ β) β, _, β, h0, h2,
      fun u => (abs_smoothK_ctrl_le (abs_snoc_ctrl_le hA hBf h0.le h) hBf h0 h2 (Nat.cast_nonneg _)
        (norm_regVec_le h1 _) le_rfl (Real.sqrt_nonneg _) le_rfl u).trans_eq (by ring)⟩
  envelope {k f} hf hfc B s₀ S hs₀ := by
    obtain ⟨β, h0, h2, hb⟩ := hfc.exists_bound
    obtain ⟨A, Bf, hA, hBf, h⟩ := hb β le_rfl
    have hf' := abs_snoc_ctrl_le hA hBf h0.le h
    have hfm : ∀ u : Fin k → ℝ, Measurable fun y => f (Fin.snoc (α := fun _ => ℝ) u y) := fun u =>
      hf.comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
    have hV : (0 : ℝ) ≤ Fintype.card (RegIdx mat tr σ φ (limLaw mat tr σ φ k)) := Nat.cast_nonneg _
    have hv := norm_regVec_le (σ := σ) (φ := φ) h1 (limLaw mat tr σ φ k)
    set V : ℝ := (Fintype.card (RegIdx mat tr σ φ (limLaw mat tr σ φ k)) : ℝ)
    set D := Bf * cBeta β * (1 + B * V) ^ β
    set E := Bf * cBeta β * S ^ β
    have hM : ∀ j c, 0 ≤ subquadM j c β := fun j c => integral_nonneg fun x => by positivity
    have hn : Measurable fun u : Fin k → ℝ => exp (D * ‖u‖ ^ β) :=
      (continuous_exp.comp (continuous_const.mul (continuous_norm.rpow_const fun _ => Or.inr h0.le))).measurable
    refine ⟨fun u => A ^ 12 * exp (12 * D * ‖u‖ ^ β) * subquadM 0 (12 * E) β,
      fun u => A / s₀ * exp (D * ‖u‖ ^ β) * (V * subquadM 1 E β * ‖u‖ + (subquadM 0 E β + subquadM 2 E β)),
      (measurable_const.mul ((continuous_exp.comp (continuous_const.mul (continuous_norm.rpow_const
        fun _ => Or.inr h0.le))).measurable)).mul measurable_const,
      ((controlled_const _).mul (controlled_exp _ h0 h2)).mul (controlled_const _),
      (measurable_const.mul hn).mul ((measurable_const.mul continuous_norm.measurable).add measurable_const),
      ((controlled_const _).mul (controlled_exp _ h0 h2)).mul
        (((controlled_const _).mul controlled_norm).add (controlled_const _)),
      fun u => mul_nonneg (mul_nonneg (div_nonneg hA hs₀.le) (exp_pos _).le)
        (add_nonneg (mul_nonneg (mul_nonneg hV (hM 1 E)) (norm_nonneg u)) (add_nonneg (hM 0 E) (hM 2 E))),
      fun u a s ha hs hsS => ⟨?_, ctrl_moment_le hf' hBf h0 h2 hV hv ha (hs₀.le.trans hs) hsS u,
        fun a' s' ha' hs' hs'S => ?_⟩⟩
    · have hE : 0 ≤ E := mul_nonneg (mul_nonneg hBf (cBeta_nonneg β)) (rpow_nonneg (by linarith) _)
      exact memLp_twelve_of_ctrl ((hfm u).comp (by fun_prop)) hE h0 h2
        (abs_ctrl_integrand_le hf' hBf h0.le hV hv ha (hs₀.le.trans hs) hsS u)
    · exact (abs_smoothK_ctrl_sub_le hf' hfm hBf h0 h2 hV hv ha ha' hs₀ hs hsS hs' hs'S u).trans_eq (by ring)

end TensorEngine.Programs.Measurable
