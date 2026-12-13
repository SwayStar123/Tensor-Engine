import TensorEngine.Proofs.VardimRate.BetaStar.ObservableDegrees
import TensorEngine.Proofs.VardimRate.BetaStar.RowLipschitz
import TensorEngine.Proofs.VardimRate.BetaStar.RowMask
import TensorEngine.Proofs.VardimRate.BetaStar.RowStructure

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Pointwise polynomial control and parameter Lipschitz control for a row observable. -/
structure ObservableControl (K : ℝ) (r : ℕ) (F : P.Params → (Fin P.T → ℝ) → ℝ) where
  growth : ℝ
  growth_nonneg : 0 ≤ growth
  lip : ℝ
  lip_nonneg : 0 ≤ lip
  measurable : ∀ θ, θ.Bounded K → Measurable (F θ)
  envelope : ∀ θ, θ.Bounded K → ∀ z, |F θ z| ≤ growth * (1+‖z‖^r)
  difference : ∀ θ ψ, θ.Bounded K → ψ.Bounded K → ∀ z,
    |F θ z - F ψ z| ≤ lip*θ.gap ψ*(1+‖z‖^r)

theorem rowWeight_enlarge (e : ℕ) (z : Fin P.T → ℝ) :
    1+‖z‖^e ≤ 2*(1+‖z‖)^e := by
  have h₁ : 1 ≤ (1+‖z‖)^e := one_le_pow₀ (by simp)
  have h₂ := pow_le_pow_left₀ (norm_nonneg z) (show ‖z‖ ≤ 1+‖z‖ by linarith) e
  linarith only [h₁,h₂]

/-- The integrable Gaussian envelopes can be enlarged without changing their degree. -/
theorem integrable_row_envelope (r : ℕ) :
    Integrable (fun z : Fin P.T → ℝ => 1+‖z‖^r) (Programs.stdPi P.T) := by
  apply Programs.integrable_stdPi_of_growth (C := 2) (r := r) (by fun_prop)
  intro z
  rw [abs_of_nonneg (by positivity)]
  exact P.rowWeight_enlarge r z

/-- Lipschitz continuity of the Gaussian mean uses the same parameter gap as the sample mean. -/
theorem observable_mean_lip {K : ℝ} {r : ℕ} {F : P.Params → (Fin P.T → ℝ) → ℝ}
    (H : P.ObservableControl K r F) (θ ψ : P.Params) (hθ : θ.Bounded K) (hψ : ψ.Bounded K) :
    |(∫ z, F θ z ∂Programs.stdPi P.T) - ∫ z, F ψ z ∂Programs.stdPi P.T| ≤
      (H.lip * ∫ z : Fin P.T → ℝ, (1+‖z‖^r) ∂Programs.stdPi P.T)*θ.gap ψ := by
  have hI (α : P.Params) (hα : α.Bounded K) : Integrable (F α) (Programs.stdPi P.T) :=
    ((P.integrable_row_envelope r).const_mul H.growth).mono'
      (H.measurable α hα).aestronglyMeasurable (Filter.Eventually.of_forall fun z => by
        rw [Real.norm_eq_abs]
        exact H.envelope α hα z)
  rw [← integral_sub (hI θ hθ) (hI ψ hψ), ← Real.norm_eq_abs]
  have h := norm_integral_le_of_norm_le ((P.integrable_row_envelope r).const_mul (H.lip*θ.gap ψ))
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs]
      exact H.difference θ ψ hθ hψ z)
  rw [integral_const_mul] at h
  exact h.trans_eq (by ring)

theorem rowWeight_compare (e r : ℕ) (her : e ≤ r) (z : Fin P.T → ℝ) :
    (1+‖z‖)^e ≤ (2:ℝ)^e*(1+‖z‖^r) := by
  rcases le_total ‖z‖ 1 with h | h
  · exact (pow_le_pow_left₀ (by positivity : 0 ≤ 1+‖z‖) (by linarith : 1+‖z‖ ≤ 2) e).trans
      (le_mul_of_one_le_right (by positivity) (le_add_of_nonneg_right (by positivity)))
  · refine (pow_le_pow_left₀ (by positivity : 0 ≤ 1+‖z‖)
      (by linarith : 1+‖z‖ ≤ 2*‖z‖) e).trans ?_
    rw [mul_pow]
    exact mul_le_mul_of_nonneg_left ((pow_le_pow_right₀ h her).trans
      (le_add_of_nonneg_left zero_le_one)) (by positivity)

/-- Masking a class row only decreases its envelope. -/
def ObservableControl.masked {K : ℝ} {r : ℕ} {F : P.Params → (Fin P.T → ℝ) → ℝ}
    (H : P.ObservableControl K r F) (c : C) : P.ObservableControl K r (fun θ z => F θ (P.mask c z)) where
  growth := H.growth
  growth_nonneg := H.growth_nonneg
  lip := H.lip
  lip_nonneg := H.lip_nonneg
  measurable θ hθ := (H.measurable θ hθ).comp (P.mask_measurable c)
  envelope θ hθ z := (H.envelope θ hθ _).trans (mul_le_mul_of_nonneg_left
    (add_le_add le_rfl (pow_le_pow_left₀ (norm_nonneg _) (P.norm_mask_le c z) _)) H.growth_nonneg)
  difference θ ψ hθ hψ z := (H.difference θ ψ hθ hψ _).trans (mul_le_mul_of_nonneg_left
    (add_le_add le_rfl (pow_le_pow_left₀ (norm_nonneg _) (P.norm_mask_le c z) _))
    (mul_nonneg H.lip_nonneg (le_trans (norm_nonneg _) (le_max_left _ _))))

/-- The envelope average controls the parameter gap of the centered empirical mean. -/
theorem observable_centered_lip {K : ℝ} {r : ℕ} {F : P.Params → (Fin P.T → ℝ) → ℝ}
    (H : P.ObservableControl K r F) {n : C → ℕ} (x : P.Sample n) (c : C)
    (θ ψ : P.Params) (hθ : θ.Bounded K) (hψ : ψ.Bounded K) :
    let W := fun z : Fin P.T → ℝ => 1 + ‖z‖ ^ r
    let I := ∫ z, W z ∂Programs.stdPi P.T
    P.rowAverage n x c W ≤ I + 1 →
      |(P.rowAverage n x c (F θ) - P.rowMean c (F θ)) -
        (P.rowAverage n x c (F ψ) - P.rowMean c (F ψ))| ≤
        (1 + H.lip * (2 * I + 1)) * θ.gap ψ := by
  intro W I hx
  have hgap : 0 ≤ θ.gap ψ := le_trans (norm_nonneg _) (le_max_left _ _)
  have hs : |P.rowAverage n x c (F θ) - P.rowAverage n x c (F ψ)| ≤ H.lip * θ.gap ψ * (I + 1) := by
    refine (abs_avg_sub_le fun i => H.difference θ ψ hθ hψ (P.gaussianRow n x c i)).trans ?_
    rw [← mul_sum, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left hx (mul_nonneg H.lip_nonneg hgap)
  have hm : |P.rowMean c (F θ) - P.rowMean c (F ψ)| ≤ H.lip * I * θ.gap ψ :=
    P.observable_mean_lip (H.masked P c) θ ψ hθ hψ
  rw [sub_sub_sub_comm]
  exact ((abs_sub _ _).trans (add_le_add hs hm)).trans (by nlinarith only [hgap])

/-- Two real polynomial envelopes multiply, and their parameter gaps are first order. -/
def ObservableControl.mul {K : ℝ} {r s : ℕ}
    {F G : P.Params → (Fin P.T → ℝ) → ℝ}
    (H : P.ObservableControl K r F) (J : P.ObservableControl K s G) :
    P.ObservableControl K (r+s) (fun θ z => F θ z*G θ z) := by
  let a := 4*H.growth*J.growth*(2:ℝ)^(r+s)
  let b := 4*(H.lip*J.growth+H.growth*J.lip)*(2:ℝ)^(r+s)
  have ha : 0 ≤ a := by positivity [H.growth_nonneg,J.growth_nonneg]
  have hb : 0 ≤ b := by positivity [H.growth_nonneg,J.growth_nonneg,H.lip_nonneg,J.lip_nonneg]
  refine ⟨a,ha,b,hb,fun θ hθ => (H.measurable θ hθ).mul (J.measurable θ hθ),?_,?_⟩
  · intro θ hθ z
    let W := 1+‖z‖
    have h₁ := (H.envelope θ hθ z).trans
      (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge r z) H.growth_nonneg)
    have h₂ := (J.envelope θ hθ z).trans
      (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge s z) J.growth_nonneg)
    rw [abs_mul]
    refine (mul_le_mul h₁ h₂ (abs_nonneg _) (by positivity [H.growth_nonneg])).trans ?_
    change H.growth*(2*W^r)*(J.growth*(2*W^s)) ≤ a*(1+‖z‖^(r+s))
    have he : H.growth*(2*W^r)*(J.growth*(2*W^s)) = (4*H.growth*J.growth)*W^(r+s) := by
      rw [pow_add]
      ring
    rw [he]
    exact (mul_le_mul_of_nonneg_left (P.rowWeight_compare (r+s) (r+s) le_rfl z)
      (by positivity [H.growth_nonneg,J.growth_nonneg])).trans_eq (by
        unfold a
        ring)
  · intro θ ψ hθ hψ z
    let Δ := θ.gap ψ
    let W := 1+‖z‖
    have hΔ : 0 ≤ Δ := le_trans (norm_nonneg _) (le_max_left _ _)
    have h₁ := (H.difference θ ψ hθ hψ z).trans
      (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge r z) (mul_nonneg H.lip_nonneg hΔ))
    have h₂ := (J.envelope θ hθ z).trans
      (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge s z) J.growth_nonneg)
    have h₃ := (H.envelope ψ hψ z).trans
      (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge r z) H.growth_nonneg)
    have h₄ := (J.difference θ ψ hθ hψ z).trans
      (mul_le_mul_of_nonneg_left (P.rowWeight_enlarge s z) (mul_nonneg J.lip_nonneg hΔ))
    rw [show F θ z*G θ z-F ψ z*G ψ z =
      (F θ z-F ψ z)*G θ z+F ψ z*(G θ z-G ψ z) by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul]
    refine (add_le_add (mul_le_mul h₁ h₂ (abs_nonneg _) (by positivity [H.lip_nonneg]))
      (mul_le_mul h₃ h₄ (abs_nonneg _) (by positivity [H.growth_nonneg]))).trans ?_
    have he : H.lip*Δ*(2*W^r)*(J.growth*(2*W^s)) +
        H.growth*(2*W^r)*(J.lip*Δ*(2*W^s)) =
          (4*(H.lip*J.growth+H.growth*J.lip)*Δ)*W^(r+s) := by
            rw [pow_add]
            ring
    change _ ≤ b*Δ*(1+‖z‖^(r+s))
    rw [he]
    exact (mul_le_mul_of_nonneg_left (P.rowWeight_compare (r+s) (r+s) le_rfl z)
      (by positivity [H.growth_nonneg,J.growth_nonneg,H.lip_nonneg,J.lip_nonneg])).trans_eq (by
        unfold b
        ring)

/-- Squared-input and Stein products use the balanced class Gram envelope. -/
theorem hObservable (p q : ℕ) (hp : P.Valid p q) (K : ℝ) (hK : 0 < K) (t : Fin P.T) :
    Nonempty (P.ObservableControl K ((p+1)^(P.depth/2)) (fun θ z => P.rowH θ z t)) := by
  obtain ⟨B,hB,hg⟩ := P.row_growth p q hp K hK
  obtain ⟨A,hA,hl⟩ := P.row_parameter_lip p q hp K hK
  let e := (p+1)^((P.rank t+1)/2)
  let r := (p+1)^(P.depth/2)
  refine ⟨⟨2*B*(2:ℝ)^e,by positivity,2*A*(2:ℝ)^e,by positivity,
    fun θ _ => (P.row_measurable p q hp θ t).2,?_,?_⟩⟩
  · intro θ hθ z
    by_cases ht : t.val ∈ P.steps
    · have hrt := P.rank_lt_depth p q hp ht
      have he : e ≤ r := Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
      calc
        _ ≤ B*(1+‖z‖^e) := (hg θ hθ z t ht).2
        _ ≤ B*(2*(1+‖z‖)^e) := mul_le_mul_of_nonneg_left (P.rowWeight_enlarge e z) hB.le
        _ ≤ B*(2*((2:ℝ)^e*(1+‖z‖^r))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (P.rowWeight_compare e r he z)
            (by positivity)) hB.le
        _ = (2*B*(2:ℝ)^e)*(1+‖z‖^r) := by ring
    · rw [P.rowH_padding p q hp θ z t ht,abs_zero]
      positivity
  · intro θ ψ hθ hψ z
    have hΔ : 0 ≤ θ.gap ψ := le_trans (norm_nonneg _) (le_max_left _ _)
    by_cases ht : t.val ∈ P.steps
    · have hrt := P.rank_lt_depth p q hp ht
      have he : e ≤ r := Nat.pow_le_pow_right (Nat.succ_pos p) (by omega)
      have h := mul_nonneg hA.le hΔ
      calc
        _ ≤ A*θ.gap ψ*(1+‖z‖^e) := (hl θ ψ hθ hψ z t ht).2
        _ ≤ A*θ.gap ψ*(2*(1+‖z‖)^e) := mul_le_mul_of_nonneg_left (P.rowWeight_enlarge e z) h
        _ ≤ A*θ.gap ψ*(2*((2:ℝ)^e*(1+‖z‖^r))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (P.rowWeight_compare e r he z)
            (by positivity)) h
        _ = (2*A*(2:ℝ)^e)*θ.gap ψ*(1+‖z‖^r) := by ring
    · rw [P.rowH_padding p q hp θ z t ht,P.rowH_padding p q hp ψ z t ht,sub_zero,abs_zero]
      positivity

/-- Fixed Gaussian coordinates have a degree-one observable control. -/
def coordObservable (K : ℝ) (s : Fin P.T) :
    P.ObservableControl K 1 (fun _ z => z s) where
  growth := 1
  growth_nonneg := zero_le_one
  lip := 0
  lip_nonneg := le_rfl
  measurable _ _ := measurable_pi_apply s
  envelope _ _ z := by
    have h : |z s| ≤ ‖z‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm z s
    simpa only [one_mul,pow_one] using h.trans (le_add_of_nonneg_left zero_le_one)
  difference _ _ _ _ _ := by simp

end TensorEngine.VardimReal.BetaStar.Program
