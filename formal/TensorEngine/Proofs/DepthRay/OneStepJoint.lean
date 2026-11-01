/- The α = 1 one-step limit in probability along joint rays (n, L) → ∞.

   Probability space at stage N: (u, v) rows iid N(0, I₂) (`rowLaw n`, the Gaussian embedding and readout at init) times
   the L blocks iid N(0, 1) (`matsLaw L n`), product measure. Along any ray with n, L → ∞ and L q^n → 0,
   q = (1 + 2/a)² e^(−t²/2) (all blocks then have ‖W_k/√n‖ ≤ t/(1 − 2a) with probability → 1), the trained output
   after one SGD step at c = c₀/L, η_W = η₀L converges in probability to f*¹ = (1 − ω)(β*(1) − η_v ℓ'(0)), β* the solution of
   β*' = −c₀²η₀ ℓ'(0) κ(β*), β*(0) = −η_u ℓ'(0) (`f1_limit`). Pieces: the limit field κ is Lipschitz and bounded
   (`kapLim_lip`, `abs_kapLim_le`); the Euler scheme against the limit ODE, Gronwall along the deterministic limit path
   β*(l/L) so that only the fixed-β LLN `kap_L1` at those points is needed (`euler_path`, `zbeta_limit_pw`); the output
   (`out_limit_pw`); `d1_euler` on the event, whose probability is bounded by `opNorm_bad_le_net` (`event_compl_le`). -/
import TensorEngine.Proofs.DepthRay.OneStepODE
import TensorEngine.Proofs.DepthRay.AvgEvent

open MeasureTheory ProbabilityTheory Finset Set Filter Topology

noncomputable section

namespace TensorEngine.DepthRay

open Programs (stdG Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_le nrm_act_sub_le)
open Rules.TrainedDeep (crossN)
open Rates (lip_nonneg)

section LimitField

/-! ### The limit field κ is bounded and Lipschitz -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ : ℝ}

lemma integrable_two_sq : Integrable (fun g : Fin 2 → ℝ => 2 * g 0 ^ 2 + g 1 ^ 2) (stdG (Fin 2)) :=
  ((Programs.memLp_coord 0).integrable_sq.const_mul 2).add (Programs.memLp_coord 1).integrable_sq

lemma integral_two_sq : ∫ g : Fin 2 → ℝ, 2 * g 0 ^ 2 + g 1 ^ 2 ∂stdG (Fin 2) = 3 := by
  rw [integral_add ((Programs.memLp_coord 0).integrable_sq.const_mul 2) (Programs.memLp_coord 1).integrable_sq,
    integral_const_mul, integral_coord_sq, integral_coord_sq]
  norm_num

lemma abs_mul_add_le (a b : ℝ) : |a| * (|a| + |b|) ≤ 2 * a ^ 2 + b ^ 2 := by
  nlinarith [sq_abs a, sq_abs b, sq_nonneg (|a| - |b|)]

lemma kint_meas (hb : Bounds act dact dl A Bd Bl) (ω β : ℝ) :
    Measurable fun g : Fin 2 → ℝ => act (γ / Real.sqrt (1 + ε) * g 0)
      * act (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1)) :=
  ((measurable_act hb).comp (measurable_const.mul (measurable_pi_apply 0))).mul
    ((measurable_act hb).comp (measurable_const.mul ((measurable_const.mul (measurable_pi_apply 0)).add
      (measurable_const.mul (measurable_pi_apply 1)))))

lemma kint_integrable (hb : Bounds act dact dl A Bd Bl) (hε : 0 < ε) (ω β : ℝ) :
    Integrable (fun g : Fin 2 → ℝ => act (γ / Real.sqrt (1 + ε) * g 0)
      * act (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1))) (stdG (Fin 2)) := by
  refine (integrable_two_sq.const_mul ((A * |γ|) ^ 2 / Real.sqrt (1 + ε))).mono' (kint_meas hb ω β).aestronglyMeasurable
    (ae_of_all _ fun g => ?_)
  rw [Real.norm_eq_abs]
  exact (abs_kint_le hb hε ω β g).trans (mul_le_mul_of_nonneg_left (abs_mul_add_le _ _) (by positivity))

/-- |κ(β)| ≤ 3(A|γ|)²/√(1 + ε). -/
lemma abs_kapLim_le (hb : Bounds act dact dl A Bd Bl) (hε : 0 < ε) (ω β : ℝ) :
    |kapLim act ε γ ω β| ≤ 3 * (A * |γ|) ^ 2 / Real.sqrt (1 + ε) := by
  refine (abs_integral_le_integral_abs).trans ?_
  calc _ ≤ ∫ g : Fin 2 → ℝ, (A * |γ|) ^ 2 / Real.sqrt (1 + ε) * (2 * g 0 ^ 2 + g 1 ^ 2) ∂stdG (Fin 2) :=
        integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _) (integrable_two_sq.const_mul _)
          (ae_of_all _ fun g => (abs_kint_le hb hε ω β g).trans
            (mul_le_mul_of_nonneg_left (abs_mul_add_le _ _) (by positivity)))
    _ = _ := by rw [integral_const_mul, integral_two_sq]; ring

/-- The normalised limit coordinate q_β = ((1 − ω)g₁ + βg₂)/√((1 − ω)² + β² + ε) is (|g₁| + 2|g₂|)/√ε-Lipschitz in β. -/
lemma q_lip (hε : 0 < ε) (ω β β' a b : ℝ) :
    |((1 - ω) * a + β * b) / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε)
        - ((1 - ω) * a + β' * b) / Real.sqrt ((1 - ω) ^ 2 + β' ^ 2 + ε)|
      ≤ (|a| + 2 * |b|) / Real.sqrt ε * |β - β'| := by
  set s := Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε)
  set s' := Real.sqrt ((1 - ω) ^ 2 + β' ^ 2 + ε)
  have he := Real.sqrt_pos.2 hε
  have hs : Real.sqrt ε ≤ s := Real.sqrt_le_sqrt (by nlinarith [sq_nonneg (1 - ω), sq_nonneg β])
  have hs' : Real.sqrt ε ≤ s' := Real.sqrt_le_sqrt (by nlinarith [sq_nonneg (1 - ω), sq_nonneg β'])
  have hs0 : 0 < s := he.trans_le hs
  have hs0' : 0 < s' := he.trans_le hs'
  have hss : s ^ 2 = (1 - ω) ^ 2 + β ^ 2 + ε := Real.sq_sqrt (by positivity)
  have hss' : s' ^ 2 = (1 - ω) ^ 2 + β' ^ 2 + ε := Real.sq_sqrt (by positivity)
  have h1 : |1 - ω| ≤ s' := Real.abs_le_sqrt (by nlinarith [sq_nonneg β'])
  have h2 : |β'| ≤ s' := Real.abs_le_sqrt (by nlinarith [sq_nonneg (1 - ω)])
  have hb2 : |β| ≤ s := Real.abs_le_sqrt (by nlinarith [sq_nonneg (1 - ω)])
  have hds : |s' - s| ≤ |β - β'| := by
    have e : (s' - s) * (s' + s) = (β' - β) * (β' + β) := by nlinarith
    have hp : 0 < s' + s := by linarith
    have hb : |β' + β| ≤ s' + s := (abs_add_le _ _).trans (by linarith)
    have : |s' - s| * (s' + s) = |β' - β| * |β' + β| := by
      rw [← abs_of_pos hp, ← abs_mul, ← abs_mul, e]
    rw [abs_sub_comm β β']
    nlinarith [abs_nonneg (s' - s), abs_nonneg (β' - β)]
  have hw' : |(1 - ω) * a + β' * b| ≤ s' * (|a| + |b|) := by
    have := abs_add_le ((1 - ω) * a) (β' * b)
    rw [abs_mul, abs_mul] at this
    nlinarith [abs_nonneg a, abs_nonneg b]
  have e : ((1 - ω) * a + β * b) / s - ((1 - ω) * a + β' * b) / s'
      = (β - β') * b / s + ((1 - ω) * a + β' * b) / s' * ((s' - s) / s) := by
    field_simp
    ring
  rw [e]
  refine (abs_add_le _ _).trans ?_
  rw [abs_div, abs_mul, abs_of_pos hs0, abs_mul, abs_div, abs_of_pos hs0', abs_div, abs_of_pos hs0]
  have t1 : |β - β'| * |b| / s ≤ |β - β'| * |b| / Real.sqrt ε := by gcongr
  have t2 : |(1 - ω) * a + β' * b| / s' * (|s' - s| / s) ≤ (|a| + |b|) * (|β - β'| / Real.sqrt ε) := by
    have q1 : |(1 - ω) * a + β' * b| / s' ≤ |a| + |b| := by rw [div_le_iff₀ hs0']; linarith
    have q2 : |s' - s| / s ≤ |β - β'| / Real.sqrt ε :=
      div_le_div₀ (abs_nonneg _) hds he hs
    exact mul_le_mul q1 q2 (by positivity) (by positivity)
  calc _ ≤ |β - β'| * |b| / Real.sqrt ε + (|a| + |b|) * (|β - β'| / Real.sqrt ε) := add_le_add t1 t2
    _ = _ := by ring

/-- κ is Lipschitz: |κ(β) − κ(β')| ≤ 3(A|γ|)²/(√(1 + ε)√ε) |β − β'|. -/
lemma kapLim_lip (hb : Bounds act dact dl A Bd Bl) (hε : 0 < ε) (ω β β' : ℝ) :
    |kapLim act ε γ ω β - kapLim act ε γ ω β'|
      ≤ 3 * (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε) * |β - β'| := by
  have hA := hb.hA
  have hsu : 0 < Real.sqrt (1 + ε) := Real.sqrt_pos.2 (by linarith)
  have he := Real.sqrt_pos.2 hε
  simp only [kapLim]
  rw [← integral_sub (kint_integrable hb hε ω β) (kint_integrable hb hε ω β')]
  refine (abs_integral_le_integral_abs).trans ?_
  have hpw : ∀ g : Fin 2 → ℝ, |act (γ / Real.sqrt (1 + ε) * g 0)
      * act (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1))
      - act (γ / Real.sqrt (1 + ε) * g 0)
      * act (γ / Real.sqrt ((1 - ω) ^ 2 + β' ^ 2 + ε) * ((1 - ω) * g 0 + β' * g 1))|
      ≤ (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε) * |β - β'| * (2 * g 0 ^ 2 + g 1 ^ 2) := fun g => by
    rw [← mul_sub, abs_mul]
    have t1 := abs_act_le hb (γ / Real.sqrt (1 + ε) * g 0)
    rw [abs_mul, abs_div, abs_of_pos hsu] at t1
    have t2 := hb.lipA (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1))
      (γ / Real.sqrt ((1 - ω) ^ 2 + β' ^ 2 + ε) * ((1 - ω) * g 0 + β' * g 1))
    have e : γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1)
        - γ / Real.sqrt ((1 - ω) ^ 2 + β' ^ 2 + ε) * ((1 - ω) * g 0 + β' * g 1)
        = γ * (((1 - ω) * g 0 + β * g 1) / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε)
          - ((1 - ω) * g 0 + β' * g 1) / Real.sqrt ((1 - ω) ^ 2 + β' ^ 2 + ε)) := by ring
    rw [e, abs_mul] at t2
    have t3 := q_lip hε ω β β' (g 0) (g 1)
    have t4 : |act (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1))
        - act (γ / Real.sqrt ((1 - ω) ^ 2 + β' ^ 2 + ε) * ((1 - ω) * g 0 + β' * g 1))|
        ≤ A * (|γ| * ((|g 0| + 2 * |g 1|) / Real.sqrt ε * |β - β'|)) :=
      t2.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left t3 (abs_nonneg _)) hA)
    have t5 : |g 0| * (|g 0| + 2 * |g 1|) ≤ 2 * g 0 ^ 2 + g 1 ^ 2 := by
      nlinarith [sq_abs (g 0), sq_abs (g 1), sq_nonneg (|g 0| - |g 1|)]
    calc _ ≤ A * (|γ| / Real.sqrt (1 + ε) * |g 0|) * (A * (|γ| * ((|g 0| + 2 * |g 1|) / Real.sqrt ε * |β - β'|))) :=
          mul_le_mul t1 t4 (abs_nonneg _) (by positivity)
      _ = (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε) * |β - β'| * (|g 0| * (|g 0| + 2 * |g 1|)) := by
          field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left t5 (by positivity)
  calc _ ≤ ∫ g : Fin 2 → ℝ, (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε) * |β - β'| * (2 * g 0 ^ 2 + g 1 ^ 2)
        ∂stdG (Fin 2) :=
        integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _) (integrable_two_sq.const_mul _)
          (ae_of_all _ hpw)
    _ = _ := by rw [integral_const_mul, integral_two_sq]; ring

end LimitField

section RowMeas

/-! ### Measurability and integrability of row statistics -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ : ℝ} {n : ℕ}

lemma kap_meas (hb : Bounds act dact dl A Bd Bl) (ω : ℝ) {α : Type*} [MeasurableSpace α]
    {u v : α → Fin n → ℝ} {β : α → ℝ} (hu : ∀ i, Measurable fun a => u a i) (hv : ∀ i, Measurable fun a => v a i)
    (hβ : Measurable β) : Measurable fun a => kap act ε γ ω (u a) (v a) (β a) := by
  have hw : ∀ i, Measurable fun a => (1 - ω) * u a i + β a * v a i := fun i =>
    (measurable_const.mul (hu i)).add (hβ.mul (hv i))
  simp only [kap, crossN]
  exact (Finset.measurable_sum _ fun j _ => ((measurable_act hb).comp (measurable_nz hu j)).mul
    ((measurable_act hb).comp (measurable_nz hw j))).div_const _

lemma kap_dev_integrable (hb : Bounds act dact dl A Bd Bl) (hε : 0 < ε) (ω β : ℝ) :
    Integrable (fun X : Fin n → Fin 2 → ℝ => |kap act ε γ ω (fun i => X i 0) (fun i => X i 1) β
      - kapLim act ε γ ω β|) (rowLaw n) := by
  refine Integrable.of_bound (C := (A * |γ|) ^ 2 + |kapLim act ε γ ω β|) ?_ (ae_of_all _ fun X => ?_)
  · exact ((kap_meas hb ω (fun i => (measurable_pi_apply (0 : Fin 2)).comp (measurable_pi_apply i))
      (fun i => (measurable_pi_apply (1 : Fin 2)).comp (measurable_pi_apply i)) measurable_const).sub
      measurable_const).abs.aestronglyMeasurable
  · rw [Real.norm_eq_abs, abs_abs]
    exact (abs_sub _ _).trans (add_le_add (abs_kap_le hε hb _ _ _) le_rfl)

end RowMeas

section EulerLimit

/-! ### The zero-branch coefficient against the limit ODE -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl Bl2 ε γ ω : ℝ} {n : ℕ}

/-- The limit field β ↦ −c₀²η₀ ℓ'(0) κ(β) is Lipschitz and bounded. -/
lemma limit_field (hb : Bounds act dact dl A Bd Bl) (hε : 0 < ε) (c0 η0 : ℝ) :
    (∀ x y, |-(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω x - -(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω y|
        ≤ c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε)) * |x - y|) ∧
      ∀ x, |-(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω x|
        ≤ c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / Real.sqrt (1 + ε)) := by
  have ha : |-(c0 ^ 2 * η0 * dl 0)| ≤ c0 ^ 2 * |η0| * Bl := by
    rw [abs_neg, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg c0)]
    exact mul_le_mul_of_nonneg_left (hb.bddl 0) (by positivity)
  refine ⟨fun x y => ?_, fun x => ?_⟩
  · rw [← mul_sub, abs_mul]
    calc _ ≤ c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε) * |x - y|) :=
          mul_le_mul ha (kapLim_lip hb hε ω x y) (abs_nonneg _) (by have := hb.hBl; positivity)
      _ = _ := by ring
  · rw [abs_mul]
    exact mul_le_mul ha (abs_kapLim_le hb hε ω x) (abs_nonneg _) (by have := hb.hBl; positivity)

lemma abs_zbeta_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) {L : ℕ} (hL : 0 < L) (c0 ηu η0 : ℝ)
    (u v : Fin n → ℝ) : ∀ l ≤ L, |zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l|
      ≤ |ηu| * Bl + l / L * (c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2) := by
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  intro l
  induction l with
  | zero =>
    intro _
    simp only [zbeta, abs_neg, abs_mul, CharP.cast_eq_zero, zero_div, zero_mul, add_zero]
    exact mul_le_mul_of_nonneg_left (hb.bddl _) (abs_nonneg _)
  | succ l ih =>
    intro hl
    have h := ih (by omega)
    rw [zbeta_succ_euler hL]
    have hk : |-(c0 ^ 2 * η0 * dl (crossN v u)) * kap act ε γ ω u v (zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l)
        / L| ≤ c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2 / L := by
      rw [abs_div, abs_of_pos hLr, abs_mul, abs_neg, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg c0)]
      exact div_le_div_of_nonneg_right (mul_le_mul (mul_le_mul_of_nonneg_left (hb.bddl _) (by positivity))
        (abs_kap_le hε hb u v _) (abs_nonneg _) (by have := hb.hBl; positivity)) hLr.le
    have e : ((l + 1 : ℕ) : ℝ) / L * (c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2)
        = l / L * (c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2) + c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2 / L := by
      push_cast
      ring
    rw [e]
    linarith [abs_add_le (zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l)
      (-(c0 ^ 2 * η0 * dl (crossN v u)) * kap act ε γ ω u v (zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l) / L)]

/-- **The zero-branch coefficient against the limit ODE**, pathwise on ‖v‖ ≤ V: with β* the solution of
    β*' = −c₀²η₀ ℓ'(0) κ(β*), β*(0) = −η_u ℓ'(0),
    |β_L − β*(1)| ≤ e^(K_G) (|η_u| B_ℓ2 |⟨v, u⟩_n| + c₀²|η₀| (B_ℓ2 (A|γ|)² |⟨v, u⟩_n|
      + B_ℓ avg_l |κ_n(β*(l/L)) − κ(β*(l/L))|) + K M/L): the width enters only through κ_n at the deterministic points
    β*(l/L) (Gronwall along β*, `euler_path`) and ⟨v, u⟩_n. -/
theorem zbeta_limit_pw (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|)
    {L : ℕ} (hL : 0 < L) (c0 ηu η0 : ℝ) {βs : ℝ → ℝ} (hβs0 : βs 0 = -(ηu * dl 0))
    (hβs : ∀ t ∈ Icc (0 : ℝ) 1,
      HasDerivWithinAt βs (-(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω (βs t)) (Icc 0 1) t)
    {V : ℝ} (X : Fin n → Fin 2 → ℝ) (hv : nrm (fun i => X i 1) ≤ V) :
    |zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω (fun i => X i 0) (fun i => X i 1) L - βs 1|
      ≤ Real.exp (c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * V))
        * (|ηu| * Bl2 * |crossN (fun i => X i 1) (fun i => X i 0)|
          + c0 ^ 2 * |η0| * (Bl2 * (A * |γ|) ^ 2 * |crossN (fun i => X i 1) (fun i => X i 0)|
            + Bl * ((∑ l ∈ range L, |kap act ε γ ω (fun i => X i 0) (fun i => X i 1) (βs (l / L))
              - kapLim act ε γ ω (βs (l / L))|) / L))
          + c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε))
            * (c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / Real.sqrt (1 + ε))) / L) := by
  have hA := hb.hA
  have hBl := hb.hBl
  have hBl2 := lip_nonneg hl2
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hV : 0 ≤ V := (nrm_nonneg _).trans hv
  set u : Fin n → ℝ := fun i => X i 0
  set v : Fin n → ℝ := fun i => X i 1
  set c := crossN v u
  obtain ⟨hF, hM⟩ := limit_field (γ := γ) (ω := ω) hb hε c0 η0
  have ha : |-(c0 ^ 2 * η0 * dl c)| ≤ c0 ^ 2 * |η0| * Bl := by
    rw [abs_neg, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg c0)]
    exact mul_le_mul_of_nonneg_left (hb.bddl _) (by positivity)
  have hG : ∀ x y, |-(c0 ^ 2 * η0 * dl c) * kap act ε γ ω u v x - -(c0 ^ 2 * η0 * dl c) * kap act ε γ ω u v y|
      ≤ c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * V) * |x - y| := fun x y => by
    rw [← mul_sub, abs_mul]
    have h1 := (kap_lip (ω := ω) (γ := γ) hε hb u v x y).trans (by gcongr :
      A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * nrm v * |x - y| ≤ A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * V * |x - y|)
    calc _ ≤ c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * V * |x - y|) :=
          mul_le_mul ha h1 (abs_nonneg _) (by positivity)
      _ = _ := by ring
  set d : ℕ → ℝ := fun l => c0 ^ 2 * |η0| * (Bl2 * (A * |γ|) ^ 2 * |c|
    + Bl * |kap act ε γ ω u v (βs (l / L)) - kapLim act ε γ ω (βs (l / L))|)
  have hd : ∀ l < L, |-(c0 ^ 2 * η0 * dl c) * kap act ε γ ω u v (βs (l / L))
      - -(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω (βs (l / L))| ≤ d l := fun l _ => by
    set b := βs (l / L)
    have e : -(c0 ^ 2 * η0 * dl c) * kap act ε γ ω u v b - -(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω b
        = -(c0 ^ 2 * η0) * ((dl c - dl 0) * kap act ε γ ω u v b
          + dl 0 * (kap act ε γ ω u v b - kapLim act ε γ ω b)) := by
      ring
    rw [e, abs_mul, abs_neg, abs_mul, abs_of_nonneg (sq_nonneg c0)]
    refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans ?_) (by positivity)
    rw [abs_mul, abs_mul]
    have t1 : |dl c - dl 0| ≤ Bl2 * |c| := by simpa using hl2 c 0
    have t2 := abs_kap_le (ω := ω) (γ := γ) hε hb u v b
    calc _ ≤ Bl2 * |c| * (A * |γ|) ^ 2 + Bl * |kap act ε γ ω u v b - kapLim act ε γ ω b| :=
          add_le_add (mul_le_mul t1 t2 (abs_nonneg _) (by positivity))
            (mul_le_mul_of_nonneg_right (hb.bddl 0) (abs_nonneg _))
      _ = _ := by ring
  have h := euler_path hL hG (by positivity) hF (by have := Real.sqrt_pos.2 hε; positivity) hM hβs
    (b := zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v) (fun l => zbeta_succ_euler hL c0 ηu η0 u v l)
    (fun l => by simp only [d]; positivity) hd L le_rfl
  rw [div_self hLr.ne', hβs0] at h
  refine h.trans (mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le)
  have h0 : |zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v 0 - -(ηu * dl 0)| ≤ |ηu| * Bl2 * |c| := by
    have e : zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v 0 - -(ηu * dl 0) = -(ηu * (dl c - dl 0)) := by
      simp only [zbeta, c]
      ring
    rw [e, abs_neg, abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left (by simpa using hl2 c 0) (abs_nonneg _)
  have hsum : (∑ k ∈ range L, d k) / L = c0 ^ 2 * |η0| * (Bl2 * (A * |γ|) ^ 2 * |c|
      + Bl * ((∑ l ∈ range L, |kap act ε γ ω u v (βs (l / L)) - kapLim act ε γ ω (βs (l / L))|) / L)) := by
    simp only [d, ← mul_sum, sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
    field_simp
  rw [hsum]
  linarith

end EulerLimit

section Output

/-! ### The zero-branch output against its limit -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl Bl2 : ℝ} {n : ℕ}

lemma abs_four_le (a b c d : ℝ) : |a + b - c - d| ≤ |a| + |b| + |c| + |d| := by
  have h1 := abs_sub (a + b - c) d
  have h2 := abs_sub (a + b) c
  have h3 := abs_add_le a b
  linarith

/-- The zero-branch output f̃¹ = ⟨(1 − ω)v − η_v ℓ'(⟨v, u⟩_n) u, (1 − ω)u + βv⟩_n against
    f*¹ = (1 − ω)(β* − η_v ℓ'(0)), pathwise, through ⟨v, u⟩_n, ms u − 1, ms v − 1 and β − β*. -/
lemma out_limit_pw (hb : Bounds act dact dl A Bd Bl) (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|)
    (ω ηv : ℝ) (u v : Fin n → ℝ) {β βs B : ℝ} (hβ : |β| ≤ B) :
    |crossN (fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i)) (fun i => (1 - ω) * u i + β * v i)
        - (1 - ω) * (βs - ηv * dl 0)|
      ≤ (1 - ω) ^ 2 * |crossN v u| + |1 - ω| * (B * |Programs.Stab.ms v - 1| + |β - βs|)
        + |ηv| * |1 - ω| * (Bl * |Programs.Stab.ms u - 1| + Bl2 * |crossN v u|) + |ηv| * Bl * B * |crossN v u| := by
  have hBl := hb.hBl
  have hB : 0 ≤ B := (abs_nonneg _).trans hβ
  set c := crossN v u
  set d := dl c
  have hcu : crossN u v = c := by simp only [c, crossN, mul_comm]
  have e1 : crossN (fun i => (1 - ω) * v i - ηv * (d * u i)) (fun i => (1 - ω) * u i + β * v i)
      = (1 - ω) ^ 2 * c + (1 - ω) * β * Programs.Stab.ms v - ηv * d * (1 - ω) * Programs.Stab.ms u
        - ηv * d * β * crossN u v := by
    simp only [c, crossN, Programs.Stab.ms, mul_div_assoc', ← add_div, ← sub_div]
    congr 1
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e1, hcu]
  have e2 : (1 - ω) ^ 2 * c + (1 - ω) * β * Programs.Stab.ms v - ηv * d * (1 - ω) * Programs.Stab.ms u
      - ηv * d * β * c - (1 - ω) * (βs - ηv * dl 0)
      = (1 - ω) ^ 2 * c + (1 - ω) * (β * (Programs.Stab.ms v - 1) + (β - βs))
        - ηv * (1 - ω) * (d * (Programs.Stab.ms u - 1) + (d - dl 0)) - ηv * d * β * c := by ring
  rw [e2]
  refine (abs_four_le _ _ _ _).trans ?_
  have hd : |d| ≤ Bl := hb.bddl _
  have hd0 : |d - dl 0| ≤ Bl2 * |c| := by simpa using hl2 c 0
  have t1 : |(1 - ω) ^ 2 * c| = (1 - ω) ^ 2 * |c| := by rw [abs_mul, abs_of_nonneg (sq_nonneg _)]
  have t2 : |(1 - ω) * (β * (Programs.Stab.ms v - 1) + (β - βs))|
      ≤ |1 - ω| * (B * |Programs.Stab.ms v - 1| + |β - βs|) := by
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add ?_ le_rfl)) (abs_nonneg _)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right hβ (abs_nonneg _)
  have t3 : |ηv * (1 - ω) * (d * (Programs.Stab.ms u - 1) + (d - dl 0))|
      ≤ |ηv| * |1 - ω| * (Bl * |Programs.Stab.ms u - 1| + Bl2 * |c|) := by
    rw [abs_mul, abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add ?_ hd0)) (by positivity)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right hd (abs_nonneg _)
  have t4 : |ηv * d * β * c| ≤ |ηv| * Bl * B * |c| := by
    rw [abs_mul, abs_mul, abs_mul]
    gcongr
  linarith

end Output

section Meas

/-! ### Measurability on the joint space -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl Bd2 Bl2 ε γ c ηu ηW ηv ω : ℝ} {L n : ℕ} {α : Type*} [MeasurableSpace α]

lemma stepWD_meas (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) {u v : α → Fin n → ℝ} {W : α → ℕ → Fin n → Fin n → ℝ}
    (hu : ∀ i, Measurable fun a => u a i) (hW : ∀ k i j, Measurable fun a => W a k i j)
    (hv : ∀ i, Measurable fun a => v a i) :
    (∀ i, Measurable fun a => (stepWD act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a)).1 i) ∧
      (∀ k i j, Measurable fun a => (stepWD act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a)).2.1 k i j) ∧
      ∀ i, Measurable fun a => (stepWD act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a)).2.2 i := by
  have hX := netX_meas_of (ε := ε) (γ := γ) (c := c) (measurable_act hb) hW hu
  have hD := netDk_meas_of (ε := ε) (γ := γ) (c := c) (L := L) (measurable_act hb) (measurable_of_lip hd2)
    (measurable_of_lip hl2) hW hu hv
  have hO : Measurable fun a => netOut act ε γ c L (W a) (u a) (v a) := by
    simp only [netOut_eq]
    exact (Finset.measurable_sum _ fun j _ => (hv j).mul (hX L j)).div_const _
  refine ⟨fun i => ?_, fun k i j => ?_, fun i => ?_⟩
  · simp only [stepWD_u]
    exact (measurable_const.mul (hu i)).sub (measurable_const.mul (hD L i))
  · show Measurable fun a => (W a k i j - ηW * n * gradW act dact dl ε γ c L (W a) (u a) (v a) k i j)
      - ω * W a k i j
    simp only [gradW]
    exact ((hW k i j).sub (measurable_const.mul ((((measurable_const.mul (hD _ i)).mul
      ((measurable_act hb).comp (measurable_nz (hX k) j))).mul_const _)))).sub (measurable_const.mul (hW k i j))
  · simp only [stepWD_v]
    exact (measurable_const.mul (hv i)).sub (measurable_const.mul ((measurable_of_lip hl2).comp hO |>.mul (hX L i)))

lemma out1_meas (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) {u v : α → Fin n → ℝ} {W : α → ℕ → Fin n → Fin n → ℝ}
    (hu : ∀ i, Measurable fun a => u a i) (hW : ∀ k i j, Measurable fun a => W a k i j)
    (hv : ∀ i, Measurable fun a => v a i) :
    Measurable fun a => netOut act ε γ c L (run act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a) 1).2.1
      (run act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a) 1).1
      (run act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a) 1).2.2 := by
  obtain ⟨h1, h2, h3⟩ := stepWD_meas (ε := ε) (γ := γ) (c := c) (L := L) (ηu := ηu) (ηW := ηW) (ηv := ηv) (ω := ω)
    hb hd2 hl2 hu hW hv
  have hX := netX_meas_of (ε := ε) (γ := γ) (c := c) (measurable_act hb) h2 h1
  show Measurable fun a => netOut act ε γ c L (stepWD act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a)).2.1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a)).1
    (stepWD act dact dl ε γ c L ηu ηW ηv ω (u a, W a, v a)).2.2
  simp only [netOut_eq]
  exact (Finset.measurable_sum _ fun j _ => (h3 j).mul (hX L j)).div_const _

lemma zbeta_meas (hb : Bounds act dact dl A Bd Bl) (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|)
    {u v : α → Fin n → ℝ} (hu : ∀ i, Measurable fun a => u a i) (hv : ∀ i, Measurable fun a => v a i) :
    ∀ l, Measurable fun a => zbeta act dl ε γ c ηu ηW ω (u a) (v a) l := by
  have hc : Measurable fun a => crossN (v a) (u a) := by
    simp only [crossN]
    exact (Finset.measurable_sum _ fun j _ => (hv j).mul (hu j)).div_const _
  intro l
  induction l with
  | zero => exact (measurable_const.mul ((measurable_of_lip hl2).comp hc)).neg
  | succ l ih =>
    exact ih.sub (measurable_const.mul ((measurable_of_lip hl2).comp hc) |>.mul (kap_meas hb ω hu hv ih))

lemma event_meas (R : ℝ) :
    MeasurableSet {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R} := by
  rw [Set.ofPred_forall]
  refine MeasurableSet.iInter fun k => ?_
  have hw : Measurable fun Ws : Idx L n → ℝ => wOf Ws k :=
    measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun b => measurable_wOf k a b
  exact hw (isClosed_opNormLe (R := R)).measurableSet

/-- All L blocks have ‖W_k/√n‖ ≤ t/(1 − 2a) except with probability ≤ L ((1 + 2/a)² e^(−t²/2))^n
    (`opNorm_bad_le_net` and a union bound over the blocks). -/
lemma event_compl_le (L n : ℕ) {a t : ℝ} (ha : 0 < a) (ha2 : 2 * a < 1) (ht : 0 ≤ t) :
    matsLaw L n {Ws | ¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) (t / (1 - 2 * a))}
      ≤ ENNReal.ofReal (L * ((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) := by
  have hsub : {Ws : Idx L n → ℝ | ¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n)
      (t / (1 - 2 * a))} ⊆ ⋃ k : Fin L, {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws k i j
        / Real.sqrt n) (t / (1 - 2 * a))} := by
    intro Ws hWs
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
    by_contra hcon
    push Not at hcon
    refine hWs fun k => ?_
    by_cases hk : k < L
    · have := hcon ⟨k, hk⟩
      simpa [wOf, hk] using this
    · have e : (fun i j => wOf Ws k i j / Real.sqrt n) = fun _ _ : Fin n => (0 : ℝ) := by
        funext i j
        simp [wOf, hk]
      rw [e]
      exact opNormLe_zero
  refine (measure_mono hsub).trans ((measure_iUnion_fintype_le _ _).trans ?_)
  refine (Finset.sum_le_sum fun k _ => opNorm_bad_le_net L k n ha ha2 ht).trans (le_of_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
    ← ENNReal.ofReal_mul (Nat.cast_nonneg L)]

end Meas

section Prob

/-! ### The probability bounds at one stage (n, L) -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl Bd2 Bl2 ε γ : ℝ} {L n : ℕ}

/-- The trained output after one SGD step (c = c₀/L, η_W = η₀L) at the joint sample p = (rows (u_i, v_i), blocks). -/
def fOne (act dact dl : ℝ → ℝ) (ε γ c0 ηu η0 ηv ω : ℝ) (L n : ℕ) (p : (Fin n → Fin 2 → ℝ) × (Idx L n → ℝ)) : ℝ :=
  netOut act ε γ (c0 / L) L
    (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (fun i => p.1 i 0, wOf p.2, fun i => p.1 i 1) 1).2.1
    (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (fun i => p.1 i 0, wOf p.2, fun i => p.1 i 1) 1).1
    (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (fun i => p.1 i 0, wOf p.2, fun i => p.1 i 1) 1).2.2

/-- The zero-init-branch output after one step in closed form (`zero_branch_out`), from the rows only. -/
def fZero (act dl : ℝ → ℝ) (ε γ c0 ηu η0 ηv ω : ℝ) (L n : ℕ) (X : Fin n → Fin 2 → ℝ) : ℝ :=
  crossN (fun i => (1 - ω) * X i 1 - ηv * (dl (crossN (fun i => X i 1) (fun i => X i 0)) * X i 0))
    (fun i => (1 - ω) * X i 0 + zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω (fun i => X i 0) (fun i => X i 1) L * X i 1)

lemma avg_abs_integrable {h : (Fin 2 → ℝ) → ℝ} (hh : MemLp h 2 (stdG (Fin 2))) (m : ℝ) :
    Integrable (fun X : Fin n → Fin 2 → ℝ => |(∑ i, h (X i)) / n - m|) (rowLaw n) := by
  have hs : MemLp (fun X : Fin n → Fin 2 → ℝ => ∑ i, h (X i)) 2 (rowLaw n) :=
    memLp_finsetSum _ fun i _ => memLp_row hh i
  exact (((hs.integrable one_le_two).div_const _).sub (integrable_const m)).abs

lemma markov_le {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ] {f : α → ℝ}
    (hf0 : ∀ x, 0 ≤ f x) (hi : Integrable f μ) {s a : ℝ} (hs : 0 < s) (ha : ∫ x, f x ∂μ ≤ a) :
    μ {x | s ≤ f x} ≤ ENNReal.ofReal (a / s) := by
  have h := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ hf0) hi s
  rw [← ENNReal.ofReal_toReal (measure_ne_top μ {x | s ≤ f x})]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [le_div_iff₀ hs, mul_comm]
  exact h.trans ha

/-- **The zero-branch output concentrates** (rows only, on ms v ≤ 4): Markov on the pathwise bound by ⟨v, u⟩_n,
    ms u − 1, ms v − 1, the path average of |κ_n − κ| at β*(l/L) (`kap_L1`) and 1/L. -/
theorem prob_zero_le (hb : Bounds act dact dl A Bd Bl) (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε)
    (hL : 0 < L) (hn : 0 < n) (c0 ηu η0 ηv ω : ℝ) {βs : ℝ → ℝ} (hβs0 : βs 0 = -(ηu * dl 0))
    (hβs : ∀ t ∈ Icc (0 : ℝ) 1,
      HasDerivWithinAt βs (-(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω (βs t)) (Icc 0 1) t)
    {Cc Cu Cv : ℝ} (hCc : ∫ X, |crossN (fun i => X i 1) (fun i => X i 0)| ∂rowLaw n ≤ Cc / Real.sqrt n)
    (hCu : ∫ X, |Programs.Stab.ms (fun i => X i 0) - 1| ∂rowLaw n ≤ Cu / Real.sqrt n)
    (hCv : ∫ X, |Programs.Stab.ms (fun i => X i 1) - 1| ∂rowLaw n ≤ Cv / Real.sqrt n) {s : ℝ} (hs : 0 < s) :
    rowLaw n {X | Programs.Stab.ms (fun i => X i 1) ≤ 4
        ∧ s ≤ |fZero act dl ε γ c0 ηu η0 ηv ω L n X - (1 - ω) * (βs 1 - ηv * dl 0)|}
      ≤ ENNReal.ofReal ((((1 - ω) ^ 2 + |1 - ω| * Real.exp (c0 ^ 2 * |η0| * Bl
          * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * 2)) * (|ηu| * Bl2 + c0 ^ 2 * |η0| * Bl2 * (A * |γ|) ^ 2)
          + |ηv| * |1 - ω| * Bl2 + |ηv| * Bl * (|ηu| * Bl + c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2)) * (Cc / Real.sqrt n)
        + |1 - ω| * (|ηu| * Bl + c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2) * (Cv / Real.sqrt n)
        + |ηv| * |1 - ω| * Bl * (Cu / Real.sqrt n)
        + |1 - ω| * Real.exp (c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * 2))
          * (c0 ^ 2 * |η0| * Bl) * (kapC A ε γ / Real.sqrt n)
        + |1 - ω| * Real.exp (c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * 2))
          * (c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε))
            * (c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / Real.sqrt (1 + ε))) / L)) / s) := by
  have hA := hb.hA
  have hBl := hb.hBl
  have hBl2 := lip_nonneg hl2
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set B := |ηu| * Bl + c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2
  have hB : 0 ≤ B := by positivity
  set eK := Real.exp (c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * 2))
  set KM := c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * Real.sqrt ε))
    * (c0 ^ 2 * |η0| * Bl * (3 * (A * |γ|) ^ 2 / Real.sqrt (1 + ε)))
  set a1 := (1 - ω) ^ 2 + |1 - ω| * eK * (|ηu| * Bl2 + c0 ^ 2 * |η0| * Bl2 * (A * |γ|) ^ 2)
    + |ηv| * |1 - ω| * Bl2 + |ηv| * Bl * B
  set a2 := |1 - ω| * B
  set a3 := |ηv| * |1 - ω| * Bl
  set a4 := |1 - ω| * eK * (c0 ^ 2 * |η0| * Bl)
  set a5 := |1 - ω| * eK * (KM / L)
  set P : (Fin n → Fin 2 → ℝ) → ℝ := fun X => (∑ l ∈ range L, |kap act ε γ ω (fun i => X i 0) (fun i => X i 1)
    (βs (l / L)) - kapLim act ε γ ω (βs (l / L))|) / L with hP
  set Φ : (Fin n → Fin 2 → ℝ) → ℝ := fun X => a1 * |crossN (fun i => X i 1) (fun i => X i 0)|
    + a2 * |Programs.Stab.ms (fun i => X i 1) - 1| + a3 * |Programs.Stab.ms (fun i => X i 0) - 1|
    + a4 * P X + a5 with hΦ
  have hP0 : ∀ X, 0 ≤ P X := fun X =>
    div_nonneg (sum_nonneg fun l _ => abs_nonneg _) (Nat.cast_nonneg L)
  have hpw : ∀ X, Programs.Stab.ms (fun i => X i 1) ≤ 4 →
      |fZero act dl ε γ c0 ηu η0 ηv ω L n X - (1 - ω) * (βs 1 - ηv * dl 0)| ≤ Φ X := fun X hX => by
    have hv : nrm (fun i => X i 1) ≤ 2 := by
      rw [nrm, show (2 : ℝ) = Real.sqrt 4 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
      exact Real.sqrt_le_sqrt hX
    have h1 := out_limit_pw (βs := βs 1) hb hl2 ω ηv (fun i => X i 0) (fun i => X i 1)
      (abs_zbeta_le hε hb hL c0 ηu η0 _ _ L le_rfl |>.trans (by
        rw [div_self hLr.ne', one_mul]) :
        |zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω (fun i => X i 0) (fun i => X i 1) L| ≤ B)
    have h2 := zbeta_limit_pw (γ := γ) (ω := ω) hε hb hl2 hL c0 ηu η0 hβs0 hβs X hv
    have hk : 0 ≤ P X := hP0 X
    refine h1.trans ?_
    have h3 := mul_le_mul_of_nonneg_left h2 (abs_nonneg (1 - ω))
    simp only [hΦ, a1, a2, a3, a4, a5, hP] at h3 hk ⊢
    nlinarith [abs_nonneg (crossN (fun i => X i 1) (fun i => X i 0)), abs_nonneg (1 - ω), abs_nonneg ηv,
      abs_nonneg (Programs.Stab.ms (fun i => X i 1) - 1)]
  -- integrability and the expectation of Φ
  have ic : Integrable (fun X : Fin n → Fin 2 → ℝ => |crossN (fun i => X i 1) (fun i => X i 0)|) (rowLaw n) := by
    have := avg_abs_integrable (n := n) (memLp_coord_mul (I := Fin 2) (S := {0}) (p := 1) (by decide)
      (H := fun g => g 0) (fun w w' h => h 0 rfl) (measurable_pi_apply 0) (Programs.memLp_coord 0)) 0
    simpa [crossN] using this
  have iu : Integrable (fun X : Fin n → Fin 2 → ℝ => |Programs.Stab.ms (fun i => X i 0) - 1|) (rowLaw n) :=
    avg_abs_integrable (memLp_coord_sq 0) 1
  have iv : Integrable (fun X : Fin n → Fin 2 → ℝ => |Programs.Stab.ms (fun i => X i 1) - 1|) (rowLaw n) :=
    avg_abs_integrable (memLp_coord_sq 1) 1
  have ik : Integrable P (rowLaw n) :=
    (integrable_finsetSum _ fun l _ => kap_dev_integrable (γ := γ) hb hε ω _).div_const _
  have hEP : ∫ X, P X ∂rowLaw n ≤ kapC A ε γ / Real.sqrt n := by
    simp only [hP]
    rw [integral_div, integral_finsetSum _ fun l _ => kap_dev_integrable (γ := γ) hb hε ω _, div_le_iff₀ hLr]
    calc _ ≤ ∑ _l ∈ range L, kapC A ε γ / Real.sqrt n := sum_le_sum fun l _ => kap_L1 hε hb ω _ hn
      _ = _ := by rw [sum_const, card_range, nsmul_eq_mul, mul_comm]
  have j1 : Integrable (fun X : Fin n → Fin 2 → ℝ => a1 * |crossN (fun i => X i 1) (fun i => X i 0)|
      + a2 * |Programs.Stab.ms (fun i => X i 1) - 1|) (rowLaw n) := (ic.const_mul a1).add (iv.const_mul a2)
  have j2 : Integrable (fun X : Fin n → Fin 2 → ℝ => a1 * |crossN (fun i => X i 1) (fun i => X i 0)|
      + a2 * |Programs.Stab.ms (fun i => X i 1) - 1| + a3 * |Programs.Stab.ms (fun i => X i 0) - 1|) (rowLaw n) :=
    j1.add (iu.const_mul a3)
  have j3 : Integrable (fun X : Fin n → Fin 2 → ℝ => a1 * |crossN (fun i => X i 1) (fun i => X i 0)|
      + a2 * |Programs.Stab.ms (fun i => X i 1) - 1| + a3 * |Programs.Stab.ms (fun i => X i 0) - 1|
      + a4 * P X) (rowLaw n) := j2.add (ik.const_mul a4)
  have iΦ : Integrable Φ (rowLaw n) := j3.add (integrable_const a5)
  have hEΦ : ∫ X, Φ X ∂rowLaw n ≤ a1 * (Cc / Real.sqrt n) + a2 * (Cv / Real.sqrt n) + a3 * (Cu / Real.sqrt n)
      + a4 * (kapC A ε γ / Real.sqrt n) + a5 := by
    simp only [hΦ]
    rw [integral_add j3 (integrable_const a5), integral_add j2 (ik.const_mul a4), integral_add j1 (iu.const_mul a3),
      integral_add (ic.const_mul a1) (iv.const_mul a2), integral_const_mul, integral_const_mul, integral_const_mul,
      integral_const_mul, integral_const, probReal_univ, one_smul]
    have ha4 : 0 ≤ a4 := by positivity
    gcongr
  have hΦ0 : ∀ X, 0 ≤ Φ X := fun X => by
    have := hP0 X
    simp only [hΦ]
    positivity
  refine (measure_mono fun X hX => (show s ≤ Φ X from le_trans hX.2 (hpw X hX.1))).trans
    ((markov_le hΦ0 iΦ hs hEΦ).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_)))
  simp only [a1, a2, a3, a4, a5, KM, eK, B]

/-- The rows are good (ms u ≤ 4, ms v ≤ 4) except with probability ≤ (C_u + C_v)/(3√n). -/
lemma prob_rows_le {Cu Cv : ℝ}
    (hCu : ∫ X, |Programs.Stab.ms (fun i => X i 0) - 1| ∂rowLaw n ≤ Cu / Real.sqrt n)
    (hCv : ∫ X, |Programs.Stab.ms (fun i => X i 1) - 1| ∂rowLaw n ≤ Cv / Real.sqrt n) :
    rowLaw n {X | ¬ (Programs.Stab.ms (fun i => X i 0) ≤ 4 ∧ Programs.Stab.ms (fun i => X i 1) ≤ 4)}
      ≤ ENNReal.ofReal (Cu / Real.sqrt n / 3) + ENNReal.ofReal (Cv / Real.sqrt n / 3) := by
  have hsub : {X : Fin n → Fin 2 → ℝ | ¬ (Programs.Stab.ms (fun i => X i 0) ≤ 4
      ∧ Programs.Stab.ms (fun i => X i 1) ≤ 4)}
      ⊆ {X | 3 ≤ |Programs.Stab.ms (fun i => X i 0) - 1|} ∪ {X | 3 ≤ |Programs.Stab.ms (fun i => X i 1) - 1|} := by
    intro X hX
    simp only [Set.mem_ofPred_eq, not_and_or, not_le] at hX
    rcases hX with h | h
    · left
      show 3 ≤ |Programs.Stab.ms (fun i => X i 0) - 1|
      exact (le_abs_self _).trans' (by linarith)
    · right
      show 3 ≤ |Programs.Stab.ms (fun i => X i 1) - 1|
      exact (le_abs_self _).trans' (by linarith)
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ ?_))
  · exact markov_le (fun _ => abs_nonneg _) (avg_abs_integrable (memLp_coord_sq 0) 1) (by norm_num) hCu
  · exact markov_le (fun _ => abs_nonneg _) (avg_abs_integrable (memLp_coord_sq 1) 1) (by norm_num) hCv

/-- On the operator-norm event and for bounded embedding/readout, the one-step output is bounded (pathwise). -/
lemma fOne_bdd (hb : Bounds act dact dl A Bd Bl) (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε)
    (hL : 0 < L) (hn : 0 < n) {c0 R : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R) (ηu η0 ηv ω : ℝ) (X : Fin n → Fin 2 → ℝ) :
    ∃ C, ∀ Ws : Idx L n → ℝ, (∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R) →
      |fOne act dact dl ε γ c0 ηu η0 ηv ω L n (X, Ws)| ≤ C := by
  have hA := hb.hA
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  set u : Fin n → ℝ := fun i => X i 0
  set v : Fin n → ℝ := fun i => X i 1
  set Db := Real.exp (c0 * Bd * (2 * |γ| / Real.sqrt ε) * R) * (Bl * nrm v)
  have hDb0 : 0 ≤ Db := by have := hb.hBl; have := nrm_nonneg v; positivity
  set s0 := stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)
  set P1 := |ηv| * (Bl2 * nrm v * (nrm u + c0 * A * |γ| * R) + Bl)
    * (|1 - ω| * nrm u + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |η0 * L * c| * (Db * (A * |γ|))))
  set P2 := |1 - ω| * nrm v + |ηv| * Bl * nrm u
  set B1 := |1 - ω| * nrm u + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |η0 * L * c| * (Db * (A * |γ|)))
  refine ⟨|netOut act ε γ c L s0.2.1 s0.1 s0.2.2| + P1 * (nrm u + c0 * A * |γ| * R + nrm u)
    + P2 * (B1 + nrm (netX act ε γ c s0.2.1 s0.1 L)), fun Ws hW => ?_⟩
  have hDb := nrm_tD_le (γ := γ) (dl := dl) (dact := dact) u v ∅ Ws hε hb hc hcL hR
  have h := out1_pw (ηu := ηu) (ηW := η0 * L) (ηv := ηv) (ω := ω) hn hε hb hl2 hc hcL hR u v le_rfl le_rfl
    Ws hDb0 hDb
  have hx0 : nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i) ≤ nrm u + c0 * A * |γ| * R + nrm u :=
    (nrm_sub_le _ _).trans (add_le_add (nrm_netX_le_avg (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
      (fun l _ => tW_opNormLe R ∅ Ws l) hR (by rwa [abs_of_nonneg hc])
      (le_of_eq (by rw [sum_const, card_range, nsmul_eq_mul, mul_comm])) L le_rfl) le_rfl)
  have hx1 := nrm_x1_le (ηu := ηu) (ηW := η0 * L) (ηv := ηv) (ω := ω) hn hε hb hc hcL hR u v ∅ Ws hDb hDb0
    L le_rfl
  have heS : nrm (eS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v L)
      ≤ B1 + nrm (netX act ε γ c s0.2.1 s0.1 L) := (nrm_sub_le _ _).trans (add_le_add hx1 le_rfl)
  have hP1 : 0 ≤ P1 := by have := hb.hBl; have := lip_nonneg hl2; have := nrm_nonneg u; have := nrm_nonneg v
                          positivity
  have hP2 : 0 ≤ P2 := by have := hb.hBl; have := nrm_nonneg u; have := nrm_nonneg v; positivity
  have e : fOne act dact dl ε γ c0 ηu η0 ηv ω L n (X, Ws)
      = netOut act ε γ c L (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.2 := by
    rw [tW_empty_eq hW]
    rfl
  rw [e]
  have := abs_sub_abs_le_abs_sub (netOut act ε γ c L (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.1
    (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).1
    (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.2) (netOut act ε γ c L s0.2.1 s0.1 s0.2.2)
  have t1 := mul_le_mul_of_nonneg_left hx0 hP1
  have t2 := mul_le_mul_of_nonneg_left heS hP2
  linarith

lemma ms_col_meas (a : Fin 2) : Measurable fun X : Fin n → Fin 2 → ℝ => Programs.Stab.ms (fun i => X i a) := by
  simp only [Programs.Stab.ms]
  exact (Finset.measurable_sum _ fun i _ =>
    ((measurable_pi_apply a).comp (measurable_pi_apply i)).pow_const 2).div_const _

lemma fZero_meas (hb : Bounds act dact dl A Bd Bl) (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|)
    (c0 ηu η0 ηv ω : ℝ) : Measurable (fZero act dl ε γ c0 ηu η0 ηv ω L n) := by
  have hu : ∀ i, Measurable fun X : Fin n → Fin 2 → ℝ => X i 0 := fun i =>
    (measurable_pi_apply 0).comp (measurable_pi_apply i)
  have hv : ∀ i, Measurable fun X : Fin n → Fin 2 → ℝ => X i 1 := fun i =>
    (measurable_pi_apply 1).comp (measurable_pi_apply i)
  have hc : Measurable fun X : Fin n → Fin 2 → ℝ => crossN (fun i => X i 1) (fun i => X i 0) := by
    simp only [crossN]
    exact (Finset.measurable_sum _ fun j _ => (hv j).mul (hu j)).div_const _
  have hz := zbeta_meas (ε := ε) (γ := γ) (c := c0 / L) (ηu := ηu) (ηW := η0 * L) (ω := ω) hb hl2 hu hv L
  have h1 : ∀ j, Measurable fun X : Fin n → Fin 2 → ℝ =>
      (1 - ω) * X j 1 - ηv * (dl (crossN (fun i => X i 1) (fun i => X i 0)) * X j 0) := fun j =>
    (measurable_const.mul (hv j)).sub (measurable_const.mul (((measurable_of_lip hl2).comp hc).mul (hu j)))
  have h2 : ∀ j, Measurable fun X : Fin n → Fin 2 → ℝ => (1 - ω) * X j 0
      + zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω (fun i => X i 0) (fun i => X i 1) L * X j 1 := fun j =>
    (measurable_const.mul (hu j)).add (hz.mul (hv j))
  unfold fZero
  simp only [crossN]
  exact (Finset.measurable_sum _ fun j _ => (h1 j).mul (h2 j)).div_const _

lemma fOne_meas (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (c0 ηu η0 ηv ω : ℝ) :
    Measurable (fOne act dact dl ε γ c0 ηu η0 ηv ω L n) :=
  out1_meas hb hd2 hl2 (u := fun p : (Fin n → Fin 2 → ℝ) × (Idx L n → ℝ) => fun i => p.1 i 0)
    (v := fun p => fun i => p.1 i 1) (W := fun p => wOf p.2)
    (fun i => (measurable_pi_apply 0).comp ((measurable_pi_apply i).comp measurable_fst))
    (fun k i j => (measurable_wOf k i j).comp measurable_snd)
    (fun i => (measurable_pi_apply 1).comp ((measurable_pi_apply i).comp measurable_fst))

/-- **The trained output against the zero branch, on the joint space** (Tonelli + `d1_euler` on each row sample):
    on good rows (ms u, ms v ≤ 4) and the operator-norm event, |f¹ − f̃¹| ≥ s has probability ≤ C_d/(L s²). -/
theorem prob_joint_le (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) (hL : 0 < L) (hn : 0 < n) {c0 R : ℝ} (hc0 : 0 ≤ c0)
    (hR : 0 ≤ R) (ηu η0 ηv ω : ℝ) {Cd : ℝ}
    (hd : ∀ X : Fin n → Fin 2 → ℝ, nrm (fun i => X i 0) ≤ 2 → nrm (fun i => X i 1) ≤ 2 →
      ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => (fOne act dact dl ε γ c0 ηu η0 ηv ω L n (X, Ws) - fZero act dl ε γ c0 ηu η0 ηv ω L n X) ^ 2) Ws
          ∂matsLaw L n ≤ Cd / L) {s : ℝ} (hs : 0 < s) :
    (rowLaw n).prod (matsLaw L n) {p | (Programs.Stab.ms (fun i => p.1 i 0) ≤ 4
      ∧ Programs.Stab.ms (fun i => p.1 i 1) ≤ 4) ∧ (∀ k, Programs.Stab.OpNormLe (fun i j => wOf p.2 k i j / Real.sqrt n) R)
      ∧ s ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n p - fZero act dl ε γ c0 ηu η0 ηv ω L n p.1|}
      ≤ ENNReal.ofReal (Cd / L / s ^ 2) := by
  set E := {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}
  have hE : MeasurableSet E := event_meas R
  have hS : MeasurableSet {p : (Fin n → Fin 2 → ℝ) × (Idx L n → ℝ) | (Programs.Stab.ms (fun i => p.1 i 0) ≤ 4
      ∧ Programs.Stab.ms (fun i => p.1 i 1) ≤ 4) ∧ (∀ k, Programs.Stab.OpNormLe (fun i j => wOf p.2 k i j
        / Real.sqrt n) R) ∧ s ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n p - fZero act dl ε γ c0 ηu η0 ηv ω L n p.1|} :=
    (((measurableSet_le ((ms_col_meas 0).comp measurable_fst) measurable_const).inter
      (measurableSet_le ((ms_col_meas 1).comp measurable_fst) measurable_const)).inter
      ((measurable_snd hE).inter (measurableSet_le measurable_const
        ((fOne_meas hb hd2 hl2 c0 ηu η0 ηv ω).sub ((fZero_meas hb hl2 c0 ηu η0 ηv ω).comp measurable_fst)).abs)))
  rw [Measure.prod_apply hS]
  refine (lintegral_mono fun X => ?_).trans (by rw [lintegral_const, measure_univ, mul_one])
  by_cases hX : Programs.Stab.ms (fun i => X i 0) ≤ 4 ∧ Programs.Stab.ms (fun i => X i 1) ≤ 4
  · have hu : nrm (fun i => X i 0) ≤ 2 := by
      rw [nrm, show (2 : ℝ) = Real.sqrt 4 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
      exact Real.sqrt_le_sqrt hX.1
    have hv : nrm (fun i => X i 1) ≤ 2 := by
      rw [nrm, show (2 : ℝ) = Real.sqrt 4 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
      exact Real.sqrt_le_sqrt hX.2
    set g : (Idx L n → ℝ) → ℝ := E.indicator (fun Ws =>
      (fOne act dact dl ε γ c0 ηu η0 ηv ω L n (X, Ws) - fZero act dl ε γ c0 ηu η0 ηv ω L n X) ^ 2) with hg
    have hfm : Measurable fun Ws : Idx L n → ℝ => fOne act dact dl ε γ c0 ηu η0 ηv ω L n (X, Ws) :=
      (fOne_meas hb hd2 hl2 c0 ηu η0 ηv ω).comp (measurable_prodMk_left)
    obtain ⟨C, hC⟩ := fOne_bdd (γ := γ) (dact := dact) hb hl2 hε hL hn hc0 hR ηu η0 ηv ω X
    have hgi : Integrable g (matsLaw L n) := by
      refine Integrable.of_bound (C := (C + |fZero act dl ε γ c0 ηu η0 ηv ω L n X|) ^ 2)
        (((hfm.sub measurable_const).pow_const 2).indicator hE).aestronglyMeasurable (ae_of_all _ fun Ws => ?_)
      rw [Real.norm_eq_abs, hg]
      by_cases hW : Ws ∈ E
      · rw [Set.indicator_of_mem hW, abs_of_nonneg (sq_nonneg _), ← sq_abs]
        refine pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans (add_le_add (hC Ws hW) le_rfl)) 2
      · rw [Set.indicator_of_notMem hW, abs_zero]
        positivity
    have hint : ∫ Ws, g Ws ∂matsLaw L n ≤ Cd / L := hd X hu hv
    refine (measure_mono fun Ws hWs => ?_).trans (markov_le (fun Ws => ?_) hgi (pow_pos hs 2) hint)
    · obtain ⟨-, hWE, hle⟩ := hWs
      show s ^ 2 ≤ g Ws
      rw [hg, Set.indicator_of_mem (show Ws ∈ E from hWE)]
      calc s ^ 2 ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n (X, Ws) - fZero act dl ε γ c0 ηu η0 ηv ω L n X| ^ 2 :=
            pow_le_pow_left₀ hs.le hle 2
        _ = _ := sq_abs _
    · exact Set.indicator_nonneg (fun _ _ => sq_nonneg _) Ws
  · have e : Prod.mk X ⁻¹' {p : (Fin n → Fin 2 → ℝ) × (Idx L n → ℝ) | (Programs.Stab.ms (fun i => p.1 i 0) ≤ 4
        ∧ Programs.Stab.ms (fun i => p.1 i 1) ≤ 4) ∧ (∀ k, Programs.Stab.OpNormLe (fun i j => wOf p.2 k i j
          / Real.sqrt n) R) ∧ s ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n p
            - fZero act dl ε γ c0 ηu η0 ηv ω L n p.1|} = ∅ := by
      ext Ws
      simp only [Set.mem_preimage, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
      exact fun h => hX h.1
    rw [e, measure_empty]
    exact zero_le

end Prob

section Limit

/-! ### The limit in probability along joint rays -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl Bd2 Bl2 ε γ : ℝ}

lemma tendsto_rate {nN LN : ℕ → ℕ} (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (k1 k2 k3 k4 k5 C1 C2 C3 C4 C5 s : ℝ) :
    Tendsto (fun N => (k1 * (C1 / Real.sqrt (nN N)) + k2 * (C2 / Real.sqrt (nN N)) + k3 * (C3 / Real.sqrt (nN N))
      + k4 * (C4 / Real.sqrt (nN N)) + k5 * (C5 / (LN N : ℝ))) / s) atTop (𝓝 0) := by
  have hs1 : Tendsto (fun N => Real.sqrt (nN N)) atTop atTop :=
    Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.comp hn)
  have hL' : Tendsto (fun N => (LN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hL
  have h := ((((((hs1.const_div_atTop C1).const_mul k1).add ((hs1.const_div_atTop C2).const_mul k2)).add
    ((hs1.const_div_atTop C3).const_mul k3)).add ((hs1.const_div_atTop C4).const_mul k4)).add
    ((hL'.const_div_atTop C5).const_mul k5)).div_const s
  simpa using h

lemma tendsto_ofReal_zero {f : ℕ → ℝ} (hf : Tendsto f atTop (𝓝 0)) :
    Tendsto (fun N => ENNReal.ofReal (f N)) atTop (𝓝 0) := by
  simpa using ENNReal.tendsto_ofReal hf

/-- **The α = 1 trained one-step limit in probability along joint rays.** Stage N: width n = n_N, depth L = L_N,
    probability space `rowLaw n ⊗ matsLaw L n` (rows (u_i, v_i) iid N(0, I₂): the Gaussian embedding and readout at
    init; blocks W_k iid N(0, 1)). Fix a net parameter 0 < a < 1/2 and t ≥ 0, q = (1 + 2/a)² e^(−t²/2) (the event
    level is t/(1 − 2a); e.g. a = 1/4, t = 4: level 8, q = 81 e^-8). Along every ray with n, L → ∞ and L q^n → 0, the
    executed output after one SGD step at c = c₀/L, η_W = η₀L (`fOne`) converges in probability to
    f*¹ = (1 − ω)(β*(1) − η_v ℓ'(0)), β* the solution of β*' = −c₀²η₀ ℓ'(0) κ(β*), β*(0) = −η_u ℓ'(0) (κ = `kapLim`). -/
theorem f1_limit (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 : ℝ} (hc0 : 0 ≤ c0) (ηu η0 ηv ω : ℝ) :
    ∃ βs : ℝ → ℝ, βs 0 = -(ηu * dl 0) ∧
      (∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt βs (-(c0 ^ 2 * η0 * dl 0) * kapLim act ε γ ω (βs t)) (Icc 0 1) t) ∧
      ∀ {a t : ℝ}, 0 < a → 2 * a < 1 → 0 ≤ t → ∀ nN LN : ℕ → ℕ, Tendsto nN atTop atTop → Tendsto LN atTop atTop →
        Tendsto (fun N => (LN N : ℝ) * ((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0) →
        ∀ r > 0, Tendsto (fun N => (rowLaw (nN N)).prod (matsLaw (LN N) (nN N))
          {p | r ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω (LN N) (nN N) p - (1 - ω) * (βs 1 - ηv * dl 0)|})
          atTop (𝓝 0) := by
  obtain ⟨hF, hM⟩ := limit_field (γ := γ) (ω := ω) hb hε c0 η0
  obtain ⟨βs, h0, hβ⟩ := ode_exists hF hM (-(ηu * dl 0))
  refine ⟨βs, h0, hβ, fun {a t} ha ha2 ht nN LN hn hL hq r hr => ?_⟩
  set R := t / (1 - 2 * a)
  have hR : 0 ≤ R := div_nonneg ht (by linarith)
  obtain ⟨Cd, -, hCd⟩ := d1_euler (γ := γ) (U := 2) (V := 2) hb hd2 hl2 hε hc0 hR ηu η0 ηv ω
  obtain ⟨Cc, -, hCc⟩ := cross_L1
  obtain ⟨Cu, -, hCu⟩ := ms_L1 0
  obtain ⟨Cv, -, hCv⟩ := ms_L1 1
  set fs := (1 - ω) * (βs 1 - ηv * dl 0)
  have hr2 : 0 < r / 2 := by linarith
  -- the bound at one stage
  have hbound : ∀ L n : ℕ, 0 < L → 0 < n → (rowLaw n).prod (matsLaw L n)
      {p | r ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n p - fs|}
      ≤ ENNReal.ofReal (L * ((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n)
        + (ENNReal.ofReal (Cu / Real.sqrt n / 3) + ENNReal.ofReal (Cv / Real.sqrt n / 3))
        + ENNReal.ofReal (Cd / L / (r / 2) ^ 2)
        + rowLaw n {X | Programs.Stab.ms (fun i => X i 1) ≤ 4
          ∧ r / 2 ≤ |fZero act dl ε γ c0 ηu η0 ηv ω L n X - fs|} := by
    intro L n hL hn
    have hsub : {p | r ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n p - fs|}
        ⊆ ((Set.univ ×ˢ {Ws | ¬ ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}
          ∪ {X | ¬ (Programs.Stab.ms (fun i => X i 0) ≤ 4 ∧ Programs.Stab.ms (fun i => X i 1) ≤ 4)} ×ˢ Set.univ)
          ∪ {p | (Programs.Stab.ms (fun i => p.1 i 0) ≤ 4 ∧ Programs.Stab.ms (fun i => p.1 i 1) ≤ 4)
            ∧ (∀ k, Programs.Stab.OpNormLe (fun i j => wOf p.2 k i j / Real.sqrt n) R)
            ∧ r / 2 ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n p - fZero act dl ε γ c0 ηu η0 ηv ω L n p.1|})
          ∪ {X | Programs.Stab.ms (fun i => X i 1) ≤ 4
            ∧ r / 2 ≤ |fZero act dl ε γ c0 ηu η0 ηv ω L n X - fs|} ×ˢ Set.univ := by
      intro p hp
      simp only [Set.mem_ofPred_eq] at hp
      by_cases hE : ∀ k, Programs.Stab.OpNormLe (fun i j => wOf p.2 k i j / Real.sqrt n) R
      · by_cases hG : Programs.Stab.ms (fun i => p.1 i 0) ≤ 4 ∧ Programs.Stab.ms (fun i => p.1 i 1) ≤ 4
        · by_cases h3 : r / 2 ≤ |fOne act dact dl ε γ c0 ηu η0 ηv ω L n p - fZero act dl ε γ c0 ηu η0 ηv ω L n p.1|
          · exact Or.inl (Or.inr ⟨hG, hE, h3⟩)
          · refine Or.inr ⟨⟨hG.2, ?_⟩, Set.mem_univ _⟩
            have := abs_sub_le (fOne act dact dl ε γ c0 ηu η0 ηv ω L n p) (fZero act dl ε γ c0 ηu η0 ηv ω L n p.1) fs
            linarith
        · exact Or.inl (Or.inl (Or.inr ⟨hG, Set.mem_univ _⟩))
      · exact Or.inl (Or.inl (Or.inl ⟨Set.mem_univ _, hE⟩))
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans
      (add_le_add ((measure_union_le _ _).trans (add_le_add ?_ ?_)) ?_)) ?_))
    · rw [Measure.prod_prod, measure_univ, one_mul]
      exact event_compl_le L n ha ha2 ht
    · rw [Measure.prod_prod, measure_univ, mul_one]
      exact prob_rows_le (hCu n hn) (hCv n hn)
    · exact prob_joint_le hb hd2 hl2 hε hL hn hc0 hR ηu η0 ηv ω (fun X hu hv =>
        (hCd L n hL hn (fun i => X i 0) (fun i => X i 1) hu hv L le_rfl).2) hr2
    · rw [Measure.prod_prod, measure_univ, mul_one]
  -- the stage bounds tend to 0
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hz : ∀ᶠ N in atTop, rowLaw (nN N) {X | Programs.Stab.ms (fun i => X i 1) ≤ 4
      ∧ r / 2 ≤ |fZero act dl ε γ c0 ηu η0 ηv ω (LN N) (nN N) X - fs|} ≤ ENNReal.ofReal _ :=
    (hn'.and hL').mono fun N hN =>
      prob_zero_le (γ := γ) hb hl2 hε hN.2 hN.1 c0 ηu η0 ηv ω h0 hβ (hCc _ hN.1) (hCu _ hN.1) (hCv _ hN.1) hr2
  have hle := (hn'.and (hL'.and hz)).mono fun N hN =>
    (hbound (LN N) (nN N) hN.2.1 hN.1).trans (add_le_add le_rfl hN.2.2)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_ (Eventually.of_forall fun _ => zero_le)
    hle
  have hs1 : Tendsto (fun N => Real.sqrt (nN N)) atTop atTop :=
    Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.comp hn)
  have hLr : Tendsto (fun N => (LN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hL
  have h3 : ∀ C : ℝ, Tendsto (fun N => C / Real.sqrt (nN N) / 3) atTop (𝓝 0) := fun C => by
    simpa using (hs1.const_div_atTop C).div_const 3
  have h4 : Tendsto (fun N => Cd / (LN N : ℝ) / (r / 2) ^ 2) atTop (𝓝 0) := by
    simpa using (hLr.const_div_atTop Cd).div_const ((r / 2) ^ 2)
  rw [show (𝓝 (0 : ENNReal)) = 𝓝 (0 + (0 + 0) + 0 + 0) by simp]
  exact (((tendsto_ofReal_zero hq).add ((tendsto_ofReal_zero (h3 Cu)).add (tendsto_ofReal_zero (h3 Cv)))).add
    (tendsto_ofReal_zero h4)).add (tendsto_ofReal_zero (tendsto_rate hn hL _ _ _ _ _ _ _ _ _ _ _))

end Limit

section Nondegenerate

/-! ### The joint limit depends on the hidden-block lr (act = id) -/

/-- For act = id, κ(β) = γ²(1 − ω)/(√(1 + ε) √((1 − ω)² + β² + ε)) (E g₀² = 1, E g₀g₁ = 0). -/
lemma kapLim_id {ε γ : ℝ} (ω β : ℝ) :
    kapLim id ε γ ω β = γ ^ 2 * (1 - ω) / (Real.sqrt (1 + ε) * Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε)) := by
  set a := γ / Real.sqrt (1 + ε)
  set b := γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε)
  have e : (fun g : Fin 2 → ℝ => id (a * g 0) * id (b * ((1 - ω) * g 0 + β * g 1)))
      = fun g => a * b * (1 - ω) * g 0 ^ 2 + a * b * β * (g 1 * g 0) := funext fun g => by simp only [id]; ring
  have hm := memLp_coord_mul (I := Fin 2) (S := {0}) (p := 1) (by decide) (H := fun g => g 0)
    (fun w w' h => h 0 rfl) (measurable_pi_apply 0) (Programs.memLp_coord 0)
  have hE : ∫ g : Fin 2 → ℝ, g 1 * g 0 ∂stdG (Fin 2) = 0 :=
    integral_coord_mul (S := {0}) (by decide) (fun w w' h => h 0 rfl) (measurable_pi_apply 0)
  rw [kapLim, e, integral_add (((Programs.memLp_coord 0).integrable_sq).const_mul _)
    ((hm.integrable one_le_two).const_mul _), integral_const_mul, integral_const_mul, integral_coord_sq, hE]
  simp only [a, b]
  ring

lemma kapLim_id_pos {ε γ : ℝ} (hε : 0 < ε) (hγ : γ ≠ 0) {ω : ℝ} (hω : ω < 1) (β : ℝ) : 0 < kapLim id ε γ ω β := by
  rw [kapLim_id]
  have := sq_pos_of_ne_zero hγ
  have := Real.sqrt_pos.2 (by linarith : 0 < 1 + ε)
  have := Real.sqrt_pos.2 (by positivity : 0 < (1 - ω) ^ 2 + β ^ 2 + ε)
  have : 0 < 1 - ω := by linarith
  positivity

/-- A function with `HasDerivWithinAt` field G on [0, 1] has increment α(1) − α(0) = G(τ) at some τ ∈ (0, 1). -/
lemma ode_mvt {α G : ℝ → ℝ} (hα : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt α (G t) (Icc 0 1) t) :
    ∃ τ ∈ Ioo (0 : ℝ) 1, α 1 - α 0 = G τ := by
  obtain ⟨τ, hτ, h⟩ := exists_hasDerivAt_eq_slope α G zero_lt_one (fun t ht => (hα t ht).continuousWithinAt)
    fun t ht => (hα t (Ioo_subset_Icc_self ht)).hasDerivAt (Icc_mem_nhds ht.1 ht.2)
  exact ⟨τ, hτ, by simpa using h.symm⟩

/-- **The joint limit is nondegenerate (act = id).** The limit f* = (1 − ω)(β*(1) − η_v ℓ'(0)) of `f1_limit` with hidden
    lr η₀ ≠ 0 differs from the limit with η₀ = 0 (frozen hidden blocks, solution β₀), in the direction −sign(η₀ ℓ'(0)):
    η₀ ℓ'(0) (f*(η₀) − f*(0)) < 0. Here β*(1) − β*(0) = −c₀²η₀ ℓ'(0) ∫₀¹ κ(β*) with κ > 0 (`kapLim_id_pos`). -/
theorem f1_limit_nondegenerate {dl : ℝ → ℝ} {ε γ c0 : ℝ} (hε : 0 < ε) (hγ : γ ≠ 0) (hc0 : c0 ≠ 0) {ω : ℝ} (hω : ω < 1)
    {ηu η0 : ℝ} (hη0 : η0 ≠ 0) (ηv : ℝ) (hl : dl 0 ≠ 0) {βs β0 : ℝ → ℝ} (hs0 : βs 0 = -(ηu * dl 0))
    (h00 : β0 0 = -(ηu * dl 0))
    (hs : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt βs (-(c0 ^ 2 * η0 * dl 0) * kapLim id ε γ ω (βs t)) (Icc 0 1) t)
    (h0 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt β0 (-(c0 ^ 2 * 0 * dl 0) * kapLim id ε γ ω (β0 t)) (Icc 0 1) t) :
    η0 * dl 0 * ((1 - ω) * (βs 1 - ηv * dl 0) - (1 - ω) * (β0 1 - ηv * dl 0)) < 0 := by
  obtain ⟨τ, -, hτ⟩ := ode_mvt hs
  obtain ⟨τ0, -, hτ0⟩ := ode_mvt h0
  have e : η0 * dl 0 * ((1 - ω) * (βs 1 - ηv * dl 0) - (1 - ω) * (β0 1 - ηv * dl 0))
      = -((1 - ω) * c0 ^ 2 * (η0 * dl 0) ^ 2 * kapLim id ε γ ω (βs τ)) := by
    have : η0 * dl 0 * ((1 - ω) * (βs 1 - ηv * dl 0) - (1 - ω) * (β0 1 - ηv * dl 0))
        = η0 * dl 0 * (1 - ω) * ((βs 1 - βs 0) - (β0 1 - β0 0)) := by
      rw [hs0, h00]
      ring
    rw [this, hτ, hτ0]
    ring
  rw [e, neg_neg_iff_pos]
  have := kapLim_id_pos (γ := γ) hε hγ hω (βs τ)
  have : 0 < 1 - ω := by linarith
  have := sq_pos_of_ne_zero hc0
  have := sq_pos_of_ne_zero (mul_ne_zero hη0 hl)
  positivity

end Nondegenerate

end TensorEngine.DepthRay
