/- The α = 1 one-step limit, depth and width: Euler → ODE for the zero-init-branch coefficient β, and the width LLN.

   * `euler_ode`: an Euler scheme b_(l+1) = b_l + G(b_l)/L against a solution α of α' = F(α) on [0, 1] (F K-Lipschitz,
     |F| ≤ M): |b_l − α(l/L)| ≤ e^K (|b₀ − α(0)| + δ + K M/L), δ the field mismatch along the scheme. `ode_exists`:
     the solution exists (Picard–Lindelöf).
   * `zbeta_ode`: the zero-init-branch coefficient `zbeta` at c = c₀/L, η_W = η₀L is the Euler scheme of
     β' = −c₀²η₀ ℓ'(⟨v, u⟩_n) κ_n(β), κ_n Lipschitz with a constant free of n (`kap_lip`): |β_l − β(l/L)| ≤ C/L.
   * Width (rows (u_i, v_i) iid N(0, I₂)): the L² LLN for row averages (`lln_L2`), hence κ_n(β) → κ(β),
     ⟨v, u⟩_n → 0, ms u → 1 in L¹ at rate n^-1/2 (`kap_L1`, `cross_L1`, `ms_L1`). -/
import Mathlib.Analysis.ODE.ExistUnique
import TensorEngine.Proofs.DepthRay.OneStepLimit

open MeasureTheory ProbabilityTheory Finset Set

noncomputable section

namespace TensorEngine.DepthRay

open Programs (stdG)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_le nrm_act_sub_le)
open Rules.TrainedDeep (crossN)

section Euler

/-! ### Euler scheme against the ODE -/

variable {α F : ℝ → ℝ} {K M : ℝ}

lemma ode_lip (hM : ∀ x, |F x| ≤ M) (hα : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt α (F (α t)) (Icc 0 1) t)
    {s t : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) (ht : t ≤ 1) : |α t - α s| ≤ M * (t - s) := by
  have h := norm_image_sub_le_of_norm_deriv_le_segment' (f := α) (a := s) (b := t) (C := M)
    (fun x hx => (hα x ⟨hs.trans hx.1, hx.2.trans ht⟩).mono (Icc_subset_Icc hs ht))
    (fun x _ => by rw [Real.norm_eq_abs]; exact hM _) t ⟨hst, le_rfl⟩
  rwa [Real.norm_eq_abs] at h

/-- The local error of one Euler step along a solution: |α(t + h) − α(t) − h F(α(t))| ≤ K M h². -/
lemma ode_step_err (hF : ∀ x y, |F x - F y| ≤ K * |x - y|) (hK : 0 ≤ K) (hM : ∀ x, |F x| ≤ M)
    (hα : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt α (F (α t)) (Icc 0 1) t) {t h : ℝ} (ht : 0 ≤ t) (hh : 0 ≤ h)
    (h1 : t + h ≤ 1) : |α (t + h) - α t - h * F (α t)| ≤ K * M * h ^ 2 := by
  have hd : ∀ s ∈ Icc t (t + h), HasDerivWithinAt (fun s => α s - s * F (α t)) (F (α s) - 1 * F (α t))
      (Icc t (t + h)) s := fun s hs =>
    ((hα s ⟨ht.trans hs.1, hs.2.trans h1⟩).mono (Icc_subset_Icc ht h1)).sub
      ((hasDerivWithinAt_id s _).mul_const _)
  have hb : ∀ s ∈ Ico t (t + h), ‖F (α s) - 1 * F (α t)‖ ≤ K * M * h := fun s hs => by
    rw [Real.norm_eq_abs, one_mul]
    have h2 := ode_lip hM hα ht hs.1 (hs.2.le.trans h1)
    have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
    calc |F (α s) - F (α t)| ≤ K * |α s - α t| := hF _ _
      _ ≤ K * (M * (s - t)) := mul_le_mul_of_nonneg_left h2 hK
      _ ≤ K * (M * h) := by gcongr; linarith [hs.2]
      _ = K * M * h := by ring
  have hm := norm_image_sub_le_of_norm_deriv_le_segment' hd hb (t + h) ⟨by linarith, le_rfl⟩
  rw [Real.norm_eq_abs] at hm
  have e : α (t + h) - (t + h) * F (α t) - (α t - t * F (α t)) = α (t + h) - α t - h * F (α t) := by ring
  rw [e] at hm
  calc _ ≤ K * M * h * (t + h - t) := hm
    _ = K * M * h ^ 2 := by ring

/-- **Euler scheme vs ODE.** b_(l+1) = b_l + G(b_l)/L, α' = F(α) on [0, 1] with F K-Lipschitz and |F| ≤ M, and
    |G − F| ≤ δ along the scheme: |b_l − α(l/L)| ≤ e^K (|b₀ − α(0)| + δ + K M/L) for every l ≤ L. -/
theorem euler_ode {b : ℕ → ℝ} {G : ℝ → ℝ} {δ : ℝ} {L : ℕ} (hL : 0 < L) (hF : ∀ x y, |F x - F y| ≤ K * |x - y|)
    (hK : 0 ≤ K) (hM : ∀ x, |F x| ≤ M) (hα : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt α (F (α t)) (Icc 0 1) t)
    (hrec : ∀ l, b (l + 1) = b l + G (b l) / L) (hδ : 0 ≤ δ) (hGF : ∀ l < L, |G (b l) - F (b l)| ≤ δ) :
    ∀ l ≤ L, |b l - α (l / L)| ≤ Real.exp K * (|b 0 - α 0| + δ + K * M / L) := by
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  intro l hl
  have hstep : ∀ k < l, |b (k + 1) - α ((k + 1 : ℕ) / L)|
      ≤ (1 + K / L) * |b k - α (k / L)| + (δ / L + K * M / L ^ 2) := fun k hk => by
    have hkL : (k : ℝ) + 1 ≤ L := by exact_mod_cast (show k + 1 ≤ L by omega)
    have hτ := ode_step_err hF hK hM hα (t := k / L) (h := 1 / L) (by positivity) (by positivity)
      (by rw [← add_div]; exact (div_le_one hLr).2 hkL)
    have e1 : ((k + 1 : ℕ) : ℝ) / L = k / L + 1 / L := by push_cast; ring
    have e : b (k + 1) - α ((k + 1 : ℕ) / L) = (b k - α (k / L)) + (G (b k) - F (α (k / L))) / L
        - (α (k / L + 1 / L) - α (k / L) - 1 / L * F (α (k / L))) := by
      rw [hrec, e1]
      ring
    have hG : |G (b k) - F (α (k / L))| ≤ δ + K * |b k - α (k / L)| := by
      have := abs_sub_le (G (b k)) (F (b k)) (F (α (k / L)))
      linarith [hGF k (by omega), hF (b k) (α (k / L))]
    rw [e]
    have h1 := abs_sub (b k - α (k / L) + (G (b k) - F (α (k / L))) / L)
      (α (k / L + 1 / L) - α (k / L) - 1 / L * F (α (k / L)))
    have h2 := abs_add_le (b k - α (k / L)) ((G (b k) - F (α (k / L))) / L)
    rw [abs_div, abs_of_pos hLr] at h2
    have h3 : |G (b k) - F (α (k / L))| / L ≤ (δ + K * |b k - α (k / L)|) / L := by gcongr
    have h4 : K * M * (1 / L) ^ 2 = K * M / L ^ 2 := by ring
    have h5 : (δ + K * |b k - α (k / L)|) / L = δ / L + K / L * |b k - α (k / L)| := by ring
    nlinarith
  have hg := gronwall_var (a := fun k => |b k - α (k / L)|) (r := fun _ => K / L)
    (κ := fun _ => δ / L + K * M / L ^ 2) (fun _ => abs_nonneg _) (fun _ => by positivity) (fun _ => by positivity) l
    (fun k hk => by simpa using hstep k hk)
  simp only [sum_const, card_range, nsmul_eq_mul, CharP.cast_eq_zero, zero_div] at hg
  have hl' : (l : ℝ) ≤ L := by exact_mod_cast hl
  have h1 : Real.exp ((l : ℝ) * (K / L)) ≤ Real.exp K := Real.exp_le_exp.2 (by
    calc (l : ℝ) * (K / L) ≤ L * (K / L) := by gcongr
      _ = K := by field_simp)
  have h2 : (l : ℝ) * (δ / L + K * M / L ^ 2) ≤ δ + K * M / L := by
    calc (l : ℝ) * (δ / L + K * M / L ^ 2) ≤ L * (δ / L + K * M / L ^ 2) := by gcongr
      _ = δ + K * M / L := by field_simp
  refine hg.trans (mul_le_mul h1 (by linarith) (by positivity) (Real.exp_pos _).le)

/-- The autonomous ODE α' = F(α) with F Lipschitz and bounded has a solution on [0, 1] from every initial value
    (Picard–Lindelöf). -/
theorem ode_exists (hF : ∀ x y, |F x - F y| ≤ K * |x - y|) (hM : ∀ x, |F x| ≤ M) (x0 : ℝ) :
    ∃ α : ℝ → ℝ, α 0 = x0 ∧ ∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt α (F (α t)) (Icc 0 1) t := by
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  have hK0 : 0 ≤ K := by
    have := hF 1 0
    norm_num at this
    linarith [abs_nonneg (F 1 - F 0)]
  have hl : LipschitzWith K.toNNReal F := LipschitzWith.of_dist_le_mul fun x y => by
    simpa [Real.dist_eq, Real.coe_toNNReal _ hK0] using hF x y
  have hP : IsPicardLindelof (fun _ => F) (tmin := 0) (tmax := 1) ⟨0, by simp⟩ x0 M.toNNReal 0 M.toNNReal
      K.toNNReal :=
    IsPicardLindelof.of_time_independent (fun x _ => by rw [Real.norm_eq_abs, Real.coe_toNNReal _ hM0]; exact hM x)
      (hl.lipschitzOnWith) (by simp [Real.coe_toNNReal _ hM0])
  obtain ⟨α, h0, hα⟩ := hP.exists_eq_forall_mem_Icc_hasDerivWithinAt₀
  exact ⟨α, h0, hα⟩

end Euler

section Zbeta

/-! ### The zero-init-branch coefficient is an Euler scheme with an n-free Lipschitz field -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ ω : ℝ} {n : ℕ}

/-- κ_n is Lipschitz in β with constant A|γ|·A K·‖v‖ (K = 2|γ|/√ε), free of n. -/
lemma kap_lip (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (u v : Fin n → ℝ) (β β' : ℝ) :
    |kap act ε γ ω u v β - kap act ε γ ω u v β'|
      ≤ A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * nrm v * |β - β'| := by
  have e : kap act ε γ ω u v β - kap act ε γ ω u v β'
      = (∑ j, act (nz ε γ u j) * (act (nz ε γ (fun i => (1 - ω) * u i + β * v i) j)
        - act (nz ε γ (fun i => (1 - ω) * u i + β' * v i) j))) / n := by
    simp only [kap, crossN, ← sub_div, ← sum_sub_distrib, mul_sub]
  rw [e]
  refine (abs_avg_le _ _).trans ?_
  have h1 := nrm_branch_le0 (γ := γ) hε.le hb u
  have h2 := nrm_y_sub (γ := γ) hε hb (fun i => (1 - ω) * u i + β * v i) (fun i => (1 - ω) * u i + β' * v i)
  have e2 : (fun i => (1 - ω) * u i + β * v i - ((1 - ω) * u i + β' * v i)) = fun i => (β - β') * v i :=
    funext fun i => by ring
  rw [e2, nrm_smul] at h2
  have hA := hb.hA
  calc _ ≤ A * |γ| * (A * (2 * |γ| / Real.sqrt ε) * (|β - β'| * nrm v)) :=
        mul_le_mul h1 h2 (nrm_nonneg _) (by positivity)
    _ = _ := by ring

lemma abs_kap_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (u v : Fin n → ℝ) (β : ℝ) :
    |kap act ε γ ω u v β| ≤ (A * |γ|) ^ 2 :=
  (abs_avg_le _ _).trans (by
    rw [sq]
    exact mul_le_mul (nrm_branch_le0 hε.le hb _) (nrm_branch_le0 hε.le hb _) (nrm_nonneg _)
      (by have := hb.hA; positivity))

/-- At c = c₀/L, η_W = η₀L the coefficient recursion is the Euler step of β' = −c₀²η₀ ℓ'(⟨v, u⟩_n) κ_n(β). -/
lemma zbeta_succ_euler {L : ℕ} (hL : 0 < L) (c0 ηu η0 : ℝ) (u v : Fin n → ℝ) (l : ℕ) :
    zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v (l + 1) = zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l
      + -(c0 ^ 2 * η0 * dl (crossN v u)) * kap act ε γ ω u v (zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l) / L := by
  have hLr : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
  rw [zbeta]
  field_simp
  ring

/-- **Euler → ODE for the zero-init-branch coefficient** (deterministic, uniform in n): at c = c₀/L, η_W = η₀L the
    solution β of β' = −c₀²η₀ ℓ'(⟨v, u⟩_n) κ_n(β), β(0) = β₀ = −η_u ℓ'(⟨v, u⟩_n), exists, and
    |β_l − β(l/L)| ≤ C/L for every l ≤ L, C depending on c₀, η₀, A, γ, ε, B_ℓ, V only. -/
theorem zbeta_ode (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (c0 ηu η0 V : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → ∀ u v : Fin n → ℝ, nrm v ≤ V →
      ∃ β : ℝ → ℝ, β 0 = zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v 0 ∧
        (∀ t ∈ Icc (0 : ℝ) 1, HasDerivWithinAt β (-(c0 ^ 2 * η0 * dl (crossN v u)) * kap act ε γ ω u v (β t))
          (Icc 0 1) t) ∧
        ∀ l ≤ L, |zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l - β (l / L)| ≤ C / L := by
  have hA := hb.hA
  have hBl := hb.hBl
  set K := c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * max V 0)
  set M := c0 ^ 2 * |η0| * Bl * (A * |γ|) ^ 2
  have hK : 0 ≤ K := by positivity
  refine ⟨Real.exp K * (K * M), by positivity, fun L n hL u v hv => ?_⟩
  set a := -(c0 ^ 2 * η0 * dl (crossN v u))
  have ha : |a| ≤ c0 ^ 2 * |η0| * Bl := by
    rw [abs_neg, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg c0)]
    exact mul_le_mul_of_nonneg_left (hb.bddl _) (by positivity)
  have hF : ∀ x y, |a * kap act ε γ ω u v x - a * kap act ε γ ω u v y| ≤ K * |x - y| := fun x y => by
    rw [← mul_sub, abs_mul]
    have h1 := kap_lip (ω := ω) (γ := γ) hε hb u v x y
    have hv' : nrm v ≤ max V 0 := hv.trans (le_max_left _ _)
    calc |a| * |kap act ε γ ω u v x - kap act ε γ ω u v y|
        ≤ c0 ^ 2 * |η0| * Bl * (A * |γ| * (A * (2 * |γ| / Real.sqrt ε)) * max V 0 * |x - y|) :=
          mul_le_mul ha (h1.trans (by gcongr)) (abs_nonneg _) (by positivity)
      _ = K * |x - y| := by ring
  have hM : ∀ x, |a * kap act ε γ ω u v x| ≤ M := fun x => by
    rw [abs_mul]
    exact mul_le_mul ha (abs_kap_le hε hb u v x) (abs_nonneg _) (by positivity)
  obtain ⟨β, h0, hβ⟩ := ode_exists hF hM (zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v 0)
  refine ⟨β, h0, hβ, fun l hl => ?_⟩
  have h := euler_ode hL hF hK hM hβ (b := zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v)
    (G := fun x => a * kap act ε γ ω u v x) (δ := 0)
    (fun l => by rw [zbeta_succ_euler hL]) le_rfl (fun _ _ => by simp) l hl
  rw [h0, sub_self, abs_zero, zero_add, zero_add] at h
  refine h.trans (le_of_eq ?_)
  ring

end Zbeta

section LLN

/-! ### The width LLN for iid Gaussian rows -/

/-- n iid rows (u_i, v_i) ~ N(0, I₂). -/
abbrev rowLaw (n : ℕ) : Measure (Fin n → Fin 2 → ℝ) := Measure.pi fun _ => stdG (Fin 2)

variable {n : ℕ}

lemma integral_row_apply {h : (Fin 2 → ℝ) → ℝ} (hh : AEStronglyMeasurable h (stdG (Fin 2))) (i : Fin n) :
    ∫ X, h (X i) ∂rowLaw n = ∫ g, h g ∂stdG (Fin 2) := by
  have hm := measurePreserving_eval (fun _ : Fin n => stdG (Fin 2)) i
  rw [← hm.map_eq, integral_map hm.measurable.aemeasurable (by rw [hm.map_eq]; exact hh)]

lemma memLp_row {h : (Fin 2 → ℝ) → ℝ} (hh : MemLp h 2 (stdG (Fin 2))) (i : Fin n) :
    MemLp (fun X : Fin n → Fin 2 → ℝ => h (X i)) 2 (rowLaw n) :=
  hh.comp_measurePreserving (measurePreserving_eval _ i)

/-- **L² LLN for row averages:** E[(avg_i h(row_i) − E h)²] ≤ E[h²]/n. -/
theorem lln_L2 (hn : 0 < n) {h : (Fin 2 → ℝ) → ℝ} (hh : MemLp h 2 (stdG (Fin 2))) :
    ∫ X, ((∑ i, h (X i)) / n - ∫ g, h g ∂stdG (Fin 2)) ^ 2 ∂rowLaw n ≤ (∫ g, h g ^ 2 ∂stdG (Fin 2)) / n := by
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  set S : (Fin n → Fin 2 → ℝ) → ℝ := ∑ i, fun X => h (X i) with hS
  have hSapp : ∀ X, S X = ∑ i, h (X i) := fun X => by simp [hS, Finset.sum_apply]
  have hi : ∀ i : Fin n, Integrable (fun X : Fin n → Fin 2 → ℝ => h (X i)) (rowLaw n) := fun i =>
    (memLp_row hh i).integrable one_le_two
  have hint := integral_row_apply (n := n) hh.aestronglyMeasurable
  have hE : ∫ X, S X ∂rowLaw n = n * ∫ g, h g ∂stdG (Fin 2) := by
    simp_rw [hSapp]
    rw [integral_finsetSum _ fun i _ => hi i]
    simp [hint]
  have hSm : AEMeasurable S (rowLaw n) := by
    rw [hS]
    exact Finset.aemeasurable_sum _ fun i _ => (hi i).aemeasurable
  have hvar := variance_sum_pi (μ := fun _ : Fin n => stdG (Fin 2)) (X := fun _ => h) (fun _ => hh)
  rw [← hS, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hvar
  have e : ∀ X, ((∑ i, h (X i)) / n - ∫ g, h g ∂stdG (Fin 2)) ^ 2 = (S X - ∫ Y, S Y ∂rowLaw n) ^ 2 / n ^ 2 :=
    fun X => by
      rw [hSapp, hE]
      field_simp
  simp_rw [e]
  rw [integral_div, ← variance_eq_integral hSm, hvar]
  have h2 := variance_le_expectation_sq (μ := stdG (Fin 2)) hh.aestronglyMeasurable
  simp only [Pi.pow_apply] at h2
  rw [div_le_div_iff₀ (by positivity) hnr]
  have : (n : ℝ) * Var[h; stdG (Fin 2)] * n ≤ (∫ g, h g ^ 2 ∂stdG (Fin 2)) * n ^ 2 := by
    rw [mul_assoc, mul_comm (Var[h; stdG (Fin 2)]), ← mul_assoc, ← sq]
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right h2 (by positivity)
  exact this

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Cauchy–Schwarz in L²(μ) for scalars (`integral_crossN_le` at width 1). -/
lemma integral_mul_le_sqrt {f g : Ω → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ ω, f ω * g ω ∂μ ≤ Real.sqrt (∫ ω, f ω ^ 2 ∂μ) * Real.sqrt (∫ ω, g ω ^ 2 ∂μ) := by
  have h0f : 0 ≤ ∫ ω, f ω ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  have h0g : 0 ≤ ∫ ω, g ω ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  have h := integral_crossN_le (n := 1) (X := fun ω _ => f ω) (Y := fun ω _ => g ω) (fun _ => hf) (fun _ => hg)
    (Real.sqrt_nonneg (∫ ω, f ω ^ 2 ∂μ)) (Real.sqrt_nonneg (∫ ω, g ω ^ 2 ∂μ))
    (by rw [Real.sq_sqrt h0f]; simp [Programs.Stab.ms]) (by rw [Real.sq_sqrt h0g]; simp [Programs.Stab.ms])
  simpa [crossN] using h

lemma integral_abs_le_sqrt [IsProbabilityMeasure μ] {f : Ω → ℝ} (hf : MemLp f 2 μ) :
    ∫ ω, |f ω| ∂μ ≤ Real.sqrt (∫ ω, f ω ^ 2 ∂μ) := by
  have h := integral_mul_le_sqrt (f := fun ω => |f ω|) hf.abs (memLp_const (μ := μ) (p := 2) (1 : ℝ))
  simp only [mul_one, sq_abs, one_pow, integral_const, probReal_univ, one_smul, Real.sqrt_one] at h
  exact h

/-- The L¹ form of `lln_L2`: E|avg_i h(row_i) − E h| ≤ √(E h²)/√n. -/
theorem lln_L1 (hn : 0 < n) {h : (Fin 2 → ℝ) → ℝ} (hh : MemLp h 2 (stdG (Fin 2))) :
    ∫ X, |(∑ i, h (X i)) / n - ∫ g, h g ∂stdG (Fin 2)| ∂rowLaw n
      ≤ Real.sqrt (∫ g, h g ^ 2 ∂stdG (Fin 2)) / Real.sqrt n := by
  have hs : MemLp (fun X : Fin n → Fin 2 → ℝ => ∑ i, h (X i)) 2 (rowLaw n) :=
    memLp_finsetSum _ fun i _ => memLp_row hh i
  have e : (fun X : Fin n → Fin 2 → ℝ => (∑ i, h (X i)) / n - ∫ g, h g ∂stdG (Fin 2))
      = fun X => (n : ℝ)⁻¹ * ∑ i, h (X i) - ∫ g, h g ∂stdG (Fin 2) := funext fun X => by rw [div_eq_inv_mul]
  have hm : MemLp (fun X : Fin n → Fin 2 → ℝ => (∑ i, h (X i)) / n - ∫ g, h g ∂stdG (Fin 2)) 2 (rowLaw n) :=
    e ▸ (hs.const_mul _).sub (memLp_const _)
  refine (integral_abs_le_sqrt hm).trans ?_
  rw [← Real.sqrt_div' _ (Nat.cast_nonneg n)]
  exact Real.sqrt_le_sqrt (lln_L2 hn hh)

end LLN

section KapLLN

/-! ### κ_n(β) → κ(β) at a fixed β -/

variable {act dact dl : ℝ → ℝ} {A Bd Bl ε γ : ℝ} {n : ℕ}

/-- κ(β) = E[act(γ g₁/√(1 + ε)) act(γ((1 − ω)g₁ + βg₂)/√((1 − ω)² + β² + ε))], (g₁, g₂) ~ N(0, I₂). -/
def kapLim (act : ℝ → ℝ) (ε γ ω β : ℝ) : ℝ :=
  ∫ g, act (γ / Real.sqrt (1 + ε) * g 0) * act (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1))
    ∂stdG (Fin 2)

/-- The executed norm against its limit scale: ‖act(nz x) − act(γ x/√(a + ε))‖ ≤ A|γ| |ms x − a|/(a + ε). -/
lemma nrm_act_hat_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (x : Fin n → ℝ) {a : ℝ} (ha : 0 ≤ a) :
    nrm (fun j => act (nz ε γ x j) - act (γ / Real.sqrt (a + ε) * x j))
      ≤ A * |γ| * |Programs.Stab.ms x - a| / (a + ε) := by
  have hA := hb.hA
  have hs := Real.sqrt_pos.2 (by linarith : 0 < a + ε)
  have hss : Real.sqrt (a + ε) ^ 2 = a + ε := Real.sq_sqrt (by linarith)
  have hr := rr_pos hε x
  have h1 := nrm_act_sub_le hb (nz ε γ x) (fun j => γ / Real.sqrt (a + ε) * x j)
  have e : (fun j => nz ε γ x j - γ / Real.sqrt (a + ε) * x j) = fun j => (γ / rr ε x - γ / Real.sqrt (a + ε)) * x j :=
    funext fun j => by rw [nz_apply]; ring
  rw [e, nrm_smul] at h1
  have hd : |rr ε x - Real.sqrt (a + ε)| ≤ |Programs.Stab.ms x - a| / Real.sqrt (a + ε) := by
    have e2 : (rr ε x - Real.sqrt (a + ε)) * (rr ε x + Real.sqrt (a + ε)) = Programs.Stab.ms x - a := by
      have := rr_sq hε x
      nlinarith
    rw [le_div_iff₀ hs]
    calc |rr ε x - Real.sqrt (a + ε)| * Real.sqrt (a + ε)
        ≤ |rr ε x - Real.sqrt (a + ε)| * (rr ε x + Real.sqrt (a + ε)) := by gcongr; linarith
      _ = |Programs.Stab.ms x - a| := by rw [← e2, abs_mul, abs_of_pos (by linarith : 0 < rr ε x + Real.sqrt (a + ε))]
  have hc : |γ / rr ε x - γ / Real.sqrt (a + ε)| * nrm x ≤ |γ| * |Programs.Stab.ms x - a| / (a + ε) := by
    have e3 : γ / rr ε x - γ / Real.sqrt (a + ε) = γ * (Real.sqrt (a + ε) - rr ε x) / (rr ε x * Real.sqrt (a + ε)) := by
      field_simp
    rw [e3, abs_div, abs_mul, abs_of_pos (mul_pos hr hs), abs_sub_comm]
    have hx := nrm_le_rr hε x
    calc |γ| * |rr ε x - Real.sqrt (a + ε)| / (rr ε x * Real.sqrt (a + ε)) * nrm x
        ≤ |γ| * |rr ε x - Real.sqrt (a + ε)| / (rr ε x * Real.sqrt (a + ε)) * rr ε x := by gcongr
      _ = |γ| * |rr ε x - Real.sqrt (a + ε)| / Real.sqrt (a + ε) := by field_simp
      _ ≤ |γ| * (|Programs.Stab.ms x - a| / Real.sqrt (a + ε)) / Real.sqrt (a + ε) := by gcongr
      _ = |γ| * |Programs.Stab.ms x - a| / Real.sqrt (a + ε) ^ 2 := by ring
      _ = |γ| * |Programs.Stab.ms x - a| / (a + ε) := by rw [hss]
  calc _ ≤ A * (|γ / rr ε x - γ / Real.sqrt (a + ε)| * nrm x) := h1
    _ ≤ A * (|γ| * |Programs.Stab.ms x - a| / (a + ε)) := mul_le_mul_of_nonneg_left hc hA
    _ = _ := by ring

/-- Pathwise: κ_n(β) is within (A|γ|)²|ms u − 1|/(1 + ε) + (A|γ|)² ‖u‖ |ms w − m|/(√(1 + ε)(m + ε)) of the row average with
    the limit scales (w = (1 − ω)u + βv, m = (1 − ω)² + β²). -/
lemma kap_hat_le (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (ω : ℝ) (u v : Fin n → ℝ) (β : ℝ) :
    |kap act ε γ ω u v β - crossN (fun j => act (γ / Real.sqrt (1 + ε) * u j))
        (fun j => act (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * u j + β * v j)))|
      ≤ (A * |γ|) ^ 2 / (1 + ε) * |Programs.Stab.ms u - 1|
        + (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * ((1 - ω) ^ 2 + β ^ 2 + ε)) * (nrm u
          * |Programs.Stab.ms (fun i => (1 - ω) * u i + β * v i) - ((1 - ω) ^ 2 + β ^ 2)|) := by
  have hA := hb.hA
  set w : Fin n → ℝ := fun i => (1 - ω) * u i + β * v i
  set m := (1 - ω) ^ 2 + β ^ 2
  have hm : 0 ≤ m := by positivity
  set a : Fin n → ℝ := fun j => act (nz ε γ u j)
  set b : Fin n → ℝ := fun j => act (nz ε γ w j)
  set ah : Fin n → ℝ := fun j => act (γ / Real.sqrt (1 + ε) * u j)
  set bh : Fin n → ℝ := fun j => act (γ / Real.sqrt (m + ε) * w j)
  have hsu := Real.sqrt_pos.2 (by linarith : 0 < 1 + ε)
  have e : kap act ε γ ω u v β - crossN ah bh
      = (∑ j, (a j - ah j) * b j) / n + (∑ j, ah j * (b j - bh j)) / n := by
    simp only [kap, crossN, a, b, ah, bh, w, m, ← add_div, ← sub_div, ← sum_add_distrib, ← sum_sub_distrib]
    congr 1
    exact sum_congr rfl fun j _ => by ring
  have h1 : nrm (fun j => a j - ah j) ≤ A * |γ| * |Programs.Stab.ms u - 1| / (1 + ε) :=
    nrm_act_hat_le hε hb u zero_le_one
  have h2 : nrm (fun j => b j - bh j) ≤ A * |γ| * |Programs.Stab.ms w - m| / (m + ε) := nrm_act_hat_le hε hb w hm
  have h3 : nrm b ≤ A * |γ| := nrm_branch_le0 hε.le hb w
  have h4 : nrm ah ≤ A * (|γ| / Real.sqrt (1 + ε) * nrm u) := by
    refine (nrm_act_le hb _).trans (mul_le_mul_of_nonneg_left (le_of_eq ?_) hA)
    rw [nrm_smul, abs_div, abs_of_pos hsu]
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ((abs_avg_le _ _).trans ?_) ((abs_avg_le _ _).trans ?_))
  · calc nrm (fun j => a j - ah j) * nrm b ≤ A * |γ| * |Programs.Stab.ms u - 1| / (1 + ε) * (A * |γ|) :=
          mul_le_mul h1 h3 (nrm_nonneg _) (by positivity)
      _ = _ := by ring
  · calc nrm ah * nrm (fun j => b j - bh j)
        ≤ A * (|γ| / Real.sqrt (1 + ε) * nrm u) * (A * |γ| * |Programs.Stab.ms w - m| / (m + ε)) :=
          mul_le_mul h4 h2 (nrm_nonneg _) (by have := nrm_nonneg u; positivity)
      _ = _ := by field_simp

lemma memLp_coord_sq (a : Fin 2) : MemLp (fun g : Fin 2 → ℝ => g a ^ 2) 2 (stdG (Fin 2)) := by
  rw [memLp_two_iff_integrable_sq ((measurable_pi_apply a).pow_const 2).aestronglyMeasurable]
  have h := ((memLp_id_gaussianReal (μ := 0) (v := 1) 4).comp_measurePreserving
    (measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) a)).integrable_norm_pow (by norm_num : (4 : ℕ) ≠ 0)
  refine h.congr (ae_of_all _ fun g => ?_)
  simp only [Function.comp_apply, id, Function.eval, Real.norm_eq_abs]
  rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs]

lemma abs_act_le (hb : Bounds act dact dl A Bd Bl) (t : ℝ) : |act t| ≤ A * |t| := by
  have := hb.lipA t 0
  rwa [hb.act0, sub_zero, sub_zero] at this

/-- E g⁴ for g ~ N(0, 1). -/
def gm4 : ℝ := ∫ x, x ^ 4 ∂gaussianReal 0 1

lemma integrable_coord_four (a : Fin 2) : Integrable (fun g : Fin 2 → ℝ => g a ^ 4) (stdG (Fin 2)) := by
  have h := (memLp_coord_sq a).integrable_sq
  refine h.congr (ae_of_all _ fun g => ?_)
  simp only
  ring

lemma integral_coord_four (a : Fin 2) : ∫ g : Fin 2 → ℝ, g a ^ 4 ∂stdG (Fin 2) = gm4 := by
  have hm := measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) a
  rw [gm4, ← hm.map_eq, integral_map hm.measurable.aemeasurable (by fun_prop)]
  rfl

lemma gm4_nonneg : 0 ≤ gm4 := integral_nonneg fun x => by positivity

/-- The limit integrand is dominated by (A|γ|)²/√(1 + ε) · |g₁|(|g₁| + |g₂|), uniformly in β. -/
lemma abs_kint_le (hb : Bounds act dact dl A Bd Bl) (hε : 0 < ε) (ω β : ℝ) (g : Fin 2 → ℝ) :
    |act (γ / Real.sqrt (1 + ε) * g 0) * act (γ / Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε) * ((1 - ω) * g 0 + β * g 1))|
      ≤ (A * |γ|) ^ 2 / Real.sqrt (1 + ε) * (|g 0| * (|g 0| + |g 1|)) := by
  have hA := hb.hA
  have hsu : 0 < Real.sqrt (1 + ε) := Real.sqrt_pos.2 (by linarith)
  set sw := Real.sqrt ((1 - ω) ^ 2 + β ^ 2 + ε)
  have hsw : 0 < sw := Real.sqrt_pos.2 (by positivity)
  have h1 : |1 - ω| ≤ sw := Real.abs_le_sqrt (by nlinarith [sq_nonneg β])
  have h2 : |β| ≤ sw := Real.abs_le_sqrt (by nlinarith [sq_nonneg (1 - ω)])
  have hw : |γ / sw * ((1 - ω) * g 0 + β * g 1)| ≤ |γ| * (|g 0| + |g 1|) := by
    rw [abs_mul, abs_div, abs_of_pos hsw, div_mul_eq_mul_div, div_le_iff₀ hsw]
    have := abs_add_le ((1 - ω) * g 0) (β * g 1)
    rw [abs_mul, abs_mul] at this
    have h3 : |1 - ω| * |g 0| + |β| * |g 1| ≤ sw * (|g 0| + |g 1|) := by
      nlinarith [abs_nonneg (g 0), abs_nonneg (g 1)]
    calc |γ| * |(1 - ω) * g 0 + β * g 1| ≤ |γ| * (sw * (|g 0| + |g 1|)) := by gcongr; linarith
      _ = _ := by ring
  rw [abs_mul]
  have t1 := abs_act_le hb (γ / Real.sqrt (1 + ε) * g 0)
  have t2 := (abs_act_le hb (γ / sw * ((1 - ω) * g 0 + β * g 1))).trans (mul_le_mul_of_nonneg_left hw hA)
  rw [abs_mul, abs_div, abs_of_pos hsu] at t1
  calc _ ≤ A * (|γ| / Real.sqrt (1 + ε) * |g 0|) * (A * (|γ| * (|g 0| + |g 1|))) :=
        mul_le_mul t1 t2 (abs_nonneg _) (by positivity)
    _ = _ := by ring

/-- The explicit constant of `kap_L1`, uniform in β and ω (bounded as ε → 0). -/
def kapC (A ε γ : ℝ) : ℝ :=
  (A * |γ|) ^ 2 * Real.sqrt gm4 * (1 / (1 + ε) + (Real.sqrt 8 + 2) / Real.sqrt (1 + ε))

/-- The ms-of-w term of `kap_L1` is uniform in β: (A|γ|)²/(√(1+ε)(m + ε)) · √(8((1−ω)⁴ + β⁴) E g⁴)
    ≤ (A|γ|)² √8 √(E g⁴)/√(1+ε), m = (1 − ω)² + β². -/
lemma kap_c2_le (hε : 0 < ε) (ω β A γ : ℝ) {I : ℝ} (hI : I ≤ 8 * ((1 - ω) ^ 4 + β ^ 4) * gm4) :
    (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * ((1 - ω) ^ 2 + β ^ 2 + ε)) * Real.sqrt I
      ≤ (A * |γ|) ^ 2 * Real.sqrt 8 / Real.sqrt (1 + ε) * Real.sqrt gm4 := by
  set m := (1 - ω) ^ 2 + β ^ 2
  have hm : 0 ≤ m := by positivity
  have hsu : 0 < Real.sqrt (1 + ε) := Real.sqrt_pos.2 (by linarith)
  have hq : 8 * ((1 - ω) ^ 4 + β ^ 4) * gm4 ≤ (Real.sqrt 8 * m * Real.sqrt gm4) ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt gm4_nonneg]
    have : (1 - ω) ^ 4 + β ^ 4 ≤ m ^ 2 := by simp only [m]; nlinarith [sq_nonneg (1 - ω), sq_nonneg β]
    have := gm4_nonneg
    nlinarith
  have h1 : Real.sqrt I ≤ Real.sqrt 8 * m * Real.sqrt gm4 :=
    (Real.sqrt_le_sqrt (hI.trans hq)).trans_eq (Real.sqrt_sq (by positivity))
  have hme : m / (m + ε) ≤ 1 := (div_le_one (by linarith)).2 (by linarith)
  calc _ ≤ (A * |γ|) ^ 2 / (Real.sqrt (1 + ε) * (m + ε)) * (Real.sqrt 8 * m * Real.sqrt gm4) := by gcongr
    _ = (A * |γ|) ^ 2 * Real.sqrt 8 / Real.sqrt (1 + ε) * Real.sqrt gm4 * (m / (m + ε)) := by
        field_simp
    _ ≤ (A * |γ|) ^ 2 * Real.sqrt 8 / Real.sqrt (1 + ε) * Real.sqrt gm4 * 1 := by gcongr
    _ = _ := mul_one _

/-- **κ_n(β) → κ(β) in L¹ at rate n^-1/2** (rows (u_i, v_i) iid N(0, I₂), fixed β, every n). -/
theorem kap_L1 (hε : 0 < ε) (hb : Bounds act dact dl A Bd Bl) (ω β : ℝ) (hn : 0 < n) :
    ∫ X, |kap act ε γ ω (fun i => X i 0) (fun i => X i 1) β - kapLim act ε γ ω β| ∂rowLaw n
      ≤ kapC A ε γ / Real.sqrt n := by
  have hA := hb.hA
  set m := (1 - ω) ^ 2 + β ^ 2
  have hm : 0 ≤ m := by positivity
  set su := Real.sqrt (1 + ε)
  set sw := Real.sqrt (m + ε)
  have hsu : 0 < su := Real.sqrt_pos.2 (by linarith)
  have hsw : 0 < sw := Real.sqrt_pos.2 (by linarith)
  set h1 : (Fin 2 → ℝ) → ℝ := fun g => g 0 ^ 2
  set h2 : (Fin 2 → ℝ) → ℝ := fun g => ((1 - ω) * g 0 + β * g 1) ^ 2
  set φ : (Fin 2 → ℝ) → ℝ := fun g => act (γ / su * g 0) * act (γ / sw * ((1 - ω) * g 0 + β * g 1))
  set c1 := (A * |γ|) ^ 2 / (1 + ε)
  set c2 := (A * |γ|) ^ 2 / (su * (m + ε))
  have hm1 : MemLp h1 2 (stdG (Fin 2)) := memLp_coord_sq 0
  have hmg : MemLp (fun g : Fin 2 → ℝ => 2 * (1 - ω) ^ 2 * g 0 ^ 2 + 2 * β ^ 2 * g 1 ^ 2) 2 (stdG (Fin 2)) :=
    ((memLp_coord_sq 0).const_mul _).add ((memLp_coord_sq 1).const_mul _)
  have hmeas2 : Measurable h2 :=
    ((measurable_const.mul (measurable_pi_apply 0)).add (measurable_const.mul (measurable_pi_apply 1))).pow_const 2
  have hm2 : MemLp h2 2 (stdG (Fin 2)) := hmg.mono hmeas2.aestronglyMeasurable (ae_of_all _ fun g => by
    simp only [h2, Real.norm_eq_abs]
    rw [abs_of_nonneg (sq_nonneg _), abs_of_nonneg (by positivity)]
    nlinarith [sq_nonneg ((1 - ω) * g 0 - β * g 1)])
  have hmφ : MemLp φ 2 (stdG (Fin 2)) := by
    refine ((hm1.add hm2).const_mul (A * |γ| / su * (A * |γ| / sw))).mono ?_ (ae_of_all _ fun g => ?_)
    · exact ((measurable_act hb).comp (measurable_const.mul (measurable_pi_apply 0))).mul
        ((measurable_act hb).comp (measurable_const.mul ((measurable_const.mul (measurable_pi_apply 0)).add
          (measurable_const.mul (measurable_pi_apply 1))))) |>.aestronglyMeasurable
    · simp only [φ, h1, h2, Real.norm_eq_abs, Pi.add_apply]
      have t1 := abs_act_le hb (γ / su * g 0)
      have t2 := abs_act_le hb (γ / sw * ((1 - ω) * g 0 + β * g 1))
      rw [abs_mul, abs_div, abs_of_pos hsu] at t1
      rw [abs_mul, abs_div, abs_of_pos hsw] at t2
      have hc : 0 ≤ A * |γ| / su * (A * |γ| / sw) := by positivity
      have t3 : |g 0| * |(1 - ω) * g 0 + β * g 1| ≤ g 0 ^ 2 + ((1 - ω) * g 0 + β * g 1) ^ 2 := by
        nlinarith [sq_nonneg (|g 0| - |(1 - ω) * g 0 + β * g 1|), sq_abs (g 0), sq_abs ((1 - ω) * g 0 + β * g 1)]
      calc |act (γ / su * g 0) * act (γ / sw * ((1 - ω) * g 0 + β * g 1))|
          = |act (γ / su * g 0)| * |act (γ / sw * ((1 - ω) * g 0 + β * g 1))| := abs_mul _ _
        _ ≤ (A * (|γ| / su * |g 0|)) * (A * (|γ| / sw * |(1 - ω) * g 0 + β * g 1|)) :=
            mul_le_mul t1 t2 (abs_nonneg _) (by positivity)
        _ = A * |γ| / su * (A * |γ| / sw) * (|g 0| * |(1 - ω) * g 0 + β * g 1|) := by ring
        _ ≤ A * |γ| / su * (A * |γ| / sw) * (g 0 ^ 2 + ((1 - ω) * g 0 + β * g 1) ^ 2) :=
            mul_le_mul_of_nonneg_left t3 hc
        _ = _ := (abs_of_nonneg (mul_nonneg hc (by positivity))).symm
  have hE1 : ∫ g, h1 g ∂stdG (Fin 2) = 1 := integral_coord_sq 0
  have hE2 : ∫ g, h2 g ∂stdG (Fin 2) = m := by
    have hc0 := (Programs.memLp_coord (A := Fin 2) 0)
    have hc1 := (Programs.memLp_coord (A := Fin 2) 1)
    have e : ∀ g : Fin 2 → ℝ, h2 g = (1 - ω) ^ 2 * g 0 ^ 2 + (2 * (1 - ω) * β * (g 0 * g 1) + β ^ 2 * g 1 ^ 2) :=
      fun g => by simp only [h2]; ring
    simp_rw [e]
    have j1 : Integrable (fun g : Fin 2 → ℝ => (1 - ω) ^ 2 * g 0 ^ 2) (stdG (Fin 2)) := hc0.integrable_sq.const_mul _
    have j2 : Integrable (fun g : Fin 2 → ℝ => 2 * (1 - ω) * β * (g 0 * g 1)) (stdG (Fin 2)) :=
      (hc0.integrable_mul hc1).const_mul _
    have j3 : Integrable (fun g : Fin 2 → ℝ => β ^ 2 * g 1 ^ 2) (stdG (Fin 2)) := hc1.integrable_sq.const_mul _
    have j23 : Integrable (fun g : Fin 2 → ℝ => 2 * (1 - ω) * β * (g 0 * g 1) + β ^ 2 * g 1 ^ 2) (stdG (Fin 2)) :=
      j2.add j3
    rw [integral_add j1 j23, integral_add j2 j3, integral_const_mul, integral_const_mul, integral_const_mul,
      integral_coord_sq, integral_coord_sq, integral_coord_mul (S := {1}) (by decide)
        (fun w w' h => h 1 rfl) (measurable_pi_apply 1)]
    ring
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  -- the three row averages
  have hav : ∀ {h : (Fin 2 → ℝ) → ℝ}, MemLp h 2 (stdG (Fin 2)) → ∀ c : ℝ,
      MemLp (fun X : Fin n → Fin 2 → ℝ => (∑ i, h (X i)) / n - c) 2 (rowLaw n) := fun {h} hh c => by
    have hs : MemLp (fun X : Fin n → Fin 2 → ℝ => ∑ i, h (X i)) 2 (rowLaw n) :=
      memLp_finsetSum _ fun i _ => memLp_row hh i
    have e : (fun X : Fin n → Fin 2 → ℝ => (∑ i, h (X i)) / n - c) = fun X => (n : ℝ)⁻¹ * ∑ i, h (X i) - c :=
      funext fun X => by rw [div_eq_inv_mul]
    exact e ▸ (hs.const_mul _).sub (memLp_const _)
  have hmu : MemLp (fun X : Fin n → Fin 2 → ℝ => nrm (fun i => X i 0)) 2 (rowLaw n) := by
    refine (memLp_two_iff_integrable_sq (measurable_nrm fun i => (measurable_pi_apply (0 : Fin 2)).comp
      (measurable_pi_apply i)).aestronglyMeasurable).2 ?_
    simp_rw [nrm_sq]
    have := (hav hm1 0).integrable one_le_two
    simpa [Programs.Stab.ms, h1] using this
  have hEu : ∫ X, nrm (fun i => X i 0) ^ 2 ∂rowLaw n = 1 := by
    simp_rw [nrm_sq]
    show ∫ X, (∑ i, h1 (X i)) / n ∂rowLaw n = 1
    rw [integral_div, integral_finsetSum _ fun i _ => (memLp_row hm1 i).integrable one_le_two]
    simp_rw [integral_row_apply (n := n) hm1.aestronglyMeasurable, hE1]
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    field_simp
  have hpw : ∀ X : Fin n → Fin 2 → ℝ, |kap act ε γ ω (fun i => X i 0) (fun i => X i 1) β - kapLim act ε γ ω β|
      ≤ c1 * |(∑ i, h1 (X i)) / n - ∫ g, h1 g ∂stdG (Fin 2)|
        + c2 * (nrm (fun i => X i 0) * |(∑ i, h2 (X i)) / n - ∫ g, h2 g ∂stdG (Fin 2)|)
        + |(∑ i, φ (X i)) / n - ∫ g, φ g ∂stdG (Fin 2)| := fun X => by
    have h := kap_hat_le (γ := γ) hε hb ω (fun i => X i 0) (fun i => X i 1) β
    rw [hE1, hE2]
    have e : kapLim act ε γ ω β = ∫ g, φ g ∂stdG (Fin 2) := rfl
    rw [e]
    have := abs_sub_le (kap act ε γ ω (fun i => X i 0) (fun i => X i 1) β)
      ((∑ i, φ (X i)) / n) (∫ g, φ g ∂stdG (Fin 2))
    exact this.trans (add_le_add h le_rfl)
  have i1 : Integrable (fun X : Fin n → Fin 2 → ℝ => c1 * |(∑ i, h1 (X i)) / n - ∫ g, h1 g ∂stdG (Fin 2)|)
      (rowLaw n) := ((hav hm1 (∫ g, h1 g ∂stdG (Fin 2))).integrable one_le_two).abs.const_mul c1
  have i2 : Integrable (fun X : Fin n → Fin 2 → ℝ => c2 * (nrm (fun i => X i 0)
      * |(∑ i, h2 (X i)) / n - ∫ g, h2 g ∂stdG (Fin 2)|)) (rowLaw n) :=
    (hmu.integrable_mul (hav hm2 (∫ g, h2 g ∂stdG (Fin 2))).abs).const_mul c2
  have i3 : Integrable (fun X : Fin n → Fin 2 → ℝ => |(∑ i, φ (X i)) / n - ∫ g, φ g ∂stdG (Fin 2)|) (rowLaw n) :=
    ((hav hmφ (∫ g, φ g ∂stdG (Fin 2))).integrable one_le_two).abs
  have i12 : Integrable (fun X : Fin n → Fin 2 → ℝ => c1 * |(∑ i, h1 (X i)) / n - ∫ g, h1 g ∂stdG (Fin 2)|
      + c2 * (nrm (fun i => X i 0) * |(∑ i, h2 (X i)) / n - ∫ g, h2 g ∂stdG (Fin 2)|)) (rowLaw n) := i1.add i2
  have i123 : Integrable (fun X : Fin n → Fin 2 → ℝ => c1 * |(∑ i, h1 (X i)) / n - ∫ g, h1 g ∂stdG (Fin 2)|
      + c2 * (nrm (fun i => X i 0) * |(∑ i, h2 (X i)) / n - ∫ g, h2 g ∂stdG (Fin 2)|)
      + |(∑ i, φ (X i)) / n - ∫ g, φ g ∂stdG (Fin 2)|) (rowLaw n) := i12.add i3
  refine (integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _) i123 (ae_of_all _ hpw)).trans ?_
  rw [integral_add i12 i3, integral_add i1 i2, integral_const_mul, integral_const_mul]
  have l1 := lln_L1 hn hm1
  have l3 := lln_L1 hn hmφ
  have l2 : ∫ X, nrm (fun i => X i 0) * |(∑ i, h2 (X i)) / n - ∫ g, h2 g ∂stdG (Fin 2)| ∂rowLaw n
      ≤ Real.sqrt (∫ g, h2 g ^ 2 ∂stdG (Fin 2)) / Real.sqrt n := by
    refine (integral_mul_le_sqrt hmu (hav hm2 _).abs).trans ?_
    rw [hEu, Real.sqrt_one, one_mul, ← Real.sqrt_div' _ (Nat.cast_nonneg n)]
    simp only [Pi.abs_apply, sq_abs]
    exact Real.sqrt_le_sqrt (lln_L2 hn hm2)
  have hc1 : 0 ≤ c1 := by positivity
  have hc2 : 0 ≤ c2 := by positivity
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.2 hnr
  have hint4 := integrable_coord_four
  have k1 : ∫ g, h1 g ^ 2 ∂stdG (Fin 2) = gm4 := by
    simp only [h1, ← pow_mul]
    exact integral_coord_four 0
  have k2 : ∫ g, h2 g ^ 2 ∂stdG (Fin 2) ≤ 8 * ((1 - ω) ^ 4 + β ^ 4) * gm4 := by
    have hi : Integrable (fun g : Fin 2 → ℝ => 8 * ((1 - ω) ^ 4 * g 0 ^ 4) + 8 * (β ^ 4 * g 1 ^ 4)) (stdG (Fin 2)) :=
      (((hint4 0).const_mul _).const_mul _).add (((hint4 1).const_mul _).const_mul _)
    refine (integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) hi (ae_of_all _ fun g => ?_)).trans
      (le_of_eq ?_)
    · simp only [h2]
      nlinarith [sq_nonneg ((1 - ω) * g 0 - β * g 1), sq_nonneg ((1 - ω) * g 0 + β * g 1),
        sq_nonneg (((1 - ω) * g 0) ^ 2 - (β * g 1) ^ 2), mul_pow (1 - ω) (g 0) 4, mul_pow β (g 1) 4]
    · rw [integral_add (((hint4 0).const_mul _).const_mul _) (((hint4 1).const_mul _).const_mul _),
        integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul, integral_coord_four,
        integral_coord_four]
      ring
  have k3 : ∫ g, φ g ^ 2 ∂stdG (Fin 2) ≤ ((A * |γ|) ^ 2 / su) ^ 2 * (4 * gm4) := by
    have hi : Integrable (fun g : Fin 2 → ℝ => ((A * |γ|) ^ 2 / su) ^ 2 * (3 * g 0 ^ 4 + g 1 ^ 4)) (stdG (Fin 2)) :=
      (((hint4 0).const_mul 3).add (hint4 1)).const_mul _
    refine (integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) hi (ae_of_all _ fun g => ?_)).trans
      (le_of_eq ?_)
    · have h := abs_kint_le (γ := γ) hb hε ω β g
      have hc : 0 ≤ (A * |γ|) ^ 2 / su := by positivity
      have hq : (|g 0| * (|g 0| + |g 1|)) ^ 2 ≤ 3 * g 0 ^ 4 + g 1 ^ 4 := by
        nlinarith [sq_abs (g 0), sq_abs (g 1), abs_nonneg (g 0), abs_nonneg (g 1),
          sq_nonneg (|g 0| - |g 1|), sq_nonneg (g 0 ^ 2 - g 1 ^ 2), sq_nonneg (|g 0| * |g 1| - g 0 ^ 2)]
      calc φ g ^ 2 = |φ g| ^ 2 := (sq_abs _).symm
        _ ≤ ((A * |γ|) ^ 2 / su * (|g 0| * (|g 0| + |g 1|))) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h 2
        _ = ((A * |γ|) ^ 2 / su) ^ 2 * (|g 0| * (|g 0| + |g 1|)) ^ 2 := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left hq (by positivity)
    · rw [integral_const_mul, integral_add ((hint4 0).const_mul 3) (hint4 1), integral_const_mul,
        integral_coord_four, integral_coord_four]
      ring
  have s2 : c2 * Real.sqrt (∫ g, h2 g ^ 2 ∂stdG (Fin 2)) ≤ (A * |γ|) ^ 2 * Real.sqrt 8 / su * Real.sqrt gm4 :=
    kap_c2_le hε ω β A γ k2
  have s3 : Real.sqrt (∫ g, φ g ^ 2 ∂stdG (Fin 2)) ≤ 2 * (A * |γ|) ^ 2 / su * Real.sqrt gm4 := by
    refine (Real.sqrt_le_sqrt k3).trans (le_of_eq ?_)
    rw [Real.sqrt_mul (by positivity), Real.sqrt_mul (by norm_num), Real.sqrt_sq (by positivity),
      show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    ring
  have hfin : c1 * Real.sqrt (∫ g, h1 g ^ 2 ∂stdG (Fin 2)) + c2 * Real.sqrt (∫ g, h2 g ^ 2 ∂stdG (Fin 2))
      + Real.sqrt (∫ g, φ g ^ 2 ∂stdG (Fin 2)) ≤ kapC A ε γ := by
    rw [k1]
    have e : kapC A ε γ = c1 * Real.sqrt gm4 + (A * |γ|) ^ 2 * Real.sqrt 8 / su * Real.sqrt gm4
        + 2 * (A * |γ|) ^ 2 / su * Real.sqrt gm4 := by
      simp only [kapC, c1, su]
      field_simp
      ring
    linarith
  calc _ ≤ c1 * (Real.sqrt (∫ g, h1 g ^ 2 ∂stdG (Fin 2)) / Real.sqrt n)
        + c2 * (Real.sqrt (∫ g, h2 g ^ 2 ∂stdG (Fin 2)) / Real.sqrt n)
        + Real.sqrt (∫ g, φ g ^ 2 ∂stdG (Fin 2)) / Real.sqrt n := by gcongr
    _ = (c1 * Real.sqrt (∫ g, h1 g ^ 2 ∂stdG (Fin 2)) + c2 * Real.sqrt (∫ g, h2 g ^ 2 ∂stdG (Fin 2))
        + Real.sqrt (∫ g, φ g ^ 2 ∂stdG (Fin 2))) / Real.sqrt n := by ring
    _ ≤ _ := by gcongr

/-- ⟨v, u⟩_n → 0 in L¹ at rate n^-1/2 (rows iid N(0, I₂)). -/
theorem cross_L1 : ∃ C, 0 ≤ C ∧ ∀ n : ℕ, 0 < n →
    ∫ X, |crossN (fun i => X i 1) (fun i => X i 0)| ∂rowLaw n ≤ C / Real.sqrt n := by
  have hm := memLp_coord_mul (I := Fin 2) (S := {0}) (p := 1) (by decide) (H := fun g => g 0)
    (fun w w' h => h 0 rfl) (measurable_pi_apply 0) (Programs.memLp_coord 0)
  have hE : ∫ g : Fin 2 → ℝ, g 1 * g 0 ∂stdG (Fin 2) = 0 :=
    integral_coord_mul (S := {0}) (by decide) (fun w w' h => h 0 rfl) (measurable_pi_apply 0)
  refine ⟨Real.sqrt (∫ g : Fin 2 → ℝ, (g 1 * g 0) ^ 2 ∂stdG (Fin 2)), Real.sqrt_nonneg _, fun n hn => ?_⟩
  have h := lln_L1 hn hm
  simp only [hE, sub_zero] at h
  exact h

/-- ms of a coordinate column → 1 in L¹ at rate n^-1/2 (ms u → 1 for a = 0, ms v → 1 for a = 1). -/
theorem ms_L1 (a : Fin 2) : ∃ C, 0 ≤ C ∧ ∀ n : ℕ, 0 < n →
    ∫ X, |Programs.Stab.ms (fun i => X i a) - 1| ∂rowLaw n ≤ C / Real.sqrt n := by
  refine ⟨Real.sqrt (∫ g : Fin 2 → ℝ, (g a ^ 2) ^ 2 ∂stdG (Fin 2)), Real.sqrt_nonneg _, fun n hn => ?_⟩
  have h := lln_L1 hn (memLp_coord_sq a)
  rw [integral_coord_sq] at h
  exact h

end KapLLN

end TensorEngine.DepthRay
