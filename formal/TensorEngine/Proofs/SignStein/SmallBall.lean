/- Fixed-probability noncancellation of a sign update's row action y (claim `sign_sum_small_ball`): the fourth moment
   from a central fourth-moment certificate, Paley–Zygmund, and the certificate for independent terms. -/
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.Variance
import TensorEngine.Proofs.AttnBall.SmallBall
import TensorEngine.Proofs.Programs.Rate.Fourth
import Mathlib.Algebra.Order.Chebyshev

open MeasureTheory ProbabilityTheory

namespace TensorEngine.SignStein

/-- Cauchy–Schwarz from a nonnegative quadratic: A - 2tB + t²C ≥ 0 for all t, C ≥ 0, gives B² ≤ AC. -/
lemma sq_le_of_quadratic {A B C : ℝ} (hC : 0 ≤ C) (h : ∀ t, 0 ≤ A - 2 * t * B + t ^ 2 * C) : B ^ 2 ≤ A * C := by
  rcases hC.lt_or_eq with hC | hC
  · have := h (B / C)
    have e : A - 2 * (B / C) * B + (B / C) ^ 2 * C = A - B ^ 2 / C := by field_simp; ring
    rw [e, sub_nonneg, div_le_iff₀ hC] at this
    linarith
  · subst hC
    by_cases hB : B = 0
    · simp [hB]
    · have := h ((A + 1) / (2 * B))
      have e : A - 2 * ((A + 1) / (2 * B)) * B + ((A + 1) / (2 * B)) ^ 2 * 0 = -1 := by field_simp; ring
      linarith

/-- ∫ Σ_k c_k W^k = Σ_k c_k ∫ W^k for a polynomial of degree at most 4 in an L⁴ variable. -/
lemma integral_poly {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (W : Ω → ℝ)
    (hW : MemLp W 4) (c₀ c₁ c₂ c₃ c₄ : ℝ) :
    ∫ ω, (c₀ + c₁ * W ω + c₂ * W ω ^ 2 + c₃ * W ω ^ 3 + c₄ * W ω ^ 4)
      = c₀ + c₁ * (∫ ω, W ω) + c₂ * (∫ ω, W ω ^ 2) + c₃ * (∫ ω, W ω ^ 3) + c₄ * (∫ ω, W ω ^ 4) := by
  have i := fun j (hj : j ≤ 4) => Rate.integrable_pow_of_memLp_four hW hj
  have i1 : Integrable W := (i 1 (by norm_num)).congr (ae_of_all _ fun ω => pow_one _)
  have a0 : Integrable (fun ω : Ω => c₀ + c₁ * W ω) := (integrable_const _).add (i1.const_mul _)
  have a1 : Integrable (fun ω => c₀ + c₁ * W ω + c₂ * W ω ^ 2) := a0.add ((i 2 (by norm_num)).const_mul _)
  have a2 : Integrable (fun ω => c₀ + c₁ * W ω + c₂ * W ω ^ 2 + c₃ * W ω ^ 3) :=
    a1.add ((i 3 (by norm_num)).const_mul _)
  rw [integral_add a2 ((i 4 le_rfl).const_mul _), integral_add a1 ((i 3 (by norm_num)).const_mul _),
    integral_add a0 ((i 2 (by norm_num)).const_mul _), integral_add (integrable_const _) (i1.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul]
  simp

/-- E y⁴ = M⁴ + 6M²V + 4M E W³ + E W⁴ and E y² = M² + V for W = y - M, M = E y. -/
lemma moments_about_mean {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (y : Ω → ℝ) (hy : MemLp y 4) :
    let M := ∫ ω, y ω
    ∫ ω, y ω ^ 4 = M ^ 4 + 6 * M ^ 2 * (∫ ω, (y ω - M) ^ 2) + 4 * M * (∫ ω, (y ω - M) ^ 3)
        + ∫ ω, (y ω - M) ^ 4 ∧
      ∫ ω, y ω ^ 2 = M ^ 2 + ∫ ω, (y ω - M) ^ 2 := by
  intro M
  have hW : MemLp (fun ω => y ω - M) 4 := hy.sub (memLp_const M)
  have iW := fun j (hj : j ≤ 4) => Rate.integrable_pow_of_memLp_four hW hj
  have hW0 : ∫ ω, (y ω - M) = 0 := by
    rw [integral_sub (hy.integrable (by norm_num)) (integrable_const M)]
    simp [M]
  have e4 : ∀ ω, y ω ^ 4 = M ^ 4 + 4 * M ^ 3 * (y ω - M) + 6 * M ^ 2 * (y ω - M) ^ 2
      + 4 * M * (y ω - M) ^ 3 + 1 * (y ω - M) ^ 4 := fun ω => by ring
  have e2 : ∀ ω, y ω ^ 2 = M ^ 2 + 2 * M * (y ω - M) + 1 * (y ω - M) ^ 2 + 0 * (y ω - M) ^ 3
      + 0 * (y ω - M) ^ 4 := fun ω => by ring
  have p := fun c₀ c₁ c₂ c₃ c₄ => integral_poly (fun ω => y ω - M) hW c₀ c₁ c₂ c₃ c₄
  simp_rw [e4, e2]
  rw [p, p, hW0]
  constructor <;> ring

/-- E (y - E y)⁴ ≤ K₀ (E y²)² gives E y⁴ ≤ (K₀ + 2√K₀ + 3)(E y²)² (eq. (3)). -/
theorem fourth_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (y : Ω → ℝ) (K0 : ℝ) (hy : MemLp y 4) (hK : 0 ≤ K0)
    (hc : ∫ ω, (y ω - ∫ ω', y ω') ^ 4 ≤ K0 * (∫ ω, y ω ^ 2) ^ 2) :
    ∫ ω, y ω ^ 4 ≤ (K0 + 2 * Real.sqrt K0 + 3) * (∫ ω, y ω ^ 2) ^ 2 := by
  obtain ⟨h4, h2⟩ := moments_about_mean y hy
  set M := ∫ ω, y ω
  set V := ∫ ω, (y ω - M) ^ 2
  set T := ∫ ω, (y ω - M) ^ 3
  set Q := ∫ ω, (y ω - M) ^ 4
  set H := ∫ ω, y ω ^ 2
  have hW : MemLp (fun ω => y ω - M) 4 := hy.sub (memLp_const M)
  have iW := fun j (hj : j ≤ 4) => Rate.integrable_pow_of_memLp_four hW hj
  have hV : 0 ≤ V := integral_nonneg fun _ => sq_nonneg _
  have hQ0 : 0 ≤ Q := integral_nonneg fun ω => by positivity
  -- T² ≤ V Q
  have hT : T ^ 2 ≤ V * Q := by
    refine sq_le_of_quadratic hQ0 fun t => ?_
    have h0 : 0 ≤ ∫ ω, ((y ω - M) - t * (y ω - M) ^ 2) ^ 2 := integral_nonneg fun _ => sq_nonneg _
    have e : ∀ ω, ((y ω - M) - t * (y ω - M) ^ 2) ^ 2 = 0 + 0 * (y ω - M) + 1 * (y ω - M) ^ 2
        + (-2 * t) * (y ω - M) ^ 3 + t ^ 2 * (y ω - M) ^ 4 := fun ω => by ring
    have p := integral_poly (fun ω => y ω - M) hW 0 0 1 (-2 * t) (t ^ 2)
    simp_rw [e] at h0
    rw [p] at h0
    linarith
  have hcQ : Q ≤ K0 * H ^ 2 := hc
  have hH : H = M ^ 2 + V := h2
  have hsK : Real.sqrt K0 ^ 2 = K0 := Real.sq_sqrt hK
  have hsK0 : 0 ≤ Real.sqrt K0 := Real.sqrt_nonneg K0
  -- 4 M T ≤ 2 √K₀ H²
  have hMT : 4 * M * T ≤ 2 * Real.sqrt K0 * H ^ 2 := by
    have e1 : (4 * M * T) ^ 2 ≤ 16 * M ^ 2 * V * (K0 * H ^ 2) := by
      have := mul_le_mul_of_nonneg_left (hT.trans (mul_le_mul_of_nonneg_left hcQ hV)) (by positivity : (0 : ℝ) ≤ 16 * M ^ 2)
      nlinarith
    have e2 : 4 * M ^ 2 * V ≤ H ^ 2 := by rw [hH]; nlinarith [sq_nonneg (M ^ 2 - V)]
    have e3 : (4 * M * T) ^ 2 ≤ (2 * Real.sqrt K0 * H ^ 2) ^ 2 := by
      have h1 : 16 * M ^ 2 * V * (K0 * H ^ 2) ≤ 4 * K0 * H ^ 2 * H ^ 2 := by
        have := mul_le_mul_of_nonneg_left e2 (by positivity : (0 : ℝ) ≤ 4 * K0 * H ^ 2)
        nlinarith
      have h2 : (2 * Real.sqrt K0 * H ^ 2) ^ 2 = 4 * K0 * H ^ 2 * H ^ 2 := by
        rw [mul_pow, mul_pow, hsK]; ring
      linarith
    have e4 : 0 ≤ 2 * Real.sqrt K0 * H ^ 2 := by positivity
    nlinarith [sq_nonneg (4 * M * T - 2 * Real.sqrt K0 * H ^ 2), sq_nonneg (4 * M * T + 2 * Real.sqrt K0 * H ^ 2)]
  have h3 : M ^ 4 + 6 * M ^ 2 * V ≤ 3 * H ^ 2 := by rw [hH]; nlinarith [sq_nonneg (M ^ 2), sq_nonneg V]
  rw [h4]
  nlinarith

/-- **Small ball** (eq. (4)): Pr(y² ≥ λ A D) ≥ (1 - λ)² / K_*. -/
theorem small_ball {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (y : Ω → ℝ) (A D K0 l : ℝ) (hy : MemLp y 4) (hK : 0 ≤ K0) (hAD : 0 < A * D) (hH : A * D ≤ ∫ ω, y ω ^ 2)
    (hc : ∫ ω, (y ω - ∫ ω', y ω') ^ 4 ≤ K0 * (∫ ω, y ω ^ 2) ^ 2) (hl0 : 0 < l) (hl1 : l < 1) :
    (1 - l) ^ 2 / (K0 + 2 * Real.sqrt K0 + 3) ≤ volume.real {ω | l * (A * D) ≤ y ω ^ 2} := by
  set z := hy.aestronglyMeasurable.mk y
  have hz : y =ᵐ[volume] z := hy.aestronglyMeasurable.ae_eq_mk
  have hzm : StronglyMeasurable z := hy.aestronglyMeasurable.stronglyMeasurable_mk
  have hz4 : MemLp z 4 := hy.ae_eq hz
  have eint : ∀ f : ℝ → ℝ, ∫ ω, f (y ω) = ∫ ω, f (z ω) := fun f =>
    integral_congr_ae (hz.mono fun ω h => by simp only [h])
  have eset : volume.real {ω | l * (A * D) ≤ y ω ^ 2} = volume.real {ω | l * (A * D) ≤ z ω ^ 2} := by
    simp only [Measure.real]
    refine congrArg ENNReal.toReal (measure_congr (hz.mono fun ω h => ?_))
    show (l * (A * D) ≤ y ω ^ 2) = (l * (A * D) ≤ z ω ^ 2)
    rw [h]
  have h2 : ∫ ω, y ω ^ 2 = ∫ ω, z ω ^ 2 := eint fun x => x ^ 2
  have h4 : ∫ ω, y ω ^ 4 = ∫ ω, z ω ^ 4 := eint fun x => x ^ 4
  have hcz : ∫ ω, (z ω - ∫ ω', z ω') ^ 4 ≤ K0 * (∫ ω, z ω ^ 2) ^ 2 := by
    have : ∫ ω', y ω' = ∫ ω', z ω' := eint id
    rw [← h2, ← this, ← eint fun x => (x - ∫ ω', y ω') ^ 4]
    exact hc
  rw [eset]
  set H := ∫ ω, z ω ^ 2
  have hHpos : 0 < H := lt_of_lt_of_le hAD (h2 ▸ hH)
  have hK4 : ∫ ω, z ω ^ 4 ≤ (K0 + 2 * Real.sqrt K0 + 3) * H ^ 2 := fourth_moment z K0 hz4 hK hcz
  have hKpos : 0 < K0 + 2 * Real.sqrt K0 + 3 := by positivity
  set Y : Ω → ℝ := fun ω => z ω ^ 2
  have hYm : StronglyMeasurable Y := hzm.pow 2
  have hY2 : MemLp Y 2 := by
    refine (memLp_two_iff_integrable_sq hYm.aestronglyMeasurable).2 ?_
    simpa [Y, ← pow_mul] using Rate.integrable_pow_of_memLp_four hz4 (j := 4) le_rfl
  set θ := l * (A * D) / H
  have hθ0 : 0 ≤ θ := div_nonneg (mul_nonneg hl0.le hAD.le) hHpos.le
  have hθl : θ ≤ l := by
    rw [div_le_iff₀ hHpos]
    exact mul_le_mul_of_nonneg_left (h2 ▸ hH) hl0.le
  have hpz := paley_zygmund_identity_holds Y θ hYm hY2 (fun ω => sq_nonneg _) hHpos hθ0 (hθl.trans_lt hl1)
  have hev : {ω | θ * (∫ ω, Y ω) ≤ Y ω} = {ω | l * (A * D) ≤ z ω ^ 2} := by
    ext ω
    simp only [Set.mem_setOf_eq, Y, θ, H]
    rw [div_mul_cancel₀ _ hHpos.ne']
  have hY4 : ∫ ω, Y ω ^ 2 = ∫ ω, z ω ^ 4 := by simp only [Y, ← pow_mul]
  rw [hev, hY4] at hpz
  simp only [Measure.real]
  refine le_trans ?_ hpz
  have hY4pos : 0 < ∫ ω, z ω ^ 4 := by
    have : H ^ 2 ≤ ∫ ω, z ω ^ 4 := by
      have hvar := variance_nonneg Y volume
      rw [variance_eq_sub hY2] at hvar
      simp only [Pi.pow_apply, Y, ← pow_mul] at hvar
      linarith
    nlinarith
  have hl : (1 - l) ^ 2 ≤ (1 - θ) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
  rw [div_le_div_iff₀ hKpos hY4pos]
  show (1 - l) ^ 2 * ∫ ω, z ω ^ 4 ≤ (1 - θ) ^ 2 * H ^ 2 * (K0 + 2 * Real.sqrt K0 + 3)
  have : (1 - l) ^ 2 * ∫ ω, z ω ^ 4 ≤ (1 - θ) ^ 2 * ((K0 + 2 * Real.sqrt K0 + 3) * H ^ 2) :=
    mul_le_mul hl hK4 hY4pos.le (sq_nonneg _)
  linarith

/-- E(Σ ξ_i)⁴ = Σ E ξ_i⁴ + 3((Σ E ξ_i²)² - Σ (E ξ_i²)²) for independent centred L⁴ terms. -/
lemma sum_fourth {Ω ι : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] [DecidableEq ι]
    {X : ι → Ω → ℝ} (hind : iIndepFun X) (hL : ∀ i, MemLp (X i) 4) (h0 : ∀ i, ∫ ω, X i ω = 0) (s : Finset ι) :
    MemLp (∑ i ∈ s, X i) 4 ∧ ∫ ω, (∑ i ∈ s, X i) ω ^ 2 = ∑ i ∈ s, ∫ ω, X i ω ^ 2 ∧
      ∫ ω, (∑ i ∈ s, X i) ω ^ 4 = (∑ i ∈ s, ∫ ω, X i ω ^ 4)
        + 3 * ((∑ i ∈ s, ∫ ω, X i ω ^ 2) ^ 2 - ∑ i ∈ s, (∫ ω, X i ω ^ 2) ^ 2) := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    obtain ⟨hS, h2S, h4S⟩ := ih
    set S : Ω → ℝ := ∑ i ∈ s, X i with hSdef
    have hT := hL a
    have hST : IndepFun S (X a) :=
      hind.indepFun_finsetSum_of_notMem₀ (fun i => (hL i).aemeasurable) ha
    have hES : ∫ ω, S ω = 0 := by
      simp only [hSdef, Finset.sum_apply]
      rw [integral_finsetSum _ fun i _ => (hL i).integrable (by norm_num)]
      simp [h0]
    have hSi := fun j (hj : j ≤ 4) => Rate.integrable_pow_of_memLp_four hS hj
    have hTi := fun j (hj : j ≤ 4) => Rate.integrable_pow_of_memLp_four hT hj
    have hint : ∀ j k : ℕ, j ≤ 4 → k ≤ 4 → Integrable (fun ω => S ω ^ j * X a ω ^ k) := by
      intro j k hj hk
      exact (hST.comp (by fun_prop : Measurable fun x : ℝ => x ^ j)
        (by fun_prop : Measurable fun x : ℝ => x ^ k)).integrable_mul (hSi j hj) (hTi k hk)
    have hmul : ∀ j k : ℕ, ∫ ω, S ω ^ j * X a ω ^ k = (∫ ω, S ω ^ j) * ∫ ω, X a ω ^ k := by
      intro j k
      exact hST.integral_fun_comp_mul_comp hS.aemeasurable hT.aemeasurable
        (by fun_prop : Continuous fun x : ℝ => x ^ j).aestronglyMeasurable
        (by fun_prop : Continuous fun x : ℝ => x ^ k).aestronglyMeasurable
    have hE1 : ∫ ω, X a ω ^ 1 = 0 := by simpa using h0 a
    have hS1 : ∫ ω, S ω ^ 1 = 0 := by simpa using hES
    have hsum : ∑ i ∈ insert a s, X i = X a + S := by rw [Finset.sum_insert ha]
    rw [hsum]
    simp only [Finset.sum_insert ha]
    refine ⟨hT.add hS, ?_, ?_⟩
    · have hpt : ∀ ω, (X a + S) ω ^ 2 = S ω ^ 2 + 2 * (S ω ^ 1 * X a ω ^ 1) + X a ω ^ 2 := by
        intro ω
        simp only [Pi.add_apply]
        ring
      have i11 := hint 1 1 (by norm_num) (by norm_num)
      have e1 : Integrable (fun ω => S ω ^ 2 + 2 * (S ω ^ 1 * X a ω ^ 1)) :=
        (hSi 2 (by norm_num)).add (i11.const_mul 2)
      simp_rw [hpt]
      rw [integral_add e1 (hTi 2 (by norm_num)), integral_add (hSi 2 (by norm_num)) (i11.const_mul 2),
        integral_const_mul, hmul, h2S, hS1]
      ring
    · have hpt : ∀ ω, (X a + S) ω ^ 4 = S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1) + 6 * (S ω ^ 2 * X a ω ^ 2)
          + 4 * (S ω ^ 1 * X a ω ^ 3) + X a ω ^ 4 := by
        intro ω
        simp only [Pi.add_apply]
        ring
      have i31 := hint 3 1 (by norm_num) (by norm_num)
      have i22 := hint 2 2 (by norm_num) (by norm_num)
      have i13 := hint 1 3 (by norm_num) (by norm_num)
      have iS4 := hSi 4 le_rfl
      have e1 : Integrable (fun ω => S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1)) := iS4.add (i31.const_mul 4)
      have e2 : Integrable (fun ω => S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1) + 6 * (S ω ^ 2 * X a ω ^ 2)) :=
        e1.add (i22.const_mul 6)
      have e3 : Integrable (fun ω => S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1) + 6 * (S ω ^ 2 * X a ω ^ 2)
          + 4 * (S ω ^ 1 * X a ω ^ 3)) := e2.add (i13.const_mul 4)
      simp_rw [hpt]
      rw [integral_add e3 (hTi 4 le_rfl), integral_add e2 (i13.const_mul 4), integral_add e1 (i22.const_mul 6),
        integral_add iS4 (i31.const_mul 4), integral_const_mul, integral_const_mul, integral_const_mul,
        hmul, hmul, hmul, h4S, hE1, hS1, h2S]
      ring

/-- The central fourth-moment certificate for independent terms: K₀ = (κ + 3)/τ². -/
theorem central_fourth_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (Z : Fin n → Ω → ℝ) (κ τ : ℝ) (hind : iIndepFun Z) (hZ : ∀ j, MemLp (Z j) 4)
    (h2 : ∀ j, ∫ ω, Z j ω ^ 2 ≤ 1) (h4 : ∀ j, ∫ ω, Z j ω ^ 4 ≤ κ)
    (h3 : ∀ j, 0 ≤ (∫ ω, Z j ω) * ∫ ω, Z j ω ^ 3) (hτ : 0 < τ) (hH : τ * n ≤ ∫ ω, (∑ j, Z j ω) ^ 2) :
    ∫ ω, (∑ j, Z j ω - ∫ ω', ∑ j, Z j ω') ^ 4 ≤ (κ + 3) / τ ^ 2 * (∫ ω, (∑ j, Z j ω) ^ 2) ^ 2 := by
  set μ : Fin n → ℝ := fun j => ∫ ω, Z j ω with hμ
  set ξ : Fin n → Ω → ℝ := fun j ω => Z j ω - μ j with hξ
  have hξind : iIndepFun ξ := hind.comp (fun j x => x - μ j) (fun j => measurable_id.sub_const _)
  have hξL : ∀ j, MemLp (ξ j) 4 := fun j => (hZ j).sub (memLp_const _)
  have hξ0 : ∀ j, ∫ ω, ξ j ω = 0 := fun j => by
    simp only [hξ]
    rw [integral_sub ((hZ j).integrable (by norm_num)) (integrable_const _)]
    simp [hμ]
  obtain ⟨-, -, h4ξ⟩ := sum_fourth hξind hξL hξ0 Finset.univ
  have hcentre : ∀ ω, ∑ j, Z j ω - ∫ ω', ∑ j, Z j ω' = (∑ j ∈ Finset.univ, ξ j) ω := fun ω => by
    rw [integral_finsetSum _ fun j _ => (hZ j).integrable (by norm_num)]
    simp [hξ, hμ, Finset.sum_apply, Finset.sum_sub_distrib]
  simp_rw [hcentre]
  rw [h4ξ]
  -- per-term moments
  have hZ1 : ∀ j, ∫ ω, Z j ω = μ j := fun j => rfl
  have hv : ∀ j, ∫ ω, ξ j ω ^ 2 = (∫ ω, Z j ω ^ 2) - μ j ^ 2 := fun j => by
    have e : ∀ ω, ξ j ω ^ 2 = μ j ^ 2 + (-2 * μ j) * Z j ω + 1 * Z j ω ^ 2 + 0 * Z j ω ^ 3 + 0 * Z j ω ^ 4 :=
      fun ω => by simp only [hξ]; ring
    simp_rw [e]
    rw [integral_poly _ (hZ j), hZ1]
    ring
  have hq : ∀ j, ∫ ω, ξ j ω ^ 4
      = (∫ ω, Z j ω ^ 4) - 4 * μ j * (∫ ω, Z j ω ^ 3) + 6 * μ j ^ 2 * (∫ ω, Z j ω ^ 2) - 3 * μ j ^ 4 := fun j => by
    have e : ∀ ω, ξ j ω ^ 4 = μ j ^ 4 + (-4 * μ j ^ 3) * Z j ω + (6 * μ j ^ 2) * Z j ω ^ 2
        + (-4 * μ j) * Z j ω ^ 3 + 1 * Z j ω ^ 4 := fun ω => by simp only [hξ]; ring
    simp_rw [e]
    rw [integral_poly _ (hZ j), hZ1]
    ring
  have hμ2 : ∀ j, μ j ^ 2 ≤ ∫ ω, Z j ω ^ 2 := fun j => by
    have hvar := variance_nonneg (Z j) volume
    rw [variance_eq_sub ((hZ j).mono_exponent (by norm_num))] at hvar
    simp only [Pi.pow_apply] at hvar
    simp only [hμ]
    linarith
  have hvj : ∀ j, 0 ≤ ∫ ω, ξ j ω ^ 2 ∧ ∫ ω, ξ j ω ^ 2 ≤ 1 := fun j =>
    ⟨integral_nonneg fun _ => sq_nonneg _, by rw [hv]; nlinarith [h2 j, sq_nonneg (μ j)]⟩
  have hqj : ∀ j, ∫ ω, ξ j ω ^ 4 ≤ κ + 3 := fun j => by
    rw [hq]
    have := h3 j
    have hu : μ j ^ 2 ≤ 1 := (hμ2 j).trans (h2 j)
    nlinarith [h4 j, h2 j, sq_nonneg (μ j ^ 2 - 1), mul_le_mul_of_nonneg_left (h2 j) (sq_nonneg (μ j))]
  -- assemble
  rcases Nat.eq_zero_or_pos n with h | h
  · subst h
    simp
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast h
  have hκ : 0 ≤ κ := by
    have j0 : Fin n := ⟨0, h⟩
    exact (integral_nonneg fun ω => by positivity : (0 : ℝ) ≤ ∫ ω, Z j0 ω ^ 4).trans (h4 j0)
  set v : Fin n → ℝ := fun j => ∫ ω, ξ j ω ^ 2
  have hsq : (∑ j, v j) ^ 2 ≤ n * ∑ j, v j ^ 2 := by
    simpa using (sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := v))
  have hS : ∑ j, v j ≤ n := by
    calc ∑ j, v j ≤ ∑ _j : Fin n, (1 : ℝ) := Finset.sum_le_sum fun j _ => (hvj j).2
      _ = n := by simp
  have hS0 : 0 ≤ ∑ j, v j := Finset.sum_nonneg fun j _ => (hvj j).1
  have hcross : (∑ j, v j) ^ 2 - ∑ j, v j ^ 2 ≤ n * (n - 1) := by
    have : (∑ j, v j) ^ 2 * (n - 1) ≤ n ^ 2 * (n - 1) :=
      mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hS0 hS 2) (by linarith)
    have hn0 : (0 : ℝ) < n := by linarith
    have h1 : (n : ℝ) * ((∑ j, v j) ^ 2 - ∑ j, v j ^ 2) ≤ n * (n * (n - 1)) := by nlinarith [hsq, this]
    exact le_of_mul_le_mul_left h1 hn0
  have hQsum : ∑ j, ∫ ω, ξ j ω ^ 4 ≤ n * (κ + 3) := by
    calc ∑ j, ∫ ω, ξ j ω ^ 4 ≤ ∑ _j : Fin n, (κ + 3) := Finset.sum_le_sum fun j _ => hqj j
      _ = n * (κ + 3) := by simp; ring
  have hfin : (∑ j, ∫ ω, ξ j ω ^ 4) + 3 * ((∑ j, v j) ^ 2 - ∑ j, v j ^ 2) ≤ (κ + 3) * n ^ 2 := by
    have hnn : (n : ℝ) ≤ n ^ 2 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left hnn hκ]
  have hHτ : (τ * n) ^ 2 ≤ (∫ ω, (∑ j, Z j ω) ^ 2) ^ 2 := pow_le_pow_left₀ (by positivity) hH 2
  calc (∑ j, ∫ ω, ξ j ω ^ 4) + 3 * ((∑ j, v j) ^ 2 - ∑ j, v j ^ 2) ≤ (κ + 3) * n ^ 2 := hfin
    _ = (κ + 3) / τ ^ 2 * (τ * n) ^ 2 := by field_simp
    _ ≤ (κ + 3) / τ ^ 2 * (∫ ω, (∑ j, Z j ω) ^ 2) ^ 2 := mul_le_mul_of_nonneg_left hHτ (by positivity)

end TensorEngine.SignStein
