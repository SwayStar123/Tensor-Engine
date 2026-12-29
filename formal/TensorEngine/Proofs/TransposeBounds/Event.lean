/- The deterministic core of the depth-uniform transpose sandwich (`event_program`): on the event of
   the Gram concentration (`gram_tail`) for the forward table (‖T s‖ ≤ (√ρ + 2√x) ‖s‖ on the forward span S) and for the
   fresh transpose table Ξ (its complement part ‖P_S^⊥ Ξ c‖² within (4√x + 4x) ‖c‖² of (1 - q) ‖c‖², 0 ≤ q ≤ x;
   q = dim S / d in the program, a free real here), a transposed output y = Tᵀδ that adaptive conditioning
   (`gvar_bwd_eq`) writes as p + P_S^⊥ Ξ c (p ∈ S, ‖c‖ = ‖δ‖) has (1 - 5x - 4√x) ‖δ‖² ≤ ‖y‖² ≤
   (1 + ρ + 4 (1 + √ρ) √x + 8x) ‖δ‖². Dividing by d: R = ‖y‖² / d, ρ Q = ‖δ‖² / d. -/
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sqrt

open scoped RealInnerProductSpace

namespace TensorEngine.TransposeBounds

variable {F G K : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [NormedAddCommGroup G]
  [InnerProductSpace ℝ G] [NormedAddCommGroup K] [InnerProductSpace ℝ K]

/-- The band arithmetic: a forward part P ≤ (ρ + 4√ρ√x + 4x) Δ and a fresh part V within (4√x + 4x) Δ of (1 − q) Δ,
0 ≤ q ≤ x, P, Δ ≥ 0, put P + V in [1 − (5x + 4√x), 1 + ρ + 4(1 + √ρ)√x + 8x] times Δ (`event_core`'s last step and
`band_arith`'s). -/
theorem event_band {ρ x q Δ P V : ℝ} (hq0 : 0 ≤ q) (hqx : q ≤ x) (hΔ : 0 ≤ Δ)
    (hP0 : 0 ≤ P) (hP : P ≤ (ρ + 4 * √ρ * √x + 4 * x) * Δ) (hV : |V - (1 - q) * Δ| ≤ (4 * √x + 4 * x) * Δ) :
    (1 - (5 * x + 4 * √x)) * Δ ≤ P + V ∧ P + V ≤ (1 + ρ + (4 * (1 + √ρ) * √x + 8 * x)) * Δ := by
  have hV' := abs_le.1 hV
  have hsx : 0 ≤ √x := Real.sqrt_nonneg x
  have hsr : 0 ≤ √ρ := Real.sqrt_nonneg ρ
  constructor
  · nlinarith [mul_le_mul_of_nonneg_right hqx hΔ]
  · nlinarith [mul_nonneg hq0 hΔ]

/-- **The transpose sandwich's deterministic core.** T the matrix, S the span of its forward inputs, y its transposed
output on δ (⟪s, y⟫ = ⟪T s, δ⟫ on S), Ξ the fresh transpose table, Pc its projection off S (P_S^⊥), x = t / d. -/
theorem event_core (S : Submodule ℝ F) (T : F →ₗ[ℝ] G) (Ξ : K →ₗ[ℝ] F) (Pc : F →ₗ[ℝ] F)
    (δ : G) (y p : F) (c : K) (ρ x q : ℝ) (hρ : 0 ≤ ρ) (hx : 0 ≤ x) (hq0 : 0 ≤ q) (hqx : q ≤ x)
    (hadj : ∀ s ∈ S, ⟪s, y⟫ = ⟪T s, δ⟫)
    (hop : ∀ s ∈ S, ‖T s‖ ≤ (√ρ + 2 * √x) * ‖s‖)
    (hPc : ∀ s ∈ S, ∀ u, ⟪s, Pc u⟫ = 0)
    (hgram : ∀ c', |‖Pc (Ξ c')‖ ^ 2 - (1 - q) * ‖c'‖ ^ 2| ≤ (4 * √x + 4 * x) * ‖c'‖ ^ 2)
    (hp : p ∈ S) (hy : y = p + Pc (Ξ c)) (hc : ‖c‖ = ‖δ‖) :
    (1 - (5 * x + 4 * √x)) * ‖δ‖ ^ 2 ≤ ‖y‖ ^ 2 ∧
      ‖y‖ ^ 2 ≤ (1 + ρ + (4 * (1 + √ρ) * √x + 8 * x)) * ‖δ‖ ^ 2 := by
  set v := Pc (Ξ c)
  have hpv : ⟪p, v⟫ = 0 := hPc p hp _
  have hsplit : ‖y‖ ^ 2 = ‖p‖ ^ 2 + ‖v‖ ^ 2 := by
    rw [hy, norm_add_sq_real, hpv]
    ring
  -- ‖p‖² = ⟪p, y⟫ = ⟪T p, δ⟫ ≤ (√ρ + 2√x) ‖p‖ ‖δ‖
  have hpp : ‖p‖ ^ 2 ≤ (√ρ + 2 * √x) * ‖p‖ * ‖δ‖ := by
    have h1 : ‖p‖ ^ 2 = ⟪T p, δ⟫ := by
      rw [← hadj p hp, hy, inner_add_right, hpv, add_zero, real_inner_self_eq_norm_sq]
    rw [h1]
    exact (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (hop p hp) (norm_nonneg _))
  have ha : 0 ≤ √ρ + 2 * √x := by positivity
  have hp1 : ‖p‖ ≤ (√ρ + 2 * √x) * ‖δ‖ := by
    rcases (norm_nonneg p).eq_or_lt with h0 | h0
    · rw [← h0]
      positivity
    · nlinarith
  have hp2 : ‖p‖ ^ 2 ≤ (ρ + 4 * √ρ * √x + 4 * x) * ‖δ‖ ^ 2 := by
    have := pow_le_pow_left₀ (norm_nonneg p) hp1 2
    have hr : √ρ ^ 2 = ρ := Real.sq_sqrt hρ
    have hs : √x ^ 2 = x := Real.sq_sqrt hx
    nlinarith
  have hg := hgram c
  rw [hc] at hg
  rw [hsplit]
  exact event_band hq0 hqx (sq_nonneg _) (sq_nonneg _) hp2 hg

/-- The smallness condition with constant 64 (any constant ≥ 64 works): x ≤ ε²/(64 (1 + ρ)) makes both errors at most
    ε. -/
theorem event_errors_le (ρ x ε : ℝ) (hρ : 0 ≤ ρ) (hx : 0 ≤ x) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hn : x ≤ ε ^ 2 / (64 * (1 + ρ))) :
    5 * x + 4 * √x ≤ ε ∧ 4 * (1 + √ρ) * √x + 8 * x ≤ ε := by
  have h1 : 0 < 1 + ρ := by linarith
  have hx1 : x * (64 * (1 + ρ)) ≤ ε ^ 2 := (le_div_iff₀ (by positivity)).1 hn
  have hsx : 0 ≤ √x := Real.sqrt_nonneg x
  have hsr : 0 ≤ √ρ := Real.sqrt_nonneg ρ
  have hs : √x ^ 2 = x := Real.sq_sqrt hx
  have hr : √ρ ^ 2 = ρ := Real.sq_sqrt hρ
  have hsq : (8 * √x * (1 + √ρ)) ^ 2 ≤ 2 * ε ^ 2 := by
    have : (1 + √ρ) ^ 2 ≤ 2 * (1 + ρ) := by nlinarith [sq_nonneg (1 - √ρ)]
    nlinarith [mul_le_mul_of_nonneg_left this (by positivity : (0 : ℝ) ≤ 64 * x)]
  have hlin : 8 * √x * (1 + √ρ) ≤ 3 / 2 * ε := by
    have h0 : 0 ≤ 8 * √x * (1 + √ρ) := by positivity
    nlinarith [sq_nonneg (8 * √x * (1 + √ρ) - 3 / 2 * ε)]
  have hxe : x ≤ ε ^ 2 / 64 := by
    rw [le_div_iff₀ (by norm_num)]
    nlinarith
  have hx2 : 8 * √x ≤ ε := by nlinarith [sq_nonneg (8 * √x - ε)]
  constructor <;> nlinarith [sq_nonneg ε]

/-- `event_core`'s hypotheses are jointly satisfiable (q a free real, not dim S / d = 1/2): in F = ℝ²,
S = span e₀, ρ = 1, x = q = 1/2500 (the smallness condition at ε = 1), T = ⟪e₀, ·⟫, Pc the projection on e₁ and
Ξ c = √(1 - x) c e₁, the hypotheses hold at δ = c = 1 with y = e₀ + √(1 - x) e₁: both the forward part p = e₀ and the fresh part Pc (Ξ c)
are nonzero. -/
theorem event_core_witness :
    let e : Fin 2 → EuclideanSpace ℝ (Fin 2) := fun i => EuclideanSpace.single i 1
    let x : ℝ := 1 / 2500
    let S : Submodule ℝ (EuclideanSpace ℝ (Fin 2)) := Submodule.span ℝ {e 0}
    let T : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] ℝ := (EuclideanSpace.proj (0 : Fin 2)).toLinearMap
    let Pc : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] EuclideanSpace ℝ (Fin 2) :=
      (EuclideanSpace.proj (1 : Fin 2)).toLinearMap.smulRight (e 1)
    let Ξ : ℝ →ₗ[ℝ] EuclideanSpace ℝ (Fin 2) := LinearMap.toSpanSingleton ℝ _ (√(1 - x) • e 1)
    let y := e 0 + √(1 - x) • e 1
    (∀ s ∈ S, ⟪s, y⟫ = ⟪T s, (1 : ℝ)⟫) ∧ (∀ s ∈ S, ‖T s‖ ≤ (√1 + 2 * √x) * ‖s‖) ∧
      (∀ s ∈ S, ∀ u, ⟪s, Pc u⟫ = 0) ∧
      (∀ c' : ℝ, |‖Pc (Ξ c')‖ ^ 2 - (1 - x) * ‖c'‖ ^ 2| ≤ (4 * √x + 4 * x) * ‖c'‖ ^ 2) ∧
      e 0 ∈ S ∧ y = e 0 + Pc (Ξ 1) ∧ e 0 ≠ 0 ∧ Pc (Ξ 1) ≠ 0 ∧ x ≤ 1 ^ 2 / (64 * (1 + 1)) := by
  intro e x S T Pc Ξ y
  have hx : 1 - x = 2499 / 2500 := by norm_num [x]
  have hsq : √(1 - x) ^ 2 = 1 - x := Real.sq_sqrt (by norm_num [x])
  have hpos : 0 < √(1 - x) := Real.sqrt_pos.2 (by norm_num [x])
  have hPe : Pc (e 1) = e 1 := by simp [Pc, e]
  have hΞ : ∀ c' : ℝ, Pc (Ξ c') = (c' * √(1 - x)) • e 1 := fun c' => by
    simp only [Ξ, LinearMap.toSpanSingleton_apply, map_smul, hPe, smul_smul]
  have hS : ∀ s ∈ S, ∃ a : ℝ, s = a • e 0 := fun s hs => by
    obtain ⟨a, rfl⟩ := Submodule.mem_span_singleton.1 hs
    exact ⟨a, rfl⟩
  refine ⟨fun s hs => ?_, fun s hs => ?_, fun s hs u => ?_, fun c' => ?_, Submodule.subset_span rfl, ?_, ?_, ?_,
    by norm_num [x]⟩
  · obtain ⟨a, rfl⟩ := hS s hs
    simp [y, T, e, inner_add_right, real_inner_smul_left, real_inner_smul_right, EuclideanSpace.inner_single_left]
  · obtain ⟨a, rfl⟩ := hS s hs
    have h1 : T (a • e 0) = a := by simp [T, e]
    have h2 : ‖a • e 0‖ = ‖a‖ := by simp [e, norm_smul]
    rw [h1, h2, Real.sqrt_one]
    nlinarith [norm_nonneg a, Real.sqrt_nonneg x]
  · obtain ⟨a, rfl⟩ := hS s hs
    simp [Pc, e, real_inner_smul_left, real_inner_smul_right, EuclideanSpace.inner_single_left]
  · have he : ‖e 1‖ = 1 := by simp [e]
    rw [hΞ, norm_smul, he, mul_one, Real.norm_eq_abs, abs_mul,
      abs_of_pos hpos, mul_pow, hsq, Real.norm_eq_abs, sq_abs]
    simp only [mul_comm, sub_self, abs_zero]
    positivity
  · rw [hΞ, one_mul]
  · simp [e]
  · rw [hΞ, one_mul]
    exact smul_ne_zero hpos.ne' (by simp [e])

end TensorEngine.TransposeBounds
