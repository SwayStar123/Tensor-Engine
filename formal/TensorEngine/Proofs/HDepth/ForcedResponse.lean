import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.Chebyshev

/-! Exact forced-response norm and a depth-uniform bound for near-identity linear recurrences. -/

open scoped InnerProductSpace
open Finset

namespace TensorEngine.HDepth

/-- Depth exponent of a forced response: a depth-uniform response in the near-identity regime,
and the coherent depth sum otherwise. -/
def responseDepthGain (perBlock : ℝ) : ℝ := max 0 (1 + perBlock)

/-- The forced response is depth-uniform exactly on the side used by the near-identity bound;
outside it, the rule retains the coherent depth sum. -/
theorem responseDepthGain_rule (perBlock : ℝ) :
    (perBlock ≤ -1 → responseDepthGain perBlock = 0) ∧
    (-1 < perBlock → responseDepthGain perBlock = 1 + perBlock) := by
  constructor
  · intro h
    rw [responseDepthGain, max_eq_left]
    linarith
  · intro h
    rw [responseDepthGain, max_eq_right]
    linarith

section Recurrence
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def phi (A : ℕ → E →L[ℝ] E) : ℕ → ℕ → E →L[ℝ] E
  | 0, _ => 1
  | m + 1, j => if j ≤ m then A m * phi A m j else 1

theorem phi_self (A : ℕ → E →L[ℝ] E) (m : ℕ) : phi A m m = 1 := by
  cases m <;> simp [phi]

theorem phi_succ (A : ℕ → E →L[ℝ] E) {m j : ℕ} (h : j ≤ m) :
    phi A (m + 1) j = A m * phi A m j := by
  simp [phi, h]

theorem unroll (A : ℕ → E →L[ℝ] E) (d u : ℕ → E) (L : ℕ)
    (hu : ∀ l < L, u (l + 1) = A l (u l) + d l) :
    ∀ m ≤ L, u m = phi A m 0 (u 0) + ∑ j ∈ range m, phi A m (j + 1) (d j) := by
  intro m
  induction m with
  | zero => intro _; simp [phi]
  | succ m ih =>
    intro hm
    have hs : ∑ j ∈ range m, phi A (m + 1) (j + 1) (d j) =
        ∑ j ∈ range m, A m (phi A m (j + 1) (d j)) :=
      sum_congr rfl fun j hj => by rw [phi_succ A (mem_range.1 hj)]; rfl
    rw [hu m (by omega), ih (by omega), sum_range_succ, hs, phi_self, phi_succ A (Nat.zero_le m)]
    simp [add_assoc]

theorem norm_one_le' : ‖(1 : E →L[ℝ] E)‖ ≤ 1 := ContinuousLinearMap.norm_id_le

theorem phi_norm_le (A : ℕ → E →L[ℝ] E) {L : ℕ} {r : ℝ} (hA : ∀ l < L, ‖A l‖ ≤ r) (hr : 0 ≤ r) :
    ∀ m ≤ L, ∀ j ≤ m, ‖phi A m j‖ ≤ r ^ (m - j) := by
  intro m
  induction m with
  | zero =>
    intro _ j hj
    obtain rfl : j = 0 := by omega
    rw [phi_self, Nat.sub_self, pow_zero]
    exact norm_one_le'
  | succ m ih =>
    intro hm j hj
    by_cases hjm : j = m + 1
    · subst hjm
      rw [phi_self, Nat.sub_self, pow_zero]
      exact norm_one_le'
    · have hj' : j ≤ m := by omega
      rw [phi_succ A hj', show m + 1 - j = (m - j) + 1 by omega, pow_succ']
      exact (ContinuousLinearMap.opNorm_comp_le _ _).trans
        (mul_le_mul (hA m (by omega)) (ih (by omega) j hj') (norm_nonneg _) hr)

end Recurrence

section Attained
variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F] [Nontrivial F]
  {G : Type*} [NormedAddCommGroup G] [NormedSpace ℝ G]

theorem exists_unit_attains (T : F →L[ℝ] G) : ∃ x, ‖x‖ = 1 ∧ ‖T x‖ = ‖T‖ := by
  have := FiniteDimensional.proper ℝ F
  have hs : (Metric.sphere (0 : F) 1).Nonempty := by
    obtain ⟨x, hx⟩ := exists_norm_eq F (show 0 ≤ (1 : ℝ) by norm_num)
    exact ⟨x, by simpa [Metric.mem_sphere] using hx⟩
  obtain ⟨x, hx, hmax⟩ :=
    (isCompact_sphere (0 : F) 1).exists_isMaxOn hs T.continuous.norm.continuousOn
  have hx1 : ‖x‖ = 1 := by simpa [Metric.mem_sphere] using hx
  refine ⟨x, hx1, le_antisymm (by simpa [hx1] using T.le_opNorm x) ?_⟩
  apply ContinuousLinearMap.opNorm_le_bound T (norm_nonneg _)
  intro y
  by_cases hy : y = 0
  · simp [hy]
  have hz : ‖‖y‖⁻¹ • y‖ = 1 := by simp [norm_smul, hy]
  have hm := hmax (show ‖y‖⁻¹ • y ∈ Metric.sphere (0 : F) 1 by simpa [Metric.mem_sphere] using hz)
  have ey : y = ‖y‖ • (‖y‖⁻¹ • y) := by simp [smul_smul, hy]
  have hmul := mul_le_mul_of_nonneg_left hm (norm_nonneg y)
  rw [ey, map_smul]
  simpa [norm_smul, hz, mul_comm] using hmul

end Attained

section Response
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

noncomputable def sumMap {ι : Type*} [Fintype ι] (T : ι → E →L[ℝ] E) :
    PiLp 2 (fun _ : ι => E) →L[ℝ] E :=
  ∑ i, (T i).comp (PiLp.proj 2 (fun _ : ι => E) i)

omit [FiniteDimensional ℝ E] in
theorem sumMap_apply {ι : Type*} [Fintype ι] (T : ι → E →L[ℝ] E) (x : PiLp 2 (fun _ : ι => E)) :
    sumMap T x = ∑ i, T i (x i) := by
  simp [sumMap]

theorem sumMap_gram {ι : Type*} [Fintype ι] [DecidableEq ι] (T : ι → E →L[ℝ] E) :
    sumMap T ∘L ContinuousLinearMap.adjoint (sumMap T) =
      ∑ i, T i ∘L ContinuousLinearMap.adjoint (T i) := by
  have hcomp : ∀ (y : E) (i : ι),
      ContinuousLinearMap.adjoint (sumMap T) y i = ContinuousLinearMap.adjoint (T i) y := by
    intro y i
    refine ext_inner_right ℝ fun w => ?_
    have h := ContinuousLinearMap.adjoint_inner_left (sumMap T) (PiLp.single 2 i w) y
    have h1 : ⟪ContinuousLinearMap.adjoint (sumMap T) y, PiLp.single 2 i w⟫_ℝ =
        ⟪ContinuousLinearMap.adjoint (sumMap T) y i, w⟫_ℝ := by
      rw [PiLp.inner_apply, Finset.sum_eq_single i]
      · simp
      · intro j _ hj
        simp [hj]
      · simp
    have h2 : sumMap T (PiLp.single 2 i w) = T i w := by
      simp [sumMap_apply, PiLp.single_apply, apply_ite]
    rw [← h1, h, h2, ContinuousLinearMap.adjoint_inner_left]
  ext y
  simp [sumMap_apply, hcomp]

noncomputable def forcingSq (L : ℕ) (u0 : E) (d : ℕ → E) : ℝ := ‖u0‖ ^ 2 + L * ∑ l ∈ range L, ‖d l‖ ^ 2

noncomputable def gram (A : ℕ → E →L[ℝ] E) (L m : ℕ) : E →L[ℝ] E :=
  phi A m 0 ∘L ContinuousLinearMap.adjoint (phi A m 0) +
    (1 / (L : ℝ)) • ∑ j ∈ range m, phi A m (j + 1) ∘L ContinuousLinearMap.adjoint (phi A m (j + 1))

noncomputable def respT (A : ℕ → E →L[ℝ] E) (L m : ℕ) : Option (Fin m) → E →L[ℝ] E
  | none => phi A m 0
  | some j => (Real.sqrt L)⁻¹ • phi A m (j + 1)

theorem gram_eq (A : ℕ → E →L[ℝ] E) (L m : ℕ) :
    ∑ i, respT A L m i ∘L ContinuousLinearMap.adjoint (respT A L m i) = gram A L m := by
  have hc : (Real.sqrt L)⁻¹ * (Real.sqrt L)⁻¹ = 1 / (L : ℝ) := by
    rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg L), one_div]
  rw [Fintype.sum_option, gram, Finset.smul_sum, ← Fin.sum_univ_eq_sum_range
    (fun j => (1 / (L : ℝ)) • (phi A m (j + 1) ∘L ContinuousLinearMap.adjoint (phi A m (j + 1)))) m]
  refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun j _ => ?_)
  ext y
  simp [respT, ← hc, mul_smul]

noncomputable def pack (L m : ℕ) (u0 : E) (d : ℕ → E) : PiLp 2 (fun _ : Option (Fin m) => E) :=
  WithLp.toLp 2 fun
    | none => u0
    | some j => Real.sqrt L • d j

omit [FiniteDimensional ℝ E] in
theorem norm_pack_sq (L m : ℕ) (u0 : E) (d : ℕ → E) :
    ‖pack L m u0 d‖ ^ 2 = ‖u0‖ ^ 2 + L * ∑ j ∈ range m, ‖d j‖ ^ 2 := by
  rw [PiLp.norm_sq_eq_of_L2, Fintype.sum_option,
    ← Fin.sum_univ_eq_sum_range (fun j => ‖d j‖ ^ 2) m, mul_sum]
  simp [pack, norm_smul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg L)]

omit [FiniteDimensional ℝ E] in
theorem sumMap_pack (A : ℕ → E →L[ℝ] E) {L : ℕ} (hL : 1 ≤ L) (m : ℕ) (u0 : E) (d : ℕ → E) :
    sumMap (respT A L m) (pack L m u0 d) = phi A m 0 u0 + ∑ j ∈ range m, phi A m (j + 1) (d j) := by
  have hne : Real.sqrt L ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hL)).ne'
  rw [sumMap_apply, Fintype.sum_option,
    ← Fin.sum_univ_eq_sum_range (fun j => phi A m (j + 1) (d j)) m]
  simp [respT, pack, smul_smul, mul_inv_cancel₀ hne]

/-- Exact forced-response norm: for `m ≤ L` and every forcing, `‖u m‖² ≤ ‖G_m‖ · forcing²` with
`G_m = Φ Φ† + (1/L) ∑_{j<m} Ψ_j Ψ_j†`, and some nonzero forcing attains equality. -/
theorem forced_response_exact [Nontrivial E] (A : ℕ → E →L[ℝ] E) {L : ℕ} (hL : 1 ≤ L) {m : ℕ}
    (hm : m ≤ L) :
    (∀ d u : ℕ → E, (∀ l < L, u (l + 1) = A l (u l) + d l) →
      ‖u m‖ ^ 2 ≤ ‖gram A L m‖ * forcingSq L (u 0) d) ∧
    ∃ d u : ℕ → E, (∀ l < L, u (l + 1) = A l (u l) + d l) ∧ 0 < forcingSq L (u 0) d ∧
      ‖u m‖ ^ 2 = ‖gram A L m‖ * forcingSq L (u 0) d := by
  have hne : Real.sqrt L ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hL)).ne'
  set S := sumMap (respT A L m) with hS
  have hG : ‖gram A L m‖ = ‖S‖ * ‖S‖ := by
    rw [← gram_eq A L m, ← sumMap_gram, ← hS]
    have := ContinuousLinearMap.norm_adjoint_comp_self (ContinuousLinearMap.adjoint S)
    rwa [ContinuousLinearMap.adjoint_adjoint, LinearIsometryEquiv.norm_map] at this
  constructor
  · intro d u hu
    have e := unroll A d u L hu m hm
    have hx : u m = S (pack L m (u 0) d) := by rw [hS, sumMap_pack A hL, ← e]
    have h1 := S.le_opNorm (pack L m (u 0) d)
    have h2 : ‖u m‖ ^ 2 ≤ ‖S‖ ^ 2 * ‖pack L m (u 0) d‖ ^ 2 := by
      rw [← mul_pow, hx]; exact pow_le_pow_left₀ (norm_nonneg _) h1 2
    have h3 : ∑ j ∈ range m, ‖d j‖ ^ 2 ≤ ∑ l ∈ range L, ‖d l‖ ^ 2 :=
      sum_le_sum_of_subset_of_nonneg (range_mono hm) fun _ _ _ => by positivity
    rw [norm_pack_sq] at h2
    rw [hG]
    calc ‖u m‖ ^ 2 ≤ ‖S‖ ^ 2 * (‖u 0‖ ^ 2 + L * ∑ j ∈ range m, ‖d j‖ ^ 2) := h2
      _ ≤ ‖S‖ * ‖S‖ * forcingSq L (u 0) d := by
        rw [sq, forcingSq]
        gcongr
  · obtain ⟨x, hx1, hxS⟩ := exists_unit_attains S
    let d : ℕ → E := fun j => if h : j < m then (Real.sqrt L)⁻¹ • x (some ⟨j, h⟩) else 0
    let u : ℕ → E := fun l => Nat.rec (motive := fun _ => E) (x none) (fun l ul => A l ul + d l) l
    have hu : ∀ l < L, u (l + 1) = A l (u l) + d l := fun l _ => rfl
    have hpack : pack L m (u 0) d = x := by
      ext i
      cases i with
      | none => rfl
      | some j => simp [pack, d, smul_smul, mul_inv_cancel₀ hne]
    have hF : forcingSq L (u 0) d = 1 := by
      have h4 : ∑ l ∈ range L, ‖d l‖ ^ 2 = ∑ l ∈ range m, ‖d l‖ ^ 2 :=
        (sum_subset (range_mono hm) fun l _ hl => by
          simp [d, show ¬ l < m by simpa using hl]).symm
      have := norm_pack_sq L m (u 0) d
      rw [hpack, hx1] at this
      rw [forcingSq, h4]; linarith
    refine ⟨d, u, hu, by rw [hF]; norm_num, ?_⟩
    have e := unroll A d u L hu m hm
    have hx : u m = S x := by rw [hS, ← hpack, sumMap_pack A hL, ← e]
    rw [hF, hG, hx, hxS]; ring

end Response

section NearIdentity
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Uniform bound for blocks `A l = 1 + C l / L`, `‖C l‖ ≤ K`: `‖u m‖ ≤ √2 e^K ‖(u 0, d)‖` for every `m ≤ L`. -/
theorem forced_response_near_identity (A : ℕ → E →L[ℝ] E) {K : ℝ} (hK : 0 ≤ K) {L : ℕ} (hL : 1 ≤ L)
    (hA : ∀ l < L, ∃ C : E →L[ℝ] E, ‖C‖ ≤ K ∧ A l = 1 + (1 / (L : ℝ)) • C)
    (d u : ℕ → E) (hu : ∀ l < L, u (l + 1) = A l (u l) + d l) {m : ℕ} (hm : m ≤ L) :
    ‖u m‖ ≤ Real.sqrt 2 * Real.exp K * Real.sqrt (forcingSq L (u 0) d) := by
  have hL0 : (0 : ℝ) < L := by exact_mod_cast hL
  set r : ℝ := 1 + K / L with hr
  have hr0 : 0 ≤ r := by positivity
  have hAr : ∀ l < L, ‖A l‖ ≤ r := by
    intro l hl
    obtain ⟨C, hC, hAl⟩ := hA l hl
    rw [hAl]
    calc ‖(1 : E →L[ℝ] E) + (1 / (L : ℝ)) • C‖
        ≤ ‖(1 : E →L[ℝ] E)‖ + ‖(1 / (L : ℝ)) • C‖ := norm_add_le _ _
      _ ≤ 1 + K / L := by
        gcongr
        · exact ContinuousLinearMap.norm_id_le
        · rw [norm_smul, Real.norm_of_nonneg (by positivity), one_div, div_eq_inv_mul]
          gcongr
  have hphi : ∀ j ≤ m, ‖phi A m j‖ ≤ Real.exp K := by
    intro j hj
    refine (phi_norm_le A hAr hr0 m hm j hj).trans ?_
    have hr1 : r ≤ Real.exp (K / L) := by
      have := Real.add_one_le_exp (K / L)
      rw [hr]; linarith
    calc r ^ (m - j) ≤ Real.exp (K / L) ^ (m - j) := pow_le_pow_left₀ hr0 hr1 _
      _ = Real.exp ((m - j : ℕ) * (K / L)) := (Real.exp_nat_mul _ _).symm
      _ ≤ Real.exp K := by
        apply Real.exp_le_exp.2
        rw [mul_div_assoc', div_le_iff₀ hL0]
        have : ((m - j : ℕ) : ℝ) ≤ L := by exact_mod_cast (Nat.sub_le m j).trans hm
        nlinarith
  set s := ∑ j ∈ range m, ‖d j‖ with hs
  have hu1 : ‖u m‖ ≤ Real.exp K * (‖u 0‖ + s) := by
    have h0 : ‖phi A m 0 (u 0)‖ ≤ Real.exp K * ‖u 0‖ :=
      (ContinuousLinearMap.le_opNorm _ _).trans
        (mul_le_mul_of_nonneg_right (hphi 0 (Nat.zero_le m)) (norm_nonneg _))
    have h1 : ‖∑ j ∈ range m, phi A m (j + 1) (d j)‖ ≤ Real.exp K * s := by
      rw [hs, mul_sum]
      exact (norm_sum_le _ _).trans (sum_le_sum fun j hj =>
        (ContinuousLinearMap.le_opNorm _ _).trans
          (mul_le_mul_of_nonneg_right (hphi (j + 1) (mem_range.1 hj)) (norm_nonneg _)))
    rw [unroll A d u L hu m hm]
    linarith [norm_add_le (phi A m 0 (u 0)) (∑ j ∈ range m, phi A m (j + 1) (d j))]
  have hs2 : s ^ 2 ≤ L * ∑ l ∈ range L, ‖d l‖ ^ 2 := by
    calc s ^ 2 ≤ (range m).card * ∑ j ∈ range m, ‖d j‖ ^ 2 := sq_sum_le_card_mul_sum_sq
      _ ≤ L * ∑ l ∈ range L, ‖d l‖ ^ 2 := by
        rw [card_range]
        gcongr
  have hsq : ‖u m‖ ^ 2 ≤ 2 * Real.exp K ^ 2 * forcingSq L (u 0) d := by
    have hn : 0 ≤ ‖u m‖ := norm_nonneg _
    calc ‖u m‖ ^ 2 ≤ (Real.exp K * (‖u 0‖ + s)) ^ 2 := pow_le_pow_left₀ hn hu1 2
      _ = Real.exp K ^ 2 * (‖u 0‖ + s) ^ 2 := by ring
      _ ≤ Real.exp K ^ 2 * (2 * (‖u 0‖ ^ 2 + L * ∑ l ∈ range L, ‖d l‖ ^ 2)) := by
        gcongr
        nlinarith [sq_nonneg (‖u 0‖ - s)]
      _ = _ := by rw [forcingSq]; ring
  have hF : 0 ≤ forcingSq L (u 0) d := by
    rw [forcingSq]; positivity
  have : Real.sqrt 2 * Real.exp K * Real.sqrt (forcingSq L (u 0) d) =
      Real.sqrt (2 * Real.exp K ^ 2 * forcingSq L (u 0) d) := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_mul (by positivity), Real.sqrt_sq (Real.exp_pos K).le]
  rw [this]
  exact Real.le_sqrt_of_sq_le hsq

end NearIdentity

section PowerNearIdentity
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A per-block operator perturbation of order at most `L⁻¹` gives a depth-uniform
forced response.  This is the exponent-zero conclusion used by the scaling rule. -/
theorem forced_response_power_uniform (A : ℕ → ℕ → E →L[ℝ] E) {K p : ℝ}
    (hK : 0 ≤ K) (hp : p ≤ -1)
    (hA : ∀ L, 1 ≤ L → ∀ l < L, ‖A L l - 1‖ ≤ K * (L : ℝ) ^ p) :
    (∀ {L : ℕ}, 1 ≤ L → ∀ d u : ℕ → E,
        (∀ l < L, u (l + 1) = A L l (u l) + d l) → ∀ {m : ℕ}, m ≤ L →
          ‖u m‖ ≤ Real.sqrt 2 * Real.exp K * Real.sqrt (forcingSq L (u 0) d)) ∧
      responseDepthGain p = 0 := by
  constructor
  · intro L hL d u hu m hm
    apply forced_response_near_identity (A L) hK hL _ d u hu hm
    intro l hl
    let C : E →L[ℝ] E := (L : ℝ) • (A L l - 1)
    refine ⟨C, ?_, ?_⟩
    · have hL0 : (0 : ℝ) < L := by exact_mod_cast hL
      have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
      have hpow : (L : ℝ) ^ (1 + p) ≤ 1 :=
        Real.rpow_le_one_of_one_le_of_nonpos hL1 (by linarith)
      change ‖(L : ℝ) • (A L l - 1)‖ ≤ K
      rw [norm_smul, Real.norm_of_nonneg hL0.le]
      calc
        (L : ℝ) * ‖A L l - 1‖ ≤ (L : ℝ) * (K * (L : ℝ) ^ p) :=
          mul_le_mul_of_nonneg_left (hA L hL l hl) hL0.le
        _ = K * (L : ℝ) ^ (1 + p) := by
          rw [Real.rpow_add hL0, Real.rpow_one]
          ring
        _ ≤ K := by nlinarith
    · change A L l = 1 + (1 / (L : ℝ)) • ((L : ℝ) • (A L l - 1))
      rw [smul_smul]
      have hL0 : (0 : ℝ) < L := by exact_mod_cast hL
      have : (1 / (L : ℝ)) * L = 1 := by field_simp
      rw [this, one_smul, add_sub_cancel]
  · exact (responseDepthGain_rule p).1 hp

end PowerNearIdentity

end TensorEngine.HDepth
