import TensorEngine.Proofs.Programs.OuterAS.Program

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M d : ℕ} (P : ScalarProgram M d)

/-- Deterministic width-dependent kernels can be passed to the existing clipping induction. -/
abbrev inputAtWidth {r : ℕ → ℕ} (ψ : ℕ → Outer.Kern r) (σ : ℕ → ℝ) : GenX.InMap :=
  fun {n} k G => Outer.xO r (ψ n) σ k G

variable {s : ℕ → Fin d → ℝ} {B : ℝ}
local notation "X" => inputAtWidth (fun n => P.kernel (s n)) P.scale
local notation "Xc" => fun t : ℝ => inputAtWidth (fun n => Outer.clipK t (P.kernel (s n))) P.scale

theorem momDom_rows_atWidth (hs : ∀ n, ‖s n‖ ≤ B) {a : ℕ} (b : ℕ) (hb : b ≤ a) (q : ℕ) :
    Outer.MomDom fun n (G : Fin n → Fin a → ℝ) =>
      Outer.momA q (Outer.row P.order (P.kernel (s n)) G b hb) := by
  sorry

theorem boundedLip_clipped_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ∀ t : ℝ, 1 ≤ t →
      ClipMom.BLip (Xc t) K (Λ * t ^ p) (Λ * t ^ p) := by
  sorry

open Finset Outer in
open ClipMom (vn vn_nonneg) in
theorem clipping_defect_stage (hs : ∀ n, ‖s n‖ ≤ B) (a e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n, 1 ≤ n → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * Outer.momA m G := by
  classical
  -- Choose the kernel constants on the whole scalar cube before fixing the width.
  have hB := (norm_nonneg (s 0)).trans (hs 0)
  choose _A L p _hL hcube using fun b => kernel_bounds_on_cube P b hB
  have hPL (b n : ℕ) : Limits.PLn (fun x : Slots b (P.order b) =>
      P.kernel (s n) b x.1 x.2) (L b) (p b) := (hcube b (s n) (hs n)).2
  let Ls := ∑ b ∈ range (a + 1), |L b|
  let ps := ∑ b ∈ range (a + 1), p b
  let ρ := ∑ b ∈ range (a + 1), P.order b
  have hmem (b : ℕ) (hb : b ≤ a) : b ∈ range (a + 1) := mem_range.2 (Nat.lt_succ_of_le hb)
  have hr (b : ℕ) (hb : b ≤ a) : P.order b ≤ ρ :=
    single_le_sum (f := P.order) (fun _ _ => Nat.zero_le _) (hmem b hb)
  have hLs : 0 ≤ Ls := sum_nonneg fun _ _ => abs_nonneg _
  -- Each of the a propagation steps costs at most a factor proportional to K^ps.
  let u := ps * a + e
  let q (b : ℕ) := p b + 1 + u
  let R (b : Fin (a + 1)) (n : ℕ) (G : Fin n → Fin a → ℝ) :=
    row P.order (P.kernel (s n)) G b (Nat.lt_succ_iff.1 b.isLt)
  let N (b : Fin (a + 1)) (n : ℕ) (G : Fin n → Fin a → ℝ) :=
    (|L b| * 2 ^ q b) ^ 2 * (momA (2 * q b) (R b n G) * momA (q b) (R b n G) ^ (2 * P.order b))
  -- Dominate the squared sum of the kernel-gap moment bounds by one G-var moment.
  have hN (b : Fin (a + 1)) : MomDom (N b) := by
    have hrow (j : ℕ) : MomDom (fun n G => momA j (R b n G)) :=
      momDom_rows_atWidth P hs b (Nat.lt_succ_iff.1 b.isLt) j
    exact ((hrow (2 * q b)).mul
      ((hrow (q b)).pow (fun _ _ => momA_nonneg _ _) (2 * P.order b))
      (fun _ _ => pow_nonneg (momA_nonneg _ _) _)).const_mul (sq_nonneg _)
  have hsum0 (n : ℕ) (G : Fin n → Fin a → ℝ) : 0 ≤ ∑ b, N b n G :=
    sum_nonneg fun _ _ => mul_nonneg (sq_nonneg _)
      (mul_nonneg (momA_nonneg _ _) (pow_nonneg (momA_nonneg _ _) _))
  obtain ⟨A, m, hA, hdom⟩ := (momDom_sum (F := N) univ (fun b _ => hN b)).pow hsum0 2
  let D : ℝ := 1 + Ls * 3 ^ ps * (1 + (ρ : ℝ))
  let F := P.scale a ^ 2 * ((a : ℝ) + 1) * (D ^ a) ^ 2
  refine ⟨F ^ 2 * A, m, mul_nonneg (sq_nonneg _) hA, ?_⟩
  intro K hK n hn G
  have hK0 : 0 < K := lt_of_lt_of_le zero_lt_one hK
  let ψ := P.kernel (s n)
  let ℓ := Ls * (3 * K) ^ ps
  have hℓ : 0 ≤ ℓ := mul_nonneg hLs (pow_nonneg (by positivity) _)
  -- All clipped kernels through line a share this Lipschitz bound.
  have hLip (b : ℕ) (hb : b ≤ a) (x y : Slots b (P.order b)) :
      |clipK K ψ b x.1 x.2 - clipK K ψ b y.1 y.2| ≤ ℓ * ‖x - y‖ := by
    refine (clipK_lip (hPL b n) hK0.le x y).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
    have hL : |L b| ≤ Ls := single_le_sum (f := fun j => |L j|) (fun _ _ => abs_nonneg _) (hmem b hb)
    have hp : p b ≤ ps := single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (hmem b hb)
    exact mul_le_mul hL ((pow_le_pow_left₀ (by positivity : 0 ≤ 1 + 2 * K)
      (by linarith : 1 + 2 * K ≤ 3 * K) (p b)).trans (pow_le_pow_right₀ (by linarith) hp))
      (by positivity) hLs
  have hamp : (1 + ℓ * (1 + (ρ : ℝ))) ^ a ≤ D ^ a * K ^ (ps * a) := by
    rw [pow_mul K ps a, ← mul_pow]
    refine pow_le_pow_left₀ (by positivity) ?_ a
    calc
      1 + ℓ * (1 + (ρ : ℝ)) ≤ K ^ ps + ℓ * (1 + (ρ : ℝ)) := add_le_add (one_le_pow₀ hK) le_rfl
      _ = D * K ^ ps := by
        dsimp only [ℓ, D]
        rw [mul_pow]
        ring
  let Δ := reg P.order ψ G a - reg P.order (clipK K ψ) G a
  let g (b : Fin (a + 1)) := vn (kgap ψ (clipK K ψ) G b (Nat.lt_succ_iff.1 b.isLt))
  -- With the same G on both sides, only the defects on the original rows propagate.
  have hΔ : vn Δ ≤ (∑ b, g b) * (D ^ a * K ^ (ps * a)) := by
    have hz (c : Fin a) : vn (fun i => G i c - G i c) = 0 := by
      simpa only [sub_self] using (ClipMom.vn_zero (n := n))
    have h := vn_reg_sub_le (ψ := ψ) (ψ' := clipK K ψ) hℓ hr hLip G G
    simp only [hz, sum_const_zero, mul_zero, zero_add] at h
    exact h.trans (mul_le_mul_of_nonneg_left hamp (sum_nonneg fun _ _ => vn_nonneg _))
  -- Cauchy–Schwarz and the one-kernel estimate retain the positive-width normalization.
  have hS : (∑ b, g b) ^ 2 / n ≤ ((a : ℝ) + 1) * (∑ b, N b n G) / (K ^ u) ^ 2 := by
    have hcs : (∑ b, g b) ^ 2 ≤ ((a : ℝ) + 1) * ∑ b, g b ^ 2 := by
      simpa using sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin (a + 1) => (1 : ℝ)) g
    calc
      _ ≤ (((a : ℝ) + 1) * ∑ b, g b ^ 2) / n := div_le_div_of_nonneg_right hcs (Nat.cast_nonneg n)
      _ = ((a : ℝ) + 1) * ∑ b, g b ^ 2 / n := by simp only [mul_div_assoc, sum_div]
      _ ≤ ((a : ℝ) + 1) * ∑ b, N b n G / (K ^ u) ^ 2 := by
        refine mul_le_mul_of_nonneg_left (sum_le_sum fun b _ => ?_) (by positivity)
        simpa only [g, N, R, ψ, q, div_pow, div_mul_eq_mul_div] using
          (vn_kgap_sq_le (ψ := ψ) (hPL b n) hK u G (Nat.lt_succ_iff.1 b.isLt))
      _ = _ := by simp only [mul_div_assoc, sum_div]
  have hx : Stab.ms (X a G - Xc K a G) = P.scale a ^ 2 * (vn Δ ^ 2 / n) := by
    rw [ClipMom.vn_sq]
    exact ms_smul_sub (P.scale a) (reg P.order ψ G a) (reg P.order (clipK K ψ) G a)
  -- Cancel the amplification against the extra ps*a powers in the kernel estimate.
  have hms : Stab.ms (X a G - Xc K a G) ≤ F * (∑ b, N b n G) / (K ^ e) ^ 2 := by
    rw [hx]
    calc
      _ ≤ P.scale a ^ 2 * (((∑ b, g b) ^ 2 / n) * (D ^ a * K ^ (ps * a)) ^ 2) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
        rw [div_mul_eq_mul_div, ← mul_pow]
        exact div_le_div_of_nonneg_right (pow_le_pow_left₀ (vn_nonneg _) hΔ 2) (Nat.cast_nonneg n)
      _ ≤ P.scale a ^ 2 * ((((a : ℝ) + 1) * (∑ b, N b n G) / (K ^ u) ^ 2) *
          (D ^ a * K ^ (ps * a)) ^ 2) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hS (sq_nonneg _)) (sq_nonneg _)
      _ = _ := by
        dsimp only [F, u]
        rw [pow_add]
        field_simp [hK0.ne'] <;> ring
  -- Squaring gives four powers of K^e, of which the statement needs only one.
  have hden : K ^ e ≤ ((K ^ e) ^ 2) ^ 2 := by
    rw [← pow_mul, ← pow_mul]
    exact pow_le_pow_right₀ hK (by omega)
  calc
    _ ≤ (F * (∑ b, N b n G) / (K ^ e) ^ 2) ^ 2 := pow_le_pow_left₀ (Stab.ms_nonneg _) hms 2
    _ = F ^ 2 / ((K ^ e) ^ 2) ^ 2 * (∑ b, N b n G) ^ 2 := by rw [div_pow, mul_pow, div_mul_eq_mul_div]
    _ ≤ F ^ 2 / K ^ e * (A * momA m G) :=
      mul_le_mul (div_le_div_of_nonneg_left (sq_nonneg _) (pow_pos hK0 _) hden)
        (hdom n hn G) (sq_nonneg _) (by positivity)
    _ = F ^ 2 * A / K ^ e * momA m G := by ring

theorem clipping_defect_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n a, a < K → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * (1 + ∑ b, (∑ i, |G i b| ^ m) / n) := by
  sorry

theorem clippable_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ClipMom.Clippable X Xc K Λ p := by
  obtain ⟨Λ, p, h⟩ := boundedLip_clipped_atWidth P hs K
  exact ⟨Λ, p, h, fun n a => Outer.meas_xO P.scale (kernPL_at P (s n)).meas n a,
    clipping_defect_atWidth P hs K⟩

/-- This diagonal uses a deterministic parameter at each width, so P71 applies directly. -/
theorem tight_rowMoment_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K q : ℕ) :
    Tight (fun n => matsLaw M n) (fun n W => Outer.momA q (P.rows K (s n) n W)) := by
  sorry

/-- The probability bound at one deterministic parameter is uniform in that parameter. -/
theorem rowMoment_tight_uniform (K q : ℕ) (hB : 0 ≤ B) (η : ℝ≥0∞) (hη : 0 < η) :
    ∃ t : ℝ, ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t < Outer.momA q (P.rows K c n W)} ≤ η := by
  sorry

end TensorEngine.Programs.OuterAS
