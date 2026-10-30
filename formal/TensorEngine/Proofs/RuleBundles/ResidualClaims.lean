/- `ResidualClaims` for a real residual stack (see ResidualBundle.lean), and the three depth-sum readings as
   providers of its `hDsum` hypothesis. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleBundles.ResidualBundle
import TensorEngine.Proofs.RuleCheck.Link4Basic
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem ms_add2_le {m : ℕ} (x y : Fin m → ℝ) :
    Ops.meanSquare m (fun i => x i + y i) ≤ 2 * (Ops.meanSquare m x + Ops.meanSquare m y) := by
  simp only [Ops.meanSquare_eq]
  have e : 2 * ((∑ j, x j ^ 2) / m + (∑ j, y j ^ 2) / m) = 2 * (∑ j, x j ^ 2 + ∑ j, y j ^ 2) / m := by ring
  rw [e]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  calc ∑ j, (x j + y j) ^ 2 ≤ ∑ j, 2 * (x j ^ 2 + y j ^ 2) :=
        Finset.sum_le_sum fun j _ => by nlinarith [sq_nonneg (x j - y j)]
    _ = 2 * (∑ j, x j ^ 2 + ∑ j, y j ^ 2) := by rw [← Finset.mul_sum, Finset.sum_add_distrib]

section Main

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {n Lb : ℝ → ℕ}

/-- **`ResidualClaims` for a real residual stack.** Forward: claims.RESIDUAL_FORWARD (orthogonal branches).
    Change per channel: `(a + b)² ≤ 2 (a² + b²)` and the channel's depth sum `hDsum` (E ms(Σ_l ΔB_l) ≤ D · average of
    the blocks' E ms ΔB_l: coherent D = L² unconditionally, orthogonal D = L, equicorrelated D = L + ρ L², see
    `depthSum_*`); the stream's real change routed as `streamChg` (prop as is; prop_grown, shared and local summed,
    at most 3 times their sum). -/
theorem residualClaims_of_real {k d : Exp} {ods : Fin 4 → List Exp} (D : ResData Ω n Lb)
    (hL : SizeTheta A r Lb d)
    (hk2 : Upper A r (fun N => D.kf N ^ 2) k)
    (hX2 : ∀ N i, MemLp (fun ω => D.X N ω i) 2) (hB2 : ∀ N l i, MemLp (fun ω => D.B N l ω i) 2)
    (hDX2 : ∀ c N i, MemLp (fun ω => D.DX c N ω i) 2) (hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2)
    (horthX : ∀ N l, ∫ ω, cross (fun i => D.X N ω i) (fun i => D.B N l ω i) = 0)
    (horthB : ∀ N l l', l ≠ l' → ∫ ω, cross (fun i => D.B N l ω i) (fun i => D.B N l' ω i) = 0)
    (Dsum : Fin 4 → ℝ → ℝ) (hDnn : ∀ c, Nonneg (Dsum c)) (hDups : ∀ c, UpperSum A r (Dsum c) (ods c))
    (hDsum : ∀ c (N : ℝ), 1 ≤ N →
      ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i) ≤ Dsum c N * EQL Ω n Lb (D.DB c) N) :
    ResidualClaims A r D.qx D.qb D.qz k d ods := by
  have hchg2 : ∀ c N i, MemLp (fun ω => D.chg c N ω i) 2 := fun c N i => by
    have e : (fun ω => D.chg c N ω i) = fun ω => D.DX c N ω i + (∑ l, D.DB c N l ω i) * D.kf N := by
      funext ω; exact D.chg_eq c N ω i
    rw [e]
    exact (hDX2 c N i).add ((memLp_finsetSum _ fun l _ => hDB2 c N l i).mul_const _)
  have hmsY : ∀ c, MsInt Ω n (fun N ω i => (∑ l, D.DB c N l ω i) * D.kf N) := fun c =>
    msInt_of_memLp n _ fun N i => (memLp_finsetSum _ fun l _ => hDB2 c N l i).mul_const _
  have hzero : ∀ N, EQ Ω n (fun _ _ _ => (0 : ℝ)) N = 0 := fun N => by unfold EQ; simp [Ops.meanSquare_eq]
  -- the count L(N) is c(N) N^d with the ratio ρ(N) = L(N) / N^d between two positive constants: absorbed into kk
  obtain ⟨c1, c2, hc1, hc2, hρb⟩ := hL.ratio_bounds
  have hρ : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r Lb d N ∧ sizeRatio A r Lb d N ≤ c2 := fun N hN =>
    ⟨(hL.ratio_pos hN).le, (hρb N hN).2⟩
  have hLpos : ∀ N : ℝ, 1 ≤ N → (0 : ℝ) < Lb N := hL.pos
  refine ⟨D.qv, fun N => sizeRatio A r Lb d N * D.kf N ^ 2, fun N => N ^ val A r d, Dsum, 2 + 2 / c1, 3,
    upper_fmul hρ (fun N _ => sq_nonneg _) hk2,
    fun N _ => rfl, hDups,
    ⟨fun N hN => mul_nonneg (hL.ratio_pos hN).le (sq_nonneg _), EQ_nonneg n D.X, EQL_nonneg Ω n Lb D.B, fun c => ⟨hDnn c, CQ_nonneg n D.X D.DX c, ?_⟩⟩,
    fun N hN => ?_, fun c N hN => ?_, ⟨CQ_nonneg n _ _, EQ_nonneg n _, EQ_nonneg n _⟩,
    fun N _ => ⟨hzero N, hzero N⟩, fun N hN => ?_, fun N hN => ?_⟩
  · rw [ResData.chq_qb]; exact EQL_nonneg Ω n Lb _
  · -- the forward
    show EQ Ω n D.out N = EQ Ω n D.X N + N ^ val A r d * (sizeRatio A r Lb d N * D.kf N ^ 2) * EQL Ω n Lb D.B N
    rw [resData_out_forward D N (hX2 N) (hB2 N) (horthX N) (horthB N)]
    have hLN : (0 : ℝ) < Lb N := hLpos N hN
    have : ∑ l, ∫ ω, Ops.meanSquare (n N) (fun i => D.B N l ω i) = Lb N * EQL Ω n Lb D.B N := by
      unfold EQL; field_simp
    rw [this]
    have e := sizeRatio_mul (A := A) (r := r) Lb d hN
    rw [e]
    ring
  · -- the change in channel c
    show chq D.qv c N ≤ (2 + 2 / c1) * (chq D.qx c N + sizeRatio A r Lb d N * D.kf N ^ 2 * Dsum c N * chq D.qb c N)
    rw [ResData.qv, chq_CQ, ResData.qx, chq_CQ, ResData.chq_qb]
    have hY := EQ_le_two (D.chg c) (D.DX c) (fun N ω i => (∑ l, D.DB c N l ω i) * D.kf N)
      (msInt_of_memLp n _ fun N i => hDX2 c N i) (hmsY c) 2 (by norm_num) N (fun ω => by
        have e : D.chg c N ω = fun i => D.DX c N ω i + (∑ l, D.DB c N l ω i) * D.kf N := by
          funext i; exact D.chg_eq c N ω i
        rw [e]
        exact ms_add2_le _ _)
    have hEY : EQ Ω n (fun N ω i => (∑ l, D.DB c N l ω i) * D.kf N) N
        = D.kf N ^ 2 * ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i) := by
      unfold EQ
      simp_rw [ms_mul_const]
      rw [integral_const_mul]
    have hD := hDsum c N hN
    have hDn := hDnn c N hN
    have hb := EQL_nonneg Ω n Lb (D.DB c) N hN
    have ha := EQ_nonneg n (D.DX c) N hN
    have hk0 : 0 ≤ D.kf N ^ 2 := sq_nonneg _
    have h1 : D.kf N ^ 2 * ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i)
        ≤ D.kf N ^ 2 * (Dsum c N * EQL Ω n Lb (D.DB c) N) := mul_le_mul_of_nonneg_left hD hk0
    have h2 : 0 ≤ D.kf N ^ 2 * Dsum c N * EQL Ω n Lb (D.DB c) N := by positivity
    rw [hEY] at hY
    -- ρ ≥ c1: (2 / c1) ρ X ≥ 2 X for X = kf² Dsum avg ≥ 0
    have hρ1 : c1 ≤ sizeRatio A r Lb d N := (hρb N hN).1
    have h3 : 0 ≤ 2 / c1 := by positivity
    have h4 : 2 * (D.kf N ^ 2 * Dsum c N * EQL Ω n Lb (D.DB c) N)
        ≤ 2 / c1 * (sizeRatio A r Lb d N * D.kf N ^ 2 * Dsum c N * EQL Ω n Lb (D.DB c) N) := by
      have : 2 / c1 * sizeRatio A r Lb d N ≥ 2 := by
        rw [div_mul_eq_mul_div, ge_iff_le, le_div_iff₀ hc1]
        nlinarith
      nlinarith [mul_le_mul_of_nonneg_right this h2]
    have h5 : 0 ≤ sizeRatio A r Lb d N * D.kf N ^ 2 * Dsum c N * EQL Ω n Lb (D.DB c) N :=
      mul_nonneg (mul_nonneg (mul_nonneg (hL.ratio_pos hN).le hk0) hDn) hb
    nlinarith [mul_nonneg h3 ha, mul_nonneg h3 h5]
  · -- the stream's change through the init maps: the prop channel's
    show EQ Ω n (D.chg 2) N ≤ 3 * chq D.qv 2 N
    have := EQ_nonneg n (D.chg 2) N hN
    rw [ResData.qv, chq_CQ]
    linarith
  · -- through the grown maps: the sum of the prop_grown, shared and local channels' changes
    show EQ Ω n (streamChg D.chg 3) N ≤ 3 * (chq D.qv 3 N + chq D.qv 0 N + chq D.qv 1 N)
    have := EQ_add3_le (D.chg 3) (D.chg 0) (D.chg 1) (msInt_of_memLp n _ fun N i => hchg2 3 N i)
      (msInt_of_memLp n _ fun N i => hchg2 0 N i) (msInt_of_memLp n _ fun N i => hchg2 1 N i) N
    simpa [ResData.qv, chq_CQ, streamChg] using this

/-! ### the depth sums -/

/-- Coherent reading (ods = [depth], `sum_gains` aligned): E ms(Σ_l ΔB_l) ≤ L² · average, for ANY blocks. -/
theorem hDsum_coherent (D : ResData Ω n Lb) (hLpos : ∀ N : ℝ, 1 ≤ N → 0 < Lb N)
    (hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2) (c : Fin 4) (N : ℝ) (hN : 1 ≤ N) :
    ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i) ≤ (Lb N : ℝ) ^ 2 * EQL Ω n Lb (D.DB c) N := by
  have hLN : (0 : ℝ) < Lb N := by exact_mod_cast hLpos N hN
  have hy : ∀ l, Integrable (fun ω => Ops.meanSquare (n N) (fun i => D.DB c N l ω i)) := fun l => by
    simp only [Ops.meanSquare_eq]
    exact (integrable_finset_sum _ fun i _ => (hDB2 c N l i).integrable_sq).div_const _
  have h := depthSum_coherent (fun l i ω => D.DB c N l ω i) hy
  have : (Lb N : ℝ) ^ 2 * EQL Ω n Lb (D.DB c) N = (Lb N : ℝ) * ∑ l, ∫ ω, Ops.meanSquare (n N) (fun i => D.DB c N l ω i) := by
    unfold EQL; field_simp
  rw [this]; exact h

/-- Orthogonal reading (ods = [depth / 2], independent blocks): with E⟨ΔB_l, ΔB_l'⟩ = 0 (l ≠ l'),
    E ms(Σ_l ΔB_l) = L · average. -/
theorem hDsum_orth (D : ResData Ω n Lb) (hLpos : ∀ N : ℝ, 1 ≤ N → 0 < Lb N)
    (hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2)
    (horth : ∀ c N l l', l ≠ l' → ∫ ω, cross (fun i => D.DB c N l ω i) (fun i => D.DB c N l' ω i) = 0)
    (c : Fin 4) (N : ℝ) (hN : 1 ≤ N) :
    ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i) = (Lb N : ℝ) * EQL Ω n Lb (D.DB c) N := by
  have hLN : (0 : ℝ) < Lb N := by exact_mod_cast hLpos N hN
  rw [ms_sum_orth (fun l i ω => D.DB c N l ω i) (fun l i => hDB2 c N l i) (horth c N)]
  unfold EQL; field_simp

/-- Equicorrelated reading (K_eff = 1 / ρ): cross terms at most ρ · average: E ms(Σ_l ΔB_l) ≤ (L + ρ L²) · average. -/
theorem hDsum_corr (D : ResData Ω n Lb) (hLpos : ∀ N : ℝ, 1 ≤ N → 0 < Lb N)
    (hDB2 : ∀ c N l i, MemLp (fun ω => D.DB c N l ω i) 2) (ρ : ℝ → ℝ) (hρ : ∀ N, 0 ≤ ρ N)
    (hcorr : ∀ c N l l', l ≠ l' →
      ∫ ω, cross (fun i => D.DB c N l ω i) (fun i => D.DB c N l' ω i) ≤ ρ N * EQL Ω n Lb (D.DB c) N)
    (c : Fin 4) (N : ℝ) (hN : 1 ≤ N) :
    ∫ ω, Ops.meanSquare (n N) (fun i => ∑ l, D.DB c N l ω i)
      ≤ ((Lb N : ℝ) + ρ N * (Lb N : ℝ) ^ 2) * EQL Ω n Lb (D.DB c) N := by
  have hLN : (0 : ℝ) < Lb N := by exact_mod_cast hLpos N hN
  have h := ms_sum_corr (fun l i ω => D.DB c N l ω i) (fun l i => hDB2 c N l i) _ (hcorr c N)
  have e : ∑ l, ∫ ω, Ops.meanSquare (n N) (fun i => D.DB c N l ω i) = Lb N * EQL Ω n Lb (D.DB c) N := by
    unfold EQL; field_simp
  rw [e] at h
  have hb := EQL_nonneg Ω n Lb (D.DB c) N hN
  have : (Lb N : ℝ) * ((Lb N : ℝ) - 1) * (ρ N * EQL Ω n Lb (D.DB c) N)
      ≤ ρ N * (Lb N : ℝ) ^ 2 * EQL Ω n Lb (D.DB c) N := by
    have h0 : 0 ≤ ρ N * EQL Ω n Lb (D.DB c) N := mul_nonneg (hρ N) hb
    nlinarith [mul_nonneg h0 hLN.le]
  nlinarith

end Main

end TensorEngine.Rules.Bundles
