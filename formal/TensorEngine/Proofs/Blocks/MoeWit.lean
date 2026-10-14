/- Nondegeneracy witness for the mixture of experts with a GROWING number of experts (round 4, T10): `moeSpec`, one
   block = one expert (m experts of fixed hidden size df, a scalar router logit per expert, smooth gate). The program is
   single use without moments, so its limit row map is diagonal (`zG_singleUse`); the limit G-var of the output block
   reads gate(r) act(u) of the expert's own limit logit and hidden pre-activation, whose standard deviations are
   √(1/ds) (`bell_router`). Result `moe_expert_witness`: the block average of the output energy y_0² converges in
   probability to a STRICTLY POSITIVE limit whenever the gate and the activation are not identically zero. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.MoeTopK

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### Generic facts -/

/-- A Lipschitz function of a pseudo-Lipschitz function is pseudo-Lipschitz. -/
lemma PLx.lip1 {n : ℕ} (f : ℝ → ℝ) {C : ℝ} (hC : 0 ≤ C) (hf : ∀ x y, |f x - f y| ≤ C * |x - y|)
    {F : (Fin n → ℝ) → ℝ} (hF : PLx F) : PLx (fun v => f (F v)) := by
  refine PLx.comp_lip (r := 1) (g := fun u : Fin 1 → ℝ => f (u 0)) (s := fun _ v => F v) C ?_ (fun _ => hF)
  intro u u'
  refine (hf _ _).trans ?_
  have := norm_le_pi_norm (u - u') 0
  simp only [Pi.sub_apply, Real.norm_eq_abs] at this
  exact mul_le_mul_of_nonneg_left this hC

/-- A block channel of a diagonal limit row is linear, hence pseudo-Lipschitz, in ξ. -/
lemma plx_asmRow_diag {D n : ℕ} (ℓ : ℕ → ℝ) (t : ℕ) (c : Fin D) :
    PLx (fun ξ : Fin n → ℝ => asmRow D (diagRow ℓ ξ) t c) := by
  unfold asmRow
  refine PLx.sum _ fun b _ => ?_
  unfold rd diagRow
  split_ifs
  · exact (PLx.coord _).const_mul _
  · exact PLx.const 0

/-- The Gaussian mean square of a pseudo-Lipschitz function that is nonzero somewhere is positive. -/
lemma integral_sq_pos {n : ℕ} {F : (Fin n → ℝ) → ℝ} (hF : PLx F) (ξ0 : Fin n → ℝ) (h : F ξ0 ≠ 0) :
    0 < ∫ ξ, (F ξ) ^ 2 ∂(stdPi n) := by
  obtain ⟨L, p, hpl⟩ := hF
  have := openPos_stdPi n
  have hint := integrable_sq_of_pl hpl
  simp_rw [sq]
  exact integral_pos_of_integrable_nonneg_nonzero (μ := stdPi n) (x := ξ0)
    (hpl.continuous.mul hpl.continuous) hint (fun ξ => mul_self_nonneg _) (mul_ne_zero h h)

/-- rd of a diagonal row at a point supported on two coordinates. -/
lemma rd_diag_two {n : ℕ} (ℓ : ℕ → ℝ) (j1 j2 : ℕ) (a c : ℝ) (i : ℕ) (hi : i < n) :
    rd (diagRow ℓ (fun k : Fin n => if (k : ℕ) = j1 then a else if (k : ℕ) = j2 then c else 0)) i
      = ℓ i * (if i = j1 then a else if i = j2 then c else 0) := by
  unfold rd diagRow
  rw [dif_pos hi]

/-! ### The growing-expert MoE layer -/

variable (ds df : ℕ) (act gate : ℝ → ℝ) (hds : 0 < ds) (hdf : 0 < df)

lemma moe_singleUse : SingleUse (moeSpec ds df act gate hds hdf) 4 where
  lab := by
    intro w w' a a' b b' hl
    have h1 := finProdFinEquiv.injective hl
    have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
    exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩
  mat := by
    intro k k' hkk hk' heq
    have := congrArg Fin.val heq
    simp only [moeSpec, moeMat] at this
    split_ifs at this <;> simp at this <;> omega

lemma moe_psi : ∀ k m u, (moeSpec ds df act gate hds hdf).Ψ k m u = 0 := fun _ _ _ => rfl

/-- The standard deviation of the limit G-var of a stream readout block t ∈ {1, 2} (router, up projection). -/
lemma moe_bell_read {t : ℕ} (ht1 : 1 ≤ t) (ht2 : t ≤ 2) :
    bell (moeSpec ds df act gate hds hdf) (t * (max ds df * max ds df) + max ds df * 0) = Real.sqrt (1 / ds) := by
  have hD : 0 < max ds df := lt_max_of_lt_left hds
  have hdfD : df ≤ max ds df := le_max_right _ _
  rcases (show t = 1 ∨ t = 2 by omega) with rfl | rfl
  · have hb := bell_router (moeSpec ds df act gate hds hdf) (t := 1) Nat.one_pos rfl rfl (fun _ _ _ => rfl) rfl
      (by simp [moeSpec, moeMat, moeDI]) (by simp [moeSpec, moeMat, moeDO]; exact hds) (fun _ _ _ => rfl) rfl
      (by simp [moeSpec, moeMat, moeDI]; exact hds) ⟨0, hD⟩ (by simp [moeSpec, moeMat, moeDO])
    simp only [zero_add] at hb
    rw [hb]
    simp [moeSpec, moeMat, moeDI]
  · have hb := bell_router (moeSpec ds df act gate hds hdf) (t := 2) (by norm_num) rfl rfl (fun _ _ _ => rfl) rfl
      (by simp [moeSpec, moeMat, moeDI]) (by simp [moeSpec, moeMat, moeDO]; exact hds) (fun _ _ _ => rfl) rfl
      (by simp [moeSpec, moeMat, moeDI]; exact hds) ⟨0, hD⟩ (by simp [moeSpec, moeMat, moeDO]; exact hdf)
    simp only [zero_add] at hb
    rw [hb]
    simp [moeSpec, moeMat, moeDI]

lemma sqrt_inv_pos {ds : ℕ} (hds : 0 < ds) : 0 < Real.sqrt (1 / (ds : ℝ)) := by
  have : (0 : ℝ) < ds := by exact_mod_cast hds
  exact Real.sqrt_pos.2 (by positivity)

variable {act gate}

/-- The point supported on the router coordinate D² (value a) and the up-projection coordinate 2 D² (value c). -/
def moePt (D n : ℕ) (a c : ℝ) : Fin n → ℝ := fun k => if (k : ℕ) = 1 * (D * D) + D * 0 then a
  else if (k : ℕ) = 2 * (D * D) + D * 0 then c else 0

lemma asmRow_moePt {D n : ℕ} (hD : 0 < D) (ℓ : ℕ → ℝ) (a c : ℝ) (hn : 3 * (D * D) ≤ n) (t : ℕ) (ht1 : 1 ≤ t)
    (ht2 : t ≤ 2) :
    asmRow D (diagRow ℓ (moePt D n a c)) t ⟨0, hD⟩ = ℓ (t * (D * D) + D * 0) * (if t = 1 then a else c) := by
  have hDD : D ≤ D * D := Nat.le_mul_self D
  unfold asmRow
  rw [Finset.sum_eq_single ⟨0, hD⟩]
  · unfold rd diagRow moePt
    rw [dif_pos (by simp only [mul_zero, add_zero]; nlinarith)]
    simp only [mul_zero, add_zero]
    rcases (show t = 1 ∨ t = 2 by omega) with h | h
    · subst h
      simp
    · subst h
      have h21 : ¬ (2 * (D * D) = D * D) := by omega
      simp [h21]
  · intro b _ hb
    have hbv : (b : ℕ) ≠ 0 := fun h' => hb (Fin.ext h')
    have hbD := b.isLt
    unfold rd diagRow moePt
    split_ifs with h1 h2 h3
    · exfalso
      simp only [mul_zero, add_zero] at h2
      rcases (show t = 1 ∨ t = 2 by omega) with h | h <;> subst h <;> omega
    · exfalso
      simp only [mul_zero, add_zero] at h3
      rcases (show t = 1 ∨ t = 2 by omega) with h | h <;> subst h <;> omega
    · simp
    · rfl
  · intro h'
    exact absurd (Finset.mem_univ _) h'

/-- **The limit G-var of the output block is nondegenerate**: its standard deviation is positive when the gate and
    the activation are not identically zero. -/
lemma moe_bell_out_pos (Ca Cg : ℝ) (hCa : 0 ≤ Ca) (hCg : 0 ≤ Cg) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|)
    (hg : ∀ x y, |gate x - gate y| ≤ Cg * |x - y|) (hg0 : ∃ x, gate x ≠ 0) (ha0 : ∃ y, act y ≠ 0) :
    0 < bell (moeSpec ds df act gate hds hdf)
      (3 * (max ds df * max ds df) + (((⟨0, lt_max_of_lt_left hds⟩ : Fin (max ds df)) : ℕ)
        + max ds df * ((⟨0, lt_max_of_lt_left hds⟩ : Fin (max ds df)) : ℕ))) := by
  have hD : 0 < max ds df := lt_max_of_lt_left hds
  obtain ⟨x0, hx0⟩ := hg0
  obtain ⟨y0, hy0⟩ := ha0
  have hval : ((⟨0, hD⟩ : Fin (max ds df)) : ℕ) < (moeSpec ds df act gate hds hdf).outD 3 ∧
      ((⟨0, hD⟩ : Fin (max ds df)) : ℕ) < (moeSpec ds df act gate hds hdf).inD 3 := by
    simp only [Spec.outD, Spec.inD, moeSpec, moeMat, moeDO, moeDI]
    simp
    exact ⟨hds, hdf⟩
  have hσ : eσ (moeSpec ds df act gate hds hdf) (3 * (max ds df * max ds df) + (((⟨0, hD⟩ : Fin (max ds df)) : ℕ)
      + max ds df * ((⟨0, hD⟩ : Fin (max ds df)) : ℕ))) = 1 / Real.sqrt df := by
    unfold eσ
    rw [block_div (moeSpec ds df act gate hds hdf).hD 3 ⟨0, hD⟩ ⟨0, hD⟩]
    simp [moeSpec, moeMat, moeDI]
  rw [bell_eq, hσ]
  simp_rw [eφ_block (moeSpec ds df act gate hds hdf) 3 ⟨0, hD⟩ ⟨0, hD⟩, if_pos hval]
  refine Real.sqrt_pos.2 (integral_sq_pos ?_ (moePt (max ds df) _
    (x0 / bell (moeSpec ds df act gate hds hdf) (1 * (max ds df * max ds df) + max ds df * 0))
    (y0 / bell (moeSpec ds df act gate hds hdf) (2 * (max ds df * max ds df) + max ds df * 0))) ?_)
  · show PLx fun ξ => 1 / Real.sqrt df * (gate (rdc (fun s : Fin 3 => asmRow (max ds df)
      (diagRow (bell (moeSpec ds df act gate hds hdf)) ξ) s) 1 0) * act (rdc (fun s : Fin 3 => asmRow (max ds df)
      (diagRow (bell (moeSpec ds df act gate hds hdf)) ξ) s) 2 0))
    simp only [rdc, dif_pos (show 1 < 3 by norm_num), dif_pos (show 2 < 3 by norm_num), dif_pos hD]
    exact ((PLx.lip1 gate hCg hg (plx_asmRow_diag _ 1 _)).mul (PLx.lip1 act hCa ha (plx_asmRow_diag _ 2 _))).const_mul _
  · show 1 / Real.sqrt df * (gate (rdc (fun s : Fin 3 => asmRow (max ds df)
      (diagRow (bell (moeSpec ds df act gate hds hdf)) _) s) 1 0) * act (rdc (fun s : Fin 3 => asmRow (max ds df)
      (diagRow (bell (moeSpec ds df act gate hds hdf)) _) s) 2 0)) ≠ 0
    simp only [rdc, dif_pos (show 1 < 3 by norm_num), dif_pos (show 2 < 3 by norm_num), dif_pos hD]
    have hn : 3 * (max ds df * max ds df) ≤ 3 * (max ds df * max ds df) + (((⟨0, hD⟩ : Fin (max ds df)) : ℕ)
        + max ds df * ((⟨0, hD⟩ : Fin (max ds df)) : ℕ)) := Nat.le_add_right _ _
    rw [asmRow_moePt hD _ _ _ hn 1 le_rfl (by norm_num), asmRow_moePt hD _ _ _ hn 2 (by norm_num) le_rfl,
      if_pos rfl, if_neg (by norm_num)]
    have h1 := moe_bell_read ds df act gate hds hdf (t := 1) le_rfl (by norm_num)
    have h2 := moe_bell_read ds df act gate hds hdf (t := 2) (by norm_num) le_rfl
    rw [h1, h2, mul_div_cancel₀ _ (sqrt_inv_pos hds).ne', mul_div_cancel₀ _ (sqrt_inv_pos hds).ne']
    have : 0 < Real.sqrt df := Real.sqrt_pos.2 (by exact_mod_cast hdf)
    exact mul_ne_zero (by positivity) (mul_ne_zero hx0 hy0)

/-- **Growing-expert MoE witness.** m experts (one block each, fixed sizes ds, df), gate and activation Lipschitz and
    not identically zero: the block average of the output energy y_0² converges in probability to its limit
    (`block_master_free`), and the limit is STRICTLY POSITIVE. -/
theorem moe_expert_witness (Ca Cg : ℝ) (hCa : 0 ≤ Ca) (hCg : 0 ≤ Cg) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|)
    (hg : ∀ x y, |gate x - gate y| ≤ Cg * |x - y|) (hg0 : ∃ x, gate x ≠ 0) (ha0 : ∃ y, act y ≠ 0) :
    (∀ ε > 0, Tendsto (fun m => denseLaw (moeSpec ds df act gate hds hdf) m
        {Wd | ε ≤ |(∑ j, (rdc (bvars (moeSpec ds df act gate hds hdf) m Wd 4 j) 3 0) ^ 2) / m
          - blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => (rdc r 3 0) ^ 2)|}) atTop (𝓝 0)) ∧
    0 < blockLimit (moeSpec ds df act gate hds hdf) 4 (fun r => (rdc r 3 0) ^ 2) := by
  refine ⟨fun ε hε => block_master_free _ (moeSpec_blockPL ds df act gate hds hdf Ca Cg hCa hCg ha hg)
    (moeSpec_momentFree ds df act gate hds hdf) 4 _ (pl_test_rdc_sq 3 0) ε hε, ?_⟩
  have hD : 0 < max ds df := lt_max_of_lt_left hds
  unfold blockLimit
  have e : ∀ ξ, (rdc (blockZ (moeSpec ds df act gate hds hdf) 4 ξ) 3 0) ^ 2
      = (asmRow (max ds df) (diagRow (bell (moeSpec ds df act gate hds hdf)) ξ) 3 ⟨0, hD⟩) ^ 2 := by
    intro ξ
    unfold rdc
    rw [dif_pos (by norm_num), dif_pos hD, blockZ_singleUse (moe_singleUse ds df act gate hds hdf)
      (moe_psi ds df act gate hds hdf)]
  simp_rw [e]
  have hpos := moe_bell_out_pos ds df hds hdf Ca Cg hCa hCg ha hg hg0 ha0
  simp only [mul_zero, add_zero] at hpos
  have hn : 3 * (max ds df * max ds df) < 4 * (max ds df * max ds df) := by
    have := Nat.mul_pos hD hD
    omega
  refine integral_sq_pos (plx_asmRow_diag _ 3 _) (fun k => if (k : ℕ) = 3 * (max ds df * max ds df) then 1 else 0) ?_
  unfold asmRow
  rw [Finset.sum_eq_single ⟨0, hD⟩]
  · unfold rd diagRow
    rw [dif_pos (by simp only [mul_zero, add_zero]; exact hn)]
    simp only [mul_zero, add_zero, if_true, mul_one]
    exact hpos.ne'
  · intro b _ hb
    have hbv : (b : ℕ) ≠ 0 := fun h' => hb (Fin.ext h')
    unfold rd diagRow
    split_ifs with h1
    · simp only [mul_zero, add_zero, mul_ite, mul_one, mul_zero]
      rw [if_neg (by omega)]
    · rfl
  · intro h'
    exact absurd (Finset.mem_univ _) h'

end TensorEngine.Blocks
