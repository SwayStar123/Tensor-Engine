/- Four nonconstant Gaussian channel tests witness the CDC factorization theorem. -/
import TensorEngine.Proofs.Blocks.CDCFactorMoments
import TensorEngine.Proofs.Blocks.CDCRegularity
import TensorEngine.Proofs.Blocks.SingleUse
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX Programs.GenX.NonSmooth

abbrev fourExpansion : Spec Bool 4 := expansion 4 (by decide)

lemma fourExpansion_regular : BlockPL fourExpansion.blocks :=
  blockPL_of_jointPL (expansion_jointPL 4 (by decide)).1 (expansion_jointPL 4 (by decide)).2

lemma fourExpansion_free : BlockMomentFree fourExpansion.blocks :=
  momentFree_blocks (expansion_momentFree 4 (by decide))

lemma fourExpansion_single : SingleUse (expSpec 4 (by decide)) 1 := by
  constructor
  · intro w w' a a' b b' h
    have h1 := finProdFinEquiv.injective h
    have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
    exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩
  · intro k k' hkk hk'
    omega

/-- The four forward channels are the four distinct Gaussian coordinates 0, 4, 8 and 12. -/
theorem fourExpansion_gaussian (b : Fin 4) (ξ : Fin 16 → ℝ) :
    blockZ fourExpansion.blocks 1 ξ 0 b = ξ ⟨4 * b, by omega⟩ := by
  rw [expansion_blocks]
  rw [blockZ_singleUse fourExpansion_single (by intros; rfl)]
  have hb : ∀ a : Fin 4, bell (expSpec 4 (by decide)) (a + 4 * b) = if a = 0 then 1 else 0 := by
    intro a
    have h := bell_embed (S := expSpec 4 (by decide)) (by intros; rfl) rfl rfl b a
    change bell (expSpec 4 (by decide)) (0 * (4 * 4) + (a + 4 * b)) =
      (if (b : ℕ) < 4 ∧ (a : ℕ) < 1 then 1 else 0) at h
    simp only [Nat.zero_mul, Nat.zero_add, b.isLt, true_and, Nat.lt_one_iff] at h
    convert h using 1
    simp only [Fin.ext_iff]
    rfl
  unfold asmRow
  change (∑ a : Fin 4, rd (diagRow (bell (expSpec 4 (by decide))) ξ)
    (0 * (4 * 4) + ((a : ℕ) + 4 * b))) = _
  have he : ∀ a : Fin 4, rd (diagRow (bell (expSpec 4 (by decide))) ξ)
      (0 * (4 * 4) + ((a : ℕ) + 4 * b)) = if a = 0 then ξ ⟨4 * b, by omega⟩ else 0 := by
    intro a
    have hi : (a : ℕ) + 4 * b < 16 := by omega
    simp only [Nat.zero_mul, Nat.zero_add, rd, dite_eq_left hi, diagRow, hb]
    split_ifs with h
    · subst a
      simp
    · simp
  simp_rw [he]
  simp

def forwardSquare (u : Fin 1 → ℝ) : ℝ := u 0 ^ 2

lemma forwardSquare_pl : PLx forwardSquare := by
  change PLx (fun u : Fin 1 → ℝ => u 0 ^ 2)
  simpa only [sq] using (PLx.coord (0 : Fin 1)).mul (PLx.coord (0 : Fin 1))

/-- The random factor used in each of the four factors of the limit product. -/
def fourFactor (b : Fin 4) (ξ : Fin 16 → ℝ) : ℝ :=
  channelTest fourExpansion true b forwardSquare (blockZ fourExpansion.blocks 1 ξ)

lemma fourFactor_eq (b : Fin 4) (ξ : Fin 16 → ℝ) : fourFactor b ξ = ξ ⟨4 * b, by omega⟩ ^ 2 := by
  unfold fourFactor channelTest forwardSquare
  have hh : fourExpansion.history true (blockZ fourExpansion.blocks 1 ξ) b 0 =
      blockZ fourExpansion.blocks 1 ξ 0 b := by
    have ho : fourExpansion.outputClass 0 = true := rfl
    change (if fourExpansion.outputClass 0 = true then blockZ fourExpansion.blocks 1 ξ 0 b else 0) = _
    rw [ho]
    rfl
  change (fourExpansion.history true (blockZ fourExpansion.blocks 1 ξ) b 0) ^ 2 = _
  rw [hh, fourExpansion_gaussian]

theorem fourFactor_mean (b : Fin 4) : ∫ ξ, fourFactor b ξ ∂stdPi 16 = 1 := by
  simp_rw [fourFactor_eq, sq]
  simpa using integral_coord_mul 16 (⟨4 * b, by omega⟩ : Fin 16) ⟨4 * b, by omega⟩

theorem fourFactor_secondMoment (b : Fin 4) : ∫ ξ, fourFactor b ξ ^ 2 ∂stdPi 16 = 3 := by
  have hm := map_coord (⟨4 * b, by omega⟩ : Fin 16)
  have hi := integral_map (μ := stdG (Fin 16))
    (φ := fun ξ : Fin 16 → ℝ => ξ ⟨4 * b, by omega⟩)
    (f := fun x : ℝ => x ^ 4) (measurable_pi_apply _).aemeasurable
    (measurable_id.pow_const 4).aestronglyMeasurable
  rw [hm] at hi
  simp_rw [fourFactor_eq, ← pow_mul]
  exact hi.symm.trans (by simpa using Limits.integral_pow_four_gaussianReal 1)

/-- Every factor is nonconstant even modulo Gaussian null sets (mean 1, second moment 3). -/
theorem fourFactor_nonconstant (b : Fin 4) (c : ℝ) :
    ¬ (fourFactor b =ᵐ[stdPi 16] fun _ => c) := by
  intro h
  have h1 : (1 : ℝ) = c := by
    rw [← fourFactor_mean b, integral_congr_ae h]
    simp
  have h2 : (3 : ℝ) = c ^ 2 := by
    rw [← fourFactor_secondMoment b,
      integral_congr_ae (h.mono fun ξ hξ => congrArg (fun x : ℝ => x ^ 2) hξ)]
    simp
  rw [← h1] at h2
  norm_num at h2

/-- The marginal test has mean one in the four-channel CDC. -/
theorem fourExpansion_classLimit : classLimit fourExpansion 1 true forwardSquare = 1 := by
  rw [classLimit_of_channel fourExpansion_regular fourExpansion_free 1 true (0 : Fin 4) forwardSquare forwardSquare_pl]
  exact fourFactor_mean 0

/-- The product of the four squared forward channels has expectation one in the limit. -/
theorem fourExpansion_factorization :
    blockLimit fourExpansion.blocks 1 (classProductTest fourExpansion true (fun _ => forwardSquare)) = 1 := by
  rw [classLimit_factorization_all fourExpansion_regular fourExpansion_free 1 true
    (fun _ => forwardSquare) (fun _ => forwardSquare_pl)]
  simp [fourExpansion_classLimit]

#print axioms fourExpansion_gaussian
#print axioms fourFactor_mean
#print axioms fourFactor_secondMoment
#print axioms fourFactor_nonconstant
#print axioms fourExpansion_classLimit
#print axioms fourExpansion_factorization

end TensorEngine.Blocks.CDC
