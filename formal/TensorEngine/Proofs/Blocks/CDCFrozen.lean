/- Freezing a CDC program at its deterministic limit moments commutes with the square embedding. -/
import TensorEngine.Proofs.Blocks.CDCRegularity
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- Original instruction t's deterministic limit moment, read at its embedded moment stage. -/
def limitMoment (K t : ℕ) : ℝ :=
  momStar (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
    (K * (D * D)) (t * (D * D))

/-- Freeze scalar inputs at the original limit moments. Moment maps and all dimension classes
    are preserved; inputs after the requested horizon are set to zero. -/
def frozen (K : ℕ) : Spec C D :=
  { S with φ := fun k _ u => if k < K then S.φ k (fun t => limitMoment S K t) u else 0 }

lemma frozen_jointPL (hφ : JointPL S.φ) (K : ℕ) : JointPL (frozen S K).φ := by
  change JointPL (fun k (_ : Fin k → ℝ) u =>
    if k < K then S.φ k (fun t => limitMoment S K t) u else 0)
  exact jointPL_of_pl (fun k _ => hφ.pl_moments k _)

lemma frozen_momentFree (K : ℕ) : MomentFree (frozen S K).φ := fun _ _ _ _ => rfl

lemma frozen_blockPL (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (K : ℕ) :
    BlockPL (frozen S K).blocks :=
  blockPL_of_jointPL (frozen_jointPL S hφ K) hψ

lemma frozen_eMat (K : ℕ) : eMat (frozen S K).blocks = eMat S.blocks := rfl
lemma frozen_eTr (K : ℕ) : eTr (frozen S K).blocks = eTr S.blocks := rfl
lemma frozen_eσ (K : ℕ) : eσ (frozen S K).blocks = eσ S.blocks := rfl
lemma frozen_eψ (K : ℕ) : eψ (frozen S K).blocks = eψ S.blocks := rfl

private lemma mrect_limitMoment (K e : ℕ) :
    mrect D (fun t : Fin e => momStar (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D)) t) (e / (D * D)) =
      fun t : Fin (e / (D * D)) => limitMoment S K t := by
  funext t
  have hN : 0 < D * D := Nat.mul_pos S.hD S.hD
  have ht : t.val * (D * D) < e :=
    (Nat.mul_lt_mul_of_pos_right t.isLt hN).trans_le (Nat.div_mul_le_self e (D * D))
  simp only [mrect, rd, dite_eq_left ht, limitMoment]

/-- The CDC freeze is exactly the established square-program freeze, including padded channels. -/
theorem frozen_eφ (K : ℕ) :
    eφ (frozen S K).blocks = phiFrozen (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D)) := by
  funext e μ u
  have hN : 0 < D * D := Nat.mul_pos S.hD S.hD
  have hk : e / (D * D) < K ↔ e < K * (D * D) := Nat.div_lt_iff_lt_mul hN
  unfold phiFrozen
  by_cases he : e < K * (D * D)
  · rw [ite_eq_left he]
    unfold eφ
    change (if (S.blocks.sub e).1.val < S.blocks.outD (e / (D * D)) ∧
      (S.blocks.sub e).2.val < S.blocks.inD (e / (D * D)) then
        (if e / (D * D) < K then S.φ (e / (D * D))
          (fun t => limitMoment S K t)
          (S.history (S.inputClass (e / (D * D)))
            (fun t : Fin (e / (D * D)) => asmRow D u t) (S.blocks.sub e).2) else 0)
      else 0) =
      if (S.blocks.sub e).1.val < S.blocks.outD (e / (D * D)) ∧
          (S.blocks.sub e).2.val < S.blocks.inD (e / (D * D)) then
        S.blocks.Φ (e / (D * D))
          (mrect D (fun t : Fin e => momStar (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
            (eφ S.blocks) (eψ S.blocks) (K * (D * D)) t) (e / (D * D)))
          (fun t : Fin (e / (D * D)) => asmRow D u t) (S.blocks.sub e).2
      else 0
    rw [ite_eq_left (hk.mpr he), mrect_limitMoment]
    rfl
  · rw [ite_eq_right he]
    unfold eφ
    change (if (S.blocks.sub e).1.val < S.blocks.outD (e / (D * D)) ∧
      (S.blocks.sub e).2.val < S.blocks.inD (e / (D * D)) then
        (if e / (D * D) < K then _ else 0) else 0) = 0
    rw [ite_eq_right (fun h => he (hk.mp h))]
    split_ifs <;> rfl

/-- The original and scalar-frozen CDC programs have exactly the same assembled limit row.
    This algebraic limit identity needs neither rank stability nor moment-free original inputs. -/
theorem blockZ_frozen (K : ℕ) :
    blockZ (frozen S K).blocks K = blockZ S.blocks K := by
  let mat := eMat S.blocks
  let tr := eTr S.blocks
  let σ := eσ S.blocks
  let φ := eφ S.blocks
  let ψ := eψ S.blocks
  let E := K * (D * D)
  funext ξ t
  change asmRow D (GenX.zG mat tr σ (eφ (frozen S K).blocks) E
      (thetaStarG mat tr σ (eφ (frozen S K).blocks) ψ E E) ξ) t =
    asmRow D (GenX.zG mat tr σ φ E (thetaStarG mat tr σ φ ψ E E) ξ) t
  rw [frozen_eφ S K, thetaStar_frozen mat tr σ φ ψ E le_rfl,
    zG_frozen mat tr σ φ ψ le_rfl _ (fun b hb => pg_star4_eq mat tr σ φ ψ hb)]

theorem classLimit_frozen (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) :
    classLimit (frozen S K) K c f = classLimit S K c f := by
  unfold classLimit blockLimit
  rw [blockZ_frozen]
  rfl

/-- The frozen constants satisfy the scalar CDC moment recursion of the original program.
    They are proved expectations of the original class law, not free parameters. -/
theorem limitMoment_eq_classLimit (hPL : BlockPL S.blocks) {K k : ℕ} (hk : k < K) :
    limitMoment S K k = classLimit S K (S.momentClass k)
      (fun r => S.ψ k (fun t => limitMoment S K t) (fun t => r (Fin.castLE hk.le t))) := by
  let mat := eMat S.blocks
  let tr := eTr S.blocks
  let σ := eσ S.blocks
  let φ := eφ S.blocks
  let ψ := eψ S.blocks
  let E := K * (D * D)
  have hN : 0 < D * D := Nat.mul_pos S.hD S.hD
  have hE : k * (D * D) < E := Nat.mul_lt_mul_of_pos_right hk hN
  have hφ := jointPL_eφ S.blocks hPL
  have hψ := jointPL_eψ S.blocks hPL
  change momStar mat tr σ φ ψ E (k * (D * D)) = _
  rw [momStar_full mat tr σ hE ((measurable_of_jointPL hψ _).comp
    (measurable_const.prodMk (continuous_zGM mat tr σ hφ _).measurable))]
  unfold classLimit blockLimit
  apply integral_congr_ae
  filter_upwards [] with ξ
  rw [eψ_block]
  have hm : mrect D (fun t : Fin (k * (D * D)) => momStar mat tr σ φ ψ E t) k =
      fun t : Fin k => limitMoment S K t := by
    funext t
    have ht := Nat.mul_lt_mul_of_pos_right t.isLt hN
    simp only [mrect, rd, dite_eq_left ht]
    rfl
  rw [hm]
  have hu : (fun t : Fin k => asmRow D
      (fun s : Fin (k * (D * D)) => GenX.zG mat tr σ φ E
        (thetaStarG mat tr σ φ ψ E E) ξ (Fin.castLE hE.le s)) t) =
      fun t : Fin k => blockZ S.blocks K ξ (Fin.castLE hk.le t) := by
    funext t
    exact asmRow_restrict hE.le _ (Nat.mul_le_mul_right (D * D) t.isLt)
  rw [hu]
  rfl

#print axioms frozen_eφ
#print axioms blockZ_frozen
#print axioms classLimit_frozen
#print axioms limitMoment_eq_classLimit

end TensorEngine.Blocks.CDC
