/- A CDC channel's actual limit history is determined by its own assembled Gaussian history. -/
import TensorEngine.Proofs.Blocks.CDCZdotCompress

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

lemma inputClass_of_cls {t k : ℕ} (h : cls S.mat S.tr t = cls S.mat S.tr k) :
    S.inputClass t = S.inputClass k := by
  obtain ⟨hm, ht⟩ := (Programs.cls_eq_iff S.mat S.tr).mp h
  simp only [Spec.inputClass, hm, ht]

lemma inputClass_of_opp {t k : ℕ} (h : cls S.mat S.tr t = oppClass S.mat S.tr k) :
    S.inputClass t = S.outputClass k := by
  obtain ⟨hm, ht⟩ := (Programs.cls_eq_opp_iff S.mat S.tr).mp h
  simp only [Spec.inputClass, Spec.outputClass, hm]
  cases htk : S.tr k <;> cases htt : S.tr t <;> simp_all

lemma inD_eq_size_inputClass (k : ℕ) : S.blocks.inD k = S.size (S.inputClass k) := by
  cases ht : S.tr k <;> simp [Blocks.Spec.inD, Spec.inputClass, ht]

lemma outD_eq_size_outputClass (k : ℕ) : S.blocks.outD k = S.size (S.outputClass k) := by
  cases ht : S.tr k <;> simp [Blocks.Spec.outD, Spec.outputClass, ht]

/-- Simultaneous causality for the actual outputs and Gram-Schmidt input directions. No
    independence or covariance identification is assumed: the deterministic coefficients are those
    of the embedded program, including every zero pivot. -/
theorem blockZ_direction_congr_of_blockHat (hPL : BlockPL S.blocks)
    (hMF : BlockMomentFree S.blocks) {K : ℕ} (c : C) (a : Fin D)
    (ha : a.val < S.size c) (ξ ξ' : Fin (K * (D * D)) → ℝ)
    (hhat : ∀ k : Fin K, S.outputClass k = c → blockHat S k a ξ = blockHat S k a ξ') :
    ∀ k (hk : k < K),
      (S.outputClass k = c → blockZ S.blocks K ξ ⟨k, hk⟩ a =
        blockZ S.blocks K ξ' ⟨k, hk⟩ a) ∧
      (S.inputClass k = c → ∀ b : Fin D, b.val < S.blocks.outD k →
        embeddedDirection S K k b a ξ = embeddedDirection S K k b a ξ') := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro hk
    constructor
    · intro hc
      have hak : a.val < S.blocks.outD k := by
        rw [outD_eq_size_outputClass, hc]
        exact ha
      rw [blockZ_eq_hat_add_dot S hPL, blockZ_eq_hat_add_dot S hPL,
        hhat ⟨k, hk⟩ hc, blockDot_eq_directions S hPL hMF _ a hak,
        blockDot_eq_directions S hPL hMF _ a hak]
      congr 1
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with hop
      · have htc : S.inputClass t = c := (inputClass_of_opp S hop).trans hc
        have hz : (0 : ℕ) < S.blocks.outD t := by
          rw [outD_eq_size_outputClass]
          exact S.size_pos _
        rw [(ih t t.isLt (t.isLt.trans hk)).2 htc ⟨0, S.hD⟩ hz]
      · rfl
    · intro hc b hb
      have hak : a.val < S.blocks.inD k := by
        rw [inD_eq_size_inputClass, hc]
        exact ha
      let θ := thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
        (eψ S.blocks) (K * (D * D)) (K * (D * D))
      let state := stG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
        (K * (D * D)) θ ξ
      let state' := stG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
        (K * (D * D)) θ ξ'
      have hi : inpM (eσ S.blocks) (eφ S.blocks) θ (K * (D * D)) (subIndex k b a)
            (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
              (K * (D * D)) θ ξ) =
          inpM (eσ S.blocks) (eφ S.blocks) θ (K * (D * D)) (subIndex k b a)
            (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
              (K * (D * D)) θ ξ') := by
        simp only [subIndex]
        rw [embedded_input S hMF hk b a hb hak, embedded_input S hMF hk b a hb hak]
        congr 1
        unfold inputTest
        congr 2
        funext t
        by_cases ht : S.outputClass t = S.inputClass k
        · simp only [ht, ite_true, Spec.history, Fin.val_castLE]
          exact (ih t t.isLt (t.isLt.trans hk)).1 (ht.trans hc)
        · simp only [ht, ite_false]
      change sg state 1 (subIndex k b a) = sg state' 1 (subIndex k b a)
      rw [sg_dir_rec _ _ _ _ (subIndex_lt hk b a),
        sg_dir_rec _ _ _ _ (subIndex_lt hk b a), hi]
      congr 2
      rw [(classReindex_subIndex S b a).sum (subIndex_strictMono b a) k k
          (fun t => GenX.pg θ 0 (subIndex k b a) t * sg state 1 t),
        (classReindex_subIndex S b a).sum (subIndex_strictMono b a) k k
          (fun t => GenX.pg θ 0 (subIndex k b a) t * sg state' 1 t)]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with hcl
      · have htc : S.inputClass t = c := (inputClass_of_cls S hcl).trans hc
        have hbt : b.val < S.blocks.outD t := by
          rw [(dims_of_cls S hcl).1]
          exact hb
        change GenX.pg θ 0 _ _ * embeddedDirection S K t b a ξ =
          GenX.pg θ 0 _ _ * embeddedDirection S K t b a ξ'
        rw [(ih t t.isLt (t.isLt.trans hk)).2 htc b hbt]
      · rfl

/-- A scalar CDC history cannot see latent randomness outside its own assembled Gaussian history. -/
theorem history_congr_of_blockHat (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (c : C) (a : Fin D) (ha : a.val < S.size c)
    (ξ ξ' : Fin (K * (D * D)) → ℝ)
    (hhat : ∀ k : Fin K, S.outputClass k = c → blockHat S k a ξ = blockHat S k a ξ') :
    S.history c (blockZ S.blocks K ξ) a = S.history c (blockZ S.blocks K ξ') a := by
  funext k
  unfold Spec.history
  split_ifs with hc
  · exact (blockZ_direction_congr_of_blockHat S hPL hMF c a ha ξ ξ' hhat k k.isLt).1 hc
  · rfl

#print axioms blockZ_direction_congr_of_blockHat
#print axioms history_congr_of_blockHat

end TensorEngine.Blocks.CDC
