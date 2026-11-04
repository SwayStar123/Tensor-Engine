/- Input/direction cross moments for the scalar CDC Gram-Schmidt recursion, including zero pivots. -/
import TensorEngine.Proofs.Blocks.CDCClassFunction
import TensorEngine.Proofs.Blocks.CDCFactorMoments
import TensorEngine.Proofs.Blocks.CDCScalarDirection

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

section Bilinear

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {N : ℕ}
  (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (c : ℕ → Fin N) (X : ℕ → E)

/-- A Gram-Schmidt direction has the corresponding triangular input moment. Future directions
    are orthogonal to earlier inputs, and zero pivots require no nondegeneracy assumption. -/
lemma gsVec_input_moment (hB : ∀ x y, B x y = B y x) (hpos : ∀ x, 0 ≤ B x x)
    (i t : ℕ) (hc : c i = c t) :
    B (X i) (gsVec B c X (c t) t) = cholRec c (gramB B X) i t := by
  by_cases hti : t < i
  · have h := (gs_bilin0 B c X hB hpos (u := i) (gsVec B c X (c i))
      (fun s _ _ => gsVec_eq B c X (c i) s)).1 t hti hc.symm i le_rfl rfl hti
    simpa only [hc] using h
  let L := cholRec c (gramB B X)
  let D := gsVec B c X (c t)
  let R (s : ℕ) := X s - ∑ r : Fin s, if c r = c t then L s r • D r else 0
  have hD (s : ℕ) : D s = (L s s)⁻¹ • R s := gsVec_eq B c X (c t) s
  obtain ⟨hA, hO, hR, _⟩ := gs_bilin0 B c X hB hpos (u := t) D
    (fun s _ _ => hD s)
  have hRD : ∀ r < t, c r = c t → B (R t) (D r) = 0 := by
    intro r hr hrc
    dsimp only [R]
    rw [map_sub, LinearMap.sub_apply, hA r hr hrc t le_rfl rfl hr, bil_sum_ite_l]
    have h := bil_orth_sum0 (B := B) (c := c) D (fun r => L r r ≠ 0) hr hrc
      (fun s hs hsc s' hs' hsc' => hO s' hs' hsc' s hs hsc) (fun s => L t s)
    rw [bil_sum_ite_r] at h
    rw [show (∑ s : Fin t, if c s = c t then L t s * B (D s) (D r) else 0) =
        ∑ s : Fin t, if c s = c t then L t s * B (D r) (D s) else 0 from
      Finset.sum_congr rfl fun s _ => by split_ifs <;> simp [hB (D s) (D r)], h]
    by_cases h0 : L r r = 0
    · simp only [h0, ne_eq, not_true_eq_false, ite_false]
      rw [cholRec_lt_same c _ hr hrc]
      change (_ / L r r) - 0 = 0
      rw [h0, div_zero, sub_self]
    · change L t r - (if L r r ≠ 0 then L t r else 0) = 0
      rw [if_pos h0, sub_self]
  have hRX : ∀ j < t, c j = c t → B (R t) (X j) = 0 := by
    intro j hj hjc
    have he : X j = R j + ∑ r : Fin j, if c r = c t then L j r • D r else 0 :=
      (sub_add_cancel _ _).symm
    rw [he, map_add, bil_sum_ite_r]
    have hs : (∑ r : Fin j, if c r = c t then L j r * B (R t) (D r) else 0) = 0 :=
      Finset.sum_eq_zero fun r _ => by
        split_ifs with hrc
        · rw [hRD r (r.isLt.trans hj) hrc, mul_zero]
        · rfl
    rw [hs, add_zero]
    by_cases h0 : L j j = 0
    · have hn : B (R j) (R j) = 0 := by
        rw [show B (R j) (R j) = L j j ^ 2 from hR j hj.le hjc, h0]
        ring
      exact psd_orth B hB hpos hn _
    · have he' : R j = L j j • D j := by
        rw [hD j, smul_smul, mul_inv_cancel₀ h0, one_smul]
      rw [he', map_smul, smul_eq_mul, hRD j hj hjc, mul_zero]
  rcases eq_or_lt_of_le (Nat.le_of_not_gt hti) with hit | hit
  · subst i
    have hRR : B (R t) (R t) = L t t ^ 2 := hR t le_rfl rfl
    have hXR : B (X t) (R t) = L t t ^ 2 := by
      have he : X t = R t + ∑ r : Fin t, if c r = c t then L t r • D r else 0 :=
        (sub_add_cancel _ _).symm
      rw [he, map_add, LinearMap.add_apply, bil_sum_ite_l, hRR]
      rw [Finset.sum_eq_zero (fun r _ => by
        split_ifs with hrc
        · rw [hB (D r) (R t), hRD r r.isLt hrc, mul_zero]
        · rfl), add_zero]
    change B (X t) (D t) = L t t
    rw [hD, map_smul, smul_eq_mul, hXR]
    by_cases hz : L t t = 0
    · simp [hz]
    · field_simp
  · change B (X i) (D t) = _
    rw [hD, map_smul, smul_eq_mul, hB, hRX i hit hc, mul_zero,
      cholRec_gt c _ hit]

end Bilinear

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

private def scalarClassInput (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (b : Fin (S.size c)) (i : ℕ) : plSub (K * (D * D)) :=
  ⟨fun ξ => scalarInput S K i
      (S.history c (blockZ S.blocks K ξ) (Fin.castLE (S.size_le c) b)), by
    obtain ⟨L, p, h⟩ := blockTest_pl_limit hPL
      (channelTest_pl c b (scalarInput_pl S hPL hMF K i))
    exact LocPL.of_pl h⟩

private lemma scalarClassInput_gram (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (c : C) (b : Fin (S.size c)) {i j : ℕ} (hi : i < K) (hj : j < K)
    (hij : cls S.mat S.tr i = cls S.mat S.tr j) (hic : S.inputClass i = c) :
    gramB (l2Form (K * (D * D))) (scalarClassInput S hPL hMF K c b) i j =
      scalarGram S K i j := by
  have hm := ((Programs.cls_eq_iff S.mat S.tr).mp hij).1
  have hn : 0 ≤ (S.size (S.source (S.mat i)) : ℝ) := Nat.cast_nonneg _
  have hs : (1 / Real.sqrt (S.size (S.source (S.mat i)))) ^ 2 =
      (S.size (S.source (S.mat i)) : ℝ)⁻¹ := by
    rw [one_div, inv_pow, Real.sq_sqrt hn]
  change (∫ ξ, scalarInput S K i (S.history c (blockZ S.blocks K ξ) _) *
    scalarInput S K j (S.history c (blockZ S.blocks K ξ) _) ∂stdPi _) = _
  simp only [scalarInput, dif_pos hi, dif_pos hj, ← hm]
  have he (x y : ℝ) : (1 / Real.sqrt (S.size (S.source (S.mat i))) * x) *
      (1 / Real.sqrt (S.size (S.source (S.mat i))) * y) =
      (S.size (S.source (S.mat i)) : ℝ)⁻¹ * (x * y) := by rw [← hs]; ring
  simp_rw [he]
  rw [integral_const_mul, scalarGram, dif_pos hi, dif_pos hj]
  congr 1
  unfold inputCov
  rw [hic, classLimit_of_channel hPL hMF K c b _
    ((inputTest_pl S hPL hMF i hi.le).mul (inputTest_pl S hPL hMF j hj.le))]
  rfl

private lemma scalarClassInput_chol (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (c : C) (b : Fin (S.size c)) {k : ℕ} (hk : k < K)
    (hc : S.inputClass k = c) (s : ℕ) :
    cholRec (cls S.mat S.tr)
      (gramB (l2Form (K * (D * D))) (scalarClassInput S hPL hMF K c b)) k s =
      scalarChol S K k s := by
  apply cholRec_congr_class k
  intro i hi j hj hic hjc
  exact scalarClassInput_gram S hPL hMF c b (hi.trans_lt hk) (hj.trans_lt hk)
    (hic.trans hjc.symm) ((inputClass_of_cls S hic).trans hc)

private lemma scalarClassInput_gs (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (c : C) (b : Fin (S.size c)) {k : ℕ} (hk : k < K)
    (hc : S.inputClass k = c) (ξ : Fin (K * (D * D)) → ℝ) :
    (gsVec (l2Form (K * (D * D))) (cls S.mat S.tr)
      (scalarClassInput S hPL hMF K c b) (cls S.mat S.tr k) k).val ξ =
      scalarDirection S K k (S.history c (blockZ S.blocks K ξ) (Fin.castLE (S.size_le c) b)) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    let X := scalarClassInput S hPL hMF K c b
    let B := l2Form (K * (D * D))
    have hd := congrArg (fun f : plSub (K * (D * D)) => f.val ξ)
      (gsVec_eq B (cls S.mat S.tr) X (cls S.mat S.tr k) k)
    simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, Submodule.coe_sub,
      Pi.sub_apply, Submodule.coe_sum, Finset.sum_apply, apply_ite] at hd
    rw [hd, scalarDirection_rec]
    rw [scalarClassInput_chol S hPL hMF c b hk hc k]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs with htc
    · rw [scalarClassInput_chol S hPL hMF c b hk hc t]
      have htclass := (inputClass_of_cls S htc).trans hc
      have htg := ih t t.isLt (t.isLt.trans hk) htclass
      rw [← htc]
      exact congrArg (fun z : ℝ => scalarChol S K k t * z) htg
    · rfl

/-- The source-normalized scalar input and direction have exactly their Cholesky cross moment.
    This holds for every pair in the same oriented matrix class; in particular a future direction
    has zero cross moment by triangularity. -/
theorem integral_scalarInput_scalarDirection (hPL : BlockPL S.blocks)
    (hMF : BlockMomentFree S.blocks) {K : ℕ} (i t : Fin K)
    (hc : cls S.mat S.tr i = cls S.mat S.tr t) (b : Fin D)
    (hb : b.val < S.blocks.inD i) :
    (∫ ξ, scalarInput S K i (S.history (S.inputClass i) (blockZ S.blocks K ξ) b) *
      scalarDirection S K t (S.history (S.inputClass i) (blockZ S.blocks K ξ) b)
      ∂stdPi (K * (D * D))) = scalarChol S K i t := by
  have hbsize : b.val < S.size (S.inputClass i) := by
    rwa [inD_eq_size_inputClass] at hb
  let b' : Fin (S.size (S.inputClass i)) := ⟨b.val, hbsize⟩
  have hbcast : Fin.castLE (S.size_le (S.inputClass i)) b' = b := Fin.ext rfl
  let X := scalarClassInput S hPL hMF K (S.inputClass i) b'
  let B := l2Form (K * (D * D))
  have hB : ∀ f g, B f g = B g f := by
    intro f g
    change (∫ ξ, f.val ξ * g.val ξ ∂stdPi _) = ∫ ξ, g.val ξ * f.val ξ ∂stdPi _
    simp only [mul_comm]
  have hpos : ∀ f, 0 ≤ B f f := by
    intro f
    exact integral_nonneg fun ξ => mul_self_nonneg (f.val ξ)
  calc
    _ = B (X i) (gsVec B (cls S.mat S.tr) X (cls S.mat S.tr t) t) := by
      rw [l2Form_apply]
      apply integral_congr_ae
      filter_upwards [] with ξ
      change _ = scalarInput S K i (S.history (S.inputClass i) (blockZ S.blocks K ξ)
        (Fin.castLE (S.size_le (S.inputClass i)) b')) *
        (gsVec B (cls S.mat S.tr) X (cls S.mat S.tr t) t).val ξ
      rw [scalarClassInput_gs S hPL hMF (S.inputClass i) b' t.isLt
        (inputClass_of_cls S hc.symm) ξ, hbcast]
    _ = _ := (gsVec_input_moment B (cls S.mat S.tr) X hB hpos i t hc).trans
      (scalarClassInput_chol S hPL hMF (S.inputClass i) b' i.isLt rfl t)

theorem integral_scalarDirection_scalarInput (hPL : BlockPL S.blocks)
    (hMF : BlockMomentFree S.blocks) {K : ℕ} (i t : Fin K)
    (hc : cls S.mat S.tr i = cls S.mat S.tr t) (b : Fin D)
    (hb : b.val < S.blocks.inD i) :
    (∫ ξ, scalarDirection S K t (S.history (S.inputClass i) (blockZ S.blocks K ξ) b) *
      scalarInput S K i (S.history (S.inputClass i) (blockZ S.blocks K ξ) b)
      ∂stdPi (K * (D * D))) = scalarChol S K i t := by
  simpa only [mul_comm] using integral_scalarInput_scalarDirection S hPL hMF i t hc b hb

#print axioms gsVec_input_moment
#print axioms integral_scalarInput_scalarDirection
#print axioms integral_scalarDirection_scalarInput

end TensorEngine.Blocks.CDC
