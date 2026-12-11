-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.SquareReadout
import TensorEngine.Proofs.VardimRate.BetaStar.VarianceReadoutMean
import TensorEngine.Proofs.VardimReal.RealRecursionStep
import TensorEngine.Proofs.Programs.Measurable.Projected

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Equality of square prefixes only needs the visible matrix tags, orientations, and input gate. -/
theorem square_prefix_compare (c : C) (S S' : Spec C) (k : ℕ)
    (hs : ∀ m, S.source m = c) (ht : ∀ m, S.target m = c)
    (hs' : ∀ m, S'.source m = c) (ht' : ∀ m, S'.target m = c)
    (hmat : ∀ j < k, (S.mat j).val = (S'.mat j).val) (htr : ∀ j < k, S.tr j = S'.tr j)
    (hφ : ∀ j < k, ∀ u, S.σ j*S.φ j 0 u = S'.σ j*S'.φ j 0 u) :
    S.stage (fun _ => 1) k = S'.stage (fun _ => 1) k ∧
      ∀ f : (Fin k → ℝ) → ℝ, S.realLimit (fun _ => 1) c f = S'.realLimit (fun _ => 1) c f := by
  let ρ : C → ℝ := fun _ => 1
  have hi (j : ℕ) : S.inputClass j = c := by cases h : S.tr j <;> simp [Spec.inputClass,h,hs,ht]
  have ho (j : ℕ) : S.outputClass j = c := by cases h : S.tr j <;> simp [Spec.outputClass,h,hs,ht]
  have hi' (j : ℕ) : S'.inputClass j = c := by cases h : S'.tr j <;> simp [Spec.inputClass,h,hs',ht']
  have ho' (j : ℕ) : S'.outputClass j = c := by cases h : S'.tr j <;> simp [Spec.outputClass,h,hs',ht']
  have hX {j : ℕ} (hj : j < k) {n : ℕ} (v : Fin n → ℝ) :
      S.rowInput v j = S'.rowInput v j := by
    simpa only [Spec.rowInput,hi,ho,hi',ho',if_pos rfl,if_true] using hφ j hj (fun t => if h : t.val < n then v ⟨t,h⟩ else 0)
  have hrow (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) (j : ℕ) (hj : j ≤ k) :
      S.row a h j = S'.row a h j := by
    induction j with
    | zero => rfl
    | succ j ih =>
      simp only [Spec.row,ih (Nat.le_of_succ_le hj)]
      congr 2
      exact sum_congr rfl fun i _ => by rw [hX (i.isLt.trans (by omega : j < k)) _]
  have huse {i j : ℕ} (hi : i < k) (hj : j < k) :
      S.mat i = S.mat j ↔ S'.mat i = S'.mat j := by
    simp only [← Fin.val_inj,hmat i hi,hmat j hj]
  have hrev {i j : ℕ} (hi : i < k) (hj : j < k) : S.reverse i j ↔ S'.reverse i j := by
    simp only [Spec.reverse,huse hj hi,htr _ hi,htr _ hj]
  have hsame {i j : ℕ} (hi : i < k) (hj : j < k) : S.sameClass i j ↔ S'.sameClass i j := by
    simp only [Spec.sameClass,huse hi hj,htr _ hi,htr _ hj]
  have hsEq (j : ℕ) (hj : j ≤ k) : S.stage ρ j = S'.stage ρ j := by
    induction j with
    | zero => rfl
    | succ j ih =>
      have hj' : j < k := hj
      let st := S'.stage ρ j
      rw [Spec.stage,Spec.stage,ih hj'.le]
      change Stage.step S ρ st j = Stage.step S' ρ st j
      have hscale (i : ℕ) : S.hatScale ρ i = 1 := by simp [Spec.hatScale,ρ]
      have hscale' (i : ℕ) : S'.hatScale ρ i = 1 := by simp [Spec.hatScale,ρ]
      have haspect : S.aspect ρ j = S'.aspect ρ j := by simp [Spec.aspect,ρ]
      have hXi (i : ℕ) (hi : i ≤ j) (h : ℕ → ℝ) : st.input S j i h = st.input S' j i h := by
        unfold Stage.input
        rw [hrow st.coef h j hj'.le,hX (hi.trans_lt hj') _]
      have hg : st.gram S j = st.gram S' j := by
        ext i l
        simp only [Stage.gram,Matrix.of_apply,hrev hj' (i.isLt.trans hj'),hrev hj' (l.isLt.trans hj'),
          hXi _ i.isLt.le,hXi _ l.isLt.le]
      have hb : st.cross S j = st.cross S' j := by
        funext i
        simp only [Stage.cross,hrev hj' (i.isLt.trans hj'),hXi _ le_rfl]
      unfold Stage.step
      congr 1
      · funext i l
        by_cases h : (i=j ∧ l≤j) ∨ (l=j ∧ i≤j)
        · have hi : i ≤ j := by omega
          have hl : l ≤ j := by omega
          simp only [if_pos h,hsame (hi.trans_lt hj') (hl.trans_lt hj'),
            hscale,hscale',hXi i hi,hXi l hl]
        · simp only [if_neg h]
      · funext i l
        simp only [Stage.coefVec,haspect,hg,hb]
  refine ⟨hsEq k le_rfl,fun f => ?_⟩
  unfold Spec.realLimit Spec.realRow
  rw [hsEq k le_rfl]
  simp only [ho,ho',if_pos rfl,if_true,hrow _ _ k le_rfl,ρ]

/-- A fresh forward or transpose slot has zero correction and is its Gaussian hat. -/
theorem fresh_limit_row (S : Spec C) (ρ : C → ℝ) (k : ℕ) {T : ℕ} (hk : k < T)
    (hfresh : ∀ l < k, S.mat l ≠ S.mat k) (z : EuclideanSpace ℝ (Fin T)) :
    S.realRow ρ T (S.outputClass k) z ⟨k,hk⟩ = z.ofLp ⟨k,hk⟩ := by
  have hb (l : Fin k) : (S.stage ρ k).cross S k l = 0 := by
    simp [Stage.cross,Spec.reverse,hfresh l l.isLt]
  have hCoef (l : Fin k) : (S.stage ρ T).coef k l = 0 := by
    rw [S.stage_coef_of_le ρ (Nat.succ_le_of_lt hk) (Nat.lt_succ_self _) l,
      S.stage_succ_coef,if_pos rfl,dif_pos l.isLt,Stage.coefVec,show (S.stage ρ k).cross S k = 0 from funext hb]
    simp
  change S.realRow ρ T (S.outputClass k) z (Fin.castLE (Nat.succ_le_of_lt hk) (Fin.last k)) = _
  unfold Spec.realRow
  simp only [Fin.val_castLE,Fin.val_last,if_pos rfl,S.row_castLE]
  rw [Spec.row,Fin.snoc_last]
  simp only [hCoef,zero_mul,sum_const_zero,add_zero,padHats,dif_pos hk,if_true]

/-- The scalar readout of a fresh unit-scale square slot has its input variance. -/
theorem fresh_limit_gain (c : C) (S : Spec C) (ρ : C → ℝ)
    {T k : ℕ} (hk : k < T) (hfresh : ∀ j < k, S.mat j ≠ S.mat k)
    (hOut : S.outputClass k = c) (hscale : S.hatScale ρ k = 1)
    {L : ℝ} {p : ℕ} (hPL : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (r : ℕ) :
    let Q := (S.stage ρ k).expect k fun h => ((S.stage ρ k).input S k k h)^2
    S.realLimit ρ c (fun u => absClip (u ⟨k,hk⟩)^r) = gainMean r Q := by
  let A := (S.stage ρ T).hatCov T
  let ν := multivariateGaussian 0 A
  let i : Fin T := ⟨k,hk⟩
  let Q := (S.stage ρ k).expect k fun h => ((S.stage ρ k).input S k k h)^2
  have hA : A.PosSemidef := S.stage_posSemidef ρ hPL hρ le_rfl
  have hQ : 0 ≤ Q := integral_nonneg fun _ => sq_nonneg _
  have hdiag : A i i = Q := by
    unfold A Stage.hatCov
    simp only [Matrix.of_apply,i]
    rw [S.stage_cov_of_le ρ (Nat.succ_le_of_lt hk) (Nat.lt_succ_self _) (Nat.lt_succ_self _),
      S.stage_succ_cov_new ρ k (Or.inl ⟨rfl,le_rfl⟩)]
    simp only [if_pos (show S.sameClass k k from ⟨rfl,rfl⟩),hscale,one_mul,Q,sq]
  have hLaw : ν.map (fun z => z.ofLp i) = gaussianReal 0 Q.toNNReal := by
    simpa only [ν,PiLp.zero_apply,hdiag] using
      (measurePreserving_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ (Fin T))) hA (i := i)).map_eq
  unfold Spec.realLimit
  rw [← hOut]
  simp_rw [fresh_limit_row S ρ k hk hfresh]
  rw [← gainMean_gaussian r Q hQ,← hLaw]
  have hm : AEStronglyMeasurable (fun x : ℝ => absClip x^r) (ν.map (fun z => z.ofLp i)) :=
    (absClip_continuous.pow r).aestronglyMeasurable
  exact (integral_map ((EuclideanSpace.proj (𝕜 := ℝ) i).measurable.aemeasurable) hm).symm

end TensorEngine.VardimReal.BetaStar
