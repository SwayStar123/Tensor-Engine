/- Instruction indices of the scalar CDC embedding. -/
import TensorEngine.Proofs.Blocks.CDCRecursion
import TensorEngine.Proofs.Blocks.CDCZdotReindex

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

def subIndex (k : ℕ) (a b : Fin D) : ℕ := k * (D * D) + ((b : ℕ) + D * (a : ℕ))

lemma subIndex_lt {k K : ℕ} (hk : k < K) (a b : Fin D) :
    subIndex k a b < K * (D * D) := by
  have ha := a.isLt
  have hb := b.isLt
  have hr : (b : ℕ) + D * a < D * D := by
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  unfold subIndex
  have h := Nat.mul_le_mul_right (D * D) hk
  nlinarith

lemma subIndex_strictMono (a b : Fin D) : StrictMono (fun k => subIndex k a b) := by
  intro k l h
  have hd : 0 < D := by have := a.isLt; omega
  have := Nat.mul_lt_mul_of_pos_right h (Nat.mul_pos hd hd)
  simpa only [subIndex] using Nat.add_lt_add_right this ((b : ℕ) + D * a)

lemma subIndex_div (k : ℕ) (a b : Fin D) : subIndex k a b / (D * D) = k :=
  block_div (by have := a.isLt; omega) k a b

lemma subIndex_sub (e : ℕ) :
    subIndex (e / (D * D)) (S.blocks.sub e).1 (S.blocks.sub e).2 = e := by
  have h := congrArg Fin.val (finProdFinEquiv.apply_symm_apply
    (⟨e % (D * D), Nat.mod_lt _ (Nat.mul_pos S.hD S.hD)⟩ : Fin (D * D)))
  change (S.blocks.sub e).2.val + D * (S.blocks.sub e).1.val = e % (D * D) at h
  unfold subIndex
  rw [h]
  simpa only [Nat.mul_comm] using Nat.div_add_mod e (D * D)

lemma eMat_subIndex (k : ℕ) (a b : Fin D) :
    eMat S.blocks (subIndex k a b) =
      S.blocks.lab (S.mat k) (if S.tr k then b else a) (if S.tr k then a else b) := by
  simp only [eMat, subIndex, block_div S.hD, sub_block]

lemma eTr_subIndex (k : ℕ) (a b : Fin D) :
    eTr S.blocks (subIndex k a b) = S.tr k := by
  simp only [eTr, subIndex, block_div S.hD]

lemma lab_eq_iff (w w' : Fin S.M) (a a' b b' : Fin D) :
    S.blocks.lab w a b = S.blocks.lab w' a' b' ↔ w = w' ∧ a = a' ∧ b = b' := by
  change finProdFinEquiv (finProdFinEquiv (w, a), b) =
    finProdFinEquiv (finProdFinEquiv (w', a'), b') ↔ _
  simp only [Equiv.apply_eq_iff_eq, Prod.mk.injEq]
  tauto

/-- Same-oriented square submatrix uses coincide exactly when the original matrix and both channels coincide. -/
lemma ecls_subIndex (k l : ℕ) (a b c d : Fin D) :
    cls (eMat S.blocks) (eTr S.blocks) (subIndex k a b) =
        cls (eMat S.blocks) (eTr S.blocks) (subIndex l c d) ↔
      cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c ∧ b = d := by
  rw [cls_eq_iff, cls_eq_iff, eMat_subIndex, eMat_subIndex, eTr_subIndex, eTr_subIndex, lab_eq_iff]
  cases hk : S.tr k <;> cases hl : S.tr l <;> simp [hk, hl] <;> tauto

/-- Opposite-oriented square uses exchange the two channel indices. -/
lemma eopp_subIndex (k l : ℕ) (a b c d : Fin D) :
    cls (eMat S.blocks) (eTr S.blocks) (subIndex k a b) =
        oppClass (eMat S.blocks) (eTr S.blocks) (subIndex l c d) ↔
      cls S.mat S.tr k = oppClass S.mat S.tr l ∧ a = d ∧ b = c := by
  rw [cls_eq_opp_iff, cls_eq_opp_iff, eMat_subIndex, eMat_subIndex, eTr_subIndex, eTr_subIndex, lab_eq_iff]
  cases hk : S.tr k <;> cases hl : S.tr l <;> simp [hk, hl] <;> tauto

/-- The square uses of one fixed channel pair are the ordered uses of the original oriented matrix. -/
lemma classReindex_subIndex (a b : Fin D) :
    ClassReindex (cls S.mat S.tr) (cls (eMat S.blocks) (eTr S.blocks)) (fun k => subIndex k a b) := by
  intro j k
  constructor
  · intro hj
    have h := (ecls_subIndex S (j / (D * D)) k
      (S.blocks.sub j).1 (S.blocks.sub j).2 a b).mp (by simpa only [subIndex_sub] using hj)
    refine ⟨j / (D * D), ?_, h.1⟩
    rw [← h.2.1, ← h.2.2]
    exact (subIndex_sub S j).symm
  · rintro ⟨s, rfl, hs⟩
    exact (ecls_subIndex S s k a b a b).mpr ⟨hs, rfl, rfl⟩

/-- A later original-matrix use reveals every one of its square submatrices. -/
lemma usedLater_subIndex {k l K : ℕ} (hkl : k < l) (hlK : l < K) (hmat : S.mat l = S.mat k)
    (a b : Fin D) : usedLater (eMat S.blocks) (K * (D * D)) (subIndex k a b) := by
  let c := if S.tr l = S.tr k then a else b
  let d := if S.tr l = S.tr k then b else a
  refine ⟨subIndex l c d, Finset.mem_Ioo.mpr ⟨?_, subIndex_lt hlK c d⟩, ?_⟩
  · have h1 := subIndex_lt hkl a b
    have h2 : l * (D * D) ≤ subIndex l c d := Nat.le_add_right _ _
    exact h1.trans_le h2
  · rw [eMat_subIndex, eMat_subIndex, hmat]
    cases hk : S.tr k <;> cases hl : S.tr l <;> simp [c, d, hk, hl]

lemma oppReindex_subIndex (j k : ℕ) (a b : Fin D) :
    cls (eMat S.blocks) (eTr S.blocks) j =
        oppClass (eMat S.blocks) (eTr S.blocks) (subIndex k a b) ↔
      ∃ s, j = subIndex s b a ∧ cls S.mat S.tr s = oppClass S.mat S.tr k := by
  constructor
  · intro hj
    have h := (eopp_subIndex S (j / (D * D)) k
      (S.blocks.sub j).1 (S.blocks.sub j).2 a b).mp (by simpa only [subIndex_sub] using hj)
    refine ⟨j / (D * D), ?_, h.1⟩
    rw [← h.2.1, ← h.2.2]
    exact (subIndex_sub S j).symm
  · rintro ⟨s, rfl, hs⟩
    exact (eopp_subIndex S s k b a a b).mpr ⟨hs, rfl, rfl⟩

/-- Summing earlier opposite square uses is summing earlier original uses with exchanged channels. -/
lemma opp_sum_subIndex {E : Type*} [AddCommMonoid E] (k : ℕ) (a b : Fin D) (f : ℕ → E) :
    (∑ j : Fin (subIndex k a b),
      if cls (eMat S.blocks) (eTr S.blocks) j =
          oppClass (eMat S.blocks) (eTr S.blocks) (subIndex k a b) then f j else 0) =
      ∑ s : Fin k, if cls S.mat S.tr s = oppClass S.mat S.tr k then f (subIndex s b a) else 0 := by
  have hs : (range (subIndex k a b)).filter
        (fun j => cls (eMat S.blocks) (eTr S.blocks) j =
          oppClass (eMat S.blocks) (eTr S.blocks) (subIndex k a b)) =
      ((range k).filter (fun s => cls S.mat S.tr s = oppClass S.mat S.tr k)).image
        (fun s => subIndex s b a) := by
    ext j
    simp only [mem_filter, mem_range, mem_image]
    constructor
    · rintro ⟨hj, hc⟩
      obtain ⟨s, rfl, hsc⟩ := (oppReindex_subIndex S j k a b).mp hc
      have hsle : s ≤ k := by
        have hdiv : subIndex s b a / (D * D) ≤ subIndex k a b / (D * D) :=
          Nat.div_le_div_right (Nat.le_of_lt hj)
        simpa only [subIndex_div] using hdiv
      have hsne : s ≠ k := by
        intro hsk
        subst s
        exact ((cls_eq_opp_iff S.mat S.tr).mp hsc).2 rfl
      exact ⟨s, ⟨lt_of_le_of_ne hsle hsne, hsc⟩, rfl⟩
    · rintro ⟨s, ⟨hsk, hc⟩, rfl⟩
      refine ⟨?_, (oppReindex_subIndex S _ k a b).mpr ⟨s, rfl, hc⟩⟩
      exact (subIndex_lt hsk b a).trans_le (Nat.le_add_right _ _)
  rw [Fin.sum_univ_eq_sum_range (fun j => if cls (eMat S.blocks) (eTr S.blocks) j =
        oppClass (eMat S.blocks) (eTr S.blocks) (subIndex k a b) then f j else 0),
    Fin.sum_univ_eq_sum_range (fun s => if cls S.mat S.tr s = oppClass S.mat S.tr k then f (subIndex s b a) else 0),
    ← sum_filter, hs, sum_image (fun _ _ _ _ he => (subIndex_strictMono b a).injective he), sum_filter]

end TensorEngine.Blocks.CDC
