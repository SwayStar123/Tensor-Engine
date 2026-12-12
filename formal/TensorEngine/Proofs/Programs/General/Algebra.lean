/- Equality and opposition of matrix classes. -/
import TensorEngine.Proofs.Programs.General.Defs

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

lemma cls_eq_iff {s t : ℕ} : cls mat tr s = cls mat tr t ↔ mat s = mat t ∧ tr s = tr t := by
  constructor
  · intro h
    have h1 := congrArg Fin.val h
    simp only [cls] at h1
    have hs := (mat s).isLt
    have ht := (mat t).isLt
    cases hts : tr s <;> cases htt : tr t <;> simp only [hts, htt, Bool.false_eq_true, if_false, if_true,
      add_zero] at h1 <;> first | exact ⟨Fin.ext (by omega), rfl⟩ | omega
  · rintro ⟨h1, h2⟩
    simp only [cls, h1, h2]

lemma cls_eq_opp_iff {s t : ℕ} : cls mat tr t = oppClass mat tr s ↔ mat t = mat s ∧ tr t ≠ tr s := by
  have hs := (mat s).isLt
  have ht := (mat t).isLt
  constructor
  · intro h
    have h1 := congrArg Fin.val h
    simp only [cls, oppClass] at h1
    cases hts : tr s <;> cases htt : tr t <;> simp only [hts, htt, Bool.false_eq_true, if_false, if_true,
      add_zero, fClass, bClass] at h1 <;> first | omega | exact ⟨Fin.ext (by omega), by simp⟩
  · rintro ⟨h1, h2⟩
    apply Fin.ext
    simp only [cls, oppClass, h1]
    cases hts : tr s <;> cases htt : tr t <;> simp_all [fClass, bClass]

lemma oppClass_eq_of_cls {s k : ℕ} (h : cls mat tr s = cls mat tr k) : oppClass mat tr s = oppClass mat tr k := by
  obtain ⟨h1, h2⟩ := (cls_eq_iff mat tr).1 h
  simp [oppClass, h1, h2]

lemma opp_of_opp {s t : ℕ} (h : cls mat tr t = oppClass mat tr s) : cls mat tr s = oppClass mat tr t := by
  rw [cls_eq_opp_iff] at h ⊢
  exact ⟨h.1.symm, Ne.symm h.2⟩

lemma cls_eq_of_opp {s t u : ℕ} (h1 : cls mat tr t = oppClass mat tr s) (h2 : cls mat tr u = oppClass mat tr t) :
    cls mat tr u = cls mat tr s := by
  rw [cls_eq_opp_iff] at h1 h2
  rw [cls_eq_iff]
  refine ⟨h2.1.trans h1.1, ?_⟩
  cases hs : tr s <;> cases ht : tr t <;> cases hu : tr u <;> simp_all

end TensorEngine.Programs
