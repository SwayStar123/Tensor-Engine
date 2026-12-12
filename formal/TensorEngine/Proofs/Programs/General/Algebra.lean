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

end TensorEngine.Programs
