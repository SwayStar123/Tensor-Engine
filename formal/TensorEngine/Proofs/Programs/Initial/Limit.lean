/- The limit of the initial vectors: the first d coordinates of the encoding's limit row map are the Gaussian row
   itself (`zG_enc_init`: a fresh matrix on the input 1 has limit pivot 1 and no other use of its classes), so
   the limit row of the initial vectors is μ + A ξ_(<d), ξ ~ N(0, I) (`zV_init`). -/
import TensorEngine.Proofs.Programs.General.X.MRowCvp
import TensorEngine.Proofs.Programs.Initial.Defs

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.IV

open GenX

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)

/-- An instruction t < k < d shares neither the class nor the opposite class of k. -/
lemma cls_enc_ne {t k : ℕ} (htk : t < k) (hk : k < d) :
    cls (encMat mat d) (encTr tr d) t ≠ cls (encMat mat d) (encTr tr d) k ∧
      cls (encMat mat d) (encTr tr d) t ≠ oppClass (encMat mat d) (encTr tr d) k := by
  have hm : ∀ s < d, ((encMat mat d s : Fin (M + d)) : ℕ) = M + s := fun s hs => by
    simp only [encMat, dif_pos hs]
  have ht : ∀ s < d, encTr tr d s = false := fun s hs => by simp only [encTr, if_pos hs]
  have hvt := hm t (by omega)
  have hvk := hm k hk
  have htt := ht t (by omega)
  have htk := ht k hk
  constructor
  · intro h
    have := congrArg Fin.val h
    simp only [cls, hvt, hvk, htt, htk, Bool.false_eq_true, if_false] at this
    omega
  · intro h
    have := congrArg Fin.val h
    simp only [cls, oppClass, bClass, hvt, hvk, htt, htk, Bool.false_eq_true, if_false] at this
    omega

/-- The coordinates s < d of the encoding's limit row map are the Gaussian row. -/
lemma zG_enc_init (K : ℕ) : ∀ k (e : Fin k → ℝ) (s : Fin k), (s : ℕ) < d →
    GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) e s = e s
  | 0, _, s, _ => s.elim0
  | k + 1, e, s, hs => by
      have hθ : thetaV mat tr σ φ ψ μ A K (k + 1) = GenX.growP (thetaV mat tr σ φ ψ μ A K k)
          (GenX.newRowStar (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) (encPsi μ A ψ) (d + K) k
            (thetaV mat tr σ φ ψ μ A K k)) := rfl
      induction s using Fin.lastCases with
      | cast s =>
        simp only [Fin.coe_castSucc] at hs
        have h := congrFun (GenX.init_zGM (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ)
          (thetaV mat tr σ φ ψ μ A K (k + 1)) e) s
        rw [hθ, GenX.restP_growP] at h
        simp only [Fin.init] at h
        rw [hθ, h, zG_enc_init K k (Fin.init e) s hs]
        rfl
      | last =>
        simp only [Fin.val_last] at hs
        have hne := fun t (htk : t < k) => cls_enc_ne mat tr htk hs
        have hpiv : GenX.pg (thetaV mat tr σ φ ψ μ A K (k + 1)) 0 k k = 1 := by
          rw [hθ, GenX.pg_growP_new _ _ 0 (Nat.lt_succ_self k)]
          simp only [GenX.newRowStar, Matrix.cons_val_zero]
          rw [cholRec_diag, Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).1, sub_zero]
          have h1 : ∀ ξ : Fin k → ℝ, GenX.inpM (encSig σ d) (encPhi μ A φ) (thetaV mat tr σ φ ψ μ A K k) k k
              (GenX.zG (encMat mat d) (encTr tr d) (encSig σ d) (encPhi μ A φ) k (thetaV mat tr σ φ ψ μ A K k) ξ)
              = 1 := fun ξ => by
            simp only [GenX.inpM, dif_pos le_rfl, encSig, encPhi, if_pos hs, if_neg (show ¬ d ≤ k by omega), mul_one]
          simp only [GenX.gramG, h1, mul_one, integral_const, probReal_univ, smul_eq_mul, Real.sqrt_one]
        simp only [GenX.zG, GenX.stG, Fin.snoc_last, Matrix.cons_val_zero, GenX.newG, GenX.aRow]
        rw [Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).1,
          Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).2,
          Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hne t t.isLt).2, hpiv, GenX.eg_last]
        ring

/-- **The limit of the initial vectors.** The limit row's first d coordinates are μ + A ξ_(<d). -/
theorem zV_init (K : ℕ) (ξ : Fin (d + K) → ℝ) (i : Fin d) :
    zV mat tr σ φ ψ μ A K ξ (Fin.castAdd K i) = μ i + ∑ l, A i l * ξ (Fin.castAdd K l) := by
  simp only [zV, encRow, Fin.val_castAdd, i.isLt, ↓reduceDIte]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [eg, dif_pos (by omega)]
  exact congrArg _ (zG_enc_init mat tr σ φ ψ μ A K (d + K) ξ ⟨l, by omega⟩ l.isLt)

end TensorEngine.Programs.IV
