/- τ*_0 = 0 (continuation of `Tau0B.lean`): `cStar_zero` (the limit coefficient of the transposed use on the forward use is 0)
   and `momStarN_tau_zero`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Exec
import TensorEngine.Proofs.NormLimit.InitScale
import TensorEngine.Proofs.NormLimit.Tau0A
import TensorEngine.Proofs.NormLimit.Tau0B
import TensorEngine.Proofs.Programs.NonSmooth.MlpInit

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Tau

variable (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ)

/-- h* = 0: the second slot of every limit parameter row vanishes. -/
lemma pgStar_one {K k m : ℕ} (hkm : k < m) {t : ℕ} (ht : t < k + 1) :
    GenX.pg (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T) K m)
      1 k t = 0 := by
  rw [GenX.pg_thetaStarGM_stage _ _ _ _ _ (Nat.succ_le_of_lt hkm) 1 (Nat.lt_succ_self k) ht]
  show GenX.pg (GenX.growP _ _) 1 k t = 0
  rw [GenX.pg_growP_new _ _ 1 ht]
  simp [GenX.newRowStar]

/-- The limit coefficient of the transposed use of W_0 at step 0 on its forward use vanishes: E[ξ_f ℓ'(f*) v act'(h2)] = 0
    because v is an independent mean-zero Gaussian coordinate. -/
lemma cStar_zero (K : ℕ) :
    GenX.pg (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T) K
      (bI T 0 + 1)) 2 (bI T 0) (fI T 0) = 0 := by
  have hf : fI T 0 < bI T 0 + 1 := by rw [fI_zero, bI_zero]; omega
  show GenX.pg (GenX.growP _ _) 2 (bI T 0) (fI T 0) = 0
  rw [GenX.pg_growP_new _ _ 2 hf]
  simp only [GenX.newRowStar, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
  rw [if_pos (cls_fI_opp T), Finset.sum_eq_zero (fun (x : Fin (bI T 0)) _ => if_neg (cls_bI_first T x x.isLt)), sub_zero]
  set θk := GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T) K
    (bI T 0) with hθk
  have hfk : fI T 0 < bI T 0 := by rw [fI_zero, bI_zero]; omega
  have h1k : 1 < bI T 0 := by rw [bI_zero]; omega
  have hz1 : ∀ ξ : Fin (bI T 0) → ℝ,
      GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (bI T 0) θk ξ ⟨1, h1k⟩
        = GenX.pg θk 0 1 1 * ξ ⟨1, h1k⟩ := fun ξ =>
    GenX.zG_first_use _ _ _ _ (matN_first_one T) (bI T 0) h1k θk ξ
  have hzf : ∀ ξ : Fin (bI T 0) → ℝ,
      GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (bI T 0) θk ξ ⟨fI T 0, hfk⟩
        = GenX.pg θk 0 (fI T 0) (fI T 0) * ξ ⟨fI T 0, hfk⟩ := fun ξ =>
    GenX.zG_first_use _ _ _ _ (matN_first_fI T) (bI T 0) hfk θk ξ
  set mE : ℕ → ℝ := fun b => if h : b < bI T 0 then GenX.pg θk 4 b b else 0 with hmE
  have hpt : ∀ ξ : Fin (bI T 0) → ℝ,
      GenX.aRow (matN T) (trN T) θk (GenX.stG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (bI T 0) θk ξ)
        (eg ξ) (fI T 0)
        * GenX.inpM (fun _ => 1) (phiN act dact dl s η γ T) θk (bI T 0) (bI T 0)
          (GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (bI T 0) θk ξ)
      = (dl (mE (oI T 0)) * GenX.pg θk 0 1 1) *
        ((fun x : ℝ => x * dact (GenX.pg θk 0 (fI T 0) (fI T 0) * x)) (ξ ⟨fI T 0, hfk⟩) * (fun x : ℝ => x) (ξ ⟨1, h1k⟩)) := by
    intro ξ
    have hA : GenX.aRow (matN T) (trN T) θk (GenX.stG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T)
        (bI T 0) θk ξ) (eg ξ) (fI T 0) = ξ ⟨fI T 0, hfk⟩ := by
      unfold GenX.aRow
      rw [Finset.sum_eq_zero, sub_zero, show eg ξ (fI T 0) = ξ ⟨fI T 0, hfk⟩ by unfold eg; rw [dif_pos hfk]]
      intro t _
      split_ifs
      · rw [pgStar_one act dact dl s η γ T hfk (Nat.lt_succ_of_lt t.isLt), zero_mul]
      · rfl
    have hI : GenX.inpM (fun _ => 1) (phiN act dact dl s η γ T) θk (bI T 0) (bI T 0)
        (GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (bI T 0) θk ξ)
        = dl (mE (oI T 0)) * (GenX.pg θk 0 1 1 * ξ ⟨1, h1k⟩)
          * dact (GenX.pg θk 0 (fI T 0) (fI T 0) * ξ ⟨fI T 0, hfk⟩) := by
      unfold GenX.inpM
      rw [dif_pos le_rfl, one_mul, phiN_bI]
      unfold d2N vN
      rw [h2N_eq]
      simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
      have e2 : ∀ j (hj : j < bI T 0), eg (fun c : Fin (bI T 0) => GenX.zG (matN T) (trN T) (fun _ => 1)
          (phiN act dact dl s η γ T) (bI T 0) θk ξ (Fin.castLE (le_refl (bI T 0)) c)) j
          = GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (bI T 0) θk ξ ⟨j, hj⟩ := by
        intro j hj
        unfold eg
        rw [dif_pos hj]
        rfl
      have e1 : eg (fun b : Fin (bI T 0) => GenX.pg θk 4 b b) (oI T 0) = mE (oI T 0) := rfl
      rw [e1, e2 1 h1k, e2 _ hfk, hz1 ξ, hzf ξ]
    rw [hA, hI]
    ring
  simp only [hpt]
  have hab : (⟨fI T 0, hfk⟩ : Fin (bI T 0)) ≠ ⟨1, h1k⟩ := by
    intro h
    have := congrArg Fin.val h
    simp only at this
    rw [fI_zero] at this
    omega
  rw [integral_const_mul, NonSmooth.integral_stdPi_two hab (fun x : ℝ => x * dact (GenX.pg θk 0 (fI T 0) (fI T 0) * x))
    (fun x : ℝ => x), integral_id_gaussianReal]
  simp


/-- **τ*_0 = 0: at initialisation the limit of ⟨γ δx1_0, act(h1_0)⟩_n is 0.** -/
theorem momStarN_tau_zero (ha : Lip act) :
    momStarN act dact dl s η γ T (tauI T 0) = 0 := by
  have hmeq : tauI T 0 = bI T 0 + 1 := by unfold tauI bI idxN; simp; omega
  have hm : bI T 0 < tauI T 0 := by rw [hmeq]; omega
  have hm0 : 0 < tauI T 0 := by omega
  set θ := GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T)
    (kN T) (tauI T 0) with hθ
  have hZB : ∀ ξ : Fin (tauI T 0) → ℝ,
      GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (tauI T 0) θ ξ ⟨bI T 0, hm⟩
        = GenX.pg θ 0 (bI T 0) (bI T 0) * ξ ⟨bI T 0, hm⟩ := by
    intro ξ
    refine zG_coord_free (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (cls_bI_first T) (tauI T 0) hm θ ξ
      (fun t ht => pgStar_one act dact dl s η γ T hm (Nat.lt_succ_of_lt ht)) ?_
    intro t ht hc
    have htf := cls_opp_bI T t ht hc
    subst htf
    rw [hθ, GenX.pg_thetaStarGM_stage _ _ _ _ _ (show bI T 0 + 1 ≤ tauI T 0 by omega) 2 (Nat.lt_succ_self _)
      (Nat.lt_succ_of_lt ht)]
    exact cStar_zero act dact dl s η γ T (kN T)
  unfold momStarN GenX.momStar
  have hz : ∀ ξ : Fin (tauI T 0) → ℝ,
      psiN act dact dl s η γ T (tauI T 0)
        (fun c : Fin (tauI T 0) => GenX.pg (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T)
          (psiN act dact dl s η γ T) (kN T) (tauI T 0)) 4 c c)
        (GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (tauI T 0)
          (GenX.thetaStarG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (psiN act dact dl s η γ T)
            (kN T) (tauI T 0)) ξ)
      = (γ * GenX.pg θ 0 (bI T 0) (bI T 0)) * (ξ ⟨bI T 0, hm⟩ * act (ξ ⟨0, hm0⟩)) := by
    intro ξ
    rw [psiN_tauI]
    have hdx : dxN act dact s η γ T (eg (GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T)
        (tauI T 0) θ ξ)) (eg fun c : Fin (tauI T 0) => GenX.pg θ 4 c c) 0
        = GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (tauI T 0) θ ξ ⟨bI T 0, hm⟩ := by
      unfold dxN
      simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
      unfold eg
      rw [dif_pos hm]
    rw [hdx, h1N_zero, hZB ξ]
    have h0 : eg (GenX.zG (matN T) (trN T) (fun _ => 1) (phiN act dact dl s η γ T) (tauI T 0) θ ξ) 0 = ξ ⟨0, hm0⟩ := by
      unfold eg
      rw [dif_pos hm0]
      exact zG_N_first act dact dl s η γ T (K := kN T) hm0 ξ
    rw [h0]
    ring
  simp_rw [hz]
  rw [integral_const_mul]
  have hne : (⟨0, hm0⟩ : Fin (tauI T 0)) ≠ ⟨bI T 0, hm⟩ := by
    intro h
    have := congrArg Fin.val h
    simp only at this
    rw [bI_zero] at this
    omega
  obtain ⟨L, p, hpl⟩ := ((plx_coord (⟨0, hm0⟩ : Fin (tauI T 0))).comp ha).pl
  rw [integral_coord_mul_eq_zero (⟨bI T 0, hm⟩ : Fin (tauI T 0)) (F := fun ξ : Fin (tauI T 0) → ℝ => act (ξ ⟨0, hm0⟩))
    hpl (fun ξ x => by simp [Function.update_of_ne hne]), mul_zero]

end Tau

end TensorEngine.Programs.NormNet
