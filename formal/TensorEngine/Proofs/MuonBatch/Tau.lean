/- τ*_w > 0 for every step w < T (the limit Frobenius moment of the batch Muon Nesterov input), for any Lipschitz
   normalisation map (`tau_pos`), and then for the executed program (`tau_exec_pos`, by induction on w: τ*_w reads only
   the cores of steps w' < w, so a clip below τ*_(<w) is inactive there).

   Route (round 3's `Muon/TauPos.lean`): τ*_w = Σ_(s,r < N_w) c_s c_r P_sr Q_sr with P = (E δ_r δ_s), Q = (E x_r x_s) the
   limit Gram matrices of the inputs of the transposed and forward uses of W_0 over the N_w = (w + 1) B columns of the
   first w + 1 steps (`mom_q_gram`, `mom_p_gram`). At nonzero pivots (`mu_pivots`) they are ℓ ℓᵀ and m mᵀ with ℓ, m the
   limit Cholesky factors, lower triangular, so τ*_w = Σ_(t,t') (Σ_s c_s ℓ_st m_st')² ≥ (c_last ℓ_last,last
   m_last,last)² > 0 (c_last = (1 + μ)/B ≠ 0). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Gram
import TensorEngine.Proofs.MuonBatch.Pivots

set_option linter.deprecated false

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (chol_identity gramTr_diag sum_sq_form exists_pos_lt nzExec nzClip lip_nzClip)

section Tau

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

/-- The limit moments of the program, by index. -/
local notation "MN" => muMomStar C μ ks nz act dact dl η lam

lemma last_div {w : ℕ} (hB : 0 < C.B) : (((w + 1) * C.B) - 1) / C.B = w := by
  have h : ((w + 1) * C.B) - 1 = w * C.B + (C.B - 1) := by
    have : (w + 1) * C.B = w * C.B + C.B := by ring
    omega
  rw [h, col_div (by omega)]

variable (hφ : JointPL (muPhi C μ ks nz act dact dl η lam)) (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b))
  (hnz : Lip nz) (hB : 0 < C.B) (hK : (Matrix.of fun a b : Fin C.B => C.ker a b).det ≠ 0) (hη : η ≠ 0)
  (hinj : Function.Injective act) (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2)
  (hdl : ∀ b < C.B, ∀ f, dl b f ≠ 0) (hbd : ∃ B, ∀ x, |act x| ≤ B)
include ha hd hl hnz hB hK hη hinj hdact hdact2 hdl hbd

/-- **τ*_w > 0** for every step w < T (μ ≠ −1), for any Lipschitz normalisation map. -/
theorem tau_pos (hμ : μ ≠ -1) {w : ℕ} (hw : w < C.T) : 0 < tauB C μ MN w := by
  have hφ := jointPL_muPhi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  have hpiv := mu_pivots hφ hB hK hη hinj hdact hdact2 hdl hbd
  have hNS : (w + 1) * C.B ≤ C.lay.S := Nat.mul_le_mul_right _ hw
  have hSnb : C.lay.S < C.lay.nb := by show C.T * C.B < C.T * C.B + C.B; omega
  have hNpos : 0 < (w + 1) * C.B := Nat.mul_pos (Nat.succ_pos w) hB
  set N := (w + 1) * C.B with hNdef
  set c := N - 1 with hcdef
  have hcS : c < C.lay.S := by omega
  have hcn : c < C.lay.nb := by omega
  set Γb := gramG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (C.lay.bIdx c)
    (muTh C μ ks nz act dact dl η lam (C.lay.bIdx c)) with hΓb
  set Γf := gramG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (C.lay.fIdx c)
    (muTh C μ ks nz act dact dl η lam (C.lay.fIdx c)) with hΓf
  set cl := cls C.lay.tMat C.lay.tTr with hcl
  -- the pivots at the stages bIdx c and fIdx c
  have hpb : ∀ t ≤ c, cholRec cl Γb (C.lay.bIdx t) (C.lay.bIdx t) ≠ 0 := by
    intro t ht
    rcases ht.lt_or_eq with h | rfl
    · rw [hΓb, mu_piv_stage hφ (C.lay.bIdx_lt_bIdx h)]
      exact (hpiv t (by omega)).2 (by omega)
    · exact (hpiv c (by omega)).2 hcS
  have hpf : ∀ t ≤ c, cholRec cl Γf (C.lay.fIdx t) (C.lay.fIdx t) ≠ 0 := by
    intro t ht
    rcases ht.lt_or_eq with h | rfl
    · rw [hΓf, mu_piv_stage hφ (C.lay.fIdx_lt_fIdx h)]
      exact (hpiv t (by omega)).1
    · exact (hpiv c (by omega)).1
  -- the Gram matrices as ℓ ℓᵀ and m mᵀ
  have hP : ∀ a b : ℕ, a ≤ b → b ≤ c → muMomStar C μ ks nz act dact dl η lam (C.lay.qIdx a b)
      = ∑ t : Fin N, cholRec cl Γb (C.lay.bIdx a) (C.lay.bIdx t) * cholRec cl Γb (C.lay.bIdx b) (C.lay.bIdx t) := by
    intro a b hab hbc
    rw [mom_q_gram ha hd hl hnz hab hbc hcS, ← hΓb]
    have hcla : cl (C.lay.bIdx a) = cl (C.lay.bIdx b) := (cls_eq_iff _ _).2
      ⟨by rw [C.lay.tMat_bIdx (by omega), C.lay.tMat_bIdx (by omega)],
       by rw [C.lay.tTr_bIdx (by omega), C.lay.tTr_bIdx (by omega)]⟩
    have hclb : cl (C.lay.bIdx b) = cl (C.lay.bIdx c) := (cls_eq_iff _ _).2
      ⟨by rw [C.lay.tMat_bIdx (by omega), C.lay.tMat_bIdx hcS],
       by rw [C.lay.tTr_bIdx (by omega), C.lay.tTr_bIdx hcS]⟩
    rw [chol_identity cl Γb (C.lay.bIdx_le_bIdx hab) hcla (hpb a (hab.trans hbc)), hclb,
      sum_cls_bwd C hcS (hab.trans hbc)
        (fun t => cholRec cl Γb (C.lay.bIdx a) t * cholRec cl Γb (C.lay.bIdx b) t)]
    exact sum_fin_ext (by omega)
      (fun t => cholRec cl Γb (C.lay.bIdx a) (C.lay.bIdx t) * cholRec cl Γb (C.lay.bIdx b) (C.lay.bIdx t))
      fun t ht => by rw [cholRec_gt cl Γb (C.lay.bIdx_lt_bIdx ht), zero_mul]
  have hQ : ∀ a b : ℕ, a ≤ b → b ≤ c → muMomStar C μ ks nz act dact dl η lam (C.lay.pIdx a b)
      = ∑ t : Fin N, cholRec cl Γf (C.lay.fIdx a) (C.lay.fIdx t) * cholRec cl Γf (C.lay.fIdx b) (C.lay.fIdx t) := by
    intro a b hab hbc
    rw [mom_p_gram ha hd hl hnz hab hbc hcn (by omega), ← hΓf]
    have hcla : cl (C.lay.fIdx a) = cl (C.lay.fIdx b) := (cls_eq_iff _ _).2
      ⟨by rw [C.lay.tMat_fIdx, C.lay.tMat_fIdx], by rw [C.lay.tTr_fIdx, C.lay.tTr_fIdx]⟩
    have hclb : cl (C.lay.fIdx b) = cl (C.lay.fIdx c) := (cls_eq_iff _ _).2
      ⟨by rw [C.lay.tMat_fIdx, C.lay.tMat_fIdx], by rw [C.lay.tTr_fIdx, C.lay.tTr_fIdx]⟩
    rw [chol_identity cl Γf (C.lay.fIdx_le_fIdx hab) hcla (hpf a (hab.trans hbc)), hclb,
      sum_cls_fwd C hcn (hab.trans hbc)
        (fun t => cholRec cl Γf (C.lay.fIdx a) t * cholRec cl Γf (C.lay.fIdx b) t)]
    exact sum_fin_ext (by omega)
      (fun t => cholRec cl Γf (C.lay.fIdx a) (C.lay.fIdx t) * cholRec cl Γf (C.lay.fIdx b) (C.lay.fIdx t))
      fun t ht => by rw [cholRec_gt cl Γf (C.lay.fIdx_lt_fIdx ht), zero_mul]
  set ℓ : Fin N → Fin N → ℝ := fun s t => cholRec cl Γb (C.lay.bIdx s) (C.lay.bIdx t) with hℓ
  set mm : Fin N → Fin N → ℝ := fun s t => cholRec cl Γf (C.lay.fIdx s) (C.lay.fIdx t) with hmm
  have hgd : ∀ s r : Fin N, gdB C MN N s r = ∑ t, ℓ s t * ℓ r t := by
    intro s r
    have hs := s.isLt
    have hr := r.isLt
    simp only [gdB, Matrix.of_apply, hℓ]
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_left h, max_eq_right h, hP s r h (by omega)]
    · rw [min_eq_right h, max_eq_left h, hP r s h (by omega)]
      exact Finset.sum_congr rfl fun t _ => mul_comm _ _
  have hgx : ∀ s r : Fin N, gxB C MN N r s = ∑ t, mm s t * mm r t := by
    intro s r
    have hs := s.isLt
    have hr := r.isLt
    simp only [gxB, Matrix.of_apply, hmm]
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_right h, max_eq_left h, hQ s r h (by omega)]
    · rw [min_eq_left h, max_eq_right h, hQ r s h (by omega)]
      exact Finset.sum_congr rfl fun t _ => mul_comm _ _
  set d : Fin N → ℝ := fun s => (1 / (C.B : ℝ)) * (if (s : ℕ) / C.B = w then 1 + μ else μ ^ (w - (s : ℕ) / C.B + 1))
    with hd'
  have hτ : tauB C μ MN w = ∑ t, ∑ t', (∑ s, d s * ℓ s t * mm s t') ^ 2 := by
    unfold tauB nestB
    rw [gramTr_diag, ← sum_sq_form]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => ?_
    rw [hgd, hgx]
  rw [hτ]
  have hlt : c < N := by omega
  set last : Fin N := ⟨c, hlt⟩ with hlast
  have hdl' : d last = (1 / (C.B : ℝ)) * (1 + μ) := by
    simp only [hd', hlast]
    rw [hcdef, hNdef, last_div hB, if_pos rfl]
  have hlast' : ∑ s, d s * ℓ s last * mm s last = (1 / (C.B : ℝ)) * (1 + μ) * ℓ last last * mm last last := by
    rw [Finset.sum_eq_single last]
    · rw [hdl']
    · intro s _ hs
      have hsw : (s : ℕ) < c := by
        have := s.isLt
        have : (s : ℕ) ≠ c := fun h => hs (Fin.ext (by simp [hlast, h]))
        omega
      simp only [hℓ, hlast]
      rw [cholRec_gt cl Γb (C.lay.bIdx_lt_bIdx hsw)]
      ring
    · simp
  have hterm : 0 < (∑ s, d s * ℓ s last * mm s last) ^ 2 := by
    rw [hlast']
    have hBr : (C.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hB.ne'
    have h1 : (1 / (C.B : ℝ)) * (1 + μ) ≠ 0 := mul_ne_zero (one_div_ne_zero hBr) (fun h => hμ (by linarith))
    have h2 : ℓ last last ≠ 0 := by simp only [hℓ, hlast]; exact hpb c le_rfl
    have h3 : mm last last ≠ 0 := by simp only [hmm, hlast]; exact hpf c le_rfl
    positivity
  refine lt_of_lt_of_le hterm ?_
  refine le_trans ?_ (Finset.single_le_sum (f := fun t => ∑ t', (∑ s, d s * ℓ s t * mm s t') ^ 2)
    (fun t _ => Finset.sum_nonneg fun t' _ => sq_nonneg _) (Finset.mem_univ last))
  exact Finset.single_le_sum (f := fun t' => (∑ s, d s * ℓ s last * mm s t') ^ 2)
    (fun t' _ => sq_nonneg _) (Finset.mem_univ last)

end Tau

end TensorEngine.Programs.GenX.MuonBatch
