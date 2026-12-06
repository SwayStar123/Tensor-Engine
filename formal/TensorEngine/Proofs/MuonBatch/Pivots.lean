/- Nondegeneracy of the batch Muon program (any Lipschitz normalisation nz, e.g. the clipped one): every needed pivot is
   nonzero.

   * The transposed use of column p < S: round 2's later-use pivot lemma `pivot_ne_of_dep`; its input δh2_p depends on
     the Gaussian coordinate of the forward use of the same column through act'(h2_p) (act' not constant; v ≠ 0 at a
     row with ξ_d large, act bounded), which comes after every earlier transposed use.
   * The forward use of column p = t B + b (`FwdCond`): with a nonsingular Gram matrix and act injective,
     `pivot_ne_of_shift` with the rows of `fwd_exists` (the earlier forward uses do not move while the use of column p
     does); with act' = act's derivative separating the inputs (any rank), a zero pivot would force the ridge relation
     of `mu_fwd_rel` at every point, which `AdamBatch.RidgeSep` excludes. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.PivotsRel

set_option linter.deprecated false

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

section Piv

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

variable (hφ : JointPL (muPhi C μ ks nz act dact dl η lam)) (hB : 0 < C.B) (hin : FwdCond C act dact) (hη : η ≠ 0)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ b < C.B, ∀ f, dl b f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B)
include hφ hB hin hη hdact hdact2 hdl hbd

/-- **Every needed pivot is nonzero**: the forward use of W at column p (p + 1 < nb) and its transposed use (p < S). -/
theorem mu_pivots : ∀ p, p + 1 < C.lay.nb →
    muPiv C μ ks nz act dact dl η lam (C.lay.fIdx p) ∧
      (p < C.lay.S → muPiv C μ ks nz act dact dl η lam (C.lay.bIdx p)) := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp1
  have hp : p < C.lay.nb := by omega
  have hFK : C.lay.fIdx p < C.lay.tK := C.lay.fIdx_lt_tK hp
  have hF : muPiv C μ ks nz act dact dl η lam (C.lay.fIdx p) := by
    have hprev : ∀ s < C.lay.fIdx p, cls C.lay.tMat C.lay.tTr s = cls C.lay.tMat C.lay.tTr (C.lay.fIdx p) →
        cholRec (cls C.lay.tMat C.lay.tTr) (gramG C.lay.tMat C.lay.tTr (fun _ => 1)
          (muPhi C μ ks nz act dact dl η lam) (C.lay.fIdx p) (muTh C μ ks nz act dact dl η lam (C.lay.fIdx p)))
          s s ≠ 0 := by
      intro s hs hc
      obtain ⟨p', rfl⟩ := C.lay.cls_eq_fwd (hs.trans hFK) hc
      have hp' : p' < p := by
        by_contra h
        exact absurd hs (not_lt.2 (C.lay.fIdx_le_fIdx (not_lt.1 h)))
      rw [mu_piv_stage hφ hs]
      exact (ih p' hp' (by omega)).1
    have hsl : ∀ t', p / C.B = t' + 1 → ∀ a < C.B,
        pg (muTh C μ ks nz act dact dl η lam (C.lay.fIdx p)) 0 (C.lay.bIdx (t' * C.B + a))
          (C.lay.bIdx (t' * C.B + a)) ≠ 0 := by
      intro t' ht' a ha
      have hcp : t' * C.B + a < p := by
        have h1 : (t' + 1) * C.B ≤ p := by
          have := Nat.div_mul_le_self p C.B
          rw [ht'] at this
          exact this
        have : (t' + 1) * C.B = t' * C.B + C.B := by ring
        omega
      have hTt : t' + 1 ≤ C.T := by
        have := div_le_T hp
        omega
      have hcS : t' * C.B + a < C.lay.S := by
        have : (t' + 1) * C.B ≤ C.T * C.B := Nat.mul_le_mul_right _ hTt
        have : (t' + 1) * C.B = t' * C.B + C.B := by ring
        show t' * C.B + a < C.T * C.B
        omega
      exact mu_slope_ne hφ (C.lay.bIdx_lt_fIdx hcp)
        ((ih (t' * C.B + a) hcp (by omega)).2 hcS)
    rcases hin with ⟨hK, hinj⟩ | ⟨hsep, hact⟩
    swap
    · intro h0
      obtain ⟨β, hrel⟩ := mu_fwd_rel hφ hB hη hdact hact hp hsl fun h => h h0
      exact hsep (p % C.B) (Nat.mod_lt _ hB) β 0 fun Z => ⟨Z, fun j => by simp, hrel Z⟩
    refine pivot_ne_of_shift C.lay.tMat C.lay.tTr (fun _ => 1) (muPsi C μ ks nz act dact dl η lam) hφ hFK hprev ?_
    obtain ⟨ξ, ξ', hA, hN⟩ := fwd_exists hB hK hη hdact hp hsl
    refine ⟨ξ, ξ', fun s hs hc => ?_, ?_⟩
    · obtain ⟨p', rfl⟩ := C.lay.cls_eq_fwd (hs.trans hFK) hc
      have hp' : p' < p := by
        by_contra h
        exact absurd hs (not_lt.2 (C.lay.fIdx_le_fIdx (not_lt.1 h)))
      rw [inpM_fIdx (by omega) (C.lay.fIdx_le_fIdx hp'.le), inpM_fIdx (by omega) (C.lay.fIdx_le_fIdx hp'.le),
        hA p' hp']
    · rw [inpM_fIdx hp le_rfl, inpM_fIdx hp le_rfl]
      intro h
      exact hN (hinj h)
  refine ⟨hF, fun hpS => ?_⟩
  have hBK : C.lay.bIdx p < C.lay.tK := C.lay.bIdx_lt_tK hp
  have hj : C.lay.fIdx p < C.lay.bIdx p := C.lay.fIdx_lt_bIdx p
  have hprev : ∀ s < C.lay.bIdx p, cls C.lay.tMat C.lay.tTr s = cls C.lay.tMat C.lay.tTr (C.lay.bIdx p) →
      cholRec (cls C.lay.tMat C.lay.tTr) (gramG C.lay.tMat C.lay.tTr (fun _ => 1)
        (muPhi C μ ks nz act dact dl η lam) (C.lay.bIdx p) (muTh C μ ks nz act dact dl η lam (C.lay.bIdx p)))
        s s ≠ 0 := by
    intro s hs hc
    obtain ⟨p', hp'S, rfl⟩ := C.lay.cls_eq_bwd hpS (hs.trans hBK) hc
    have hp' : p' < p := by
      by_contra h
      exact absurd hs (not_lt.2 (C.lay.bIdx_le_bIdx (not_lt.1 h)))
    rw [mu_piv_stage hφ hs]
    exact (ih p' hp' (by omega)).2 hp'S
  have hjs : ∀ s < C.lay.bIdx p, cls C.lay.tMat C.lay.tTr s = cls C.lay.tMat C.lay.tTr (C.lay.bIdx p) →
      s < C.lay.fIdx p := by
    intro s hs hc
    obtain ⟨p', hp'S, rfl⟩ := C.lay.cls_eq_bwd hpS (hs.trans hBK) hc
    have hp' : p' < p := by
      by_contra h
      exact absurd hs (not_lt.2 (C.lay.bIdx_le_bIdx (not_lt.1 h)))
    exact C.lay.bIdx_lt_fIdx hp'
  obtain ⟨Bd, hBd⟩ := hbd
  set u := C.lay.bIdx p with hu
  set mo := muMom C μ ks nz act dact dl η lam u with hmo
  have hd_lt_u : C.d < u := by
    have : C.lay.e = C.d + 1 := rfl
    have := C.lay.e_le_bIdx p
    omega
  set R : ℝ := 1 + |η| / C.B * ∑ q : Fin ((p / C.B) * C.B), |dl ((q : ℕ) % C.B) (mo (C.lay.outIdx q))| * Bd with hR
  set ξ0 : Fin u → ℝ := fun i => if (i : ℕ) = C.d then R else 0 with hξ0
  set L := pg (muTh C μ ks nz act dact dl η lam u) 0 (C.lay.fIdx p) (C.lay.fIdx p) with hL
  have hLne : L ≠ 0 := mu_slope_ne hφ hj hF
  set a := h2B C μ ks nz act dact dl η lam (muRow C μ ks nz act dact dl η lam u ξ0) mo p with ha
  obtain ⟨y1, y2, hy⟩ := hdact2
  obtain ⟨y, hya⟩ : ∃ y, dact y ≠ dact a := by
    by_cases h1 : dact y1 = dact a
    · exact ⟨y2, fun h2 => hy (h1.trans h2.symm)⟩
    · exact ⟨y1, h1⟩
  have hone : muRow C μ ks nz act dact dl η lam u ξ0 C.d = R := by
    rw [muRow_first C μ ks nz act dact dl η lam (by have : C.lay.e = C.d + 1 := rfl; omega) hd_lt_u]
    simp [hξ0]
  have hv0 : vB C μ ks nz act dact dl η lam (muRow C μ ks nz act dact dl η lam u ξ0) mo p ≠ 0 := by
    unfold vB SpanBatch.readout
    rw [hone]
    have hb : |η / C.B * ∑ q : Fin ((p / C.B) * C.B), dl ((q : ℕ) % C.B) (mo (C.lay.outIdx q))
          * act (h2B C μ ks nz act dact dl η lam (muRow C μ ks nz act dact dl η lam u ξ0) mo q)|
        ≤ |η| / C.B * ∑ q : Fin ((p / C.B) * C.B), |dl ((q : ℕ) % C.B) (mo (C.lay.outIdx q))| * Bd := by
      rw [abs_mul, abs_div, Nat.abs_cast]
      refine mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun s _ => ?_)) (by positivity)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hBd _) (abs_nonneg _)
    have := (abs_le.1 hb).2
    intro h0
    rw [hR] at h0
    linarith
  refine pivot_ne_of_dep C.lay.tMat C.lay.tTr (fun _ => 1) (muPsi C μ ks nz act dact dl η lam) hφ hBK hj hprev hjs
    ⟨ξ0, ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L, ?_⟩
  rw [mu_inp, mu_inp, muPhi_bIdx C μ ks nz act dact dl η lam hpS, muPhi_bIdx C μ ks nz act dact dl η lam hpS]
  have hagree : ∀ i, i < C.lay.fIdx p → muRow C μ ks nz act dact dl η lam u ξ0 i
      = muRow C μ ks nz act dact dl η lam u
        (Function.update ξ0 ⟨C.lay.fIdx p, hj⟩ (ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L)) i :=
    fun i hi => (muRow_update_lt C μ ks nz act dact dl η lam ξ0 ⟨C.lay.fIdx p, hj⟩ _ hi).symm
  have hsh := h2B_shift (C := C) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam) (muRow C μ ks nz act dact dl η lam u ξ0)
    (muRow C μ ks nz act dact dl η lam u
      (Function.update ξ0 ⟨C.lay.fIdx p, hj⟩ (ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L)))
    mo p (L * (ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L - ξ0 ⟨C.lay.fIdx p, hj⟩)) hagree
    (muRow_update_self C μ ks nz act dact dl η lam ξ0 ⟨C.lay.fIdx p, hj⟩ _)
  have hval : h2B C μ ks nz act dact dl η lam
      (muRow C μ ks nz act dact dl η lam u
        (Function.update ξ0 ⟨C.lay.fIdx p, hj⟩ (ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L))) mo p = y := by
    rw [hsh, ← ha]
    field_simp
    ring
  have hvsame : vB C μ ks nz act dact dl η lam
      (muRow C μ ks nz act dact dl η lam u
        (Function.update ξ0 ⟨C.lay.fIdx p, hj⟩ (ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L))) mo p
      = vB C μ ks nz act dact dl η lam (muRow C μ ks nz act dact dl η lam u ξ0) mo p :=
    (vB_congr _ _ mo p hagree).symm
  change dl (p % C.B) (mo (C.lay.outIdx p))
      * vB C μ ks nz act dact dl η lam
        (muRow C μ ks nz act dact dl η lam u
          (Function.update ξ0 ⟨C.lay.fIdx p, hj⟩ (ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L))) mo p
      * dact (h2B C μ ks nz act dact dl η lam
        (muRow C μ ks nz act dact dl η lam u
          (Function.update ξ0 ⟨C.lay.fIdx p, hj⟩ (ξ0 ⟨C.lay.fIdx p, hj⟩ + (y - a) / L))) mo p)
    ≠ dl (p % C.B) (mo (C.lay.outIdx p)) * vB C μ ks nz act dact dl η lam
        (muRow C μ ks nz act dact dl η lam u ξ0) mo p
      * dact (h2B C μ ks nz act dact dl η lam (muRow C μ ks nz act dact dl η lam u ξ0) mo p)
  rw [hval, hvsame, ← ha]
  intro h
  exact hya (mul_left_cancel₀ (mul_ne_zero (hdl _ (Nat.mod_lt _ hB) _) hv0) h)

end Piv

end TensorEngine.Programs.GenX.MuonBatch
