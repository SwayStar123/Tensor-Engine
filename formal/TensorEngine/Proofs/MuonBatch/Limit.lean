/- The infinite-width limit of T executed batch Muon training steps (`SpanExec.lean`).

   As in round 3 (`Muon/Limit.lean`): the executed normalisation 1/(√τ + ε0) is not Lipschitz in the moment τ near
   τ = 0, so the NETSOR⊤+ master theorem is applied to the CLIPPED program (normalisation 1/(√(max τ κ) + ε0),
   κ > 0). The clipped and the executed programs have the same G-vars and moments whenever every realised Frobenius
   moment τ̂_w (w < T) is ≥ κ; if the limits satisfy τ*_w > κ, that event has probability → 1, so the executed
   program converges to the clipped program's limit (`muon_exec_limit`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.MuonBatch.SpanExec
import TensorEngine.Proofs.MuonBatch.PL
import TensorEngine.Proofs.Programs.Muon.Limit

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open Limits (PseudoLipschitz)
open TensorEngine.Programs.GenX.Muon (nzExec nzClip nzClip_eq lip_nzClip gramTr)

/-! ### The normalisation enters the row functions only through the cores -/

section NzCongr

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ} (nz nz' : ℝ → ℝ)

lemma h1B_nz (u m : ℕ → ℝ) : ∀ p, (∀ w < p / C.B, coreB C μ ks nz m w = coreB C μ ks nz' m w) →
    h1B C μ ks nz act dact η lam u m p = h1B C μ ks nz' act dact η lam u m p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hc
  rw [h1B_eq, h1B_eq]
  congr 1
  congr 1
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun a _ => ?_
  have hwp := w.isLt
  have hq : (w : ℕ) * C.B + a < p := col_lt' w.isLt a.isLt
  have hdq : (w * C.B + a) / C.B = w := col_div a.isLt
  have hdd : h1B C μ ks nz act dact η lam u m (w * C.B + a) = h1B C μ ks nz' act dact η lam u m (w * C.B + a) :=
    ih _ hq (fun w'' hw'' => hc w'' (by rw [hdq] at hw''; omega))
  have hS : (∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
        (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
          * act (h1B C μ ks nz act dact η lam u m r))
      = ∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
        (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz' m w' s r * m (C.lay.qIdx s (w * C.B + a)))
          * act (h1B C μ ks nz' act dact η lam u m r) := by
    refine Finset.sum_congr rfl fun w' _ => Finset.sum_congr rfl fun r _ => ?_
    have hw' := w'.isLt
    have hrp : (r : ℕ) < p := col_lt w.isLt w'.isLt r.isLt
    rw [hc w' (by omega), ih r hrp (fun w'' hw'' => hc w'' (lt_of_lt_of_le hw''
      (Nat.div_le_div_right hrp.le)))]
  rw [hdd, hS]

lemma h2B_nz (u m : ℕ → ℝ) : ∀ p, (∀ w < p / C.B, coreB C μ ks nz m w = coreB C μ ks nz' m w) →
    h2B C μ ks nz act dact dl η lam u m p = h2B C μ ks nz' act dact dl η lam u m p ∧
      vB C μ ks nz act dact dl η lam u m p = vB C μ ks nz' act dact dl η lam u m p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hc
  have ih' : ∀ s < p, h2B C μ ks nz act dact dl η lam u m s = h2B C μ ks nz' act dact dl η lam u m s ∧
      vB C μ ks nz act dact dl η lam u m s = vB C μ ks nz' act dact dl η lam u m s :=
    fun s hs => ih s hs fun w hw => hc w (lt_of_lt_of_le hw (Nat.div_le_div_right hs.le))
  have hv : vB C μ ks nz act dact dl η lam u m p = vB C μ ks nz' act dact dl η lam u m p := by
    unfold vB SpanBatch.readout
    congr 2
    refine Finset.sum_congr rfl fun q _ => ?_
    have hq : (q : ℕ) < p := lt_of_lt_of_le q.isLt (Nat.div_mul_le_self p C.B)
    have hq' := (ih' q hq).1
    simp only [h2B] at hq'
    rw [hq']
  refine ⟨?_, hv⟩
  rw [h2B_eq, h2B_eq]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
  have hw := w.isLt
  have hsp : (s : ℕ) < p := col_lt''' w.isLt s.isLt
  unfold d2B SpanBatch.delta
  have hxy := ih' s hsp
  simp only [h2B, vB] at hxy
  rw [hc w hw, hxy.1, hxy.2]

lemma d2B_nz (u m : ℕ → ℝ) (p : ℕ) (hc : ∀ w < p / C.B, coreB C μ ks nz m w = coreB C μ ks nz' m w) :
    d2B C μ ks nz act dact dl η lam u m p = d2B C μ ks nz' act dact dl η lam u m p := by
  unfold d2B SpanBatch.delta
  have hxy := h2B_nz (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) nz nz' u m p hc
  simp only [h2B, vB] at hxy
  rw [hxy.1, hxy.2]

lemma muPhi_nz (k : ℕ) (m u : Fin k → ℝ)
    (hc : ∀ w < C.lay.stepOf k / C.B, coreB C μ ks nz (eg m) w = coreB C μ ks nz' (eg m) w) :
    muPhi C μ ks nz act dact dl η lam k m u = muPhi C μ ks nz' act dact dl η lam k m u := by
  have hh := h1B_nz (act := act) (dact := dact) (η := η) (lam := lam) nz nz' (eg u) (eg m) (C.lay.stepOf k) hc
  have hd := d2B_nz (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) nz nz' (eg u) (eg m) (C.lay.stepOf k) hc
  simp only [h1B] at hh
  simp only [d2B] at hd
  unfold muPhi
  split_ifs
  · exact congrArg act hh
  · exact hd
  · rfl

lemma muPsi_nz (k : ℕ) (m u : Fin k → ℝ)
    (hc : ∀ w < C.lay.stepOf k / C.B, coreB C μ ks nz (eg m) w = coreB C μ ks nz' (eg m) w) :
    muPsi C μ ks nz act dact dl η lam k m u = muPsi C μ ks nz' act dact dl η lam k m u := by
  have hpre (p : ℕ) (hp : p ≤ C.lay.stepOf k) :
      ∀ w < p / C.B, coreB C μ ks nz (eg m) w = coreB C μ ks nz' (eg m) w :=
    fun w hw => hc w (hw.trans_le (Nat.div_le_div_right hp))
  have hh (p : ℕ) (hp : p ≤ C.lay.stepOf k) :=
    h1B_nz (act := act) (dact := dact) (η := η) (lam := lam) nz nz' (eg u) (eg m) p (hpre p hp)
  have hd (p : ℕ) (hp : p ≤ C.lay.stepOf k) :=
    d2B_nz (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) nz nz' (eg u) (eg m) p (hpre p hp)
  have hv := h2B_nz (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) nz nz' (eg u) (eg m) (C.lay.stepOf k) hc
  simp only [h1B] at hh
  simp only [d2B] at hd
  simp only [h2B, vB] at hv
  unfold muPsi SpanBatch.psi
  split_ifs with h1 h2 h3 h4 h5
  · rw [hh _ le_rfl, hh _ h1.2.2]
  · rw [hv.1, hv.2]
  · rw [hd _ le_rfl, hd _ h3.2.2.2]
  · rw [hh _ le_rfl, hd _ h4.2.2.2]
  · rw [hd _ le_rfl, hh _ h5.2.2.2]
  · rfl

end NzCongr

/-! ### The clipped and the executed normalisation agree where τ ≥ κ -/

section Clip

variable {C : Cfg} {μ : ℝ} {ks : ℕ}

lemma tauB_congr (m m' : ℕ → ℝ) {w : ℕ} (hw : (w + 1) * C.B ≤ C.lay.S)
    (h : ∀ b < C.lay.bS ((w + 1) * C.B), m b = m' b) : tauB C μ m w = tauB C μ m' w := by
  have hgx : gxB C m ((w + 1) * C.B) = gxB C m' ((w + 1) * C.B) := by
    ext r s
    simp only [gxB, Matrix.of_apply]
    have hr := r.isLt
    have hs := s.isLt
    exact h _ (C.lay.lt_bS' (pos_lt_bsz (by omega)) (by omega))
  have hgd : gdB C m ((w + 1) * C.B) = gdB C m' ((w + 1) * C.B) := by
    ext r s
    simp only [gdB, Matrix.of_apply]
    have hr := r.isLt
    have hs := s.isLt
    exact h _ (C.lay.lt_bS' (pos2_lt_bsz (by omega)) (by omega))
  unfold tauB
  rw [hgx, hgd]

lemma core_clip_eq {κ ε0 : ℝ} (m : ℕ → ℝ) (w : ℕ) (h : κ ≤ tauB C μ m w) :
    coreB C μ ks (nzClip κ ε0) m w = coreB C μ ks (nzExec ε0) m w := by
  unfold tauB at h
  unfold coreB TensorEngine.Programs.GenX.Muon.coreIter
  rw [nzClip_eq h]

end Clip

/-! ### The limit -/

section Limit

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam κ ε0 : ℝ}

/-- **The clipped batch Muon program in the limit**: jointly pseudo-Lipschitz, so under nondegeneracy (a hypothesis of
    the master theorem's proof) every pseudo-Lipschitz average of its G-vars and every moment converges. -/
theorem muon_clip_limit (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hκ : 0 < κ) (hε : 0 ≤ ε0)
    (hND : NonDegenerateG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
      (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK) :
    (∀ (f : (Fin C.lay.tK → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |(∑ i, f (muG C μ ks (nzClip κ ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
              (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ) ∂(Programs.stdPi C.lay.tK)|})
        atTop (𝓝 0)) ∧
    (∀ b ≤ C.lay.tK, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws b
          - muMomStar C μ ks (nzClip κ ε0) act dact dl η lam b|}) atTop (𝓝 0)) := by
  have hnz := lip_nzClip (ε0 := ε0) hκ hε
  have hφ := jointPL_muPhi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  have hψ := jointPL_muPsi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  exact ⟨netsorGenM_master C.lay.tMat C.lay.tTr (fun _ => 1) hφ hψ C.lay.tK hND,
    fun b hb => netsorGenM_moments C.lay.tMat C.lay.tTr (fun _ => 1) hφ hψ C.lay.tK hND hb⟩

/-- **On an event of probability → 1 the executed program is the clipped one** (hypotheses of `muon_exec_limit`): its
    G-vars and moments agree, and every realised Frobenius moment τ̂_w (w < T) of the clipped program is ≥ κ. -/
lemma exec_clip_event (hB : 0 < C.B) (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hκ : 0 < κ)
    (hε : 0 ≤ ε0)
    (hND : NonDegenerateG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
      (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK)
    (hτ : ∀ w < C.T, κ < tauB C μ (muMomStar C μ ks (nzClip κ ε0) act dact dl η lam) w) :
    ∃ E : ∀ n, Set (Programs.Idx (C.lay.tK + 1) n → ℝ),
      Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n (E n)ᶜ) atTop (𝓝 0) ∧
      ∀ n Ws, Ws ∈ E n →
        (muG C μ ks (nzExec ε0) act dact dl η lam Ws = muG C μ ks (nzClip κ ε0) act dact dl η lam Ws ∧
          ∀ b < C.lay.tK, muMo C μ ks (nzExec ε0) act dact dl η lam Ws b
            = muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws b) ∧
        ∀ w < C.T, κ ≤ tauB C μ (muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws) w := by
  obtain ⟨-, hM⟩ := muon_clip_limit (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hκ hε hND
  -- the realised Frobenius moments of the clipped program
  set τh : ∀ n, (Programs.Idx (C.lay.tK + 1) n → ℝ) → ℕ → ℝ := fun n Ws w =>
    tauB C μ (muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws) w with hτh
  set τs : ℕ → ℝ := fun w => tauB C μ (muMomStar C μ ks (nzClip κ ε0) act dact dl η lam) w
  -- τ̂_w → τ*_w
  have hcvτ : ∀ w < C.T, CvP (fun n => Programs.matsLaw (C.lay.tK + 1) n) (fun n Ws => τh n Ws w) (τs w) := by
    intro w hw
    have hNS : (w + 1) * C.B ≤ C.lay.S := Nat.mul_le_mul_right _ hw
    have hNn : (w + 1) * C.B ≤ C.lay.nb := hNS.trans (S_le_nb C)
    have hidx : ∀ p q : ℕ, p < (w + 1) * C.B → q < (w + 1) * C.B →
        C.lay.pIdx p q < C.lay.tK ∧ C.lay.qIdx p q < C.lay.tK := by
      intro p q hp hq
      have h1 := C.lay.lt_bS' (p := p) (pos_lt_bsz (by omega)) hq
      have h3 := C.lay.lt_bS' (p := C.lay.S + 2 + p) (pos2_lt_bsz (by omega)) hq
      have h2 := C.lay.bS_le_tK hNn
      constructor
      · exact lt_of_lt_of_le h1 h2
      · exact lt_of_lt_of_le h3 h2
    have hP : Muon.CvPM (ν := fun n => Programs.matsLaw (C.lay.tK + 1) n)
        (fun n Ws => gdB C (muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws) ((w + 1) * C.B))
        (gdB C (muMomStar C μ ks (nzClip κ ε0) act dact dl η lam) ((w + 1) * C.B)) := fun r s => by
      simp only [gdB, Matrix.of_apply]
      exact hM _ (hidx _ _ (by have := r.isLt; have := s.isLt; omega)
        (by have := r.isLt; have := s.isLt; omega)).2.le
    have hQ : Muon.CvPM (ν := fun n => Programs.matsLaw (C.lay.tK + 1) n)
        (fun n Ws => gxB C (muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws) ((w + 1) * C.B))
        (gxB C (muMomStar C μ ks (nzClip κ ε0) act dact dl η lam) ((w + 1) * C.B)) := fun r s => by
      simp only [gxB, Matrix.of_apply]
      exact hM _ (hidx _ _ (by have := r.isLt; have := s.isLt; omega)
        (by have := r.isLt; have := s.isLt; omega)).1.le
    exact Muon.CvPM.gramTr hP hQ (nestB C μ w ((w + 1) * C.B))
  -- the good event and its probability
  set E : ∀ n, Set (Programs.Idx (C.lay.tK + 1) n → ℝ) := fun n => {Ws | ∀ w < C.T, κ ≤ τh n Ws w}
  have hE : Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n (E n)ᶜ) atTop (𝓝 0) := by
    have hsub : ∀ n, (E n)ᶜ ⊆ ⋃ w ∈ Finset.range C.T, {Ws | τs w - κ ≤ |τh n Ws w - τs w|} := by
      intro n Ws hWs
      simp only [E, Set.mem_compl_iff, Set.mem_setOf_eq, not_forall, not_le] at hWs
      obtain ⟨w, hw, hlt⟩ := hWs
      simp only [Set.mem_iUnion, Set.mem_setOf_eq, Finset.mem_range]
      refine ⟨w, hw, ?_⟩
      rw [abs_sub_comm]
      exact le_trans (by linarith) (le_abs_self _)
    have hsum : Tendsto (fun n => ∑ w ∈ Finset.range C.T,
        Programs.matsLaw (C.lay.tK + 1) n {Ws | τs w - κ ≤ |τh n Ws w - τs w|}) atTop (𝓝 0) := by
      have := tendsto_finset_sum (Finset.range C.T) fun w hw =>
        hcvτ w (Finset.mem_range.mp hw) (τs w - κ)
          (by have := hτ w (Finset.mem_range.mp hw); simp only [τs]; linarith)
      simpa using this
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
      (Eventually.of_forall fun n => zero_le)
      (Eventually.of_forall fun n => (measure_mono (hsub n)).trans (measure_biUnion_finset_le _ _))
  -- on the event, the executed program is the clipped program
  have heq : ∀ n (Ws : Programs.Idx (C.lay.tK + 1) n → ℝ), Ws ∈ E n →
      muG C μ ks (nzExec ε0) act dact dl η lam Ws = muG C μ ks (nzClip κ ε0) act dact dl η lam Ws ∧
      ∀ b < C.lay.tK, muMo C μ ks (nzExec ε0) act dact dl η lam Ws b
        = muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws b := by
    intro n Ws hWs
    refine gvarsT_moment_congr C.lay.tMat C.lay.tTr (fun _ => 1) _ _ _ _ C.lay.tK Ws fun k hk u => ?_
    have hc : ∀ w < C.lay.stepOf k / C.B,
        coreB C μ ks (nzClip κ ε0) (eg fun b : Fin k => muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws b) w
          = coreB C μ ks (nzExec ε0) (eg fun b : Fin k => muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws b) w := by
      intro w hw
      have hwk := step_bound hw
      have hek : C.lay.e ≤ k := by
        by_contra h
        have : C.lay.stepOf k = 0 := by
          unfold Lay.stepOf
          have : k - C.lay.e = 0 := by omega
          rw [this, Nat.zero_div]
        rw [this] at hw
        simp at hw
      have hnbpos : 0 < C.lay.nb := by
        show 0 < C.T * C.B + C.B
        omega
      have hsn := C.lay.stepOf_lt_nb hnbpos hk
      have hwT : w < C.T := by
        have h1 : C.lay.stepOf k / C.B ≤ C.T := by
          have : C.lay.stepOf k < C.B * (C.T + 1) := by
            have : C.lay.stepOf k < C.T * C.B + C.B := hsn
            nlinarith
          have := Nat.div_lt_of_lt_mul this
          omega
        omega
      apply core_clip_eq
      rw [tauB_congr _ (muMo C μ ks (nzClip κ ε0) act dact dl η lam Ws) (N_le_S' (t := C.T) le_rfl hwT) fun b hb => ?_]
      · exact hWs w hwT
      · have : C.lay.bS ((w + 1) * C.B) ≤ k :=
          (C.lay.bS_le_bS hwk).trans (C.lay.bS_stepOf_le hek)
        exact eg_mom _ (lt_of_lt_of_le hb this)
    exact ⟨muPhi_nz _ _ k _ u hc, muPsi_nz _ _ k _ u hc⟩
  exact ⟨E, hE, fun n Ws hWs => ⟨heq n Ws hWs, hWs⟩⟩

/-- **T executed batch Muon steps in the limit.** Under the hypotheses of `muon_clip_limit` and τ*_w > κ for every
    w < T (the limit Frobenius moments of the Nesterov inputs, computed from the clipped program's limit moments),
    every moment and every pseudo-Lipschitz G-var average of the EXECUTED program converges to the clipped
    program's limit, and so does the executed network's output on every training input after t ≤ T steps. -/
theorem muon_exec_limit (hB : 0 < C.B) (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hκ : 0 < κ) (hε : 0 ≤ ε0)
    (hND : NonDegenerateG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
      (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK)
    (hτ : ∀ w < C.T, κ < tauB C μ (muMomStar C μ ks (nzClip κ ε0) act dact dl η lam) w) :
    (∀ b < C.lay.tK, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |muMo C μ ks (nzExec ε0) act dact dl η lam Ws b
          - muMomStar C μ ks (nzClip κ ε0) act dact dl η lam b|}) atTop (𝓝 0)) ∧
    (∀ (f : (Fin C.lay.tK → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |(∑ i, f (muG C μ ks (nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK
            (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks (nzClip κ ε0) act dact dl η lam)
              (muPsi C μ ks (nzClip κ ε0) act dact dl η lam) C.lay.tK C.lay.tK) ξ) ∂(Programs.stdPi C.lay.tK)|})
        atTop (𝓝 0)) ∧
    (∀ t ≤ C.T, ∀ b < C.B, ∀ ε > 0, Tendsto (fun n => Programs.matsLaw (C.lay.tK + 1) n {Ws | ε ≤
        |BatchLimit.netOut act (muState C μ ks act dact dl η lam Ws ε0 t).2.1 (muState C μ ks act dact dl η lam Ws ε0 t).1
          (muState C μ ks act dact dl η lam Ws ε0 t).2.2.1 (C.x b)
          - muMomStar C μ ks (nzClip κ ε0) act dact dl η lam (C.lay.outIdx (t * C.B + b))|}) atTop (𝓝 0)) := by
  obtain ⟨hG, hM⟩ := muon_clip_limit (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hκ hε hND
  obtain ⟨E, hE, hev⟩ := exec_clip_event hB ha hd hl hκ hε hND hτ
  have heq := fun n Ws hWs => (hev n Ws hWs).1
  refine ⟨fun b hb => ?_, fun f L p hf => ?_, fun t htT b hb => ?_⟩
  · exact Muon.cvp_of_eq_on (hM b hb.le) hE fun n Ws hWs => (heq n Ws hWs).2 b hb
  · exact Muon.cvp_of_eq_on (hG f L p hf) hE fun n Ws hWs => by rw [(heq n Ws hWs).1]
  · have hk : C.lay.outIdx (t * C.B + b) < C.lay.tK :=
      C.lay.idx_lt_tK (by unfold Lay.bsz; omega) (lt_nb htT hb)
    refine Muon.cvp_of_eq_on (hM _ hk.le) hE fun n Ws hWs => ?_
    rw [(muState_out (C := C) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
      (ε0 := ε0) (Ws := Ws) htT hb).1]
    exact (heq n Ws hWs).2 _ hk

end Limit

end TensorEngine.Programs.GenX.MuonBatch
