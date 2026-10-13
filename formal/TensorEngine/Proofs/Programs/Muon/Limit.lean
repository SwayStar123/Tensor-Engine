/- The infinite-width limit of T executed Muon training steps (`Exec.lean`).

   The executed normalisation 1/(√τ + ε0) is not Lipschitz in the moment τ near τ = 0, so the NETSOR⊤+ master
   theorem is applied to the CLIPPED program (normalisation 1/(√(max τ κ) + ε0), κ > 0, Lipschitz: `lip_nzClip`).
   The clipped and the executed programs have the same G-vars and moments whenever every realised Frobenius
   moment τ̂_w (w < T) is ≥ κ (`gvarsT_moment_congr`); if the limits satisfy τ*_w > κ, that event has probability
   → 1 (τ̂_w → τ*_w in probability, a polynomial in finitely many moments), so the executed program converges to
   the clipped program's limit (`muon_exec_limit`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Muon.Exec
import TensorEngine.Proofs.Programs.Muon.PL

open MeasureTheory ProbabilityTheory Finset Filter Topology Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

open Limits (PseudoLipschitz)

/-! ### Two NETSOR⊤+ programs that agree at the realised moments -/

section Congr

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ φ' ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {n : ℕ} (K : ℕ) (Ws : Idx M n → ℝ)

/-- If the input and moment maps of a second program agree with the first's at the first program's realised
    moments (for every row), the two programs have the same G-vars and moments. -/
theorem gvarsT_moment_congr
    (h : ∀ k < K, ∀ u : Fin k → ℝ,
      φ k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u
          = φ' k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u ∧
        ψ k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u
          = ψ' k (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) u) :
    gvarsT mat tr (xM σ φ' ψ') n K Ws = gvarsT mat tr (xM σ φ ψ) n K Ws ∧
      ∀ b < K, momF ψ' (gvarsT mat tr (xM σ φ' ψ') n K Ws) b = momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b := by
  set G := gvarsT mat tr (xM σ φ ψ) n K Ws with hG
  have hmom : ∀ b < K, momF ψ' G b = momF ψ G b := by
    intro b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
    intro hb
    rw [momF_eq, momF_eq, dif_pos hb.le, dif_pos hb.le]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have h1 : (fun c : Fin b => momF ψ' G c) = fun c : Fin b => momF ψ G c :=
      funext fun c => ih c c.isLt (c.isLt.trans hb)
    rw [h1]
    exact ((h b hb _).2).symm
  have hg : ∀ k ≤ K, gvarsT mat tr (xM σ φ' ψ') n k Ws = gvarsT mat tr (xM σ φ ψ) n k Ws := by
    intro k
    induction k with
    | zero => intro _; rfl
    | succ k ih =>
        intro hk
        have hk' : k < K := hk
        have ih' := ih hk'.le
        have hx : xin (xM σ φ' ψ') (gvarsT mat tr (xM σ φ' ψ') n k Ws) k
            = xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k := by
          rw [ih']
          funext j
          rw [xin_xM σ φ' ψ' _ le_rfl j, xin_xM σ φ ψ _ le_rfl j]
          have hres := gvarsT_restrict mat tr (xM σ φ ψ) Ws hk'.le
          have hm' : (fun b : Fin k => momF ψ' (gvarsT mat tr (xM σ φ ψ) n k Ws) b)
              = fun b : Fin k => momF ψ G b := by
            funext b
            rw [← hres, momF_restrict ψ' G hk'.le b b.isLt.le, hmom b (b.isLt.trans hk')]
          have hm : (fun b : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) b)
              = fun b : Fin k => momF ψ G b := by
            funext b
            rw [← hres, momF_restrict ψ G hk'.le b b.isLt.le]
          rw [hm', hm, (h k hk' _).1]
        show (fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr (xM σ φ' ψ') n k Ws i)
            ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ' ψ') (gvarsT mat tr (xM σ φ' ψ') n k Ws) k)
              else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ' ψ') (gvarsT mat tr (xM σ φ' ψ') n k Ws) k)) i)) Ws
          = (fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr (xM σ φ ψ) n k Ws i)
            ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k)
              else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k))
                (xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k)) i)) Ws
        simp only
        rw [hx, ih']
  have hK := hg K le_rfl
  refine ⟨hK, fun b hb => ?_⟩
  rw [hK]
  exact hmom b hb

end Congr

/-! ### The normalisation enters the row functions only through the cores -/

section NzCongr

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {act dact dl : ℝ → ℝ} {η lam : ℝ} (nz nz' : ℝ → ℝ)

lemma h1M_nz (u m : ℕ → ℝ) : ∀ t, (∀ w < t, core T μ ks nz m w = core T μ ks nz' m w) →
    h1M T μ ks nz act dact η lam u m t = h1M T μ ks nz' act dact η lam u m t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hc
  cases t with
  | zero => rw [h1M_zero, h1M_zero]
  | succ t =>
      have hc' : ∀ w < t, core T μ ks nz m w = core T μ ks nz' m w := fun w hw => hc w (by omega)
      have hsum : (∑ w : Fin t, ∑ r : Fin (w + 1),
            (∑ s : Fin (w + 1), core T μ ks nz m w s r * m (qIdx T s t)) * act (h1M T μ ks nz act dact η lam u m r))
          = ∑ w : Fin t, ∑ r : Fin (w + 1),
            (∑ s : Fin (w + 1), core T μ ks nz' m w s r * m (qIdx T s t))
              * act (h1M T μ ks nz' act dact η lam u m r) := by
        refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun r _ => ?_
        have hw := w.isLt
        have hr := r.isLt
        rw [hc w (by omega), ih r (by omega) fun w' hw' => hc w' (by omega)]
      rw [h1M_succ, h1M_succ, ih t (Nat.lt_succ_self t) hc', hsum]

lemma h2M_nz (u m : ℕ → ℝ) : ∀ t, (∀ w < t, core T μ ks nz m w = core T μ ks nz' m w) →
    h2M T μ ks nz act dact dl η lam u m t = h2M T μ ks nz' act dact dl η lam u m t ∧
      vM T μ ks nz act dact dl η lam u m t = vM T μ ks nz' act dact dl η lam u m t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hc
  have ih' : ∀ s < t, h2M T μ ks nz act dact dl η lam u m s = h2M T μ ks nz' act dact dl η lam u m s ∧
      vM T μ ks nz act dact dl η lam u m s = vM T μ ks nz' act dact dl η lam u m s :=
    fun s hs => ih s hs fun w hw => hc w (by omega)
  have hv : vM T μ ks nz act dact dl η lam u m t = vM T μ ks nz' act dact dl η lam u m t := by
    unfold vM
    congr 2
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [(ih' s s.isLt).1]
  refine ⟨?_, hv⟩
  rw [h2M_eq, h2M_eq]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
  have hw := w.isLt
  have hs := s.isLt
  unfold d2M
  rw [hc w hw, (ih' s (by omega)).1, (ih' s (by omega)).2]

lemma d2M_nz (u m : ℕ → ℝ) (t : ℕ) (hc : ∀ w < t, core T μ ks nz m w = core T μ ks nz' m w) :
    d2M T μ ks nz act dact dl η lam u m t = d2M T μ ks nz' act dact dl η lam u m t := by
  unfold d2M
  rw [(h2M_nz nz nz' u m t hc).1, (h2M_nz nz nz' u m t hc).2]

lemma muPhi_nz (k : ℕ) (m u : Fin k → ℝ) (hc : ∀ w < stepOf T k, core T μ ks nz (eg m) w = core T μ ks nz' (eg m) w) :
    muPhi T μ ks nz act dact dl η lam k m u = muPhi T μ ks nz' act dact dl η lam k m u := by
  unfold muPhi
  split_ifs
  · rw [h1M_nz nz nz' _ _ _ hc]
  · rw [d2M_nz nz nz' _ _ _ hc]
  · rfl

lemma muPsi_nz (k : ℕ) (m u : Fin k → ℝ) (hc : ∀ w < stepOf T k, core T μ ks nz (eg m) w = core T μ ks nz' (eg m) w) :
    muPsi T μ ks nz act dact dl η lam k m u = muPsi T μ ks nz' act dact dl η lam k m u := by
  unfold muPsi
  split_ifs with h1 h2 h3
  · rw [h1M_nz nz nz' _ _ _ hc, h1M_nz nz nz' _ _ _ fun w hw => hc w (by omega)]
  · rw [(h2M_nz nz nz' _ _ _ hc).1, (h2M_nz nz nz' _ _ _ hc).2]
  · rw [d2M_nz nz nz' _ _ _ hc, d2M_nz nz nz' _ _ _ fun w hw => hc w (by omega)]
  · rfl

end NzCongr

/-! ### The clipped and the executed normalisation agree where τ ≥ κ -/

section Clip

variable {T : ℕ} {μ : ℝ} {ks : ℕ}

lemma tauM_congr (m m' : ℕ → ℝ) {w : ℕ} (hw : w ≤ T) (h : ∀ b < bS T (w + 1), m b = m' b) :
    tauM T μ m w = tauM T μ m' w := by
  have hgx : gx T m w = gx T m' w := by
    ext r s
    simp only [gx, Matrix.of_apply]
    exact h _ (lt_bS (by unfold bsz; omega) (by omega))
  have hgd : gd T m w = gd T m' w := by
    ext r s
    simp only [gd, Matrix.of_apply]
    unfold qIdx
    exact h _ (lt_bS (by unfold bsz; omega) (by omega))
  unfold tauM
  rw [hgx, hgd]

lemma core_clip_eq {κ ε0 : ℝ} (m : ℕ → ℝ) (w : ℕ) (h : κ ≤ tauM T μ m w) :
    core T μ ks (nzClip κ ε0) m w = core T μ ks (nzExec ε0) m w := by
  unfold tauM at h
  unfold core coreIter
  rw [nzClip_eq h]

lemma bS_stepOf_le {k : ℕ} (hk : 2 ≤ k) : bS T (stepOf T k) ≤ k := by
  have := decode T hk
  unfold bS
  omega

lemma stepOf_le_of_lt_tK {k : ℕ} (hk : k < tK T) : stepOf T k ≤ T := by
  have hp : 0 < bsz T * (T + 1) := Nat.mul_pos (bsz_pos T) (Nat.succ_pos T)
  unfold stepOf tK at *
  have h1 : (k - 2) < bsz T * (T + 1) := by omega
  have h2 : (k - 2) / bsz T < T + 1 := Nat.div_lt_of_lt_mul h1
  omega

end Clip

/-! ### Convergence in probability of matrix entries -/

section CvPM

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ν : ∀ n, Measure (Ω n)} {K : ℕ}

/-- Entrywise convergence in probability of random K x K matrices. -/
def CvPM (F : ∀ n, Ω n → Matrix (Fin K) (Fin K) ℝ) (A : Matrix (Fin K) (Fin K) ℝ) : Prop :=
  ∀ i j, CvP ν (fun n ω => F n ω i j) (A i j)

lemma CvPM.const (A : Matrix (Fin K) (Fin K) ℝ) : CvPM (ν := ν) (fun _ _ => A) A := fun _ _ => CvP.const _

lemma CvPM.mul {F G : ∀ n, Ω n → Matrix (Fin K) (Fin K) ℝ} {A B : Matrix (Fin K) (Fin K) ℝ}
    (hF : CvPM (ν := ν) F A) (hG : CvPM (ν := ν) G B) : CvPM (ν := ν) (fun n ω => F n ω * G n ω) (A * B) :=
  fun i j => by
    simp only [Matrix.mul_apply]
    exact CvP.finset_sum _ fun l _ => (hF i l).mul (hG l j)

lemma CvPM.trace {F : ∀ n, Ω n → Matrix (Fin K) (Fin K) ℝ} {A : Matrix (Fin K) (Fin K) ℝ}
    (hF : CvPM (ν := ν) F A) : CvP ν (fun n ω => (F n ω).trace) A.trace := by
  simp only [Matrix.trace, Matrix.diag]
  exact CvP.finset_sum _ fun i _ => hF i i

lemma CvPM.gramTr {P Q : ∀ n, Ω n → Matrix (Fin K) (Fin K) ℝ} {A B : Matrix (Fin K) (Fin K) ℝ}
    (hP : CvPM (ν := ν) P A) (hQ : CvPM (ν := ν) Q B) (C : Matrix (Fin K) (Fin K) ℝ) :
    CvP ν (fun n ω => gramTr (P n ω) (Q n ω) C) (gramTr A B C) :=
  ((((CvPM.const Cᵀ).mul hP).mul (CvPM.const C)).mul hQ).trace

/-- If X = Y on events E_n whose complements have probability → 0, and Y → c, then X → c. -/
lemma cvp_of_eq_on {X Y : ∀ n, Ω n → ℝ} {c : ℝ} (hY : CvP ν Y c) {E : ∀ n, Set (Ω n)}
    (hE : Tendsto (fun n => ν n (E n)ᶜ) atTop (𝓝 0)) (heq : ∀ n ω, ω ∈ E n → X n ω = Y n ω) : CvP ν X c := by
  intro ε hε
  have hsub : ∀ n, {ω : Ω n | ε ≤ |X n ω - c|} ⊆ {ω | ε ≤ |Y n ω - c|} ∪ (E n)ᶜ := by
    intro n ω hω
    by_cases hm : ω ∈ E n
    · left
      simp only [Set.mem_setOf_eq] at hω ⊢
      rwa [← heq n ω hm]
    · right; exact hm
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using (hY ε hε).add hE) (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono (hsub n)).trans (measure_union_le _ _))

end CvPM

/-! ### The limit -/

section Limit

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {act dact dl : ℝ → ℝ} {η lam κ ε0 : ℝ}

/-- **The clipped Muon program in the limit**: jointly pseudo-Lipschitz, so under nondegeneracy (a hypothesis of
    the master theorem's proof) every pseudo-Lipschitz average of its G-vars and every moment converges. -/
theorem muon_clip_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hκ : 0 < κ) (hε : 0 ≤ ε0)
    (hND : NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam)
      (muPsi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T)) :
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |(∑ i, f (muG T μ ks (nzClip κ ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam)
              (muPsi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T) (tK T)) ξ) ∂(stdPi (tK T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ tK T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws b
        - muMomStar T μ ks (nzClip κ ε0) act dact dl η lam b|}) atTop (𝓝 0)) := by
  have hnz := lip_nzClip (ε0 := ε0) hκ hε
  have hφ := jointPL_muPhi (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  have hψ := jointPL_muPsi (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  exact ⟨netsorGenM_master (tMat T) (tTr T) (fun _ => 1) hφ hψ (tK T) hND,
    fun b hb => netsorGenM_moments (tMat T) (tTr T) (fun _ => 1) hφ hψ (tK T) hND hb⟩

/-- **T executed Muon steps in the limit.** Under the hypotheses of `muon_clip_limit` and τ*_w > κ for every
    w < T (the limit Frobenius moments of the Nesterov inputs, computed from the clipped program's limit moments),
    every moment and every pseudo-Lipschitz G-var average of the EXECUTED program converges to the clipped
    program's limit, and so does the executed network's output after t ≤ T steps. -/
theorem muon_exec_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hκ : 0 < κ) (hε : 0 ≤ ε0)
    (hND : NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam)
      (muPsi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T))
    (hτ : ∀ w < T, κ < tauM T μ (muMomStar T μ ks (nzClip κ ε0) act dact dl η lam) w) :
    (∀ b < tK T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |muMo T μ ks (nzExec ε0) act dact dl η lam Ws b
        - muMomStar T μ ks (nzClip κ ε0) act dact dl η lam b|}) atTop (𝓝 0)) ∧
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |(∑ i, f (muG T μ ks (nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzClip κ ε0) act dact dl η lam)
              (muPsi T μ ks (nzClip κ ε0) act dact dl η lam) (tK T) (tK T)) ξ) ∂(stdPi (tK T))|}) atTop (𝓝 0)) ∧
    (∀ t ≤ T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act
        (muState T μ ks act dact dl η lam Ws ε0 t).2.1 (muState T μ ks act dact dl η lam Ws ε0 t).1
        (muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0]
        - muMomStar T μ ks (nzClip κ ε0) act dact dl η lam (outIdx T t)|}) atTop (𝓝 0)) := by
  obtain ⟨hG, hM⟩ := muon_clip_limit (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hκ hε hND
  -- the realised Frobenius moments of the clipped program
  set τh : ∀ n, (Idx (tK T + 1) n → ℝ) → ℕ → ℝ := fun n Ws w =>
    tauM T μ (muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws) w with hτh
  set τs : ℕ → ℝ := fun w => tauM T μ (muMomStar T μ ks (nzClip κ ε0) act dact dl η lam) w
  -- τ̂_w → τ*_w
  have hcvτ : ∀ w < T, CvP (fun n => matsLaw (tK T + 1) n) (fun n Ws => τh n Ws w) (τs w) := by
    intro w hw
    have hidx : ∀ p q : ℕ, p ≤ w → q ≤ w → 2 + (p + bsz T * q) ≤ tK T ∧ 2 + (T + 2 + p + bsz T * q) ≤ tK T := by
      intro p q hp hq
      have h1 := lt_bS (T := T) (p := T + 2 + p) (w := w) (by unfold bsz; omega) hq
      have h2 : bS T (w + 1) ≤ tK T := by
        have := Nat.mul_le_mul_left (bsz T) (show w + 1 ≤ T + 1 by omega)
        unfold bS tK; omega
      constructor <;> omega
    have hP : CvPM (ν := fun n => matsLaw (tK T + 1) n)
        (fun n Ws => gd T (muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws) w)
        (gd T (muMomStar T μ ks (nzClip κ ε0) act dact dl η lam) w) := fun r s => by
      simp only [gd, Matrix.of_apply]
      exact hM _ (hidx _ _ (by omega) (by omega)).2
    have hQ : CvPM (ν := fun n => matsLaw (tK T + 1) n)
        (fun n Ws => gx T (muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws) w)
        (gx T (muMomStar T μ ks (nzClip κ ε0) act dact dl η lam) w) := fun r s => by
      simp only [gx, Matrix.of_apply]
      exact hM _ (hidx _ _ (by omega) (by omega)).1
    exact CvPM.gramTr hP hQ (nest μ w)
  -- the good event and its probability
  set E : ∀ n, Set (Idx (tK T + 1) n → ℝ) := fun n => {Ws | ∀ w < T, κ ≤ τh n Ws w}
  have hE : Tendsto (fun n => matsLaw (tK T + 1) n (E n)ᶜ) atTop (𝓝 0) := by
    have hsub : ∀ n, (E n)ᶜ ⊆ ⋃ w ∈ Finset.range T, {Ws | τs w - κ ≤ |τh n Ws w - τs w|} := by
      intro n Ws hWs
      simp only [E, Set.mem_compl_iff, Set.mem_setOf_eq, not_forall, not_le] at hWs
      obtain ⟨w, hw, hlt⟩ := hWs
      simp only [Set.mem_iUnion, Set.mem_setOf_eq, Finset.mem_range]
      refine ⟨w, hw, ?_⟩
      rw [abs_sub_comm]
      exact le_trans (by linarith) (le_abs_self _)
    have hsum : Tendsto (fun n => ∑ w ∈ Finset.range T,
        matsLaw (tK T + 1) n {Ws | τs w - κ ≤ |τh n Ws w - τs w|}) atTop (𝓝 0) := by
      have := tendsto_finset_sum (Finset.range T) fun w hw =>
        hcvτ w (Finset.mem_range.mp hw) (τs w - κ) (by have := hτ w (Finset.mem_range.mp hw); simp only [τs]; linarith)
      simpa using this
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
      (Eventually.of_forall fun n => zero_le)
      (Eventually.of_forall fun n => (measure_mono (hsub n)).trans (measure_biUnion_finset_le _ _))
  -- on the event, the executed program is the clipped program
  have heq : ∀ n (Ws : Idx (tK T + 1) n → ℝ), Ws ∈ E n →
      muG T μ ks (nzExec ε0) act dact dl η lam Ws = muG T μ ks (nzClip κ ε0) act dact dl η lam Ws ∧
      ∀ b < tK T, muMo T μ ks (nzExec ε0) act dact dl η lam Ws b = muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws b := by
    intro n Ws hWs
    refine gvarsT_moment_congr (tMat T) (tTr T) (fun _ => 1) _ _ _ _ (tK T) Ws fun k hk u => ?_
    have hc : ∀ w < stepOf T k,
        core T μ ks (nzClip κ ε0) (eg fun b : Fin k => muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws b) w
          = core T μ ks (nzExec ε0) (eg fun b : Fin k => muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws b) w := by
      intro w hw
      have h2k : 2 ≤ k := by
        by_contra h
        unfold stepOf at hw
        rw [show k - 2 = 0 by omega, Nat.zero_div] at hw
        omega
      have hwT : w < T := lt_of_lt_of_le hw (stepOf_le_of_lt_tK hk)
      apply core_clip_eq
      rw [tauM_congr _ (muMo T μ ks (nzClip κ ε0) act dact dl η lam Ws) hwT.le fun b hb => ?_]
      · exact hWs w hwT
      · have : bS T (w + 1) ≤ k := (bS_le_bS (T := T) hw).trans (bS_stepOf_le h2k)
        exact eg_mom _ (lt_of_lt_of_le hb this)
    exact ⟨muPhi_nz _ _ k _ u hc, muPsi_nz _ _ k _ u hc⟩
  refine ⟨fun b hb => ?_, fun f L p hf => ?_, fun t htT => ?_⟩
  · exact cvp_of_eq_on (hM b hb.le) hE fun n Ws hWs => (heq n Ws hWs).2 b hb
  · exact cvp_of_eq_on (hG f L p hf) hE fun n Ws hWs => by rw [(heq n Ws hWs).1]
  · have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
    refine cvp_of_eq_on (hM _ hk.le) hE fun n Ws hWs => ?_
    rw [(muState_out (T := T) (μ := μ) (ks := ks) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
      (ε0 := ε0) (Ws := Ws) htT).1]
    exact (heq n Ws hWs).2 _ hk

end Limit

end TensorEngine.Programs.GenX.Muon
