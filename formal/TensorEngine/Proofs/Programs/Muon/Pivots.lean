/- Nondegeneracy of the Muon program (any Lipschitz normalisation nz, e.g. the clipped one), following round 2's
   `t_pivots` (`MlpT.lean`): every needed pivot is nonzero by the later-use pivot lemma `pivot_ne_of_dep`. The forward
   use of W at step t + 1 depends on the Gaussian coordinate of the transposed use at step t through h1_(t+1) (act
   injective, act' ≠ 0); the transposed use at step t depends on that of the forward use at step t through act'(h2_t)
   (act' not constant, v_t ≠ 0 at a row with ξ_1 large, act bounded). Muon's correction terms in h1 and h2 involve only
   earlier G-vars and the moments, so the shifts are those of SGD. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Muon.Rows

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

/-! ### Shifting one G-var of a row -/

section Shift

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ}

/-- h1_r for r ≤ s reads the G-vars below bIdx s only. -/
lemma h1M_congr (u u' m : ℕ → ℝ) (s : ℕ) (h : ∀ i, i < bIdx T s → u i = u' i) :
    ∀ r ≤ s, h1M T μ ks nz act dact η lam u m r = h1M T μ ks nz act dact η lam u' m r := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
  intro hr
  cases r with
  | zero => rw [h1M_zero, h1M_zero]; exact h 0 (zero_lt_bIdx T s)
  | succ r =>
      have hsum : (∑ w : Fin r, ∑ q : Fin (w + 1),
            (∑ p : Fin (w + 1), core T μ ks nz m w p q * m (qIdx T p r)) * act (h1M T μ ks nz act dact η lam u m q))
          = ∑ w : Fin r, ∑ q : Fin (w + 1),
            (∑ p : Fin (w + 1), core T μ ks nz m w p q * m (qIdx T p r))
              * act (h1M T μ ks nz act dact η lam u' m q) :=
        Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun q _ => by
          rw [ih q (by have := q.isLt; have := w.isLt; omega) (by have := q.isLt; have := w.isLt; omega)]
      rw [h1M_succ, h1M_succ, ih r (Nat.lt_succ_self r) (Nat.le_of_succ_le hr),
        h (bIdx T r) (bIdx_lt_bIdx T (Nat.lt_of_succ_le hr)), hsum]

/-- Shifting the G-var of the transposed use at step s shifts h1_(s+1) by −η δ act'(h1_s). -/
lemma h1M_shift (u u' m : ℕ → ℝ) (s : ℕ) (δ : ℝ) (h : ∀ i, i < bIdx T s → u i = u' i)
    (hj : u' (bIdx T s) = u (bIdx T s) + δ) :
    h1M T μ ks nz act dact η lam u' m (s + 1)
      = h1M T μ ks nz act dact η lam u m (s + 1) - η * δ * dact (h1M T μ ks nz act dact η lam u m s) := by
  rw [h1M_succ, h1M_succ, hj, ← h1M_congr u u' m s h s le_rfl]
  have hsum : (∑ w : Fin s, ∑ q : Fin (w + 1),
        (∑ p : Fin (w + 1), core T μ ks nz m w p q * m (qIdx T p s)) * act (h1M T μ ks nz act dact η lam u' m q))
      = ∑ w : Fin s, ∑ q : Fin (w + 1),
        (∑ p : Fin (w + 1), core T μ ks nz m w p q * m (qIdx T p s)) * act (h1M T μ ks nz act dact η lam u m q) :=
    Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun q _ => by
      rw [← h1M_congr u u' m s h q (by have := q.isLt; have := w.isLt; omega)]
  rw [hsum]
  ring

/-- h2_r, v_r for r < s read the G-vars below fIdx s only. -/
lemma h2M_congr (u u' m : ℕ → ℝ) (s : ℕ) (h : ∀ i, i < fIdx T s → u i = u' i) :
    ∀ r < s, h2M T μ ks nz act dact dl η lam u m r = h2M T μ ks nz act dact dl η lam u' m r ∧
      vM T μ ks nz act dact dl η lam u m r = vM T μ ks nz act dact dl η lam u' m r := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
  intro hr
  have hv : vM T μ ks nz act dact dl η lam u m r = vM T μ ks nz act dact dl η lam u' m r := by
    unfold vM
    rw [h 1 (one_lt_fIdx T s)]
    congr 2
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [(ih q q.isLt (q.isLt.trans hr)).1]
  refine ⟨?_, hv⟩
  rw [h2M_eq, h2M_eq, h (fIdx T r) (fIdx_lt_fIdx T hr)]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun p _ => ?_
  have hp : (p : ℕ) < r := by have := p.isLt; have := w.isLt; omega
  unfold d2M
  rw [(ih p hp (hp.trans hr)).1, (ih p hp (hp.trans hr)).2]

lemma vM_congr (u u' m : ℕ → ℝ) (s : ℕ) (h : ∀ i, i < fIdx T s → u i = u' i) :
    vM T μ ks nz act dact dl η lam u m s = vM T μ ks nz act dact dl η lam u' m s := by
  unfold vM
  rw [h 1 (one_lt_fIdx T s)]
  congr 2
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [(h2M_congr u u' m s h q q.isLt).1]

/-- Shifting the G-var of the forward use at step s shifts h2_s by δ. -/
lemma h2M_shift (u u' m : ℕ → ℝ) (s : ℕ) (δ : ℝ) (h : ∀ i, i < fIdx T s → u i = u' i)
    (hj : u' (fIdx T s) = u (fIdx T s) + δ) :
    h2M T μ ks nz act dact dl η lam u' m s = h2M T μ ks nz act dact dl η lam u m s + δ := by
  rw [h2M_eq, h2M_eq, hj]
  have hsum : (∑ w : Fin s, ∑ p : Fin (w + 1), (∑ r : Fin (w + 1), core T μ ks nz m w p r * m (pIdx T r s))
        * d2M T μ ks nz act dact dl η lam u' m p)
      = ∑ w : Fin s, ∑ p : Fin (w + 1), (∑ r : Fin (w + 1), core T μ ks nz m w p r * m (pIdx T r s))
        * d2M T μ ks nz act dact dl η lam u m p :=
    Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun p _ => by
      have hp : (p : ℕ) < s := by have := p.isLt; have := w.isLt; omega
      unfold d2M
      rw [(h2M_congr u u' m s h p hp).1, (h2M_congr u u' m s h p hp).2]
  rw [hsum]
  ring

end Shift

/-! ### Rows, inputs and first uses at a stage -/

section Stage

variable (T : ℕ) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact dl : ℝ → ℝ) (η lam : ℝ)

/-- The limit parameters at stage u. -/
abbrev muTh (u : ℕ) : ParG u :=
  thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muPsi T μ ks nz act dact dl η lam)
    (tK T) u

/-- The pivot of instruction u is nonzero. -/
abbrev muPiv (u : ℕ) : Prop :=
  cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) u
    (muTh T μ ks nz act dact dl η lam u)) u u ≠ 0

/-- The G-var row at stage u, by index. -/
abbrev muRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg fun c : Fin u => zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) u
    (muTh T μ ks nz act dact dl η lam u) ξ c

/-- The stored limit moments at stage u, by index. -/
abbrev muMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => pg (muTh T μ ks nz act dact dl η lam u) 4 b b

lemma mu_inp (u : ℕ) (ξ : Fin u → ℝ) :
    inpM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muTh T μ ks nz act dact dl η lam u) u u
        (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) u
          (muTh T μ ks nz act dact dl η lam u) ξ)
      = muPhi T μ ks nz act dact dl η lam u (fun b : Fin u => pg (muTh T μ ks nz act dact dl η lam u) 4 b b)
          (fun c => zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) u
            (muTh T μ ks nz act dact dl η lam u) ξ c) := by
  unfold inpM
  rw [dif_pos le_rfl, one_mul]
  rfl

lemma muRow_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    muRow T μ ks nz act dact dl η lam u (Function.update ξ j x) i = muRow T μ ks nz act dact dl η lam u ξ i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [eg, dif_pos hiu]
  exact stG_update_lt _ _ _ _ _ ξ j x ⟨i, hiu⟩ hi 0

lemma muRow_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    muRow T μ ks nz act dact dl η lam u (Function.update ξ j x) j
      = muRow T μ ks nz act dact dl η lam u ξ j + pg (muTh T μ ks nz act dact dl η lam u) 0 j j * (x - ξ j) := by
  simp only [eg, dif_pos j.isLt]
  exact zG_update_self _ _ _ _ _ ξ j x

lemma muPhi_lt_two {k : ℕ} (hk : k < 2) (m u : Fin k → ℝ) : muPhi T μ ks nz act dact dl η lam k m u = 1 := by
  unfold muPhi
  rw [if_neg (fun h => by omega), if_neg (fun h => by omega)]

lemma gramG_mu_one {k : ℕ} (hk : k < 2) :
    gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) k (muTh T μ ks nz act dact dl η lam k)
      k k = 1 := by
  unfold gramG inpM
  simp only [dif_pos le_rfl, muPhi_lt_two T μ ks nz act dact dl η lam hk, mul_one]
  simp

/-- The first two G-vars (A 1 and C 1) are the Gaussian coordinates ξ_0, ξ_1 at every later stage. -/
lemma muRow_first {u k : ℕ} (hk : k < 2) (hu : k < u) (ξ : Fin u → ℝ) :
    muRow T μ ks nz act dact dl η lam u ξ k = ξ ⟨k, hu⟩ := by
  simp only [eg, dif_pos hu]
  have hfirst : ∀ s < k, tMat T s ≠ tMat T k := fun s hs hm =>
    cls_t_first T hk s hs ((cls_eq_iff _ _).2 ⟨hm, by
      unfold tTr; simp only [decide_eq_decide]; constructor <;> (intro h; omega)⟩)
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    zG_first_use (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) hfirst u (Nat.succ_le_of_lt hu),
    pivotStar_first _ _ _ _ _ hu (cls_t_first T hk), gramG_mu_one T μ ks nz act dact dl η lam hk, Real.sqrt_one,
    one_mul]

lemma muL00 {u : ℕ} (hu : 0 < u) : pg (muTh T μ ks nz act dact dl η lam u) 0 0 0 = 1 := by
  rw [pivotStar_first _ _ _ _ _ hu (cls_t_first T (by norm_num)),
    gramG_mu_one T μ ks nz act dact dl η lam (by norm_num), Real.sqrt_one]

end Stage

/-! ### The pivots -/

section Piv

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ}

lemma mu_piv_stage (hφ : JointPL (muPhi T μ ks nz act dact dl η lam)) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) u
        (muTh T μ ks nz act dact dl η lam u)) s s
      = cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) s
        (muTh T μ ks nz act dact dl η lam s)) s s :=
  cholRec_congr (cls (tMat T) (tTr T)) s
    (fun c d hc hd => gramGM_stage (tMat T) (tTr T) (fun _ => 1) hφ hsu.le hc hd) s

lemma mu_slope_ne (hφ : JointPL (muPhi T μ ks nz act dact dl η lam)) {j u : ℕ} (hju : j < u)
    (hp : muPiv T μ ks nz act dact dl η lam j) : pg (muTh T μ ks nz act dact dl η lam u) 0 j j ≠ 0 := by
  rw [pg_star_chol (tMat T) (tTr T) (fun _ => 1) (muPsi T μ ks nz act dact dl η lam) hφ hju le_rfl,
    mu_piv_stage hφ hju]
  exact hp

variable (hφ : JointPL (muPhi T μ ks nz act dact dl η lam)) (hη : η ≠ 0) (hinj : Function.Injective act)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ f, dl f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B)
include hφ hη hinj hdact hdact2 hdl hbd

/-- **Every needed pivot is nonzero**: the forward use of W at step t (t < T) and its transposed use. -/
theorem mu_pivots : ∀ t < T, muPiv T μ ks nz act dact dl η lam (fIdx T t) ∧
    muPiv T μ ks nz act dact dl η lam (bIdx T t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hFK : fIdx T t < tK T := fIdx_lt_tK T htT.le
  have hBK : bIdx T t < tK T := bIdx_lt_tK T htT.le
  have hF : muPiv T μ ks nz act dact dl η lam (fIdx T t) := by
    have hprev : ∀ s < fIdx T t, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (fIdx T t) →
        cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam)
          (fIdx T t) (muTh T μ ks nz act dact dl η lam (fIdx T t))) s s ≠ 0 := by
      intro s hs hc
      obtain ⟨t', rfl⟩ := cls_eq_fwd T (hs.trans hFK) hc
      have ht' : t' < t := by
        by_contra h
        exact absurd hs (not_lt.2 (by
          rcases (not_lt.1 h).lt_or_eq with h | h
          · exact (fIdx_lt_fIdx T h).le
          · rw [h]))
      rw [mu_piv_stage hφ hs]
      exact (ih t' ht' (ht'.trans htT)).1
    cases t with
    | zero =>
        refine pivot_ne_of_dep (tMat T) (tTr T) (fun _ => 1) (muPsi T μ ks nz act dact dl η lam) hφ hFK
          (show 0 < fIdx T 0 by unfold fIdx; omega) hprev
          (fun s hs hc => absurd hs (by
            obtain ⟨t', rfl⟩ := cls_eq_fwd T (hs.trans hFK) hc
            unfold fIdx
            omega)) ⟨fun _ => 0, 1, ?_⟩
        rw [mu_inp, mu_inp, muPhi_fIdx, muPhi_fIdx, h1M_zero, h1M_zero]
        intro h
        have h2 := hinj h
        have h3 := muRow_update_self T μ ks nz act dact dl η lam (fun _ => (0 : ℝ))
          ⟨0, show 0 < fIdx T 0 by unfold fIdx; omega⟩ 1
        rw [muL00 T μ ks nz act dact dl η lam (show 0 < fIdx T 0 by unfold fIdx; omega)] at h3
        simp only at h3
        have : muRow T μ ks nz act dact dl η lam (fIdx T 0) (Function.update (fun _ => (0 : ℝ))
            ⟨0, show 0 < fIdx T 0 by unfold fIdx; omega⟩ 1) 0
            = muRow T μ ks nz act dact dl η lam (fIdx T 0) (fun _ => 0) 0 := h2
        rw [h3] at this
        norm_num at this
    | succ t' =>
        have hj : bIdx T t' < fIdx T (t' + 1) := bIdx_lt_fIdx_succ T t'
        have hBp : muPiv T μ ks nz act dact dl η lam (bIdx T t') :=
          (ih t' (Nat.lt_succ_self t') ((Nat.lt_succ_self t').trans htT)).2
        refine pivot_ne_of_dep (tMat T) (tTr T) (fun _ => 1) (muPsi T μ ks nz act dact dl η lam) hφ hFK hj hprev
          (fun s hs hc => by
            obtain ⟨t'', rfl⟩ := cls_eq_fwd T (hs.trans hFK) hc
            have : t'' < t' + 1 := by
              by_contra h
              exact absurd hs (not_lt.2 (by
                rcases (not_lt.1 h).lt_or_eq with h | h
                · exact (fIdx_lt_fIdx T h).le
                · rw [h]))
            exact fIdx_lt_bIdx_of_le T (Nat.lt_succ_iff.1 this)) ⟨fun _ => 0, 1, ?_⟩
        rw [mu_inp, mu_inp, muPhi_fIdx, muPhi_fIdx]
        set L := pg (muTh T μ ks nz act dact dl η lam (fIdx T (t' + 1))) 0 (bIdx T t') (bIdx T t') with hL
        have hLne : L ≠ 0 := mu_slope_ne hφ hj hBp
        have hsh := h1M_shift (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (η := η)
          (lam := lam)
          (muRow T μ ks nz act dact dl η lam (fIdx T (t' + 1)) (fun _ => 0))
          (muRow T μ ks nz act dact dl η lam (fIdx T (t' + 1)) (Function.update (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1))
          (muMom T μ ks nz act dact dl η lam (fIdx T (t' + 1))) t' (L * (1 - 0))
          (fun i hi => (muRow_update_lt T μ ks nz act dact dl η lam (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1 hi).symm)
          (muRow_update_self T μ ks nz act dact dl η lam (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1)
        intro h
        have h2 := hinj h
        change h1M T μ ks nz act dact η lam (muRow T μ ks nz act dact dl η lam (fIdx T (t' + 1))
            (Function.update (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1)) (muMom T μ ks nz act dact dl η lam (fIdx T (t' + 1)))
              (t' + 1)
          = h1M T μ ks nz act dact η lam (muRow T μ ks nz act dact dl η lam (fIdx T (t' + 1)) (fun _ => 0))
            (muMom T μ ks nz act dact dl η lam (fIdx T (t' + 1))) (t' + 1) at h2
        rw [hsh] at h2
        have : η * (L * (1 - 0)) * dact (h1M T μ ks nz act dact η lam
            (muRow T μ ks nz act dact dl η lam (fIdx T (t' + 1)) (fun _ => 0))
            (muMom T μ ks nz act dact dl η lam (fIdx T (t' + 1))) t') = 0 := by linarith
        rw [sub_zero, mul_one] at this
        exact mul_ne_zero (mul_ne_zero hη hLne) (hdact _) this
  refine ⟨hF, ?_⟩
  have hj : fIdx T t < bIdx T t := fIdx_lt_bIdx T t
  have hprev : ∀ s < bIdx T t, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (bIdx T t) →
      cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam)
        (bIdx T t) (muTh T μ ks nz act dact dl η lam (bIdx T t))) s s ≠ 0 := by
    intro s hs hc
    obtain ⟨t', ht'T, rfl⟩ := cls_eq_bwd T htT (hs.trans hBK) hc
    have ht' : t' < t := by
      by_contra h
      exact absurd hs (not_lt.2 (by
        rcases (not_lt.1 h).lt_or_eq with h | h
        · exact (bIdx_lt_bIdx T h).le
        · rw [h]))
    rw [mu_piv_stage hφ hs]
    exact (ih t' ht' ht'T).2
  have hjs : ∀ s < bIdx T t, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (bIdx T t) → s < fIdx T t := by
    intro s hs hc
    obtain ⟨t', ht'T, rfl⟩ := cls_eq_bwd T htT (hs.trans hBK) hc
    have ht' : t' < t := by
      by_contra h
      exact absurd hs (not_lt.2 (by
        rcases (not_lt.1 h).lt_or_eq with h | h
        · exact (bIdx_lt_bIdx T h).le
        · rw [h]))
    exact bIdx_lt_fIdx T ht'
  obtain ⟨B, hB⟩ := hbd
  set u := bIdx T t with hu
  set mo := muMom T μ ks nz act dact dl η lam u with hmo
  set R : ℝ := 1 + |η| * ∑ s : Fin t, |dl (mo (outIdx T s))| * B with hR
  set ξ0 : Fin u → ℝ := fun i => if (i : ℕ) = 1 then R else 0 with hξ0
  set L := pg (muTh T μ ks nz act dact dl η lam u) 0 (fIdx T t) (fIdx T t) with hL
  have hLne : L ≠ 0 := mu_slope_ne hφ hj hF
  set a := h2M T μ ks nz act dact dl η lam (muRow T μ ks nz act dact dl η lam u ξ0) mo t with ha
  obtain ⟨y1, y2, hy⟩ := hdact2
  obtain ⟨y, hya⟩ : ∃ y, dact y ≠ dact a := by
    by_cases h1 : dact y1 = dact a
    · exact ⟨y2, fun h2 => hy (h1.trans h2.symm)⟩
    · exact ⟨y1, h1⟩
  have hone : muRow T μ ks nz act dact dl η lam u ξ0 1 = R := by
    rw [muRow_first T μ ks nz act dact dl η lam (by norm_num) (show 1 < u by rw [hu]; unfold bIdx; omega)]
    simp [hξ0]
  have hv0 : vM T μ ks nz act dact dl η lam (muRow T μ ks nz act dact dl η lam u ξ0) mo t ≠ 0 := by
    unfold vM
    rw [hone]
    have hb : |η * ∑ s : Fin t, dl (mo (outIdx T s))
          * act (h2M T μ ks nz act dact dl η lam (muRow T μ ks nz act dact dl η lam u ξ0) mo s)|
        ≤ |η| * ∑ s : Fin t, |dl (mo (outIdx T s))| * B := by
      rw [abs_mul]
      refine mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun s _ => ?_)) (abs_nonneg η)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
    have := (abs_le.1 hb).2
    intro h0
    rw [hR] at h0
    linarith
  refine pivot_ne_of_dep (tMat T) (tTr T) (fun _ => 1) (muPsi T μ ks nz act dact dl η lam) hφ hBK hj hprev hjs
    ⟨ξ0, ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L, ?_⟩
  rw [mu_inp, mu_inp, muPhi_bIdx T μ ks nz act dact dl η lam htT, muPhi_bIdx T μ ks nz act dact dl η lam htT]
  have hagree : ∀ i, i < fIdx T t → muRow T μ ks nz act dact dl η lam u ξ0 i
      = muRow T μ ks nz act dact dl η lam u
        (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)) i :=
    fun i hi => (muRow_update_lt T μ ks nz act dact dl η lam ξ0 ⟨fIdx T t, hj⟩ _ hi).symm
  have hsh := h2M_shift (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam) (muRow T μ ks nz act dact dl η lam u ξ0)
    (muRow T μ ks nz act dact dl η lam u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)))
    mo t (L * (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L - ξ0 ⟨fIdx T t, hj⟩)) hagree
    (muRow_update_self T μ ks nz act dact dl η lam ξ0 ⟨fIdx T t, hj⟩ _)
  have hval : h2M T μ ks nz act dact dl η lam
      (muRow T μ ks nz act dact dl η lam u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)))
        mo t = y := by
    rw [hsh, ← ha]
    field_simp
    ring
  have hvsame : vM T μ ks nz act dact dl η lam
      (muRow T μ ks nz act dact dl η lam u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)))
        mo t
      = vM T μ ks nz act dact dl η lam (muRow T μ ks nz act dact dl η lam u ξ0) mo t :=
    (vM_congr _ _ mo t hagree).symm
  change dl (mo (outIdx T t))
      * vM T μ ks nz act dact dl η lam
        (muRow T μ ks nz act dact dl η lam u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)))
          mo t
      * dact (h2M T μ ks nz act dact dl η lam
        (muRow T μ ks nz act dact dl η lam u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)))
          mo t)
    ≠ dl (mo (outIdx T t)) * vM T μ ks nz act dact dl η lam (muRow T μ ks nz act dact dl η lam u ξ0) mo t
      * dact (h2M T μ ks nz act dact dl η lam (muRow T μ ks nz act dact dl η lam u ξ0) mo t)
  rw [hval, hvsame, ← ha]
  intro h
  exact hya (mul_left_cancel₀ (mul_ne_zero (hdl _) hv0) h)

/-- **The Muon program is nondegenerate** (any normalisation map for which it is jointly pseudo-Lipschitz). -/
theorem muon_nonDegenerate :
    NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam)
      (muPsi T μ ks nz act dact dl η lam) (tK T) := by
  have hpiv := mu_pivots hφ hη hinj hdact hdact2 hdl hbd
  intro u j huj hj hm
  have hu : u < tK T := huj.trans hj
  by_cases hWu : isW T u
  · rcases (isW_iff T).1 hWu with ⟨t, rfl⟩ | ⟨t, ht, rfl⟩
    · have htT : t < T := by
        by_contra hT
        have hWj : isW T j := by
          by_contra h
          rw [tMat_fIdx] at hm
          exact tMat_ne_zero T hj h hm.symm
        rcases (isW_iff T).1 hWj with ⟨t2, rfl⟩ | ⟨t2, ht2, rfl⟩
        · have h12 : t < t2 := by
            by_contra h
            rcases (not_lt.1 h).lt_or_eq with h | h
            · exact absurd huj (not_lt.2 (fIdx_lt_fIdx T h).le)
            · rw [h] at huj; exact lt_irrefl _ huj
          exact absurd hj (not_lt.2 (tK_le_fIdx T (lt_of_le_of_lt (not_lt.1 hT) h12)))
        · exact absurd huj (not_lt.2 (bIdx_lt_fIdx T (lt_of_lt_of_le ht2 (not_lt.1 hT))).le)
      exact (hpiv t htT).1
    · exact (hpiv t ht).2
  · exfalso
    by_cases hWj : isW T j
    · have h0 : tMat T j = 0 := by unfold tMat; rw [if_pos hWj]
      exact tMat_ne_zero T hu hWu (hm.trans h0)
    · exact absurd (tMat_inj T hu hj hWu hWj hm) huj.ne

end Piv

end TensorEngine.Programs.GenX.Muon
