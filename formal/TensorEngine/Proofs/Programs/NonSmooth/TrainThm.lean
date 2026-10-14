/- T μP SGD steps of a relu MLP with an n × n hidden matrix (round 3, NonSmooth, instance C(2)): the no-atom
   hypothesis of the piecewise master theorem is discharged from the pivots (`relu_t_kinksOK`), so every
   pseudo-Lipschitz average of the G-vars, every moment and the executed outputs after t ≤ T steps converge
   (`relu_t_steps_out`, horizon outIdx T T: up to the last output f_T), under `NonDegenerateG`; the full horizon
   (the moments ⟨δh2_r, δh2_T⟩ of the last block) also needs a nonzero pivot of the last forward use of W
   (`relu_t_steps_full`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.Programs.NonSmooth.TrainKinks

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

lemma stepOf_le_of_lt {k : ℕ} (hk : k < tK T) : stepOf T k ≤ T := by
  have h1 : k - 2 < (T + 1) * bsz T := by
    unfold tK at hk
    have hp : 0 < bsz T * (T + 1) := Nat.mul_pos (bsz_pos T) (Nat.succ_pos T)
    rw [Nat.mul_comm]
    omega
  have h2 : (k - 2) / bsz T < T + 1 := (Nat.div_lt_iff_lt_mul (bsz_pos T)).2 h1
  unfold stepOf
  omega

lemma stepOf_le_of_le {k : ℕ} (hk : k ≤ tK T) : stepOf T k ≤ T + 1 := by
  rcases hk.lt_or_eq with h | rfl
  · exact (stepOf_le_of_lt h).trans (Nat.le_succ T)
  · unfold stepOf tK
    rw [show 2 + bsz T * (T + 1) - 2 = bsz T * (T + 1) by omega, Nat.mul_div_cancel_left _ (bsz_pos T)]

lemma posOf_tK : posOf T (tK T) = 0 := by
  unfold posOf tK
  rw [show 2 + bsz T * (T + 1) - 2 = bsz T * (T + 1) by omega, Nat.mul_mod_right]

lemma limPt_t (hl : Lip dl) (a : ℕ) :
    limPt (tMat T) (tTr T) (fun _ => 1) (tPhiE dl η T) (tPsiE dl η T) (tK T) a = ptT η T (dl := dl) a := by
  unfold limPt
  rw [pwFun_tPhiE, pwFun_tPsiE]

variable (hl : Lip dl) (hη : η ≠ 0)
  (hND : NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T) (tK T))
include hl hη hND

lemma piv_bIdx {s : ℕ} (hs : s + 1 ≤ T) : tPiv Ops.relu heav dl η T (bIdx T s) :=
  hND (bIdx T s) (fIdx T (s + 1)) (bIdx_lt_fIdx_succ T s) (fIdx_lt_tK T hs)
    (by rw [tMat_bIdx T (by omega), tMat_fIdx])

lemma piv_fIdx {r : ℕ} (hr : r < T) : tPiv Ops.relu heav dl η T (fIdx T r) :=
  hND (fIdx T r) (bIdx T r) (fIdx_lt_bIdx T r) (bIdx_lt_tK T hr.le)
    (by rw [tMat_fIdx, tMat_bIdx T hr])

/-- The kinks relu'(h1_s) of instruction or moment a (all coordinates read are below a). -/
lemma nk_h1_at {a s : ℕ} (ha : 0 < a) (hs : s ≤ T) (hread : ∀ s' < s, bIdx T s' < a) :
    stdPi a {ξ | (h1E η T a s).eval (ptT η T (dl := dl) a ξ) = 0} = 0 := by
  have e : {ξ | (h1E η T a s).eval (ptT η T (dl := dl) a ξ) = 0}
      = {ξ | h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) s = 0} := by
    ext ξ
    simp only [Set.mem_setOf_eq]
    rw [eval_h1E]
  rw [e]
  exact null_h1 hl η T hη ha s fun s' hs' => ⟨hread s' hs', piv_bIdx hl hη hND (by omega)⟩

/-- The kinks relu'(h2_r). -/
lemma nk_h2_at {a r : ℕ} (hra : fIdx T r < a) (hpiv : tPiv Ops.relu heav dl η T (fIdx T r)) :
    stdPi a {ξ | (h2E dl η T a r).eval (ptT η T (dl := dl) a ξ) = 0} = 0 := by
  have e : {ξ | (h2E dl η T a r).eval (ptT η T (dl := dl) a ξ) = 0}
      = {ξ | h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) r = 0} := by
    ext ξ
    simp only [Set.mem_setOf_eq]
    rw [eval_h2E]
  rw [e]
  exact null_h2 hl η T hra hpiv

/-- The kinks of the input of instruction a have no atom (nothing assumed about the last forward use of W). -/
lemma kinkPhi_at {a : ℕ} (ha : a < tK T) : (tPhiE dl η T a).NoKinkAtom (stdPi a) (ptT η T (dl := dl) a) := by
  have ht := stepOf_le_of_lt ha
  unfold tPhiE
  split_ifs with h1 h2
  · have hdec := decode T h1.1
    rw [h1.2] at hdec
    refine nk_reluE (nk_h1E η T _ fun s hs => nk_h1_at hl hη hND (by omega) (hs.le.trans ht)
      fun s' hs' => ?_)
    have := bIdx_lt_fIdx T (hs'.trans hs)
    unfold fIdx at this
    omega
  · have hdec := decode T h2.1
    rw [h2.2.1] at hdec
    refine nk_d2E dl η T _ fun r hr => nk_h2_at hl hη hND ?_ (piv_fIdx hl hη hND (by omega))
    have := fIdx_lt_bIdx_of_le T hr
    unfold bIdx at this
    omega
  · exact noKink_cstE _ _ 1

/-- The kinks of moment b have no atom; the moments ⟨δh2_r, δh2_T⟩ of the last block (b > outIdx T T) need the
    pivot of the last forward use of W. -/
lemma kinkPsi_at {b : ℕ} (hb : b ≤ tK T) (hL : b ≤ outIdx T T ∨ tPiv Ops.relu heav dl η T (fIdx T T)) :
    (tPsiE dl η T b).NoKinkAtom (stdPi b) (ptT η T (dl := dl) b) := by
  have ht := stepOf_le_of_le hb
  unfold tPsiE
  split_ifs with h1 h2 h3
  · have hdec := decode T h1.1
    have hread : ∀ s' < stepOf T b, bIdx T s' < b := fun s' hs' => by
      rw [hdec]
      have := bIdx_lt_bS (T := T) hs'
      unfold bS at this
      omega
    refine nk_mul2E (nk_reluE (nk_h1E η T _ fun s hs => nk_h1_at hl hη hND (by omega) (by omega)
      fun s' hs' => hread s' (by omega))) (nk_reluE (nk_h1E η T _ fun s hs => nk_h1_at hl hη hND (by omega)
        (by omega) fun s' hs' => hread s' (by omega)))
  · have hdec := decode T h2.1
    rw [h2.2] at hdec
    have hbK : b < tK T := by
      rcases hb.lt_or_eq with h | h
      · exact h
      · have := posOf_tK (T := T); rw [← h, h2.2] at this; omega
    have ht' := stepOf_le_of_lt hbK
    have hread : ∀ r < stepOf T b, fIdx T r < b := fun r hr => by
      rw [hdec]
      have := fIdx_lt_fIdx T hr
      unfold fIdx at this ⊢
      omega
    refine nk_mul2E (nk_vE dl η T _ fun r hr => nk_h2_at hl hη hND (hread r hr) (piv_fIdx hl hη hND (by omega)))
      (nk_reluE (nk_h2E dl η T _ fun r hr => nk_h2_at hl hη hND (hread r hr) (piv_fIdx hl hη hND (by omega))))
  · have hdec := decode T h3.1
    have hbK : b < tK T := by
      rcases hb.lt_or_eq with h | h
      · exact h
      · have := posOf_tK (T := T); rw [← h] at this; omega
    have ht' := stepOf_le_of_lt hbK
    have hread : ∀ r ≤ stepOf T b, fIdx T r < b := fun r hr => by
      rw [hdec]
      rcases hr.lt_or_eq with h | rfl
      · have := fIdx_lt_fIdx T h
        unfold fIdx at this ⊢
        omega
      · unfold fIdx
        omega
    have hpivQ : ∀ r ≤ stepOf T b, tPiv Ops.relu heav dl η T (fIdx T r) := fun r hr => by
      rcases Nat.lt_or_ge r T with h | h
      · exact piv_fIdx hl hη hND h
      · have hrT : r = T := by omega
        have hst : stepOf T b = T := by omega
        subst hrT
        rcases hL with h' | h'
        · exfalso
          rw [hst] at hdec
          unfold outIdx at h'
          omega
        · exact h'
    refine nk_mul2E (nk_d2E dl η T _ fun r hr => nk_h2_at hl hη hND (hread r (by omega)) (hpivQ r (by omega)))
      (nk_d2E dl η T _ fun r hr => nk_h2_at hl hη hND (hread r hr) (hpivQ r hr))
  · exact noKink_cstE _ _ 0

/-- **The no-atom hypothesis of the relu T-step program is discharged** (full horizon; the last block's moments
    need the pivot of the last forward use). -/
theorem relu_t_kinksOK (hlast : tPiv Ops.relu heav dl η T (fIdx T T)) :
    KinksOK (tMat T) (tTr T) (fun _ => 1) (tPhiE dl η T) (tPsiE dl η T) (tK T) :=
  ⟨fun a ha => by rw [limPt_t hl]; exact kinkPhi_at hl hη hND ha,
   fun b hb => by rw [limPt_t hl]; exact kinkPsi_at hl hη hND hb (Or.inr hlast)⟩

omit hl hη hND

/-! ### The horizon outIdx T T (up to the last output; no last-block moments) -/

/-- The limit parameters depend on the horizon only through which uses are used again. -/
lemma thetaStarG_horizon {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K K' : ℕ} :
    ∀ k, (∀ k' < k, (Programs.usedLater mat K k' ↔ Programs.usedLater mat K' k')) →
      thetaStarG mat tr σ φ ψ K k = thetaStarG mat tr σ φ ψ K' k
  | 0, _ => funext fun s => s.elim0
  | k + 1, h => by
      have ih := thetaStarG_horizon mat tr σ φ ψ k fun k' hk' => h k' (Nat.lt_succ_of_lt hk')
      show growP (thetaStarG mat tr σ φ ψ K k) (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k))
        = growP (thetaStarG mat tr σ φ ψ K' k) (newRowStar mat tr σ φ ψ K' k (thetaStarG mat tr σ φ ψ K' k))
      rw [ih]
      have hu := h k (Nat.lt_succ_self k)
      congr 1
      funext t
      unfold newRowStar
      by_cases hK : Programs.usedLater mat K k
      · have hK' := hu.1 hK
        simp only [hK, hK', and_true]
      · have hK' : ¬ Programs.usedLater mat K' k := fun h' => hK (hu.2 h')
        simp only [hK, hK', and_false]

lemma notW_after {j : ℕ} (hj : outIdx T T ≤ j) (hjK : j < tK T) : ¬ isW T j := by
  intro hW
  rcases (isW_iff T).1 hW with ⟨t, rfl⟩ | ⟨t, ht, rfl⟩
  · rcases Nat.lt_or_ge T t with h | h
    · have := Nat.mul_le_mul_left (bsz T) (show T + 1 ≤ t from h)
      unfold fIdx tK at *
      omega
    · have := fIdx_lt_outIdx T T
      have h2 : fIdx T t ≤ fIdx T T := by
        rcases h.lt_or_eq with h' | rfl
        · exact (fIdx_lt_fIdx T h').le
        · exact le_rfl
      omega
  · have := bIdx_lt_fIdx T ht
    have := fIdx_lt_outIdx T T
    omega

lemma outIdx_le_tK : outIdx T T ≤ tK T := (idx_lt_tK T (by unfold bsz; omega) le_rfl).le

lemma usedLater_horizon {k : ℕ} (hk : k < outIdx T T) :
    Programs.usedLater (tMat T) (tK T) k ↔ Programs.usedLater (tMat T) (outIdx T T) k := by
  have hkK : k < tK T := hk.trans_le (outIdx_le_tK (T := T))
  constructor
  · rintro ⟨j, hj, hm⟩
    obtain ⟨hkj, hjK⟩ := Finset.mem_Ioo.1 hj
    by_cases hjo : j < outIdx T T
    · exact ⟨j, Finset.mem_Ioo.2 ⟨hkj, hjo⟩, hm⟩
    · exfalso
      have hnW := notW_after (T := T) (not_lt.1 hjo) hjK
      by_cases hW : isW T k
      · have h0 : tMat T k = 0 := by unfold tMat; rw [if_pos hW]
        exact tMat_ne_zero T hjK hnW (hm.trans h0)
      · exact absurd (tMat_inj T hjK hkK hnW hW hm) (Nat.ne_of_gt hkj)
  · rintro ⟨j, hj, hm⟩
    obtain ⟨hkj, hjo⟩ := Finset.mem_Ioo.1 hj
    exact ⟨j, Finset.mem_Ioo.2 ⟨hkj, hjo.trans_le (outIdx_le_tK (T := T))⟩, hm⟩

lemma tTh_horizon {k : ℕ} (hk : k ≤ outIdx T T) :
    thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T) (outIdx T T) k
      = tTh Ops.relu heav dl η T k :=
  (thetaStarG_horizon _ _ _ _ _ k fun k' hk' => (usedLater_horizon (hk'.trans_le hk)).symm)

lemma limPt_o (hl : Lip dl) {a : ℕ} (ha : a ≤ outIdx T T) :
    limPt (tMat T) (tTr T) (fun _ => 1) (tPhiE dl η T) (tPsiE dl η T) (outIdx T T) a = ptT η T (dl := dl) a := by
  unfold limPt
  rw [pwFun_tPhiE, pwFun_tPsiE, tTh_horizon ha]

/-- The moments of the stage-(tK T) array up to stage outIdx T T are those of the stage-(outIdx T T) array. -/
lemma momF_horizon {n b : ℕ} (hb : b ≤ outIdx T T) (Ws : Idx (tK T + 1) n → ℝ) :
    momF (tPsi Ops.relu heav dl η T) (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi Ops.relu heav dl η T)
        (tPsi Ops.relu heav dl η T)) n (tK T) Ws) b
      = momF (tPsi Ops.relu heav dl η T) (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi Ops.relu heav dl η T)
        (tPsi Ops.relu heav dl η T)) n (outIdx T T) Ws) b := by
  rw [← momF_restrict _ _ (outIdx_le_tK (T := T)) b hb, gvarsT_restrictD _ _ _ (outIdx_le_tK (T := T)) Ws]

include hl hη hND

/-- **T μP SGD steps of the relu MLP, up to the last output**: with horizon outIdx T T (every instruction up to
    the output f_T), the no-atom hypothesis holds WITHOUT any assumption on the last forward use, and the averages
    of the first outIdx T T G-vars, every moment b ≤ outIdx T T and the executed outputs f_t (t ≤ T) converge. -/
theorem relu_t_steps_out :
    KinksOK (tMat T) (tTr T) (fun _ => 1) (tPhiE dl η T) (tPsiE dl η T) (outIdx T T) ∧
    (∀ (f : (Fin (outIdx T T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |(∑ i, f (gvarsT (tMat T) (tTr T)
          (xM (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T)) n (outIdx T T) Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (outIdx T T)
            (tTh Ops.relu heav dl η T (outIdx T T)) ξ) ∂(stdPi (outIdx T T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ outIdx T T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |momF (tPsi Ops.relu heav dl η T)
        (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T)) n (tK T) Ws) b
        - ∫ ξ, tPsi Ops.relu heav dl η T b (fun c : Fin b => pg (tTh Ops.relu heav dl η T b) 4 c c)
            (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) b (tTh Ops.relu heav dl η T b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) ∧
    (∀ t ≤ T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut Ops.relu
        (tState Ops.relu heav dl η T Ws t).2.1 (tState Ops.relu heav dl η T Ws t).1
        (tState Ops.relu heav dl η T Ws t).2.2 ![1, 0]
        - ∫ ξ, tPsi Ops.relu heav dl η T (outIdx T t)
            (fun c : Fin (outIdx T t) => pg (tTh Ops.relu heav dl η T (outIdx T t)) 4 c c)
            (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (outIdx T t)
              (tTh Ops.relu heav dl η T (outIdx T t)) ξ) ∂(stdPi (outIdx T t))|}) atTop (𝓝 0)) := by
  have hKO : KinksOK (tMat T) (tTr T) (fun _ => 1) (tPhiE dl η T) (tPsiE dl η T) (outIdx T T) :=
    ⟨fun a ha => by
      rw [limPt_o hl ha.le]
      exact kinkPhi_at hl hη hND (ha.trans_le (outIdx_le_tK (T := T))),
     fun b hb => by
      rw [limPt_o hl hb]
      exact kinkPsi_at hl hη hND (hb.trans (outIdx_le_tK (T := T))) (Or.inl hb)⟩
  have hφ := tPhiE_wf_of η T hl
  have hψ := tPsiE_wf_of η T hl
  have hND' : NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (pwFun (tPhiE dl η T)) (pwFun (tPsiE dl η T))
      (outIdx T T) := by
    rw [pwFun_tPhiE, pwFun_tPsiE]
    intro u j huj hj hm
    rw [tTh_horizon (huj.trans hj).le]
    exact hND u j huj (hj.trans_le (outIdx_le_tK (T := T))) hm
  have hRS := rankStable_of_nonDegenerate _ _ _ hND'
  have hmaster := netsorPW_master (tMat T) (tTr T) (fun _ => 1) hφ hψ (outIdx T T) hRS hKO
  have hmom := fun b (hb : b ≤ outIdx T T) => netsorPW_moments (tMat T) (tTr T) (fun _ => 1) hφ hψ (outIdx T T)
    hRS hKO hb
  rw [pwFun_tPhiE, pwFun_tPsiE, tTh_horizon le_rfl] at hmaster
  rw [pwFun_tPhiE, pwFun_tPsiE] at hmom
  have hmom' : ∀ b ≤ outIdx T T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |momF
      (tPsi Ops.relu heav dl η T) (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi Ops.relu heav dl η T)
        (tPsi Ops.relu heav dl η T)) n (tK T) Ws) b
      - ∫ ξ, tPsi Ops.relu heav dl η T b (fun c : Fin b => pg (tTh Ops.relu heav dl η T b) 4 c c)
          (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) b (tTh Ops.relu heav dl η T b) ξ)
        ∂(stdPi b)|}) atTop (𝓝 0) := by
    intro b hb ε hε
    have h := hmom b hb ε hε
    rw [tTh_horizon hb] at h
    refine h.congr' (Eventually.of_forall fun n => ?_)
    congr 1
    ext Ws
    simp only [Set.mem_setOf_eq]
    rw [momF_horizon hb]
  refine ⟨hKO, hmaster, hmom', fun t ht ε hε => ?_⟩
  have hk : outIdx T t ≤ outIdx T T := by
    unfold outIdx
    have := Nat.mul_le_mul_left (bsz T) ht
    omega
  refine (hmom' (outIdx T t) hk ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(tState_out (act := Ops.relu) (dact := heav) (dl := dl) (η := η) (Ws := Ws) ht).1]

/-- **The full horizon tK T**: with a nonzero pivot of the last forward use of W, the no-atom hypothesis holds for
    every instruction and moment, and every average of the tK T G-vars and every moment converges. -/
theorem relu_t_steps_full (hlast : tPiv Ops.relu heav dl η T (fIdx T T)) :
    KinksOK (tMat T) (tTr T) (fun _ => 1) (tPhiE dl η T) (tPsiE dl η T) (tK T) ∧
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |(∑ i, f (gvarsT (tMat T) (tTr T)
          (xM (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T)) n (tK T) Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (tK T)
            (tTh Ops.relu heav dl η T (tK T)) ξ) ∂(stdPi (tK T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ tK T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |momF (tPsi Ops.relu heav dl η T)
        (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T)) n (tK T) Ws) b
        - ∫ ξ, tPsi Ops.relu heav dl η T b (fun c : Fin b => pg (tTh Ops.relu heav dl η T b) 4 c c)
            (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) b (tTh Ops.relu heav dl η T b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) := by
  have hKO := relu_t_kinksOK hl hη hND hlast
  have hφ := tPhiE_wf_of η T hl
  have hψ := tPsiE_wf_of η T hl
  have hND' : NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (pwFun (tPhiE dl η T)) (pwFun (tPsiE dl η T)) (tK T) := by
    rw [pwFun_tPhiE, pwFun_tPsiE]
    exact hND
  have hmaster := netsorPW_master (tMat T) (tTr T) (fun _ => 1) hφ hψ (tK T)
    (rankStable_of_nonDegenerate _ _ _ hND') hKO
  have hmom := fun b (hb : b ≤ tK T) => netsorPW_moments (tMat T) (tTr T) (fun _ => 1) hφ hψ (tK T)
    (rankStable_of_nonDegenerate _ _ _ hND') hKO hb
  rw [pwFun_tPhiE, pwFun_tPsiE] at hmaster hmom
  exact ⟨hKO, hmaster, hmom⟩

end TensorEngine.Programs.GenX.NonSmooth
