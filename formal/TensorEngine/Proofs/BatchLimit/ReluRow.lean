/- The row functions of the relu batch program along a fresh direction (`ReluFresh.lean`): what the forward and
   backward rows of one step read, the first columns of the limit row map, the forward directions, and the Ż
   coefficients between sub-steps of one step. -/
import TensorEngine.Proofs.BatchLimit.Inv
import TensorEngine.Proofs.BatchLimit.ReluEval
import TensorEngine.Proofs.BatchLimit.ReluFresh
import TensorEngine.Proofs.Programs.NonSmooth.Dir

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

variable (c : Cfg)

/-! ### Cuts and steps -/

lemma cut_mono {q s : ℕ} (h : q ≤ s) : c.cut q ≤ c.cut s :=
  Nat.mul_le_mul_left _ (Nat.div_le_div_right h)

lemma cut_sub {s : ℕ} (hs : c.P ≤ s) : c.cut (s - c.P) = c.cut s - c.P := by
  obtain ⟨s', rfl⟩ := Nat.exists_eq_add_of_le' hs
  unfold cut
  rw [Nat.add_sub_cancel, Nat.add_div_right _ c.P_pos, Nat.mul_add, Nat.mul_one, Nat.add_sub_cancel]

lemma ex_sub {s : ℕ} (hs : c.P ≤ s) : c.ex (s - c.P) = c.ex s := by
  obtain ⟨s', rfl⟩ := Nat.exists_eq_add_of_le' hs
  unfold ex
  rw [Nat.add_sub_cancel, Nat.add_mod_right]

/-! ### Congruences and the step split of h1 -/

variable {c}

/-- h1_s reads the G-vars and the moments below the block of cut s only. -/
lemma h1F_congr_cut (u u' m m' : ℕ → ℝ) :
    ∀ s < c.nb, (∀ i < c.bS (c.cut s), u i = u' i) → (∀ b < c.bS (c.cut s), m b = m' b) →
      c.h1F u m s = c.h1F u' m' s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hu hm
  rw [h1F_eq, h1F_eq]
  have hsum1 : (∑ j : Fin c.d, c.X (c.ex s) j * u j) = ∑ j : Fin c.d, c.X (c.ex s) j * u' j :=
    Finset.sum_congr rfl fun j _ => by rw [hu j (c.j_lt_bS j.isLt _)]
  have hsum2 : (∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
        ((u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
          * c.dact (c.h1F u m r))))
      = ∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
        ((u' (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m' (c.qIdx q r) * c.act (c.h1F u' m' q)))
          * c.dact (c.h1F u' m' r))) := by
    refine Finset.sum_congr rfl fun r _ => ?_
    have hrs : (r : ℕ) < s := c.lt_of_cut r.isLt
    have hS : c.bS (c.cut r) ≤ c.bS (c.cut s) := c.bS_le_bS (c.cut_mono hrs.le)
    have hinner : (∑ q : Fin (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
        = ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m' (c.qIdx q r) * c.act (c.h1F u' m' q)) := by
      refine Finset.sum_congr rfl fun q _ => ?_
      have hqr : (q : ℕ) < r := c.lt_of_cut q.isLt
      have hqS : c.bS (c.cut q) ≤ c.bS (c.cut s) := c.bS_le_bS (c.cut_mono (hqr.le.trans hrs.le))
      have hq : (q : ℕ) < c.N := c.qlt_N q.isLt (c.cut_lt_nb r.isLt hs)
      rw [hm _ ((c.qIdx_lt_bIdx hq r).trans (c.bIdx_lt_bS r.isLt)),
        ih q (hqr.trans hrs) ((hqr.trans hrs).trans hs) (fun i hi => hu i (hi.trans_le hqS)) (fun b hb => hm b (hb.trans_le hqS))]
    rw [hinner, hu _ (c.bIdx_lt_bS r.isLt),
      ih r hrs (hrs.trans hs) (fun i hi => hu i (hi.trans_le hS)) (fun b hb => hm b (hb.trans_le hS))]
  rw [hsum1, hsum2]

/-- Without learning rate, h1_s is the linear first layer. -/
lemma h1F_eta0 (h : c.η = 0) (u m : ℕ → ℝ) (s : ℕ) : c.h1F u m s = ∑ j : Fin c.d, c.X (c.ex s) j * u j := by
  rw [h1F_eq, h, zero_mul, sub_zero]

/-- h1_s is h1 of the same example one step earlier, minus the update of the batch examples of the last step. -/
lemma h1F_prev {s : ℕ} (hs : c.P ≤ s) (u m : ℕ → ℝ) :
    c.h1F u m s = c.h1F u m (s - c.P) - c.η * ∑ q ∈ Finset.Ico (c.cut s - c.P) (c.cut s), c.wt (c.ex q) *
      (c.gram (c.ex q) (c.ex s) * ((u (c.bIdx q) - c.η * ∑ p ∈ Finset.range (c.cut q),
        c.wt (c.ex p) * (m (c.qIdx p q) * c.act (c.h1F u m p))) * c.dact (c.h1F u m q))) := by
  rw [h1F_range, h1F_range c (s := s - c.P), c.cut_sub hs, c.ex_sub hs,
    ← Finset.sum_range_add_sum_Ico _ (Nat.sub_le (c.cut s) c.P)]
  ring

/-- h1 of the next sub-step when both cuts are the sub-step itself (B + E = 1): one more term of the sum. -/
lemma h1F_succ_gen {s : ℕ} (h1 : c.cut (s + 1) = s + 1) (h0 : c.cut s = s)
    (hx : c.ex (s + 1) = c.ex s) (u m : ℕ → ℝ) :
    c.h1F u m (s + 1) = c.h1F u m s - c.η * (c.wt (c.ex s) * (c.gram (c.ex s) (c.ex (s + 1)) *
      ((u (c.bIdx s) - c.η * ∑ p ∈ Finset.range s, c.wt (c.ex p) * (m (c.qIdx p s) * c.act (c.h1F u m p)))
        * c.dact (c.h1F u m s)))) := by
  have e1 := Cfg.h1F_range c u m (s + 1)
  have e0 := Cfg.h1F_range c u m s
  rw [h1, Finset.sum_range_succ, h0, hx] at e1
  rw [h0] at e0
  rw [hx]
  linear_combination e1 - e0

/-- h2, v and δh2 of a batch sub-step q read the forward coordinates of the batch sub-steps p ≤ q and the readout
    column only (the evaluation sub-steps carry weight 0). -/
lemma h2F_congr_batch (u u' m : ℕ → ℝ) (hd : u c.d = u' c.d) :
    ∀ q, c.ex q < c.B → (∀ p ≤ q, c.ex p < c.B → u (c.fIdx p) = u' (c.fIdx p)) →
      c.h2F u m q = c.h2F u' m q ∧ c.vF u m q = c.vF u' m q ∧ c.d2F u m q = c.d2F u' m q := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
  intro hq hu
  have hlt : ∀ r ∈ Finset.range (c.cut q), r < q := fun r hr => c.lt_of_cut (Finset.mem_range.1 hr)
  have ih' : ∀ r ∈ Finset.range (c.cut q), c.ex r < c.B →
      c.h2F u m r = c.h2F u' m r ∧ c.vF u m r = c.vF u' m r ∧ c.d2F u m r = c.d2F u' m r := fun r hr hrB =>
    ih r (hlt r hr) hrB fun p hp hpB => hu p (hp.trans (hlt r hr).le) hpB
  have hv : c.vF u m q = c.vF u' m q := by
    rw [vF_range, vF_range, hd]
    congr 2
    refine Finset.sum_congr rfl fun r hr => ?_
    by_cases hrB : c.ex r < c.B
    · rw [(ih' r hr hrB).1]
    · rw [c.wt_of_ge (not_lt.1 hrB), zero_mul, zero_mul]
  have hh : c.h2F u m q = c.h2F u' m q := by
    rw [h2F_range, h2F_range, hu q le_rfl hq]
    congr 2
    refine Finset.sum_congr rfl fun r hr => ?_
    by_cases hrB : c.ex r < c.B
    · rw [(ih' r hr hrB).2.2]
    · rw [c.wt_of_ge (not_lt.1 hrB), zero_mul, zero_mul]
  refine ⟨hh, hv, ?_⟩
  unfold d2F
  rw [hh, hv]

/-- h2_s minus its own forward coordinate reads the forward coordinates of the batch sub-steps before cut s only,
    and the readout column. -/
lemma h2F_sub_congr (u u' m : ℕ → ℝ) (s : ℕ) (hd : u c.d = u' c.d)
    (hu : ∀ p < c.cut s, c.ex p < c.B → u (c.fIdx p) = u' (c.fIdx p)) :
    c.h2F u m s - u (c.fIdx s) = c.h2F u' m s - u' (c.fIdx s) := by
  rw [h2F_range, h2F_range, sub_sub_cancel_left, sub_sub_cancel_left]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  have hrs : r < c.cut s := Finset.mem_range.1 hr
  by_cases hrB : c.ex r < c.B
  · rw [(c.h2F_congr_batch u u' m hd r hrB fun p hp hpB => hu p (lt_of_le_of_lt hp hrs) hpB).2.2]
  · rw [c.wt_of_ge (not_lt.1 hrB), zero_mul, zero_mul]

/-! ### The forward directions -/

section Rows

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav)

lemma K_pos : 0 < c.K := by
  unfold K o
  omega

/-- An instruction of the matrix W is a use of W. -/
lemma isW_of_tMat_zero {t : ℕ} (hm : c.tMat t = 0) : c.isW t := by
  by_contra h
  unfold tMat at hm
  rw [ite_eq_right h] at hm
  have := congrArg Fin.val hm
  have := c.K_pos
  simp only [Fin.val_zero] at *
  omega

/-- The forward uses of W are the instructions fIdx r. -/
lemma fwd_of {t : ℕ} (hm : c.tMat t = 0) (htr : c.tTr t = false) : ∃ r, t = c.fIdx r := by
  obtain ⟨hot, h | ⟨h1, h2, h3⟩⟩ := c.isW_of_tMat_zero hm
  · refine ⟨c.stepOf t, ?_⟩
    have := c.decode hot
    unfold fIdx
    omega
  · simp [tTr, hot, h1, h2, h3] at htr

/-- The transposed uses of W are the instructions bIdx q of the batch sub-steps q < N. -/
lemma bwd_of {t : ℕ} (hm : c.tMat t = 0) (htr : c.tTr t = true) : ∃ q, t = c.bIdx q ∧ q < c.N ∧ c.ex q < c.B := by
  obtain ⟨hot, h | ⟨h1, h2, h3⟩⟩ := c.isW_of_tMat_zero hm
  · simp [tTr, h] at htr
    omega
  · refine ⟨c.stepOf t, ?_, h2, h3⟩
    have := c.decode hot
    unfold bIdx
    omega

/-- Every instruction of the class of a forward use of W is a forward use of W. -/
lemma cls_fwd {t r : ℕ} (hc : cls c.tMat c.tTr t = cls c.tMat c.tTr (c.fIdx r)) : ∃ r', t = c.fIdx r' := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
  rw [c.tMat_fIdx] at hm
  rw [c.tTr_fIdx] at htr
  exact c.fwd_of hm htr

/-- A forward use of W of the class of the forward use of relu(h1_r), before it, is the use of an earlier sub-step. -/
lemma cls_fwd_lt {t r : ℕ} (hc : cls c.tMat c.tTr t = cls c.tMat c.tTr (c.fIdx r)) (ht : t < c.fIdx r) :
    ∃ r' < r, t = c.fIdx r' := by
  obtain ⟨r', rfl⟩ := c.cls_fwd hc
  refine ⟨r', ?_, rfl⟩
  by_contra h
  rcases (not_lt.1 h).lt_or_eq with h' | rfl
  · have := c.fIdx_lt_fIdx h'
    omega
  · exact lt_irrefl _ ht


/-- The G-vars below the updated row coordinate are unchanged. -/
lemma eg_zG_update_lt {a : ℕ} (θ : GenX.ParG a) (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) {i : ℕ} (hi : i < j) :
    eg (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ (Function.update ξ j x)) i
      = eg (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ ξ) i := by
  have hia : i < a := hi.trans j.isLt
  simp only [eg, dite_eq_left hia]
  exact stG_update_lt c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) θ ξ j x ⟨i, hia⟩ hi 0

include hact hdact in
/-- The input of a forward use of W is relu of h1, which reads the G-vars below the block of its cut only (all of
    them below d if η = 0). -/
lemma inp_fwd_update {r : ℕ} (hr : r < c.nb) {a : ℕ} (θ : GenX.ParG a) (hra : c.fIdx r ≤ a) (j : Fin a)
    (hj : c.bS (c.cut r) ≤ j ∨ c.η = 0 ∧ c.d ≤ j) (ξ : Fin a → ℝ) (x : ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.fIdx r)
        (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ (Function.update ξ j x))
      = inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.fIdx r)
        (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ ξ) := by
  unfold inpM
  have key : ∀ m u : Fin (c.fIdx r) → ℝ, pwFun c.tPhiE (c.fIdx r) m u = Ops.relu (c.h1F (eg u) (eg m) r) :=
    fun m u => by rw [pwFun_tPhiE hact hdact, c.tPhi_fIdx, hact]
  rw [dite_eq_left hra, dite_eq_left hra, key, key]
  refine congrArg (fun y => 1 * Ops.relu y) ?_
  rcases hj with hj | ⟨hη, hj⟩
  · refine c.h1F_congr_cut _ _ _ _ r hr (fun i hi => ?_) fun b _ => rfl
    rw [eg_castLE hra _ (hi.trans_le ((c.bS_le_bS (c.cut_le r)).trans (c.bS_le_fIdx r))),
      eg_castLE hra _ (hi.trans_le ((c.bS_le_bS (c.cut_le r)).trans (c.bS_le_fIdx r)))]
    exact c.eg_zG_update_lt θ ξ j x (hi.trans_le hj)
  · rw [c.h1F_eta0 hη, c.h1F_eta0 hη]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [eg_castLE hra _ ((c.d_lt_fIdx r).trans' i.isLt), eg_castLE hra _ ((c.d_lt_fIdx r).trans' i.isLt),
      c.eg_zG_update_lt θ ξ j x (i.isLt.trans_le hj)]

include hact hdact in
/-- **The forward directions depend on the row only through h1 of earlier steps.** The direction of the forward use of
    W on relu(h1_r) (any parameters) is unchanged when a row coordinate j is moved, as soon as j is in or after the
    block of cut r (any j ≥ d if η = 0). -/
lemma sg_fwd_update : ∀ r, r < c.nb → ∀ {a : ℕ} (θ : GenX.ParG a), c.fIdx r < a → ∀ j : Fin a,
    (c.bS (c.cut r) ≤ j ∨ c.η = 0 ∧ c.d ≤ j) → ∀ (ξ : Fin a → ℝ) (x : ℝ),
      sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ (Function.update ξ j x)) 1 (c.fIdx r)
        = sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ ξ) 1 (c.fIdx r) := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
  intro hr a θ hra j hj ξ x
  rw [sg_dir_rec _ _ _ _ hra θ, sg_dir_rec _ _ _ _ hra θ, c.inp_fwd_update hact hdact hr θ hra.le j hj ξ x]
  congr 2
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with htc
  · obtain ⟨r', hrr, hr'⟩ := c.cls_fwd_lt htc t.isLt
    have hj' : c.bS (c.cut r') ≤ j ∨ c.η = 0 ∧ c.d ≤ j :=
      hj.imp (fun h => (c.bS_le_bS (c.cut_mono hrr.le)).trans h) id
    rw [hr']
    congr 1
    exact ih r' hrr (hrr.trans hr) θ (c.fIdx_lt_fIdx hrr |>.trans hra) j hj' ξ x
  · rfl

/-! ### The limit row map -/

/-- The limit parameters θ*_a of the relu batch program (the φ, ψ of `limPt`). -/
abbrev thE (c : Cfg) (a : ℕ) : GenX.ParG a :=
  thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K a

/-- Its stage-a row map (the G-vars of a Gaussian row). -/
abbrev zE (c : Cfg) (a : ℕ) (ξ : Fin a → ℝ) : Fin a → ℝ :=
  zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thE a) ξ

/-- Its directions. -/
abbrev sE (c : Cfg) (a : ℕ) (ξ : Fin a → ℝ) : Fin a → Fin 2 → ℝ :=
  stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thE a) ξ

/-! ### The columns of U and the readout weights -/

lemma o_le_K : c.o ≤ c.K := by
  unfold K
  omega

lemma tMat_val_of_lt {k : ℕ} (hk : k < c.o) : (c.tMat k).val = k + 1 := by
  have h : ¬ c.isW k := fun h => by
    have := h.1
    omega
  have := c.o_le_K
  unfold tMat
  rw [ite_eq_right h]
  simp only
  omega

lemma tPhiE_of_lt {k : ℕ} (hk : k < c.o) (m u : Fin k → ℝ) : pwFun c.tPhiE k m u = 1 := by
  unfold pwFun tPhiE
  rw [ite_eq_right (fun h => by have := h.1; omega), ite_eq_right (fun h => by have := h.1; omega)]
  exact eval_cstE 1 _

/-! ### Classes of the uses of W -/

lemma cls_fIdx (q r : ℕ) : cls c.tMat c.tTr (c.fIdx q) = cls c.tMat c.tTr (c.fIdx r) :=
  (GenX.cls_eq_iff _ _).2 ⟨by rw [c.tMat_fIdx, c.tMat_fIdx], by rw [c.tTr_fIdx, c.tTr_fIdx]⟩

lemma cls_bIdx {q r : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B) (hr : r < c.N) (hrB : c.ex r < c.B) :
    cls c.tMat c.tTr (c.bIdx q) = cls c.tMat c.tTr (c.bIdx r) :=
  (GenX.cls_eq_iff _ _).2 ⟨by rw [c.tMat_bIdx hq hqB, c.tMat_bIdx hr hrB], by rw [c.tTr_bIdx hq hqB, c.tTr_bIdx hr hrB]⟩

/-- The columns of U and the readout weights have classes of their own. -/
lemma cls_ne_of_lt_o {j : ℕ} (hj : j < c.o) {t : ℕ} (ht : c.o ≤ t) :
    cls c.tMat c.tTr j ≠ cls c.tMat c.tTr t := fun h => by
  have h1 := congrArg Fin.val ((GenX.cls_eq_iff _ _).1 h).1
  rw [c.tMat_val_of_lt hj] at h1
  have hK : c.o < c.K := by
    have := Nat.mul_pos c.bsz_pos (show 0 < c.nb from by unfold nb; have := c.P_pos; omega)
    unfold K
    omega
  unfold tMat at h1
  split_ifs at h1 with hW
  · simp at h1
  · simp only at h1
    omega

/-- The instructions of the class opposite to a forward use of W are transposed uses of batch sub-steps. -/
lemma bwd_of_opp_fwd {t r : ℕ} (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.fIdx r)) :
    ∃ q, t = c.bIdx q ∧ q < c.N ∧ c.ex q < c.B := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff _ _).1 hc
  rw [c.tMat_fIdx] at hm
  rw [c.tTr_fIdx] at htr
  exact c.bwd_of hm (Bool.eq_true_of_not_eq_false htr)

/-- The instructions of the class of a transposed use of W are transposed uses of batch sub-steps. -/
lemma bwd_of_cls_bwd {t q : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B)
    (hc : cls c.tMat c.tTr t = cls c.tMat c.tTr (c.bIdx q)) : ∃ q', t = c.bIdx q' ∧ q' < c.N ∧ c.ex q' < c.B := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_iff _ _).1 hc
  rw [c.tMat_bIdx hq hqB] at hm
  rw [c.tTr_bIdx hq hqB] at htr
  exact c.bwd_of hm htr

/-- The instructions of the class opposite to a transposed use of W are forward uses of W. -/
lemma fwd_of_opp_bwd {t q : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B)
    (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.bIdx q)) : ∃ r, t = c.fIdx r := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff _ _).1 hc
  rw [c.tMat_bIdx hq hqB] at hm
  rw [c.tTr_bIdx hq hqB] at htr
  exact c.fwd_of hm (by simpa using htr)

/-- **The first d + 1 columns of the limit row map are the Gaussian coordinates** (the columns of U and the readout
    weights have their own matrices and the constant input 1, so pivot 1). -/
lemma zE_col {a j : ℕ} (hj : j ≤ c.d) (ha : j < a) (ξ : Fin a → ℝ) :
    c.zE a ξ ⟨j, ha⟩ = ξ ⟨j, ha⟩ := by
  unfold zE
  have hjo : j < c.o := Nat.lt_succ_of_le hj
  have hfirst : ∀ t < j, cls c.tMat c.tTr t ≠ cls c.tMat c.tTr j := fun t ht hc => by
    have := congrArg Fin.val ((cls_eq_iff _ _).1 hc).1
    rw [c.tMat_val_of_lt (ht.trans hjo), c.tMat_val_of_lt hjo] at this
    omega
  rw [zG_first_use c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (fun s hs hm => hfirst s hs
      ((cls_eq_iff _ _).2 ⟨hm, by simp [tTr, show ¬ c.o ≤ s from by omega, show ¬ c.o ≤ j from by omega]⟩)) a
      (Nat.succ_le_of_lt ha),
    pivotStar_first c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (ψ := pwFun c.tPsiE) (K := c.K) ha hfirst]
  have hΓ : GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) j
      (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K j) j j = 1 := by
    unfold GenX.gramG inpM
    simp only [dite_eq_left le_rfl, c.tPhiE_of_lt hjo, mul_one]
    simp
  rw [hΓ, Real.sqrt_one, one_mul]

include hact hdact in
/-- The limit parameter L_st of the relu batch program (read from any later stage) is `cholL`. -/
lemma pg_star_cholL {a s t : ℕ} (hs : s < a) (ht : t ≤ s) :
    pg (c.thE a) 0 s t = c.cholL s t := by
  rw [pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ (Nat.succ_le_of_lt hs) 0 (Nat.lt_succ_self s)
    (Nat.lt_succ_of_le ht)]
  show pg (growP (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K s) _) 0 s t = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_of_le ht)]
  show cholRec (cls c.tMat c.tTr) (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) s
    (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K s)) s t = _
  rw [pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact]
  rfl

/-! ### The Ż coefficients between sub-steps of one step -/

variable (hl : ∀ b, GenX.Lip (c.dl b))
include hact hdact hl in
/-- **The forward Ż coefficients on same-step backward uses vanish.** The Ż coefficient of the forward use of W on
    relu(h1_r) on the backward use on δh2_q (q < r) is 0 when q is in the step of r (or η = 0): the input relu(h1_r)
    and the earlier forward directions do not read the Gaussian coordinate of the backward use. -/
lemma zdot_fwd_bwd {a r q : ℕ} (hr : r < c.nb) (hqr : q < r) (h : c.cut r ≤ q ∨ c.η = 0) (ha : c.fIdx r < a) :
    pg (c.thE a) 2 (c.fIdx r) (c.bIdx q) = 0 := by
  have ht : c.bIdx q < c.fIdx r := c.bIdx_lt_fIdx hqr
  have hj : c.bS (c.cut r) ≤ c.bIdx q ∨ c.η = 0 ∧ c.d ≤ c.bIdx q := by
    rcases h with h | h
    · exact Or.inl ((c.bS_le_bS h).trans ((c.bS_le_fIdx q).trans (c.fIdx_lt_bIdx q).le))
    · exact Or.inr ⟨h, (c.d_lt_bIdx q).le⟩
  rw [pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ (Nat.succ_le_of_lt ha) 2 (Nat.lt_succ_self _)
    (ht.trans (Nat.lt_succ_self _))]
  show pg (growP (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K (c.fIdx r)) _) 2
    (c.fIdx r) (c.bIdx q) = 0
  rw [pg_growP_new _ _ 2 (ht.trans (Nat.lt_succ_self _))]
  simp only [GenX.newRowStar, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
  split_ifs with hc
  swap
  · rfl
  have hφ := tPhiE_wf hl
  have hjk : c.bIdx q < c.fIdx r := ht
  have hcoord : ∀ {F : (Fin (c.fIdx r) → ℝ) → ℝ}, PB F →
      (∀ ξ x, F (Function.update ξ ⟨c.bIdx q, hjk⟩ x) = F ξ) →
      ∫ ξ, GenX.aRow c.tMat c.tTr (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K (c.fIdx r))
          (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.fIdx r)
            (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K (c.fIdx r)) ξ)
          (eg ξ) (c.bIdx q) * F ξ ∂stdPi (c.fIdx r) = 0 := fun hF hind => by
    simp_rw [GenX.aRow_star, eg_apply _ hjk]
    exact integral_coord_mul_eq_zero_pb ⟨c.bIdx q, hjk⟩ hF hind
  rw [hcoord (pb_inp_zG c.tMat c.tTr (fun _ => 1) hφ _ _) fun ξ x =>
    c.inp_fwd_update hact hdact hr _ le_rfl ⟨c.bIdx q, hjk⟩ hj ξ x, zero_sub, neg_eq_zero]
  refine Finset.sum_eq_zero fun u _ => ?_
  split_ifs with hu
  · obtain ⟨r', hrr, hr'⟩ := c.cls_fwd_lt hu u.isLt
    have hj' : c.bS (c.cut r') ≤ c.bIdx q ∨ c.η = 0 ∧ c.d ≤ c.bIdx q :=
      hj.imp (fun h => (c.bS_le_bS (c.cut_mono hrr.le)).trans h) id
    rw [hcoord (F := fun ξ => sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.fIdx r)
        (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K (c.fIdx r)) ξ) 1 u)
      (pb_sg c.tMat c.tTr (fun _ => 1) hφ _ 1 u) fun ξ x => by
        rw [hr']
        exact c.sg_fwd_update hact hdact r' (hrr.trans hr) _ (c.fIdx_lt_fIdx hrr) ⟨c.bIdx q, hjk⟩ hj' ξ x, mul_zero]
  · rfl

end Rows

end Cfg

end TensorEngine.BatchLimit
