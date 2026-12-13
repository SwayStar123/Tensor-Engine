/- Satisfiability witnesses for the freshness conditions of the relu batch program (`ReluFresh.lean`), and the pivot
   lemmas behind them.

   * Pivots from a fresh Gaussian direction (`pivot_of_dir`, `fwd_pivot_of_dir`, `bwd_pivot_of_dir`,
     `fwd_pivot_coord`, `bwd_pivot_coord`): a limit Cholesky pivot is nonzero when, along a direction of the limit row,
     the instruction's input is relu of a nonconstant affine function (forward use) or jumps (transposed use) on a set
     of positive measure, and the earlier directions of its class with nonzero coefficient do not move. The forward
     pivot moves along the transposed coordinate of a sub-step q of the previous step whose later sub-steps are
     orthogonal to the input (`h1F_shift`, `sg_fwd_update_orth`).
   * `witCfg`: B = 2 non-orthogonal inputs e₀, e₀ + e₁, T = 1, ℓ' ≡ 1, η = 1: FwdFresh, BwdFresh, and the premise of
     BwdFresh (`witCfg_fresh`, `witCfg_bwdFresh_nonvacuous`). At T = 1 freshness is not needed (`ReluOneStep.lean`).
     B = 2 orthogonal inputs at T = 2 is `ReluWitness2.lean`.
   * `cfg1 dl η T`: one input in ℝ¹, any T. Its program is the single-input T-step program (`GenX.tPhi`), so
     `GenX.relu_t_nonDegenerate` and `GenX.relu_t_last_pivot` give both conditions for every T (`cfg1_fresh`); `T = 2`
     with its non-vacuity premise is `cfg1_two_fresh`, `cfg1_two_bwdFresh_nonvacuous`. -/
import TensorEngine.Proofs.BatchLimit.ReluKinksOK
import TensorEngine.Proofs.Programs.General.X.MRecast
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs hiding pg
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

variable {c : Cfg}

/-- The limit row at stage a is the limit row at the stage of an earlier use, and `cholL` is the Cholesky entry at
    any later stage. -/
lemma cholRec_stage_eq (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b)) {u s t : ℕ} (hs : s < u) (ht : t ≤ s) :
    cholRec (cls c.tMat c.tTr) (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u)) s t = c.cholL s t := by
  rw [← pg_star_chol_pw c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) (eψ := c.tPsiE) (K := c.K) hs ht,
    c.pg_star_cholL hact hdact hs ht]

lemma eg_pg4 {k a : ℕ} {θ : GenX.ParG a} {b : ℕ} (hb : b < k) :
    eg (fun b : Fin k => pg θ 4 b b) b = pg θ 4 b b := by
  simp [eg, hb]

/-- The moments read by the input of an instruction below stage a are the limit moments. -/
lemma eg_pg4_mst {k a b : ℕ} (hb : b < k) (hka : k ≤ a) :
    eg (fun b : Fin k => pg (c.thE a) 4 b b) b = eg (c.mst a) b := by
  rw [eg_pg4 hb]
  simp only [eg, hb.trans_le hka, ↓reduceDIte]
  exact pg_star4_eq c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) (hb.trans_le hka)

section Inp

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav)
include hact hdact

/-- The input of the forward use of W on relu(h1_r), at any stage a ≥ fIdx r. -/
lemma inp_fwd_eq {r : ℕ} (hr : r < c.nb) {a : ℕ} (hra : c.fIdx r ≤ a) (ξ : Fin a → ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE a) a (c.fIdx r) (c.zE a ξ)
      = Ops.relu (c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) r) := by
  unfold inpM
  rw [dite_eq_left_of_eq_true (eq_true hra), pwFun_tPhiE hact hdact, c.tPhi_fIdx, hact, one_mul]
  congr 1
  refine c.h1F_congr_cut _ _ _ _ r hr (fun i hi => ?_) (fun b hb => ?_)
  · have hi' : i < c.fIdx r := hi.trans_le ((c.bS_le_bS (c.cut_le r)).trans (c.bS_le_fIdx r))
    rw [eg_castLE hra _ hi']
  · have hb' : b < c.fIdx r := hb.trans_le ((c.bS_le_bS (c.cut_le r)).trans (c.bS_le_fIdx r))
    exact eg_pg4_mst hb' hra

/-- The input of the transposed use of W on δh2_s (batch sub-step), at any stage a ≥ bIdx s. -/
lemma inp_bwd_eq {s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B) {a : ℕ} (hsa : c.bIdx s ≤ a) (ξ : Fin a → ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE a) a (c.bIdx s) (c.zE a ξ)
      = c.d2F (eg (c.zE a ξ)) (eg (c.mst a)) s := by
  have hnb : s < c.nb := by
    unfold nb
    omega
  unfold inpM
  rw [dite_eq_left_of_eq_true (eq_true hsa), pwFun_tPhiE hact hdact, c.tPhi_bIdx hs hex, one_mul]
  refine c.d2F_congr2 _ _ _ _ hnb (fun i hi => ?_) (fun b hb => ?_)
  · have hi' : i < c.bIdx s := lt_of_le_of_lt hi (c.fIdx_lt_bIdx s)
    rw [eg_castLE hsa _ hi']
  · have hb' : b < c.bIdx s := lt_of_le_of_lt hb (c.outIdx_lt_bIdx s)
    exact eg_pg4_mst hb' hsa

end Inp

/-! ### Pivots from a fresh direction -/

section Piv

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))

lemma cls_bwd_lt {t s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B)
    (hc : cls c.tMat c.tTr t = cls c.tMat c.tTr (c.bIdx s)) (ht : t < c.bIdx s) :
    ∃ r < s, r < c.N ∧ c.ex r < c.B ∧ t = c.bIdx r := by
  obtain ⟨r, rfl, hrN, hrB⟩ := c.bwd_of_cls_bwd hs hex hc
  refine ⟨r, ?_, hrN, hrB, rfl⟩
  by_contra h
  rcases (not_lt.1 h).lt_or_eq with h' | rfl
  · have := c.bIdx_lt_bIdx h'
    omega
  · exact lt_irrefl _ ht

include hl in
/-- **A nonzero pivot from a fresh direction.** Along w the input of use u moves through a function G of the
    position on the line whose level sets are null, and the earlier directions of its class (with nonzero
    coefficient) do not move, on a set of positive measure that does not depend on the line. -/
lemma pivot_of_dir {u : ℕ} (hu : u < c.K)
    (hprev : ∀ t < u, cls c.tMat c.tTr t = cls c.tMat c.tTr u →
      cholRec (cls c.tMat c.tTr) (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u)) t t ≠ 0)
    {w : Fin u → ℝ} (hw : w ≠ 0) {A0 : Set (Fin u → ℝ)} (hA : MeasurableSet A0)
    (hAinv : ∀ (ξ : Fin u → ℝ) (x : ℝ), ξ + x • w ∈ A0 ↔ ξ ∈ A0) (hApos : stdPi u A0 ≠ 0)
    (hγ : ∀ ξ ∈ A0, ∀ x : ℝ, ∀ t : Fin u, cls c.tMat c.tTr t = cls c.tMat c.tTr u →
      cholRec (cls c.tMat c.tTr) (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u)) u t *
        sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u) (ξ + x • w)) 1 t
      = cholRec (cls c.tMat c.tTr) (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u)) u t *
        sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u) ξ) 1 t)
    (hinp : ∀ ξ ∈ A0, ∃ G : ℝ → ℝ, (∀ x : ℝ, inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE u) u u
        (c.zE u (ξ + x • w)) = G x) ∧ ∀ B : ℝ, volume {x : ℝ | G x - B ≠ 0} ≠ 0) :
    cholRec (cls c.tMat c.tTr) (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u)) u u ≠ 0 := by
  have hφ := tPhiE_wf hl
  refine pivot_ne_pw c.tMat c.tTr (fun _ => 1) hφ (eψ := c.tPsiE) hu hprev ?_
  have hres : ∀ ξ ∈ A0, ∀ x : ℝ, resStar c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K
      u (ξ + x • w) = resStar c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K u ξ
      + (inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE u) u u (c.zE u (ξ + x • w))
        - inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE u) u u (c.zE u ξ)) := by
    intro ξ hξ x
    unfold resStar
    have hsum : (∑ t : Fin u, if cls c.tMat c.tTr t = cls c.tMat c.tTr u then
          cholRec (cls c.tMat c.tTr) (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u)) u t *
          sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u) (ξ + x • w)) 1 t else 0)
        = ∑ t : Fin u, if cls c.tMat c.tTr t = cls c.tMat c.tTr u then
          cholRec (cls c.tMat c.tTr) (gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u)) u t *
          sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) u (c.thE u) ξ) 1 t else 0 :=
      Finset.sum_congr rfl fun t _ => by
        split_ifs with hc
        · exact hγ ξ hξ x t hc
        · rfl
    rw [hsum]
    ring
  refine stdPi_pos_of_dir hw ((pb_resStar c.tMat c.tTr (fun _ => 1) hφ (eψ := c.tPsiE) c.K u).1
    (measurableSet_singleton 0).compl) hA hAinv hApos fun ξ hξ => ?_
  obtain ⟨G, hG, hnull⟩ := hinp ξ hξ
  have e : {x : ℝ | ξ + x • w ∈ {ξ | resStar c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K u ξ
      ≠ 0}} = {x : ℝ | G x - (inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE u) u u (c.zE u ξ)
        - resStar c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K u ξ) ≠ 0} := by
    ext x
    simp only [Set.mem_ofPred_eq]
    rw [hres ξ hξ x, hG x]
    constructor <;> intro h h' <;> apply h <;> linarith
  rw [e]
  exact hnull _

include hact hdact hl in
/-- The pivot of the forward use on relu(h1_s) (see `pivot_of_dir`). -/
lemma fwd_pivot_of_dir {s : ℕ} (hs : s < c.nb) (hprev : ∀ r < s, c.cholL (c.fIdx r) (c.fIdx r) ≠ 0)
    {w : Fin (c.fIdx s) → ℝ} (hw : w ≠ 0) {A0 : Set (Fin (c.fIdx s) → ℝ)} (hA : MeasurableSet A0)
    (hAinv : ∀ (ξ : Fin (c.fIdx s) → ℝ) (x : ℝ), ξ + x • w ∈ A0 ↔ ξ ∈ A0) (hApos : stdPi (c.fIdx s) A0 ≠ 0)
    (hγ : ∀ ξ ∈ A0, ∀ x : ℝ, ∀ r < s, c.cholL (c.fIdx s) (c.fIdx r) *
      sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.fIdx s) (c.thE (c.fIdx s)) (ξ + x • w)) 1 (c.fIdx r)
      = c.cholL (c.fIdx s) (c.fIdx r) *
      sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.fIdx s) (c.thE (c.fIdx s)) ξ) 1 (c.fIdx r))
    (hinp : ∀ ξ ∈ A0, ∃ k b : ℝ, k ≠ 0 ∧ ∀ x : ℝ,
      inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE (c.fIdx s)) (c.fIdx s) (c.fIdx s) (c.zE (c.fIdx s) (ξ + x • w))
        = Ops.relu (k * x + b)) :
    c.cholL (c.fIdx s) (c.fIdx s) ≠ 0 := by
  rw [c.cholL_eq_pw hact hdact]
  refine c.pivot_of_dir hl (c.fIdx_lt_K hs) (fun t ht hc => ?_) hw hA hAinv hApos (fun ξ hξ x t hc => ?_)
    fun ξ hξ => ?_
  · obtain ⟨r, hr, rfl⟩ := c.cls_fwd_lt hc ht
    rw [c.cholRec_stage_eq hact hdact hl ht le_rfl]
    exact hprev r hr
  · obtain ⟨r, hr, hrt⟩ := c.cls_fwd_lt hc t.isLt
    have h := hγ ξ hξ x r hr
    rw [c.cholL_eq_pw hact hdact] at h
    rw [show (t : ℕ) = c.fIdx r from hrt]
    exact h
  · obtain ⟨k, b, hk, hx⟩ := hinp ξ hξ
    exact ⟨fun x => Ops.relu (k * x + b), hx, fun B => vol_relu_ne hk⟩

include hact hdact hl in
/-- The pivot of the transposed use on δh2_s (see `pivot_of_dir`). -/
lemma bwd_pivot_of_dir {s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B)
    (hprev : ∀ r < s, c.ex r < c.B → c.cholL (c.bIdx r) (c.bIdx r) ≠ 0)
    {w : Fin (c.bIdx s) → ℝ} (hw : w ≠ 0) {A0 : Set (Fin (c.bIdx s) → ℝ)} (hA : MeasurableSet A0)
    (hAinv : ∀ (ξ : Fin (c.bIdx s) → ℝ) (x : ℝ), ξ + x • w ∈ A0 ↔ ξ ∈ A0) (hApos : stdPi (c.bIdx s) A0 ≠ 0)
    (hγ : ∀ ξ ∈ A0, ∀ x : ℝ, ∀ r < s, c.ex r < c.B → c.cholL (c.bIdx s) (c.bIdx r) *
      sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.bIdx s) (c.thE (c.bIdx s)) (ξ + x • w)) 1 (c.bIdx r)
      = c.cholL (c.bIdx s) (c.bIdx r) *
      sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.bIdx s) (c.thE (c.bIdx s)) ξ) 1 (c.bIdx r))
    (hinp : ∀ ξ ∈ A0, ∃ κ k b : ℝ, κ ≠ 0 ∧ k ≠ 0 ∧ ∀ x : ℝ,
      inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE (c.bIdx s)) (c.bIdx s) (c.bIdx s) (c.zE (c.bIdx s) (ξ + x • w))
        = κ * heav (k * x + b)) :
    c.cholL (c.bIdx s) (c.bIdx s) ≠ 0 := by
  have hnb : s < c.nb := by
    unfold nb
    omega
  rw [c.cholL_eq_pw hact hdact]
  refine c.pivot_of_dir hl (c.bIdx_lt_K hnb) (fun t ht hc => ?_) hw hA hAinv hApos (fun ξ hξ x t hc => ?_)
    fun ξ hξ => ?_
  · obtain ⟨r, hr, hrN, hrB, rfl⟩ := c.cls_bwd_lt hs hex hc ht
    rw [c.cholRec_stage_eq hact hdact hl ht le_rfl]
    exact hprev r hr hrB
  · obtain ⟨r, hr, hrN, hrB, hrt⟩ := c.cls_bwd_lt hs hex hc t.isLt
    have h := hγ ξ hξ x r hr hrB
    rw [c.cholL_eq_pw hact hdact] at h
    rw [show (t : ℕ) = c.bIdx r from hrt]
    exact h
  · obtain ⟨κ, k, b, hκ, hk, hx⟩ := hinp ξ hξ
    exact ⟨fun x => κ * heav (k * x + b), hx, fun B => vol_heav_ne hκ hk⟩

end Piv

/-! ### The row functions along a moved coordinate -/

section Shift

lemma lt_bIdx_of_lt_bS {r q : ℕ} (hr : r ≤ q) {i : ℕ} (hi : i < c.bS (c.cut r)) : i < c.bIdx q :=
  hi.trans_le (((c.bS_le_bS (c.cut_le r)).trans (c.bS_le_bS hr)).trans ((c.bS_le_fIdx q).trans (c.fIdx_lt_bIdx q).le))

/-- **h1_s along the coordinate of a transposed use before its step**: only the term of that sub-step moves, as the
    batch sub-steps after it (before the step of s) are orthogonal to the input of s. -/
lemma h1F_shift {s q : ℕ} (hqs : q < c.cut s) (hz : ∀ r, q < r → r < c.cut s → c.gram (c.ex r) (c.ex s) = 0)
    (hs : s < c.nb) (u u' m : ℕ → ℝ) (hu : ∀ i < c.bIdx q, u' i = u i) (δ : ℝ) (hδ : u' (c.bIdx q) = u (c.bIdx q) + δ) :
    c.h1F u' m s = c.h1F u m s - c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * (δ * c.dact (c.h1F u m q)))) := by
  have hqnb : ∀ r ≤ q, r < c.nb := fun r hr => lt_of_le_of_lt hr (hqs.trans_le ((c.cut_le s).trans hs.le))
  have hh : ∀ r ≤ q, c.h1F u' m r = c.h1F u m r := fun r hr =>
    c.h1F_congr_cut _ _ _ _ r (hqnb r hr) (fun i hi => hu i (c.lt_bIdx_of_lt_bS hr hi)) fun b _ => rfl
  have hIco : ∀ F : ℕ → ℝ, ∑ r ∈ Finset.Ico (q + 1) (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) * F r) = 0 :=
    fun F => Finset.sum_eq_zero fun r hr => by
      obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hr
      rw [hz r h1 h2, zero_mul, mul_zero]
  rw [h1F_range, h1F_range c (u := u), ← Finset.sum_range_add_sum_Ico _ (Nat.succ_le_of_lt hqs),
    ← Finset.sum_range_add_sum_Ico _ (Nat.succ_le_of_lt hqs), hIco, hIco, add_zero, add_zero,
    Finset.sum_range_succ, Finset.sum_range_succ, hδ]
  have hcols : (∑ j : Fin c.d, c.X (c.ex s) j * u' j) = ∑ j : Fin c.d, c.X (c.ex s) j * u j :=
    Finset.sum_congr rfl fun j _ => by rw [hu j ((c.d_lt_bIdx q).trans' j.isLt)]
  have hr : ∀ r ∈ Finset.range q, c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
      ((u' (c.bIdx r) - c.η * ∑ p ∈ Finset.range (c.cut r), c.wt (c.ex p) *
        (m (c.qIdx p r) * c.act (c.h1F u' m p))) * c.dact (c.h1F u' m r)))
      = c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) * ((u (c.bIdx r) - c.η * ∑ p ∈ Finset.range (c.cut r),
        c.wt (c.ex p) * (m (c.qIdx p r) * c.act (c.h1F u m p))) * c.dact (c.h1F u m r))) := by
    intro r hrq
    have hrq' : r < q := Finset.mem_range.1 hrq
    rw [hu _ (c.bIdx_lt_bIdx hrq'), hh r hrq'.le]
    congr 5
    refine Finset.sum_congr rfl fun p hp => ?_
    rw [hh p ((c.lt_of_cut (Finset.mem_range.1 hp)).le.trans hrq'.le)]
  have hinner : (∑ p ∈ Finset.range (c.cut q), c.wt (c.ex p) * (m (c.qIdx p q) * c.act (c.h1F u' m p)))
      = ∑ p ∈ Finset.range (c.cut q), c.wt (c.ex p) * (m (c.qIdx p q) * c.act (c.h1F u m p)) :=
    Finset.sum_congr rfl fun p hp => by rw [hh p ((c.lt_of_cut (Finset.mem_range.1 hp)).le)]
  rw [hcols, Finset.sum_congr rfl hr, hinner, hh q le_rfl]
  ring

/-- h1_s reads the G-vars below the coordinate of a transposed use q only, when the batch sub-steps from q up to the
    step of s are orthogonal to the input of s. -/
lemma h1F_congr_orth {s q : ℕ} (hs : s < c.nb) (hz : ∀ r, q ≤ r → r < c.cut s → c.gram (c.ex r) (c.ex s) = 0)
    (u u' m : ℕ → ℝ) (hu : ∀ i < c.bIdx q, u' i = u i) : c.h1F u' m s = c.h1F u m s := by
  by_cases hqs : q < c.cut s
  · rw [c.h1F_shift hqs (fun r hr => hz r hr.le) hs u u' m hu (u' (c.bIdx q) - u (c.bIdx q)) (by ring),
      hz q le_rfl hqs]
    simp
  · refine c.h1F_congr_cut _ _ _ _ s hs (fun i hi => hu i ?_) fun b _ => rfl
    exact hi.trans_le ((c.bS_le_bS (not_lt.1 hqs)).trans ((c.bS_le_fIdx q).trans (c.fIdx_lt_bIdx q).le))

/-- A sub-step before the step of s is at least one step earlier. -/
lemma cut_add_le {r s : ℕ} (h : r < c.cut s) : c.cut r + c.P ≤ c.cut s := by
  have h' : r < c.P * (s / c.P) := h
  have h2 := Nat.mul_le_mul_left c.P (Nat.succ_le_of_lt (Nat.div_lt_of_lt_mul h'))
  rw [Nat.mul_succ] at h2
  exact h2

/-- v_s reads the readout column and the forward coordinates of the batch sub-steps before its step only. -/
lemma vF_congr_batch (u u' m : ℕ → ℝ) (s : ℕ) (hd : u c.d = u' c.d)
    (hu : ∀ p < c.cut s, c.ex p < c.B → u (c.fIdx p) = u' (c.fIdx p)) : c.vF u m s = c.vF u' m s := by
  rw [vF_range, vF_range, hd]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  have hrs : r < c.cut s := Finset.mem_range.1 hr
  by_cases hrB : c.ex r < c.B
  · rw [(c.h2F_congr_batch u u' m hd r hrB fun p hp hpB => hu p (lt_of_le_of_lt hp hrs) hpB).1]
  · rw [c.wt_of_ge (not_lt.1 hrB), zero_mul, zero_mul]

/-- δh2_s when its own forward coordinate moves by δ. -/
lemma d2F_self_shift (u u' m : ℕ → ℝ) (s : ℕ) (hd : u c.d = u' c.d)
    (hu : ∀ p < c.cut s, c.ex p < c.B → u (c.fIdx p) = u' (c.fIdx p)) (δ : ℝ) (hδ : u' (c.fIdx s) = u (c.fIdx s) + δ) :
    c.d2F u' m s = c.dl (c.ex s) (m (c.outIdx s)) * c.vF u m s * c.dact (c.h2F u m s + δ) := by
  have h := c.h2F_sub_congr u u' m s hd hu
  unfold d2F
  rw [← c.vF_congr_batch u u' m s hd hu]
  congr 2
  rw [hδ] at h
  linarith

end Shift

/-! ### Measurability and coordinate lines -/

section Meas

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b)) (a : ℕ)

include hact hdact hl

lemma measurable_vF (s : ℕ) : Measurable fun ξ : Fin a → ℝ => c.vF (eg (c.zE a ξ)) (eg (c.mst a)) s := by
  have h := measurable_eval_limPt (mat := c.tMat) (tr := c.tTr) (σ := fun _ => 1) (tPhiE_wf hl) (eψ := c.tPsiE)
    (K := c.K) (c.vE a s) (wf_vE a hl s)
  have e : ∀ ξ : Fin a → ℝ, (c.vE a s).eval (c.lpt a ξ) = c.vF (eg (c.zE a ξ)) (eg (c.mst a)) s := fun ξ => by
    unfold lpt
    rw [limPt_eq, eval_vE hact hdact]
  simpa only [← e] using h

end Meas

lemma add_smul_single {a : ℕ} (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) :
    ξ + x • (Pi.single j 1 : Fin a → ℝ) = Function.update ξ j (ξ j + x) := by
  funext i
  by_cases hi : i = j
  · subst hi
    simp
  · simp [hi]

lemma single_ne_zero {a : ℕ} (j : Fin a) : (Pi.single j 1 : Fin a → ℝ) ≠ 0 := fun h => by
  have := congrFun h j
  simp at this

/-- h1 of a sub-step q does not move with the Gaussian coordinate of its own transposed use. -/
lemma h1F_q_update {q a : ℕ} (hq : q < c.nb) (ha : c.bIdx q < a) (ξ : Fin a → ℝ) (y : ℝ) :
    c.h1F (eg (c.zE a (Function.update ξ ⟨c.bIdx q, ha⟩ y))) (eg (c.mst a)) q
      = c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) q :=
  c.h1F_congr_cut _ _ _ _ q hq (fun i hi => c.eg_zG_update_lt _ ξ ⟨c.bIdx q, ha⟩ y
    (show i < c.bIdx q from c.lt_bIdx_of_lt_bS le_rfl hi)) fun _ _ => rfl

section Orth

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav)
include hact hdact

/-- **h1_s along the Gaussian coordinate of a transposed use q before its step**: on {h1_q > 0} it is affine, with
    slope minus the product of η, the example weight, the Gram entry and the pivot. -/
lemma h1_coord_shift {s q a : ℕ} (hs : s < c.nb) (hqs : q < c.cut s)
    (hz : ∀ r, q < r → r < c.cut s → c.gram (c.ex r) (c.ex s) = 0) (ha : c.bIdx q < a) (ξ : Fin a → ℝ)
    (hξ : 0 < c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) q) (x : ℝ) :
    c.h1F (eg (c.zE a (Function.update ξ ⟨c.bIdx q, ha⟩ (ξ ⟨c.bIdx q, ha⟩ + x)))) (eg (c.mst a)) s
      = c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) s
        + -(c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q)))) * x := by
  set j : Fin a := ⟨c.bIdx q, ha⟩ with hj
  have hz' : ∀ i < c.bIdx q, eg (c.zE a (Function.update ξ j (ξ j + x))) i = eg (c.zE a ξ) i := fun i hi =>
    c.eg_zG_update_lt _ ξ j _ (show i < (j : ℕ) from hi)
  have hL : pg (c.thE a) 0 (c.bIdx q) (c.bIdx q) = c.cholL (c.bIdx q) (c.bIdx q) :=
    c.pg_star_cholL hact hdact ha le_rfl
  have hself : c.zE a (Function.update ξ j (ξ j + x)) j = c.zE a ξ j
      + pg (c.thE a) 0 (j : ℕ) (j : ℕ) * (ξ j + x - ξ j) :=
    zG_update_self c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.thE a) ξ j (ξ j + x)
  have hsh := c.h1F_shift hqs hz hs (eg (c.zE a ξ)) (eg (c.zE a (Function.update ξ j (ξ j + x))))
    (eg (c.mst a)) hz' (c.cholL (c.bIdx q) (c.bIdx q) * x) (by
      rw [eg_apply _ ha, eg_apply _ ha]
      show c.zE a (Function.update ξ j (ξ j + x)) j = c.zE a ξ j + _
      have hL' : pg (c.thE a) 0 (j : ℕ) (j : ℕ) = c.cholL (c.bIdx q) (c.bIdx q) := hL
      rw [hself, hL']
      ring)
  rw [hsh, hdact]
  have hh : heav (c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) q) = 1 := by simp [heav, hξ]
  rw [hh]
  ring

/-- The input of a forward use of W on relu(h1_r) does not move with the coordinate of a transposed use q < r when the
    batch sub-steps from q up to the step of r are orthogonal to the input of r. -/
lemma inp_fwd_update_orth {q r : ℕ} (hr : r < c.nb) (hqr : q < r)
    (hz : ∀ q', q ≤ q' → q' < c.cut r → c.gram (c.ex q') (c.ex r) = 0) {a : ℕ} (θ : GenX.ParG a) (hra : c.fIdx r ≤ a)
    (j : Fin a) (hj : (j : ℕ) = c.bIdx q) (ξ : Fin a → ℝ) (x : ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.fIdx r)
        (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ (Function.update ξ j x))
      = inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.fIdx r)
        (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ ξ) := by
  unfold inpM
  have key : ∀ m u : Fin (c.fIdx r) → ℝ, pwFun c.tPhiE (c.fIdx r) m u = Ops.relu (c.h1F (eg u) (eg m) r) :=
    fun m u => by rw [pwFun_tPhiE hact hdact, c.tPhi_fIdx, hact]
  rw [dite_eq_left hra, dite_eq_left hra, key, key]
  refine congrArg (fun y => 1 * Ops.relu y) (c.h1F_congr_orth hr hz _ _ _ fun i hi => ?_)
  have hi' : i < c.fIdx r := hi.trans (c.bIdx_lt_fIdx hqr)
  rw [eg_castLE hra _ hi', eg_castLE hra _ hi']
  exact c.eg_zG_update_lt θ ξ j x (lt_of_lt_of_eq hi hj.symm)

/-- **The forward directions along the coordinate of a transposed use.** The direction of the forward use of W on
    relu(h1_r) is unchanged when the coordinate of the transposed use q is moved, if every later forward use r' ≤ r
    (after q) has the batch sub-steps from q up to its step orthogonal to its input. -/
lemma sg_fwd_update_orth {q : ℕ} : ∀ r, r < c.nb →
    (∀ r', q < r' → r' ≤ r → ∀ q', q ≤ q' → q' < c.cut r' → c.gram (c.ex q') (c.ex r') = 0) →
    ∀ {a : ℕ} (θ : GenX.ParG a), c.fIdx r < a → ∀ j : Fin a, (j : ℕ) = c.bIdx q → ∀ (ξ : Fin a → ℝ) (x : ℝ),
      sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ (Function.update ξ j x)) 1 (c.fIdx r)
        = sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ ξ) 1 (c.fIdx r) := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
  intro hr hH a θ hra j hj ξ x
  by_cases hrq : r ≤ q
  · refine c.sg_fwd_update hact hdact r hr θ hra j (Or.inl ?_) ξ x
    rw [hj]
    exact (c.bS_le_bS ((c.cut_le r).trans hrq)).trans ((c.bS_le_fIdx q).trans (c.fIdx_lt_bIdx q).le)
  · have hqr : q < r := not_le.1 hrq
    rw [sg_dir_rec _ _ _ _ hra θ, sg_dir_rec _ _ _ _ hra θ,
      c.inp_fwd_update_orth hact hdact hr hqr (fun q' h1 h2 => hH r hqr le_rfl q' h1 h2) θ hra.le j hj ξ x]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs with htc
    · obtain ⟨r', hrr, hr'⟩ := c.cls_fwd_lt htc t.isLt
      rw [hr']
      congr 1
      exact ih r' hrr (hrr.trans hr) (fun r'' h1 h2 => hH r'' h1 (h2.trans hrr.le)) θ
        ((c.fIdx_lt_fIdx hrr).trans hra) j hj ξ x
    · rfl

end Orth

section Coord

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
include hact hdact hl

/-- **The forward pivot from a transposed use of the previous step.** Along the Gaussian coordinate of the transposed
    use on δh2_q (q a batch sub-step of the step before the step of s, the later ones orthogonal to the input of s) the
    input relu(h1_s) is relu of a nonconstant affine function on {h1_q > 0}. The earlier forward uses of earlier
    steps and the forward uses of the step of s that are orthogonal to the sub-steps from q on do not read it; the
    other forward uses of the step of s have a zero coefficient. -/
lemma fwd_pivot_coord {s q : ℕ} (hs : s < c.nb) (hqs : q < c.cut s) (hq0 : c.cut s - c.P ≤ q) (hqB : c.ex q < c.B)
    (hη : c.η ≠ 0) (hg : c.gram (c.ex q) (c.ex s) ≠ 0)
    (hgl : ∀ r, q < r → r < c.cut s → c.gram (c.ex r) (c.ex s) = 0) (hPb : c.cholL (c.bIdx q) (c.bIdx q) ≠ 0)
    (hprev : ∀ r < s, c.cholL (c.fIdx r) (c.fIdx r) ≠ 0)
    (hsame : ∀ r, c.cut s ≤ r → r < s → c.cholL (c.fIdx s) (c.fIdx r) = 0 ∨
      ∀ r', q < r' → r' ≤ r → ∀ q', q ≤ q' → q' < c.cut r' → c.gram (c.ex q') (c.ex r') = 0)
    (hApos : stdPi (c.fIdx s) {ξ | 0 < c.h1F (eg (c.zE (c.fIdx s) ξ)) (eg (c.mst (c.fIdx s))) q} ≠ 0) :
    c.cholL (c.fIdx s) (c.fIdx s) ≠ 0 := by
  have hqs' : q < s := c.lt_of_cut hqs
  have hjlt : c.bIdx q < c.fIdx s := c.bIdx_lt_fIdx hqs'
  set j : Fin (c.fIdx s) := ⟨c.bIdx q, hjlt⟩ with hj
  refine c.fwd_pivot_of_dir hact hdact hl hs hprev (single_ne_zero j)
    (A0 := {ξ | 0 < c.h1F (eg (c.zE (c.fIdx s) ξ)) (eg (c.mst (c.fIdx s))) q})
    (measurableSet_lt measurable_const (c.measurable_h1_lpt hact hdact hl _ q)) (fun ξ x => ?_) hApos
    (fun ξ _ x r hr => ?_) fun ξ hξ => ?_
  · simp only [Set.mem_ofPred_eq, add_smul_single]
    rw [c.h1F_q_update (hqs'.trans hs) hjlt]
  · rw [add_smul_single]
    by_cases hrc : c.cut s ≤ r
    · rcases hsame r hrc hr with h | hH
      · rw [h, zero_mul, zero_mul]
      · congr 1
        exact c.sg_fwd_update_orth hact hdact r (hr.trans hs) hH _ (c.fIdx_lt_fIdx hr) j rfl ξ _
    · congr 1
      refine c.sg_fwd_update_orth hact hdact r (hr.trans hs) (fun r' h1 h2 q' h3 h4 => ?_) _
        (c.fIdx_lt_fIdx hr) j rfl ξ _
      have := c.cut_add_le (show r' < c.cut s by omega)
      exfalso
      omega
  · have hwt : c.wt (c.ex q) = 1 / (c.B : ℝ) := c.wt_of_lt hqB
    have hB : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.hB.ne'
    refine ⟨-(c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q)))),
      c.h1F (eg (c.zE (c.fIdx s) ξ)) (eg (c.mst (c.fIdx s))) s, ?_, fun x => ?_⟩
    · rw [hwt]
      simp [hη, hg, hPb, hB]
    · rw [add_smul_single, c.inp_fwd_eq hact hdact hs le_rfl]
      congr 1
      rw [c.h1_coord_shift hact hdact hs hqs hgl hjlt ξ hξ x]
      ring

/-- **h1_s > 0 has positive probability** when h1_q > 0 does: the coordinate of the transposed use q before the step of
    s moves it (nonzero η, Gram entry and pivot). -/
lemma pos_h1_of_coord {s q a : ℕ} (hs : s < c.nb) (hqs : q < c.cut s) (hqB : c.ex q < c.B) (hη : c.η ≠ 0)
    (hg : c.gram (c.ex q) (c.ex s) ≠ 0) (hgl : ∀ r, q < r → r < c.cut s → c.gram (c.ex r) (c.ex s) = 0)
    (hPb : c.cholL (c.bIdx q) (c.bIdx q) ≠ 0) (ha : c.bIdx q < a)
    (hApos : stdPi a {ξ | 0 < c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) q} ≠ 0) :
    stdPi a {ξ | 0 < c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) s} ≠ 0 := by
  set j : Fin a := ⟨c.bIdx q, ha⟩ with hj
  have hwt : c.wt (c.ex q) = 1 / (c.B : ℝ) := c.wt_of_lt hqB
  have hB : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.hB.ne'
  have hk : -(c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q)))) ≠ 0 := by
    rw [hwt]
    simp [hη, hg, hPb, hB]
  refine stdPi_pos_of_sections j (A := {ξ | 0 < c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) q})
    (measurableSet_lt measurable_const (c.measurable_h1_lpt hact hdact hl a s))
    (measurableSet_lt measurable_const (c.measurable_h1_lpt hact hdact hl a q)) (fun ξ y => ?_) hApos fun ξ hξ => ?_
  · simp only [Set.mem_ofPred_eq]
    rw [c.h1F_q_update ((c.lt_of_cut hqs).trans hs) ha]
  · have hsec : ∀ x : ℝ, c.h1F (eg (c.zE a (Function.update ξ j x))) (eg (c.mst a)) s
        = -(c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q)))) * x
          + (c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) s
            + (c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q)))) * ξ j) := fun x => by
      have h := c.h1_coord_shift hact hdact hs hqs hgl ha ξ hξ (x - ξ j)
      rw [show ξ j + (x - ξ j) = x by ring] at h
      rw [h]
      ring
    have e : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) s}}
        = {x : ℝ | 0 < -(c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q)))) * x
          + (c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) s
            + (c.η * (c.wt (c.ex q) * (c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q)))) * ξ j)} := by
      ext x
      simp only [Set.mem_ofPred_eq]
      rw [hsec x]
    rw [e]
    exact volume_affine_pos_ne hk

include hact hdact hl in
/-- **The transposed pivot from the forward coordinate of its own sub-step.** Along the Gaussian coordinate of the
    forward use on relu(h1_s) the input δh2_s = ℓ' v relu'(h2_s) jumps (h2_s is affine in it with slope the forward
    pivot) on {v_s ≠ 0}; the earlier transposed uses come before the coordinate. -/
lemma bwd_pivot_coord {s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B) (hdl : ∀ b f, c.dl b f ≠ 0)
    (hPf : c.cholL (c.fIdx s) (c.fIdx s) ≠ 0) (hprev : ∀ r < s, c.ex r < c.B → c.cholL (c.bIdx r) (c.bIdx r) ≠ 0)
    (hApos : stdPi (c.bIdx s) {ξ | c.vF (eg (c.zE (c.bIdx s) ξ)) (eg (c.mst (c.bIdx s))) s ≠ 0} ≠ 0) :
    c.cholL (c.bIdx s) (c.bIdx s) ≠ 0 := by
  have hnb : s < c.nb := by
    unfold nb
    omega
  have hjlt : c.fIdx s < c.bIdx s := c.fIdx_lt_bIdx s
  set j : Fin (c.bIdx s) := ⟨c.fIdx s, hjlt⟩ with hj
  have hz : ∀ (ξ : Fin (c.bIdx s) → ℝ) (y : ℝ), ∀ i < c.fIdx s,
      eg (c.zE (c.bIdx s) (Function.update ξ j y)) i = eg (c.zE (c.bIdx s) ξ) i := fun ξ y i hi =>
    c.eg_zG_update_lt _ ξ j y (show i < (j : ℕ) from hi)
  have hv : ∀ (ξ : Fin (c.bIdx s) → ℝ) (y : ℝ), c.vF (eg (c.zE (c.bIdx s) (Function.update ξ j y)))
      (eg (c.mst (c.bIdx s))) s = c.vF (eg (c.zE (c.bIdx s) ξ)) (eg (c.mst (c.bIdx s))) s := fun ξ y =>
    (c.vF_congr_batch _ _ _ s (hz ξ y c.d (c.d_lt_fIdx s)).symm fun p hp _ =>
      (hz ξ y _ (c.fIdx_lt_fIdx (c.lt_of_cut hp))).symm).symm
  refine c.bwd_pivot_of_dir hact hdact hl hs hex hprev (single_ne_zero j)
    (A0 := {ξ | c.vF (eg (c.zE (c.bIdx s) ξ)) (eg (c.mst (c.bIdx s))) s ≠ 0})
    ((c.measurable_vF hact hdact hl _ s) (measurableSet_singleton 0).compl) (fun ξ x => ?_) hApos
    (fun ξ _ x r hr hrB => ?_) fun ξ hξ => ?_
  · simp only [Set.mem_ofPred_eq, add_smul_single, hv]
  · rw [add_smul_single]
    congr 1
    rw [sg_of_lt _ _ ⟨c.bIdx r, (c.bIdx_lt_fIdx hr).trans hjlt⟩, sg_of_lt _ _ ⟨c.bIdx r, (c.bIdx_lt_fIdx hr).trans hjlt⟩]
    exact stG_update_lt c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) _ ξ j _
      ⟨c.bIdx r, (c.bIdx_lt_fIdx hr).trans hjlt⟩ (show c.bIdx r < c.fIdx s from c.bIdx_lt_fIdx hr) 1
  · have hL : pg (c.thE (c.bIdx s)) 0 (c.fIdx s) (c.fIdx s) = c.cholL (c.fIdx s) (c.fIdx s) :=
      c.pg_star_cholL hact hdact hjlt le_rfl
    have hξ' : c.vF (eg (c.zE (c.bIdx s) ξ)) (eg (c.mst (c.bIdx s))) s ≠ 0 := hξ
    refine ⟨c.dl (c.ex s) (eg (c.mst (c.bIdx s)) (c.outIdx s)) * c.vF (eg (c.zE (c.bIdx s) ξ)) (eg (c.mst (c.bIdx s))) s,
      c.cholL (c.fIdx s) (c.fIdx s), c.h2F (eg (c.zE (c.bIdx s) ξ)) (eg (c.mst (c.bIdx s))) s,
      mul_ne_zero (hdl _ _) hξ', hPf, fun x => ?_⟩
    rw [add_smul_single, c.inp_bwd_eq hact hdact hs hex le_rfl]
    have hself : c.zE (c.bIdx s) (Function.update ξ j (ξ j + x)) j = c.zE (c.bIdx s) ξ j
        + pg (c.thE (c.bIdx s)) 0 (j : ℕ) (j : ℕ) * (ξ j + x - ξ j) :=
      zG_update_self c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (c.thE (c.bIdx s)) ξ j (ξ j + x)
    have hL' : pg (c.thE (c.bIdx s)) 0 (j : ℕ) (j : ℕ) = c.cholL (c.fIdx s) (c.fIdx s) := hL
    rw [c.d2F_self_shift _ (eg (c.zE (c.bIdx s) (Function.update ξ j (ξ j + x)))) _ s
      (hz ξ _ c.d (c.d_lt_fIdx s)).symm (fun p hp _ => (hz ξ _ _ (c.fIdx_lt_fIdx (c.lt_of_cut hp))).symm)
      (c.cholL (c.fIdx s) (c.fIdx s) * x) (by
        rw [eg_apply _ (c.fIdx_lt_bIdx s |>.trans_le le_rfl), eg_apply _ (c.fIdx_lt_bIdx s |>.trans_le le_rfl)]
        show c.zE (c.bIdx s) (Function.update ξ j (ξ j + x)) j = c.zE (c.bIdx s) ξ j + _
        rw [hself, hL']
        ring), hdact]
    congr 2
    ring_nf

end Coord

/-- The first d + 1 columns of the stage-a limit row are the Gaussian coordinates. -/
lemma eg_zE_col {a j : ℕ} (hj : j ≤ c.d) (ha : j < a) (ξ : Fin a → ℝ) : eg (c.zE a ξ) j = ξ ⟨j, ha⟩ := by
  rw [eg_apply _ ha]
  exact c.zE_col hj ha ξ

/-- v_s is the readout column before the first update. -/
lemma vF_col {s a : ℕ} (hs : c.cut s = 0) (ha : c.d < a) (ξ : Fin a → ℝ) :
    c.vF (eg (c.zE a ξ)) (eg (c.mst a)) s = ξ ⟨c.d, ha⟩ := by
  rw [c.vF_range, hs]
  simp only [Finset.range_zero, Finset.sum_empty, mul_zero, sub_zero]
  exact c.eg_zE_col le_rfl ha ξ

/-- v_s is nonzero with positive probability before the first update. -/
lemma pos_vF_cut0 (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b)) {s a : ℕ}
    (hs : c.cut s = 0) (ha : c.d < a) : stdPi a {ξ | c.vF (eg (c.zE a ξ)) (eg (c.mst a)) s ≠ 0} ≠ 0 := by
  set j : Fin a := ⟨c.d, ha⟩ with hj
  refine stdPi_pos_of_sections j (A := Set.univ)
    ((c.measurable_vF hact hdact hl a s) (measurableSet_singleton 0).compl) MeasurableSet.univ
    (fun _ _ => by simp) (by simp) fun ξ _ => ?_
  have e : {x : ℝ | Function.update ξ j x ∈ {ξ | c.vF (eg (c.zE a ξ)) (eg (c.mst a)) s ≠ 0}}
      = {x : ℝ | x ≠ 0} := by
    ext x
    simp only [Set.mem_ofPred_eq]
    rw [c.vF_col hs ha, show (⟨c.d, ha⟩ : Fin a) = j from rfl, Function.update_self]
  rw [e]
  have hsub : {x : ℝ | 0 < 1 * x + 0} ⊆ {x : ℝ | x ≠ 0} := fun x hx => by
    simp only [Set.mem_ofPred_eq] at hx ⊢
    linarith
  exact fun h0 => volume_affine_pos_ne one_ne_zero (measure_mono_null hsub h0)

end Cfg

end TensorEngine.BatchLimit

namespace TensorEngine.BatchLimit

open TensorEngine.Programs hiding pg
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

/-- **The witness configuration.** Two training inputs e₀ and e₀ + e₁ (not orthogonal, Gram matrix [[1,1],[1,2]]),
    no evaluation input, one step, relu, ℓ' ≡ 1, η = 1. -/
def witCfg : Cfg where
  d := 2
  B := 2
  E := 0
  T := 1
  hB := by norm_num
  X := fun b j => if j = 0 then 1 else if b = 1 ∧ j = 1 then 1 else 0
  act := Ops.relu
  dact := heav
  dl := fun _ _ => 1
  η := 1

lemma wit_act : witCfg.act = Ops.relu := rfl

lemma wit_dact : witCfg.dact = heav := rfl

lemma wit_lip (b : ℕ) : Lip (witCfg.dl b) := ⟨0, le_rfl, fun x y => by simp [witCfg]⟩

lemma wit_dl (b : ℕ) (f : ℝ) : witCfg.dl b f ≠ 0 := one_ne_zero

lemma wit_eta : witCfg.η ≠ 0 := one_ne_zero

/-! ### Indices and the first steps of the witness -/

section Idx

lemma wit_cut0 : witCfg.cut 0 = 0 := rfl
lemma wit_cut1 : witCfg.cut 1 = 0 := rfl
lemma wit_cut2 : witCfg.cut 2 = 1 + 1 := rfl
lemma wit_cut3 : witCfg.cut 3 = 1 + 1 := rfl

lemma wit_ex0 : witCfg.ex 0 = 0 := rfl
lemma wit_ex1 : witCfg.ex 1 = 1 := rfl
lemma wit_ex2 : witCfg.ex 2 = 0 := rfl
lemma wit_ex3 : witCfg.ex 3 = 1 := rfl

lemma wit_gram01 : witCfg.gram 0 1 = 1 := by
  show (∑ j : Fin 2, witCfg.X 0 j * witCfg.X 1 j) = 1
  norm_num [Fin.sum_univ_two, witCfg]
lemma wit_gram10 : witCfg.gram 1 0 = 1 := by
  show (∑ j : Fin 2, witCfg.X 1 j * witCfg.X 0 j) = 1
  norm_num [Fin.sum_univ_two, witCfg]
lemma wit_gram00 : witCfg.gram 0 0 = 1 := by
  show (∑ j : Fin 2, witCfg.X 0 j * witCfg.X 0 j) = 1
  norm_num [Fin.sum_univ_two, witCfg]
lemma wit_gram11 : witCfg.gram 1 1 = 2 := by
  show (∑ j : Fin 2, witCfg.X 1 j * witCfg.X 1 j) = 2
  norm_num [Fin.sum_univ_two, witCfg]

lemma wit_ex_lt (s : ℕ) : witCfg.ex s < witCfg.B := Nat.mod_lt _ (by norm_num [Cfg.P, witCfg])

end Idx

section Step0

variable {a : ℕ} (ha : 2 < a) (ξ : Fin a → ℝ) (m : ℕ → ℝ)

include ha

lemma wit_h1_0 : witCfg.h1F (eg (witCfg.zE a ξ)) m 0 = ξ ⟨0, by omega⟩ := by
  rw [witCfg.h1F_first (by decide), wit_ex0]
  show (∑ j : Fin 2, witCfg.X 0 j * eg (witCfg.zE a ξ) j) = _
  rw [Fin.sum_univ_two]
  simp only [Fin.val_zero, Fin.val_one]
  rw [show witCfg.X 0 0 = 1 from rfl, show witCfg.X 0 1 = 0 from rfl, zero_mul, add_zero, one_mul]
  exact witCfg.eg_zE_col (by decide) (by omega) ξ

lemma wit_h1_1 : witCfg.h1F (eg (witCfg.zE a ξ)) m 1 = ξ ⟨0, by omega⟩ + ξ ⟨1, by omega⟩ := by
  rw [witCfg.h1F_first (by decide), wit_ex1]
  show (∑ j : Fin 2, witCfg.X 1 j * eg (witCfg.zE a ξ) j) = _
  rw [Fin.sum_univ_two]
  simp only [Fin.val_zero, Fin.val_one]
  rw [show witCfg.X 1 0 = 1 from rfl, show witCfg.X 1 1 = 1 from rfl, one_mul, one_mul]
  rw [witCfg.eg_zE_col (by decide) (by omega) ξ, witCfg.eg_zE_col (by decide) (by omega) ξ]

end Step0

/-! ### Positive-measure events -/

section Pos

variable {a : ℕ} (ha : 2 < a)

include ha

lemma wit_pos_h1_1 : stdPi a {ξ | 0 < witCfg.h1F (eg (witCfg.zE a ξ)) (eg (witCfg.mst a)) 1} ≠ 0 := by
  set j : Fin a := ⟨1, by omega⟩ with hj
  refine stdPi_pos_of_sections j (A := Set.univ)
    (measurableSet_lt measurable_const (witCfg.measurable_h1_lpt wit_act wit_dact wit_lip a 1)) MeasurableSet.univ
    (fun _ _ => by simp) (by simp) fun ξ _ => ?_
  have e : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < witCfg.h1F (eg (witCfg.zE a ξ)) (eg (witCfg.mst a)) 1}}
      = {x : ℝ | 0 < 1 * x + ξ ⟨0, by omega⟩} := by
    ext x
    simp only [Set.mem_ofPred_eq]
    rw [wit_h1_1 ha, Function.update_of_ne (by simp [hj, Fin.ext_iff]), Function.update_self]
    constructor <;> intro h <;> linarith
  rw [e]
  exact volume_affine_pos_ne one_ne_zero

end Pos

/-- The direction of the first forward use is its input over its pivot. -/
lemma Cfg.sg_fwd_zero {c : Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hnb : 0 < c.nb) {a : ℕ}
    (ha : c.fIdx 0 < a) (ξ : Fin a → ℝ) :
    sg (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thE a) ξ) 1 (c.fIdx 0)
      = pg (c.thE a) 3 (c.fIdx 0) (c.fIdx 0) * Ops.relu (c.h1F (eg (c.zE a ξ)) (eg (c.mst a)) 0) := by
  rw [sg_dir_rec c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) ha (c.thE a) ξ]
  have hz : ∀ f : Fin (c.fIdx 0) → ℝ, (∑ t : Fin (c.fIdx 0),
      if cls c.tMat c.tTr t = cls c.tMat c.tTr (c.fIdx 0) then f t else 0) = 0 := fun f =>
    Finset.sum_eq_zero fun t _ => by
      refine ite_eq_right_iff.2 fun hc => ?_
      obtain ⟨r, hr, _⟩ := c.cls_fwd_lt hc t.isLt
      exact absurd hr (Nat.not_lt_zero _)
  rw [hz, sub_zero, c.inp_fwd_eq hact hdact hnb ha.le ξ]

/-! ### The pivots -/

section Pivots

lemma wit_hs {s : ℕ} (hs : s < 4) : s < witCfg.nb := hs

lemma wit_piv_f0 : witCfg.cholL (witCfg.fIdx 0) (witCfg.fIdx 0) ≠ 0 := by
  have hlt : 0 < witCfg.fIdx 0 := by decide
  have h2 : 2 < witCfg.fIdx 0 := by decide
  refine witCfg.fwd_pivot_of_dir wit_act wit_dact wit_lip (wit_hs (by norm_num)) (fun r hr => absurd hr (Nat.not_lt_zero _))
    (Cfg.single_ne_zero (⟨0, hlt⟩ : Fin (witCfg.fIdx 0))) MeasurableSet.univ (fun _ _ => by simp) (by simp)
    (fun ξ _ x r hr => absurd hr (Nat.not_lt_zero _)) fun ξ _ => ⟨1, ξ ⟨0, hlt⟩, one_ne_zero, fun x => ?_⟩
  rw [Cfg.add_smul_single, witCfg.inp_fwd_eq wit_act wit_dact (wit_hs (by norm_num)) le_rfl, wit_h1_0 h2,
    Function.update_self]
  simp only [Ops.relu_real]
  ring_nf

lemma wit_piv_f1 : witCfg.cholL (witCfg.fIdx 1) (witCfg.fIdx 1) ≠ 0 := by
  have hlt : 1 < witCfg.fIdx 1 := by decide
  have h2 : 2 < witCfg.fIdx 1 := by decide
  have hs : 1 < witCfg.nb := by decide
  have hf : witCfg.fIdx 0 < witCfg.fIdx 1 := by decide
  refine witCfg.fwd_pivot_of_dir wit_act wit_dact wit_lip hs
    (fun r hr => by obtain rfl : r = 0 := by omega
                    exact wit_piv_f0)
    (Cfg.single_ne_zero (⟨1, hlt⟩ : Fin (witCfg.fIdx 1))) MeasurableSet.univ (fun _ _ => by simp) (by simp)
    (fun ξ _ x r hr => ?_) fun ξ _ => ⟨1, ξ ⟨0, by omega⟩ + ξ ⟨1, hlt⟩, one_ne_zero, fun x => ?_⟩
  · obtain rfl : r = 0 := by omega
    rw [Cfg.add_smul_single, Cfg.sg_fwd_zero wit_act wit_dact (by decide) hf, Cfg.sg_fwd_zero wit_act wit_dact (by decide) hf,
      wit_h1_0 h2, wit_h1_0 h2, Function.update_of_ne (by simp [Fin.ext_iff])]
  · rw [Cfg.add_smul_single, witCfg.inp_fwd_eq wit_act wit_dact hs le_rfl, wit_h1_1 h2,
      Function.update_of_ne (by simp [Fin.ext_iff]), Function.update_self]
    simp only [Ops.relu_real]
    ring_nf

lemma wit_piv_b0 : witCfg.cholL (witCfg.bIdx 0) (witCfg.bIdx 0) ≠ 0 := by
  have h2 : witCfg.d < witCfg.bIdx 0 := by decide
  refine witCfg.bwd_pivot_coord wit_act wit_dact wit_lip (by decide) (wit_ex_lt 0) wit_dl wit_piv_f0
    (fun r hr => absurd hr (Nat.not_lt_zero _)) (witCfg.pos_vF_cut0 wit_act wit_dact wit_lip wit_cut0 h2)

lemma wit_piv_b1 : witCfg.cholL (witCfg.bIdx 1) (witCfg.bIdx 1) ≠ 0 := by
  have h2 : witCfg.d < witCfg.bIdx 1 := by decide
  refine witCfg.bwd_pivot_coord wit_act wit_dact wit_lip (by decide) (wit_ex_lt 1) wit_dl wit_piv_f1
    (fun r hr _ => by obtain rfl : r = 0 := by omega
                      exact wit_piv_b0) (witCfg.pos_vF_cut0 wit_act wit_dact wit_lip wit_cut1 h2)

lemma wit_piv_f2 : witCfg.cholL (witCfg.fIdx 2) (witCfg.fIdx 2) ≠ 0 := by
  refine witCfg.fwd_pivot_coord wit_act wit_dact wit_lip (s := 2) (q := 1) (by decide) (by decide) (by decide)
    (wit_ex_lt 1) wit_eta
    (by
      rw [wit_ex1, wit_ex2, wit_gram10]
      norm_num)
    (fun r h1 h2 => absurd (h2.trans_le wit_cut2.le) (by omega)) wit_piv_b1 (fun r hr => ?_)
    (fun r h1 h2 => by
      rw [wit_cut2] at h1
      omega)
    (wit_pos_h1_1 (by decide))
  interval_cases r
  · exact wit_piv_f0
  · exact wit_piv_f1

/-- The last forward row has a nonzero entry on a use of the last step. -/
lemma wit_fresh_f3 : witCfg.cholL (witCfg.fIdx 3) (witCfg.fIdx 2) ≠ 0 ∨
    witCfg.cholL (witCfg.fIdx 3) (witCfg.fIdx 3) ≠ 0 := by
  by_cases h : witCfg.cholL (witCfg.fIdx 3) (witCfg.fIdx 2) = 0
  · right
    refine witCfg.fwd_pivot_coord wit_act wit_dact wit_lip (s := 3) (q := 1) (by decide) (by decide) (by decide)
      (wit_ex_lt 1) wit_eta
      (by
        rw [wit_ex1, wit_ex3, wit_gram11]
        norm_num)
      (fun r h1 h2 => absurd (h2.trans_le wit_cut3.le) (by omega)) wit_piv_b1
      (fun r hr => ?_) (fun r h1 h2 => ?_) (wit_pos_h1_1 (by decide))
    · interval_cases r
      · exact wit_piv_f0
      · exact wit_piv_f1
      · exact wit_piv_f2
    · rw [wit_cut3] at h1
      obtain rfl : r = 2 := by omega
      exact Or.inl h
  · exact Or.inl h

end Pivots

/-! ### The freshness conditions -/

/-- A coordinate direction w = e_j gives forward freshness when j comes after the batch uses of earlier steps. -/
lemma Cfg.fwdFresh_single {c : Cfg} {s j : ℕ} (hj : ∀ q < c.cut s, c.fIdx q < j) (hjs : j ≤ c.fIdx s)
    (hne : c.cholL (c.fIdx s) j ≠ 0) :
    ∃ w : ℕ → ℝ, (c.η ≠ 0 → ∀ q < c.cut s, c.ex q < c.B →
      ∑ i ∈ Finset.range (c.fIdx q + 1), c.cholL (c.fIdx q) i * w i = 0) ∧
      ∑ i ∈ Finset.range (c.fIdx s + 1), c.cholL (c.fIdx s) i * w i ≠ 0 := by
  refine ⟨fun i => if i = j then 1 else 0, fun _ q hq _ => Finset.sum_eq_zero fun i hi => ?_, ?_⟩
  · have : i ≠ j := fun h => by
      have := Finset.mem_range.1 hi
      have := hj q hq
      omega
    simp [this]
  · rw [Finset.sum_eq_single_of_mem j (Finset.mem_range.2 (Nat.lt_succ_of_le hjs))]
    · simpa using hne
    · intro i _ hij
      simp [hij]

theorem witCfg_fwdFresh : witCfg.FwdFresh := by
  intro s h1 h2
  have hs : s = 2 ∨ s = 3 := by
    have : witCfg.P = 2 := rfl
    have : witCfg.nb = 4 := rfl
    omega
  have hq : ∀ s, witCfg.cut s = 1 + 1 → ∀ q < witCfg.cut s, witCfg.fIdx q < witCfg.fIdx 2 := fun s hc q hq => by
    rw [hc] at hq
    exact witCfg.fIdx_lt_fIdx (by omega)
  rcases hs with rfl | rfl
  · exact Cfg.fwdFresh_single (hq 2 wit_cut2) le_rfl wit_piv_f2
  · rcases wit_fresh_f3 with h | h
    · exact Cfg.fwdFresh_single (hq 3 wit_cut3) (by decide) h
    · exact Cfg.fwdFresh_single (fun q hq' => by
        rw [wit_cut3] at hq'
        exact witCfg.fIdx_lt_fIdx (by omega)) le_rfl h

theorem witCfg_bwdFresh : witCfg.BwdFresh := by
  intro _ s h1 h2 S hS hne
  have hs : s = 2 ∨ s = 3 := by
    have : witCfg.P = 2 := rfl
    have : witCfg.nb = 4 := rfl
    omega
  have hc : witCfg.cut s = 2 := by rcases hs with rfl | rfl <;> rfl
  have hcP : witCfg.cut s - witCfg.P = 0 := by
    rw [hc]
    rfl
  have hS' : ∀ q ∈ S, q = 0 ∨ q = 1 := fun q hq => by
    have := (hS q hq).2.1
    rw [hc] at this
    omega
  have hg1 : witCfg.gram (witCfg.ex 1) (witCfg.ex s) ≠ 0 := by
    rcases hs with rfl | rfl
    · rw [wit_ex1, wit_ex2, wit_gram10]
      norm_num
    · rw [wit_ex1, wit_ex3, wit_gram11]
      norm_num
  have hg0 : witCfg.gram (witCfg.ex 0) (witCfg.ex s) ≠ 0 := by
    rcases hs with rfl | rfl
    · rw [wit_ex0, wit_ex2, wit_gram00]
      norm_num
    · rw [wit_ex0, wit_ex3, wit_gram01]
      norm_num
  by_cases h1S : 1 ∈ S
  · refine ⟨1, by omega, by rw [hc]; norm_num, wit_ex_lt 1, ?_⟩
    rw [Finset.sum_eq_single_of_mem 1 h1S]
    · exact mul_ne_zero hg1 wit_piv_b1
    · intro q hq hq1
      rcases hS' q hq with rfl | rfl
      · rw [Cfg.cholL_eq_zero_of_lt (by decide), mul_zero]
      · exact absurd rfl hq1
  · have h0S : 0 ∈ S := by
      obtain ⟨q, hq, _⟩ := hne
      rcases hS' q hq with rfl | rfl
      · exact hq
      · exact absurd hq h1S
    refine ⟨0, by omega, by rw [hc]; norm_num, wit_ex_lt 0, ?_⟩
    rw [Finset.sum_eq_single_of_mem 0 h0S]
    · exact mul_ne_zero hg0 wit_piv_b0
    · intro q hq hq0
      rcases hS' q hq with rfl | rfl
      · exact absurd rfl hq0
      · exact absurd hq h1S

/-- **The freshness conditions are satisfiable** by a batch of two non-orthogonal inputs and a genuine SGD step. -/
theorem witCfg_fresh : witCfg.FwdFresh ∧ witCfg.BwdFresh := ⟨witCfg_fwdFresh, witCfg_bwdFresh⟩

/-- **The premise of `BwdFresh` is met** (η ≠ 0, a sub-step of the last step, both batch sub-steps of the step before,
    with nonzero inputs' Gram entries), so `witCfg_fresh` is not vacuous. -/
theorem witCfg_bwdFresh_nonvacuous : witCfg.η ≠ 0 ∧ ∃ (s : ℕ) (S : Finset ℕ), witCfg.P ≤ s ∧ s < witCfg.nb ∧
    (∀ q ∈ S, witCfg.cut s - witCfg.P ≤ q ∧ q < witCfg.cut s ∧ witCfg.ex q < witCfg.B) ∧
    (∃ q ∈ S, witCfg.gram (witCfg.ex q) (witCfg.ex s) ≠ 0) :=
  ⟨wit_eta, 3, {0, 1}, by decide, by decide, fun q hq => by
    simp only [Finset.mem_insert, Finset.mem_singleton] at hq
    rcases hq with rfl | rfl <;> exact ⟨by decide, by decide, wit_ex_lt _⟩,
    0, by simp, by
      rw [wit_ex0, wit_ex3, wit_gram01]
      norm_num⟩

/-! ### One input, any number of steps: the batch program is the single-input program -/

section OneInput

variable (dl : ℝ → ℝ) (η : ℝ) (T : ℕ)

/-- The single-input relu T-step program (`GenX.tPhi`) as a batch configuration: d = 1, B = 1, E = 0. -/
def cfg1 : Cfg where
  d := 1
  B := 1
  E := 0
  T := T
  hB := one_pos
  X := fun _ _ => 1
  act := Ops.relu
  dact := heav
  dl := fun _ => dl
  η := η

lemma cfg1_P : (cfg1 dl η T).P = 1 := rfl
lemma cfg1_N : (cfg1 dl η T).N = T := by simp [Cfg.N, Cfg.P, cfg1]
lemma cfg1_o : (cfg1 dl η T).o = 2 := rfl
lemma cfg1_bsz : (cfg1 dl η T).bsz = GenX.bsz T := by
  unfold Cfg.bsz GenX.bsz
  rw [cfg1_N]
lemma cfg1_nb : (cfg1 dl η T).nb = T + 1 := by simp [Cfg.nb, cfg1_N, cfg1_P]
lemma cfg1_K : (cfg1 dl η T).K = GenX.tK T := by
  unfold Cfg.K GenX.tK
  rw [cfg1_o, cfg1_bsz, cfg1_nb]
lemma cfg1_cut (s : ℕ) : (cfg1 dl η T).cut s = s := by simp [Cfg.cut, Cfg.P, cfg1]
lemma cfg1_ex (s : ℕ) : (cfg1 dl η T).ex s = 0 := Nat.mod_one s
lemma cfg1_wt (s : ℕ) : (cfg1 dl η T).wt ((cfg1 dl η T).ex s) = 1 := by
  rw [cfg1_ex]
  simp [Cfg.wt, cfg1]
lemma cfg1_gram (s r : ℕ) : (cfg1 dl η T).gram ((cfg1 dl η T).ex s) ((cfg1 dl η T).ex r) = 1 := by
  rw [cfg1_ex, cfg1_ex]
  show (∑ j : Fin 1, (1 : ℝ) * 1) = 1
  simp
lemma cfg1_fIdx (t : ℕ) : (cfg1 dl η T).fIdx t = GenX.fIdx T t := by
  unfold Cfg.fIdx GenX.fIdx
  rw [cfg1_o, cfg1_N, cfg1_bsz]
lemma cfg1_bIdx (t : ℕ) : (cfg1 dl η T).bIdx t = GenX.bIdx T t := by
  unfold Cfg.bIdx GenX.bIdx
  rw [cfg1_o, cfg1_N, cfg1_bsz]
lemma cfg1_outIdx (t : ℕ) : (cfg1 dl η T).outIdx t = GenX.outIdx T t := by
  unfold Cfg.outIdx GenX.outIdx
  rw [cfg1_o, cfg1_N, cfg1_bsz]
lemma cfg1_pIdx (r t : ℕ) : (cfg1 dl η T).pIdx r t = GenX.pIdx T r t := by
  unfold Cfg.pIdx GenX.pIdx
  rw [cfg1_o, cfg1_bsz]
lemma cfg1_qIdx (r t : ℕ) : (cfg1 dl η T).qIdx r t = GenX.qIdx T r t := by
  unfold Cfg.qIdx GenX.qIdx
  rw [cfg1_o, cfg1_N, cfg1_bsz]
lemma cfg1_stepOf (k : ℕ) : (cfg1 dl η T).stepOf k = GenX.stepOf T k := by
  unfold Cfg.stepOf GenX.stepOf
  rw [cfg1_o, cfg1_bsz]
lemma cfg1_posOf (k : ℕ) : (cfg1 dl η T).posOf k = GenX.posOf T k := by
  unfold Cfg.posOf GenX.posOf
  rw [cfg1_o, cfg1_bsz]

lemma cfg1_h1F (u m : ℕ → ℝ) : ∀ s, (cfg1 dl η T).h1F u m s = GenX.h1F Ops.relu heav η T u m s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  cases s with
  | zero =>
    rw [Cfg.h1F_range, cfg1_cut, GenX.h1F_zero]
    simp only [Finset.range_zero, Finset.sum_empty, mul_zero, sub_zero]
    show (∑ j : Fin 1, (1 : ℝ) * u j) = u 0
    simp
  | succ s =>
    rw [Cfg.h1F_succ_gen (cfg1_cut dl η T _) (cfg1_cut dl η T _) ((cfg1_ex dl η T _).trans (cfg1_ex dl η T _).symm), GenX.h1F_succ, ih s (Nat.lt_succ_self s), cfg1_wt,
      cfg1_gram, cfg1_bIdx, ← Fin.sum_univ_eq_sum_range (fun p => (cfg1 dl η T).wt ((cfg1 dl η T).ex p) *
        (m ((cfg1 dl η T).qIdx p s) * (cfg1 dl η T).act ((cfg1 dl η T).h1F u m p))) s]
    have hq : ∀ p : Fin s, (cfg1 dl η T).wt ((cfg1 dl η T).ex p) *
        (m ((cfg1 dl η T).qIdx p s) * (cfg1 dl η T).act ((cfg1 dl η T).h1F u m p))
        = m (GenX.qIdx T p s) * Ops.relu (GenX.h1F Ops.relu heav η T u m p) := fun p => by
      rw [cfg1_wt, cfg1_qIdx, ih p (p.isLt.trans (Nat.lt_succ_self s))]
      exact one_mul _
    rw [Finset.sum_congr rfl fun p _ => hq p]
    show _ - η * (1 * (1 * ((_ - η * _) * heav _))) = _
    ring

lemma cfg1_vF (u m : ℕ → ℝ) (s : ℕ) (h : ∀ q < s, (cfg1 dl η T).h2F u m q = GenX.h2F Ops.relu heav dl η T u m q) :
    (cfg1 dl η T).vF u m s = GenX.vF Ops.relu heav dl η T u m s := by
  rw [Cfg.vF_range, cfg1_cut]
  unfold GenX.vF
  rw [← Fin.sum_univ_eq_sum_range (fun q => (cfg1 dl η T).wt ((cfg1 dl η T).ex q) *
    ((cfg1 dl η T).dl ((cfg1 dl η T).ex q) (m ((cfg1 dl η T).outIdx q)) * (cfg1 dl η T).act ((cfg1 dl η T).h2F u m q))) s]
  have hq : ∀ q : Fin s, (cfg1 dl η T).wt ((cfg1 dl η T).ex q) *
      ((cfg1 dl η T).dl ((cfg1 dl η T).ex q) (m ((cfg1 dl η T).outIdx q)) * (cfg1 dl η T).act ((cfg1 dl η T).h2F u m q))
      = dl (m (GenX.outIdx T q)) * Ops.relu (GenX.h2F Ops.relu heav dl η T u m q) := fun q => by
    rw [cfg1_wt, cfg1_outIdx, h q q.isLt, one_mul]
    rfl
  rw [Finset.sum_congr rfl fun q _ => hq q]
  rfl

lemma cfg1_d2F (u m : ℕ → ℝ) (s : ℕ) (h : ∀ q ≤ s, (cfg1 dl η T).h2F u m q = GenX.h2F Ops.relu heav dl η T u m q) :
    (cfg1 dl η T).d2F u m s = GenX.d2F Ops.relu heav dl η T u m s := by
  unfold Cfg.d2F GenX.d2F
  rw [cfg1_vF dl η T u m s fun q hq => h q hq.le, h s le_rfl, cfg1_outIdx]
  rfl

lemma cfg1_h2F (u m : ℕ → ℝ) : ∀ s, (cfg1 dl η T).h2F u m s = GenX.h2F Ops.relu heav dl η T u m s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  rw [Cfg.h2F_range, cfg1_cut, GenX.h2F_eq, cfg1_fIdx,
    ← Fin.sum_univ_eq_sum_range (fun r => (cfg1 dl η T).wt ((cfg1 dl η T).ex r) *
      (m ((cfg1 dl η T).pIdx r s) * (cfg1 dl η T).d2F u m r)) s]
  have hr : ∀ r : Fin s, (cfg1 dl η T).wt ((cfg1 dl η T).ex r) *
      (m ((cfg1 dl η T).pIdx r s) * (cfg1 dl η T).d2F u m r)
      = m (GenX.pIdx T r s) * GenX.d2F Ops.relu heav dl η T u m r := fun r => by
    rw [cfg1_wt, cfg1_pIdx, cfg1_d2F dl η T u m r fun q hq => ih q (lt_of_le_of_lt hq r.isLt), one_mul]
  rw [Finset.sum_congr rfl fun r _ => hr r]
  rfl

lemma cfg1_B : (cfg1 dl η T).B = 1 := rfl

lemma cfg1_tPhi : (cfg1 dl η T).tPhi = GenX.tPhi Ops.relu heav dl η T := by
  funext k m u
  unfold Cfg.tPhi GenX.tPhi
  simp only [cfg1_o, cfg1_N, cfg1_posOf, cfg1_stepOf, cfg1_ex, cfg1_B, cfg1_h1F,
    cfg1_d2F dl η T _ _ _ fun q _ => cfg1_h2F dl η T _ _ q, zero_lt_one, and_true]
  rfl

lemma cfg1_tPsi : (cfg1 dl η T).tPsi = GenX.tPsi Ops.relu heav dl η T := by
  funext k m u
  unfold Cfg.tPsi GenX.tPsi
  simp only [cfg1_o, cfg1_N, cfg1_posOf, cfg1_stepOf, cfg1_cut, cfg1_h1F, cfg1_h2F,
    cfg1_d2F dl η T _ _ _ fun q _ => cfg1_h2F dl η T _ _ q]
  rw [cfg1_vF dl η T _ _ _ fun q _ => cfg1_h2F dl η T _ _ q]
  rfl

lemma cfg1_isW (k : ℕ) : (cfg1 dl η T).isW k ↔ GenX.isW T k := by
  unfold Cfg.isW GenX.isW
  simp only [cfg1_o, cfg1_N, cfg1_posOf, cfg1_stepOf, cfg1_ex, cfg1_B, zero_lt_one, and_true]

lemma cfg1_tTr : (cfg1 dl η T).tTr = GenX.tTr T := by
  funext k
  unfold Cfg.tTr GenX.tTr
  simp only [cfg1_o, cfg1_N, cfg1_posOf, cfg1_stepOf, cfg1_ex, cfg1_B, zero_lt_one, and_true]

lemma cfg1_tMat (k : ℕ) : ((cfg1 dl η T).tMat k).val = (GenX.tMat T k).val := by
  unfold Cfg.tMat GenX.tMat
  by_cases h : GenX.isW T k
  · simp only [(cfg1_isW dl η T k).2 h, h, ↓reduceIte]
    rfl
  · simp only [mt (cfg1_isW dl η T k).1 h, h, ↓reduceIte, cfg1_K]

/-- **Freshness for one input and any number of steps.** The batch program with B = 1, E = 0, d = 1 is the
    single-input T-step program (`GenX.tPhi`), so `GenX.relu_t_nonDegenerate` and `GenX.relu_t_last_pivot` give both freshness conditions
    (ℓ' Lipschitz and never 0, η ≠ 0). -/
theorem cfg1_fresh (hl : Lip dl) (hdl : ∀ f, dl f ≠ 0) (hη : η ≠ 0) :
    (cfg1 dl η T).FwdFresh ∧ (cfg1 dl η T).BwdFresh := by
  have hM : (cfg1 dl η T).K + 1 = GenX.tK T + 1 := by rw [cfg1_K]
  refine Cfg.fresh_of_nonDegenerate ?_ ?_
  · refine nonDegenerateG_recast _ _ _ _ _ _ hM (cfg1_K dl η T) (cfg1_tMat dl η T) ?_
    rw [cfg1_tTr, cfg1_tPhi, cfg1_tPsi]
    exact relu_t_nonDegenerate hl hη hdl
  · have hnb : (cfg1 dl η T).nb - 1 = T := by
      rw [cfg1_nb]
      rfl
    rw [hnb, cfg1_fIdx]
    unfold Cfg.cholL
    rw [cholK_recast _ _ _ _ _ _ hM (cfg1_K dl η T) (cfg1_tMat dl η T), cfg1_tTr, cfg1_tPhi, cfg1_tPsi]
    exact relu_t_last_pivot hl hη hdl

/-- The remaining hypotheses of `relu_limit_fresh` for `cfg1`: relu with its derivative, ℓ' Lipschitz, nonzero input. -/
theorem cfg1_hyps (hl : Lip dl) : (cfg1 dl η T).act = Ops.relu ∧ (cfg1 dl η T).dact = heav ∧
    (∀ b, Lip ((cfg1 dl η T).dl b)) ∧
    (0 < (cfg1 dl η T).T → ∀ b < (cfg1 dl η T).P, ∃ j : Fin (cfg1 dl η T).d, (cfg1 dl η T).X b j ≠ 0) :=
  ⟨rfl, rfl, fun _ => hl, fun _ _ _ => ⟨(0 : Fin 1), one_ne_zero⟩⟩

end OneInput

/-- **A T = 2 witness**: one input, two steps, ℓ' ≡ 1, η = 1. -/
theorem cfg1_two_fresh : (cfg1 (fun _ => 1) 1 2).FwdFresh ∧ (cfg1 (fun _ => 1) 1 2).BwdFresh :=
  cfg1_fresh _ _ _ ⟨0, le_rfl, fun x y => by simp⟩ (fun _ => one_ne_zero) one_ne_zero

/-- The premise of `BwdFresh` is met at T = 2 (the last two sub-steps read the update of the step before). -/
theorem cfg1_two_bwdFresh_nonvacuous : (cfg1 (fun _ => 1) 1 2).η ≠ 0 ∧ ∃ (s : ℕ) (S : Finset ℕ),
    (cfg1 (fun _ => 1) 1 2).P ≤ s ∧ s < (cfg1 (fun _ => 1) 1 2).nb ∧
    (∀ q ∈ S, (cfg1 (fun _ => 1) 1 2).cut s - (cfg1 (fun _ => 1) 1 2).P ≤ q ∧ q < (cfg1 (fun _ => 1) 1 2).cut s ∧
      (cfg1 (fun _ => 1) 1 2).ex q < (cfg1 (fun _ => 1) 1 2).B) ∧
    (∃ q ∈ S, (cfg1 (fun _ => 1) 1 2).gram ((cfg1 (fun _ => 1) 1 2).ex q) ((cfg1 (fun _ => 1) 1 2).ex s) ≠ 0) := by
  refine ⟨one_ne_zero, 2, {1}, by decide, by decide, fun q hq => ?_, 1, by simp, ?_⟩
  · obtain rfl : q = 1 := Finset.mem_singleton.1 hq
    exact ⟨by decide, by decide, by decide⟩
  · rw [cfg1_gram]
    exact one_ne_zero

end TensorEngine.BatchLimit
