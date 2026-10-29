/- The infinite-width limit of T executed μP Adam steps of softmax attention, for every S, T and every Lipschitz loss.

   The executed program is compared with the frozen ideal program (`idX`: its inputs read the limit moments m*), which
   is moment-free, so the master theorem holds for it with no rank hypothesis (`ideal_rows_lln`), with the limit rows
   of the consistent Lipschitz family of limit outer functions (`Ostar`, `exists_consistent`). Every executed column,
   event and moment is close to the frozen one (`good_all`: the executed moments converge to m*), so under `Reg c`
   the executed outputs f_tp and scores ⟨Q_tp, K_tq⟩_n after t ≤ T steps, and the executed attendBackP ⟨gA_tp, V_tq⟩_n
   for t < T, converge in probability to their expectations over the limit rows (`out_limit`, `score_limit`,
   `backP_limit`), and the attention weights to the causal softmax of the limit scores (`attn_limit`); `limits`
   collects them. The executed quantities are the program's moments by `t_steps_executed`. Row averages: every
   degree-1 pseudo-Lipschitz average of the executed rows' fields (`fldR`: Q, K, V, A, Y, v for t ≤ T, the scaled
   backward signals for t < T) converges to its expectation over the limit rows (`fld_avg_limit`: close rows plus
   `ideal_rows_lln`), and so does that of the network's own fields (`net_avg_limit`, `netFld_eq`). No pivot is
   assumed: the ideal program with its own moments is degenerate for S ≥ 2 (`step1_pivot_vanishes`), the frozen one
   needs none. The network's outputs, signals, gradients and fields are measurable in its weights
   (`measurable_grads`, `measurable_fldW`), for the iid network law (`NetLaw/AttentionAdam.lean`). -/
import TensorEngine.Proofs.AttentionAdam.CloseInd
import TensorEngine.Proofs.AttentionAdam.Exec
import TensorEngine.Proofs.AttentionAdam.MomLim

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb Ops AttnNet

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (hc : Reg c)
include hc

/-- Every executed moment inside the program converges in probability to its limit. -/
theorem mom_limit {s : Slot S d} (hs : IsMom s) (hK : idx s < K S d T) :
    ToConst (mE c T s) (momLim c T s) :=
  ToConst.of_toZero (mStar_momLim hc hK ▸ toConst_mI s)
    ((good_all hc (outerPL_star T hc) (consistent_star c T)).mom s hs hK)

/-- **The executed outputs converge in probability.** -/
theorem out_limit {t : ℕ} (ht : t ≤ T) (p : Fin S) :
    ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p)) := by
  have h := mom_limit hc (s := .fm t p) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht).1 p]
  rfl

/-- **The executed scores converge in probability.** -/
theorem score_limit {t : ℕ} (ht : t ≤ T) (p q : Fin S) :
    ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q)) := by
  have h := mom_limit hc (s := .sc t p q) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht).2.1 p q]
  rfl

/-- **The executed attendBackP moments converge in probability** (t < T). -/
theorem backP_limit {t : ℕ} (ht : t < T) (p q : Fin S) :
    ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.dp t p q)) := by
  have h := mom_limit hc (s := .dp t p q) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht.le).2.2.2.2.2 ht p q]
  rfl

/-- **The executed attention weights converge in probability** to the causal softmax of the limit scores. -/
theorem attn_limit {t : ℕ} (ht : t ≤ T) (p q : Fin S) :
    ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q) := by
  have hs : ToZero (M := K S d T + 4) fun n Ws => ∑ k, |nSc (exRun c T Ws t).weights (Htok c T Ws) p k
      - momLim c T (.sc t p k)| :=
    toZero_sum _ fun k _ => toZero_of_le (fun _ _ => le_of_eq (abs_abs _)) (score_limit hc ht p k)
  refine toZero_of_le (fun _ Ws => ?_) (toZero_const_mul hs 2)
  dsimp only
  rw [nP_apply]
  refine (AttnNet.softmaxRow_lip p q _ _).trans ?_
  rw [abs_of_nonneg (mul_nonneg zero_le_two (sum_nonneg fun k _ => abs_nonneg _))]
  refine mul_le_mul_of_nonneg_left ((pi_norm_le_iff_of_nonneg (sum_nonneg fun k _ => abs_nonneg _)).2 fun k => ?_)
    zero_le_two
  rw [Pi.sub_apply, Real.norm_eq_abs]
  exact single_le_sum (f := fun k => |nSc (exRun c T Ws t).weights (Htok c T Ws) p k - momLim c T (.sc t p k)|)
    (fun _ _ => abs_nonneg _) (mem_univ k)

end TensorEngine.Programs.AttentionAdam.Prog

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX InProb AttnNet Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

/-- **The attention Adam limit**: under `Reg`, the outputs, scores and attention weights after t ≤ T steps and
    attendBackP for t < T converge in probability to their limits. -/
theorem limits (hc : Reg c) (t : ℕ) (ht : t ≤ T) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T (.dp t p q))) :=
  ⟨fun p => out_limit hc ht p, fun p q => score_limit hc ht p q, fun p q => attn_limit hc ht p q,
    fun h p q => backP_limit hc h p q⟩

end TensorEngine.Programs.AttentionAdam.Prog

/-! ### Row averages -/

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb AttnNet

variable {S d : ℕ}

/-- The trained row fields at a step and position: Q, K, V, the attention output A, Y = W_O A/√n, the readout v
    (position ignored), and n times the backward signals ∂L/∂Y, ∂L/∂A, ∂L/∂V, ∂L/∂Q, ∂L/∂K. -/
inductive Fld
  | Q | K | V | A | Y | v | gY | gA | gV | gQ | gK

/-- The steps of a field in the T-step program: t ≤ T forward, t < T backward. -/
def Fld.InRange (T t : ℕ) : Fld → Prop
  | .Q | .K | .V | .A | .Y | .v => t ≤ T
  | _ => t < T

/-- A field as a row function. -/
def fldR (c : Cfg S d) : Fld → ℕ → Fin S → (ℕ → ℝ) → (ℕ → ℝ) → ℝ
  | .Q, t, p, u, z => xR c u z 0 t p
  | .K, t, p, u, z => xR c u z 1 t p
  | .V, t, p, u, z => xR c u z 2 t p
  | .A, t, p, u, z => aR c u z t p
  | .Y, t, p, u, z => yR c u z t p
  | .v, t, _, u, z => vR c u z t
  | .gY, t, p, u, z => gyR c u z t p
  | .gA, t, p, u, z => gAR c u z t p
  | .gV, t, p, u, z => gVR c u z t p
  | .gQ, t, p, u, z => gQR c u z t p
  | .gK, t, p, u, z => gKR c u z t p

/-- A field of the network with weights W on the tokens H, at neuron i (backward signals times n). -/
def fldW (c : Cfg S d) {n : ℕ} (W : NW n) (H : Fin S → Fin n → ℝ) : Fld → Fin S → Fin n → ℝ
  | .Q, p, i => nQ W H p i
  | .K, p, i => nK W H p i
  | .V, p, i => nV W H p i
  | .A, p, i => nA W H p i
  | .Y, p, i => nY W H p i
  | .v, _, i => W.v i
  | .gY, p, i => n * bY c.dl W H p i
  | .gA, p, i => n * bA c.dl W H p i
  | .gV, p, i => n * bV c.dl W H p i
  | .gQ, p, i => n * bQ c.dl W H p i
  | .gK, p, i => n * bK c.dl W H p i

/-- A field of the executed network after t steps. -/
abbrev netFld (c : Cfg S d) (T : ℕ) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ) (f : Fld) (t : ℕ) : Fin S → Fin n → ℝ :=
  fldW c (exRun c T Ws t).weights (Htok c T Ws) f

variable {c : Cfg S d} {T : ℕ}

/-- The network's fields are the program's rows. -/
lemma netFld_eq {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ) {f : Fld} {t : ℕ} (hf : f.InRange T t) (p : Fin S)
    (i : Fin n) : netFld c T Ws f t p i = fldR c f t p (aA c T Ws i) (aZ c T Ws i) := by
  have hn : (n : ℝ) ≠ 0 := (cast_pos_of i).ne'
  cases f <;> simp only [Fld.InRange] at hf
  · exact fwd_Q (ef_all c T Ws t hf) p i
  · exact fwd_K (ef_all c T Ws t hf) p i
  · exact fwd_V (ef_all c T Ws t hf) p i
  · exact fwd_A (ef_all c T Ws t hf) p i
  · exact fwd_Y (ef_all c T Ws t hf) hf p i
  · exact (ef_all c T Ws t hf).2.2.2.2 i
  · exact (congrArg _ (bwd_Y (ef_all c T Ws t hf.le) hf p i)).trans (mul_div_cancel₀ _ hn)
  · exact (congrArg _ (bwd_A (ef_all c T Ws t hf.le) hf p i)).trans (mul_div_cancel₀ _ hn)
  · exact (congrArg _ (bwd_V (ef_all c T Ws t hf.le) hf p i)).trans (mul_div_cancel₀ _ hn)
  · exact (congrArg _ (bwd_Q (ef_all c T Ws t hf.le) hf p i)).trans (mul_div_cancel₀ _ hn)
  · exact (congrArg _ (bwd_K (ef_all c T Ws t hf.le) hf p i)).trans (mul_div_cancel₀ _ hn)

lemma genPL_fldR (hc : Reg c) (f : Fld) (t : ℕ) (p : Fin S) : GenPL (fldR c f t p) := by
  cases f
  · exact genPL_xR 0 t p
  · exact genPL_xR 1 t p
  · exact genPL_xR 2 t p
  · exact fun _ _ _ hU hZ => plx_aR hU (E := base S d (8 + 10 * t)) (fun e _ => hZ e) le_rfl p
  · exact genPL_yR t p
  · exact genPL_vR hc t
  · exact fun _ _ _ hU hZ => plx_gyR hc hU (E := base S d (11 + 10 * t)) (fun e _ => hZ e) le_rfl p
  · exact genPL_gAR hc t p
  · exact fun _ _ _ hU hZ => plx_gVR hc hU (E := base S d (14 + 10 * t)) (fun e _ => hZ e) le_rfl p
  · exact fun _ _ _ hU hZ => plx_gQR hU (E := base S d (14 + 10 * t)) (fun e _ => hZ e) le_rfl p
  · exact fun _ _ _ hU hZ => plx_gKR hU (E := base S d (14 + 10 * t)) (fun e _ => hZ e) le_rfl p

/-- Every field in range is close on the executed and the frozen ideal rows. -/
lemma CQ_fldR {Of : OuterFns S} (hc : Reg c) (hO : OuterPL Of) (hcons : Consistent c T Of) {f : Fld} {t : ℕ}
    (hf : f.InRange T t) (p : Fin S) : CQ c T Of (fldR c f t p) := by
  have hG : ∀ m ≤ 11 + 10 * T, Good c T Of (base S d m) := fun m hm =>
    (good_all hc hO hcons).mono (base_mono hm)
  cases f <;> simp only [Fld.InRange] at hf
  · exact CQ_xR (hG _ (by omega)) 0 p
  · exact CQ_xR (hG _ (by omega)) 1 p
  · exact CQ_xR (hG _ (by omega)) 2 p
  · exact CQ_aR hc hO (hG _ (by omega)) p
  · exact CQ_yR (hG _ (by omega)) p
  · exact CQ_vR hc hO (hG _ (by omega))
  · exact CQ_gyR hc hO (hG _ (by omega)) p
  · exact CQ_gAR hc hO (hG _ (by omega)) p
  · exact CQ_gVR hc hO (hG _ (by omega)) p
  · exact CQ_gQR hc hO (hG _ (by omega)) p
  · exact CQ_gKR hc hO (hG _ (by omega)) p

variable (hc : Reg c)
include hc

/-- **Every degree-1 pseudo-Lipschitz average of the executed rows' fields converges in probability** to its
    expectation over the limit rows. -/
theorem fld_avg_limit {D : ℕ} (sel : Fin D → Fld × ℕ × Fin S) (hsel : ∀ k, (sel k).1.InRange T (sel k).2.1)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K S d T + 4)
      (fun n Ws => (∑ i, f fun k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2 (aA c T Ws i) (aZ c T Ws i)) / n)
      (∫ ξ, f (fun k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2 (uStar c T (Ostar c T) ξ)
        (zStar c T (Ostar c T) ξ)) ∂(stdPi (K S d T))) := by
  have hO := outerPL_star T hc
  have hq : ∀ k, GenPL (fldR c (sel k).1 (sel k).2.1 (sel k).2.2) := fun k => genPL_fldR hc _ _ _
  have hlim := ideal_rows_lln hc T hO (fun k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2) hq f hf
  have hsq := ideal_rows_lln hc T hO (fun k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2) hq _
    pseudoLipschitz_normSq
  exact avg_limit_transfer
    (G := fun n Ws i k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2 (idA c T (Ostar c T) Ws i)
      (idZ c T (Ostar c T) Ws i))
    (G' := fun n Ws i k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2 (aA c T Ws i) (aZ c T Ws i))
    (fun k => msToZero_comm.1 (CQ_fldR hc hO (consistent_star c T) (hsel k) _)) _ hsq hf _ hlim

/-- **The network's own fields**: every degree-1 pseudo-Lipschitz average of Q, K, V, A, Y, v (t ≤ T) and of n times
    the backward signals (t < T) of the executed network converges in probability to its expectation over the
    limit rows. -/
theorem net_avg_limit {D : ℕ} (sel : Fin D → Fld × ℕ × Fin S) (hsel : ∀ k, (sel k).1.InRange T (sel k).2.1)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K S d T + 4)
      (fun n Ws => (∑ i, f fun k => netFld c T Ws (sel k).1 (sel k).2.1 (sel k).2.2 i) / n)
      (∫ ξ, f (fun k => fldR c (sel k).1 (sel k).2.1 (sel k).2.2 (uStar c T (Ostar c T) ξ)
        (zStar c T (Ostar c T) ξ)) ∂(stdPi (K S d T))) := by
  have h := fld_avg_limit hc sel hsel hf
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  simp_rw [netFld_eq Ws (hsel _)]

end TensorEngine.Programs.AttentionAdam.Prog

namespace TensorEngine.Programs.AttentionAdam.Prog

open AttnNet Ops

variable {S d : ℕ}

/-! ### Measurability of the network in its weights -/

section Meas

variable {α : Type*} [MeasurableSpace α] {n : ℕ} {W : α → NW n} {H : α → Fin S → Fin n → ℝ}
  (hQ : Measurable fun a => (W a).WQ) (hK : Measurable fun a => (W a).WK) (hV : Measurable fun a => (W a).WV)
  (hO : Measurable fun a => (W a).WO) (hv : Measurable fun a => (W a).v) (hH : Measurable H)
include hQ hK hV hO hv hH

omit hV hO hv in
lemma measurable_nSc : Measurable fun a => nSc (W a) (H a) :=
  measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun q => by
    simp only [nSc_apply, nQ_apply, nK_apply]
    fun_prop

omit hV hO hv in
lemma measurable_nP : Measurable fun a => nP (W a) (H a) :=
  measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun q =>
    (softmax_pl p q).continuous.measurable.comp ((measurable_pi_apply p).comp (measurable_nSc hQ hK hH))

omit hO hv in
lemma measurable_nA : Measurable fun a => nA (W a) (H a) := by
  have hP := measurable_nP hQ hK hH
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  simp only [nA_apply, nV_apply]
  fun_prop

omit hv in
lemma measurable_nY : Measurable fun a => nY (W a) (H a) := by
  have hA := measurable_nA hQ hK hV hH
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  simp only [nY_apply]
  fun_prop

lemma measurable_nF : Measurable fun a => nF (W a) (H a) := by
  have hY := measurable_nY hQ hK hV hO hH
  refine measurable_pi_iff.2 fun p => ?_
  simp only [nF_apply]
  fun_prop

variable {c : Cfg S d} (hdl : ∀ p, Measurable (c.dl p))
include hdl

lemma measurable_bY : Measurable fun a => bY c.dl (W a) (H a) := by
  have hF := measurable_nF hQ hK hV hO hv hH
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  simp only [bY]
  exact (((hdl p).comp ((measurable_pi_apply p).comp hF)).div_const _).mul ((measurable_pi_apply i).comp hv)

lemma measurable_bA : Measurable fun a => bA c.dl (W a) (H a) := by
  have hY := measurable_bY hQ hK hV hO hv hH hdl
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  simp only [bA_apply]
  fun_prop

lemma measurable_bV : Measurable fun a => bV c.dl (W a) (H a) := by
  have hA := measurable_bA hQ hK hV hO hv hH hdl
  have hP := measurable_nP hQ hK hH
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  simp only [bV_apply]
  fun_prop

lemma measurable_bPm : Measurable fun a => bPm c.dl (W a) (H a) := by
  have hA := measurable_bA hQ hK hV hO hv hH hdl
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun q => ?_
  simp only [bPm_apply, nV_apply]
  fun_prop

lemma measurable_bSc : Measurable fun a => bSc c.dl (W a) (H a) := by
  have hP := measurable_nP hQ hK hH
  have hD := measurable_bPm hQ hK hV hO hv hH hdl
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun q => ?_
  have e : ∀ a, bSc c.dl (W a) (H a) p q = nP (W a) (H a) p q * (bPm c.dl (W a) (H a) p q
      - ∑ j, bPm c.dl (W a) (H a) p j * nP (W a) (H a) p j) := fun a => by
    rw [bSc_apply, causalSoftmaxBackRow_apply]
    rfl
  simp only [e]
  fun_prop

lemma measurable_bQ : Measurable fun a => bQ c.dl (W a) (H a) := by
  have hS := measurable_bSc hQ hK hV hO hv hH hdl
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  simp only [bQ_apply, nK_apply]
  fun_prop

lemma measurable_bK : Measurable fun a => bK c.dl (W a) (H a) := by
  have hS := measurable_bSc hQ hK hV hO hv hH hdl
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  simp only [bK_apply, nQ_apply]
  fun_prop

/-- The gradients are measurable. -/
lemma measurable_grads : Measurable (fun a => gWQ c.dl (W a) (H a)) ∧ Measurable (fun a => gWK c.dl (W a) (H a)) ∧
    Measurable (fun a => gWV c.dl (W a) (H a)) ∧ Measurable (fun a => gWO c.dl (W a) (H a)) ∧
    Measurable (fun a => gv c.dl (W a) (H a)) := by
  have hbQ := measurable_bQ hQ hK hV hO hv hH hdl
  have hbK := measurable_bK hQ hK hV hO hv hH hdl
  have hbV := measurable_bV hQ hK hV hO hv hH hdl
  have hbY := measurable_bY hQ hK hV hO hv hH hdl
  have hA := measurable_nA hQ hK hV hH
  have hY := measurable_nY hQ hK hV hO hH
  have hF := measurable_nF hQ hK hV hO hv hH
  have hl : ∀ p, Measurable fun a => c.dl p (nF (W a) (H a) p) := fun p =>
    (hdl p).comp ((measurable_pi_apply p).comp hF)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
    refine measurable_pi_iff.2 fun i => ?_ <;>
    first
    | (refine measurable_pi_iff.2 fun j => ?_; simp only [gWQ, gWK, gWV, gWO]; fun_prop)
    | (simp only [gv]; fun_prop)

lemma measurable_fldW (f : Fld) :
    Measurable fun a => fldW c (W a) (H a) f := by
  refine measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun i => ?_
  have ev : ∀ {G : α → Fin S → Fin n → ℝ}, Measurable G → Measurable fun a => G a p i := fun hG =>
    (measurable_pi_apply i).comp ((measurable_pi_apply p).comp hG)
  cases f <;> simp only [fldW]
  · simp only [nQ_apply]
    fun_prop
  · simp only [nK_apply]
    fun_prop
  · simp only [nV_apply]
    fun_prop
  · exact ev (measurable_nA hQ hK hV hH)
  · exact ev (measurable_nY hQ hK hV hO hH)
  · exact (measurable_pi_apply i).comp hv
  · exact (ev (measurable_bY hQ hK hV hO hv hH hdl)).const_mul _
  · exact (ev (measurable_bA hQ hK hV hO hv hH hdl)).const_mul _
  · exact (ev (measurable_bV hQ hK hV hO hv hH hdl)).const_mul _
  · exact (ev (measurable_bQ hQ hK hV hO hv hH hdl)).const_mul _
  · exact (ev (measurable_bK hQ hK hV hO hv hH hdl)).const_mul _

end Meas

end TensorEngine.Programs.AttentionAdam.Prog
