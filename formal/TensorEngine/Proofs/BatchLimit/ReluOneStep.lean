/- One step of training (T = 1) of the relu batch program: `KinksOK` holds exactly when every input (training and
   evaluation) is nonzero, for any batch (repeated inputs, conflicting labels, vanishing ℓ'), with no freshness
   hypothesis. After one step h1 is an explicit form of the Gaussian coordinates (first-step sign patterns of linear forms),
   nonzero because the first d coordinates carry the input while the backward rows live on the later ones, and h2 is
   such a form plus the readout coordinate times a function of the others, so their zero sets are null
   (`stdPi_form_null`) without the Cholesky coordinate of `ReluNull`, which needs
   `FwdFresh` / `BwdFresh` to supply a direction of nonzero slope once the earlier steps' rows can be dependent. -/
import TensorEngine.Proofs.BatchLimit.ReluKinksOK
import TensorEngine.Proofs.BatchLimit.ReluNecessity

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs hiding pg
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

/-! ### The row functions after one step -/

section Row

variable {c : Cfg}

private lemma N_eq_P (hT : c.T = 1) : c.N = c.P := by
  unfold N
  rw [hT, one_mul]

private lemma cut_of_lt {s : ℕ} (hs : s < c.P) : c.cut s = 0 := by
  unfold cut
  rw [Nat.div_eq_of_lt hs, Nat.mul_zero]

private lemma h2F_cut0 (u m : ℕ → ℝ) {s : ℕ} (hs : c.cut s = 0) : c.h2F u m s = u (c.fIdx s) := by
  rw [h2F_range, hs]
  simp

private lemma vF_cut0 (u m : ℕ → ℝ) {s : ℕ} (hs : c.cut s = 0) : c.vF u m s = u c.d := by
  rw [vF_range, hs]
  simp

private lemma lt_P_of_lt_cut (hT : c.T = 1) {r s : ℕ} (hs : s < c.nb) (hr : r < c.cut s) : r < c.P := by
  have := c.cut_le_N hs
  have := c.N_eq_P hT
  omega

/-- h1 of a sub-step of the last step reads the gradient of the first step only through the transposed rows. -/
private lemma h1F_t1 (hT : c.T = 1) {s : ℕ} (hs : s < c.nb) (u m : ℕ → ℝ) :
    c.h1F u m s = (∑ j : Fin c.d, c.X (c.ex s) j * u j) - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) *
      (c.gram (c.ex r) (c.ex s) * (u (c.bIdx r) * c.dact (∑ j : Fin c.d, c.X (c.ex r) j * u j))) := by
  rw [h1F_range]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  have hr0 : c.cut r = 0 := cut_of_lt (c.lt_P_of_lt_cut hT hs (Finset.mem_range.1 hr))
  rw [c.h1F_first (c.lt_P_of_lt_cut hT hs (Finset.mem_range.1 hr)) u m, hr0]
  simp

private lemma h2F_t1 (hT : c.T = 1) {s : ℕ} (hs : s < c.nb) (u m : ℕ → ℝ) :
    c.h2F u m s = u (c.fIdx s) - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) *
      (m (c.pIdx r s) * (c.dl (c.ex r) (m (c.outIdx r)) * u c.d * c.dact (u (c.fIdx r)))) := by
  rw [h2F_range]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  have hr0 : c.cut r = 0 := cut_of_lt (c.lt_P_of_lt_cut hT hs (Finset.mem_range.1 hr))
  unfold d2F
  rw [vF_cut0 u m hr0, h2F_cut0 u m hr0]

end Row

/-! ### The first step: the rows of the limit row map -/

section Rows

variable {c : Cfg}

private lemma ecf_lt_o (θ : GenX.ParG a) {k i : ℕ} (hi : i < c.o) (hk : c.o ≤ k) :
    ecf c.tMat c.tTr θ k i = 0 := by
  simp [ecf, show i < k by omega, c.cls_ne_of_lt_o hi hk]

section Dirs

private lemma pb_zE (hl : ∀ b, Lip (c.dl b)) {a i : ℕ} (hi : i < a) : PB fun ξ : Fin a → ℝ => c.zE a ξ ⟨i, hi⟩ :=
  pb_stG c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) a (c.thE a) ⟨i, hi⟩ 0

private lemma pb_eg_zE (hl : ∀ b, Lip (c.dl b)) {a i : ℕ} : PB fun ξ : Fin a → ℝ => eg (c.zE a ξ) i := by
  by_cases hi : i < a
  · simpa only [eg_apply _ hi] using c.pb_zE hl hi
  · simpa only [eg, hi, dite_false] using PB.const (m := a) 0

private lemma nb_of_lt_P (hT : c.T = 1) {r : ℕ} (hr : r < c.P) : r < c.nb := by
  have := c.N_eq_P hT
  unfold nb
  omega

/-- **Step 0: the Ż coefficients of a forward use vanish.** The covariance of the earlier backward coordinates with
    the residual of relu(h1_r) is 0 (`zdot_fwd_bwd`, the step has no earlier gradient). -/
private lemma zdot_step0 (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a r : ℕ} (hr : r < c.P) (hra : c.fIdx r < a) {t : ℕ} (ht : t < c.fIdx r)
    (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.fIdx r)) : pg (c.thE a) 2 (c.fIdx r) t = 0 := by
  obtain ⟨q, rfl, -, -⟩ := c.bwd_of_opp_fwd hc
  exact c.zdot_fwd_bwd hact hdact hl (c.nb_of_lt_P hT hr) (c.lt_of_bIdx_lt_fIdx ht)
    (Or.inl (by rw [cut_of_lt hr]; exact Nat.zero_le _)) hra

/-- **Step 0: the forward G-vars do not read the readout coordinate** (they are linear in the forward coordinates). -/
private lemma zE_fwd_ind (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a q : ℕ} (hq : q < c.P) (hqa : c.fIdx q < a) (hda : c.d < a) (ξ : Fin a → ℝ) (x : ℝ) :
    c.zE a (Function.update ξ ⟨c.d, hda⟩ x) ⟨c.fIdx q, hqa⟩ = c.zE a ξ ⟨c.fIdx q, hqa⟩ := by
  have hθ1 : ∀ s t, pg (c.thE a) 1 s t = 0 := fun s t => pg_thetaStarG_one _ _ _ _ _ a s t
  have hD : ∀ ζ : Fin a → ℝ, dterm c.tMat c.tTr (c.thE a) (c.sE a ζ) (c.fIdx q) = 0 := fun ζ => by
    refine dterm_zero _ _ fun s hs hcs t hts hct => ?_
    obtain ⟨r', rfl⟩ := c.cls_fwd hcs
    have hr' : r' ≤ q := by
      by_contra h
      have := c.fIdx_lt_fIdx (not_le.1 h)
      omega
    exact c.zdot_step0 hT hact hdact hl (hr'.trans_lt hq) (by omega) hts hct
  unfold zE
  rw [zG_split (c.thE a) hθ1 hqa, zG_split (c.thE a) hθ1 hqa]
  rw [show dterm c.tMat c.tTr (c.thE a) (stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thE a)
    (Function.update ξ ⟨c.d, hda⟩ x)) (c.fIdx q) = 0 from hD _, hD ξ, add_zero, add_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : i = (⟨c.d, hda⟩ : Fin a)
  · subst hi
    rw [c.ecf_lt_o _ (show c.d < c.o by unfold o; omega) (c.o_le_fIdx q), zero_mul, zero_mul]
  · rw [Function.update_of_ne hi]

/-- **The input of a backward use of step 0**: δh2 = ℓ'(f) v_0 relu'(h2), v_0 the readout coordinate. -/
private lemma inp_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) {q a : ℕ} (hq : q < c.P)
    (hqB : c.ex q < c.B) (θ : GenX.ParG a) (hba : c.bIdx q ≤ a) (Z : Fin a → ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.bIdx q) Z
      = c.dl (c.ex q) (pg θ 4 (c.outIdx q) (c.outIdx q)) * eg Z c.d * heav (eg Z (c.fIdx q)) := by
  have hqN : q < c.N := by
    rw [c.N_eq_P hT]
    exact hq
  unfold inpM
  simp only [hba, ↓reduceDIte]
  rw [pwFun_tPhiE hact hdact, c.tPhi_bIdx hqN hqB]
  unfold d2F
  rw [vF_cut0 _ _ (cut_of_lt hq), h2F_cut0 _ _ (cut_of_lt hq), hdact, eg_castLE hba Z (c.d_lt_bIdx q),
    eg_castLE hba Z ((c.fIdx_lt_bIdx q)), eg_apply _ (c.outIdx_lt_bIdx q), one_mul]

private lemma isDG_inp_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {q a : ℕ} (hq : q < c.P) (hqB : c.ex q < c.B) (hba : c.bIdx q ≤ a) (hfa : c.fIdx q < a) (hda : c.d < a) :
    IsDG (⟨c.d, hda⟩ : Fin a) (fun ξ => inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE a) a (c.bIdx q) (c.zE a ξ)) := by
  refine ⟨fun ξ => c.dl (c.ex q) (pg (c.thE a) 4 (c.outIdx q) (c.outIdx q)) * heav (eg (c.zE a ξ) (c.fIdx q)),
    (PB.const _).mul (PB.heav (c.pb_eg_zE hl).1), fun ξ x => ?_, fun ξ => ?_⟩
  · simp only [eg_apply _ hfa, c.zE_fwd_ind hT hact hdact hl hq hfa hda]
  · beta_reduce
    rw [c.inp_bwd hT hact hdact hq hqB _ hba, eg_apply _ hda]
    have := c.zE_col (a := a) (j := c.d) le_rfl hda ξ
    simp only [zE, this]
    ring

private lemma isDG_sg_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a : ℕ} (hda : c.d < a) : ∀ q, q < c.P → c.ex q < c.B → c.bIdx q < a →
      IsDG (⟨c.d, hda⟩ : Fin a) (fun ξ => sg (c.sE a ξ) 1 (c.bIdx q)) := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
  intro hq hqB hqa
  have hqN : q < c.N := by
    rw [c.N_eq_P hT]
    exact hq
  have hrec : (fun ξ : Fin a → ℝ => sg (c.sE a ξ) 1 (c.bIdx q)) = fun ξ => pg (c.thE a) 3 (c.bIdx q) (c.bIdx q) *
      (inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE a) a (c.bIdx q) (c.zE a ξ) - ∑ t : Fin (c.bIdx q),
        if cls c.tMat c.tTr t = cls c.tMat c.tTr (c.bIdx q) then pg (c.thE a) 0 (c.bIdx q) t * sg (c.sE a ξ) 1 t
        else 0) := funext fun ξ => sg_dir_rec _ _ _ _ hqa _ ξ
  rw [hrec]
  refine IsDG.mul_const (IsDG.sub (c.isDG_inp_bwd hT hact hdact hl hq hqB hqa.le
    ((c.fIdx_lt_bIdx q).trans hqa) hda) (IsDG.sum _ fun (t : Fin (c.bIdx q)) _ => IsDG.ite _ fun hc =>
      IsDG.mul_const ?_ _)) _
  obtain ⟨q', hq', hN', hB'⟩ := c.bwd_of_cls_bwd hqN hqB hc
  have hlt : q' < q := c.lt_of_bIdx_lt_bIdx (hq' ▸ t.isLt)
  rw [hq']
  exact ih q' hlt (hlt.trans hq) hB' (hq' ▸ t.isLt |>.trans hqa)

/-- **Step 0: the Ż coefficients of a backward use vanish.** The covariance of a forward coordinate with the residual
    of δh2 is 0: the residual is ξ_d times a function of the forward coordinates (E ξ_d = 0). -/
private lemma zdot_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a q t : ℕ} (hq : q < c.P) (hqB : c.ex q < c.B) (hqa : c.bIdx q < a) (ht : t < c.bIdx q)
    (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.bIdx q)) : pg (c.thE a) 2 (c.bIdx q) t = 0 := by
  have hqN : q < c.N := by
    rw [c.N_eq_P hT]
    exact hq
  obtain ⟨r, hr⟩ := c.fwd_of_opp_bwd hqN hqB hc
  have hda : c.d < c.bIdx q := c.d_lt_bIdx q
  have hdt : c.d < t := hr ▸ c.d_lt_fIdx r
  rw [pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ (Nat.succ_le_of_lt hqa) 2 (Nat.lt_succ_self _)
    (ht.trans (Nat.lt_succ_self _))]
  show pg (growP (thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K (c.bIdx q)) _) 2
    (c.bIdx q) t = 0
  rw [GenX.pg_growP_new _ _ 2 (ht.trans (Nat.lt_succ_self _))]
  simp only [GenX.newRowStar, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
  split_ifs
  have hcoord : ∀ {F : (Fin (c.bIdx q) → ℝ) → ℝ}, IsDG (⟨c.d, hda⟩ : Fin (c.bIdx q)) F →
      ∫ ξ, GenX.aRow c.tMat c.tTr (c.thE (c.bIdx q)) (c.sE (c.bIdx q) ξ) (eg ξ) t * F ξ ∂stdPi (c.bIdx q) = 0 :=
    fun hF => by
      simp_rw [GenX.aRow_star, eg_apply _ ht]
      exact hF.integral_coord_mul fun h => by
        have := congrArg Fin.val h
        simp only at this
        omega
  rw [hcoord (c.isDG_inp_bwd hT hact hdact hl hq hqB le_rfl (c.fIdx_lt_bIdx q) hda), zero_sub, neg_eq_zero]
  refine Finset.sum_eq_zero fun u _ => ?_
  split_ifs with hu
  · obtain ⟨q', hq', hN', hB'⟩ := c.bwd_of_cls_bwd hqN hqB hu
    have hlt : q' < q := c.lt_of_bIdx_lt_bIdx (hq' ▸ u.isLt)
    rw [hcoord (F := fun ξ => sg (c.sE (c.bIdx q) ξ) 1 u) (by
      rw [hq']
      exact c.isDG_sg_bwd hT hact hdact hl hda q' (hlt.trans hq) hB' (hq' ▸ u.isLt)), mul_zero]
  · rfl

/-- **Step 0: the backward G-vars are linear in the backward coordinates** (the Ż terms vanish). -/
private lemma zE_bwd (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {a q : ℕ} (hq : q < c.P) (hqB : c.ex q < c.B) (hqa : c.bIdx q < a) (ξ : Fin a → ℝ) :
    c.zE a ξ ⟨c.bIdx q, hqa⟩ = ∑ i : Fin a, ecf c.tMat c.tTr (c.thE a) (c.bIdx q) i * ξ i := by
  have hqN : q < c.N := by
    rw [c.N_eq_P hT]
    exact hq
  have hθ1 : ∀ s t, pg (c.thE a) 1 s t = 0 := fun s t => pg_thetaStarG_one _ _ _ _ _ a s t
  unfold zE
  rw [zG_split (c.thE a) hθ1 hqa, dterm_zero _ _ fun s hs hcs t hts hct => ?_, add_zero]
  obtain ⟨q', rfl, hN', hB'⟩ := c.bwd_of_cls_bwd hqN hqB hcs
  have hle : q' ≤ q := by
    by_contra h
    have := c.bIdx_lt_bIdx (not_le.1 h)
    omega
  exact c.zdot_bwd hT hact hdact hl (hle.trans_lt hq) hB' (by omega) hts hct

end Dirs

/-! ### h1 as a form -/

/-- The input of example b as a coefficient vector on the Gaussian coordinates (0 beyond the first d). -/
private def Xv (c : Cfg) (a b : ℕ) : Fin a → ℝ := fun j => if j.val < c.d then c.X b j else 0

private lemma Xv_of_ge {a b : ℕ} {j : Fin a} (hj : c.d ≤ j.val) : c.Xv a b j = 0 := by
  simp [Xv, not_lt.2 hj]

private lemma sum_Xv {a : ℕ} (hda : c.d < a) (b : ℕ) (ξ : Fin a → ℝ) :
    ∑ j : Fin c.d, c.X b j * eg (c.zE a ξ) j = ∑ j : Fin a, c.Xv a b j * ξ j := by
  set g : ℕ → ℝ := fun j => (if j < c.d then c.X b j else 0) * eg ξ j with hg
  have hZ : ∀ j : ℕ, j < c.d → eg (c.zE a ξ) j = eg ξ j := fun j hj => by
    rw [eg_apply _ (hj.trans hda), eg_apply _ (hj.trans hda)]
    exact c.zE_col (a := a) (j := j) hj.le (hj.trans hda) ξ
  have h1 : ∑ j : Fin c.d, c.X b j * eg (c.zE a ξ) j = ∑ j ∈ Finset.range c.d, g j := by
    rw [← Fin.sum_univ_eq_sum_range g c.d]
    exact Finset.sum_congr rfl fun j _ => by simp [hg, hZ j j.isLt]
  have h2 : ∑ j : Fin a, c.Xv a b j * ξ j = ∑ j ∈ Finset.range a, g j := by
    rw [← Fin.sum_univ_eq_sum_range g a]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [hg, Xv, eg_apply ξ j.isLt]
  rw [h1, h2]
  refine Finset.sum_subset (Finset.range_mono hda.le) fun j _ hj => ?_
  have : ¬ j < c.d := by simpa using hj
  simp [hg, this]

private lemma o_lt_of_bS {s a : ℕ} (ha : c.bS (c.cut s) ≤ a) : c.d < a := by
  have := c.o_le_bS (c.cut s)
  unfold o at this
  omega

/-- The coefficient functions of h1_s as a form: the step relu'(h1_r) of the first step, weighted. -/
private def hform (c : Cfg) (a s r : ℕ) (ξ : Fin a → ℝ) : ℝ :=
  c.η * c.wt (c.ex r) * c.gram (c.ex r) (c.ex s) * heav (∑ j, c.Xv a (c.ex r) j * ξ j)

/-- The backward G-var of the sub-step r as a linear form of the Gaussian coordinates. -/
private def lform (c : Cfg) (a r : ℕ) (i : Fin a) : ℝ := ecf c.tMat c.tTr (c.thE a) (c.bIdx r) i

/-- **h1 of the last step is a form of the Gaussian coordinates**: the first layer, minus the batch gradient, whose
    backward G-vars are linear in the backward coordinates. -/
private lemma h1_form (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (ha : c.bS (c.cut s) ≤ a) (m : ℕ → ℝ) (ξ : Fin a → ℝ) :
    c.h1F (eg (c.zE a ξ)) m s = formF (Finset.range (c.cut s)) (c.Xv a (c.ex s)) (c.hform a s) (c.lform a) ξ := by
  unfold hform lform
  have hda := c.o_lt_of_bS ha
  rw [c.h1F_t1 hT hs, c.sum_Xv hda]
  have hsw : ∑ i : Fin a, formB (Finset.range (c.cut s)) (fun r ξ => c.η * c.wt (c.ex r) * c.gram (c.ex r) (c.ex s) *
      heav (∑ j, c.Xv a (c.ex r) j * ξ j)) (fun r i => ecf c.tMat c.tTr (c.thE a) (c.bIdx r) i) i ξ * ξ i
      = ∑ r ∈ Finset.range (c.cut s), c.η * c.wt (c.ex r) * c.gram (c.ex r) (c.ex s) *
        heav (∑ j, c.Xv a (c.ex r) j * ξ j) * ∑ i : Fin a, ecf c.tMat c.tTr (c.thE a) (c.bIdx r) i * ξ i := by
    unfold formB
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  unfold formF
  rw [hsw]
  congr 1
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun r hr => ?_
  have hr' := Finset.mem_range.1 hr
  by_cases hB : c.ex r < c.B
  · have hrP : r < c.P := c.lt_P_of_lt_cut hT hs hr'
    have hba : c.bIdx r < a := (c.bIdx_lt_bS hr').trans_le ha
    rw [hdact, c.sum_Xv hda, eg_apply _ hba, c.zE_bwd hT hact hdact hl hrP hB hba ξ]
    ring
  · rw [c.wt_of_ge (not_lt.1 hB)]
    simp

/-- The hypotheses of `stdPi_form_null` for h1_s. -/
private lemma h1_form_hyps {s a : ℕ} (hda : c.d < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) :
    (∃ j, c.Xv a (c.ex s) j ≠ 0) ∧ (∀ j : Fin a, c.d ≤ j.val → c.Xv a (c.ex s) j = 0) ∧
      (∀ r, Measurable (c.hform a s r)) ∧
      (∀ r ξ (i : Fin a) x, c.d ≤ i.val → c.hform a s r (Function.update ξ i x) = c.hform a s r ξ) ∧
      ∀ r (i : Fin a), i.val < c.d → c.lform a r i = 0 := by
  have hlin : ∀ r, Measurable fun ξ : Fin a → ℝ => ∑ j, c.Xv a (c.ex r) j * ξ j := fun r =>
    Finset.measurable_sum _ fun j _ => measurable_const.mul (measurable_pi_apply j)
  refine ⟨?_, fun j hj => c.Xv_of_ge hj, fun r => measurable_const.mul (PB.heav (hlin r)).1,
    fun r ξ i x hi => ?_, fun r i hi => c.ecf_lt_o _ (by unfold o; omega) (c.o_le_bIdx r)⟩
  · obtain ⟨j, hj⟩ := hX
    exact ⟨⟨j, j.isLt.trans hda⟩, by simpa [Xv] using hj⟩
  · unfold hform
    rw [lin_update_slope, c.Xv_of_ge hi, zero_mul, add_zero]

/-- **No atom of h1 after one step** (nonzero input). -/
private lemma null_h1_one (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (ha : c.bS (c.cut s) ≤ a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) (m : ℕ → ℝ) :
    stdPi a {ξ | c.h1F (eg (c.zE a ξ)) m s = 0} = 0 := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := c.h1_form_hyps (s := s) (c.o_lt_of_bS ha) hX
  have : {ξ : Fin a → ℝ | c.h1F (eg (c.zE a ξ)) m s = 0}
      = {ξ | formF (Finset.range (c.cut s)) (c.Xv a (c.ex s)) (c.hform a s) (c.lform a) ξ = 0} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, c.h1_form hT hact hdact hl hs ha m]
  rw [this]
  exact stdPi_form_null h1 h2 h3 h4 h5

/-- **h1 after one step is positive with positive probability** (nonzero input). -/
private lemma pos_h1_one (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (ha : c.bS (c.cut s) ≤ a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) (m : ℕ → ℝ) :
    stdPi a {ξ | 0 < c.h1F (eg (c.zE a ξ)) m s} ≠ 0 := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := c.h1_form_hyps (s := s) (c.o_lt_of_bS ha) hX
  have : {ξ : Fin a → ℝ | 0 < c.h1F (eg (c.zE a ξ)) m s}
      = {ξ | 0 < formF (Finset.range (c.cut s)) (c.Xv a (c.ex s)) (c.hform a s) (c.lform a) ξ} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, c.h1_form hT hact hdact hl hs ha m]
  rw [this]
  exact stdPi_form_pos h1 h2 h3 h4 h5

/-! ### h2 after one step -/

/-- The input of a forward use is relu of h1 (any parameters). -/
private lemma inp_fwd (hact : c.act = Ops.relu) (hdact : c.dact = heav) {s a : ℕ} (hs : s < c.nb) (hsa : c.fIdx s ≤ a)
    (θ : GenX.ParG a) (Z : Fin a → ℝ) :
    inpM (fun _ => 1) (pwFun c.tPhiE) θ a (c.fIdx s) Z
      = Ops.relu (c.h1F (eg Z) (eg (fun b : Fin (c.fIdx s) => pg θ 4 b b)) s) := by
  unfold inpM
  simp only [hsa, ↓reduceDIte]
  rw [pwFun_tPhiE hact hdact, c.tPhi_fIdx, hact, one_mul]
  congr 1
  refine c.h1F_congr_cut _ _ _ _ s hs (fun i hi => ?_) fun b _ => rfl
  exact eg_castLE hsa Z (hi.trans_le ((c.bS_le_bS (c.cut_le s)).trans (c.bS_le_fIdx s)))

private lemma bS_cut_le_fIdx (s : ℕ) : c.bS (c.cut s) ≤ c.fIdx s := (c.bS_le_bS (c.cut_le s)).trans (c.bS_le_fIdx s)

/-- **The Gram diagonal of the forward use of a sub-step is positive.** -/
private lemma gram_pos (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (hfa : c.fIdx s < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) :
    0 < GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thE a) (c.fIdx s) (c.fIdx s) := by
  have hφ := tPhiE_wf hl
  set f : (Fin a → ℝ) → ℝ := fun ξ => inpM (fun _ => 1) (pwFun c.tPhiE) (c.thE a) a (c.fIdx s) (c.zE a ξ) with hf
  have hfp : PB f := pb_inp_zG c.tMat c.tTr (fun _ => 1) hφ _ _
  have hint := hfp.integrable_mul hfp
  unfold GenX.gramG
  show 0 < ∫ ξ, f ξ * f ξ ∂(stdPi a)
  rw [integral_pos_iff_support_of_nonneg (fun ξ => mul_self_nonneg _) hint, pos_iff_ne_zero]
  refine fun h0 => c.pos_h1_one hT hact hdact hl hs (a := a) (c.bS_cut_le_fIdx s |>.trans hfa.le) hX
    (eg (fun b : Fin (c.fIdx s) => pg (c.thE a) 4 b b)) (measure_mono_null (fun ξ hξ => ?_) h0)
  have hξ' : 0 < c.h1F (eg (c.zE a ξ)) (eg (fun b : Fin (c.fIdx s) => pg (c.thE a) 4 b b)) s := hξ
  simp only [Function.mem_support, hf, c.inp_fwd hact hdact hs hfa.le, Ops.relu, ne_eq, mul_self_eq_zero]
  rw [max_eq_left hξ'.le]
  exact hξ'.ne'

/-- **The limit row of the forward use of a sub-step is nonzero** (nonzero input): its Gram diagonal is positive,
    so the Cholesky row has a nonzero entry. -/
private lemma row_ne (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (hfa : c.fIdx s < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) :
    ∃ i : Fin a, ecf c.tMat c.tTr (c.thE a) (c.fIdx s) i ≠ 0 := by
  have hφ := tPhiE_wf hl
  have hKk : c.fIdx s < c.K := c.fIdx_lt_K hs
  by_contra hall
  push Not at hall
  refine cholRec_diag_ne (cls c.tMat c.tTr) (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (c.thE a))
    (k := c.fIdx s) (fun t ht hc => ?_) (c.gram_pos hT hact hdact hl hs hfa hX) ?_
  · rw [← pg_star_chol_pw c.tMat c.tTr (fun _ => 1) hφ hfa ht.le]
    obtain ⟨r', rfl⟩ := c.cls_fwd hc
    rcases inv_or_zero hl hfa ht hKk (by rw [c.tMat_fIdx, c.tMat_fIdx]) with h | h
    · have := hall ⟨c.fIdx r', ht.trans hfa⟩
      simpa [ecf, ht, hc, h] using this
    · exact h
  · rw [← pg_star_chol_pw c.tMat c.tTr (fun _ => 1) hφ hfa le_rfl]
    have := hall ⟨c.fIdx s, hfa⟩
    simpa [ecf] using this

/-- **No atom of h2 after one step** (nonzero input): h2_s is a nonzero linear form plus ξ_d times a function that does
    not read ξ_d. -/
private lemma null_h2_one (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
    {s a : ℕ} (hs : s < c.nb) (hfa : c.fIdx s < a) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) (m : ℕ → ℝ) :
    stdPi a {ξ | c.h2F (eg (c.zE a ξ)) m s = 0} = 0 := by
  have hda : c.d < a := (c.d_lt_fIdx s).trans hfa
  set jd : Fin a := ⟨c.d, hda⟩ with hjd
  have hθ1 : ∀ s t, pg (c.thE a) 1 s t = 0 := fun s t => pg_thetaStarG_one _ _ _ _ _ a s t
  have hD : IsDG jd (fun ξ => dterm c.tMat c.tTr (c.thE a) (c.sE a ξ) (c.fIdx s)) := by
    refine isDG_dterm _ _ fun t ht hc => ?_
    obtain ⟨q, rfl, hqN, hqB⟩ := c.bwd_of_opp_fwd hc
    exact c.isDG_sg_bwd hT hact hdact hl hda q (by rw [← c.N_eq_P hT]; exact hqN) hqB (ht.trans hfa)
  obtain ⟨GD, hGD, hGDi, hGDe⟩ := hD
  have hsplit : ∀ ξ : Fin a → ℝ, eg (c.zE a ξ) (c.fIdx s)
      = ∑ i : Fin a, ecf c.tMat c.tTr (c.thE a) (c.fIdx s) i * ξ i + ξ jd * GD ξ := fun ξ => by
    rw [eg_apply _ hfa]
    unfold zE
    rw [zG_split (c.thE a) hθ1 hfa ξ, show dterm c.tMat c.tTr (c.thE a) (c.sE a ξ) (c.fIdx s) = ξ jd * GD ξ from hGDe ξ]
  set B : (Fin a → ℝ) → ℝ := fun ξ => GD ξ - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) *
      (m (c.pIdx r s) * (c.dl (c.ex r) (m (c.outIdx r)) * heav (eg (c.zE a ξ) (c.fIdx r)))) with hB
  have hr : ∀ r ∈ Finset.range (c.cut s), r < c.P ∧ c.fIdx r < a := fun r hr =>
    ⟨c.lt_P_of_lt_cut hT hs (Finset.mem_range.1 hr),
      (c.fIdx_lt_fIdx (c.lt_of_cut (Finset.mem_range.1 hr))).trans hfa⟩
  have hBm : Measurable B := by
    refine hGD.1.sub (measurable_const.mul (Finset.measurable_sum _ fun r _ => measurable_const.mul
      (measurable_const.mul (measurable_const.mul (PB.heav (c.pb_eg_zE hl (a := a) (i := c.fIdx r)).1).1))))
  have hBj : ∀ ξ x, B (Function.update ξ jd x) = B ξ := fun ξ x => by
    simp only [hB, hGDi]
    congr 2
    refine Finset.sum_congr rfl fun r hr' => ?_
    obtain ⟨hrP, hra⟩ := hr r hr'
    simp only [eg_apply _ hra, hjd, c.zE_fwd_ind hT hact hdact hl hrP hra hda]
  have hid : ∀ ξ : Fin a → ℝ, c.h2F (eg (c.zE a ξ)) m s
      = ∑ i : Fin a, ecf c.tMat c.tTr (c.thE a) (c.fIdx s) i * ξ i + ξ jd * B ξ := fun ξ => by
    rw [c.h2F_t1 hT hs, hsplit ξ, eg_apply _ hda]
    have : c.zE a ξ ⟨c.d, hda⟩ = ξ jd := c.zE_col (a := a) (j := c.d) le_rfl hda ξ
    rw [this]
    simp only [hB, hdact]
    rw [Finset.mul_sum, mul_sub, Finset.mul_sum, ← add_sub_assoc]
    congr 1
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun r _ => by ring
  have : {ξ : Fin a → ℝ | c.h2F (eg (c.zE a ξ)) m s = 0} =
      {ξ | ∑ i : Fin a, ecf c.tMat c.tTr (c.thE a) (c.fIdx s) i * ξ i + ξ jd * B ξ = 0} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, hid]
  rw [this]
  exact stdPi_lin_add_null (c.row_ne hT hact hdact hl hs hfa hX) jd
    (c.ecf_lt_o _ (show c.d < c.o by unfold o; omega) (c.o_le_fIdx s)) hBm hBj

section Final

variable (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))
include hT hact hdact hl

/-- **One step of the relu batch program has no atom at its kinks when every input is nonzero**, for any batch (repeated
    inputs, conflicting labels, vanishing ℓ'), evaluation inputs included, and no freshness hypothesis. -/
theorem kinksOK_one_step (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) :
    KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K :=
  kinksOK_of_atoms
    (fun hr ha _ => by
      simp only [eval_h1E_lpt hact hdact]
      exact c.null_h1_one hT hact hdact hl hr ha (hX _ (Nat.mod_lt _ c.P_pos)) _)
    (fun hr hfa _ => by
      simp only [eval_h2E_lpt hact hdact]
      exact c.null_h2_one hT hact hdact hl hr hfa (hX _ (Nat.mod_lt _ c.P_pos)) _)

end Final

end Rows

/-- **One training step of the relu batch program: `KinksOK` holds exactly when every input is nonzero.** For T = 1 the
    no-atom hypothesis of the piecewise master theorem needs only the nonzero-input condition of
    `not_kinksOK_of_zero_input`, whatever the batch (repeated or dependent inputs, conflicting labels, ℓ' vanishing). -/
theorem batch_relu_kinksOK_one_step {c : Cfg} (hT : c.T = 1) (hact : c.act = Ops.relu) (hdact : c.dact = heav)
    (hl : ∀ b, Lip (c.dl b)) :
    KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K ↔ ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0 :=
  ⟨fun hKO b hb => by
    by_contra h
    exact c.not_kinksOK_of_zero_input (by omega) hb (fun j => by
      by_contra hj
      exact h ⟨j, hj⟩) hKO,
   c.kinksOK_one_step hT hact hdact hl⟩

end Cfg

end TensorEngine.BatchLimit
