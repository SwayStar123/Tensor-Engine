/- The rows of the attention net at the limit: the frozen embedding columns are constants, the forward and backward
   rows evaluate to the executed ones, and the step-1 W_V outer function is the Adam update of the step-0 backward
   signal along the tokens (`Ostar_v1`). Its events at ξ are proportional across positions: G_q(κ y) = λ_q g(y)
   (`Ostar_prop`, from the reflection symmetry of the Gaussian row through `integral_proj_lin`). -/
import TensorEngine.Proofs.AdamNet.Piv
import TensorEngine.Proofs.AttentionAdam.NetDefs
import TensorEngine.Proofs.Blocks.GaussLin

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.AsNet

open AdamNet GenX AttnNet Ops

variable {S d : ℕ} {c : Cfg S d}

section Rows

variable (u z : ℕ → ℝ) (t : ℕ)

/-- The embedding columns are constants: zero gradient, so Adam never moves them. -/
lemma vparR_emb (a : Fin d) : (net c).vparR u z (.inl a) t = u ((net c).vslot (.inl a)) := by
  rw [Net.vparR_eq]
  have h0 : accUpd ((net c).acfg ((net c).veps (.inl a))) t ((net c).vOuterR u z (.inl a)) = 0 := by
    unfold accUpd
    refine sum_eq_zero fun s _ => ?_
    have : (fun r : Fin (s + 1) => (net c).vOuterR u z (.inl a) r) = fun _ => 0 := funext fun r =>
      sum_eq_zero fun p _ => (show Fin 0 from p).elim0
    rw [this]
    exact AdamMlp.adS_zero_hist _ _
  rw [h0, mul_zero, sub_zero]
  rfl

lemma reR_Hs (p : Fin S) : (net c).reR u z t (Hs c p) = ∑ a, c.x p a * u ((net c).vslot (.inl a)) := by
  unfold Hs
  rw [Net.reR_sum]
  refine sum_congr rfl fun a _ => ?_
  simp only [RE.smul, Net.reR_lip, Net.reR_vpar, vparR_emb]

/-- The tokens are the same at every step. -/
lemma reR_Hs_static (p : Fin S) : (net c).reR u z t (Hs c p) = (net c).reR u z 0 (Hs c p) := by
  rw [reR_Hs, reR_Hs]

lemma reR_A (p : Fin S) : (net c).reR u z t (.row (.A p)) =
    ∑ q, causalSoftmaxRow p (fun k => (net c).momR z t (.s p k)) q * (net c).reR u z t (.row (.v q)) := by
  rw [Net.reR_row_row u z t (net_wf) (b := .A p) (e := .sum fun q => wP p q (.row (.v q))) rfl, Net.reR_sum]
  rfl

lemma reR_bA (p : Fin S) : (net c).reR u z t (.row (.bA p)) =
    c.dl p ((net c).momR z t (.f p)) * (net c).reR u z t (.row .bO) := by
  rw [Net.reR_row_row u z t (net_wf) (b := .bA p)
    (e := .scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.row .bO)) rfl, Net.reR_scl]

lemma reR_bV (q : Fin S) : (net c).reR u z t (.row (.bV q)) =
    ∑ p, causalSoftmaxRow p (fun k => (net c).momR z t (.s p k)) q * (net c).reR u z t (.row (.bA p)) := by
  rw [Net.reR_row_row u z t (net_wf) (b := .bV q) (e := .sum fun p => wP p q (.row (.bA p))) rfl, Net.reR_sum]
  rfl

end Rows

section Limit

variable (T : ℕ)

/-- The step-0 W_Oᵀ row at the limit is its G-var (its event is zero). -/
lemma reR_bO0 (u m : ℕ → ℝ) :
    (net c).reR u ((net c).idealZ ((net c).Ostar T) u m) 0 (.row .bO) = u ((net c).slot .bO 0) := by
  rw [Net.reR_row_bwd (net := net c) u _ 0 (b := .bO) (k := 3) (e := .vpar rdV) rfl,
    Net.idealZ_use_zero net_wf u m (b := .bO) (k := 3) (e := .vpar rdV) (Or.inr rfl), mul_zero, sub_zero]

/-- κ_q = Σ_p P_pq ℓ_p' at the step-0 moments m: the step-0 backward signal into W_V at q is κ_q times the step-0
    W_Oᵀ row. -/
def kap (c : Cfg S d) (m : ℕ → ℝ) (q : Fin S) : ℝ :=
  ∑ p, causalSoftmaxRow p (fun k => (net c).momR m 0 (.s p k)) q * c.dl p ((net c).momR m 0 (.f p))

/-- The own factors of the step-1 W_V use are the step-0 backward signals κ_p y, y the step-0 W_Oᵀ row. -/
lemma ownRow_v1 (q : Fin S) (u m : ℕ → ℝ) (cc : Fin (1 * (net c).oP 2)) :
    (net c).ownRow 2 false (Hs c q) 1 u ((net c).idealZ ((net c).Ostar T) u m) cc =
      kap c m (finProdFinEquiv.symm cc).2 * u ((net c).slot .bO 0) := by
  rw [Net.ownRow_apply]
  have h0 : ((finProdFinEquiv.symm cc).1 : ℕ) = 0 := by
    have := (finProdFinEquiv.symm cc).1.isLt
    omega
  simp only [Bool.false_eq_true, ↓reduceIte, h0]
  show (net c).reR u _ 0 (.row (.bV _)) = _
  rw [reR_bV (c := c) (q := (finProdFinEquiv.symm cc).2)]
  unfold kap
  rw [sum_mul]
  refine sum_congr rfl fun p _ => ?_
  rw [reR_bA, reR_bO0]
  simp only [Net.momR_idealZ, mul_assoc]

/-- The limit token H_p at the Gaussian row: its embedding coordinates. -/
def tokLim (c : Cfg S d) (T : ℕ) (p : Fin S) (ξ : Fin ((net c).K T) → ℝ) : ℝ :=
  ∑ a, c.x p a * ξ ⟨(net c).vslot (.inl a), Net.vslot_lt_K T _⟩

/-- **The step-1 W_V outer function**: the Adam update of the history x_p H_p times H_q, averaged over the limit row. -/
lemma Ostar_v1 (q : Fin S) (x : Fin (1 * (net c).oP 2) → ℝ) :
    (net c).Ostar T (.v q) 2 1 x = ∫ ξ, AdamMlp.adS c.adam
      (fun _ : Fin 1 => ∑ p : Fin S, x (finProdFinEquiv (0, p)) * tokLim c T p ξ) * tokLim c T q ξ
      ∂(stdPi ((net c).K T)) := by
  rw [Net.consistent_star T net_wf (.v q) 2 (Hs c q) false (Or.inl ⟨rfl, rfl⟩) 1 x]
  unfold Net.Form Outer.outerLim
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [Net.oQ, accUpd, Fin.sum_univ_one, Net.oRow_iC, Net.oRow_iB, Net.iA, Net.pad_own]
  have hH : ∀ (t : ℕ) (p : Fin S), (net c).reR ((net c).uStar T ((net c).Ostar T) ξ)
      ((net c).zStar T ((net c).Ostar T) ξ) t (Hs c p) = tokLim c T p ξ := fun t p => by
    exact (reR_Hs _ _ t p).trans (sum_congr rfl fun a _ => by rw [Net.uStar_vslot])
  rw [hH 1 q]
  refine congrArg (· * tokLim c T q ξ) (congrArg (AdamMlp.adS c.adam) (funext fun r => ?_))
  have hr : (r : ℕ) = 0 := by
    have := r.2
    omega
  simp only [hr, Nat.zero_lt_one, ↓reduceDIte, Bool.false_eq_true, ↓reduceIte]
  refine sum_congr rfl fun (p : Fin S) _ => ?_
  exact congrArg _ (hH 0 p)

/-! ### The step-1 W_V events are proportional across positions -/

/-- The token coefficients of Σ_p κ_p H_p on the embedding coordinates. -/
def kTok (c : Cfg S d) (κ : Fin S → ℝ) (b : Fin d) : ℝ := ∑ p, κ p * c.x p b

/-- λ_q = ⟨x_q, k⟩/‖k‖²: the regression coefficient of H_q on the direction k = Σ_p κ_p x_p. -/
def lam (c : Cfg S d) (κ : Fin S → ℝ) (q : Fin S) : ℝ :=
  (∑ b, c.x q b * kTok c κ b) / ∑ b, kTok c κ b * kTok c κ b

/-- Σ_p κ_p H_p on the Gaussian row. -/
def cLim (c : Cfg S d) (T : ℕ) (κ : Fin S → ℝ) (ξ : Fin ((net c).K T) → ℝ) : ℝ :=
  ∑ b, kTok c κ b * ξ ⟨(net c).vslot (.inl b), Net.vslot_lt_K T _⟩

/-- g(y) = E[adS(y c) c], c = Σ_p κ_p H_p. -/
def gStep (c : Cfg S d) (T : ℕ) (κ : Fin S → ℝ) (y : ℝ) : ℝ :=
  ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * cLim c T κ ξ) * cLim c T κ ξ ∂(stdPi ((net c).K T))

lemma sum_tokLim (κ : Fin S → ℝ) (y : ℝ) (ξ : Fin ((net c).K T) → ℝ) :
    ∑ p, κ p * y * tokLim c T p ξ = y * cLim c T κ ξ := by
  simp only [tokLim, cLim, kTok, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun b _ => sum_congr rfl fun p _ => by ring

/-- x_q − λ_q k ⊥ k. -/
lemma kTok_perp (κ : Fin S → ℝ) (q : Fin S) : ∑ b, kTok c κ b * (c.x q b - lam c κ q * kTok c κ b) = 0 := by
  simp only [mul_sub, sum_sub_distrib]
  by_cases h0 : ∑ b, kTok c κ b * kTok c κ b = 0
  · have hk : ∀ b, kTok c κ b = 0 := fun b =>
      mul_self_eq_zero.1 ((sum_eq_zero_iff_of_nonneg fun b _ => mul_self_nonneg (kTok c κ b)).1 h0 b (mem_univ _))
    simp [hk]
  · have h2 : ∑ b, kTok c κ b * (lam c κ q * kTok c κ b) = ∑ b, c.x q b * kTok c κ b := by
      rw [show ∑ b, kTok c κ b * (lam c κ q * kTok c κ b) = lam c κ q * ∑ b, kTok c κ b * kTok c κ b from by
        rw [mul_sum]
        exact sum_congr rfl fun _ _ => by ring]
      exact div_mul_cancel₀ _ h0
    rw [h2, sub_eq_zero]
    exact sum_congr rfl fun _ _ => mul_comm _ _

lemma plx_lin (v : Fin d → ℝ) :
    Plx fun ξ : Fin ((net c).K T) → ℝ => ∑ b, v b * ξ ⟨(net c).vslot (.inl b), Net.vslot_lt_K T _⟩ :=
  LocPL.finset_sum (F := fun b _ ξ => v b * ξ ⟨_, Net.vslot_lt_K T _⟩) _ fun _ _ =>
    (plx_const _).mul (plx_coord _)

lemma emb_inj :
    Function.Injective fun b : Fin d => (⟨(net c).vslot (.inl b), Net.vslot_lt_K T _⟩ : Fin ((net c).K T)) :=
  fun b b' h => by
    have := Fin.mk.inj h
    exact Sum.inl_injective ((Fintype.equivFin (Fin d ⊕ Unit)).injective (Fin.ext this))

/-- **The step-1 W_V events are proportional across positions**: G_q(κ y) = λ_q g(y), the events of the update of the
    backward signal κ y along the tokens. -/
lemma Ostar_prop (hc : Reg c) (κ : Fin S → ℝ) (q : Fin S) (y : ℝ) :
    (net c).Ostar T (.v q) 2 1 (fun cc => κ (finProdFinEquiv.symm cc).2 * y) = lam c κ q * gStep c T κ y := by
  rw [Ostar_v1]
  simp only [Equiv.symm_apply_apply, sum_tokLim]
  obtain ⟨L, hL⟩ := AdamMlp.adS_plip hc.β₂pos hc.β₂lt hc.εpos 1
  have := integral_proj_lin (emb_inj (c := c) (T := T)) ![kTok c κ] (fun v => AdamMlp.adS c.adam (fun _ : Fin 1 =>
      y * v 0))
    (hL.continuous.comp (continuous_pi fun _ => continuous_const.mul (continuous_apply 0))).measurable
    (LocPL.comp_pl hL (F := fun _ _ ξ => y * ∑ b, kTok c κ b * ξ ⟨(net c).vslot (.inl b), Net.vslot_lt_K T _⟩)
      fun _ => (plx_const _).mul (plx_lin T _)) (lam c κ q) (v := kTok c κ) (w := c.x q) fun i => by
      fin_cases i
      exact kTok_perp κ q
  simpa [gStep, cLim, tokLim] using this

/-! ### The limit inputs of the W_O uses at a stage -/

section Stage

variable {T} {u : ℕ} (ξ : Fin u → ℝ)

lemma momR_stage (M U : ℕ → ℝ) (t : ℕ) (p q : Fin S) :
    (net c).momR ((net c).idealZ ((net c).Ostar T) U M) t (.s p q) = M ((net c).slot (.s p q) t) := by
  rw [Net.momR_idealZ]
  rfl

lemma rk_v_Y (r q : Fin S) : (net c).N.rk (.v r) < (net c).N.rk (.Y q) := by
  simp [net, AttnNet.Numbering.ofKey, Tg.rk]

/-- The limit input of the step-0 W_O use at q at stage u: A_0q = Σ_r P_0qr V_0r. -/
lemma inp_Y0 (q : Fin S) (hs : (net c).slot (.Y q) 0 ≤ u) :
    ((net c).limP T).pInp u ((net c).slot (.Y q) 0) ξ = ∑ r, causalSoftmaxRow q
      (fun k => ((net c).limP T).pMom u ((net c).slot (.s q k) 0)) r * ((net c).limP T).pRow u ξ ((net c).slot (.v r) 0) := by
  rw [Net.inpM_stage net_wf hs, Net.phiR_fwd (net := net c) (a := .Y q) (k := 3) (e := .row (.A q)) rfl,
      reR_A]
  refine sum_congr rfl fun r _ => ?_
  rw [Net.reR_row_fwd _ _ 0 (b := .v r) (k := 2) (e := Hs c r) rfl,
    Net.idealZ_use_zero net_wf _ _ (b := .v r) (k := 2) (e := Hs c r) (Or.inl rfl), mul_zero, sub_zero]
  simp only [momR_stage]

/-- The limit input of the step-1 W_O use at q at stage u: A_1q = Σ_r P_1qr (V_0r − η λ_r g(y)), the W_V events
    G_r(κ y) = λ_r g(y) of the step-0 backward signal. -/
lemma inp_Y1 (hc : Reg c) (hφ : JointPL ((net c).idealPhi ((net c).Ostar T))) (q : Fin S)
    (hs : (net c).slot (.Y q) 1 ≤ u) (huK : u ≤ (net c).K T) :
    ((net c).limP T).pInp u ((net c).slot (.Y q) 1) ξ = ∑ r, causalSoftmaxRow q
      (fun k => ((net c).limP T).pMom u ((net c).slot (.s q k) 1)) r *
        (((net c).limP T).pRow u ξ ((net c).slot (.v r) 0) - c.adam.η * (lam c (kap c (((net c).limP T).pMom u)) r *
          gStep c T (kap c (((net c).limP T).pMom u)) (((net c).limP T).pRow u ξ ((net c).slot .bO 0)))) := by
  rw [Net.inpM_stage net_wf hs, Net.phiR_fwd (net := net c) (a := .Y q) (k := 3) (e := .row (.A q)) rfl,
      reR_A]
  refine sum_congr rfl fun r _ => ?_
  have hv : (net c).slot (.v r) 1 < u := lt_of_lt_of_le (Net.slot_lt_slot_rk (rk_v_Y r q) 1) hs
  rw [Net.reR_row_fwd _ _ 1 (b := .v r) (k := 2) (e := Hs c r) rfl,
    Net.idealZ_fwd _ _ _ 1 (b := .v r) (k := 2) (e := Hs c r) rfl,
    Net.pRow_repeat net_wf hφ (a := .v r) (k := 2) (e := Hs c r) rfl (fun u z => reR_Hs_static u z 1 r) hv huK ξ]
  simp only [momR_stage]
  rw [show (net c).ownRow 2 false (Hs c r) 1 _ _ = fun cc => kap c _ (finProdFinEquiv.symm cc).2 * _ from
    funext (ownRow_v1 T r _ _)]
  exact congrArg (fun x => causalSoftmaxRow q (fun k => ((net c).limP T).pMom u ((net c).slot (.s q k) 1)) r *
    (((net c).limP T).pRow u ξ ((net c).slot (.v r) 0) - (net c).mlr 2 * x))
    (Ostar_prop T hc (kap c (((net c).limP T).pMom u)) r (((net c).limP T).pRow u ξ ((net c).slot .bO 0)))

end Stage

end Limit

/-! ### Classes of the W_O uses -/

lemma cls_Y (T : ℕ) (q q' : Fin S) (t t' : ℕ) :
    cls ((net c).pMat T) (net c).pTr ((net c).slot (.Y q) t) = cls ((net c).pMat T)
        (net c).pTr ((net c).slot (.Y q') t') :=
  (cls_eq_iff _ _).2 ⟨by rw [Net.pMat_fwd T (net := net c) (a := .Y q) (k := 3) (e := .row (.A q)) rfl,
      Net.pMat_fwd T (net := net c) (a := .Y q') (k := 3) (e := .row (.A q')) rfl],
    by rw [Net.pTr_fwd (net := net c) (a := .Y q) (k := 3) (e := .row (.A q)) rfl,
      Net.pTr_fwd (net := net c) (a := .Y q') (k := 3) (e := .row (.A q')) rfl]⟩

/-- The instructions of the class opposite to a W_O forward use are its transposed uses: W_Oᵀ on the readout. -/
lemma opp_Y (T : ℕ) (p : Fin S) (t : ℕ) {s : ℕ}
    (h : cls ((net c).pMat T) (net c).pTr s = oppClass ((net c).pMat T) (net c).pTr ((net c).slot (.Y p) t)) :
    ∃ r, s = (net c).slot .bO r := by
  obtain ⟨-, htr⟩ := (cls_eq_opp_iff _ _).1 h
  rw [Net.pTr_fwd (net := net c) (a := .Y p) (k := 3) (e := .row (.A p)) rfl] at htr
  rcases hl : (net c).lab s with _ | ⟨a, r⟩
  · simp [Net.pTr, hl] at htr
  · cases a
    case bO => exact ⟨r, (Net.slot_of_lab hl).symm⟩
    all_goals
      simp only [Net.pTr, hl] at htr
      simp [net, ins] at htr

end TensorEngine.Programs.AttentionAdam.AsNet
