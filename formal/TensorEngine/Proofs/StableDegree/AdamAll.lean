/- The executed Adam network, every degree, under a pivot hypothesis (round 4).

   Degree p holds iff the (p+1)-th powers of the executed rows are empirically uniformly integrable
   (`adam_net_avg_degree`); a bounded 2(p+1)-th empirical moment of the selected rows suffices (`mom_sel_bdd`). Every
   selected quantity except h2_t is dominated by a loss scalar times the Gaussian first two G-vars
   (`mom_netQ_bdd`, `AdamFree.lean`). h2_t = g^(fI t) − η yF_t, with |yF_t| ≤ t B ‖act‖, so it needs the moments of the
   forward G-var g^(fI t) = W_0 x1_t/√n (`mom_h2_bdd`): in the exact resampling law of the executed program
   (`GenX.resampleGen_law`, `meas_Xexec`) g^(fI t) is a bounded combination of iid Gaussian columns and of the
   Gram-Schmidt directions of the earlier TRANSPOSED uses bI s, s < t (`gvar_mom_bdd`), whose moments are bounded when
   the inverse empirical pivots are (`gsDir_mom_bdd`). The executed pivots converge to the limit pivots
   (`empGram_cvp`, `cholRec_cvp`), so a nonzero limit pivot gives a bounded inverse (`inv_pivot_bI_bdd`).
   The nonzero-pivot hypothesis is a proof device, not known to be necessary. `Reg` bounds act, so relu, SiLU and
   GELU are outside regardless; the pivots are nonzero for an injective act with act' ≠ 0 and nonconstant, ℓ' ≠ 0
   (`adam_net_avg_all_degrees_class`; tanh, `adam_tanh_all_degrees`). The pivot-free statement is open only for bounded
   acts that are non-injective or whose act' has zeros; its missing lemma is `adam_fwd_gvar_mom` (moments of g^(fI t)
   without bounded inverse pivots). -/
import TensorEngine.Proofs.Programs.Adam.Meas
import TensorEngine.Proofs.Programs.Adam.TanhAdam
import TensorEngine.Proofs.StableDegree.Adam
import TensorEngine.Proofs.StableDegree.AdamFree
import TensorEngine.Proofs.StableDegree.Moments.GVar

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

open AdamMlp GenX
open Limits (PseudoLipschitz)

/-! ### The executed Gram matrix converges to the limit Gram matrix -/

section Gram

variable {c : Cfg} {T : ℕ}

/-- The inputs of the executed program at an instruction are phiRow of the executed rows and events. -/
lemma xin_aG {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) {a : ℕ} (ha : a ≤ K T) (j : Fin n) :
    GenX.xin (Xexec c) (aG c T Ws) a j = phiRow c a (aA c T Ws j) (aZ c T Ws j) := by
  rw [xin_gvarsT_stage (aMat T) aTr (Xexec c) le_rfl ha Ws]
  exact xin_Xexec c T Ws ha j

/-- The input of instruction a at the limit row map is phiRow of the limit row and events. -/
lemma inpM_star (Fs Gs : OuterFns) {a : ℕ} (ha : a ≤ K T) (ξ : Fin (K T) → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs (K T)) (K T) a
      (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T) (pTh c T Fs Gs (K T)) ξ)
      = phiRow c a (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) := by
  unfold GenX.inpM
  rw [dite_eq_left ha, one_mul]
  refine phiRow_congr a _ _ _ _ (fun i hi => eg_castLE' ha _ hi) (fun e he => ?_)
  refine idealZ_congr Fs Gs _ _ _ _ e (fun b hb => eg_castLE' ha _ (by omega)) (fun b hb => ?_)
  exact AdamMlp.eg_fin (fun c' => GenX.pg (thStar c T Fs Gs) 4 c' c') (show b < a by omega)

/-- **The limit Gram matrix at stage k is E phiRow_a phiRow_b under the limit rows** (stage invariance of the Gram
    matrix). -/
lemma gramG_ideal_eq (hc : Reg c) {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs) {k a b : ℕ}
    (hk : k ≤ K T) (ha : a ≤ k) (hb : b ≤ k) :
    GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) k (pTh c T Fs Gs k) a b
      = ∫ ξ, phiRow c a (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
          * phiRow c b (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) ∂(stdPi (K T)) := by
  rw [← GenX.gramGM_stage (aMat T) aTr (fun _ => 1) (GenX.GramCont.of_jointPL (jointPL_idealPhi hc hF hG)) hk ha hb]
  unfold GenX.gramG
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  beta_reduce
  rw [inpM_star Fs Gs (ha.trans hk), inpM_star Fs Gs (hb.trans hk)]

/-- u ↦ (u 0) (u 1) is pseudo-Lipschitz of degree 1. -/
lemma pseudoLipschitz_mul_coords : PseudoLipschitz (fun v : Fin 2 → ℝ => v 0 * v 1) 1 1 := by
  intro u u'
  have h0 : |u 0 - u' 0| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') 0
  have h1 : |u 1 - u' 1| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') 1
  have hu0 : |u 0| ≤ ‖u‖ := by simpa using norm_le_pi_norm u 0
  have hu1' : |u' 1| ≤ ‖u'‖ := by simpa using norm_le_pi_norm u' 1
  have e : u 0 * u 1 - u' 0 * u' 1 = u 0 * (u 1 - u' 1) + (u 0 - u' 0) * u' 1 := by ring
  have hd := norm_nonneg (u - u')
  calc |u 0 * u 1 - u' 0 * u' 1| = |u 0 * (u 1 - u' 1) + (u 0 - u' 0) * u' 1| := by rw [e]
    _ ≤ |u 0| * |u 1 - u' 1| + |u 0 - u' 0| * |u' 1| := by
        rw [← abs_mul, ← abs_mul]
        exact abs_add_le _ _
    _ ≤ ‖u‖ * ‖u - u'‖ + ‖u - u'‖ * ‖u'‖ :=
        add_le_add (mul_le_mul hu0 h1 (abs_nonneg _) (norm_nonneg _))
          (mul_le_mul h0 hu1' (abs_nonneg _) hd)
    _ ≤ 1 * (1 + ‖u‖ + ‖u'‖) ^ 1 * ‖u - u'‖ := by
        nlinarith [norm_nonneg u, norm_nonneg u']

variable (hc : Reg c)
include hc

/-- Every input phiRow of the program is close, in mean square, to its ideal value. -/
lemma closeQ_phiRow {k : ℕ} (hk : k ≤ K T) : CQ c T (Fstar c T) (Gstar c T) (phiRow c k) := by
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · have : phiRow c k = fun u z => x1 c u z ((k - 2) / 3) := funext₂ fun u z => ite_eq_left h0
    rw [this]
    exact trained_close hc.pwHyp (consistent_star c T) (t := (k - 2) / 3) (by unfold K at hk; omega) 1
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · have : phiRow c k = fun u z => dd c u z ((k - 2) / 3) := funext₂ fun u z => by
      unfold phiRow
      rw [ite_eq_right h0, ite_eq_left h2]
    rw [this]
    exact trained_close hc.pwHyp (consistent_star c T) (t := (k - 2) / 3) (by unfold K at hk; omega) 4
  · have : phiRow c k = fun _ _ => 1 := funext₂ fun u z => by
      unfold phiRow
      rw [ite_eq_right h0, ite_eq_right h2]
    rw [this]
    exact GenX.rowClose_const 1

lemma genPW_phiRow {k : ℕ} (hk : k ≤ K T) : GenPW c T (Fstar c T) (Gstar c T) (phiRow c k) := by
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · have : phiRow c k = fun u z => x1 c u z ((k - 2) / 3) := funext₂ fun u z => ite_eq_left h0
    rw [this]
    exact genPW_x1 hc.pwHyp (by unfold K at hk; omega)
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · have : phiRow c k = fun u z => dd c u z ((k - 2) / 3) := funext₂ fun u z => by
      unfold phiRow
      rw [ite_eq_right h0, ite_eq_left h2]
    rw [this]
    exact genPW_dd hc.pwHyp (by unfold K at hk; omega)
  · have : phiRow c k = fun _ _ => 1 := funext₂ fun u z => by
      unfold phiRow
      rw [ite_eq_right h0, ite_eq_right h2]
    rw [this]
    exact NonSmooth.PW.const 1

/-- **The empirical Gram matrix of the executed inputs converges in probability to the limit Gram matrix.** -/
theorem empGram_cvp (a b : ℕ) :
    CvP (matsLaw (K T + 1)) (fun _ Ws => GenX.empGram (Xexec c) (aG c T Ws) a b)
      (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T)) (K T)
        (pTh c T (Fstar c T) (Gstar c T) (K T)) a b) := by
  by_cases hab : a ≤ K T ∧ b ≤ K T
  · obtain ⟨ha, hb⟩ := hab
    have H := hc.pwHyp (T := T)
    have h := (rowsLLN H).avg_transfer (D := 2) (q := ![phiRow c a, phiRow c b])
      (fun d => by fin_cases d; exacts [genPW_phiRow hc ha, genPW_phiRow hc hb])
      (fun d => by fin_cases d; exacts [closeQ_phiRow hc ha, closeQ_phiRow hc hb])
      (f := fun v : Fin 2 → ℝ => v 0 * v 1) pseudoLipschitz_mul_coords
    have hfun : (fun (n : ℕ) (Ws : Idx (K T + 1) n → ℝ) => GenX.empGram (Xexec c) (aG c T Ws) a b)
        = fun (n : ℕ) (Ws : Idx (K T + 1) n → ℝ) => (∑ i, (fun v : Fin 2 → ℝ => v 0 * v 1) fun d => ![phiRow c a, phiRow c b] d
            (aA c T Ws i) (aZ c T Ws i)) / (n : ℝ) := by
      funext n Ws
      unfold GenX.empGram ip
      simp only [xin_aG Ws ha, xin_aG Ws hb]
      rfl
    rw [hfun]
    refine CvP.congr_lim ?_ h
    rw [gramG_ideal_eq hc H.hF H.hG (k := K T) le_rfl ha hb]
    rfl
  · have h0 : GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T)) (K T)
        (pTh c T (Fstar c T) (Gstar c T) (K T)) a b = 0 := by
      unfold GenX.gramG GenX.inpM
      rw [not_and_or] at hab
      rcases hab with h | h
      · simp [dite_eq_right h]
      · simp [dite_eq_right h]
    rw [h0]
    refine CvP.congr (fun n Ws => ?_) (CvP.const 0)
    unfold GenX.empGram
    rcases not_and_or.1 hab with h | h
    · rw [show GenX.xin (Xexec c) (aG c T Ws) a = 0 by unfold GenX.xin; rw [dite_eq_right h], ip_zero_left]
    · rw [show GenX.xin (Xexec c) (aG c T Ws) b = 0 by unfold GenX.xin; rw [dite_eq_right h], ip_zero_right]

end Gram


/-! ### The inverse pivots of the transposed uses are bounded in probability -/

section Pivots

variable {c : Cfg} {T : ℕ}

/-- The instructions of the class of a transposed use bI s up to bI s are the transposed uses bI r, r ≤ s. -/
lemma cls_bI_le {u s : ℕ} (hu : u ≤ bI s) (hs : s < T) (h : cls (aMat T) aTr u = cls (aMat T) aTr (bI s)) :
    ∃ r ≤ s, u = bI r := by
  have h2 := piv_cls_bI T (lt_of_le_of_lt hu (bI_lt_K hs)) h
  refine ⟨(u - 4) / 3, ?_, ?_⟩ <;> unfold bI at * <;> omega

/-- The instructions before a forward use fI t in the opposite class are the transposed uses bI s, s < t. -/
lemma cls_opp_fI {u t : ℕ} (hu : u < fI t) (ht : t ≤ T)
    (h : cls (aMat T) aTr u = oppClass (aMat T) aTr (fI t)) : ∃ s < t, u = bI s := by
  have hopp : oppClass (aMat T) aTr (fI t) = cls (aMat T) aTr (bI 0) := by
    simp only [oppClass, cls, aTr_fI, aTr_bI, aMat_fI, aMat_bI, Bool.false_eq_true, ite_false, ite_true, bClass]
  have h2 := piv_cls_bI T (lt_of_lt_of_le hu (fI_lt_K ht).le) (hopp ▸ h)
  refine ⟨(u - 4) / 3, ?_, ?_⟩
  · unfold fI at hu
    omega
  · unfold bI
    omega

/-- The limit pivot of bI r from the top-stage Gram matrix is the one at stage bI r. -/
lemma pivot_stage (hc : Reg c) {r : ℕ} (hr : r < T) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T)) (K T)
        (pTh c T (Fstar c T) (Gstar c T) (K T))) (bI r) (bI r)
      = cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T)) (bI r)
        (pTh c T (Fstar c T) (Gstar c T) (bI r))) (bI r) (bI r) :=
  cholRec_congr (cls (aMat T) aTr) (bI r) (fun _ _ ha hb =>
    GenX.gramGM_stage (aMat T) aTr (fun _ => 1) (GenX.GramCont.of_jointPL (jointPL_idealPhi hc (hc.pwHyp (T := T)).hF (hc.pwHyp (T := T)).hG))
      (bI_lt_K hr).le ha hb) (bI r)

/-- **The executed pivot of the transposed use bI s has a bounded inverse**, when the limit pivots of the transposed
    uses up to bI s are nonzero. -/
theorem inv_pivot_bI_bdd (hc : Reg c) {s : ℕ} (hs : s < T)
    (hpiv : ∀ r ≤ s, cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1)
        (idealPhi c (Fstar c T) (Gstar c T)) (bI r) (pTh c T (Fstar c T) (Gstar c T) (bI r))) (bI r) (bI r) ≠ 0) :
    Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) =>
      (gsNrm (cls (aMat T) aTr) (GenX.xin (Xexec c) (aG c T Ws)) (bI s))⁻¹ := by
  have hlim := cholRec_cvp (cls (aMat T) aTr) (μ := fun n => matsLaw (K T + 1) n)
    (fun n Ws => GenX.empGram (Xexec c) (aG c T Ws))
    (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T)) (K T)
      (pTh c T (Fstar c T) (Gstar c T) (K T))) (fun a b => empGram_cvp hc a b) (bI s)
    (fun u hu hcl => by
      obtain ⟨r, hr, rfl⟩ := cls_bI_le hu.le hs hcl
      have hrs : r < s := by
        unfold bI at hu
        omega
      rw [pivot_stage hc (hrs.trans hs)]
      exact hpiv r hrs.le) (bI s)
  have hP : CvP (matsLaw (K T + 1)) (fun n Ws => gsNrm (cls (aMat T) aTr) (GenX.xin (Xexec c) (aG c T Ws))
      (bI s)) (cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1)
        (idealPhi c (Fstar c T) (Gstar c T)) (K T) (pTh c T (Fstar c T) (Gstar c T) (K T))) (bI s) (bI s)) :=
    CvP.congr (fun n Ws => ((gs_chol (cls (aMat T) aTr) (GenX.xin (Xexec c) (aG c T Ws)) (bI s)).2).symm) hlim
  have hne := hpiv s le_rfl
  rw [← pivot_stage hc hs] at hne
  exact Stab.bddInProb_of_tendsto _ fun ε hε => (hP.comp (fun x => x⁻¹) (continuousAt_inv₀ hne)) ε hε

end Pivots


/-! ### Bounded moments of the executed rows -/

section Moments

variable {c : Cfg} {T : ℕ}

/-- **Every selected quantity except h2_t has bounded empirical moments of every order.** -/
lemma mom_netQ_bdd (hc : Reg c) {k : Fin 5} (hk : k ≠ 2) {t : ℕ} (ht : t ≤ T) {q : ℕ} (hq : 1 ≤ q) :
    Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) => mom q fun i => netQ c T Ws k t i := by
  have h := bddInProb_mom_of_tailUI
    (tailUI_netQ_ne_h2 hc (D := 1) (fun _ => (k, t)) (fun _ => ht) (fun _ => hk) (q - 1)) 0
  rwa [Nat.sub_add_cancel hq] at h

/-- The input of the forward use at step t. -/
lemma xin_fI {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) {t : ℕ} (ht : t ≤ T) (j : Fin n) :
    GenX.xin (Xexec c) (aG c T Ws) (fI t) j = x1 c (aA c T Ws j) (aZ c T Ws j) t := by
  rw [xin_aG Ws (fI_lt_K ht).le, phiRow_fI]

/-- The input of the transposed use at step t. -/
lemma xin_bI {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) {t : ℕ} (ht : t < T) (j : Fin n) :
    GenX.xin (Xexec c) (aG c T Ws) (bI t) j = netQ c T Ws 4 t j := by
  rw [xin_aG Ws (bI_lt_K ht).le, phiRow_bI, netQ_eq Ws ht.le]
  rfl

/-- The Gram entry ⟨x1_t, x1_t⟩ is bounded: act is. -/
lemma bdd_ip_fI (hc : Reg c) {t : ℕ} (ht : t ≤ T) :
    Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) => ip (GenX.xin (Xexec c) (aG c T Ws) (fI t))
      (GenX.xin (Xexec c) (aG c T Ws) (fI t)) := by
  obtain ⟨Bact, hB⟩ := hc.actB
  refine Tight.mono (Y' := fun _ _ => |Bact| ^ 2) (.of_forall fun n Ws => ?_) (tight_const _)
  rw [ip_self_eq_mom]
  refine mom_le_pow 2 (abs_nonneg Bact) fun j => ?_
  rw [xin_fI Ws ht]
  exact (hB _).trans (le_abs_self _)

/-- The moments and the Gram entry of the input of the transposed use at step t are bounded. -/
lemma bdd_bI (hc : Reg c) {t : ℕ} (ht : t < T) {r : ℕ} (hr : 1 ≤ r) :
    Stab.BddInProb (fun n (Ws : Idx (K T + 1) n → ℝ) => mom (2 * r) (GenX.xin (Xexec c) (aG c T Ws) (bI t))) ∧
      Stab.BddInProb (fun n (Ws : Idx (K T + 1) n → ℝ) => ip (GenX.xin (Xexec c) (aG c T Ws) (bI t))
        (GenX.xin (Xexec c) (aG c T Ws) (bI t))) := by
  have e : ∀ n (Ws : Idx (K T + 1) n → ℝ), GenX.xin (Xexec c) (aG c T Ws) (bI t) = fun j => netQ c T Ws 4 t j :=
    fun n Ws => funext (xin_bI Ws ht)
  simp only [e, ip_self_eq_mom]
  exact ⟨mom_netQ_bdd hc (by decide) ht.le (by omega), mom_netQ_bdd hc (by decide) ht.le (by omega)⟩

/-- The backward-event bound: |yF_t| ≤ t B ‖act‖. -/
lemma abs_aZ_fwd_le {B Bact : ℝ} (hB : ∀ t ≤ T, ∀ g : Fin t → ℝ, |adS c g| ≤ B) (hBact : ∀ x, |c.act x| ≤ Bact)
    {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) {t : ℕ} (ht : t ≤ T) :
    |aZ c T Ws i (3 * t)| ≤ t * B * Bact := by
  have hn := n_pos i
  have hq : ∀ j : Fin n, |∑ s : Fin t, qW c (aA c T Ws) (aZ c T Ws) i j s| ≤ t * B := fun j => by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ s : Fin t, |qW c (aA c T Ws) (aZ c T Ws) i j s| ≤ ∑ _s : Fin t, B :=
          sum_le_sum fun s _ => hB (s + 1) (by have := s.isLt; omega) _
      _ = t * B := by simp
  have hB0 : 0 ≤ B := le_trans (abs_nonneg _) (hB 0 (Nat.zero_le _) Fin.elim0)
  rw [aZ_fwd, abs_div, abs_of_pos hn, div_le_iff₀ hn]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ j, |(∑ s : Fin t, qW c (aA c T Ws) (aZ c T Ws) i j s) * x1 c (aA c T Ws j) (aZ c T Ws j) t|
      ≤ ∑ _j : Fin n, (t * B) * Bact := sum_le_sum fun j _ => by
        rw [abs_mul]
        exact mul_le_mul (hq j) (hBact _) (abs_nonneg _) (by positivity)
    _ = t * B * Bact * n := by simp [mul_comm]

end Moments

/-! ### h2_t -/

section H2

variable {c : Cfg} {T : ℕ}

/-- **The empirical moments of h2_t are bounded in probability**, when the limit pivots of the transposed uses of W
    before step t are nonzero. -/
theorem mom_h2_bdd (hc : Reg c) {t : ℕ} (ht : t ≤ T)
    (hpiv : ∀ s < t, cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1)
        (idealPhi c (Fstar c T) (Gstar c T)) (bI s) (pTh c T (Fstar c T) (Gstar c T) (bI s))) (bI s) (bI s) ≠ 0)
    {r : ℕ} (hr : 1 ≤ r) :
    Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) => mom (2 * r) fun i => netQ c T Ws 2 t i := by
  have hg : Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) =>
      mom (2 * r) fun i => aG c T Ws i ⟨fI t, fI_lt_K ht⟩ := by
    refine gvar_mom_bdd (aMat T) aTr (meas_Xexec (Lip.continuous hc.act).measurable
      (Lip.continuous hc.dact).measurable (Lip.continuous hc.dl).measurable) (fI_lt_K ht) r (bdd_ip_fI hc ht)
      fun u hu hcl => ?_
    obtain ⟨s, hs, rfl⟩ := cls_opp_fI hu ht hcl
    have hsT : s < T := lt_of_lt_of_le hs ht
    refine gsDir_mom_bdd (x := fun n Ws => GenX.xin (Xexec c) (aG c T Ws)) (cls (aMat T) aTr) (bI s) r
      (fun u' hu' hcl' => ?_) (fun u' hu' hcl' => ?_)
    · obtain ⟨s', hs', rfl⟩ := cls_bI_le hu' hsT hcl'
      exact bdd_bI hc (lt_of_le_of_lt hs' hsT) hr
    · obtain ⟨s', hs', rfl⟩ := cls_bI_le hu' hsT hcl'
      exact inv_pivot_bI_bdd hc (lt_of_le_of_lt hs' hsT) fun r' hr' => hpiv r' (by omega)
  obtain ⟨B, hB0, hB⟩ := adS_bound_le hc T
  obtain ⟨Bact, hBact⟩ := hc.actB
  have hB' : 0 ≤ (t : ℝ) * B * |Bact| := by positivity
  have hy : ∀ n (Ws : Idx (K T + 1) n → ℝ) i, |aZ c T Ws i (3 * t)| ≤ t * B * |Bact| := fun n Ws i =>
    abs_aZ_fwd_le hB (fun x => (hBact x).trans (le_abs_self _)) Ws i ht
  refine Tight.mono (Y' := fun n Ws => 2 ^ (2 * r) * (mom (2 * r) (fun i => aG c T Ws i ⟨fI t, fI_lt_K ht⟩)
    + (|c.η| * (t * B * |Bact|)) ^ (2 * r))) (.of_forall fun n Ws => ?_)
    (Tight.const_mul (Tight.add hg (tight_const _)) (by positivity))
  have e : (fun i => netQ c T Ws 2 t i) = (fun i => aG c T Ws i ⟨fI t, fI_lt_K ht⟩) - c.η • fun i => aZ c T Ws i (3 * t) := by
    funext i
    rw [netQ_eq Ws ht 2 i]
    show h2 c (aA c T Ws i) (aZ c T Ws i) t = _
    unfold h2
    simp [aA, eg, fI_lt_K ht]
  rw [e]
  refine (mom_sub_le _ _ hr).trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl ?_) (by positivity))
  rw [mom_smul]
  refine (mul_le_mul_of_nonneg_left (mom_le_pow (2 * r) hB' fun i => hy n Ws i) (by positivity)).trans (le_of_eq (mul_pow _ _ _).symm)

end H2

/-! ### The main theorem -/

section Main

variable {c : Cfg} {T : ℕ}

/-- **The empirical moments of the selected rows are bounded in probability.** -/
theorem mom_sel_bdd (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    (hpiv : ∀ d, (sel d).1 = 2 → ∀ s < (sel d).2, cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1)
        (idealPhi c (Fstar c T) (Gstar c T)) (bI s) (pTh c T (Fstar c T) (Gstar c T) (bI s))) (bI s) (bI s) ≠ 0)
    (q : ℕ) :
    Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) =>
      (∑ i, ‖fun d => netQ c T Ws (sel d).1 (sel d).2 i‖ ^ (2 * (q + 1))) / n := by
  have hd : ∀ d, Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) =>
      mom (2 * (q + 1)) fun i => netQ c T Ws (sel d).1 (sel d).2 i := fun d => by
    by_cases hk : (sel d).1 = 2
    · rw [hk]
      exact mom_h2_bdd hc (hsel d) (fun s hs => hpiv d hk s hs) (by omega)
    · exact mom_netQ_bdd hc hk (hsel d) (by omega)
  have hs : Stab.BddInProb fun n (Ws : Idx (K T + 1) n → ℝ) =>
      ∑ d, mom (2 * (q + 1)) fun i => netQ c T Ws (sel d).1 (sel d).2 i :=
    Tight.sum _ fun d _ => hd d
  refine Tight.mono (.of_forall fun n Ws => ?_) hs
  unfold mom
  rw [← Finset.sum_div, Finset.sum_comm]
  gcongr with i
  exact Stab.norm_pow_le_sum _ (by omega)


/-- **The executed Adam network, every degree.** Under `Reg c`, if the limit pivots of the transposed uses of W
    before every selected h2_t are nonzero (`hpiv`; only h2_t with t ≥ 1 needs it), every degree-p average of the
    selected trained quantities of the executed network converges in probability to its expectation under the limit
    rows. `hpiv` is a proof device (it gives bounded inverse empirical pivots), not known to be necessary. -/
theorem adam_net_avg_all_degrees (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    (hpiv : ∀ d, (sel d).1 = 2 → ∀ s < (sel d).2, cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1)
        (idealPhi c (Fstar c T) (Gstar c T)) (bI s) (pTh c T (Fstar c T) (Gstar c T) (bI s))) (bI s) (bI s) ≠ 0)
    (p : ℕ) :
    ConvDeg p (fun _ Ws i d => netQ c T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) :=
  adam_net_avg_of_weakTailUI hc sel hsel p (weakTailUI_of_bdd_moment (mom_sel_bdd hc sel hsel hpiv p))

/-- **No pivot hypothesis for selections without h2_t, t ≥ 1** (h2_0 is the first use of W). -/
theorem adam_net_avg_all_degrees_no_pivot (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ)
    (hsel : ∀ d, (sel d).2 ≤ T) (hk : ∀ d, (sel d).1 = 2 → (sel d).2 = 0) (p : ℕ) :
    ConvDeg p (fun _ Ws i d => netQ c T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) :=
  adam_net_avg_all_degrees hc sel hsel (fun d h2 s hs => absurd hs (by rw [hk d h2]; exact Nat.not_lt_zero s)) p

/-- **The executed Adam network, every degree, for a class of activations**: `Reg c`, η ≠ 0, act injective, act' never
    0 and not constant, ℓ' ≠ 0 at the limit outputs, 0 ≤ β₁ < 1 (`pivot_bI_star`: all transposed limit pivots are
    nonzero). -/
theorem adam_net_avg_all_degrees_class (hc : Reg c) (hη : c.η ≠ 0) (hinj : Function.Injective c.act)
    (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2)
    (hdl : ∀ t < T, c.dl (fLim c T (Fstar c T) (Gstar c T) t) ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) (p : ℕ) :
    ConvDeg p (fun _ Ws i d => netQ c T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) :=
  adam_net_avg_all_degrees hc sel hsel
    (fun d _ s hs => pivot_bI_star hc hη hinj hdact hdact2 hdl hβ0 hβ1 s (lt_of_lt_of_le hs (hsel d))) p

/-- **tanh with the logistic loss, every selection and degree** (η ≠ 0, 0 ≤ β₁ < 1: the pivots are nonzero). -/
theorem adam_tanh_all_degrees (η β₁ β₂ e0 : ℝ) (T : ℕ) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (he : 0 < e0) (hη : η ≠ 0)
    (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) (p : ℕ) :
    ConvDeg p (fun _ Ws i d => netQ (tanhCfg η β₁ β₂ e0) T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => trainQ (tanhCfg η β₁ β₂ e0) (sel d).1 (sel d).2
        (uStar (tanhCfg η β₁ β₂ e0) T (Fstar (tanhCfg η β₁ β₂ e0) T) (Gstar (tanhCfg η β₁ β₂ e0) T) ξ)
        (zStar (tanhCfg η β₁ β₂ e0) T (Fstar (tanhCfg η β₁ β₂ e0) T) (Gstar (tanhCfg η β₁ β₂ e0) T) ξ)) :=
  adam_net_avg_all_degrees (reg_tanhCfg hβ₂ hβ₂' he) sel hsel
    (fun d _ s hs => pivots_tanhCfg T hη hβ₁ hβ₁' hβ₂ hβ₂' he s (lt_of_lt_of_le hs (hsel d))) p

end Main

end TensorEngine.Programs.StableDeg
