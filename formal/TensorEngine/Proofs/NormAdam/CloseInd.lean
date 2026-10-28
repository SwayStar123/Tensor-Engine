/- Closeness of the executed and the ideal NormAdam programs: the induction over the training steps
   (as `AdamMlp.CloseInd`).

   With the G-var columns below an instruction close, every row quantity of the steps it reads is close. Step t:
   h1_t (Adam on U: products act'(h1_r) dA_r of a bounded factor with a G-var-like one, the Lipschitz Adam map), the
   gain g_t (Adam on g, bounded: `gm_bound`), the RMS moment μ_t (an average, `mom_close`), x1_t = s(μ_t) g_t act(h1_t)
   (a converging random scalar times a row, `CQ_ev_mul`, s = `NormNet.sN` Lipschitz), the forward outer event, h2_t,
   v_t, f_t, ℓ'(f_t) act(h2_t), δh2_t; for t < T the transposed outer event, δx1_t, the radial moment τ_t,
   dA_t = s(μ_t) g_t δx1_t − s(μ_t)³ τ_t act(h1_t) and the gain gradient gG_t = s(μ_t) δx1_t act(h1_t).
   Then every G-var column is close (`gvars_close`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.CloseBase
import TensorEngine.Proofs.Programs.Stability.Program

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open Stab GenX Limits InProb

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

/-! ### The calculus on row functionals -/

section Calc

lemma CQ_sub {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hq' : CQ c T Fs Gs q') :
    CQ c T Fs Gs fun u z => q u z - q' u z :=
  close_sub (X := eq c T q) (X' := iq c T Fs Gs q) (Y := eq c T q') (Y' := iq c T Fs Gs q') hq hq'

lemma CQ_const_mul {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (a : ℝ) :
    CQ c T Fs Gs fun u z => a * q u z :=
  close_const_mul (X := eq c T q) (X' := iq c T Fs Gs q) hq a

lemma CQ_comp {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) {g : ℝ → ℝ} (hg : Lip g) :
    CQ c T Fs Gs fun u z => g (q u z) := by
  obtain ⟨L, -, hL⟩ := hg
  exact close_lip (X := eq c T q) (X' := iq c T Fs Gs q) hq hL

lemma CQ_vec {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, CQ c T Fs Gs (Q r)) {g : (Fin t → ℝ) → ℝ}
    {L : ℝ} (hg : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) : CQ c T Fs Gs fun u z => g fun r => Q r u z :=
  close_vec_lip (X := fun r => eq c T (Q r)) (X' := fun r => iq c T Fs Gs (Q r)) h hg

lemma CQ_sum {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, CQ c T Fs Gs (Q r)) :
    CQ c T Fs Gs fun u z => ∑ r, Q r u z := by
  have hg : ∀ x y : Fin t → ℝ, |(∑ r, x r) - ∑ r, y r| ≤ t * ‖x - y‖ := by
    intro x y
    rw [← sum_sub_distrib]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ r, |x r - y r| ≤ ∑ _r : Fin t, ‖x - y‖ := sum_le_sum fun r _ => by
          rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (x - y) r
      _ = t * ‖x - y‖ := by simp
  exact CQ_vec h (g := fun x => ∑ r, x r) hg

lemma CQ_const (a : ℝ) : CQ c T Fs Gs fun _ _ => a := close_refl _

lemma lip_id : Lip id := ⟨1, zero_le_one, fun x y => by simp⟩

variable (hc : Reg c) (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs)
  (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
include hc hF hG hRS

lemma CQ_mul_bdd {q r : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hr : CQ c T Fs Gs r) (hqPL : GenPL q)
    {B : ℝ} (hB : 0 ≤ B) (hrB : ∀ u z, |r u z| ≤ B) : CQ c T Fs Gs fun u z => q u z * r u z :=
  close_mul_bdd (X := eq c T q) (X' := iq c T Fs Gs q) (Y := eq c T r) (Y' := iq c T Fs Gs r) hq hr hB
    (fun _ _ _ => hrB _ _) (fun _ _ _ => hrB _ _) (bdd4_iq hc hF hG hRS q hqPL)

/-- An average of a product with a bounded factor: executed and ideal moments agree in the limit. -/
lemma mom_close {k : ℕ} {q r : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hpsi : ∀ u z, psiRow c k u z = q u z * r u z)
    (hq : CQ c T Fs Gs q) (hr : CQ c T Fs Gs r) (hqPL : GenPL q) {B : ℝ} (hrB : ∀ u z, |r u z| ≤ B) :
    ToZero fun n Ws => momE c T k n Ws - momI c T Fs Gs k n Ws := by
  have h := avg_close (X := eq c T q) (X' := iq c T Fs Gs q) (Y := eq c T r) (Y' := iq c T Fs Gs r)
    hq hr (msBdd_iq hc hF hG hRS q hqPL) (fun _ _ _ => hrB _ _)
  have e : (fun n (Ws : Idx (K T + 1) n → ℝ) => momE c T k n Ws - momI c T Fs Gs k n Ws) = fun n Ws =>
      (∑ i, eq c T q n Ws i * eq c T r n Ws i) / n - (∑ i, iq c T Fs Gs q n Ws i * iq c T Fs Gs r n Ws i) / n := by
    funext n Ws
    simp only [momE, momI, hpsi]
  rw [e]
  exact h

/-- Multiplication by g(m_e) for a moment event e (hosted by k = e + 2 < K T) whose executed and ideal values agree
    in the limit, g Lipschitz. -/
lemma CQ_ev_mul {e k : ℕ} (he : IsMom e) (hek : e + 2 = k) (hk : k < K T)
    (hmom : ToZero fun n Ws => momE c T k n Ws - momI c T Fs Gs k n Ws) {g : ℝ → ℝ} (hg : Lip g)
    {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hqPL : GenPL q) :
    CQ c T Fs Gs fun u z => g (z e) * q u z := by
  subst hek
  obtain ⟨L, hL0, hL⟩ := hg
  have hα : ToZero (M := K T + 1) fun n Ws => g (momE c T (e + 2) n Ws) - g (momI c T Fs Gs (e + 2) n Ws) :=
    toZero_of_le (fun n Ws => (hL _ _).trans (by rw [abs_mul, abs_of_nonneg hL0])) (toZero_const_mul hmom L)
  have hα' : BddInProb (M := K T + 1) fun n Ws => |g (momI c T Fs Gs (e + 2) n Ws)| := by
    refine ToConst.abs_bdd (c := g (∫ ξ, psiRow c (e + 2) (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)
      ∂(stdPi (K T)))) ?_
    exact toZero_of_le (fun n Ws => (hL _ _).trans (by rw [abs_mul, abs_of_nonneg hL0]))
      (toZero_const_mul (momI_lim hc hF hG hRS (e + 2)) L)
  have h := close_smul (α := fun n Ws => g (momE c T (e + 2) n Ws))
    (α' := fun n Ws => g (momI c T Fs Gs (e + 2) n Ws)) (X := eq c T q) (X' := iq c T Fs Gs q) hα hα' hq
    (msBdd_iq hc hF hG hRS q hqPL)
  refine close_of_eq ?_ ?_ h
  · funext n Ws i; show g (aZ c T Ws i e) * _ = _; rw [aZ_mom he]
  · funext n Ws i; show g (idZ c T Fs Gs Ws i e) * _ = _; rw [idZ_mom he hk]

end Calc

/-! ### The induction -/

section Ind

/-- The moment hosted by instruction k: executed and ideal values agree in the limit. -/
abbrev MomClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (k : ℕ) : Prop :=
  ToZero fun n Ws => momE c T k n Ws - momI c T Fs Gs k n Ws

/-- The forward part of step t is close: h1_t, g_t, x1_t, μ_t, the forward outer event, h2_t, v_t, f_t, gV_t,
    δh2_t. -/
def FwdClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop :=
  CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => gm c u z t) ∧
  CQ c T Fs Gs (fun u z => x1 c u z t) ∧ MomClose c T Fs Gs (muI t) ∧
  CQ c T Fs Gs (fun _ z => z (5 * t + 1)) ∧ CQ c T Fs Gs (fun u z => h2 c u z t) ∧
  CQ c T Fs Gs (fun u z => vv c u z t) ∧ MomClose c T Fs Gs (oI t) ∧ CQ c T Fs Gs (fun u z => gV c u z t) ∧
  CQ c T Fs Gs (fun u z => dd c u z t)

/-- Everything of step t is close, including its backward part: the transposed event, δx1_t, τ_t, dA_t, gG_t. -/
def StepClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop :=
  FwdClose c T Fs Gs t ∧ CQ c T Fs Gs (fun _ z => z (5 * t + 3)) ∧ CQ c T Fs Gs (fun u z => dx c u z t) ∧
  MomClose c T Fs Gs (tauI t) ∧ CQ c T Fs Gs (fun u z => dA c u z t) ∧ CQ c T Fs Gs (fun u z => gG c u z t)

abbrev StepsClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : Prop := ∀ r < t, StepClose c T Fs Gs r

abbrev ColsClose (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (B : ℕ) : Prop := ∀ s < B, CQ c T Fs Gs fun u _ => u s

variable (hc : Reg c) (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs)
  (hcons : Consistent c T Fs Gs)
  (hRS : GenX.RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
include hc hF hG hcons hRS

omit hcons in
lemma step_x1 {t : ℕ} (ht : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (muI t)) :
    CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => gm c u z t) ∧
      CQ c T Fs Gs (fun u z => x1 c u z t) ∧ MomClose c T Fs Gs (muI t) := by
  obtain ⟨Ba, hBa⟩ := hc.actB
  obtain ⟨Bd, hBd⟩ := hc.dactB
  have hBa0 : 0 ≤ Ba := (abs_nonneg _).trans (hBa 0)
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  have hhg : CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => gm c u z t) := by
    cases t with
    | zero =>
        have h1e : (fun u z => h1 c u z 0) = fun (u : ℕ → ℝ) (_ : ℕ → ℝ) => u 0 := by
          funext u z; exact h1_zero c u z
        have gme : (fun u z => gm c u z 0) = fun (_ _ : ℕ → ℝ) => c.γ := by funext u z; exact gm_zero c u z
        rw [h1e, gme]
        exact ⟨hcol 0 (by unfold muI; omega), CQ_const _⟩
    | succ t =>
        have he : (fun u z => h1 c u z (t + 1)) = fun u z => h1 c u z t
            - c.η * adS c (fun r : Fin (t + 1) => c.dact (h1 c u z r) * dA c u z r) := by
          funext u z; exact h1_succ c u z t
        have hge : (fun u z => gm c u z (t + 1)) = fun u z => gm c u z t
            - c.ηG * adS c (fun r : Fin (t + 1) => gG c u z r) := by
          funext u z; exact gm_succ c u z t
        rw [he, hge]
        obtain ⟨L, -, hL⟩ := AdamMlp.adS_lip hc.β₂pos hc.β₂lt hc.εAdam (c := c.adam) (t + 1)
        refine ⟨CQ_sub (hS t (Nat.lt_succ_self t)).1.1 (CQ_const_mul (CQ_vec (fun r => ?_) hL) _),
          CQ_sub (hS t (Nat.lt_succ_self t)).1.2.1 (CQ_const_mul (CQ_vec (fun r => ?_) hL) _)⟩
        · have hr := hS r (by have := r.isLt; omega)
          have h := CQ_mul_bdd hc hF hG hRS hr.2.2.2.2.1 (CQ_comp hr.1.1 hc.dact) (genPL_dA hc r) hBd0
            fun u z => hBd _
          refine close_of_eq ?_ ?_ h <;> funext n Ws i <;> exact mul_comm _ _
        · exact (hS r (by have := r.isLt; omega)).2.2.2.2.2
  have ha : CQ c T Fs Gs (fun u z => aa c u z t) := CQ_comp hhg.1 hc.act
  have hμ : MomClose c T Fs Gs (muI t) :=
    mom_close hc hF hG hRS (fun u z => by rw [psiRow_muI, sq]) ha ha (genPL_aa hc t) fun u z => hBa _
  have hx : CQ c T Fs Gs (fun u z => NormNet.sN c.εNorm (z (5 * t)) * (gm c u z t * aa c u z t)) :=
    CQ_ev_mul hc hF hG hRS (e := 5 * t) (Or.inl (by omega)) (by unfold muI; omega) (muI_lt_K ht) hμ hc.sN
      (CQ_mul_bdd hc hF hG hRS hhg.2 ha (genPL_gm hc t) hBa0 fun u z => hBa _)
      (genPL_mul (genPL_gm hc t) (genPL_aa hc t))
  refine ⟨hhg.1, hhg.2, close_of_eq ?_ ?_ hx, hμ⟩ <;> funext n Ws i <;> (unfold x1 sc; ring)

lemma step_mid {t : ℕ} (ht : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (oI t)) :
    FwdClose c T Fs Gs t := by
  obtain ⟨Ba, hBa⟩ := hc.actB
  obtain ⟨Bd, hBd⟩ := hc.dactB
  have hBd0 : 0 ≤ Bd := (abs_nonneg _).trans (hBd 0)
  obtain ⟨hh, hg, hx, hμ⟩ := step_x1 hc hF hG hRS ht hS fun s hs => hcol s (by unfold muI oI at *; omega)
  have hz : CQ c T Fs Gs (fun _ z => z (5 * t + 1)) := by
    refine close_fwd_event hc hF hG hRS hcons t fun d => ?_
    unfold rowF
    by_cases h1 : (d : ℕ) < t
    · simp only [if_pos h1]; exact (hS d h1).1.2.2.2.2.2.2.2.2.2
    simp only [if_neg h1]
    by_cases h2 : (d : ℕ) < t + t
    · simp only [if_pos h2]; exact (hS (d - t) (by omega)).1.2.2.1
    simp only [if_neg h2]; exact hx
  have hh2 : CQ c T Fs Gs (fun u z => h2 c u z t) :=
    CQ_sub (hcol (fI t) (by unfold fI oI; omega)) (CQ_const_mul hz c.η)
  have hv : CQ c T Fs Gs (fun u z => vv c u z t) := by
    refine CQ_sub (hcol 1 (by unfold oI; omega)) (CQ_const_mul (CQ_sum fun s => ?_) c.η)
    obtain ⟨L, -, hL⟩ := AdamMlp.adS_lip hc.β₂pos hc.β₂lt hc.εAdam (c := c.adam) (s + 1)
    exact CQ_vec (fun r => (hS r (by have := r.isLt; have := s.isLt; omega)).1.2.2.2.2.2.2.2.2.1) hL
  have hout : MomClose c T Fs Gs (oI t) :=
    mom_close hc hF hG hRS (fun u z => psiRow_oI c t u z) hv (CQ_comp hh2 hc.act) (genPL_vv hc t)
      fun u z => hBa _
  have hdl : ∀ {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}, CQ c T Fs Gs q → GenPL q →
      CQ c T Fs Gs fun u z => c.dl (z (5 * t + 2)) * q u z := fun hq hqPL =>
    CQ_ev_mul hc hF hG hRS (Or.inr (Or.inl (by omega))) (by unfold oI; omega) (oI_lt_K ht) hout hc.dl hq hqPL
  have hgV : CQ c T Fs Gs (fun u z => gV c u z t) :=
    hdl (CQ_comp hh2 hc.act) (genPL_comp (genPL_h2 t) hc.act)
  have hdd : CQ c T Fs Gs (fun u z => dd c u z t) := by
    have he : (fun u z => dd c u z t) = fun u z => c.dl (z (5 * t + 2)) * (vv c u z t * c.dact (h2 c u z t)) := by
      funext u z; unfold dd; ring
    rw [he]
    exact hdl (CQ_mul_bdd hc hF hG hRS hv (CQ_comp hh2 hc.dact) (genPL_vv hc t) hBd0 fun u z => hBd _)
      (genPL_mul (genPL_vv hc t) (genPL_comp (genPL_h2 t) hc.dact))
  exact ⟨hh, hg, hx, hμ, hz, hh2, hv, hout, hgV, hdd⟩

lemma step_bwd {t : ℕ} (ht : t < T) (hS : StepsClose c T Fs Gs t) (hfw : FwdClose c T Fs Gs t)
    (hcol : ColsClose c T Fs Gs (tauI t)) : StepClose c T Fs Gs t := by
  obtain ⟨Ba, hBa⟩ := hc.actB
  have hBa0 : 0 ≤ Ba := (abs_nonneg _).trans (hBa 0)
  obtain ⟨Bg, hBg0, hBg⟩ := gm_bound hc t
  have ha : CQ c T Fs Gs (fun u z => aa c u z t) := CQ_comp hfw.1 hc.act
  have hz : CQ c T Fs Gs (fun _ z => z (5 * t + 3)) := by
    refine close_bwd_event hc hF hG hRS hcons t fun d => ?_
    unfold rowG
    by_cases h1 : (d : ℕ) < t
    · simp only [if_pos h1]; exact (hS d h1).1.2.2.2.2.2.2.2.2.2
    simp only [if_neg h1]
    by_cases h2 : (d : ℕ) < t + t
    · simp only [if_pos h2]; exact (hS (d - t) (by omega)).1.2.2.1
    simp only [if_neg h2]; exact hfw.2.2.2.2.2.2.2.2.2
  have hdx : CQ c T Fs Gs (fun u z => dx c u z t) :=
    CQ_sub (hcol (bI t) (by unfold bI tauI; omega)) (CQ_const_mul hz c.η)
  have hgdx : CQ c T Fs Gs (fun u z => dx c u z t * gm c u z t) :=
    CQ_mul_bdd hc hF hG hRS hdx hfw.2.1 (genPL_dx t) hBg0 hBg
  have hgdxPL : GenPL fun u z => dx c u z t * gm c u z t := genPL_mul (genPL_dx t) (genPL_gm hc t)
  have hτ : MomClose c T Fs Gs (tauI t) :=
    mom_close hc hF hG hRS (fun u z => by rw [psiRow_tauI]; ring) hgdx ha hgdxPL fun u z => hBa _
  have hs : ∀ {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}, CQ c T Fs Gs q → GenPL q →
      CQ c T Fs Gs fun u z => NormNet.sN c.εNorm (z (5 * t)) * q u z := fun hq hqPL =>
    CQ_ev_mul hc hF hG hRS (Or.inl (by omega)) (by unfold muI; omega) (muI_lt_K ht.le) hfw.2.2.2.1 hc.sN hq hqPL
  have hsPL : ∀ {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}, GenPL q →
      GenPL fun u z => NormNet.sN c.εNorm (z (5 * t)) * q u z := fun hq =>
    genPL_mul (genPL_comp (genPL_ev _) hc.sN) hq
  have hτa : CQ c T Fs Gs (fun u z => id (z (5 * t + 4)) * aa c u z t) :=
    CQ_ev_mul hc hF hG hRS (Or.inr (Or.inr (by omega))) (by unfold tauI; omega) (tauI_lt_K ht) hτ lip_id ha
      (genPL_aa hc t)
  have hτaPL : GenPL fun u z => id (z (5 * t + 4)) * aa c u z t := genPL_mul (genPL_ev _) (genPL_aa hc t)
  have h3 := hs (hs (hs hτa hτaPL) (hsPL hτaPL)) (hsPL (hsPL hτaPL))
  have hdA := CQ_sub (hs hgdx hgdxPL) h3
  have hgG := hs (CQ_mul_bdd hc hF hG hRS hdx ha (genPL_dx t) hBa0 fun u z => hBa _)
    (genPL_mul (genPL_dx t) (genPL_aa hc t))
  refine ⟨hfw, hz, hdx, hτ, close_of_eq ?_ ?_ hdA, close_of_eq ?_ ?_ hgG⟩ <;> funext n Ws i <;>
    simp only [dA, gG, sc, id] <;> ring

lemma steps_close : ∀ t ≤ T, ColsClose c T Fs Gs (muI t) → StepsClose c T Fs Gs t := by
  intro t
  induction t with
  | zero => intro _ _ r hr; omega
  | succ t ih =>
      intro ht hcol
      have hS := ih (by omega) fun s hs => hcol s (by unfold muI at *; omega)
      have hfw := step_mid hc hF hG hcons hRS (by omega) hS fun s hs => hcol s (by unfold muI oI at *; omega)
      have hst := step_bwd hc hF hG hcons hRS (by omega) hS hfw fun s hs => hcol s (by unfold muI tauI at *; omega)
      intro r hr
      rcases (show r < t ∨ r = t by omega) with h | rfl
      · exact hS r h
      · exact hst

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close {k : ℕ} (hk : k < K T) (hcol : ColsClose c T Fs Gs k) :
    CQ c T Fs Gs fun u z => phiRow c k u z := by
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 5 = 1
  · have he : (fun u z => phiRow c k u z) = fun u z => x1 c u z ((k - 2) / 5) := by
      funext u z; unfold phiRow; rw [if_pos h1]
    rw [he]
    set t := (k - 2) / 5
    have htT : t ≤ T := by unfold K at hk; omega
    have hS := steps_close hc hF hG hcons hRS t htT fun s hs => hcol s (by unfold muI at hs; omega)
    exact (step_x1 hc hF hG hRS htT hS fun s hs => hcol s (by unfold muI at hs; omega)).2.2.1
  by_cases h3 : 2 ≤ k ∧ (k - 2) % 5 = 3
  · have he : (fun u z => phiRow c k u z) = fun u z => dd c u z ((k - 2) / 5) := by
      funext u z; unfold phiRow; rw [if_neg h1, if_pos h3]
    rw [he]
    set t := (k - 2) / 5
    have htT : t < T := by unfold K at hk; omega
    have hS := steps_close hc hF hG hcons hRS t htT.le fun s hs => hcol s (by unfold muI at hs; omega)
    exact (step_mid hc hF hG hcons hRS htT.le hS fun s hs => hcol s (by unfold oI at hs; omega)).2.2.2.2.2.2.2.2.2
  · have he : (fun u z => phiRow c k u z) = fun _ _ => 1 := by
      funext u z; unfold phiRow; rw [if_neg h1, if_neg h3]
    rw [he]; exact CQ_const 1

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ColsClose c T Fs Gs (K T) := by
  have h := gvars_msClose' (aMat T) aTr (Xexec c) (idX c Fs Gs) (K T) fun k hk hprev => by
    have hcol : ColsClose c T Fs Gs k := fun s hs => by
      have := hprev ⟨s, by omega⟩ hs
      refine close_of_eq ?_ ?_ this <;> funext n Ws i
      · show eg _ s = _; simp only [eg, dif_pos (show s < K T by omega)]
      · show eg _ s = _; simp only [eg, dif_pos (show s < K T by omega)]
    have hin := input_close hc hF hG hcons hRS hk hcol
    refine close_of_eq ?_ ?_ hin
    · funext n Ws j; exact (xin_Xexec c T Ws hk.le j)
    · funext n Ws j; exact (xin_ideal c T Fs Gs Ws hk.le j)
  intro s hs
  refine close_of_eq ?_ ?_ (h ⟨s, hs⟩) <;> funext n Ws i
  · show eg _ s = _; simp only [eg, dif_pos hs]
  · show eg _ s = _; simp only [eg, dif_pos hs]

/-- **The forward part of every step t ≤ T is close.** -/
theorem fwd_close {t : ℕ} (ht : t ≤ T) : FwdClose c T Fs Gs t := by
  have hcols := gvars_close hc hF hG hcons hRS
  exact step_mid hc hF hG hcons hRS ht
    (steps_close hc hF hG hcons hRS t ht fun s hs => hcols s (by unfold muI K at *; omega))
    fun s hs => hcols s (by unfold oI K at *; omega)

end Ind

end TensorEngine.Programs.NormAdamExec
