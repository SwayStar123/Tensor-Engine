/- Closeness of the executed and the ideal relu Adam programs, part 2: the induction over the training steps
   (the argument of `Programs/Adam/CloseInd.lean` with the piecewise calculus).

   With all G-var columns below an instruction close, every row quantity of the steps it reads is close
   (`steps_close_pw`), and so is its input (`input_close_pw`). The differences from the smooth case: the factors
   relu'(h1_r) in the Adam history of the first layer and relu'(h2_t) in δh2_t are steps, whose closeness
   (`CQ_heav`) uses the no-atom hypothesis; act = relu is unbounded, so the output f_t, an average of a product of
   two unbounded factors, is handled by `avg_close_ms`; every ideal-side bound is from `ideal_lln_pw`. -/
import TensorEngine.Proofs.AdamRelu.ClosePW
import TensorEngine.Proofs.Programs.Adam.CloseInd
import TensorEngine.Proofs.Programs.Stability.Program

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX.NonSmooth Stab InProb
open Limits (PseudoLipschitz)

/-! ### Averages of products of two unbounded factors -/

section Avg

variable {M : ℕ}

/-- Averages of products of close pairs are close when both second versions have bounded mean squares. -/
lemma avg_close_ms {X X' Y Y' : RVec M} (hX : Close X X') (hY : Close Y Y') (hX' : MsBdd X') (hY' : MsBdd Y') :
    ToZero fun n Ws => (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n := by
  have hdX := msToZero_iff.1 hX
  have hdY := msToZero_iff.1 hY
  have h0 : BddInProb (M := M) fun n Ws => ms (fun i => Y n Ws i - Y' n Ws i) :=
    bddInProb_of_tendsto 0 fun ε hε => by
      refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |ms (fun i => Y n Ws i - Y' n Ws i) - 0|) => ?_)
        (hdY ε hε)
      show ε ≤ |ms (fun i => Y n Ws i - Y' n Ws i)|
      rwa [sub_zero] at hw
  have hZ : BddInProb (M := M) fun n Ws => 2 * ms (fun i => Y n Ws i - Y' n Ws i) + 2 * ms (Y' n Ws) :=
    bddInProb_add (bddInProb_const_mul h0 (by norm_num : (0 : ℝ) ≤ 2))
      (bddInProb_const_mul hY' (by norm_num : (0 : ℝ) ≤ 2))
  have hT1 : ToZero (M := M) fun n Ws => ms (fun i => X n Ws i - X' n Ws i)
      * (2 * ms (fun i => Y n Ws i - Y' n Ws i) + 2 * ms (Y' n Ws)) :=
    toZero_of_le_mul hdX hZ fun n Ws => by
      have h1 := ms_nonneg (fun i => Y n Ws i - Y' n Ws i)
      have h2 := ms_nonneg (Y' n Ws)
      rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * ms (fun i => Y n Ws i - Y' n Ws i)
        + 2 * ms (Y' n Ws))]
  have hT2 : ToZero (M := M) fun n Ws => ms (fun i => Y n Ws i - Y' n Ws i) * ms (X' n Ws) :=
    toZero_of_le_mul hdY hX' fun n Ws => by
      rw [abs_mul, abs_of_nonneg (ms_nonneg (X' n Ws))]
  have hW := toZero_add (toZero_const_mul hT1 2) (toZero_const_mul hT2 2)
  refine toZero_of_sq_le hW fun n Ws => ?_
  have he : (∑ i, X n Ws i * Y n Ws i) / n - (∑ i, X' n Ws i * Y' n Ws i) / n
      = (∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n + (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n := by
    rw [← sub_div, ← add_div, ← sum_sub_distrib, ← sum_add_distrib]
    congr 1
    exact sum_congr rfl fun i _ => by ring
  rw [he]
  have h1 := avg_mul_sq_le (fun i => X n Ws i - X' n Ws i) (Y n Ws)
  have h2 := avg_mul_sq_le (X' n Ws) (fun i => Y n Ws i - Y' n Ws i)
  have h3 : ms (Y n Ws) ≤ 2 * ms (fun i => Y n Ws i - Y' n Ws i) + 2 * ms (Y' n Ws) := by
    have := ms_add_le' (fun i => Y n Ws i - Y' n Ws i) (Y' n Ws)
    simpa using this
  have h0x := ms_nonneg (fun i => X n Ws i - X' n Ws i)
  have h1' : ((∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n) ^ 2
      ≤ ms (fun i => X n Ws i - X' n Ws i) * (2 * ms (fun i => Y n Ws i - Y' n Ws i) + 2 * ms (Y' n Ws)) :=
    h1.trans (mul_le_mul_of_nonneg_left h3 h0x)
  have h2' : ((∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n) ^ 2
      ≤ ms (fun i => Y n Ws i - Y' n Ws i) * ms (X' n Ws) := by rw [mul_comm]; exact h2
  nlinarith [sq_nonneg ((∑ i, (X n Ws i - X' n Ws i) * Y n Ws i) / n
    - (∑ i, X' n Ws i * (Y n Ws i - Y' n Ws i)) / n)]

end Avg

/-! ### Products and scalar multiples -/

section Dact

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)

include H

lemma genPW_dact_h1 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => c.dact (h1 c u z t) :=
  PW.dact H.hc (genPW_h1 H ht) (nullsK H t (by unfold K; omega) |>.1)

lemma genPW_dact_h2 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => c.dact (h2 c u z t) :=
  PW.dact H.hc (genPW_h2 H ht) (nullsK H t (by unfold K; omega) |>.2)

lemma abs_dact_le (x : ℝ) : |c.dact x| ≤ 1 := by
  rw [H.hc.dact]
  exact abs_heav_le x

end Dact

section Mul

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)
  (hND : GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))

include H hND

lemma CQ_mul_bdd_pw {q r : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hr : CQ c T Fs Gs r)
    (hqPW : GenPW c T Fs Gs q) {B : ℝ} (hB : 0 ≤ B) (hrB : ∀ u z, |r u z| ≤ B) :
    CQ c T Fs Gs fun u z => q u z * r u z :=
  close_mul_bdd (X := eq c T q) (X' := iq c T Fs Gs q) (Y := eq c T r) (Y' := iq c T Fs Gs r) hq hr hB
    (fun _ _ _ => hrB _ _) (fun _ _ _ => hrB _ _) (bdd4_iq_pw H hND hqPW)

/-- Multiplication by ℓ'(f_t), a scalar of the step (t ≤ T). -/
lemma CQ_dl_mul_pw {t : ℕ} (ht : t ≤ T) (hout : ToZero fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws)
    {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Fs Gs q) (hqPW : GenPW c T Fs Gs q) :
    CQ c T Fs Gs fun u z => c.dl (z (3 * t + 1)) * q u z := by
  obtain ⟨L, hL0, hL⟩ := H.hc.dl
  have hα : ToZero (M := K T + 1) fun n Ws => c.dl (outE c T t n Ws) - c.dl (outI c T Fs Gs t n Ws) :=
    toZero_of_le (fun n Ws => (hL _ _).trans (by rw [abs_mul, abs_of_nonneg hL0]))
      (toZero_const_mul hout L)
  have hlim := fI_lim_pw H hND ht
  have hα' : BddInProb (M := K T + 1) fun n Ws => |c.dl (outI c T Fs Gs t n Ws)| := by
    refine ToConst.abs_bdd (c := c.dl (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t) ∂(stdPi (K T)))) ?_
    exact toZero_of_le (fun n Ws => (hL _ _).trans (by rw [abs_mul, abs_of_nonneg hL0])) (toZero_const_mul hlim L)
  have h := close_smul (α := fun n Ws => c.dl (outE c T t n Ws)) (α' := fun n Ws => c.dl (outI c T Fs Gs t n Ws))
    (X := eq c T q) (X' := iq c T Fs Gs q) hα hα' hq (msBdd_iq_pw H hND hqPW)
  refine close_of_eq ?_ ?_ h
  · funext n Ws i
    show c.dl (aZ c T Ws i (3 * t + 1)) * _ = _
    rw [aZ_out']
  · funext n Ws i
    show c.dl (idZ c T Fs Gs Ws i (3 * t + 1)) * _ = _
    rw [idZ_out Ws i ht]

/-- Closeness of act'(h1_t) (t ≤ T). -/
lemma CQ_dact_h1 {t : ℕ} (ht : t ≤ T) (h : CQ c T Fs Gs fun u z => h1 c u z t) :
    CQ c T Fs Gs fun u z => c.dact (h1 c u z t) := by
  have := CQ_heav H hND h (genPW_h1 H ht) (H.hn t ht).1
  simpa only [H.hc.dact] using this

lemma CQ_dact_h2 {t : ℕ} (ht : t ≤ T) (h : CQ c T Fs Gs fun u z => h2 c u z t) :
    CQ c T Fs Gs fun u z => c.dact (h2 c u z t) := by
  have := CQ_heav H hND h (genPW_h2 H ht) (H.hn t ht).2
  simpa only [H.hc.dact] using this

end Mul

/-! ### The outer events -/

section Events

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)
  (hND : GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
  (hcons : Consistent c T Fs Gs)

include H hND hcons

lemma close_fwd_event_pw {t : ℕ} (ht : t ≤ T)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowF c t u z d) :
    CQ c T Fs Gs fun _ z => z (3 * t) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := QF_lipT H.hc.reg t
  rw [QF_tame] at hQ
  have h1 := close_outer (R := fun n Ws i => rowF c t (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun d => msBdd_iq_pw H hND (q := fun u z => rowF c t u z d) (genPW_rowF H ht d))
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiF c T Fs Gs t) fun d => (genPW_rowF H ht d).pb H
  obtain ⟨B', L', -, hreg⟩ := regular_QF H.hc.reg t
  rw [QF_tame] at hreg
  have h2 := Outer.outer_lln (stdPi (K T)) (PhiF c T Fs Gs t) hmeas.aemeasurable hmom
    (fun n Ws i => rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_lln_pw H hND (D := t + t + 1) (q := fun d u z => rowF c t u z d)
      (fun d => genPW_rowF H ht d) hf ε hε) (QF c t) hreg
  have e1 : eq c T (fun _ z => z (3 * t)) = fun (n : ℕ) Ws i =>
      (∑ j, QF c t (rowF c t (aA c T Ws i) (aZ c T Ws i)) (rowF c t (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i
    exact aZ_fwd' Ws i t
  have e2 : iq c T Fs Gs (fun _ z => z (3 * t)) = fun n Ws i => Outer.outerLim (stdPi (K T))
      (PhiF c T Fs Gs t) (QF c t) (rowF c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i
    exact idZ_fwd hcons Ws i t
  unfold CQ
  rw [e1, e2]
  exact close_trans h1 h2

lemma close_bwd_event_pw {t : ℕ} (ht : t ≤ T)
    (hR : ∀ d : Fin (t + t + 1), CQ c T Fs Gs fun u z => rowG c t u z d) :
    CQ c T Fs Gs fun _ z => z (3 * t + 2) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := QG_lipT H.hc.reg t
  rw [QG_tame] at hQ
  have h1 := close_outer (R := fun n Ws i => rowG c t (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) hL hB hQ hR
    (fun d => msBdd_iq_pw H hND (q := fun u z => rowG c t u z d) (genPW_rowG H ht d))
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiG c T Fs Gs t) fun d => (genPW_rowG H ht d).pb H
  obtain ⟨B', L', -, hreg⟩ := regular_QG H.hc.reg t
  rw [QG_tame] at hreg
  have h2 := Outer.outer_lln (stdPi (K T)) (PhiG c T Fs Gs t) hmeas.aemeasurable hmom
    (fun n Ws i => rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))
    (fun f Lf hf ε hε => ideal_lln_pw H hND (D := t + t + 1) (q := fun d u z => rowG c t u z d)
      (fun d => genPW_rowG H ht d) hf ε hε) (QG c t) hreg
  have e1 : eq c T (fun _ z => z (3 * t + 2)) = fun (n : ℕ) Ws i =>
      (∑ j, QG c t (rowG c t (aA c T Ws i) (aZ c T Ws i)) (rowG c t (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i
    exact aZ_bwd' Ws i t
  have e2 : iq c T Fs Gs (fun _ z => z (3 * t + 2)) = fun n Ws i => Outer.outerLim (stdPi (K T))
      (PhiG c T Fs Gs t) (QG c t) (rowG c t (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    funext n Ws i
    exact idZ_bwd hcons Ws i t
  unfold CQ
  rw [e1, e2]
  exact close_trans h1 h2

end Events

/-! ### The induction -/

section Ind

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)
  (hND : GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
  (hcons : Consistent c T Fs Gs)

include H hND hcons

omit H hND hcons in
lemma rowF_coord_close_pw {t : ℕ} (hS : StepsClose c T Fs Gs t) (hx : CQ c T Fs Gs fun u z => x1 c u z t)
    (d : Fin (t + t + 1)) : CQ c T Fs Gs fun u z => rowF c t u z d := by
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact (hS d h1).2.2.2.2.1
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact (hS (d - t) (by omega)).2.1
  simp only [if_neg h2]
  exact hx

omit H hND hcons in
lemma rowG_coord_close_pw {t : ℕ} (hS : StepsClose c T Fs Gs t) (hd : CQ c T Fs Gs fun u z => dd c u z t)
    (d : Fin (t + t + 1)) : CQ c T Fs Gs fun u z => rowG c t u z d := by
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact (hS d h1).2.2.2.2.1
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact (hS (d - t) (by omega)).2.1
  simp only [if_neg h2]
  exact hd

lemma step_h1_pw {t : ℕ} (htT : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (fI t)) :
    CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => x1 c u z t) := by
  have hh : CQ c T Fs Gs (fun u z => h1 c u z t) := by
    cases t with
    | zero =>
        have : (fun u z => h1 c u z 0) = fun (u : ℕ → ℝ) (_ : ℕ → ℝ) => u 0 := by
          funext u z
          exact h1_zero c u z
        rw [this]
        exact hcol 0 (by unfold fI; omega)
    | succ t =>
        have he : (fun u z => h1 c u z (t + 1)) = fun u z => h1 c u z t
            - c.η * adS c (fun r : Fin (t + 1) => d1 c u z r * c.dact (h1 c u z r)) := by
          funext u z
          exact h1_succ c u z t
        rw [he]
        obtain ⟨L, -, hL⟩ := adS_lip H.hc.β₂pos H.hc.β₂lt H.hc.εpos (c := c) (t + 1)
        refine CQ_sub (hS t (Nat.lt_succ_self t)).1 (CQ_const_mul (CQ_vec (fun r => ?_) hL) _)
        have hr := hS r (by have := r.isLt; omega)
        exact CQ_mul_bdd_pw H hND hr.2.2.2.2.2.1 (CQ_dact_h1 H hND (by have := r.isLt; omega) hr.1)
          (genPW_d1 H (by have := r.isLt; omega)) zero_le_one (fun u z => abs_dact_le H _)
  exact ⟨hh, CQ_comp hh (by rw [H.hc.act]; exact lip_relu)⟩

lemma step_mid_pw {t : ℕ} (ht : t ≤ T) (hS : StepsClose c T Fs Gs t) (hcol : ColsClose c T Fs Gs (oI t))
    (hx : CQ c T Fs Gs (fun u z => h1 c u z t) ∧ CQ c T Fs Gs (fun u z => x1 c u z t)) :
    CQ c T Fs Gs (fun _ z => z (3 * t)) ∧ CQ c T Fs Gs (fun u z => h2 c u z t) ∧
      CQ c T Fs Gs (fun u z => vv c u z t) ∧ ToZero (fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws) ∧
      CQ c T Fs Gs (fun u z => gV c u z t) ∧ CQ c T Fs Gs (fun u z => dd c u z t) := by
  have hact : GenX.Lip c.act := by rw [H.hc.act]; exact lip_relu
  have hz : CQ c T Fs Gs (fun _ z => z (3 * t)) :=
    close_fwd_event_pw H hND hcons ht (rowF_coord_close_pw hS hx.2)
  have hh2 : CQ c T Fs Gs (fun u z => h2 c u z t) :=
    CQ_sub (hcol (fI t) (by unfold fI oI; omega)) (CQ_const_mul hz c.η)
  have hv : CQ c T Fs Gs (fun u z => vv c u z t) := by
    refine CQ_sub (hcol 1 (by unfold oI; omega)) (CQ_const_mul (CQ_sum fun s => ?_) c.η)
    obtain ⟨L, -, hL⟩ := adS_lip H.hc.β₂pos H.hc.β₂lt H.hc.εpos (c := c) (s + 1)
    exact CQ_vec (fun r => (hS r (by have := r.isLt; have := s.isLt; omega)).2.2.2.2.2.2.1) hL
  have hout : ToZero (fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws) :=
    avg_close_ms (X := eq c T fun u z => vv c u z t) (X' := iq c T Fs Gs fun u z => vv c u z t)
      (Y := eq c T fun u z => c.act (h2 c u z t)) (Y' := iq c T Fs Gs fun u z => c.act (h2 c u z t))
      hv (CQ_comp hh2 hact) (msBdd_iq_pw H hND (genPW_vv H ht)) (msBdd_iq_pw H hND ((genPW_h2 H ht).fn hact))
  have hgV : CQ c T Fs Gs (fun u z => gV c u z t) :=
    CQ_dl_mul_pw H hND ht hout (CQ_comp hh2 hact) ((genPW_h2 H ht).fn hact)
  have hdd : CQ c T Fs Gs (fun u z => dd c u z t) := by
    have he : (fun u z => dd c u z t) = fun u z => c.dl (z (3 * t + 1)) * (vv c u z t * c.dact (h2 c u z t)) := by
      funext u z
      unfold dd
      ring
    rw [he]
    exact CQ_dl_mul_pw H hND ht hout (CQ_mul_bdd_pw H hND hv (CQ_dact_h2 H hND ht hh2) (genPW_vv H ht)
      zero_le_one (fun u z => abs_dact_le H _)) ((genPW_vv H ht).mul (genPW_dact_h2 H ht))
  exact ⟨hz, hh2, hv, hout, hgV, hdd⟩

lemma steps_close_pw : ∀ t ≤ T, ColsClose c T Fs Gs (fI t) → StepsClose c T Fs Gs t := by
  intro t
  induction t with
  | zero => intro _ _ r hr; omega
  | succ t ih =>
      intro ht hcol
      have hS := ih (by omega) fun s hs => hcol s (by unfold fI at *; omega)
      have hx := step_h1_pw H hND hcons (by omega) hS fun s hs => hcol s (by unfold fI at *; omega)
      obtain ⟨hz, hh2, hv, hout, hgV, hdd⟩ := step_mid_pw H hND hcons (by omega) hS
        (fun s hs => hcol s (by unfold fI oI at *; omega)) hx
      have hzb : CQ c T Fs Gs (fun _ z => z (3 * t + 2)) :=
        close_bwd_event_pw H hND hcons (by omega) (rowG_coord_close_pw hS hdd)
      have hd1 : CQ c T Fs Gs (fun u z => d1 c u z t) :=
        CQ_sub (hcol (bI t) (by unfold bI fI; omega)) (CQ_const_mul hzb c.η)
      intro r hr
      rcases (show r < t ∨ r = t by omega) with h | rfl
      · exact hS r h
      · exact ⟨hx.1, hx.2, hh2, hv, hdd, hd1, hgV, hz, hzb, hout⟩

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close_pw {k : ℕ} (hk : k < K T) (hcol : ColsClose c T Fs Gs k) :
    CQ c T Fs Gs fun u z => phiRow c k u z := by
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · have he : (fun u z => phiRow c k u z) = fun u z => x1 c u z ((k - 2) / 3) := by
      funext u z
      unfold phiRow
      rw [if_pos h0]
    rw [he]
    set t := (k - 2) / 3
    have hkt : k = fI t := by unfold fI; omega
    have htT : t ≤ T := by unfold K at hk; omega
    have hS := steps_close_pw H hND hcons t htT fun s hs => hcol s (by omega)
    exact (step_h1_pw H hND hcons htT hS fun s hs => hcol s (by omega)).2
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · have he : (fun u z => phiRow c k u z) = fun u z => dd c u z ((k - 2) / 3) := by
      funext u z
      unfold phiRow
      rw [if_neg h0, if_pos h2]
    rw [he]
    set t := (k - 2) / 3
    have hkt : k = bI t := by unfold bI; omega
    have htT : t < T := by unfold K at hk; omega
    have hS := steps_close_pw H hND hcons t htT.le fun s hs => hcol s (by unfold fI at hs; omega)
    have hx := step_h1_pw H hND hcons htT.le hS fun s hs => hcol s (by unfold fI at hs; omega)
    exact (step_mid_pw H hND hcons htT.le hS (fun s hs => hcol s (by unfold oI at hs; omega)) hx).2.2.2.2.2
  · have he : (fun u z => phiRow c k u z) = fun _ _ => 1 := by
      funext u z
      unfold phiRow
      rw [if_neg h0, if_neg h2]
    rw [he]
    exact CQ_const 1

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close_pw : ColsClose c T Fs Gs (K T) := by
  have h := gvars_msClose' (aMat T) aTr (Xexec c) (idX c Fs Gs) (K T) fun k hk hprev => by
    have hcol : ColsClose c T Fs Gs k := fun s hs => by
      have := hprev ⟨s, by omega⟩ hs
      refine close_of_eq ?_ ?_ this <;> funext n Ws i
      · show eg _ s = _
        simp only [eg, dif_pos (show s < K T by omega)]
      · show eg _ s = _
        simp only [eg, dif_pos (show s < K T by omega)]
    have hin := input_close_pw H hND hcons hk hcol
    refine close_of_eq ?_ ?_ hin
    · funext n Ws j
      exact (xin_Xexec c T Ws hk.le j)
    · funext n Ws j
      exact (xin_ideal c T Fs Gs Ws hk.le j)
  intro s hs
  refine close_of_eq ?_ ?_ (h ⟨s, hs⟩) <;> funext n Ws i
  · show eg _ s = _
    simp only [eg, dif_pos hs]
  · show eg _ s = _
    simp only [eg, dif_pos hs]

/-- **The executed output moments approach the ideal ones.** -/
theorem out_close_pw {t : ℕ} (ht : t ≤ T) : ToZero fun n Ws => outE c T t n Ws - outI c T Fs Gs t n Ws := by
  have hcols := gvars_close_pw H hND hcons
  have hS := steps_close_pw H hND hcons t ht fun s hs => hcols s (by unfold fI K at *; omega)
  have hx := step_h1_pw H hND hcons ht hS fun s hs => hcols s (by unfold fI K at *; omega)
  exact (step_mid_pw H hND hcons ht hS (fun s hs => hcols s (by unfold oI K at *; omega)) hx).2.2.2.1

end Ind

end TensorEngine.Programs.AdamRelu
