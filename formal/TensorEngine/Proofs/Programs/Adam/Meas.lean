/- The executed Adam program's input map is measurable (`meas_Xexec`), so the exact resampling law
   (`GenX.resampleGen_law`, stated for any measurable input map) applies to the executed program.

   Every input is phiRow of the row and the events, built from act, act', ℓ' (measurable) and Adam's update
   (`adS`, measurable everywhere: division and square root are); the events are finite outer averages of these. -/
import TensorEngine.Proofs.Programs.Adam.Congr

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamMlp

section Meas

lemma measurable_adS (c : Cfg) (t : ℕ) : Measurable fun g : Fin t → ℝ => adS c g := by
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  unfold adS Training.adamUpd ema
  fun_prop

variable {c : Cfg} (ha : Measurable c.act) (hd : Measurable c.dact) (hl : Measurable c.dl)

local notation "RP" => (ℕ → ℝ) × (ℕ → ℝ)

include hd in
lemma measurable_h1 (t : ℕ) : Measurable fun p : RP => h1 c p.1 p.2 t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero =>
      simp only [h1_zero]
      fun_prop
  | succ t =>
      simp only [h1_succ, uCarry_adam, uDir_adam]
      refine (ih t (Nat.lt_succ_self t)).sub (measurable_const.mul ((measurable_adS c (t + 1)).comp ?_))
      refine measurable_pi_iff.2 fun r => ?_
      have hr := ih r r.isLt
      simp only [d1, mCarry_adam]
      fun_prop

include ha hd in
lemma measurable_x1 (t : ℕ) : Measurable fun p : RP => x1 c p.1 p.2 t :=
  ha.comp (measurable_h1 hd t)

lemma measurable_h2 (t : ℕ) : Measurable fun p : RP => h2 c p.1 p.2 t := by
  simp only [h2, mCarry_adam]
  fun_prop

include ha hl in
lemma measurable_vv (t : ℕ) : Measurable fun p : RP => vv c p.1 p.2 t := by
  simp only [vv, vCarry_adam, vDir_adam]
  refine ((measurable_pi_apply _).comp measurable_fst).sub (measurable_const.mul
    (Finset.measurable_sum _ fun s _ => (measurable_adS c _).comp (measurable_pi_iff.2 fun r => ?_)))
  have hr := measurable_h2 (c := c) r
  unfold gV
  fun_prop

include ha hd hl in
lemma measurable_dd (t : ℕ) : Measurable fun p : RP => dd c p.1 p.2 t := by
  have h2 := measurable_h2 (c := c) t
  have hv := measurable_vv ha hl (c := c) t
  unfold dd
  fun_prop

include ha hd hl in
lemma measurable_phiRow (k : ℕ) : Measurable fun p : RP => phiRow c k p.1 p.2 := by
  unfold phiRow
  split_ifs
  · exact measurable_x1 ha hd _
  · exact measurable_dd ha hd hl _
  · exact measurable_const

variable {n : ℕ}

lemma measurable_rowEval (i : Fin n) :
    Measurable fun p : (Fin n → ℕ → ℝ) × (Fin n → ℕ → ℝ) => (p.1 i, p.2 i) :=
  ((measurable_pi_apply i).comp measurable_fst).prodMk ((measurable_pi_apply i).comp measurable_snd)

include ha hd hl in
lemma measurable_qW (i j : Fin n) (s : ℕ) :
    Measurable fun p : (Fin n → ℕ → ℝ) × (Fin n → ℕ → ℝ) => qW c p.1 p.2 i j s := by
  unfold qW
  refine (measurable_adS c _).comp (measurable_pi_iff.2 fun r => ?_)
  have h1 := (measurable_dd ha hd hl (c := c) r).comp (measurable_rowEval i)
  have h2 := (measurable_x1 ha hd (c := c) r).comp (measurable_rowEval j)
  exact h1.mul h2

include ha hd hl in
lemma measurable_evExec (e : ℕ) (i : Fin n) :
    Measurable fun p : (Fin n → ℕ → ℝ) × (Fin n → ℕ → ℝ) => evExec c p.1 p.2 e i := by
  unfold evExec
  split_ifs
  · refine Measurable.div_const (Finset.measurable_sum _ fun j _ => Measurable.mul ?_ ?_) _
    · exact Finset.measurable_sum _ fun s _ => measurable_qW ha hd hl i j s
    · exact (measurable_x1 ha hd (c := c) _).comp (measurable_rowEval j)
  · refine Measurable.div_const (Finset.measurable_sum _ fun l _ => Measurable.mul ?_ ?_) _
    · exact (measurable_vv ha hl (c := c) _).comp (measurable_rowEval l)
    · exact ha.comp ((measurable_h2 (c := c) _).comp (measurable_rowEval l))
  · refine Measurable.div_const (Finset.measurable_sum _ fun l _ => Measurable.mul ?_ ?_) _
    · exact Finset.measurable_sum _ fun s _ => measurable_qW ha hd hl l i s
    · exact (measurable_dd ha hd hl (c := c) _).comp (measurable_rowEval l)

include ha hd hl in
lemma measurable_execZ {Ω : Type*} [MeasurableSpace Ω] {A : Ω → Fin n → ℕ → ℝ} (hA : Measurable A) (e : ℕ)
    (i : Fin n) : Measurable fun ω => execZ c (A ω) e i := by
  induction e using Nat.strong_induction_on generalizing i with
  | _ e ih =>
  have hz : (fun ω => execZ c (A ω) e i) = fun ω => evExec c (A ω)
      (fun i e' => if e' < e then execZ c (A ω) e' i else 0) e i := funext fun ω => by rw [execZ_unfold]
  rw [hz]
  have hZ : Measurable fun ω => fun (i : Fin n) (e' : ℕ) => if e' < e then execZ c (A ω) e' i else 0 := by
    refine measurable_pi_iff.2 fun l => measurable_pi_iff.2 fun e' => ?_
    by_cases he : e' < e
    · simp only [ite_eq_left he]
      exact ih e' he l
    · simp only [ite_eq_right he]
      exact measurable_const
  have hc := (measurable_evExec ha hd hl e i).comp (hA.prodMk hZ)
  exact hc

include ha hd hl in
/-- **The executed input map is measurable** (every input is a continuous function of the earlier columns: act, act',
    ℓ' and Adam's update are). -/
lemma meas_Xexec : GenX.Meas (Xexec c) := fun n a => by
  have hrow : ∀ j : Fin n, Measurable fun G : Fin n → Fin a → ℝ => eg (G j) := fun j => by
    refine measurable_pi_iff.2 fun b => ?_
    unfold eg
    by_cases hb : b < a
    · simp only [dite_eq_left hb]
      exact (measurable_pi_apply _).comp (measurable_pi_apply j)
    · simp only [dite_eq_right hb]
      exact measurable_const
  have hA : Measurable fun G : Fin n → Fin a → ℝ => fun i => eg (G i) := measurable_pi_iff.2 hrow
  refine measurable_pi_iff.2 fun j => ?_
  exact (measurable_phiRow ha hd hl a).comp ((hrow j).prodMk (measurable_pi_iff.2 fun e =>
    measurable_execZ ha hd hl hA e j))

end Meas

end TensorEngine.Programs.AdamMlp
