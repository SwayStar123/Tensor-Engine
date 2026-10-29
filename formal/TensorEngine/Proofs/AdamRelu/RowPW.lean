/- The row functions of the relu Adam program (`h1`, `x1`, `h2`, `vv`, `dd`, ... of `Programs/Adam/Defs.lean`) and
   the ideal events are piecewise-expressible (`PW`): relu' enters only through the unit steps of the
   pre-activations h1_r (in the Adam history of the first layer) and h2_r (in δh2_r), so the kinks of a row
   function of step t are the steps of h1_r, h2_r for r below t (or ≤ t for δh2_t).

   Generic part: the row u and the events z are functions U v, Zs v of the d variables v with piecewise
   coordinates; then every row function is, as soon as the events it reads are and the zero sets of the
   pre-activations it takes steps of are null (`NulAt`). Ideal part (stage a, variables v = (moments, row)): the
   row and moments are `rv v`, `mv v`, the ideal events `zv v`; with moments M v the events are piecewise
   (`pw_idealZ`: M = `mv`, or fixed moments for the frozen program) when the pre-activations h1_r, h2_r with
   3r + 3 ≤ a have no atom at 0 along the point map (`NullsAt`). -/
import TensorEngine.Proofs.AdamRelu.Cfg
import TensorEngine.Proofs.AdamRelu.PW

open MeasureTheory

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

section Row

variable {c : Cfg} {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin d → ℝ}
  {f : (Fin d → ℝ) → ℝ}

lemma PW.act (hc : RegR c) (hf : PW μ pt f) : PW μ pt fun v => c.act (f v) := by
  rw [hc.act]
  exact PW.fn lip_relu hf

lemma PW.dact (hc : RegR c) (hf : PW μ pt f) (h0 : NulAt μ pt f) : PW μ pt fun v => c.dact (f v) := by
  rw [hc.dact]
  exact hf.step h0

variable (hc : RegR c) {U Zs : (Fin d → ℝ) → ℕ → ℝ} (hU : ∀ b, PW μ pt fun v => U v b) {E : ℕ}
  (hZ : ∀ e < E, PW μ pt fun v => Zs v e)

include hU hZ in
lemma pw_d1 {s : ℕ} (h : 3 * s + 2 < E) : PW μ pt fun v => d1 c (U v) (Zs v) s := by
  unfold d1
  exact (hU _).sub ((PW.const _).mul (hZ _ h))

include hc hU hZ in
lemma pw_h1 : ∀ t, 3 * t ≤ E → (∀ r < t, NulAt μ pt fun v => h1 c (U v) (Zs v) r) →
    PW μ pt fun v => h1 c (U v) (Zs v) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht hn
  cases t with
  | zero =>
      simp only [h1_zero]
      exact hU 0
  | succ t =>
      simp only [h1_succ]
      obtain ⟨L, hL⟩ := hc.adS_pl (t + 1)
      refine (ih t (Nat.lt_succ_self t) (by omega) fun r hr => hn r (by omega)).sub
        ((PW.const _).mul (PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (t + 1)) v => d1 c (U v) (Zs v) r
          * c.dact (h1 c (U v) (Zs v) r)) fun r => ?_))
      have := r.isLt
      exact (pw_d1 hU hZ (by omega)).mul (PW.dact hc (ih r (by omega) (by omega) fun r' hr' => hn r' (by omega))
        (hn r (by omega)))

include hc hU hZ in
lemma pw_x1 {t : ℕ} (ht : 3 * t ≤ E) (hn : ∀ r < t, NulAt μ pt fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => x1 c (U v) (Zs v) t := by
  unfold x1
  exact PW.act hc (pw_h1 hc hU hZ t ht hn)

include hU hZ in
lemma pw_h2 {t : ℕ} (ht : 3 * t < E) : PW μ pt fun v => h2 c (U v) (Zs v) t := by
  unfold h2
  exact (hU _).sub ((PW.const _).mul (hZ _ ht))

include hc hU hZ in
lemma pw_gV {r : ℕ} (hr : 3 * r + 1 < E) : PW μ pt fun v => gV c (U v) (Zs v) r := by
  unfold gV
  exact (PW.fn hc.dl (hZ _ hr)).mul (PW.act hc (pw_h2 hU hZ (by omega)))

include hc hU hZ in
lemma pw_vv {t : ℕ} (ht : 3 * t ≤ E) : PW μ pt fun v => vv c (U v) (Zs v) t := by
  unfold vv
  refine (hU 1).sub ((PW.const _).mul (PW.sum fun s => ?_))
  obtain ⟨L, hL⟩ := hc.adS_pl (s + 1)
  refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (s + 1)) v => gV c (U v) (Zs v) r) fun r => ?_
  have := r.isLt
  have := s.isLt
  exact pw_gV hc hU hZ (by omega)

include hc hU hZ in
lemma pw_dd {t : ℕ} (ht : 3 * t + 1 < E) (hn : NulAt μ pt fun v => h2 c (U v) (Zs v) t) :
    PW μ pt fun v => dd c (U v) (Zs v) t := by
  unfold dd
  exact ((PW.fn hc.dl (hZ _ ht)).mul (pw_vv hc hU hZ (by omega))).mul
    (PW.dact hc (pw_h2 hU hZ (by omega)) hn)

include hc hU hZ in
lemma pw_phiRow (k : ℕ) (hk : k ≤ E + 2)
    (hn : ∀ r, 3 * r + 3 ≤ k → NulAt μ pt (fun v => h1 c (U v) (Zs v) r) ∧
      NulAt μ pt fun v => h2 c (U v) (Zs v) r) :
    PW μ pt fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · simp only [if_pos h0]
    exact pw_x1 hc hU hZ (by omega) fun r hr => (hn r (by omega)).1
  simp only [if_neg h0]
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · simp only [if_pos h2]
    exact pw_dd hc hU hZ (by omega) ((hn ((k - 2) / 3) (by omega)).2)
  simp only [if_neg h2]
  exact PW.const 1

include hc hU hZ in
lemma pw_psiRow (k : ℕ) (hk : k ≤ E + 2) : PW μ pt fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 3 = 1
  · simp only [if_pos h1]
    exact (pw_vv hc hU hZ (by omega)).mul (PW.act hc (pw_h2 hU hZ (by omega)))
  simp only [if_neg h1]
  exact PW.const 0

end Row

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {a : ℕ}

/-- The row of the variables v = (m_0..m_(a-1); g^0..g^(a-1)), by index. -/
def rv (v : Fin (a + a) → ℝ) : ℕ → ℝ := eg fun j : Fin a => v (Fin.natAdd a j)

/-- The moments of the variables v, by index. -/
def mv (v : Fin (a + a) → ℝ) : ℕ → ℝ := eg fun b : Fin a => v (Fin.castAdd a b)

/-- The ideal events of the variables v. -/
def zv (c : Cfg) (Fs Gs : OuterFns) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rv v) (mv v)

variable {Ω : Type*} [MeasurableSpace Ω]

lemma pw_rv {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ} (b : ℕ) : PW μ pt fun v => rv v b := by
  unfold rv eg
  by_cases h : b < a
  · simp only [dif_pos h]
    exact PW.var _
  · simp only [dif_neg h]
    exact PW.const 0

lemma pw_mv {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ} (b : ℕ) : PW μ pt fun v => mv v b := by
  unfold mv eg
  by_cases h : b < a
  · simp only [dif_pos h]
    exact PW.var _
  · simp only [dif_neg h]
    exact PW.const 0

/-- The pre-activations h1_r, h2_r of the ideal row with moments M v (3r + 3 ≤ a) have no atom at 0 along the
    point map. -/
def NullsAt (c : Cfg) (Fs Gs : OuterFns) (M : (Fin (a + a) → ℝ) → ℕ → ℝ) (μ : Measure Ω)
    (pt : Ω → Fin (a + a) → ℝ) : Prop :=
  ∀ r, 3 * r + 3 ≤ a → NulAt μ pt (fun v => h1 c (rv v) (idealZ c Fs Gs (rv v) (M v)) r) ∧
    NulAt μ pt fun v => h2 c (rv v) (idealZ c Fs Gs (rv v) (M v)) r

variable {c : Cfg} {Fs Gs : OuterFns} {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ}

/-- **Every ideal event up to e ≤ a is piecewise-expressible** (Fs_t, Gs_t Lipschitz) when the moments M v are:
    the moments of the variables (`mv`) or fixed ones (the frozen events). -/
theorem pw_idealZ (hc : RegR c) (hF : OuterPL Fs) (hG : OuterPL Gs) {M : (Fin (a + a) → ℝ) → ℕ → ℝ}
    (hM : ∀ b, PW μ pt fun v => M v b) (hN : NullsAt c Fs Gs M μ pt) :
    ∀ e, e ≤ a → PW μ pt fun v => idealZ c Fs Gs (rv v) (M v) e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro hea
  have hZ : ∀ e' < e, PW μ pt fun v => idealZ c Fs Gs (rv v) (M v) e' := fun e' he' => ih e' he' (he'.le.trans hea)
  have hq : (fun v : Fin (a + a) → ℝ => idealZ c Fs Gs (rv v) (M v) e)
      = fun v => evIdeal c Fs Gs (rv v) (M v) (idealZ c Fs Gs (rv v) (M v)) e := funext fun v => idealZ_eq Fs Gs _ _ e
  rw [hq]
  unfold evIdeal
  have := Nat.div_mul_le_self e 3
  have := Nat.mod_add_div e 3
  by_cases h0 : e % 3 = 0
  · simp only [if_pos h0]
    obtain ⟨L, hL⟩ := hF (e / 3)
    refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e / 3)) v => dd c (rv v) (idealZ c Fs Gs (rv v) (M v)) r)
      fun r => ?_
    have := r.isLt
    exact pw_dd hc pw_rv hZ (by omega) (hN r (by omega)).2
  simp only [if_neg h0]
  by_cases h1 : e % 3 = 1
  · simp only [if_pos h1]
    exact hM _
  simp only [if_neg h1]
  obtain ⟨L, hL⟩ := hG (e / 3)
  refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e / 3)) v => x1 c (rv v) (idealZ c Fs Gs (rv v) (M v)) r)
    fun r => ?_
  have := r.isLt
  exact pw_x1 hc pw_rv hZ (by omega) fun r' hr' => (hN r' (by omega)).1

end Ideal

end TensorEngine.Programs.AdamRelu
