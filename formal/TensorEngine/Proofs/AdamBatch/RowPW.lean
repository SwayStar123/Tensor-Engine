/- The row functions of the batch Adam program (`h1`, `x1`, `h2`, `vv`, `dd`, ... of `Defs.lean`) and the ideal events
   are piecewise-expressible (`PW`) when act is Lipschitz and act' is a well-formed piecewise expression e (batch
   copy of `Programs/Adam/RowPW.lean`). act' enters only through e(h1_(r,b)) (in the Adam history of the first layer)
   and e(h2_(r,b)) (in δh2_(r,b)), so the kinks of a row function are those of e along h1_(r,b) (r below the step)
   and h2_(r,b) (slots below the instruction).

   Generic part: the row u and the events z are functions U v, Zs v of the variables v with piecewise coordinates;
   then every row function is, as soon as the events it reads are and e has no atom along the pre-activations it is
   applied to (`KinksBelow`). Ideal part (stage a, variables v = (moments, row), `NonSmooth.rowV`, `NonSmooth.momV`):
   with moments M v the events are piecewise (`pw_idealZ`). With the zero measure (no atom condition) the ideal
   program of every Lipschitz pair is a program with well-formed piecewise nonlinearities (`PairHyp.prog`). -/
import TensorEngine.Proofs.AdamBatch.OuterDefs
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

section Calc

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {m : ℕ} {pt : Ω → Fin m → ℝ}

lemma pw_sum_range {n : ℕ} {F : ℕ → (Fin m → ℝ) → ℝ} (hF : ∀ b < n, PW μ pt (F b)) :
    PW μ pt fun v => ∑ b ∈ range n, F b v :=
  (PW.sum (F := fun b : Fin n => F b) fun b => hF b b.isLt).congr fun v => Fin.sum_univ_eq_sum_range (fun b => F b v) n

lemma pw_div_const {f : (Fin m → ℝ) → ℝ} (hf : PW μ pt f) (a : ℝ) : PW μ pt fun v => f v / a :=
  (hf.mul (PW.const (1 / a))).congr fun _ => mul_one_div _ _

end Calc

section Row

variable {d : ℕ} {c : Cfg d} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {m : ℕ} {pt : Ω → Fin m → ℝ}
  {f : (Fin m → ℝ) → ℝ} {e : PExpr 1}

/-- e has no atom along h1_(r,b) (sI (r+1) ≤ N: read by hh_(r+1)) and along h2_(r,b) (fI r b < N), b < B. -/
def KinksBelow (c : Cfg d) (e : PExpr 1) (μ : Measure Ω) (pt : Ω → Fin m → ℝ)
    (U Zs : (Fin m → ℝ) → ℕ → ℝ) (N : ℕ) : Prop :=
  ∀ r b, b < c.B → (sI c.B d (r + 1) ≤ N → NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r b) ∧
    (fI c.B d r b < N → NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) r b)

lemma pw_dact (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) (hf : PW μ pt f) (hk : NoKinkAlong μ pt e f) :
    PW μ pt fun v => c.dact (f v) :=
  (hf.expr he hk).congr fun _ => hde _

variable (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) {U Zs : (Fin m → ℝ) → ℕ → ℝ}
  (hU : ∀ b, PW μ pt fun v => U v b) {E : ℕ} (hZ : ∀ e < E, PW μ pt fun v => Zs v e)

include hU hZ in
lemma pw_d1 {s b : ℕ} (h : eB c.B s b < E) : PW μ pt fun v => d1 c (U v) (Zs v) s b := by
  unfold d1
  exact (hU _).sub ((PW.const _).mul (hZ _ h))

include hc he hde hU hZ in
lemma pw_hh : ∀ t, 3 * (t * c.B) ≤ E →
    (∀ r < t, ∀ b < c.B, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r b) →
      ∀ j, PW μ pt fun v => hh c (U v) (Zs v) t j := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht hn j
  cases t with
  | zero =>
      simp only [hh_zero]
      exact hU j
  | succ t =>
      simp only [hh_succ]
      obtain ⟨L, hL⟩ := adS_pl hc (t + 1)
      have hm := slot_mono (B := c.B) (s := t) (t := t + 1) (by omega)
      refine (ih t (Nat.lt_succ_self t) (by omega) (fun r hr b hb => hn r (by omega) b hb) j).sub
        ((PW.const _).mul (PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (t + 1)) v =>
          (∑ b ∈ range c.B, d1 c (U v) (Zs v) r b * c.dact (h1of c (hh c (U v) (Zs v) r) b) * c.xs b j) / c.B)
          fun r => ?_))
      have hr := r.isLt
      have hmr := slot_mono (B := c.B) (s := r) (t := t + 1) (by omega)
      refine pw_div_const (pw_sum_range fun b hb => ?_) _
      have hlt := slot_lt (B := c.B) (r := r) (t := t + 1) (b := b) hr hb
      refine ((pw_d1 hU hZ (by unfold eB; omega)).mul ?_).mul (PW.const _)
      refine pw_dact he hde ?_ (hn r (by omega) b hb)
      exact PW.sum fun j' => (PW.const _).mul
        (ih r hr (by omega) (fun r' hr' b' hb' => hn r' (by omega) b' hb') j')

include hc he hde hU hZ in
lemma pw_h1 {t : ℕ} (b : ℕ) (ht : 3 * (t * c.B) ≤ E)
    (hn : ∀ r < t, ∀ b' < c.B, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r b') :
    PW μ pt fun v => h1 c (U v) (Zs v) t b := by
  unfold h1 h1of
  exact PW.sum fun j => (PW.const _).mul (pw_hh hc he hde hU hZ t ht hn j)

include hc he hde hU hZ in
lemma pw_x1 {t : ℕ} (b : ℕ) (ht : 3 * (t * c.B) ≤ E)
    (hn : ∀ r < t, ∀ b' < c.B, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r b') :
    PW μ pt fun v => x1 c (U v) (Zs v) t b :=
  (pw_h1 hc he hde hU hZ b ht hn).fn hc.act

include hU hZ in
lemma pw_h2 {t b : ℕ} (h : eF c.B t b < E) : PW μ pt fun v => h2 c (U v) (Zs v) t b := by
  unfold h2
  exact (hU _).sub ((PW.const _).mul (hZ _ h))

include hc hU hZ in
lemma pw_gV {r : ℕ} (hr : 3 * ((r + 1) * c.B) ≤ E) : PW μ pt fun v => gV c (U v) (Zs v) r := by
  unfold gV
  refine pw_div_const (pw_sum_range fun b hb => ?_) _
  have hlt := slot_lt (B := c.B) (r := r) (t := r + 1) (b := b) (by omega) hb
  exact ((hZ _ (by unfold eO; omega)).fn (hc.dl b hb)).mul
    ((pw_h2 hU hZ (t := r) (b := b) (by unfold eF; omega)).fn hc.act)

include hc hU hZ in
lemma pw_vv {t : ℕ} (ht : 3 * (t * c.B) ≤ E) : PW μ pt fun v => vv c (U v) (Zs v) t := by
  unfold vv
  refine (hU d).sub ((PW.const _).mul (PW.sum fun s => ?_))
  obtain ⟨L, hL⟩ := adS_pl hc (s + 1)
  refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (s + 1)) v => gV c (U v) (Zs v) r) fun r => ?_
  have := r.isLt
  have := s.isLt
  have hm := slot_succ_le (B := c.B) (s := r) (t := t) (by omega)
  exact pw_gV hc hU hZ (by omega)

include hc he hde hU hZ in
lemma pw_dd {t b : ℕ} (hb : b < c.B) (h : eO c.B t b < E) (hn : NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) t b) :
    PW μ pt fun v => dd c (U v) (Zs v) t b := by
  unfold dd
  have : 3 * (t * c.B) ≤ E := by unfold eO at h; omega
  exact (((hZ _ h).fn (hc.dl b hb)).mul (pw_vv hc hU hZ this)).mul
    (pw_dact he hde (pw_h2 hU hZ (by unfold eF eO at *; omega)) hn)

include hc he hde hU hZ in
lemma pw_phiRow (k : ℕ) (hk : k ≤ E + (d + 1)) (hn : KinksBelow c e μ pt U Zs k) :
    PW μ pt fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  have hdec := slot_decomp c.B ((k - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((k - (d + 1)) / 3)
  have hbB := bOf_lt c.Bpos ((k - (d + 1)) / 3)
  by_cases h0 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0
  · simp only [ite_eq_left h0]
    refine pw_x1 hc he hde hU hZ _ (by omega) fun r hr b hb => (hn r b hb).1 ?_
    have := slot_succ_le (B := c.B) (s := r) (t := tOf c.B ((k - (d + 1)) / 3)) hr
    unfold sI
    omega
  simp only [ite_eq_right h0]
  by_cases h2 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2
  · simp only [ite_eq_left h2]
    exact pw_dd hc he hde hU hZ hbB (by unfold eO; omega) ((hn _ _ hbB).2 (by unfold fI; omega))
  simp only [ite_eq_right h2]
  exact PW.const 1

include hc hU hZ in
lemma pw_psiRow (k : ℕ) (hk : k ≤ E + (d + 1)) : PW μ pt fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  have hdec := slot_decomp c.B ((k - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((k - (d + 1)) / 3)
  by_cases h1 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 1
  · simp only [ite_eq_left h1]
    exact (pw_vv hc hU hZ (by omega)).mul ((pw_h2 hU hZ (by unfold eF; omega)).fn hc.act)
  simp only [ite_eq_right h1]
  exact PW.const 0

include hc he hde hU hZ in
/-- The history entries of the rows of step t: δh2_(s,b') then x1_(s,b'), flat (the coordinates of `rowF`, `rowG`
    below tB + tB). -/
lemma pw_hist {t N : ℕ} (hn : KinksBelow c e μ pt U Zs N) (hN : sI c.B d t ≤ N)
    (hE : 3 * (t * c.B) ≤ E) (i : ℕ) (hi : i < t * c.B + t * c.B) :
    PW μ pt fun v => if i < t * c.B then dd c (U v) (Zs v) (i / c.B) (i % c.B)
      else x1 c (U v) (Zs v) ((i - t * c.B) / c.B) ((i - t * c.B) % c.B) := by
  by_cases h1 : i < t * c.B
  · simp only [ite_eq_left h1]
    have hr3 := slot_decomp c.B i
    unfold sI at hN
    refine pw_dd hc he hde hU hZ (Nat.mod_lt _ c.Bpos) (by unfold eO; unfold tOf bOf at *; omega)
      ((hn _ _ (Nat.mod_lt _ c.Bpos)).2 ?_)
    unfold fI
    unfold tOf bOf at *
    omega
  · simp only [ite_eq_right h1]
    have hr1 : (i - t * c.B) / c.B < t := tOf_lt (B := c.B) (p := i - t * c.B) (by omega)
    have hm := slot_mono (B := c.B) (s := (i - t * c.B) / c.B) (t := t) hr1.le
    refine pw_x1 hc he hde hU hZ _ (by omega) fun r hr b hb => (hn r b hb).1 ?_
    have := slot_succ_le (B := c.B) (s := r) (t := t) (by omega)
    unfold sI at *
    omega

include hc he hde hU hZ in
lemma pw_rowF {t N : ℕ} (b : ℕ) (hn : KinksBelow c e μ pt U Zs N) (hN : sI c.B d t ≤ N)
    (hE : 3 * (t * c.B) ≤ E) (i : Fin (t * c.B + t * c.B + 1)) : PW μ pt fun v => rowF c t b (U v) (Zs v) i := by
  unfold rowF
  by_cases h : (i : ℕ) < t * c.B + t * c.B
  · simp only [ite_eq_left h]
    exact pw_hist hc he hde hU hZ hn hN hE i h
  simp only [ite_eq_right h, ite_eq_right (show ¬ (i : ℕ) < t * c.B by omega)]
  refine pw_x1 hc he hde hU hZ b hE fun r hr b' hb' => (hn r b' hb').1 ?_
  have := slot_succ_le (B := c.B) (s := r) (t := t) hr
  unfold sI at *
  omega

include hc he hde hU hZ in
lemma pw_rowG {t N b : ℕ} (hb : b < c.B) (hn : KinksBelow c e μ pt U Zs N) (hN : fI c.B d t b < N)
    (hE : eO c.B t b < E) (i : Fin (t * c.B + t * c.B + 1)) : PW μ pt fun v => rowG c t b (U v) (Zs v) i := by
  have hs := sI_le_fI (B := c.B) (d := d) t b
  unfold rowG
  by_cases h : (i : ℕ) < t * c.B + t * c.B
  · simp only [ite_eq_left h]
    exact pw_hist hc he hde hU hZ hn (hs.trans hN.le) (by unfold eO at hE; omega) i h
  simp only [ite_eq_right h, ite_eq_right (show ¬ (i : ℕ) < t * c.B by omega)]
  exact pw_dd hc he hde hU hZ hb hE ((hn t b hb).2 hN)

end Row

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {d a : ℕ}

/-- The ideal events of the variables, read at their moments. -/
abbrev zV (c : Cfg d) (Fs Gs : OuterFns c.B) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rowV v) (momV v)

variable {c : Cfg d} {Fs Gs : OuterFns c.B} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
  {pt : Ω → Fin (a + a) → ℝ} {e : PExpr 1}

/-- **Every ideal event with e' + d + 1 ≤ N is piecewise-expressible** (Fs, Gs Lipschitz) when the moments M v are and
    e has no atom along the pre-activations below N. -/
theorem pw_idealZ (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) (hF : OuterPL Fs)
    (hG : OuterPL Gs) {M : (Fin (a + a) → ℝ) → ℕ → ℝ} (hM : ∀ b, PW μ pt fun v => M v b) {N : ℕ}
    (hN : KinksBelow c e μ pt rowV (fun v => idealZ c Fs Gs (rowV v) (M v)) N) :
    ∀ e', e' + (d + 1) ≤ N → PW μ pt fun v => idealZ c Fs Gs (rowV v) (M v) e' := by
  intro e'
  induction e' using Nat.strong_induction_on with
  | _ e' ih =>
  intro hea
  have hZ : ∀ e'' < e', PW μ pt fun v => idealZ c Fs Gs (rowV v) (M v) e'' :=
    fun e'' he'' => ih e'' he'' (by omega)
  have hq : (fun v : Fin (a + a) → ℝ => idealZ c Fs Gs (rowV v) (M v) e')
      = fun v => evIdeal c Fs Gs (rowV v) (M v) (idealZ c Fs Gs (rowV v) (M v)) e' :=
    funext fun v => idealZ_eq Fs Gs _ _ e'
  rw [hq]
  unfold evIdeal
  have hdec := slot_decomp c.B (e' / 3)
  have hle := tOf_mul_le c.B (e' / 3)
  have hbB := bOf_lt c.Bpos (e' / 3)
  by_cases h0 : e' % 3 = 0
  · simp only [ite_eq_left h0]
    obtain ⟨L, hL⟩ := hF (tOf c.B (e' / 3)) (bOf c.B (e' / 3)) hbB
    refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (tOf c.B (e' / 3) * c.B)) v =>
      dd c (rowV v) (idealZ c Fs Gs (rowV v) (M v)) (r / c.B) (r % c.B)) fun r => ?_
    have hrt := r.isLt
    have hr3 := slot_decomp c.B (r : ℕ)
    refine pw_dd hc he hde AdamMlp.pw_rowV hZ (Nat.mod_lt _ c.Bpos) (by unfold eO; unfold tOf bOf at *; omega)
      ((hN _ _ (Nat.mod_lt _ c.Bpos)).2 ?_)
    unfold fI
    unfold tOf bOf at *
    omega
  simp only [ite_eq_right h0]
  by_cases h1 : e' % 3 = 1
  · simp only [ite_eq_left h1]
    exact hM _
  simp only [ite_eq_right h1]
  obtain ⟨L, hL⟩ := hG (tOf c.B (e' / 3)) (bOf c.B (e' / 3)) hbB
  refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (tOf c.B (e' / 3) * c.B)) v =>
    x1 c (rowV v) (idealZ c Fs Gs (rowV v) (M v)) (r / c.B) (r % c.B)) fun r => ?_
  have hrt := r.isLt
  have hr3 := slot_decomp c.B (r : ℕ)
  have hr1 := tOf_lt (B := c.B) (p := (r : ℕ)) hrt
  have hm := slot_mono (B := c.B) (s := tOf c.B (r : ℕ)) (t := tOf c.B (e' / 3)) hr1.le
  refine pw_x1 hc he hde AdamMlp.pw_rowV hZ _ (by unfold tOf bOf at *; omega) fun r' hr' b' hb' => (hN r' b' hb').1 ?_
  have := slot_succ_le (B := c.B) (s := r') (t := tOf c.B (r : ℕ)) hr'
  unfold sI
  unfold tOf bOf at *
  omega

lemma atV_idealPhi (k : ℕ) : atV (idealPhi c Fs Gs k) = fun v => phiRow c k (rowV v) (zV c Fs Gs v) := rfl

lemma atV_idealPsi (k : ℕ) : atV (idealPsi c Fs Gs k) = fun v => psiRow c k (rowV v) (zV c Fs Gs v) := rfl

lemma kinksBelow_zero (N : ℕ) {U Zs : (Fin (a + a) → ℝ) → ℕ → ℝ} :
    KinksBelow c e (0 : Measure Unit) (fun _ => 0) U Zs N := fun _ _ _ =>
  ⟨fun _ => PExpr.noKinkAtom_zero _ e, fun _ => PExpr.noKinkAtom_zero _ e⟩

/-- A Lipschitz pair (Fs, Gs) for a configuration with act' the well-formed piecewise expression e. -/
structure PairHyp (c : Cfg d) (e : PExpr 1) (Fs Gs : OuterFns c.B) : Prop where
  hc : RegA c
  he : e.WF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : OuterPL Fs
  hG : OuterPL Gs

/-- Every ideal event is a well-formed piecewise expression of the variables (no atom condition). -/
lemma PairHyp.pw0Z (H : PairHyp c e Fs Gs) (e' : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => zV c Fs Gs v e' :=
  pw_idealZ H.hc H.he H.hde H.hF H.hG AdamMlp.pw_momV (kinksBelow_zero (e' + (d + 1))) e' le_rfl

/-- **The ideal program of a Lipschitz pair has well-formed piecewise nonlinearities** (no atom condition). -/
theorem PairHyp.prog (H : PairHyp c e Fs Gs) : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) :=
  ⟨fun k => by
    rw [atV_idealPhi]
    exact pw_phiRow H.hc H.he H.hde AdamMlp.pw_rowV (E := k) (fun e' _ => H.pw0Z e') k (by omega)
      (kinksBelow_zero _),
  fun k => by
    rw [atV_idealPsi]
    exact pw_psiRow H.hc AdamMlp.pw_rowV (E := k) (fun e' _ => H.pw0Z e') k (by omega)⟩

end Ideal

end TensorEngine.Programs.AdamBatch
