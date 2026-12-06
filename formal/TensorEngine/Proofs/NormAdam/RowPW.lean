/- The row functions of the NormAdam program (`h1`, the gain `gm`, `x1`, `h2`, `vv`, `dd`, `dA`, `gG`, ... of
   `Construction.lean`) and the ideal events are piecewise-expressible (`PW`) when act and the norm scale are Lipschitz
   and act' is a well-formed piecewise expression e (`fnE act' (var 0)` for a Lipschitz act', `step (var 0)` for
   relu'), as `AdamMlp.RowPW`. act' enters only through e(h1_r) (in the Adam histories of the first layer) and e(h2_r)
   (in δh2_r), so the kinks of a row function of step t are those of e along h1_r (r < t) and h2_r (r ≤ t).

   Generic part: the row u and the events z are functions U v, Zs v of the d variables v with piecewise coordinates;
   then every row function is, as soon as the events it reads are and e has no atom along the pre-activations it is
   applied to (`KinksBelow`). Ideal part (stage a, variables v = (moments, row)): with moments M v the events are
   piecewise (`pw_idealZ`). With the zero measure (no atom condition) the ideal program of every Lipschitz pair is a
   program with well-formed piecewise nonlinearities (`PairHyp.prog`). -/
import TensorEngine.Proofs.NormAdam.IdealPL
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth

section Row

variable {c : Cfg} [AdamMlp.Plan c.adam] {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin d → ℝ} {e : PExpr 1}

/-- e has no atom along h1_r (5r + 7 ≤ a) and h2_r (5r + 5 ≤ a): the kinks of the instructions below a. -/
def KinksBelow (c : Cfg) [AdamMlp.Plan c.adam] (e : PExpr 1) (μ : Measure Ω) (pt : Ω → Fin d → ℝ) (U Zs : (Fin d → ℝ) → ℕ → ℝ)
    (a : ℕ) : Prop :=
  ∀ r, (5 * r + 7 ≤ a → NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) ∧
    (5 * r + 5 ≤ a → NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) r)

lemma KinksBelow.mono {U Zs : (Fin d → ℝ) → ℕ → ℝ} {a b : ℕ} (hab : a ≤ b) (h : KinksBelow c e μ pt U Zs b) :
    KinksBelow c e μ pt U Zs a := fun r => ⟨fun hr => (h r).1 (hr.trans hab), fun hr => (h r).2 (hr.trans hab)⟩

variable (hc : EntryRegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) {U Zs : (Fin d → ℝ) → ℕ → ℝ}
  (hU : ∀ b, PW μ pt fun v => U v b) {E : ℕ} (hZ : ∀ e < E, PW μ pt fun v => Zs v e)

include hc hZ in
lemma pw_sc {t : ℕ} (h : 5 * t < E) : PW μ pt fun v => sc c (Zs v) t :=
  (hZ _ h).fn hc.scale

include hU hZ in
lemma pw_dx {t : ℕ} (h : 5 * t + 3 < E) : PW μ pt fun v => dx c (U v) (Zs v) t :=
  by
    simp only [dx, AdamMlp.mCarry_eq]
    exact ((PW.const _).mul (hU _)).sub ((PW.const _).mul (hZ _ h))

/-- dA_t and the gain gradient gG_t are piecewise given the pieces they read. -/
lemma pw_dA_of {t : ℕ} (hh : PW μ pt fun v => h1 c (U v) (Zs v) t) (hg : PW μ pt fun v => gm c (U v) (Zs v) t)
    (hx : PW μ pt fun v => dx c (U v) (Zs v) t) (hs : PW μ pt fun v => sc c (Zs v) t)
    (hz : PW μ pt fun v => Zs v (5 * t + 4)) (hca : Lip c.act) : PW μ pt fun v => dA c (U v) (Zs v) t := by
  unfold dA aa
  exact (((hg.mul hx).mul hs).sub (((hh.fn hca).mul hz).mul (hs.mul (hs.mul hs)))).congr fun v => by ring

lemma pw_gG_of {t : ℕ} (hh : PW μ pt fun v => h1 c (U v) (Zs v) t) (hx : PW μ pt fun v => dx c (U v) (Zs v) t)
    (hs : PW μ pt fun v => sc c (Zs v) t) (hca : Lip c.act) : PW μ pt fun v => gG c (U v) (Zs v) t := by
  unfold gG aa
  exact (hx.mul (hh.fn hca)).mul hs

include hc he hde hU hZ in
/-- The first layer and the gain, jointly (the recursion of `hg`), when e has no atom along the earlier h1_r. -/
lemma pw_hg : ∀ t, 5 * t ≤ E → (∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) →
    (PW μ pt fun v => h1 c (U v) (Zs v) t) ∧ PW μ pt fun v => gm c (U v) (Zs v) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht hn
  cases t with
  | zero =>
      simp only [h1_zero, gm_zero]
      exact ⟨hU 0, PW.const _⟩
  | succ t =>
      simp only [h1_succ, gm_succ, AdamMlp.uCarry_eq, AdamMlp.vCarry_eq]
      have hr : ∀ r : Fin (t + 1), ((PW μ pt fun v => h1 c (U v) (Zs v) r) ∧ PW μ pt fun v => gm c (U v) (Zs v) r) ∧
          (PW μ pt fun v => dx c (U v) (Zs v) r) ∧ PW μ pt fun v => sc c (Zs v) r := fun r => by
        have := r.isLt
        exact ⟨ih r (by omega) (by omega) fun r' hr' => hn r' (by omega), pw_dx hU hZ (by omega),
          pw_sc hc hZ (by omega)⟩
      obtain ⟨L, hL⟩ := AdamMlp.history_pl hc.adam.input t
      obtain ⟨Lv, hLv⟩ := AdamMlp.history_pl hc.adam.readout t
      have ht' := ih t (Nat.lt_succ_self t) (by omega) fun r hr => hn r (by omega)
      refine ⟨((PW.const _).mul ht'.1).sub ((PW.const _).mul (PW.comp ⟨L, 0, hL⟩
          (F := fun (r : Fin (t + 1)) v => c.dact (h1 c (U v) (Zs v) r) * dA c (U v) (Zs v) r) fun r => ?_)),
        ((PW.const _).mul ht'.2).sub ((PW.const _).mul (PW.comp ⟨Lv, 0, hLv⟩
          (F := fun (r : Fin (t + 1)) v => gG c (U v) (Zs v) r) fun r => ?_))⟩
      · obtain ⟨⟨hh, hg⟩, hx, hs⟩ := hr r
        have := r.isLt
        exact (PW.dact he hde hh (hn r (by omega))).mul
          (pw_dA_of hh hg hx hs (hZ _ (by omega)) hc.act)
      · obtain ⟨⟨hh, -⟩, hx, hs⟩ := hr r
        exact pw_gG_of hh hx hs hc.act

include hc he hde hU hZ in
lemma pw_h1 {t : ℕ} (ht : 5 * t ≤ E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => h1 c (U v) (Zs v) t :=
  (pw_hg hc he hde hU hZ t ht hn).1

include hc he hde hU hZ in
lemma pw_gm {t : ℕ} (ht : 5 * t ≤ E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => gm c (U v) (Zs v) t :=
  (pw_hg hc he hde hU hZ t ht hn).2

include hc he hde hU hZ in
lemma pw_aa {t : ℕ} (ht : 5 * t ≤ E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => aa c (U v) (Zs v) t :=
  (pw_h1 hc he hde hU hZ ht hn).fn hc.act

include hc he hde hU hZ in
lemma pw_dA {t : ℕ} (ht : 5 * t + 4 < E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => dA c (U v) (Zs v) t :=
  pw_dA_of (pw_h1 hc he hde hU hZ (by omega) hn) (pw_gm hc he hde hU hZ (by omega) hn) (pw_dx hU hZ (by omega))
    (pw_sc hc hZ (by omega)) (hZ _ ht) hc.act

include hc he hde hU hZ in
lemma pw_x1 {t : ℕ} (ht : 5 * t < E) (hn : ∀ r < t, NoKinkAlong μ pt e fun v => h1 c (U v) (Zs v) r) :
    PW μ pt fun v => x1 c (U v) (Zs v) t :=
  ((pw_gm hc he hde hU hZ ht.le hn).mul (pw_aa hc he hde hU hZ ht.le hn)).mul (pw_sc hc hZ ht)

include hU hZ in
lemma pw_h2 {t : ℕ} (ht : 5 * t + 1 < E) : PW μ pt fun v => h2 c (U v) (Zs v) t := by
  simp only [h2, AdamMlp.mCarry_eq]
  exact ((PW.const _).mul (hU _)).sub ((PW.const _).mul (hZ _ ht))

include hc hU hZ in
lemma pw_gV {r : ℕ} (hr : 5 * r + 2 < E) : PW μ pt fun v => gV c (U v) (Zs v) r := by
  unfold gV
  exact ((hZ _ hr).fn hc.dl).mul ((pw_h2 hU hZ (by omega)).fn hc.act)

include hc hU hZ in
lemma pw_vv {t : ℕ} (ht : 5 * t ≤ E) : PW μ pt fun v => vv c (U v) (Zs v) t := by
  simp only [vv, AdamMlp.vCarry_eq]
  refine ((PW.const _).mul (hU 1)).sub ((PW.const _).mul (PW.sum fun s => ?_))
  obtain ⟨L, hL⟩ := AdamMlp.history_pl hc.adam.readout s
  refine (PW.const _).mul (PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (s + 1)) v => gV c (U v) (Zs v) r) fun r => ?_)
  have := r.isLt
  have := s.isLt
  exact pw_gV hc hU hZ (by omega)

include hc he hde hU hZ in
lemma pw_dd {t : ℕ} (ht : 5 * t + 2 < E) (hn : NoKinkAlong μ pt e fun v => h2 c (U v) (Zs v) t) :
    PW μ pt fun v => dd c (U v) (Zs v) t := by
  unfold dd
  exact (((hZ _ ht).fn hc.dl).mul (pw_vv hc hU hZ (by omega))).mul
    (PW.dact he hde (pw_h2 hU hZ (by omega)) hn)

include hc he hde hU hZ in
lemma pw_phiRow (k : ℕ) (hk : k ≤ E + 2) (hn : KinksBelow c e μ pt U Zs k) :
    PW μ pt fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 5 = 1
  · simp only [ite_eq_left h1]
    exact pw_x1 hc he hde hU hZ (by omega) fun r hr => (hn r).1 (by omega)
  simp only [ite_eq_right h1]
  by_cases h3 : 2 ≤ k ∧ (k - 2) % 5 = 3
  · simp only [ite_eq_left h3]
    exact pw_dd hc he hde hU hZ (by omega) ((hn ((k - 2) / 5)).2 (by omega))
  simp only [ite_eq_right h3]
  exact PW.const 1

include hc he hde hU hZ in
lemma pw_psiRow (k : ℕ) (hk : k ≤ E + 2) (hn : KinksBelow c e μ pt U Zs k) :
    PW μ pt fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 5 = 0
  · simp only [ite_eq_left h0]
    have h := pw_aa hc he hde hU hZ (t := (k - 2) / 5) (by omega) fun r hr => (hn r).1 (by omega)
    exact (h.mul h).congr fun v => (sq _).symm
  simp only [ite_eq_right h0]
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 5 = 2
  · simp only [ite_eq_left h2]
    exact (pw_vv hc hU hZ (by omega)).mul ((pw_h2 hU hZ (by omega)).fn hc.act)
  simp only [ite_eq_right h2]
  by_cases h4 : 2 ≤ k ∧ (k - 2) % 5 = 4
  · simp only [ite_eq_left h4]
    exact ((pw_gm hc he hde hU hZ (by omega) fun r hr => (hn r).1 (by omega)).mul (pw_dx hU hZ (by omega))).mul
      (pw_aa hc he hde hU hZ (by omega) fun r hr => (hn r).1 (by omega))
  simp only [ite_eq_right h4]
  exact PW.const 0

end Row

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {a : ℕ}

/-- The ideal events of the variables, read at their moments. -/
abbrev zV (c : Cfg) [AdamMlp.Plan c.adam] (Fs Gs : OuterFns) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rowV v) (momV v)

variable {c : Cfg} [AdamMlp.Plan c.adam] {Fs Gs : OuterFns} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ}
  {e : PExpr 1}

/-- **Every ideal event up to e' ≤ B is piecewise-expressible** (Fs_t, Gs_t Lipschitz) when the moments M v are and e
    has no atom along the pre-activations below B. -/
theorem pw_idealZ (hc : EntryRegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) (hF : AdamMlp.OuterPL Fs)
    (hG : AdamMlp.OuterPL Gs) {M : (Fin (a + a) → ℝ) → ℕ → ℝ} (hM : ∀ b, PW μ pt fun v => M v b) {B : ℕ}
    (hN : KinksBelow c e μ pt rowV (fun v => idealZ c Fs Gs (rowV v) (M v)) B) :
    ∀ e', e' ≤ B → PW μ pt fun v => idealZ c Fs Gs (rowV v) (M v) e' := by
  intro e'
  induction e' using Nat.strong_induction_on with
  | _ e' ih =>
  intro hea
  have hZ : ∀ e'' < e', PW μ pt fun v => idealZ c Fs Gs (rowV v) (M v) e'' :=
    fun e'' he'' => ih e'' he'' (he''.le.trans hea)
  have hq : (fun v : Fin (a + a) → ℝ => idealZ c Fs Gs (rowV v) (M v) e')
      = fun v => evIdeal c Fs Gs (rowV v) (M v) (idealZ c Fs Gs (rowV v) (M v)) e' :=
    funext fun v => idealZ_eq Fs Gs _ _ e'
  rw [hq]
  unfold evIdeal
  have := Nat.div_mul_le_self e' 5
  have := Nat.mod_add_div e' 5
  by_cases h0 : e' % 5 = 0
  · simp only [ite_eq_left h0]
    exact hM _
  simp only [ite_eq_right h0]
  by_cases h1 : e' % 5 = 1
  · simp only [ite_eq_left h1]
    obtain ⟨L, hL⟩ := hF (e' / 5)
    refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e' / 5)) v => dd c (rowV v) (idealZ c Fs Gs (rowV v) (M v)) r)
      fun r => ?_
    have := r.isLt
    exact pw_dd hc he hde AdamMlp.pw_rowV hZ (by omega) ((hN r).2 (by omega))
  simp only [ite_eq_right h1]
  by_cases h2 : e' % 5 = 2
  · simp only [ite_eq_left h2]
    exact hM _
  simp only [ite_eq_right h2]
  by_cases h3 : e' % 5 = 3
  · simp only [ite_eq_left h3]
    obtain ⟨L, hL⟩ := hG (e' / 5)
    refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e' / 5)) v => x1 c (rowV v) (idealZ c Fs Gs (rowV v) (M v)) r)
      fun r => ?_
    have := r.isLt
    exact pw_x1 hc he hde AdamMlp.pw_rowV hZ (by omega) fun r' hr' => (hN r').1 (by omega)
  simp only [ite_eq_right h3]
  exact hM _

lemma atV_idealPhi (k : ℕ) : atV (idealPhi c Fs Gs k) = fun v => phiRow c k (rowV v) (zV c Fs Gs v) := rfl

lemma atV_idealPsi (k : ℕ) : atV (idealPsi c Fs Gs k) = fun v => psiRow c k (rowV v) (zV c Fs Gs v) := rfl

lemma kinksBelow_zero {d : ℕ} (B : ℕ) {U Zs : (Fin d → ℝ) → ℕ → ℝ} :
    KinksBelow c e (0 : Measure Unit) (fun _ => 0) U Zs B := fun _ =>
  ⟨fun _ => PExpr.noKinkAtom_zero _ e, fun _ => PExpr.noKinkAtom_zero _ e⟩

/-- A Lipschitz pair (Fs, Gs) for a configuration with act' the well-formed piecewise expression e. -/
structure PairHyp (c : Cfg) [AdamMlp.Plan c.adam] (e : PExpr 1) (Fs Gs : OuterFns) : Prop where
  hc : EntryRegA c
  he : e.WF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : AdamMlp.OuterPL Fs
  hG : AdamMlp.OuterPL Gs

/-- Every ideal event is a well-formed piecewise expression of the variables (no atom condition). -/
lemma PairHyp.pw0Z (H : PairHyp c e Fs Gs) (e' : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => zV c Fs Gs v e' :=
  pw_idealZ H.hc H.he H.hde H.hF H.hG AdamMlp.pw_momV (kinksBelow_zero e') e' le_rfl

/-- **The ideal program of a Lipschitz pair has well-formed piecewise nonlinearities** (no atom condition). -/
theorem PairHyp.prog (H : PairHyp c e Fs Gs) : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) :=
  ⟨fun k => by
    rw [atV_idealPhi]
    exact pw_phiRow H.hc H.he H.hde AdamMlp.pw_rowV (E := k) (fun e' _ => H.pw0Z e') k (by omega) (kinksBelow_zero _),
  fun k => by
    rw [atV_idealPsi]
    exact pw_psiRow H.hc H.he H.hde AdamMlp.pw_rowV (E := k) (fun e' _ => H.pw0Z e') k (by omega) (kinksBelow_zero _)⟩

end Ideal

end TensorEngine.Programs.NormAdamExec
