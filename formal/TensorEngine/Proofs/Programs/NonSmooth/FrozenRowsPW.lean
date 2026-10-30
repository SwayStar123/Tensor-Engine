/- The LLN for the rows of a frozen program with piecewise nonlinearities, no pivot hypothesis: the piecewise form of
   `GenX.frozen_rows_lln`, the second-row side of `GenX.RowsLLN` for the executed-vs-frozen closeness of a program
   whose nonlinearities have unit steps (act' = relu').

   A program (φ, ψ) is piecewise up to horizon K (`ProgPW`) when every φ_a, ψ_b is a well-formed piecewise expression
   (`PW` with the zero measure) and, for a < K and b ≤ K, one whose kinks have no atom at the stage-a limit point read
   off the top-stage limit row (`topPt`). Then the expressions realise (φ, ψ) exactly (`pwFun_eφ`) and satisfy
   `KinksOK` (by `kink_lift`), so the frozen program obeys the piecewise master theorem with no pivot hypothesis
   (`lln_frozen_expr`). For events Ev(row, moments) read at the limit moments, the frozen rows obey the LLN for every
   row functional q that is piecewise at the top-stage limit point (`GenPWAt`): `frozen_rows_lln_pw`. Closeness passes
   through a Lipschitz piecewise expression (act') of a close functional whose limit has no atom at its kinks
   (`rowClose_expr`). -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenClose
import TensorEngine.Proofs.Programs.NonSmooth.PW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-! ### Variables (moments, row) -/

section Vars

variable {a : ℕ}

/-- The moments of the variables v = (m_0..m_(a-1); g^0..g^(a-1)), by index. -/
def momV (v : Fin (a + a) → ℝ) : ℕ → ℝ := eg fun b : Fin a => v (Fin.castAdd a b)

/-- The row of the variables, by index. -/
def rowV (v : Fin (a + a) → ℝ) : ℕ → ℝ := eg fun j : Fin a => v (Fin.natAdd a j)

/-- A function of (moments, row) as a function of the variables. -/
def atV (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ) (v : Fin (a + a) → ℝ) : ℝ :=
  f (fun b => v (Fin.castAdd a b)) fun j => v (Fin.natAdd a j)

lemma rowV_append (m u : Fin a → ℝ) : rowV (Fin.append m u) = eg u := by
  funext b
  simp only [rowV, Fin.append_right]

lemma momV_append (m u : Fin a → ℝ) : momV (Fin.append m u) = eg m := by
  funext b
  simp only [momV, Fin.append_left]

lemma atV_append (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ) (m u : Fin a → ℝ) : atV f (Fin.append m u) = f m u := by
  simp only [atV, Fin.append_left, Fin.append_right]

end Vars

/-! ### Programs with piecewise nonlinearities up to a horizon -/

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ)

/-- The stage-a limit point read off the top-stage row ξ (a ≤ K): the stored limit moments m*_(<a) and the first a
    limit G-vars of the horizon-K program. -/
def topPt (a : ℕ) (h : a ≤ K) (ξ : Fin K → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K K) 4 b b)
    fun c : Fin a => zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ (Fin.castLE h c)

/-- The limit moments of horizon K, by index. -/
abbrev mS : ℕ → ℝ := fun b => pg (thetaStarG mat tr σ φ ψ K K) 4 b b

/-- The limit row of horizon K, by index. -/
abbrev uS (ξ : Fin K → ℝ) : ℕ → ℝ := eg (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ)

/-- Every nonlinearity of the program (φ, ψ) is a well-formed piecewise expression (no atom condition). -/
structure ProgWF : Prop where
  phi0 : ∀ a, PW (0 : Measure Unit) (fun _ => 0) (atV (φ a))
  psi0 : ∀ b, PW (0 : Measure Unit) (fun _ => 0) (atV (ψ b))

/-- The program (φ, ψ) is piecewise up to horizon K: well formed, and for a < K (b ≤ K) φ_a (ψ_b) is an expression
    whose kinks have no atom at the stage-a limit point. -/
structure ProgPW extends ProgWF φ ψ : Prop where
  phi : ∀ a (h : a < K), PW (stdPi K) (topPt mat tr σ φ ψ K a h.le) (atV (φ a))
  psi : ∀ b (h : b ≤ K), PW (stdPi K) (topPt mat tr σ φ ψ K b h) (atV (ψ b))

/-- A row functional q is piecewise at the top-stage limit point, with the events Ev read at the moments. -/
def GenPWAt (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) (q : GenX.RowFn) : Prop :=
  PW (stdPi K) (topPt mat tr σ φ ψ K K le_rfl) fun v => q (rowV v) (Ev (rowV v) (momV v))

lemma rowV_topPt (ξ : Fin K → ℝ) : rowV (topPt mat tr σ φ ψ K K le_rfl ξ) = uS mat tr σ φ ψ K ξ := by
  funext b
  simp only [rowV, topPt, Fin.append_right]
  rfl

lemma momV_topPt (ξ : Fin K → ℝ) : momV (topPt mat tr σ φ ψ K K le_rfl ξ) = mS mat tr σ φ ψ K := by
  funext b
  unfold momV eg topPt
  by_cases hb : b < K
  · simp only [dif_pos hb, Fin.append_left]
  · simp only [dif_neg hb, mS, pg]

lemma rowV_topPt_lt {a b : ℕ} (h : a ≤ K) (hb : b < a) (ξ : Fin K → ℝ) :
    rowV (topPt mat tr σ φ ψ K a h ξ) b = uS mat tr σ φ ψ K ξ b := by
  simp only [rowV, eg, topPt, dif_pos hb, dif_pos (hb.trans_le h), Fin.append_right]
  rfl

lemma momV_topPt_lt {a b : ℕ} (h : a ≤ K) (hb : b < a) (ξ : Fin K → ℝ) :
    momV (topPt mat tr σ φ ψ K a h ξ) b = mS mat tr σ φ ψ K b := by
  simp only [momV, eg, topPt, dif_pos hb, Fin.append_left]

variable {mat tr σ φ ψ K}

lemma GenPWAt.mul {Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ} {q r : GenX.RowFn} (hq : GenPWAt mat tr σ φ ψ K Ev q)
    (hr : GenPWAt mat tr σ φ ψ K Ev r) : GenPWAt mat tr σ φ ψ K Ev fun u z => q u z * r u z :=
  PW.mul hq hr

lemma GenPWAt.fn {Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ} {q : GenX.RowFn} (hq : GenPWAt mat tr σ φ ψ K Ev q) {g : ℝ → ℝ}
    (hg : Lip g) : GenPWAt mat tr σ φ ψ K Ev fun u z => g (q u z) :=
  PW.fn hg hq

/-- q ∘ e is piecewise at the top-stage limit point when q is and e has no atom along the limit of q. -/
lemma GenPWAt.expr {Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ} {q : GenX.RowFn} (hq : GenPWAt mat tr σ φ ψ K Ev q)
    {e : PExpr 1} (he : e.WF)
    (hk : e.NoKinkAtom (stdPi K) fun ξ => ![q (uS mat tr σ φ ψ K ξ) (Ev (uS mat tr σ φ ψ K ξ) (mS mat tr σ φ ψ K))]) :
    GenPWAt mat tr σ φ ψ K Ev fun u z => e.eval ![q u z] :=
  PW.expr he hq (by simpa only [NoKinkAlong, rowV_topPt, momV_topPt] using hk)

/-! ### The expressions of the program -/

section Choose

variable {N : ℕ} (f : (a : ℕ) → (Fin (a + a) → ℝ) → ℝ) (h0 : ∀ a, PW (0 : Measure Unit) (fun _ => 0) (f a))
  (pt : (a : ℕ) → a < N → (Fin K → ℝ) → Fin (a + a) → ℝ) (h : ∀ a (ha : a < N), PW (stdPi K) (pt a ha) (f a))

/-- Expressions of f_a, with no-atom kinks at pt a below N, well-formed beyond. -/
def choosePW (a : ℕ) : PExpr (a + a) := if ha : a < N then Classical.choose (h a ha) else Classical.choose (h0 a)

lemma choosePW_wf (a : ℕ) : (choosePW f h0 pt h a).WF := by
  unfold choosePW
  split_ifs with ha
  exacts [(Classical.choose_spec (h a ha)).1, (Classical.choose_spec (h0 a)).1]

lemma choosePW_eval (a : ℕ) (v : Fin (a + a) → ℝ) : (choosePW f h0 pt h a).eval v = f a v := by
  unfold choosePW
  split_ifs with ha
  exacts [(Classical.choose_spec (h a ha)).2.2 v, (Classical.choose_spec (h0 a)).2.2 v]

lemma choosePW_noKink {a : ℕ} (ha : a < N) : (choosePW f h0 pt h a).NoKinkAtom (stdPi K) (pt a ha) := by
  unfold choosePW
  rw [dif_pos ha]
  exact (Classical.choose_spec (h a ha)).2.1

end Choose

/-! ### The well-formed expressions -/

section WF

variable (H0 : ProgWF φ ψ)
include H0

/-- Expressions of φ, ψ (well formed, no atom condition). -/
def eφ0 (a : ℕ) : PExpr (a + a) := Classical.choose (H0.phi0 a)
def eψ0 (b : ℕ) : PExpr (b + b) := Classical.choose (H0.psi0 b)

lemma pwf_eφ0 : PWF (eφ0 H0) := fun a => (Classical.choose_spec (H0.phi0 a)).1

lemma pwf_eψ0 : PWF (eψ0 H0) := fun b => (Classical.choose_spec (H0.psi0 b)).1

lemma pwFun_eφ0 : pwFun (eφ0 H0) = φ := by
  funext a m u
  rw [pwFun, eφ0, (Classical.choose_spec (H0.phi0 a)).2.2, atV_append]

lemma pwFun_eψ0 : pwFun (eψ0 H0) = ψ := by
  funext b m u
  rw [pwFun, eψ0, (Classical.choose_spec (H0.psi0 b)).2.2, atV_append]

/-- The moment functions are measurable along every limit row map. -/
lemma ProgWF.measurable_psi (k : ℕ) (m : Fin k → ℝ) (θ : ParG k) :
    Measurable fun u : Fin k → ℝ => ψ k m (zG mat tr σ φ k θ u) := by
  have h := (measurable_pwFun (pwf_eψ0 H0) k m).comp (measurable_pi_iff.2 fun j =>
    measurable_stG mat tr σ _ (measurable_pwFun (pwf_eφ0 H0)) k θ j 0)
  rwa [pwFun_eψ0 H0, pwFun_eφ0 H0] at h

/-- The limit row map is measurable with polynomial growth. -/
lemma ProgWF.pb_zG (k : ℕ) (θ : ParG k) (s : Fin k) : PB fun ξ => zG mat tr σ φ k θ ξ s := by
  have h := pb_stG mat tr σ (pwf_eφ0 H0) k θ s 0
  rwa [pwFun_eφ0] at h

/-- A well-formed expression of the stage-a limit point is measurable with polynomial growth. -/
lemma ProgWF.pb_topPt {a : ℕ} (h : a ≤ K) (E : PExpr (a + a)) (hE : E.WF) :
    PB fun ξ => E.eval (topPt mat tr σ φ ψ K a h ξ) := by
  refine PB.eval (u := fun j ξ => topPt mat tr σ φ ψ K a h ξ j) (fun j => ?_) E hE
  induction j using Fin.addCases with
  | left b =>
      simp only [topPt, Fin.append_left]
      exact PB.const _
  | right c =>
      simp only [topPt, Fin.append_right]
      exact H0.pb_zG _ _ _

/-- A row functional piecewise at the top-stage limit point (any measure) is measurable with polynomial growth along
    the limit row. -/
lemma ProgWF.pb_row {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin (K + K) → ℝ}
    {Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ} {q : GenX.RowFn} (hq : PW μ pt fun v => q (rowV v) (Ev (rowV v) (momV v))) :
    PB fun ξ => q (uS mat tr σ φ ψ K ξ) (Ev (uS mat tr σ φ ψ K ξ) (mS mat tr σ φ ψ K)) := by
  obtain ⟨E, hwf, -, heq⟩ := hq
  simpa only [heq, rowV_topPt, momV_topPt] using H0.pb_topPt (mat := mat) (tr := tr) (σ := σ) le_rfl E hwf

end WF

lemma eg_momStar_eq :
    eg (fun b : Fin K => momStar mat tr σ φ ψ K b) = mS mat tr σ φ ψ K := by
  funext b
  by_cases hb : b < K
  · simp only [eg, dif_pos hb]
    exact (pg_star4_eq mat tr σ φ ψ hb).symm
  · simp only [eg, dif_neg hb, pg]

variable (H : ProgPW mat tr σ φ ψ K)

/-- The expressions of φ. -/
def eφ : (a : ℕ) → PExpr (a + a) :=
  choosePW (fun a => atV (φ a)) H.phi0 (fun a ha => topPt mat tr σ φ ψ K a ha.le) H.phi

/-- The expressions of ψ. -/
def eψ : (b : ℕ) → PExpr (b + b) :=
  choosePW (N := K + 1) (fun b => atV (ψ b)) H.psi0 (fun b hb => topPt mat tr σ φ ψ K b (Nat.le_of_lt_succ hb))
    fun b hb => H.psi b (Nat.le_of_lt_succ hb)

lemma pwf_eφ : PWF (eφ H) := choosePW_wf _ _ _ _

lemma pwf_eψ : PWF (eψ H) := choosePW_wf _ _ _ _

lemma pwFun_eφ : pwFun (eφ H) = φ := by
  funext a m u
  rw [pwFun, eφ, choosePW_eval, atV_append]

lemma pwFun_eψ : pwFun (eψ H) = ψ := by
  funext b m u
  rw [pwFun, eψ, choosePW_eval, atV_append]

lemma ptAt_eφ {a : ℕ} (ha : a ≤ K) :
    ptAt mat tr σ (eφ H) (thetaStarG mat tr σ (pwFun (eφ H)) (pwFun (eψ H)) K K) a ha = topPt mat tr σ φ ψ K a ha := by
  unfold ptAt topPt
  rw [pwFun_eφ, pwFun_eψ]

lemma kinksOK_eφ : KinksOK mat tr σ (eφ H) (eψ H) K := by
  refine ⟨fun a ha => (kink_lift mat tr σ (pwf_eφ H) (pwf_eφ H a) K ha.le).1 ?_,
    fun b hb => (kink_lift mat tr σ (pwf_eφ H) (pwf_eψ H b) K hb).1 ?_⟩
  · rw [ptAt_eφ H]
    exact choosePW_noKink (fun a => atV (φ a)) H.phi0 (fun a ha => topPt mat tr σ φ ψ K a ha.le) H.phi ha
  · rw [ptAt_eφ H]
    exact choosePW_noKink (fun b => atV (ψ b)) H.psi0 (fun b hb => topPt mat tr σ φ ψ K b (Nat.le_of_lt_succ hb))
      (fun b hb => H.psi b (Nat.le_of_lt_succ hb)) (Nat.lt_succ_of_le hb)

lemma limPt_eφ : limPt mat tr σ (eφ H) (eψ H) K K = topPt mat tr σ φ ψ K K le_rfl := by
  rw [← ptAt_eφ H le_rfl]
  funext ξ
  simp [ptAt, limPt]

/-! ### The LLN -/

variable (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ)

include H in
/-- **LLN for the rows of a frozen program with piecewise nonlinearities, no pivot hypothesis**: for row functionals
    piecewise at the top-stage limit point (events Ev read at the limit moments), (1/n) Σ_i f(q(row i)) →
    E f(q(limit row)). -/
theorem frozen_rows_lln_pw :
    RowsLLN (GenPWAt mat tr σ φ ψ K Ev)
      (fun n Ws i => eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i))
      (fun n Ws i => Ev (eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i)) (mS mat tr σ φ ψ K))
      (uS mat tr σ φ ψ K) fun ξ => Ev (uS mat tr σ φ ψ K ξ) (mS mat tr σ φ ψ K) := by
  refine ⟨fun q hq f Lf pf hf => ?_, fun q hq => ?_⟩
  · obtain ⟨E, hwf, hk, heq⟩ := PW.comp ⟨Lf, pf, hf⟩ (μ := stdPi K) (pt := topPt mat tr σ φ ψ K K le_rfl)
      (F := fun d v => q d (rowV v) (Ev (rowV v) (momV v))) hq
    have h := lln_frozen_expr (pwf_eφ H) (pwf_eψ H) (kinksOK_eφ H) le_rfl E hwf (by simpa only [limPt_eφ] using hk)
      (f := fun x => x) (plx_coord 0)
    rw [pwFun_eφ, pwFun_eψ, limPt_eφ] at h
    simp only [heq, rowV_append, momV_append, eg_momStar_eq, rowV_topPt, momV_topPt] at h
    exact h
  · exact H.pb_row hq

include H in
/-- **Closeness through a Lipschitz piecewise expression** (act' of a pre-activation): e(q) is close when q is and
    the kinks of e have no atom along the limit of q. -/
theorem rowClose_expr {A Z : Rows M} {q : GenX.RowFn}
    (hq : RowClose A Z (fun n Ws i => eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i))
      (fun n Ws i => Ev (eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i)) (mS mat tr σ φ ψ K)) q)
    (hqP : GenPWAt mat tr σ φ ψ K Ev q) {e : PExpr 1} (he : e.LipWF)
    (hk : e.NoKinkAtom (stdPi K) fun ξ => ![q (uS mat tr σ φ ψ K ξ) (Ev (uS mat tr σ φ ψ K ξ) (mS mat tr σ φ ψ K))]) :
    RowClose A Z (fun n Ws i => eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i))
      (fun n Ws i => Ev (eg (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i)) (mS mat tr σ φ ψ K))
      fun u z => e.eval ![q u z] := by
  induction e with
  | var j =>
      rw [Fin.fin_one_eq_zero j]
      exact hq
  | comp g args ih =>
      obtain ⟨⟨L, hL⟩, ha⟩ := he
      exact rowClose_vec (Q := fun i u z => (args i).eval ![q u z]) (fun i => ih i (ha i) (hk i))
        (g := g) (L := L) fun x y => by simpa only [pow_zero, mul_one] using hL x y
  | step κ ih =>
      exact (frozen_rows_lln_pw H Ev).rowClose_heav (ih he hk.1) (hqP.expr he.wf hk.1) hk.2

end TensorEngine.Programs.GenX.NonSmooth
