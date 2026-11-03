import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Bridge
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Regular
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Gates
import TensorEngine.Proofs.LearningRateTransfer.Instance.TransferTwoStep

/-! The gates of the two-step certificate: the interval formulas of `tools/order_one_cert/two_step.py`'s `base`,
`k_gates` and `run_check` (every moment from its channel totals and the ledgers `ledger_value`, `row_ledger`,
`column_ledger`, `final_ledger` at δ₀ = 1/4800, δ₁ = 1/2850), proved sound: from sound channels, the true q, β, α, χ,
K, then C, Q, D, F, ϱ, S₁₁, τ, ε, then k₀, k_h, m_B, m_N, Q₂ and f₂ at every s of a check's interval lie in their
enclosures (`base_sound`, `check_sound`), and the gates (with the inverses' and the channel boxes' checks the Lean side
needs) give `TwoStepBounds` (`bounds_of_checks`). -/

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check TensorEngine.LearningRateTransfer.Instance.Window

/-! ### Interval formulas -/

/-- δ₀ = 1/4800 (`two_step.T0`). -/
def t0I : Ival := Ival.ofRat (1 / 4800) (1 / 4800)

/-- δ₁ = 1/2850 (`two_step.T1`). -/
def t1I : Ival := Ival.ofRat (1 / 2850) (1 / 2850)

/-- The ledger at δ₀ (tanh) and δ₁ (d) (`generate.ledger`). -/
def ledger2 (Iq : Ival) : Ledger :=
  ⟨Ival.mul t0I (Ival.sqrt Iq), t1I, Ival.mul t1I (Ival.sub Ival.one Iq), Ival.inv Iq, Ival.sqrt Iq⟩

/-- |x| ≤ 1 for x ∈ I (`two_step.le_one`). -/
def leOne (I : Ival) : Bool := decide (I.mag ≤ Ival.one.hi)

/-- The base moments (`two_step.Base`). -/
structure Base where
  q : Ival
  beta : Ival
  alpha : Ival
  chi : Ival

/-- K = χ + β(q + α). -/
def Base.K (b : Base) : Ival := b.chi.add (b.beta.mul (b.q.add b.alpha))

/-- The first column: C, Q, D from the totals of `innerProg`, v₀ and J (`run_check`). -/
structure Col1 where
  C : Ival
  Q : Ival
  D : Ival
  v0 : Ival
  J : Ival

def col1Of (b : Base) (S : Ival) (T : List Ival) : Col1 :=
  let lg := ledger2 b.q
  let C := valC lg (nth Ival.zero T 0)
  let Q := valQ lg (nth Ival.zero T 1)
  let D := valD lg (nth Ival.zero T 2)
  ⟨C, Q, D, sigmaI lg C Q, JI S C D⟩

/-- The first row: F, ϱ, S₁₁, τ, ε from the totals of `rowProg` (`first_row_vals`), n = √(1 + s²χ), ω and α. -/
structure Row where
  F : Ival
  rho : Ival
  S11 : Ival
  tau : Ival
  eps : Ival
  n : Ival
  omega : Ival
  disp2 : Ival

def rowOf (b : Base) (S : Ival) (c : Col1) (T : List Ival) : Row :=
  let lg := ledger2 b.q
  let n2 := Ival.add Ival.one (Ival.mul (Ival.sq S) b.chi)
  let n := Ival.sqrt n2
  let F := widen (nth Ival.zero T 0)
    (Ival.add (Ival.mul t1I (absHull (Ival.mul S (Ival.add c.C c.D)))) (Ival.mul t0I (Ival.mul S lg.sq)))
  let rho := widen (nth Ival.zero T 1) (Ival.mul t1I (Ival.mul (Ival.sqrt b.beta) n))
  let S11 := widen (nth Ival.zero T 2) (Ival.mul (Ival.mul t1I (Ival.add (Ival.ofRat 2 2) t1I)) n2)
  ⟨F, rho, S11, widen (nth Ival.zero T 3) (Ival.mul (Ival.mul t1I lg.sq) n),
    widen (nth Ival.zero T 4) (Ival.mul t1I n), n, Ival.sub S11 (Ival.mul (Ival.sq rho) (Ival.inv b.beta)),
    Ival.mul S (Ival.sub Ival.one F)⟩

/-- The second column: k₀, k_h, m_B, m_N, Q₂ from the totals of `colProg` (`second_col_vals`), k⊥, ℓ₀, ℓ₁. -/
structure Col2 where
  k0 : Ival
  kh : Ival
  mB : Ival
  mN : Ival
  Q2 : Ival
  kperp : Ival
  ell0 : Ival
  ell1 : Ival

def col2Of (b : Base) (S : Ival) (c : Col1) (r : Row) (T : List Ival) : Col2 :=
  let lg := ledger2 b.q
  let so := Ival.sqrt r.omega
  let k0 := widen (nth Ival.zero T 0) (Ival.mul t0I lg.sq)
  let kh := widen (nth Ival.zero T 1) (Ival.mul t0I (Ival.sqrt c.Q))
  let mB := widen (nth Ival.zero T 2) (Ival.mul t0I (Ival.sqrt b.beta))
  let mN := widen (nth Ival.zero T 3) (Ival.mul (Ival.mul t1I (absHull r.disp2)) (Ival.mul so (Ival.sub Ival.one c.Q)))
  ⟨k0, kh, mB, mN, widen (Ival.sub Ival.one (nth Ival.zero T 4)) t1I, Ival.sub kh (Ival.mul (Ival.mul c.C lg.iq) k0),
    Ival.sub (Ival.add (Ival.mul mB (Ival.inv b.beta)) (Ival.mul S k0))
      (Ival.mul (Ival.mul r.rho mN) (Ival.inv (Ival.mul b.beta so))),
    Ival.add (Ival.mul mN (Ival.inv so)) (Ival.mul r.disp2 kh)⟩

/-- f₂ from the total of `finProg` and the output ledger (`f2_err`). -/
def f2Of (c : Col1) (r : Row) (k : Col2) (T : List Ival) : Ival :=
  widen (nth Ival.zero T 0) (Ival.add (Ival.mul t0I (Ival.add r.n (absHull r.disp2)))
    (Ival.mul t1I (Ival.add (Ival.add (Ival.mul (absHull k.kperp) (Ival.inv (Ival.mulNat (Ival.sqrt c.v0) 2)))
      (absHull k.ell0)) (absHull k.ell1))))

/-- |k⊥|/√v₀ + |ℓ₀| + |ℓ₁|, the parameter of the output envelope. -/
def envOf (c : Col1) (k : Col2) : Ival :=
  Ival.add (Ival.add (Ival.mul (absHull k.kperp) (Ival.inv (Ival.sqrt c.v0))) (absHull k.ell0)) (absHull k.ell1)

/-- The first nine parameters of the second column and the output (`run_check`'s `first`). -/
def firstOf (b : Base) (S : Ival) (c : Col1) (r : Row) : List Ival :=
  [S, b.q, b.beta, c.C, c.Q, c.D, r.F, r.rho, r.S11]

/-- The gates of one check (`two_step.gates` but the output's), the inverses the formulas take, and the channel
boxes' containing the formulas' parameter enclosures. -/
def checkGates (b : Base) (S : Ival) (c : Col1) (r : Row) (k : Col2) (B1 B2 B3 B4 : List Ival) : Bool :=
  c.v0.pos && r.omega.pos && leOne r.omega && r.F.hiLt 1 && leOne r.disp2 && (envOf c k).hiLt 8 && b.beta.pos &&
    leOne b.beta && S.pos && decide (S.hi ≤ (Ival.ofRat (7 / 4) (7 / 4)).hi) && b.q.invOk && b.beta.invOk &&
    (Ival.sqrt c.v0).invOk && (Ival.sqrt r.omega).invOk && (Ival.mul b.beta (Ival.sqrt r.omega)).invOk &&
    (Ival.mulNat (Ival.sqrt c.v0) 2).invOk && boxSub [b.beta, S] B1 && boxSub [S, b.q, c.C, c.Q, c.D] B2 &&
    boxSub (firstOf b S c r ++ [r.tau, r.eps]) B3 && boxSub (firstOf b S c r ++ [k.k0, k.kh, k.Q2, k.mB, k.mN]) B4

/-! ### Interval lemmas -/

lemma mem_t0 : t0I.Mem tol0 := Ival.mem_ofRat (by norm_num [tol0]) (by norm_num [tol0])

lemma mem_t1 : t1I.Mem tol1 := Ival.mem_ofRat (by norm_num [tol1]) (by norm_num [tol1])

lemma ledger2_mem {Iq : Ival} (hq : Iq.Mem q) (hinv : Iq.invOk = true) :
    (ledger2 Iq).ec.Mem (tol0 * Real.sqrt q) ∧ (ledger2 Iq).eq.Mem tol1 ∧ (ledger2 Iq).ed.Mem (tol1 * (1 - q)) ∧
      (ledger2 Iq).iq.Mem q⁻¹ ∧ (ledger2 Iq).sq.Mem (Real.sqrt q) :=
  ⟨Ival.mem_mul mem_t0 (Ival.mem_sqrt hq), mem_t1, Ival.mem_mul mem_t1 (Ival.memAt_sub Ival.mem_one hq),
    Ival.mem_inv hq hinv, Ival.mem_sqrt hq⟩

lemma leOne_sound {I : Ival} {x : ℝ} (h : leOne I = true) (hx : I.Mem x) : |x| ≤ 1 := by
  have h1 : (I.mag : ℝ) ≤ Ival.one.hi := by exact_mod_cast of_decide_eq_true h
  have h2 : (Ival.one.hi : ℝ) / 2 ^ P = 1 := by norm_num [Ival.one, Ival.ofInt, Ival.ofIntAt, Ival.pow2_eq, P]
  calc |x| ≤ (I.mag : ℝ) / 2 ^ P := Ival.abs_le_mag hx
    _ ≤ 1 := by
        rw [← h2]
        gcongr

lemma inBox_of_sub {l : List ℝ} {B box : List Ival} (hB : List.Forall₂ (fun I x => Ival.Mem I x) B l)
    (h : boxSub B box = true) : InBox box (params l) :=
  inBox_params (boxSub_forall₂ (f := id) (as := l) hB.flip h).flip

lemma forall₂_nth {α : Type} {R : α → Ival → Prop} :
    ∀ {as : List α} {T : List Ival}, List.Forall₂ R as T → ∀ (i : ℕ) (a : α), as[i]? = some a →
      R a (nth Ival.zero T i)
  | _, _, .cons h _, 0, _, ha => by
    obtain rfl := Option.some_inj.mp ha
    exact h
  | _, _, .cons _ t, i + 1, a, ha => forall₂_nth t i a ha

/-! ### The base channels -/

/-- The base moments lie in their enclosures. -/
def Base.Mem (b : Base) : Prop :=
  b.q.Mem Instance.q ∧ b.beta.Mem Instance.beta ∧ b.alpha.Mem Instance.alpha ∧ b.chi.Mem Instance.chi

/-- The base from the totals of q2Ch, beta2Ch, alphaCh, chiCh. -/
def baseOf (Tq Tb Ta Tc : List Ival) : Base := ⟨nth Ival.zero Tq 0, nth Ival.zero Tb 0, nth Ival.zero Ta 0,
  nth Ival.zero Tc 0⟩

/-- Their boxes contain [], [q], [1], [q]. -/
def baseBoxes (b : Base) (Bq Bb Ba Bc : List Ival) : Bool :=
  boxSub [] Bq && boxSub [b.q] Bb && boxSub [Ival.one] Ba && boxSub [b.q] Bc

theorem base_sound (hS : ChannelSound) {Bq Bb Ba Bc : List Ival} {cq cb ca cc : Channel}
    (hq : Channel.Ok4 qSplit Bq cq) (hb : Channel.Ok4 betaSplit Bb cb) (ha : Channel.Ok4 betaSplit Ba ca)
    (hc : Channel.Ok4 chiSplit Bc cc)
    (hg : baseBoxes (baseOf cq.total cb.total ca.total cc.total) Bq Bb Ba Bc = true) :
    (baseOf cq.total cb.total ca.total cc.total).Mem := by
  simp only [baseBoxes, Bool.and_eq_true] at hg
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hg
  have mq : (nth Ival.zero cq.total 0).Mem q := forall₂_nth (hS _ _ _ hq _ (inBox_of_sub (l := []) .nil h1) _
    (List.forall_mem_singleton.2 reg1_tanh_sq) (computes_q _)) 0 _ rfl
  refine ⟨mq, forall₂_nth (hS _ _ _ hb _ (inBox_of_sub (.cons mq .nil) h2) _
    (List.forall_mem_singleton.2 (reg1_d_sq q)) (computes_beta _)) 0 _ rfl, ?_, forall₂_nth (hS _ _ _ hc _
    (inBox_of_sub (.cons mq .nil) h4) _ (List.forall_mem_singleton.2 (reg1_tanh_sq_mul q)) (computes_chi _)) 0 _ rfl⟩
  have h := forall₂_nth (hS _ _ _ ha _ (inBox_of_sub (.cons Ival.mem_one .nil) h3) _
    (List.forall_mem_singleton.2 (reg1_d_sq 1)) (computes_beta _)) 0 _ rfl
  simp only [Real.sqrt_one, one_mul] at h
  exact h

/-! ### One check -/

lemma hi_seven_fourths : ((Ival.ofRat (7 / 4) (7 / 4)).hi : ℝ) / 2 ^ P = 7 / 4 := by
  have h : (Ival.ofRat (7 / 4) (7 / 4)).hi = 32281802128991715328 := by decide +kernel
  rw [h]
  norm_num [P]

/-- The gates of a check at an enclosure S give, at every s ∈ S, F(s) < 1, ω(s) > 0 and the f₂ enclosure. -/
theorem check_sound (hS : ChannelSound) (hS2 : Channel2Sound) {b : Base} (hb : b.Mem) {S : Ival}
    {B1 B2 B3 B4 : List Ival} {c1 r1 : Channel} {c2 f1 : Channel2} (h1 : Channel.Ok4 innerSplit B1 c1)
    (h2 : Channel.Ok4 rowSplit B2 r1) (h3 : c2.Ok colSplit B3) (h4 : f1.Ok finSplit B4) {c : Col1} {r : Row}
    {k : Col2} (hc : c = col1Of b S c1.total) (hr : r = rowOf b S c r1.total) (hk : k = col2Of b S c r c2.total)
    (hg : checkGates b S c r k B1 B2 B3 B4 = true) {s : ℝ} (hs : S.Mem s) :
    F s < 1 ∧ 0 < omega s ∧ (f2Of c r k f1.total).Mem (f2 s) := by
  subst hc hr hk
  obtain ⟨hq, hβ, hα0, hχ⟩ := hb
  simp only [checkGates, Bool.and_eq_true, decide_eq_true_eq] at hg
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨-, g2⟩, g3⟩, g4⟩, g5⟩, g6⟩, -⟩, -⟩, g9⟩, g10⟩, g11⟩, g12⟩, g13⟩, g14⟩, g15⟩, g16⟩,
    hb1⟩, hb2⟩, hb3⟩, hb4⟩ := hg
  have hs0 : 0 < s := Ival.pos_sound g9 hs
  have hs4 : s ≤ 7 / 4 := by
    have h := hs.2
    have h' : (S.hi : ℝ) / 2 ^ P ≤ ((Ival.ofRat (7 / 4) (7 / 4)).hi : ℝ) / 2 ^ P := by
      gcongr
    rw [hi_seven_fourths] at h'
    linarith
  have hsne : s ≠ 0 := hs0.ne'
  have habs : |s| ≤ 7 / 4 := (abs_of_pos hs0).trans_le hs4
  have hv := residual_variance_pos hsne
  obtain ⟨hec, heq, hed, hiq, hsq⟩ := ledger2_mem hq g11
  -- the first column
  have m1 := hS _ _ _ h1 _ (inBox_of_sub (l := [beta, s]) (.cons hβ (.cons hs .nil)) hb1)
    [cInt beta s, qInt beta s, dInt beta s] (by
      obtain ⟨r0, r1, r2⟩ := reg1_inner beta_pos.le beta_le_one (by linarith [habs])
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨r0, r1, r2⟩) (computes_inner _)
  obtain ⟨hLC, hLQ, hLD⟩ := ledger_value approx_two_step conv_identities s
  have hC : (col1Of b S c1.total).C.Mem (C s) := mem_widen (forall₂_nth m1 0 _ rfl) hec hLC
  have hQ : (col1Of b S c1.total).Q.Mem (Q s) :=
    mem_widen (Ival.memAt_sub Ival.mem_one (forall₂_nth m1 1 _ rfl)) heq hLQ
  have hD : (col1Of b S c1.total).D.Mem (D s) := mem_widen (forall₂_nth m1 2 _ rfl) hed hLD
  have hv0 : (col1Of b S c1.total).v0.Mem (sigmaSq s) := by
    rw [sigmaSq, div_eq_mul_inv]
    exact Ival.memAt_sub hQ (Ival.mem_mul (Ival.mem_sq hC) hiq)
  have hJ : (col1Of b S c1.total).J.Mem (J s) := Ival.mem_mul hs (Ival.memAt_add hC hD)
  -- the first row
  set c := col1Of b S c1.total
  obtain ⟨o1, o2, o3, o4⟩ := reg1_row (dd := D s) hv habs q_le_one
  have m2 := hS _ _ _ h2 _ (inBox_of_sub (l := [s, q, C s, Q s, D s])
    (.cons hs (.cons hq (.cons hC (.cons hQ (.cons hD .nil))))) hb2)
    [outerInt s q (C s) (D s) (rawV0 q (C s) (Q s)), rhoInt s q (C s) (Q s) (D s), s11Int s q (C s) (Q s) (D s),
      tauInt s q (C s) (Q s) (D s), epsInt s q (C s) (Q s) (D s)] (by
      have o0 := Regular.reg1 (integrand_regular.2.2.2 s q (C s) (D s) (rawV0 q (C s) (Q s))
        (by linarith [habs]) (C_bound s) (D_bounds s).1 (D_bounds s).2 hv.le)
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨o0, o1, o2, o3, o4⟩) (computes_row _)
  obtain ⟨hLF, hLr, hLS, hLt, hLe⟩ := row_ledger approx_two_step hsne
  have hn2 : (Ival.add Ival.one (Ival.mul (Ival.sq S) b.chi)).Mem (1 + s ^ 2 * chi) :=
    Ival.memAt_add Ival.mem_one (Ival.mem_mul (Ival.mem_sq hs) hχ)
  have hn : (rowOf b S c r1.total).n.Mem (rowN s) := Ival.mem_sqrt hn2
  have hF : (rowOf b S c r1.total).F.Mem (F s) := mem_widen (forall₂_nth m2 0 _ rfl)
    (Ival.memAt_add (Ival.mem_mul mem_t1 (mem_absHull hJ))
      (by simpa only [abs_of_pos hs0] using Ival.mem_mul mem_t0 (Ival.mem_mul hs hsq))) hLF
  have hrho : (rowOf b S c r1.total).rho.Mem (rho s) := mem_widen (forall₂_nth m2 1 _ rfl)
    (Ival.mem_mul mem_t1 (Ival.mem_mul (Ival.mem_sqrt hβ) hn)) (hLr.trans_eq (by ring))
  have hS11 : (rowOf b S c r1.total).S11.Mem (S11 s) := mem_widen (forall₂_nth m2 2 _ rfl)
    (Ival.mem_mul (Ival.mem_mul mem_t1 (Ival.memAt_add (by simpa using Ival.mem_rat 2) mem_t1)) hn2) hLS
  have htau : (rowOf b S c r1.total).tau.Mem (tau s) := mem_widen (forall₂_nth m2 3 _ rfl)
    (Ival.mem_mul (Ival.mem_mul mem_t1 hsq) hn) hLt
  have heps : (rowOf b S c r1.total).eps.Mem (epsE s) := mem_widen (forall₂_nth m2 4 _ rfl)
    (Ival.mem_mul mem_t1 hn) hLe
  have hω : (rowOf b S c r1.total).omega.Mem (omega s) := by
    rw [omega, div_eq_mul_inv]
    exact Ival.memAt_sub hS11 (Ival.mem_mul (Ival.mem_sq hrho) (Ival.mem_inv hβ g12))
  have hα : (rowOf b S c r1.total).disp2.Mem (disp2 s) := Ival.mem_mul hs (Ival.memAt_sub Ival.mem_one hF)
  have hα1 := leOne_sound g5 hα
  have hω1 : omega s ≤ 1 := (abs_le.mp (leOne_sound g3 hω)).2
  -- the second column
  set r := rowOf b S c r1.total
  obtain ⟨p0, p1, p2, p3, p4⟩ := reg2_col s hα1 hω1
  have m3 := hS2 _ _ _ h3 _ (inBox_of_sub (l := [s, q, beta, C s, Q s, D s, F s, rho s, S11 s, tau s, epsE s])
    (B := [S, b.q, b.beta, c.C, c.Q, c.D, r.F, r.rho, r.S11, r.tau, r.eps])
    (.cons hs (.cons hq (.cons hβ (.cons hC (.cons hQ (.cons hD (.cons hF (.cons hrho (.cons hS11 (.cons htau
      (.cons heps .nil))))))))))) hb3) _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
      exact ⟨p0, p1, p2, p3, p4⟩) (computes_col _)
  obtain ⟨hL0, hLh, hLB, hLN, hLG⟩ := column_ledger approx_two_step s
  have hk0 : (col2Of b S c r c2.total).k0.Mem (k0 s) :=
    mem_widen (forall₂_nth m3 0 _ rfl) (Ival.mem_mul mem_t0 hsq) hL0
  have hkh : (col2Of b S c r c2.total).kh.Mem (kh s) :=
    mem_widen (forall₂_nth m3 1 _ rfl) (Ival.mem_mul mem_t0 (Ival.mem_sqrt hQ)) hLh
  have hmB : (col2Of b S c r c2.total).mB.Mem (mB s) :=
    mem_widen (forall₂_nth m3 2 _ rfl) (Ival.mem_mul mem_t0 (Ival.mem_sqrt hβ)) hLB
  have hmN : (col2Of b S c r c2.total).mN.Mem (mN s) := mem_widen (forall₂_nth m3 3 _ rfl)
    (Ival.mem_mul (Ival.mem_mul mem_t1 (mem_absHull hα))
      (Ival.mem_mul (Ival.mem_sqrt hω) (Ival.memAt_sub Ival.mem_one hQ))) (hLN.trans_eq (by ring))
  have hQ2 : (col2Of b S c r c2.total).Q2.Mem (Q2 s) :=
    mem_widen (Ival.memAt_sub Ival.mem_one (forall₂_nth m3 4 _ rfl)) mem_t1 hLG
  have hkp : (col2Of b S c r c2.total).kperp.Mem (kperp s) := by
    rw [kperp, div_eq_mul_inv]
    exact Ival.memAt_sub hkh (Ival.mem_mul (Ival.mem_mul hC hiq) hk0)
  have hl0 : (col2Of b S c r c2.total).ell0.Mem (ell0 s) := by
    rw [ell0, div_eq_mul_inv, div_eq_mul_inv]
    exact Ival.memAt_sub (Ival.memAt_add (Ival.mem_mul hmB (Ival.mem_inv hβ g12)) (Ival.mem_mul hs hk0))
      (Ival.mem_mul (Ival.mem_mul hrho hmN) (Ival.mem_inv (Ival.mem_mul hβ (Ival.mem_sqrt hω)) g15))
  have hl1 : (col2Of b S c r c2.total).ell1.Mem (ell1 s) := by
    rw [ell1, div_eq_mul_inv]
    exact Ival.memAt_add (Ival.mem_mul hmN (Ival.mem_inv (Ival.mem_sqrt hω) g14)) (Ival.mem_mul hα hkh)
  set k := col2Of b S c r c2.total
  have hE : (envOf c k).Mem (|kperp s| / Real.sqrt (sigmaSq s) + |ell0 s| + |ell1 s|) := by
    rw [div_eq_mul_inv]
    exact Ival.memAt_add (Ival.memAt_add (Ival.mem_mul (mem_absHull hkp) (Ival.mem_inv (Ival.mem_sqrt hv0) g13))
      (mem_absHull hl0)) (mem_absHull hl1)
  have henv : |kperp s| / Real.sqrt (sigmaSq s) + |ell0 s| + |ell1 s| < 8 := by
    simpa using Ival.hiLt_sound g6 hE
  -- the output
  have m4 := hS2 _ _ _ h4 _ (inBox_of_sub
    (l := [s, q, beta, C s, Q s, D s, F s, rho s, S11 s, k0 s, kh s, Q2 s, mB s, mN s])
    (B := [S, b.q, b.beta, c.C, c.Q, c.D, r.F, r.rho, r.S11, k.k0, k.kh, k.Q2, k.mB, k.mN])
    (.cons hs (.cons hq (.cons hβ (.cons hC (.cons hQ (.cons hD (.cons hF (.cons hrho (.cons hS11 (.cons hk0
      (.cons hkh (.cons hQ2 (.cons hmB (.cons hmN .nil)))))))))))))) hb4) _ (by
      simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq]
      exact reg2_fin hsne habs hα1 henv) (computes_fin _)
  have hkp2 : (Ival.mul (absHull k.kperp) (Ival.inv (Ival.mulNat (Ival.sqrt c.v0) 2))).Mem
      (|kperp s| / (2 * Real.sqrt (sigmaSq s))) := by
    have h := Ival.mem_mul (mem_absHull hkp) (Ival.mem_inv (Ival.memAt_mulNat (Ival.mem_sqrt hv0) 2) g16)
    rwa [show |kperp s| * (Real.sqrt (sigmaSq s) * ((2 : ℕ) : ℝ))⁻¹ = |kperp s| / (2 * Real.sqrt (sigmaSq s)) by
      push_cast
      ring] at h
  refine ⟨by simpa using Ival.hiLt_sound g4 hF, Ival.pos_sound g2 hω, mem_widen (forall₂_nth m4 0 _ rfl)
    (Ival.memAt_add (Ival.mem_mul mem_t0 (Ival.memAt_add hn (mem_absHull hα)))
      (Ival.mem_mul mem_t1 (Ival.memAt_add (Ival.memAt_add hkp2 (mem_absHull hl0)) (mem_absHull hl1))))
    (final_ledger approx_two_step hsne)⟩

/-! ### The whole certificate -/

/-- The K gates (`two_step.k_gates`): 7829/10⁴ < K < 7832/10⁴, and 1/K at least 1/15000 inside J. -/
def kGates (K : Ival) : Bool :=
  K.loGt (7829 / 10000) && K.hiLt (7832 / 10000) && K.hiLt (14685000 / 18750979) &&
    K.loGt (117435000 / 149992171)

/-- The output gates (`two_step.gates`'s "f2"): f₂(7/5) < 1, f₂(7/4) > 1, f₂ < 49/50 on J. -/
def outGates (lo hi J : Ival) : Bool := lo.hiLt 1 && hi.loGt 1 && J.hiLt (49 / 50)

lemma K_mem {b : Base} (hb : b.Mem) : b.K.Mem K :=
  Ival.memAt_add hb.2.2.2 (Ival.mem_mul hb.2.1 (Ival.memAt_add hb.1 hb.2.2.1))

/-- The K and output gates and the three checks' conclusions give `TwoStepBounds`. -/
theorem bounds_of_checks {b : Base} (hb : b.Mem) (hK : kGates b.K = true) {flo fhi fJ : Ival}
    (hlo : F (7 / 5) < 1 ∧ 0 < omega (7 / 5) ∧ flo.Mem (f2 (7 / 5)))
    (hhi : F (7 / 4) < 1 ∧ 0 < omega (7 / 4) ∧ fhi.Mem (f2 (7 / 4)))
    (hJ : ∀ s ∈ Icc (1250 / 979 : ℝ) (10000 / 7829), F s < 1 ∧ 0 < omega s ∧ fJ.Mem (f2 s))
    (hout : outGates flo fhi fJ = true) : TwoStepBounds := by
  simp only [kGates, outGates, Bool.and_eq_true] at hK hout
  obtain ⟨⟨-, hK1⟩, hK2⟩ := hK
  obtain ⟨⟨ho1, ho2⟩, ho3⟩ := hout
  have hKm := K_mem hb
  refine ⟨by simpa using Ival.loGt_sound hK2 hKm, by simpa using Ival.hiLt_sound hK1 hKm, fun η hη => ?_,
    by simpa using Ival.hiLt_sound ho1 hlo.2.2, by simpa using Ival.loGt_sound ho2 hhi.2.2,
    fun η hη => by simpa using Ival.hiLt_sound ho3 (hJ η hη).2.2⟩
  rcases hη with (rfl | rfl) | hη
  exacts [⟨hlo.1, hlo.2.1⟩, ⟨hhi.1, hhi.2.1⟩, ⟨(hJ η hη).1, (hJ η hη).2.1⟩]

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
