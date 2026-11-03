import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Cert.All
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Cert.Nodes

/-! The numeric gates of the order-one window (p4b (20)–(22), extended to [1/4, 3]) and the node checks (12): interval
formulas for the gate quantities from the certificate's channel totals, the replacement-error ledger and the mean value
step (20), proved sound, and the final `node_bounds` (from the certificate's node checks) and `numeric_gates`. -/

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-! ### Interval formulas -/

/-- The ledger tolerance 1/1024. -/
def tolI : Ival := Ival.ofRat (1 / 1024) (1 / 1024)

/-- I widened by E.hi on both sides. -/
def widen (I E : Ival) : Ival := ⟨I.lo - E.hi, I.hi + E.hi⟩

/-- An enclosure of |x| for x ∈ I. -/
def absHull (I : Ival) : Ival := ⟨0, I.mag⟩

/-- Enclosures of tol·√q, tol, tol·(1 − q), 1/q and √q (the widths of the ledger (16), (19)). -/
structure Ledger where
  ec : Ival
  eq : Ival
  ed : Ival
  iq : Ival
  sq : Ival

/-- The ledger from an enclosure of q. -/
def ledger (Iq : Ival) : Ledger :=
  ⟨Ival.mul tolI (Ival.sqrt Iq), tolI, Ival.mul tolI (Ival.sub Ival.one Iq), Ival.inv Iq, Ival.sqrt Iq⟩

/-- C from C̃. -/
def valC (lg : Ledger) (I : Ival) : Ival := widen I lg.ec

/-- Q from ∫ qInt (Q̃ = 1 − ∫ qInt). -/
def valQ (lg : Ledger) (I : Ival) : Ival := widen (Ival.sub Ival.one I) lg.eq

/-- D from D̃. -/
def valD (lg : Ledger) (I : Ival) : Ival := widen I lg.ed

/-- A derivative over a slab with lower end a from its approximation, the ledger width E divided by a. -/
def derI (E : Ival) (a : ℚ) (I : Ival) : Ival := widen I (Ival.mul E (Ival.ofRat (1 / a) (1 / a)))

/-- The mean value step (20): I0 + (S − s0)·I1 over the slab [a, b]. -/
def mvtI (I0 : Ival) (a b s0 : ℚ) (I1 : Ival) : Ival := Ival.add I0 (Ival.mul (Ival.ofRat (a - s0) (b - s0)) I1)

/-- e = Q − C²/q. -/
def sigmaI (lg : Ledger) (IC IQ : Ival) : Ival := Ival.sub IQ (Ival.mul (Ival.sq IC) lg.iq)

/-- e′ = Q′ − 2CC′/q. -/
def eDI (lg : Ledger) (IC IC1 IQ1 : Ival) : Ival := Ival.sub IQ1 (Ival.mul (Ival.mulNat (Ival.mul IC IC1) 2) lg.iq)

/-- J = s(C + D). -/
def JI (S IC ID : Ival) : Ival := Ival.mul S (Ival.add IC ID)

/-- J′ = C + D + s(C′ + D′). -/
def J'I (S IC ID IC1 ID1 : Ival) : Ival := Ival.add (Ival.add IC ID) (Ival.mul S (Ival.add IC1 ID1))

/-- 𝒩 = J′(1 + 2e) − J e′. -/
def NI (lg : Ledger) (S IC IQ ID IC1 IQ1 ID1 : Ival) : Ival :=
  Ival.sub (Ival.mul (J'I S IC ID IC1 ID1) (Ival.add Ival.one (Ival.mulNat (sigmaI lg IC IQ) 2)))
    (Ival.mul (JI S IC ID) (eDI lg IC IC1 IQ1))

/-- 𝓑 = C′D − CD′. -/
def BI (IC ID IC1 ID1 : Ival) : Ival := Ival.sub (Ival.mul IC1 ID) (Ival.mul IC ID1)

/-- The gates (21) on a slab (the strong ones only on [3, 5]). -/
def slabGate (Iq : Ival) (strong : Bool) (sl : Slab) : Bool :=
  let lg := ledger Iq
  let IC1 := derI lg.ec sl.a (sl.der.val 0)
  let IQ1 := derI lg.eq sl.a (sl.der.val 1)
  let ID1 := derI lg.ed sl.a (sl.der.val 2)
  let IC := mvtI (valC lg (sl.pt.val 0)) sl.a sl.b sl.s0 IC1
  let IQ := mvtI (valQ lg (sl.pt.val 1)) sl.a sl.b sl.s0 IQ1
  let ID := mvtI (valD lg (sl.pt.val 2)) sl.a sl.b sl.s0 ID1
  let S := Ival.ofRat sl.a sl.b
  let N := NI lg S IC IQ ID IC1 IQ1 ID1
  Iq.invOk && decide (0 < sl.a) && decide (sl.a ≤ sl.s0) && decide (sl.s0 ≤ sl.b) && decide (sl.b ≤ 5) &&
    IC.pos && IC1.hiLt 0 && (eDI lg IC IC1 IQ1).pos && (BI IC ID IC1 ID1).pos && N.pos &&
    (!strong || (N.loGt (1 / 32) && (sigmaI lg IC IQ).hiLt (3 / 5) && (JI S IC ID).hiLt (9 / 4)))

/-- The outer parameters [s, q, C, D, e] at an endpoint. -/
def outerParams (Iq : Ival) (ep : Endpoint) : List Ival :=
  let lg := ledger Iq
  let IC := valC lg (ep.pt.val 0)
  [Ival.ofRat ep.s ep.s, Iq, IC, valD lg (ep.pt.val 2), sigmaI lg IC (valQ lg (ep.pt.val 1))]

/-- F(s) from the F̃ total and the outer ledger (19). -/
def endpointF (Iq : Ival) (ep : Endpoint) : Ival :=
  let lg := ledger Iq
  let S := Ival.ofRat ep.s ep.s
  widen (ep.f.val 0)
    (Ival.mul tolI (Ival.add (absHull (JI S (valC lg (ep.pt.val 0)) (valD lg (ep.pt.val 2)))) (Ival.mul S lg.sq)))

/-- The endpoint is at s and its outer box contains the outer parameters. -/
def endpointOk (Iq : Ival) (ep : Endpoint) (s : ℚ) : Bool :=
  decide (ep.s = s) && Iq.invOk && boxSub (outerParams Iq ep) ep.box

/-- The slabs are contiguous from x to y. -/
def slabsCover : ℚ → ℚ → List Slab → Bool
  | _, _, [] => false
  | x, y, sl :: sls => decide (sl.a = x) && (decide (sl.b = y) || slabsCover sl.b y sls)

/-- All gates of the certificate. -/
def Cert.gates (c : Cert) : Bool :=
  slabsCover (1 / 4) 3 c.lo && slabsCover 3 5 c.hi && c.lo.all (slabGate (c.q.val 0) false) &&
    c.hi.all (slabGate (c.q.val 0) true) && endpointOk (c.q.val 0) c.e3 3 && endpointOk (c.q.val 0) c.e5 5 &&
    (endpointF (c.q.val 0) c.e3).loGt (9 / 10) && (endpointF (c.q.val 0) c.e3).hiLt (19 / 20) &&
    (endpointF (c.q.val 0) c.e5).loGt (27 / 25)

/-! ### Interval lemmas -/

lemma mem_tol : tolI.Mem tol := Ival.mem_ofRat (by norm_num [tol]) (by norm_num [tol])

lemma mem_widen {I E : Ival} {x e y : ℝ} (hx : I.Mem x) (he : E.Mem e) (h : |y - x| ≤ e) : (widen I E).Mem y := by
  obtain ⟨h1, h2⟩ := abs_le.mp h
  constructor
  · simp only [widen, Int.cast_sub, sub_div]
    linarith [hx.1, he.2]
  · simp only [widen, Int.cast_add, add_div]
    linarith [hx.2, he.2]

lemma mem_absHull {I : Ival} {x : ℝ} (hx : I.Mem x) : (absHull I).Mem |x| :=
  ⟨by simp [absHull], Ival.abs_le_mag hx⟩

/-! ### Facts about the true quantities -/

lemma q_le_one : q ≤ 1 := (moment_bounds measurable_id).2

lemma beta_le_one : beta ≤ 1 := by
  obtain ⟨h0, h1⟩ := sqrt_beta_bounds
  nlinarith [Real.sq_sqrt beta_pos.le]

/-- The ledger intervals enclose their real widths. -/
lemma ledger_mem {Iq : Ival} (hq : Iq.Mem q) (hinv : Iq.invOk = true) :
    (ledger Iq).ec.Mem (tol * Real.sqrt q) ∧ (ledger Iq).eq.Mem tol ∧ (ledger Iq).ed.Mem (tol * (1 - q)) ∧
      (ledger Iq).iq.Mem q⁻¹ ∧ (ledger Iq).sq.Mem (Real.sqrt q) :=
  ⟨Ival.mem_mul mem_tol (Ival.mem_sqrt hq), mem_tol, Ival.mem_mul mem_tol (Ival.memAt_sub Ival.mem_one hq),
    Ival.mem_inv hq hinv, Ival.mem_sqrt hq⟩

/-- The mean value step (20). -/
lemma mvt_mem {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) {a b s0 : ℚ} {s : ℝ}
    (hs0 : (s0 : ℝ) ∈ Icc (a : ℝ) b) (hs : s ∈ Icc (a : ℝ) b) {I0 I1 : Ival} (h0 : I0.Mem (f s0))
    (h1 : ∀ ξ ∈ Icc (a : ℝ) b, I1.Mem (f' ξ)) : (mvtI I0 a b s0 I1).Mem (f s) := by
  have hcont : Continuous f := continuous_iff_continuousAt.mpr fun x => (hf x).continuousAt
  obtain ⟨ξ, hξ, heq⟩ : ∃ ξ ∈ Icc (a : ℝ) b, f s = f s0 + (s - s0) * f' ξ := by
    rcases lt_trichotomy s s0 with h | h | h
    · obtain ⟨ξ, hξ, hd⟩ := exists_hasDerivAt_eq_slope f f' h hcont.continuousOn fun x _ => hf x
      refine ⟨ξ, ⟨by linarith [hξ.1, hs.1], by linarith [hξ.2, hs0.2]⟩, ?_⟩
      rw [hd]
      field_simp [sub_ne_zero.mpr h.ne']
      ring
    · exact ⟨s0, hs0, by rw [h, sub_self, zero_mul, add_zero]⟩
    · obtain ⟨ξ, hξ, hd⟩ := exists_hasDerivAt_eq_slope f f' h hcont.continuousOn fun x _ => hf x
      refine ⟨ξ, ⟨by linarith [hξ.1, hs0.1], by linarith [hξ.2, hs.2]⟩, ?_⟩
      rw [hd]
      field_simp [sub_ne_zero.mpr h.ne']
      ring
  rw [heq]
  exact Ival.memAt_add h0 (Ival.mem_mul (Ival.mem_ofRat (by push_cast; linarith [hs.1])
    (by push_cast; linarith [hs.2])) (h1 ξ hξ))

/-- A derivative enclosure over a slab with lower end a > 0 from its approximation and the ledger (16). -/
lemma mem_derI {E : Ival} {e : ℝ} (he : E.Mem e) (he0 : 0 ≤ e) {a : ℚ} (ha : 0 < (a : ℝ)) {ξ : ℝ}
    (hξ : (a : ℝ) ≤ ξ) {I : Ival} {x y : ℝ} (hx : I.Mem x) (h : |y - x| ≤ e / ξ) : (derI E a I).Mem y := by
  refine mem_widen hx (Ival.mem_mul he (Ival.mem_rat (1 / a))) (h.trans ?_)
  push_cast
  rw [← div_eq_mul_one_div]
  exact div_le_div_of_nonneg_left he0 ha hξ

/-- The gate quantities at s lie in their interval formulas. -/
lemma gate_mems {s : ℝ} {lg : Ledger} {S IC IQ ID IC1 IQ1 ID1 : Ival} (hiq : lg.iq.Mem q⁻¹) (hS : S.Mem s)
    (hC : IC.Mem (C s)) (hQ : IQ.Mem (Q s)) (hD : ID.Mem (D s)) (hC1 : IC1.Mem (C' s)) (hQ1 : IQ1.Mem (Q' s))
    (hD1 : ID1.Mem (D' s)) :
    (sigmaI lg IC IQ).Mem (sigmaSq s) ∧ (eDI lg IC IC1 IQ1).Mem (eD s) ∧ (JI S IC ID).Mem (J s) ∧
      (NI lg S IC IQ ID IC1 IQ1 ID1).Mem (Nn s) ∧ (BI IC ID IC1 ID1).Mem (Bb s) := by
  have he : (sigmaI lg IC IQ).Mem (sigmaSq s) := by
    rw [sigmaSq, div_eq_mul_inv]
    exact Ival.memAt_sub hQ (Ival.mem_mul (Ival.mem_sq hC) hiq)
  have he' : (eDI lg IC IC1 IQ1).Mem (eD s) := by
    rw [show eD s = Q' s - C s * C' s * (2 : ℕ) * q⁻¹ by rw [eD]; push_cast; ring]
    exact Ival.memAt_sub hQ1 (Ival.mem_mul (Ival.memAt_mulNat (Ival.mem_mul hC hC1) 2) hiq)
  have hJ : (JI S IC ID).Mem (J s) := Ival.mem_mul hS (Ival.memAt_add hC hD)
  refine ⟨he, he', hJ, ?_, Ival.memAt_sub (Ival.mem_mul hC1 hD) (Ival.mem_mul hC hD1)⟩
  rw [show Nn s = J' s * (1 + sigmaSq s * (2 : ℕ)) - J s * eD s by rw [Nn]; push_cast; ring]
  exact Ival.memAt_sub (Ival.mem_mul (Ival.memAt_add (Ival.memAt_add hC hD)
    (Ival.mem_mul hS (Ival.memAt_add hC1 hD1))) (Ival.memAt_add Ival.mem_one (Ival.memAt_mulNat he 2)))
    (Ival.mem_mul hJ he')

/-! ### Channels -/

/-- The total of a certified channel of one integrand. -/
lemma val_mem1 (hM : MidpointRule) (hT : GaussianTail) {g : ℝ → ℝ} (hg : Regular g) {box : List Ival}
    {ρ : ℕ → ℝ} {p : List Instr} {ks : List ℕ} (hρ : InBox box ρ) (hden : Computes p ks ρ [g]) {ch : Channel}
    (h : ch.Ok box p ks) : (ch.val 0).Mem (∫ x, g x ∂γ) := by
  have hm := Channel.mem hM hT (by simpa using hg) hρ hden h
  unfold Channel.val
  generalize ch.total = T at hm
  rcases hm with _ | ⟨h0, -⟩
  exact h0

/-- The totals of a certified channel of three integrands. -/
lemma val_mem3 (hM : MidpointRule) (hT : GaussianTail) {g₀ g₁ g₂ : ℝ → ℝ} (h₀ : Regular g₀) (h₁ : Regular g₁)
    (h₂ : Regular g₂) {box : List Ival} {ρ : ℕ → ℝ} {p : List Instr} {ks : List ℕ} (hρ : InBox box ρ)
    (hden : Computes p ks ρ [g₀, g₁, g₂]) {ch : Channel} (h : ch.Ok box p ks) :
    (ch.val 0).Mem (∫ x, g₀ x ∂γ) ∧ (ch.val 1).Mem (∫ x, g₁ x ∂γ) ∧ (ch.val 2).Mem (∫ x, g₂ x ∂γ) := by
  have hm := Channel.mem hM hT (by simp [h₀, h₁, h₂]) hρ hden h
  unfold Channel.val
  generalize ch.total = T at hm
  rcases hm with _ | ⟨h0, _ | ⟨h1, _ | ⟨h2, -⟩⟩⟩
  exact ⟨h0, h1, h2⟩

/-- The inner channels at parameters (β, s) ∈ Iβ × S. -/
lemma inner_mem (hM : MidpointRule) (hT : GaussianTail) {Iβ S : Ival} (hb : Iβ.Mem beta) {s : ℝ} (hS : S.Mem s)
    {g₀ g₁ g₂ : ℝ → ℝ → ℝ → ℝ} (h₀ : Regular (g₀ beta s)) (h₁ : Regular (g₁ beta s)) (h₂ : Regular (g₂ beta s))
    {p : List Instr} {ks : List ℕ} (hden : ∀ ρ, Computes p ks ρ [g₀ (ρ 0) (ρ 1), g₁ (ρ 0) (ρ 1), g₂ (ρ 0) (ρ 1)])
    {ch : Channel} (h : ch.Ok [Iβ, S] p ks) :
    (ch.val 0).Mem (∫ x, g₀ beta s x ∂γ) ∧ (ch.val 1).Mem (∫ x, g₁ beta s x ∂γ) ∧
      (ch.val 2).Mem (∫ x, g₂ beta s x ∂γ) :=
  val_mem3 hM hT h₀ h₁ h₂ (inBox_params (.cons hb (.cons hS .nil))) (hden (params [beta, s])) h

/-- The true C, Q, D at a point s ∈ (0, 5] lie in the value intervals of its channel. -/
lemma values_mem (hA : AnalyticInputs) {Iq Iβ : Ival} (hq : Iq.Mem q) (hinv : Iq.invOk = true) (hb : Iβ.Mem beta)
    {s : ℚ} (hs : |(s : ℝ)| ≤ 5) {pt : Channel} (hc : pt.Ok (pointBox Iβ s) innerProg innerOuts) :
    (valC (ledger Iq) (pt.val 0)).Mem (C s) ∧ (valQ (ledger Iq) (pt.val 1)).Mem (Q s) ∧
      (valD (ledger Iq) (pt.val 2)).Mem (D s) := by
  obtain ⟨hM, hT, ⟨-, -, hRin, -⟩, hV, -⟩ := hA
  obtain ⟨hec, heq, hed, -, -⟩ := ledger_mem hq hinv
  obtain ⟨hR0, hR1, hR2⟩ := hV s
  obtain ⟨hrc, hrq, hrd, -⟩ := hRin beta s beta_pos.le beta_le_one hs
  obtain ⟨hC, hQ, hD⟩ := inner_mem hM hT hb (Ival.mem_rat _) hrc hrq hrd computes_innerProg hc
  exact ⟨mem_widen hC hec hR0, mem_widen (Ival.memAt_sub Ival.mem_one hQ) heq hR1, mem_widen hD hed hR2⟩

/-! ### Slabs and endpoints -/

/-- The gates of a checked slab hold at every s of the slab. -/
theorem slab_sound (hA : AnalyticInputs) {Iq Iβ : Ival} (hq : Iq.Mem q) (hb : Iβ.Mem beta) {sl : Slab}
    (hok : sl.Ok Iβ) {strong : Bool} (hg : slabGate Iq strong sl = true) {s : ℝ} (hs : s ∈ Icc (sl.a : ℝ) sl.b) :
    0 < C s ∧ C' s < 0 ∧ 0 < eD s ∧ 0 < Bb s ∧ 0 < Nn s ∧
      (strong = true → 1 / 32 < Nn s ∧ sigmaSq s < 3 / 5 ∧ J s < 9 / 4) := by
  simp only [slabGate, Bool.and_eq_true, decide_eq_true_eq] at hg
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hinv, ha0⟩, has⟩, hsb⟩, hb5⟩, hCp⟩, hC1⟩, hE1⟩, hB⟩, hN⟩, hstrong⟩ := hg
  obtain ⟨hpt, hder⟩ := hok
  obtain ⟨hec, heq, hed, hiq, -⟩ := ledger_mem hq hinv
  have ha : (0 : ℝ) < sl.a := by exact_mod_cast ha0
  have hs0 : (sl.s0 : ℝ) ∈ Icc (sl.a : ℝ) sl.b := ⟨by exact_mod_cast has, by exact_mod_cast hsb⟩
  have hb5' : (sl.b : ℝ) ≤ 5 := by exact_mod_cast hb5
  have habs {t : ℝ} (ht : t ∈ Icc (sl.a : ℝ) sl.b) : |t| ≤ 5 := abs_le.mpr ⟨by linarith [ht.1], by linarith [ht.2]⟩
  obtain ⟨hC0, hQ0, hD0⟩ := values_mem hA hq hinv hb (habs hs0) hpt
  obtain ⟨hM, hT, ⟨-, -, hRin, -⟩, -, hL, -⟩ := hA
  have hder (ξ : ℝ) (hξ : ξ ∈ Icc (sl.a : ℝ) sl.b) :
      (derI (ledger Iq).ec sl.a (sl.der.val 0)).Mem (C' ξ) ∧ (derI (ledger Iq).eq sl.a (sl.der.val 1)).Mem (Q' ξ) ∧
        (derI (ledger Iq).ed sl.a (sl.der.val 2)).Mem (D' ξ) := by
    have hS : (Ival.ofRat sl.a sl.b).Mem ξ := Ival.mem_ofRat hξ.1 hξ.2
    obtain ⟨-, -, -, hrc, hrq, hrd⟩ := hRin beta ξ beta_pos.le beta_le_one (habs hξ)
    obtain ⟨hL0, hL1, hL2⟩ := hL ξ (by linarith [hξ.1])
    have hq1' : (0 : ℝ) ≤ 1 - q := by linarith [q_le_one]
    obtain ⟨hC1, hQ1, hD1⟩ := inner_mem hM hT hb hS hrc hrq hrd computes_inner'Prog hder
    exact ⟨mem_derI hec (mul_nonneg (by norm_num [tol]) (Real.sqrt_nonneg _)) ha hξ.1 hC1 hL0,
      mem_derI heq (by norm_num [tol]) ha hξ.1 hQ1 hL1,
      mem_derI hed (mul_nonneg (by norm_num [tol]) hq1') ha hξ.1 hD1 hL2⟩
  obtain ⟨hC1s, hQ1s, hD1s⟩ := hder s hs
  obtain ⟨he, hEm, hJ, hNm, hBm⟩ := gate_mems hiq (Ival.mem_ofRat hs.1 hs.2)
    (mvt_mem hasDerivAt_C hs0 hs hC0 fun ξ hξ => (hder ξ hξ).1)
    (mvt_mem hasDerivAt_Q hs0 hs hQ0 fun ξ hξ => (hder ξ hξ).2.1)
    (mvt_mem hasDerivAt_D hs0 hs hD0 fun ξ hξ => (hder ξ hξ).2.2) hC1s hQ1s hD1s
  refine ⟨Ival.pos_sound hCp (mvt_mem hasDerivAt_C hs0 hs hC0 fun ξ hξ => (hder ξ hξ).1),
    by simpa using Ival.hiLt_sound hC1 hC1s, Ival.pos_sound hE1 hEm, Ival.pos_sound hB hBm,
    Ival.pos_sound hN hNm, fun hst => ?_⟩
  subst hst
  simp only [Bool.not_true, Bool.false_or, Bool.and_eq_true] at hstrong
  obtain ⟨⟨h1, h2⟩, h3⟩ := hstrong
  exact ⟨by simpa using Ival.loGt_sound h1 hNm, by simpa using Ival.hiLt_sound h2 he,
    by simpa using Ival.hiLt_sound h3 hJ⟩

/-- F at a checked endpoint s lies in its interval. -/
theorem endpoint_sound (hA : AnalyticInputs) {Iq Iβ : Ival} (hq : Iq.Mem q) (hb : Iβ.Mem beta) {ep : Endpoint}
    (hok : ep.Ok Iβ) {s : ℚ} (hs0 : 0 < s) (hs5 : s ≤ 5) (hg : endpointOk Iq ep s = true) :
    (endpointF Iq ep).Mem (F s) := by
  simp only [endpointOk, Bool.and_eq_true, decide_eq_true_eq] at hg
  obtain ⟨⟨rfl, hinv⟩, hbox⟩ := hg
  obtain ⟨hpt, hf⟩ := hok
  obtain ⟨-, -, -, hiq, hsq⟩ := ledger_mem hq hinv
  have hs : (0 : ℝ) < ep.s := by exact_mod_cast hs0
  have habs : |(ep.s : ℝ)| ≤ 5 := abs_le.mpr ⟨by linarith, by exact_mod_cast hs5⟩
  obtain ⟨hC, hQ, hD⟩ := values_mem hA hq hinv hb habs hpt
  obtain ⟨hM, hT, ⟨-, -, -, hRout⟩, -, -, hO⟩ := hA
  have he := Ival.memAt_sub hQ (Ival.mem_mul (Ival.mem_sq hC) hiq)
  rw [← div_eq_mul_inv] at he
  have hρ := inBox_params (boxSub_forall₂ (f := id) (as := [_, _, _, _, _])
    (.cons (Ival.mem_rat _) (.cons hq (.cons hC (.cons hD (.cons he .nil))))) hbox).flip
  have hreg := hRout ep.s q (C ep.s) (D ep.s) (sigmaSq ep.s) habs (C_bound _) (D_bounds _).1
    (D_bounds _).2 (residual_variance_pos hs.ne').le
  have hF := val_mem1 hM hT hreg hρ (computes_outerProg _) hf
  refine mem_widen hF (Ival.mem_mul mem_tol (Ival.memAt_add (mem_absHull (Ival.mem_mul (Ival.mem_rat _)
    (Ival.memAt_add hC hD))) (Ival.mem_mul (Ival.mem_rat _) hsq))) ?_
  have hO := hO ep.s
  rw [abs_of_pos hs] at hO
  exact hO

lemma slabsCover_sound : ∀ {x y : ℚ} {sls : List Slab}, slabsCover x y sls = true →
    ∀ s ∈ Icc (x : ℝ) y, ∃ sl ∈ sls, s ∈ Icc (sl.a : ℝ) sl.b
  | _, _, [], h, _, _ => by simp [slabsCover] at h
  | x, y, sl :: sls, h, s, hs => by
    simp only [slabsCover, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at h
    obtain ⟨rfl, h⟩ := h
    by_cases hb : s ≤ sl.b
    · exact ⟨sl, by simp, hs.1, hb⟩
    · rcases h with rfl | h
      · exact absurd hs.2 hb
      · obtain ⟨sl', h1, h2⟩ := slabsCover_sound h s ⟨(not_le.mp hb).le, hs.2⟩
        exact ⟨sl', List.mem_cons_of_mem _ h1, h2⟩

/-- A certified certificate whose gates pass gives the window gates. -/
theorem cert_sound (hA : AnalyticInputs) {c : Cert} (hc : c.Ok) (hg : c.gates = true) : WindowGates := by
  simp only [Cert.gates, Bool.and_eq_true, List.all_eq_true] at hg
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hlo, hhi⟩, hglo⟩, hghi⟩, he3⟩, he5⟩, hG3lo⟩, hG3hi⟩, hG5⟩ := hg
  obtain ⟨hqc, hbc, hslo, hshi, h3, h5⟩ := hc
  obtain ⟨hM, hT, ⟨hRq, hRb, -⟩, -⟩ := id hA
  have hq : (c.q.val 0).Mem q := val_mem1 hM hT hRq (inBox_params .nil) (computes_qProg _) hqc
  have hb : (c.beta.val 0).Mem beta :=
    val_mem1 hM hT (hRb q) (inBox_params (.cons hq .nil)) (computes_betaProg (params [q])) hbc
  have hlo2 : ∀ s ∈ Icc (1 / 4 : ℝ) 3, 0 < C s ∧ C' s < 0 ∧ 0 < eD s ∧ 0 < Bb s ∧ 0 < Nn s := fun s hs => by
    obtain ⟨sl, hsl, hss⟩ := slabsCover_sound hlo s (by push_cast; exact hs)
    obtain ⟨h1, h2, h3, h4, h5, -⟩ := slab_sound hA hq hb (hslo sl hsl) (hglo sl hsl) hss
    exact ⟨h1, h2, h3, h4, h5⟩
  have hhi2 : ∀ s ∈ Icc (3 : ℝ) 5, (0 < C s ∧ C' s < 0 ∧ 0 < eD s ∧ 0 < Bb s ∧ 0 < Nn s) ∧
      1 / 32 < Nn s ∧ sigmaSq s < 3 / 5 ∧ J s < 9 / 4 := fun s hs => by
    obtain ⟨sl, hsl, hss⟩ := slabsCover_sound hhi s (by exact_mod_cast hs)
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := slab_sound hA hq hb (hshi sl hsl) (hghi sl hsl) hss
    exact ⟨⟨h1, h2, h3, h4, h5⟩, h6 rfl⟩
  have hF3 := endpoint_sound hA hq hb h3 (by norm_num) (by norm_num) he3
  have hF5 := endpoint_sound hA hq hb h5 (by norm_num) (by norm_num) he5
  push_cast at hF3 hF5
  refine ⟨fun s hs => ?_, fun s hs => (hhi2 s hs).2, by simpa using Ival.loGt_sound hG3lo hF3,
    by simpa using Ival.hiLt_sound hG3hi hF3, by simpa using Ival.loGt_sound hG5 hF5⟩
  rcases le_total s 3 with h | h
  · exact hlo2 s ⟨hs.1, h⟩
  · exact (hhi2 s ⟨h, hs.2⟩).1

/-! ### The final theorems -/

/-- The certificate's gates pass. -/
theorem cert_gates : Data.cert.gates = true := by decide +kernel

/-- The window gates from the analytic inputs (p4b (21), (22) on [3, 5], their extension to [1/4, 3]). -/
theorem numeric_gates (h : AnalyticInputs) : WindowGates := cert_sound h Data.cert_ok cert_gates

/-- The node checks (12). -/
theorem node_bounds : NodeBounds := by
  intro j hj
  have h := Data.nodes_ok j (by omega)
  have hx : (Ival.ofRat ((j : ℚ) / 32) ((j : ℚ) / 32)).Mem ((j : ℝ) / 32) := by
    simpa using Ival.mem_rat ((j : ℚ) / 32)
  unfold nodeOk at h
  split at h
  case h_2 => exact absurd h (by decide)
  rename_i Is I J hIs
  obtain ⟨F, hF, hm⟩ := ival_mem (ρ := params []) (inBox_params .nil) hIs
  have hb := denote_nodeProg (params [])
  simp only [nodeOuts, List.map_cons, List.map_nil, List.cons.injEq, and_true, List.forall₂_cons] at hF hm hb
  obtain ⟨rfl, rfl⟩ := hF
  obtain ⟨hb1, hb2, -⟩ := hb
  simp only [Bool.and_eq_true] at h
  refine ⟨?_, ?_⟩
  · simpa [hb1] using within_sound (hm _ (by simp) _ hx) h.1
  · simpa [hb2] using within_sound (hm _ (by simp) _ hx) h.2

end TensorEngine.LearningRateTransfer.Instance.Window.Check
