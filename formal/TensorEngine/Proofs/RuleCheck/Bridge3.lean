/- The backward bridge: `BwdHyp` (the hypotheses of each per-op backward theorem besides the output gradient's
   scale) and the backward graph theorem instantiated by the per-op theorems. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Bridge2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- An input slot's contribution is present, and its quantity has its exponent's scale. -/
def SlotOK (A : Finset String) (r : String → ℝ) (o : Option Exp) (q : ℝ → ℝ) : Prop := ∃ m, o = some m ∧ Upper A r q m

/-- A gradient's common part, through a quantity relation: qm · N^eff ≤ K qg gives the scale g - eff/2. -/
theorem upper_common' {qm qg : ℝ → ℝ} {g eff : Exp} (hg : Upper A r qg g) (K : ℝ)
    (h : ∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ K * qg N) (n0 : Nonneg qg) :
    Upper A r qm (g.add ((eff.neg).smul (1 / 2))) := upper_common hg K h n0

/-- What a backward op needs besides its output gradient's scale (`qg` its quantity), kind by kind: the hypotheses
    of its per-op theorem; `qs` are the quantities of the gradient contributions to its input slots, in order. -/
inductive BwdHyp (A : Finset String) (r : String → ℝ) : OpInfo → List Exp → Option ParamScales → Option Exp →
    Assumptions → (ℝ → ℝ) → List (ℝ → ℝ) → Prop
  | linearAligned {op : OpInfo} {a : Assumptions} {xs : List Exp} {σ gr k : Exp} {μ : Option Exp}
      {qg qgx s2 qG kk n : ℝ → ℝ} (hk : op.kind = "linear") (htr : a.gradientScale = "training")
      (hst : structureOf op a = pure "aligned") (hroute : op.routedOutput = none) (hs2 : Upper A r s2 σ)
      (hG : Upper A r qG gr) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2) (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg qG ∧ Nonneg kk)
      (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N + kk N * qG N * n N ^ 2 * qg N)) :
      BwdHyp A r op xs (some ⟨some σ, μ, some gr⟩) (some k) a qg [qgx]
  | linearInit {op : OpInfo} {a : Assumptions} {st : String} {xs : List Exp} {σ k : Exp} {μ gr : Option Exp}
      {qg qgx s2 kk n : ℝ → ℝ} (hk : op.kind = "linear") (hst : structureOf op a = pure st)
      (hno : a.gradientScale ≠ "training" ∨ gr = none) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2) (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg kk) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N)) :
      BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) (some k) a qg [qgx]
  | linearNonaligned {op : OpInfo} {a : Assumptions} {st : String} {rk : Option Exp} {gs xs : List Exp}
      {σ gr k : Exp} {μ : Option Exp} {qg qgx s2 qG kk Gq n : ℝ → ℝ} (hk : op.kind = "linear")
      (htr : a.gradientScale = "training") (hst : structureOf op a = pure st) (hna : st ≠ "aligned")
      (hroute : op.routedOutput = none) (hrank : rankOf op a = pure rk)
      (hug : updateGains (fans op).2 (fans op).1 st (backwardPositionsOf op) rk = pure gs)
      (hs2 : Upper A r s2 σ) (hG : Upper A r qG gr) (hkk : Upper A r kk k) (hGq : UpperSum A r Gq gs)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).2)
      (h0 : Nonneg qg ∧ Nonneg s2 ∧ Nonneg qG ∧ Nonneg kk ∧ Nonneg Gq) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (kk N * s2 N * n N * qg N + Gq N * (qg N * kk N * qG N))) :
      BwdHyp A r op xs (some ⟨some σ, μ, some gr⟩) (some k) a qg [qgx]
  | normRms {op : OpInfo} {a : Assumptions} {x σ : Exp} {xr : List Exp} {μ gr f : Option Exp}
      {qg qgx qw qx : ℝ → ℝ} (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (hw : Upper A r qw σ)
      (hx : Lower A r qx x) (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N * qx N ≤ K * (qg N * qw N)) :
      BwdHyp A r op (x :: xr) (some ⟨some σ, μ, gr⟩) f a qg [qgx]
  | normL2 {op : OpInfo} {a : Assumptions} {o x σ : Exp} {xr : List Exp} {μ gr f : Option Exp}
      {qg qgx qw qx n : ℝ → ℝ} (hk : op.kind = "norm") (hl : op.normKind = "l2") (ho : op.over = some o)
      (hw : Upper A r qw σ) (hx : Lower A r qx x) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o)
      (h0 : Nonneg qg ∧ Nonneg qw ∧ Nonneg qgx) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N * (n N * qx N) ≤ K * (qg N * qw N)) :
      BwdHyp A r op (x :: xr) (some ⟨some σ, μ, gr⟩) f a qg [qgx]
  | softmax {op : OpInfo} {a : Assumptions} {kx : Exp} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx n : ℝ → ℝ} (hk : op.kind = "softmax") (hkeys : op.keys = some kx)
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N * n N ^ 2 ≤ K * qg N) : BwdHyp A r op xs p f a qg [qgx]
  | mul {op : OpInfo} {a : Assumptions} {x y : Exp} {xr : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx qgy qx qy : ℝ → ℝ} (hk : op.kind = "mul") (hx : Upper A r qx x) (hy : Upper A r qy y)
      (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg qy) (hidx : ∀ N : ℝ, 1 ≤ N → qgx N = qg N * qy N)
      (hidy : ∀ N : ℝ, 1 ≤ N → qgy N = qg N * qx N) : BwdHyp A r op (x :: y :: xr) p f a qg [qgx, qgy]
  | residual {op : OpInfo} {a : Assumptions} {xs : List Exp} {k : Exp} {p : Option ParamScales}
      {qg qgs qgb kk : ℝ → ℝ} (hk : op.kind = "residual") (hn : op.normalized = false) (hkk : Upper A r kk k)
      (h0 : Nonneg qg ∧ Nonneg kk) (hids : ∀ N : ℝ, 1 ≤ N → qgs N = qg N)
      (hidb : ∀ N : ℝ, 1 ≤ N → qgb N = kk N * qg N) : BwdHyp A r op xs p (some k) a qg [qgs, qgb]
  | residualNormalized {op : OpInfo} {a : Assumptions} {xs : List Exp} {k σs : Exp} {μ gr : Option Exp}
      {qg qgs qgb kk qa : ℝ → ℝ} (hk : op.kind = "residual") (hn : op.normalized = true) (hkk : Upper A r kk k)
      (hqa : Upper A r qa σs) (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qa) (K : ℝ)
      (hids : ∀ N : ℝ, 1 ≤ N → qgs N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * qa N * qg N)) :
      BwdHyp A r op xs (some ⟨some σs, μ, gr⟩) (some k) a qg [qgs, qgb]
  | contract {op : OpInfo} {a : Assumptions} {eff k x y : Exp} {xr : List Exp} {p : Option ParamScales}
      {qg qga qgb kk n qma qmb qx qy : ℝ → ℝ} (hk : op.kind = "contract")
      (heff : effectiveCount (op.keys.getD one)
        (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure eff)
      (hkk : Upper A r kk k) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.keys.getD one))
      (hmb : Upper A r qmb (y.add ((eff.neg).smul (1 / 2)))) (hy : Upper A r qy y)
      (hma : Upper A r qma (x.add ((eff.neg).smul (1 / 2)))) (hx : Upper A r qx x)
      (h0 : Nonneg qg ∧ Nonneg kk ∧ Nonneg qma ∧ Nonneg qmb ∧ Nonneg qx ∧ Nonneg qy) (K : ℝ)
      (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (kk N * n N ^ 2 * qg N * qmb N + kk N * n N * qg N * qy N))
      (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (kk N * n N ^ 2 * qg N * qma N + kk N * n N * qg N * qx N)) :
      BwdHyp A r op (x :: y :: xr) p (some k) a qg [qga, qgb]
  | attend {op : OpInfo} {a : Assumptions} {ps vs kx e1 e2 w v : Exp} {xr : List Exp} {p : Option ParamScales}
      {f : Option Exp} {qg qgp qgv qv qvm qw qgm D T : ℝ → ℝ} (hk : op.kind = "attend")
      (hsz : op.inputSizes = [ps, vs]) (hkeys : op.keys = some kx)
      (he1 : effectiveCount (vs.sub ps) (if a.gradientScale = "training" then "aligned" else "independent") = pure e1)
      (he2 : effectiveCount kx (if a.gradientScale = "training" then "aligned" else a.valueIndependence) = pure e2)
      (hv : Upper A r qv v) (hvm : Upper A r qvm (v.add ((e1.neg).smul (1 / 2)))) (hw : Upper A r qw w)
      (Kg : ℝ) (hgm : ∀ N : ℝ, 1 ≤ N → qgm N * N ^ val A r e2 ≤ Kg * qg N)
      (hD : ∀ N : ℝ, 1 ≤ N → D N = N ^ val A r (vs.sub ps)) (hT : ∀ N : ℝ, 1 ≤ N → T N = N ^ val A r kx)
      (h0 : Nonneg qg ∧ Nonneg qv ∧ Nonneg qvm ∧ Nonneg qw ∧ Nonneg qgm) (K : ℝ)
      (hidp : ∀ N : ℝ, 1 ≤ N → qgp N ≤ K * (D N ^ 2 * qg N * qvm N + D N * qg N * qv N))
      (hidv : ∀ N : ℝ, 1 ≤ N → qgv N ≤ K * (T N ^ 2 * qw N * qgm N + T N * qw N * qg N)) :
      BwdHyp A r op (w :: v :: xr) p f a qg [qgp, qgv]
  | expand {op : OpInfo} {a : Assumptions} {xin : Exp} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx n : ℝ → ℝ} (hk : op.kind = "expand") (hin : op.inputSizes = [xin])
      (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub xin)) (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * ((if copyCommonAt a op.outputName = true ∧ a.gradientScale = "training"
        then n N ^ 2 else n N) * qg N)) :
      BwdHyp A r op xs p f a qg [qgx]
  | gain {op : OpInfo} {a : Assumptions} {xs : List Exp} {σ : Exp} {μ gr f : Option Exp} {qg qgx qw : ℝ → ℝ}
      (hk : op.kind = "gain") (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (qg N * qw N)) : BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) f a qg [qgx]
  | lerp {op : OpInfo} {a : Assumptions} {xs : List Exp} {σ : Exp} {μ gr f : Option Exp} {qg qga qgb qw : ℝ → ℝ}
      (hk : op.kind = "lerp") (hw : Upper A r qw σ) (h0 : Nonneg qg ∧ Nonneg qw) (K : ℝ)
      (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * (qg N + qg N * qw N)) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * (qg N * qw N)) :
      BwdHyp A r op xs (some ⟨some σ, μ, gr⟩) f a qg [qga, qgb]
  | reshape {op : OpInfo} {a : Assumptions} {xin : Exp} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx ratio : ℝ → ℝ} (hk : op.kind = "reshape") (hin : op.inputSizes = [xin])
      (hratio : ∀ N : ℝ, 1 ≤ N → ratio N = N ^ val A r (op.outputSize.sub xin))
      (h0 : Nonneg qg) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * (ratio N * qg N)) :
      BwdHyp A r op xs p f a qg [qgx]
  | passthrough {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qgx : ℝ → ℝ} (hk : op.kind = "bias" ∨ op.kind = "act" ∨ op.kind = "offset" ∨
        op.kind = "rope" ∨ op.kind = "stream") (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ N : ℝ, 1 ≤ N → qgx N ≤ K * qg N) : BwdHyp A r op xs p f a qg [qgx]
  | concatInit {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg : ℝ → ℝ} {qs : List (ℝ → ℝ)} (hk : op.kind = "concat") (htr : a.gradientScale ≠ "training")
      (hlen : qs.length = op.inputSizes.length) (h0 : Nonneg qg) (K : ℝ)
      (hid : ∀ q ∈ qs, ∀ N : ℝ, 1 ≤ N → q N ≤ K * qg N) : BwdHyp A r op xs p f a qg qs
  | concatTraining {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qc : ℝ → ℝ} {qs : List (ℝ → ℝ)} {cat : Exp} {cts : List Exp} (hk : op.kind = "concat")
      (htr : a.gradientScale = "training") (hconcat : concat op (xs.map some) = pure cts)
      (hcat : maxList cts = some cat) (hcatq : Lower A r qc cat) (h0 : Nonneg qg)
      (hlen : xs.length ≤ op.inputSizes.length) (hq : qs.length = xs.length) (qx : List (ℝ → ℝ)) (K : ℝ)
      (hslots : List.Forall₂ (fun x (p : (ℝ → ℝ) × (ℝ → ℝ)) => Upper A r p.2 x ∧ Nonneg p.2 ∧
        ∀ N : ℝ, 1 ≤ N → p.1 N ≤ K * (qg N + qg N * p.2 N / qc N)) xs (qs.zip qx)) : BwdHyp A r op xs p f a qg qs
  | add {op : OpInfo} {a : Assumptions} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
      {qg qga qgb : ℝ → ℝ} (hk : op.kind = "add") (h0 : Nonneg qg) (K : ℝ)
      (hida : ∀ N : ℝ, 1 ≤ N → qga N ≤ K * qg N) (hidb : ∀ N : ℝ, 1 ≤ N → qgb N ≤ K * qg N) :
      BwdHyp A r op xs p f a qg [qga, qgb]

/-- One slot of a concatenation's training-scale backward: max(g, g + x - cat). -/
theorem concat_slot_upper (hr : ∀ a, 0 ≤ r a) {g cat x : Exp} {qg qc qi qx : ℝ → ℝ} (hg : Upper A r qg g)
    (hcatq : Lower A r qc cat) (n0 : Nonneg qg) (hx : Upper A r qx x) (nx : Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qi N ≤ K * (qg N + qg N * qx N / qc N)) :
    Upper A r qi ((one.add g).max (((one.add g).add x).sub cat)) := by
  have hqcpos : ∀ N : ℝ, 1 ≤ N → 0 < qc N := fun N hN => by
    obtain ⟨c, hc, hcq⟩ := hcatq
    exact lt_of_lt_of_le (mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)) (hcq N hN)
  refine upper_max2 hr (q1 := fun N => max K 0 * qg N) (q2 := fun N => max K 0 * (qg N * qx N / qc N))
    (upper_of_val_eq (upper_const_mul hg K n0) (by simp)) ?_ (fun N hN => ?_)
  · have := upper_const_mul (upper_div_lower (upper_mul hg hx n0 nx) hcatq (nonneg_mul n0 nx)) K
      (fun N hN => div_nonneg (mul_nonneg (n0 N hN) (nx N hN)) (hqcpos N hN).le)
    exact upper_of_val_eq this (by simp <;> ring)
  · have := hid N hN
    have a1 := n0 N hN
    have a2 : 0 ≤ qg N * qx N / qc N := div_nonneg (mul_nonneg (n0 N hN) (nx N hN)) (hqcpos N hN).le
    nlinarith [le_max_left K 0, le_max_right K 0]

theorem concat_training_slots (hr : ∀ a, 0 ≤ r a) {g cat : Exp} {qg qc : ℝ → ℝ} (hg : Upper A r qg g)
    (hcatq : Lower A r qc cat) (n0 : Nonneg qg) (K : ℝ) :
    ∀ (n : Nat) (xs : List Exp) (qs qx : List (ℝ → ℝ)), xs.length ≤ n → qs.length = xs.length →
      List.Forall₂ (fun x (p : (ℝ → ℝ) × (ℝ → ℝ)) => Upper A r p.2 x ∧ Nonneg p.2 ∧
        ∀ N : ℝ, 1 ≤ N → p.1 N ≤ K * (qg N + qg N * p.2 N / qc N)) xs (qs.zip qx) →
      List.Forall₂ (SlotOK A r) (List.map (some ∘ fun x => x.1.max ((x.1.add x.2).sub cat))
        ((List.replicate n (one.add g)).zip xs)) qs := by
  intro n xs
  induction xs generalizing n with
  | nil => intro qs qx _ hq _; simp at hq; subst hq; simp
  | cons x xs ih =>
    intro qs qx hn hq hf
    cases n with
    | zero => simp at hn
    | succ n =>
      cases qs with
      | nil => simp at hq
      | cons q qs =>
        cases qx with
        | nil => cases hf
        | cons qxx qx =>
          cases hf with
          | cons hx hrest =>
            simp only [List.replicate_succ, List.zip_cons_cons, List.map_cons]
            exact List.Forall₂.cons ⟨_, rfl, concat_slot_upper hr hg hcatq n0 hx.1 hx.2.1 K hx.2.2⟩
              (ih n qs qx (by simp at hn; omega) (by simpa using hq) hrest)

theorem slots1 {out : List (Option Exp)} {q : ℝ → ℝ} (h : ∃ m, out = [some m] ∧ Upper A r q m) :
    List.Forall₂ (SlotOK A r) out [q] := by
  obtain ⟨m, rfl, hU⟩ := h
  exact List.Forall₂.cons ⟨m, rfl, hU⟩ List.Forall₂.nil

theorem slots2 {out : List (Option Exp)} {q1 q2 : ℝ → ℝ}
    (h : ∃ m1 m2, out = [some m1, some m2] ∧ Upper A r q1 m1 ∧ Upper A r q2 m2) :
    List.Forall₂ (SlotOK A r) out [q1, q2] := by
  obtain ⟨m1, m2, rfl, h1, h2⟩ := h
  exact List.Forall₂.cons ⟨m1, rfl, h1⟩ (List.Forall₂.cons ⟨m2, rfl, h2⟩ List.Forall₂.nil)

/-- **Local soundness of a backward op from its per-op theorem**: with its output gradient of scale g, every input
    slot's contribution has the scale the rule computes. -/
theorem bwdHyp_slots (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
    {a : Assumptions} {qg : ℝ → ℝ} {qs : List (ℝ → ℝ)} (hyp : BwdHyp A r op xs p f a qg qs) (g : Exp)
    (hg : Upper A r qg g) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g p f a).run {} = .ok (out, s')) : List.Forall₂ (SlotOK A r) out qs := by
  cases hyp with
  | linearAligned hk htr hst hroute hs2 hG hkk hn h0 K hid =>
    exact slots1 (backward_linear_sound hr op hk a htr hst hroute _ g _ _ _ _ {} out s' h _ qg _ _ _ _ hg hs2 hG hkk hn h0 K hid)
  | linearInit hk hst hno hs2 hkk hn h0 K hid =>
    exact slots1 (backward_linear_init_sound hr op hk a _ hst _ g _ _ _ _ hno {} out s' h _ qg _ _ _ hg hs2 hkk hn h0 K
      hid)
  | linearNonaligned hk htr hst hna hroute hrank hug hs2 hG hkk hGq hn h0 K hid =>
    exact slots1 (backward_linear_nonaligned_sound hr op hk a htr _ hst hna hroute _ hrank _ hug _ g _ _ _ _ {} out s' h _ qg
      _ _ _ _ _ hg hs2 hG hkk hGq hn h0 K hid)
  | normRms hk hl hw hx h0 K hid =>
    exact slots1 (backward_norm_rms_sound hr op hk hl _ _ g _ _ _ _ a {} out s' h _ qg _ _ hg hw hx h0 K hid)
  | normL2 hk hl ho hw hx hn h0 K hid =>
    exact slots1 (backward_norm_l2_sound hr op hk hl _ ho _ _ g _ _ _ _ a {} out s' h _ qg _ _ _ hg hw hx hn h0 K hid)
  | softmax hk hkeys hn h0 K hid =>
    exact slots1 (backward_softmax_sound hr op hk _ hkeys _ g _ _ a {} out s' h _ qg _ hg hn h0 K hid)
  | mul hk hx hy h0 hidx hidy =>
    exact slots2 (backward_mul_sound op hk _ _ _ g _ _ a {} out s' h _ _ qg _ _ hg hx hy h0 hidx hidy)
  | residual hk hn hkk h0 hids hidb =>
    exact slots2 (backward_residual_sound op hk hn _ g _ _ a {} out s' h _ _ qg _ hg hkk h0 hids hidb)
  | residualNormalized hk hn hkk hqa h0 K hids hidb =>
    exact slots2 (backward_residual_normalized_sound op hk hn _ g _ _ _ _ a {} out s' h _ _ qg _ _ hg hkk hqa h0 K
      hids hidb)
  | contract hk heff hkk hn hmb hy hma hx h0 K hida hidb =>
    exact slots2 (backward_contract_sound hr op hk a _ _ g _ _ heff _ _ {} out s' h _ _ qg _ _ _ _ _ _ hg hkk hn hmb
      hy hma hx h0 K hida hidb)
  | attend hk hsz hkeys he1 he2 hv hvm hw Kg hgm hD hT h0 K hidp hidv =>
    exact slots2 (backward_attend_sound hr op hk a _ _ _ _ _ g _ _ hsz hkeys he1 he2 _ _ _ {} out s' h _ _ qg _ _ _ _ _ _
      hg hv hvm hw (upper_common' hg Kg hgm h0.1) hD hT h0 K hidp hidv)
  | expand hk hin hn h0 K hid =>
    exact slots1 (backward_expand_sound op hk a one _ hin _ g _ _ {} out s' h _ qg _ hg hn h0 K hid)
  | gain hk hw h0 K hid =>
    exact slots1 (backward_gain_sound op hk _ g _ _ _ _ a {} out s' h _ qg _ hg hw h0 K hid)
  | lerp hk hw h0 K hida hidb =>
    exact slots2 (backward_lerp_sound hr op hk _ g _ _ _ _ a {} out s' h _ _ qg _ hg hw h0 K hida hidb)
  | reshape hk hin hratio h0 K hid =>
    exact slots1 (backward_reshape_sound op hk _ hin _ g _ _ a {} out s' h _ qg _ hg hratio h0 K hid)
  | passthrough hk h0 K hid =>
    rcases hk with hk | hk | hk | hk | hk
    · exact slots1 (backward_passthrough_sound op (Or.inl hk) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_passthrough_sound op (Or.inr (Or.inl hk)) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_passthrough_sound op (Or.inr (Or.inr hk)) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_shape_passthrough_sound op (Or.inl hk) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_shape_passthrough_sound op (Or.inr hk) _ g _ _ a {} out s' h _ qg hg h0 K hid)
  | concatInit hk htr hlen h0 K hid =>
    simp [backward, hk, htr, concat_slices] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    rw [List.forall₂_iff_zip]
    refine ⟨by simpa using hlen.symm, fun {o q} hoq => ?_⟩
    have ho := (List.of_mem_zip hoq).1
    have hqm := (List.of_mem_zip hoq).2
    simp at ho
    obtain ⟨-, rfl⟩ := ho
    exact ⟨_, rfl, upper_of_val_eq (upper_of_single hg K (hid q hqm) h0) (by simp)⟩
  | concatTraining hk htr hconcat hcat hcatq h0 hlen hq qx K hslots =>
    simp [backward, hk, htr, concat_slices, hconcat, maxOf_of_some hcat] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact concat_training_slots hr hg hcatq h0 K _ _ _ qx hlen hq hslots
  | add hk h0 K hida hidb =>
    exact slots2 (backward_add_sound op hk _ g _ _ a {} out s' h _ _ qg hg h0 K hida hidb)

/-- One backward op of a graph: the tensors it reads, the tensor it writes, the forward scales its rule reads, its
    parameter, multiplier and assumptions. -/
structure BOp where
  op : OpInfo
  inputs : List Nat
  output : Nat
  xs : List Exp
  p : Option ParamScales
  factor : Option Exp
  a : Assumptions

/-- The node of a backward op: the model's rule (`Rules.backward`); a failing rule contributes nothing (the bridge
    theorem requires every rule to succeed). -/
def BOp.node (b : BOp) : BNode where
  inputs := b.inputs
  output := b.output
  rule g := match (backward b.op b.xs g b.p b.factor b.a).run {} with
    | .ok (out, _) => out
    | .error _ => []

/-- The quantity of op b's contributions to tensor t: the sum over its slots that read t. -/
noncomputable def slotSum (inputs : List Nat) (qs : List (ℝ → ℝ)) (t : Nat) (N : ℝ) : ℝ :=
  (((inputs.zip qs).filter fun jq => jq.1 = t).map fun jq => jq.2 N).sum

theorem upperSum_slots (t : Nat) :
    ∀ (inputs : List Nat) (out : List (Option Exp)) (qs : List (ℝ → ℝ)), List.Forall₂ (SlotOK A r) out qs →
      (∀ q ∈ qs, Nonneg q) →
      UpperSum A r (slotSum inputs qs t) ((inputs.zip out).filterMap fun (j, c) => if j = t then c else none) := by
  intro inputs
  induction inputs with
  | nil => intro out qs _ _; exact upperSum_nil fun N _ => by simp [slotSum]
  | cons j js ih =>
    intro out qs hf hn
    cases hf with
    | nil => exact upperSum_nil fun N _ => by simp [slotSum]
    | @cons o q out' qs' hoq hrest =>
      have ih' := ih out' qs' hrest (fun q' hq' => hn q' (List.mem_cons_of_mem _ hq'))
      obtain ⟨m, rfl, hU⟩ := hoq
      by_cases hj : j = t
      · subst hj
        have := upperSum_append (upperSum_single hU) ih' (q := slotSum (j :: js) (q :: qs') j)
          (fun N _ => by simp [slotSum])
        simpa using this
      · have : slotSum (j :: js) (q :: qs') t = slotSum js qs' t := by
          funext N; simp [slotSum, hj]
        rw [this]
        simpa [hj] using ih'

/-- **Backward graph soundness from the claims.** Every op's rule succeeds and has its per-op hypotheses
    (`BwdHyp`, with `qslot b` the quantities of its contributions to its input slots), ops read only earlier
    tensors, a tensor's gradient is at most a constant times its seed plus the sum of the contributions reading it
    (the chain rule: `hsum`), an op whose output has no gradient contributes nothing (`hdead`). Then every tensor's
    gradient has the scale the backward pass computes. -/
theorem backward_graph_sound_of_claims (hr : ∀ a, 0 ≤ r a) (ops : List BOp) (seed : Nat → List Exp)
    (G : Nat → Option Exp) (hG : ∀ t, G t = maxList (seed t ++ ops.flatMap (fun b => bcontrib G b.node t)))
    (htopo : ∀ b ∈ ops, ∀ j ∈ b.inputs, j < b.output)
    (q : Nat → ℝ → ℝ) (seedQ : Nat → ℝ → ℝ) (qslot : BOp → List (ℝ → ℝ)) (K : ℝ)
    (hsum : ∀ t (N : ℝ), 1 ≤ N → q t N ≤ K * (seedQ t N + (ops.map fun b => slotSum b.inputs (qslot b) t N).sum))
    (hseed : ∀ t, UpperSum A r (seedQ t) (seed t)) (nseed : ∀ t, Nonneg (seedQ t))
    (nslot : ∀ b, ∀ x ∈ qslot b, Nonneg x)
    (hdead : ∀ b ∈ ops, G b.output = none → ∀ t (N : ℝ), 1 ≤ N → slotSum b.inputs (qslot b) t N = 0)
    (hok : ∀ b ∈ ops, ∀ g, ∃ out s', (backward b.op b.xs g b.p b.factor b.a).run {} = .ok (out, s'))
    (hyp : ∀ b ∈ ops, BwdHyp A r b.op b.xs b.p b.factor b.a (q b.output) (qslot b)) :
    ∀ t e, G t = some e → Upper A r (q t) e := by
  refine backward_graph_sound_gen hr ops BOp.node seed G hG htopo q seedQ (fun b => slotSum b.inputs (qslot b)) K hsum
    hseed nseed (fun b t N hN => List.sum_nonneg fun y hy => by
      obtain ⟨jq, hjq, rfl⟩ := List.mem_map.mp hy
      exact nslot b jq.2 (List.of_mem_zip (List.mem_filter.mp hjq).1).2 N hN) ?_ ?_
  · intro b hb t hcase N hN
    rcases hcase with hnone | hnot
    · exact hdead b hb hnone t N hN
    · simp only [slotSum]
      rw [List.filter_eq_nil_iff.mpr]
      · rfl
      · intro jq hjq heq
        simp only [decide_eq_true_eq] at heq
        exact hnot (heq ▸ (List.of_mem_zip hjq).1)
  · intro b hb g hgo hout t
    obtain ⟨out, s', hrun⟩ := hok b hb g
    have hslots := bwdHyp_slots hr (hyp b hb) g hout out s' hrun
    have : bcontrib G b.node t = (b.inputs.zip out).filterMap fun (j, c) => if j = t then c else none := by
      have hgo' : G b.output = some g := hgo
      unfold bcontrib
      simp only [BOp.node]
      rw [hgo']
      simp only [hrun]
    rw [this]
    exact upperSum_slots t b.inputs out (qslot b) hslots (nslot b)

end TensorEngine.Rules
