/- The normalised MLP with a trained RMSNorm gain (`NormAdam.Net`, x0 = (1, 0)) as an `AdamNet.Net`.

   One matrix W. Vector parameters: U's column 0 (h1 = U x0; column 1 is multiplied by x0's zero and never read), the
   readout v and the gain g (constant init γ: `vinit`, so `vmul` may multiply by it). Tags: μ (moment ⟨a, a⟩_n = ms(a),
   a = act(h1)), h2 (W use on x1 = g s(μ) a), f (output moment ⟨v, act(h2)⟩_n), d1 (Wᵀ use on δh2), τ (moment ⟨g δx1, a⟩_n).
   dA = s(μ) g δx1 − s(μ)³ τ a is the executed norm backward, so every row is the executed one (no factor n). -/
import TensorEngine.Proofs.AdamNet.Numbering
import TensorEngine.Proofs.NormAdam.Defs
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.NormLimit.ScaleFn

noncomputable section

namespace TensorEngine.Programs.NormAdam.AsNet

open AdamNet GenX

/-- The instruction labels. -/
inductive Tg : Type
  | mu
  | h2
  | f
  | d1
  | tau
  deriving DecidableEq

instance : Fintype Tg := ⟨{.mu, .h2, .f, .d1, .tau}, fun a => by cases a <;> simp⟩

/-- The dependency rank. -/
def Tg.rk : Tg → ℕ
  | .mu => 0
  | .h2 => 1
  | .f => 2
  | .d1 => 3
  | .tau => 4

/-- The vector parameters: U's column 0, the readout, the gain. -/
inductive Vc : Type
  | u
  | v
  | g
  deriving DecidableEq

instance : Fintype Vc := ⟨{.u, .v, .g}, fun a => by cases a <;> simp⟩

variable (c : Cfg) (e : NonSmooth.PExpr 1)

/-- The scale of the norm at the moment. -/
def sc : RE Tg Vc → RE Tg Vc := .scl (fun u : Fin 1 → ℝ => NormNet.sN c.εNorm (u 0)) fun _ => .mu

/-- a = act(h1). -/
def act1 : RE Tg Vc := .lip c.act (.vpar .u)

/-- x1 = g s(μ) a. -/
def x1 : RE Tg Vc := .vmul .g (sc c (act1 c))

/-- δh2 = act'(h2) ℓ'(f) v. -/
def dd : RE Tg Vc := .bmul e (.row .h2) (.scl (fun u : Fin 1 → ℝ => c.dl (u 0)) (fun _ => .f) (.vpar .v))

/-- g δx1. -/
def gd : RE Tg Vc := .vmul .g (.row .d1)

/-- dA = s(μ) g δx1 − s(μ)³ τ a. -/
def dA : RE Tg Vc :=
  .sum ![sc c (gd), .scl (fun u : Fin 2 → ℝ => -(NormNet.sN c.εNorm (u 0) ^ 3 * u 1)) ![.mu, .tau] (act1 c)]

def ins : Tg → Ins Tg Unit Vc
  | .mu => .mom (act1 c) (act1 c)
  | .h2 => .fwd () (x1 c)
  | .f => .mom (.vpar .v) (.lip c.act (.row .h2))
  | .d1 => .bwd () (dd c e)
  | .tau => .mom gd (act1 c)

/-- The gradient pairs: W's δh2 ⊗ x1, U's act'(h1) dA, the readout's ℓ'(f) act(h2), the gain's δx1 s(μ) a. -/
def vgrad : Vc → Outer Tg Vc
  | .u => ⟨1, fun _ => .bmul e (.vpar .u) (dA c), fun _ => .cst 1⟩
  | .v => ⟨1, fun _ => .scl (fun u : Fin 1 → ℝ => c.dl (u 0)) (fun _ => .f) (.cst 1), fun _ => .lip c.act (.row .h2)⟩
  | .g => ⟨1, fun _ => .row .d1, fun _ => sc c (act1 c)⟩

/-- The normalised MLP (activation derivative the kernel `e`) as an AdamNet network: matrix lr η/√n, eps ε/(n√n);
    vectors lr η (the gain ηG), eps ε/n. -/
def net : AdamNet.Net Tg Unit Vc where
  N := numbering Tg.rk
  ins := ins c e
  mgrad := fun _ => ⟨1, fun _ => dd c e, fun _ => x1 c⟩
  vgrad := vgrad c e
  vinit := fun | .g => some c.γ | _ => none
  β₁ := c.β₁
  β₂ := c.β₂
  mlr := fun _ => c.η
  meps := fun _ => c.εAdam
  vlr := fun | .g => c.ηG | _ => c.η
  veps := fun _ => c.εAdam

variable {c} {e}

theorem net_wf : (net c e).WF := by
  intro a
  cases a <;> simp [net, ins, Ins.Reads, RE.Reads, act1, x1, sc, dd, gd, Tg.rk]

/-! ### Regularity -/

lemma pl_lip {g : ℝ → ℝ} (hg : Lip g) : ∃ L p, Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => g (u 0)) L p :=
  ((plx_coord (0 : Fin 1)).comp hg).pl

/-- σ(μ, τ) = −s(μ)³ τ is pseudo-Lipschitz. -/
lemma pl_sigma (hε : 0 < c.εNorm) :
    ∃ L p, Limits.PseudoLipschitz (fun u : Fin 2 → ℝ => -(NormNet.sN c.εNorm (u 0) ^ 3 * u 1)) L p := by
  have hs := (plx_coord (0 : Fin 2)).comp (NormNet.sN_lip hε)
  have h : Plx fun u : Fin 2 → ℝ => -1 * (((NormNet.sN c.εNorm (u 0) * NormNet.sN c.εNorm (u 0)) *
      NormNet.sN c.εNorm (u 0)) * u 1) := (plx_const (-1)).mul (((hs.mul hs).mul hs).mul (plx_coord 1))
  have h' : Plx fun u : Fin 2 → ℝ => -(NormNet.sN c.εNorm (u 0) ^ 3 * u 1) := LocPL.congr (fun _ _ => by ring) h
  exact h'.pl

section Reg

variable {ker : NonSmooth.PExpr 1 → Prop}

lemma regAct (hc : AdamMlp.RegA c.adam) : (act1 c).RegWith ker (net c e).Bdd := ⟨hc.act, trivial⟩

lemma regSc (hε : 0 < c.εNorm) {a : RE Tg Vc} (ha : a.RegWith ker (net c e).Bdd) :
    (sc c a).RegWith ker (net c e).Bdd :=
  ⟨pl_lip (NormNet.sN_lip hε), ha⟩

lemma regX1 (hc : AdamMlp.RegA c.adam) (hε : 0 < c.εNorm) : (x1 c).RegWith ker (net c e).Bdd :=
  ⟨rfl, regSc hε (regAct hc)⟩

lemma regGd : (gd : RE Tg Vc).RegWith ker (net c e).Bdd := ⟨rfl, trivial⟩

lemma regDD (hc : AdamMlp.RegA c.adam) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF) (hk : ker e)
    (hde : ∀ x, e.eval ![x] = c.dact x) : (dd c e).RegWith ker (net c e).Bdd := by
  obtain ⟨B, hB⟩ := hdb
  exact ⟨⟨B, fun x => by
    rw [hde]
    exact hB x⟩, hl, hk, trivial, pl_lip hc.dl, trivial⟩

lemma regDA (hc : AdamMlp.RegA c.adam) (hε : 0 < c.εNorm) : (dA c).RegWith ker (net c e).Bdd := by
  intro i
  fin_cases i
  · exact regSc hε regGd
  · exact ⟨pl_sigma hε, regAct hc⟩

/-- **The net is regular** for ε_norm > 0 and a bounded Lipschitz-well-formed kernel `e` of act' in `ker`. -/
theorem net_reg (hc : AdamMlp.RegA c.adam) (hε : 0 < c.εNorm) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF)
    (hk : ker e) (hde : ∀ x, e.eval ![x] = c.dact x) : (net c e).RegWith ker where
  β₂pos := hc.β₂pos
  β₂lt := hc.β₂lt
  meps _ := hc.εpos
  veps _ := hc.εpos
  ins a := by
    cases a
    · exact ⟨regAct hc, regAct hc⟩
    · exact regX1 hc hε
    · exact ⟨trivial, hc.act, trivial⟩
    · exact regDD hc hdb hl hk hde
    · exact ⟨regGd, regAct hc⟩
  mgrad _ := fun _ => ⟨regDD hc hdb hl hk hde, regX1 hc hε⟩
  vgrad k := by
    cases k
    · exact fun _ => ⟨⟨⟨hdb.choose, fun x => by
        rw [hde]
        exact hdb.choose_spec x⟩, hl, hk, trivial, regDA hc hε⟩, trivial⟩
    · exact fun _ => ⟨⟨pl_lip hc.dl, trivial⟩, hc.act, trivial⟩
    · exact fun _ => ⟨trivial, regSc hε (regAct hc)⟩

end Reg

end TensorEngine.Programs.NormAdam.AsNet
