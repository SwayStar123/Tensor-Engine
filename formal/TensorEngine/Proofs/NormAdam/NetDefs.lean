/- The normalised MLP with a trained RMSNorm gain (x0 = (1, 0)) of a program `Cfg` (norm scale `c.scale`) as an
   `AdamNet.Net`.

   One matrix W. Vector parameters: U's column 0 (h1 = U x0; column 1 is multiplied by x0's zero and never read), the
   readout v and the gain g (constant init γ: `vinit`, so `vmul` may multiply by it). Tags: μ (moment ⟨a, a⟩_n = ms(a),
   a = act(h1)), h2 (W use on x1 = g s(μ) a), f (output moment ⟨v, act(h2)⟩_n), d1 (Wᵀ use on δh2), τ (moment
   ⟨g δx1, a⟩_n).
   dA = s(μ) g δx1 − s(μ)³ τ a is the executed norm backward, so every row is the executed one (no factor n). -/
import TensorEngine.Proofs.AdamNet.Defs
import TensorEngine.Proofs.AttentionLimit.Classes
import TensorEngine.Proofs.NormAdam.Construction

noncomputable section

namespace TensorEngine.Programs.NormAdamExec.AsNet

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

/-- The vector parameters: U's column 0, the readout, the gain, named so that the slots are 0, 1, 2. -/
abbrev Vc : Type := Fin 3

def uP : Vc := (Fintype.equivFin Vc).symm ⟨0, by simp [Vc]⟩
def vP : Vc := (Fintype.equivFin Vc).symm ⟨1, by simp [Vc]⟩
def gP : Vc := (Fintype.equivFin Vc).symm ⟨2, by simp [Vc]⟩

lemma vc_cases (w : Vc) : w = uP ∨ w = vP ∨ w = gP := by
  have h : (Fintype.equivFin Vc w : ℕ) < 3 := by simpa [Vc] using (Fintype.equivFin Vc w).isLt
  have hw : ∀ i : Fin (Fintype.card Vc), w = (Fintype.equivFin Vc).symm i ↔ Fintype.equivFin Vc w = i :=
    fun i => Equiv.eq_symm_apply _
  rcases (by omega : (Fintype.equivFin Vc w : ℕ) = 0 ∨ (Fintype.equivFin Vc w : ℕ) = 1 ∨
      (Fintype.equivFin Vc w : ℕ) = 2) with h | h | h
  · exact .inl ((hw _).2 (Fin.ext h))
  · exact .inr (.inl ((hw _).2 (Fin.ext h)))
  · exact .inr (.inr ((hw _).2 (Fin.ext h)))

lemma uP_ne_vP : uP ≠ vP := fun h => by simpa [uP, vP] using congrArg Fin.val ((Fintype.equivFin Vc).symm.injective h)
lemma uP_ne_gP : uP ≠ gP := fun h => by simpa [uP, gP] using congrArg Fin.val ((Fintype.equivFin Vc).symm.injective h)
lemma vP_ne_gP : vP ≠ gP := fun h => by simpa [vP, gP] using congrArg Fin.val ((Fintype.equivFin Vc).symm.injective h)

variable (c : Cfg) (e : NonSmooth.PExpr 1)

/-- The scale of the norm at the moment. -/
def SC : RE Tg Vc → RE Tg Vc := .scl (fun u : Fin 1 → ℝ => c.scale (u 0)) fun _ => .mu

/-- a = act(h1). -/
def A1 : RE Tg Vc := .lip c.act (.vpar uP)

/-- x1 = g s(μ) a. -/
def X1 : RE Tg Vc := .vmul gP (SC c (A1 c))

/-- δh2 = act'(h2) ℓ'(f) v. -/
def DD : RE Tg Vc := .bmul e (.row .h2) (.scl (fun u : Fin 1 → ℝ => c.dl (u 0)) (fun _ => .f) (.vpar vP))

/-- g δx1. -/
def GD : RE Tg Vc := .vmul gP (.row .d1)

/-- dA = s(μ) g δx1 − s(μ)³ τ a. -/
def DA : RE Tg Vc :=
  .sum ![SC c (GD), .scl (fun u : Fin 2 → ℝ => -(c.scale (u 0) ^ 3 * u 1)) ![.mu, .tau] (A1 c)]

def ins : Tg → Ins Tg Unit Vc
  | .mu => .mom (A1 c) (A1 c)
  | .h2 => .fwd () (X1 c)
  | .f => .mom (.vpar vP) (.lip c.act (.row .h2))
  | .d1 => .bwd () (DD c e)
  | .tau => .mom GD (A1 c)

/-- The gradient pairs: W's δh2 ⊗ x1, U's act'(h1) dA, the readout's ℓ'(f) act(h2), the gain's δx1 s(μ) a. -/
def vgrad (w : Vc) : Outer Tg Vc :=
  if w = uP then ⟨1, fun _ => .bmul e (.vpar uP) (DA c), fun _ => .cst 1⟩
  else if w = vP then
    ⟨1, fun _ => .scl (fun u : Fin 1 → ℝ => c.dl (u 0)) (fun _ => .f) (.cst 1), fun _ => .lip c.act (.row .h2)⟩
  else ⟨1, fun _ => .row .d1, fun _ => SC c (A1 c)⟩

/-- The normalised MLP (activation derivative the kernel `e`) as an AdamNet network: matrix lr η/√n, eps ε/(n√n);
    vectors lr η (the gain ηG), eps ε/n. -/
def net : AdamNet.Net Tg Unit Vc where
  N := AttnNet.Numbering.ofRank Tg.rk
  ins := ins c e
  mgrad := fun _ => ⟨1, fun _ => DD c e, fun _ => X1 c⟩
  vgrad := vgrad c e
  vinit := fun w => if w = gP then some c.γ else none
  β₁ := c.β₁
  β₂ := c.β₂
  mlr := fun _ => c.η
  meps := fun _ => c.εAdam
  vlr := fun w => if w = gP then c.ηG else c.η
  veps := fun _ => c.εAdam

variable {c} {e}

/-- The numbering of the tags is their rank. -/
lemma idx_eq (a : Tg) : (net c e).N.idx a = Tg.rk a := by
  show AttnNet.keyIdx Tg.rk _ a = _
  unfold AttnNet.keyIdx
  have h : ∀ b : Tg, toLex (Tg.rk b, ((Fintype.equivFin Tg b : Fin _) : ℕ)) <
      toLex (Tg.rk a, ((Fintype.equivFin Tg a : Fin _) : ℕ)) ↔ Tg.rk b < Tg.rk a := by
    intro b
    rw [Prod.Lex.toLex_lt_toLex]
    refine ⟨?_, Or.inl⟩
    rintro (h | ⟨h, h'⟩)
    · exact h
    · have : b = a := by cases a <;> cases b <;> simp [Tg.rk] at h ⊢
      subst this
      omega
  rw [Finset.filter_congr (fun b _ => h b)]
  cases a <;> decide

lemma vgrad_u : (net c e).vgrad uP = ⟨1, fun _ => .bmul e (.vpar uP) (DA c), fun _ => .cst 1⟩ := by
  simp [net, vgrad]

lemma vgrad_v : (net c e).vgrad vP =
    ⟨1, fun _ => .scl (fun u : Fin 1 → ℝ => c.dl (u 0)) (fun _ => .f) (.cst 1), fun _ => .lip c.act (.row .h2)⟩ := by
  simp [net, vgrad, uP_ne_vP.symm]

lemma vgrad_g : (net c e).vgrad gP = ⟨1, fun _ => .row .d1, fun _ => SC c (A1 c)⟩ := by
  simp [net, vgrad, uP_ne_gP.symm, vP_ne_gP.symm]

theorem net_wf : (net c e).WF := by
  intro a
  cases a <;> simp [net, ins, Ins.Reads, RE.Reads, A1, X1, SC, DD, GD, Tg.rk]

/-! ### Regularity -/

lemma pl_lip {g : ℝ → ℝ} (hg : Lip g) : ∃ L p, Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => g (u 0)) L p :=
  ((plx_coord (0 : Fin 1)).comp hg).pl

/-- σ(μ, τ) = −s(μ)³ τ is pseudo-Lipschitz. -/
lemma pl_sigma (hs : Lip c.scale) :
    ∃ L p, Limits.PseudoLipschitz (fun u : Fin 2 → ℝ => -(c.scale (u 0) ^ 3 * u 1)) L p := by
  have hs := (plx_coord (0 : Fin 2)).comp hs
  have h : Plx fun u : Fin 2 → ℝ => -1 * (((c.scale (u 0) * c.scale (u 0)) *
      c.scale (u 0)) * u 1) := (plx_const (-1)).mul (((hs.mul hs).mul hs).mul (plx_coord 1))
  have h' : Plx fun u : Fin 2 → ℝ => -(c.scale (u 0) ^ 3 * u 1) := LocPL.congr (fun _ _ => by ring) h
  exact h'.pl

section Reg

variable {ker : NonSmooth.PExpr 1 → Prop}

lemma regAct (hc : RegA c) : (A1 c).RegWith ker (net c e).Bdd := ⟨hc.act, trivial⟩

lemma regSc (hc : RegA c) {a : RE Tg Vc} (ha : a.RegWith ker (net c e).Bdd) :
    (SC c a).RegWith ker (net c e).Bdd :=
  ⟨pl_lip hc.scale, ha⟩

lemma regX1 (hc : RegA c) : (X1 c).RegWith ker (net c e).Bdd :=
  ⟨by simp [AdamNet.Net.Bdd, net], regSc hc (regAct hc)⟩

lemma regGd : (GD : RE Tg Vc).RegWith ker (net c e).Bdd := ⟨by simp [AdamNet.Net.Bdd, net], trivial⟩

lemma regDD (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF) (hk : ker e)
    (hde : ∀ x, e.eval ![x] = c.dact x) : (DD c e).RegWith ker (net c e).Bdd := by
  obtain ⟨B, hB⟩ := hdb
  exact ⟨⟨B, fun x => by
    rw [hde]
    exact hB x⟩, hl, hk, trivial, pl_lip hc.dl, trivial⟩

lemma regDA (hc : RegA c) : (DA c).RegWith ker (net c e).Bdd := by
  intro i
  fin_cases i
  · exact regSc hc regGd
  · exact ⟨pl_sigma hc.scale, regAct hc⟩

/-- **The net is regular** for a regular program and a bounded Lipschitz-well-formed kernel `e` of act' in `ker`. -/
theorem net_reg (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF)
    (hk : ker e) (hde : ∀ x, e.eval ![x] = c.dact x) : (net c e).RegWith ker where
  β₂pos := hc.β₂pos
  β₂lt := hc.β₂lt
  meps _ := hc.εAdam
  veps _ := hc.εAdam
  ins a := by
    cases a
    · exact ⟨regAct hc, regAct hc⟩
    · exact regX1 hc
    · exact ⟨trivial, hc.act, trivial⟩
    · exact regDD hc hdb hl hk hde
    · exact ⟨regGd, regAct hc⟩
  mgrad _ := fun _ => ⟨regDD hc hdb hl hk hde, regX1 hc⟩
  vgrad k := by
    rcases vc_cases k with rfl | rfl | rfl
    · rw [vgrad_u]
      exact fun _ => ⟨⟨⟨hdb.choose, fun x => by
        rw [hde]
        exact hdb.choose_spec x⟩, hl, hk, trivial, regDA hc⟩, trivial⟩
    · rw [vgrad_v]
      exact fun _ => ⟨⟨pl_lip hc.dl, trivial⟩, hc.act, trivial⟩
    · rw [vgrad_g]
      exact fun _ => ⟨trivial, regSc hc (regAct hc)⟩

end Reg

end TensorEngine.Programs.NormAdamExec.AsNet
