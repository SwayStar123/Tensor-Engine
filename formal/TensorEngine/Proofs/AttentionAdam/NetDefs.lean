/- The attention network of `AttentionAdam` (S positions, frozen tokens H_p = Σ_c x_pc u_c, one causal head, W_Q, W_K,
   W_V, W_O, readout v, loss derivatives `dl`) as an `AdamNet.Net`.

   Matrices: W_Q, W_K, W_V, W_O = 0, 1, 2, 3. Vector parameters: the embedding columns u_c (zero gradient: frozen) and
   the readout v. Tags: forward q, k, v (matrix uses on H_p), s (score moment ⟨Q_p, K_q⟩_n), A (attention output), Y
   (W_O use), f (output moment ⟨v, Y_p⟩_n); backward bY, bO (the W_Oᵀ use on the readout v, once per step), bA (ℓ_p'(f_p) bO), dp (attendBackP moment), bV, bQ, bK. The
   backward rows are n times the executed backward maps (`AttnNet.bY` ...), so every row is Θ(1). -/
import TensorEngine.Proofs.AdamNet.Defs
import TensorEngine.Proofs.AttentionLimit.Classes
import TensorEngine.Proofs.AttentionLimit.Grad
import TensorEngine.Proofs.AttentionLimit.SoftmaxPlx

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.AsNet

open AdamNet GenX AttnNet Ops
open Limits (PseudoLipschitz)

/-- The configuration: the shipped Adam (β₁, β₂, ε, η), the loss derivatives and the tokens. -/
structure Cfg (S d : ℕ) where
  adam : AdamMlp.Cfg
  dl : Fin S → ℝ → ℝ
  x : Fin S → Fin d → ℝ

/-- Regularity of the problem: every loss derivative ℓ_p' is Lipschitz, 0 < β₂ < 1, ε > 0. -/
structure Reg {S d : ℕ} (c : Cfg S d) : Prop where
  dl : ∀ p, Lip (c.dl p)
  β₂pos : 0 < c.adam.β₂
  β₂lt : c.adam.β₂ < 1
  εpos : 0 < c.adam.ε

/-- The instruction labels. -/
inductive Tg (S : ℕ) : Type
  | q (p : Fin S)
  | k (p : Fin S)
  | v (p : Fin S)
  | s (p q : Fin S)
  | A (p : Fin S)
  | Y (p : Fin S)
  | f (p : Fin S)
  | bY (p : Fin S)
  | bO
  | bA (p : Fin S)
  | dp (p q : Fin S)
  | bV (p : Fin S)
  | bQ (p : Fin S)
  | bK (p : Fin S)
  deriving DecidableEq, Fintype

namespace Tg

variable {S : ℕ}

/-- The dependency rank. -/
def rk : Tg S → ℕ
  | q _ | k _ | v _ => 0
  | s _ _ => 1
  | A _ => 2
  | Y _ => 3
  | f _ => 4
  | bY _ | bO => 5
  | bA _ => 6
  | dp _ _ | bV _ => 7
  | bQ _ | bK _ => 8

lemma enc_inj : Function.Injective fun a : Tg S => (Fintype.equivFin (Tg S) a : ℕ) :=
  Fin.val_injective.comp (Fintype.equivFin _).injective

end Tg

/-- The matrices W_Q, W_K, W_V, W_O. -/
abbrev Mt : Type := Fin 4

/-- The vector parameters: embedding columns and the readout. -/
abbrev Vc (d : ℕ) : Type := Fin d ⊕ Unit

variable {S d : ℕ} (c : Cfg S d)

/-- The readout v. -/
abbrev rdV : Vc d := .inr ()

/-- The token H_p = Σ_a x_pa u_a. -/
def Hs (p : Fin S) : RE (Tg S) (Vc d) := .sum fun a => RE.smul (c.x p a) (.vpar (.inl a))

/-- The attention weight P_pq of the score moments of row p, times e. -/
def wP (p q : Fin S) (e : RE (Tg S) (Vc d)) : RE (Tg S) (Vc d) :=
  .scl (fun u : Fin S → ℝ => causalSoftmaxRow p u q) (fun j => .s p j) e

/-- The softmax backward weight of row p at key k from the moments (scores, attendBackP). -/
def sBack (p k : Fin S) : (Fin (S + S) → ℝ) → ℝ := fun u =>
  causalSoftmaxBackRow p (fun j => u (Fin.castAdd S j)) (fun j => u (Fin.natAdd S j)) k

/-- The softmax backward weight bSc_pk times e. -/
def wB (p k : Fin S) (e : RE (Tg S) (Vc d)) : RE (Tg S) (Vc d) :=
  .scl (sBack p k) (Fin.append (fun j => .s p j) (fun j => .dp p j)) e

/-- The instructions. -/
def ins : Tg S → Ins (Tg S) Mt (Vc d)
  | .q p => .fwd 0 (Hs c p)
  | .k p => .fwd 1 (Hs c p)
  | .v p => .fwd 2 (Hs c p)
  | .s p q => .mom (.row (.q p)) (.row (.k q))
  | .A p => .row (.sum fun q => wP p q (.row (.v q)))
  | .Y p => .fwd 3 (.row (.A p))
  | .f p => .mom (.vpar rdV) (.row (.Y p))
  | .bY p => .row (.scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.vpar rdV))
  | .bO => .bwd 3 (.vpar rdV)
  | .bA p => .row (.scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.row .bO))
  | .dp p q => .mom (.row (.bA p)) (.row (.v q))
  | .bV q => .row (.sum fun p => wP p q (.row (.bA p)))
  | .bQ p => .row (.sum fun k => wB p k (.row (.k k)))
  | .bK q => .row (.sum fun p => wB p q (.row (.q p)))

/-- The gradient pairs of matrix m: W_Q, W_K, W_V on H_p, W_O on A_p. -/
def mgrad : Mt → Outer (Tg S) (Vc d)
  | 0 => ⟨S, fun p => .row (.bQ p), Hs c⟩
  | 1 => ⟨S, fun p => .row (.bK p), Hs c⟩
  | 2 => ⟨S, fun p => .row (.bV p), Hs c⟩
  | 3 => ⟨S, fun p => .row (.bY p), fun p => .row (.A p)⟩

/-- The embedding columns are frozen (no gradient pairs); the readout's pairs are ℓ_p'(f_p) and Y_p. -/
def vgrad : Vc d → Outer (Tg S) (Vc d)
  | .inl _ => ⟨0, Fin.elim0, Fin.elim0⟩
  | .inr _ => ⟨S, fun p => .scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.cst 1), fun p => .row (.Y p)⟩

/-- The attention network as an AdamNet network: matrices lr η/√n, eps ε/(n√n), the readout lr η, eps ε/n. -/
def net : AdamNet.Net (Tg S) Mt (Vc d) where
  N := AttnNet.Numbering.ofKey Tg.rk Tg.enc_inj
  ins := ins c
  mgrad := mgrad c
  vgrad := vgrad c
  vinit := fun _ => none
  β₁ := c.adam.β₁
  β₂ := c.adam.β₂
  mlr := fun _ => c.adam.η
  meps := fun _ => c.adam.ε
  vlr := fun _ => c.adam.η
  veps := fun _ => c.adam.ε

variable {c}

/-- The rank of a score or backward-score moment tag is below 8. -/
lemma rk_append_lt (p : Fin S) (j : Fin (S + S)) :
    Tg.rk (Fin.append (fun j => Tg.s p j) (fun j => Tg.dp p j) j) < 8 := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · rw [Fin.append_left]
    simp [Tg.rk]
  · rw [Fin.append_right]
    simp [Tg.rk]

theorem net_wf : (net c).WF := by
  intro a
  cases a <;> simp [net, ins, Ins.Reads, RE.Reads, Hs, wP, wB, RE.smul, Tg.rk, AttnNet.Numbering.ofKey] <;>
    first
    | omega
    | exact fun _ j => rk_append_lt _ j

/-! ### Regularity -/

lemma pl_softmax (p q : Fin S) : ∃ L r, PseudoLipschitz (fun u : Fin S → ℝ => causalSoftmaxRow p u q) L r :=
  ⟨2, 0, softmaxRow_pl p q⟩

lemma pl_sBack (p k : Fin S) : ∃ L r, PseudoLipschitz (sBack p k) L r :=
  (plx_softmaxBack (sc := fun j v => v (Fin.castAdd S j)) (dp := fun j v => v (Fin.natAdd S j))
    (fun _ => plx_coord _) (fun _ => plx_coord _) p k).pl

lemma pl_dl (hc : Reg c) (p : Fin S) : ∃ L r, PseudoLipschitz (fun u : Fin 1 → ℝ => c.dl p (u 0)) L r := by
  obtain ⟨K, hKn, hK⟩ := hc.dl p
  refine ⟨K, 0, fun u u' => ?_⟩
  rw [pow_zero, mul_one]
  have h0 : |u 0 - u' 0| ≤ ‖u - u'‖ := by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0
  exact (hK _ _).trans (mul_le_mul_of_nonneg_left h0 hKn)

/-- **The net is regular** (step-free: no `bmul`). -/
theorem net_reg (hc : Reg c) : (net c).Reg where
  β₂pos := hc.β₂pos
  β₂lt := hc.β₂lt
  meps _ := hc.εpos
  veps _ := hc.εpos
  ins a := by
    cases a <;> simp [net, ins, Ins.RegWith, RE.RegWith, Hs, wP, wB, RE.smul, lip_const_mul, pl_softmax, pl_sBack,
      pl_dl hc]
  mgrad k := by
    fin_cases k <;> simp [net, mgrad, Outer.RegWith, RE.RegWith, Hs, RE.smul, lip_const_mul]
  vgrad v := by
    rcases v with a | u
    · exact fun p => p.elim0
    · simp [net, vgrad, Outer.RegWith, RE.RegWith, pl_dl hc]

end TensorEngine.Programs.AttentionAdam.AsNet
