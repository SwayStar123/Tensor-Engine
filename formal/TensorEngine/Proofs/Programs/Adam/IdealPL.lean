/- Pseudo-Lipschitz calculus for the Adam MLP row functions, and the ideal program is a valid NETSOR⊤+ program
   (`jointPL_idealPhi`) when the limit outer functions Fs t, Gs t are Lipschitz.

   Generic form: the row u and the events z are functions U v, Zs v of a vector v ∈ ℝ^m with pseudo-Lipschitz
   coordinates (`GenX.Plx`); then every row function at step t is pseudo-Lipschitz in v as soon as the events it
   reads are (`plx_h1`, `plx_x1`, `plx_h2`, `plx_vv`, `plx_dd`, ...). Instances: v = (moments, row) for the program
   nonlinearities; v = ξ (the limit Gaussian row) for the limit row maps. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.History
import TensorEngine.Proofs.Programs.Adam.Congr
import TensorEngine.Proofs.Programs.General.X.MlpStep

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

/-- Regularity of the configuration: act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, ε > 0. -/
structure Reg (c : Cfg) : Prop where
  act : Lip c.act
  dact : Lip c.dact
  dl : Lip c.dl
  actB : ∃ B, ∀ x, |c.act x| ≤ B
  dactB : ∃ B, ∀ x, |c.dact x| ≤ B
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε

/-- Regularity of the act-generic limit: act and ℓ' Lipschitz, 0 < β₂ < 1, ε > 0 (act' is a piecewise expression,
    `AdamMlp.PwHyp`). -/
structure RegA (c : Cfg) : Prop where
  act : Lip c.act
  dl : Lip c.dl
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε

lemma Reg.regA {c : Cfg} (hc : Reg c) : RegA c := ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos⟩

/-- The history and row regularity used by the entry-form limit. -/
structure EntryRegA (c : Cfg) [p : Plan c] : Prop where
  act : Lip c.act
  dl : Lip c.dl
  matrix : BddLip p.matrix.2.U
  input : BddLip p.input.2.U
  readout : BddLip p.readout.2.U

theorem RegA.entry {c : Cfg} (h : RegA c) : EntryRegA c := by
  have hb := adS_bddLip (c := c) h.β₂pos h.β₂lt h.εpos
  exact ⟨h.act, h.dl, hb, hb, hb⟩

instance {c : Cfg} : Coe (RegA c) (EntryRegA c) := ⟨RegA.entry⟩

theorem history_pl {U : (t : ℕ) → (Fin (t + 1) → ℝ) → ℝ} (h : BddLip U) (t : ℕ) :
    ∃ L, PseudoLipschitz (U t) L 0 := by
  obtain ⟨-, L, -, hL⟩ := h t
  exact ⟨L, fun g g' => by simpa using hL g g'⟩

/-- The limit outer functions are Lipschitz (pseudo-Lipschitz of degree 0, sup norm). -/
def OuterPL (Fs : OuterFns) : Prop := ∀ t, ∃ L, PseudoLipschitz (Fs t) L 0

variable {c : Cfg}

lemma adS_plip (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.ε) (t : ℕ) :
    ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => adS c g) L 0 := by
  obtain ⟨L, -, hL⟩ := adS_lip hβ₂ hβ₂' hε t
  exact ⟨L, fun g g' => by simpa using hL g g'⟩

lemma adS_pl (hc : RegA c) (t : ℕ) : ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => adS c g) L 0 :=
  adS_plip hc.β₂pos hc.β₂lt hc.εpos t

section Plx

variable {m : ℕ}

lemma Plx.comp_vec {t : ℕ} {ψ : (Fin t → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    {P : (Fin m → ℝ) → Fin t → ℝ} (hP : ∀ r, Plx fun v => P v r) : Plx fun v => ψ (P v) :=
  LocPL.comp_pl hψ (F := fun r _ v => P v r) hP

lemma Plx.sum {ι : Type*} (S : Finset ι) {f : ι → (Fin m → ℝ) → ℝ} (hf : ∀ i ∈ S, Plx (f i)) :
    Plx fun v => ∑ i ∈ S, f i v :=
  LocPL.finset_sum S (F := fun i _ v => f i v) hf

variable (hc : Reg c) {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) {E : ℕ}
  (hZ : ∀ e < E, Plx fun v => Zs v e)
include hc hU hZ

lemma plx_d1 {s : ℕ} (h : 3 * s + 2 < E) : Plx fun v => d1 c (U v) (Zs v) s := by
  unfold d1
  exact (hU _).sub ((plx_const _).mul (hZ _ h))

lemma plx_h1 : ∀ t, 3 * t ≤ E → Plx fun v => h1 c (U v) (Zs v) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht
  cases t with
  | zero =>
    simp only [h1_zero]
    exact hU 0
  | succ t =>
      simp only [h1_succ]
      obtain ⟨L, hL⟩ := adS_pl hc.regA (t + 1)
      refine (ih t (Nat.lt_succ_self t) (by omega)).sub ((plx_const _).mul (Plx.comp_vec hL fun r => ?_))
      have := r.isLt
      exact (plx_d1 hc hU hZ (by omega)).mul ((ih r (by omega) (by omega)).comp hc.dact)

lemma plx_x1 {t : ℕ} (ht : 3 * t ≤ E) : Plx fun v => x1 c (U v) (Zs v) t :=
  (plx_h1 hc hU hZ t ht).comp hc.act

lemma plx_h2 {t : ℕ} (ht : 3 * t < E) : Plx fun v => h2 c (U v) (Zs v) t := by
  unfold h2
  exact (hU _).sub ((plx_const _).mul (hZ _ ht))

lemma plx_gV {r : ℕ} (hr : 3 * r + 1 < E) : Plx fun v => gV c (U v) (Zs v) r := by
  unfold gV
  exact ((hZ _ hr).comp hc.dl).mul ((plx_h2 hc hU hZ (by omega)).comp hc.act)

lemma plx_vv {t : ℕ} (ht : 3 * t ≤ E) : Plx fun v => vv c (U v) (Zs v) t := by
  unfold vv
  refine (hU 1).sub ((plx_const _).mul (Plx.sum _ fun s _ => ?_))
  obtain ⟨L, hL⟩ := adS_pl hc.regA (s + 1)
  refine Plx.comp_vec hL fun r => plx_gV hc hU hZ ?_
  have := r.isLt
  have := s.isLt
  omega

lemma plx_dd {t : ℕ} (ht : 3 * t + 1 < E) : Plx fun v => dd c (U v) (Zs v) t := by
  unfold dd
  exact (((hZ _ ht).comp hc.dl).mul (plx_vv hc hU hZ (by omega))).mul ((plx_h2 hc hU hZ (by omega)).comp hc.dact)

lemma plx_phiRow (k : ℕ) (hk : k ≤ E + 2) : Plx fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · simp only [ite_eq_left h0]
    exact plx_x1 hc hU hZ (by omega)
  simp only [ite_eq_right h0]
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · simp only [ite_eq_left h2]
    exact plx_dd hc hU hZ (by omega)
  simp only [ite_eq_right h2]
  exact plx_const 1

lemma plx_psiRow (k : ℕ) (hk : k ≤ E + 2) : Plx fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 3 = 1
  · simp only [ite_eq_left h1]
    exact (plx_vv hc hU hZ (by omega)).mul ((plx_h2 hc hU hZ (by omega)).comp hc.act)
  simp only [ite_eq_right h1]
  exact plx_const 0

end Plx

/-! ### The ideal events are pseudo-Lipschitz -/

section Ideal

variable (hc : Reg c) {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs) {m : ℕ}
  {U M : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) (hM : ∀ b, Plx fun v => M v b)
include hc hF hG hU hM

/-- Every ideal event of a row is pseudo-Lipschitz in v when the row and the moments are. -/
lemma plx_idealZ : ∀ e, Plx fun v => idealZ c Fs Gs (U v) (M v) e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  simp only [idealZ_eq Fs Gs _ _ e]
  unfold evIdeal
  have hZ : ∀ e' < e, Plx fun v => idealZ c Fs Gs (U v) (M v) e' := ih
  have := Nat.div_mul_le_self e 3
  have := Nat.mod_add_div e 3
  by_cases h0 : e % 3 = 0
  · simp only [ite_eq_left h0]
    obtain ⟨L, hL⟩ := hF (e / 3)
    exact Plx.comp_vec hL fun r => plx_dd hc hU hZ (by have := r.isLt; omega)
  simp only [ite_eq_right h0]
  by_cases h1 : e % 3 = 1
  · simp only [ite_eq_left h1]
    exact hM _
  simp only [ite_eq_right h1]
  obtain ⟨L, hL⟩ := hG (e / 3)
  exact Plx.comp_vec hL fun r => plx_x1 hc hU hZ (by have := r.isLt; omega)

lemma plx_ideal_phiRow (k : ℕ) : Plx fun v => phiRow c k (U v) (idealZ c Fs Gs (U v) (M v)) :=
  plx_phiRow hc hU (E := k) (fun e _ => plx_idealZ hc hF hG hU hM e) k (by omega)

lemma plx_ideal_psiRow (k : ℕ) : Plx fun v => psiRow c k (U v) (idealZ c Fs Gs (U v) (M v)) :=
  plx_psiRow hc hU (E := k) (fun e _ => plx_idealZ hc hF hG hU hM e) k (by omega)

end Ideal

variable (hc : Reg c) {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

/-- **The ideal program's inputs are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPhi : JointPL (idealPhi c Fs Gs) := fun a =>
  (plx_ideal_phiRow hc hF hG (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b) a).pl

end TensorEngine.Programs.AdamMlp
