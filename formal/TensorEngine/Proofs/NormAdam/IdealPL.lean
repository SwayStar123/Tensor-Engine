/- Pseudo-Lipschitz calculus for the NormAdam row functions, and the ideal program is a valid NETSOR⊤+ program
   (`jointPL_idealPhi`, `jointPL_idealPsi`) when the limit outer functions are Lipschitz.

   As for `AdamMlp`: the row u and the events z are functions U v, Zs v of a vector v with pseudo-Lipschitz
   coordinates; every row function at step t is pseudo-Lipschitz in v as soon as the events it reads are. The norm
   enters through the program's scale of the RMS event (the network's `NormNet.sN ε`, Lipschitz for ε > 0). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormAdam.Congr
import TensorEngine.Proofs.Programs.Adam.IdealPL

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits

/-- Regularity of the program: act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, positive Adam epsilon, a
    Lipschitz positive norm scale (for the network's program: ε_norm > 0, `reg_ofNet_iff`). -/
structure Reg (c : Cfg) : Prop where
  act : Lip c.act
  dact : Lip c.dact
  dl : Lip c.dl
  actB : ∃ B, ∀ x, |c.act x| ≤ B
  dactB : ∃ B, ∀ x, |c.dact x| ≤ B
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εAdam : 0 < c.εAdam
  scale : Lip c.scale
  scalePos : ∀ m, 0 < c.scale m

/-- Regularity of the act-generic limit: act, ℓ' Lipschitz, 0 < β₂ < 1, positive Adam epsilon, a Lipschitz positive
    norm scale (act' is a piecewise expression, `PwHyp`). -/
structure RegA (c : Cfg) : Prop where
  act : Lip c.act
  dl : Lip c.dl
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εAdam : 0 < c.εAdam
  scale : Lip c.scale
  scalePos : ∀ m, 0 < c.scale m

variable {c : Cfg}

lemma Reg.regA (hc : Reg c) : RegA c :=
  ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εAdam, hc.scale, hc.scalePos⟩

/-- The Adam part of a regular configuration is regular. -/
lemma Reg.adam (hc : Reg c) : AdamMlp.Reg c.adam :=
  ⟨hc.act, hc.dact, hc.dl, hc.actB, hc.dactB, hc.β₂pos, hc.β₂lt, hc.εAdam⟩

lemma RegA.adam (hc : RegA c) : AdamMlp.RegA c.adam := ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εAdam⟩

lemma sN_pos {ε : ℝ} (hε : 0 < ε) (m : ℝ) : 0 < NormNet.sN ε m :=
  one_div_pos.2 (Real.sqrt_pos.2 (add_pos_of_nonneg_of_pos (le_max_right _ _) hε))

/-- The network's program is regular iff its Adam part is and ε_norm > 0. -/
lemma reg_ofNet_iff {c : NormAdam.Cfg} : Reg c ↔ AdamMlp.Reg c.adam ∧ 0 < c.εNorm := by
  refine ⟨fun hc => ⟨hc.adam, ?_⟩, fun ⟨hc, hε⟩ =>
    ⟨hc.act, hc.dact, hc.dl, hc.actB, hc.dactB, hc.β₂pos, hc.β₂lt, hc.εpos, NormNet.sN_lip hε, sN_pos hε⟩⟩
  have h := hc.scalePos 0
  simp only [Cfg.ofNet_scale, NormNet.sN, max_self, zero_add, one_div, inv_pos] at h
  exact Real.sqrt_pos.1 h

/-- The network's program is act-generically regular when its Adam part is and ε_norm > 0. -/
lemma regA_ofNet {c : NormAdam.Cfg} (hc : AdamMlp.RegA c.adam) (hε : 0 < c.εNorm) : RegA c :=
  ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos, NormNet.sN_lip hε, sN_pos hε⟩

lemma plx_cube {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : Plx f) : Plx fun v => f v ^ 3 :=
  LocPL.congr (fun _ v => by ring) ((hf.mul hf).mul hf)

section Plx

variable {m : ℕ} (hc : Reg c) {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) {E : ℕ}
  (hZ : ∀ e < E, Plx fun v => Zs v e)
include hc hU hZ

omit hU in
lemma plx_sc {t : ℕ} (h : 5 * t < E) : Plx fun v => sc c (Zs v) t := (hZ _ h).comp hc.scale

omit hc in
lemma plx_dx {t : ℕ} (h : 5 * t + 3 < E) : Plx fun v => dx c (U v) (Zs v) t :=
  (hU _).sub ((plx_const _).mul (hZ _ h))

lemma plx_hg : ∀ t, 5 * t ≤ E →
    (Plx fun v => h1 c (U v) (Zs v) t) ∧ Plx fun v => gm c (U v) (Zs v) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht
  cases t with
  | zero =>
      simp only [h1_zero, gm_zero]
      exact ⟨hU 0, plx_const _⟩
  | succ t =>
      simp only [h1_succ, gm_succ]
      have hr : ∀ r : Fin (t + 1), ((Plx fun v => h1 c (U v) (Zs v) r) ∧ Plx fun v => gm c (U v) (Zs v) r) ∧
          (Plx fun v => dx c (U v) (Zs v) r) ∧ Plx fun v => sc c (Zs v) r := fun r => by
        have := r.isLt
        exact ⟨ih r (by omega) (by omega), plx_dx hU hZ (by omega), plx_sc hc hZ (by omega)⟩
      obtain ⟨L, hL⟩ := AdamMlp.adS_pl hc.adam.regA (t + 1)
      have ht' := ih t (Nat.lt_succ_self t) (by omega)
      refine ⟨ht'.1.sub ((plx_const _).mul (AdamMlp.Plx.comp_vec hL fun r => ?_)),
        ht'.2.sub ((plx_const _).mul (AdamMlp.Plx.comp_vec hL fun r => ?_))⟩
      · obtain ⟨⟨hh, hg⟩, hd, hs⟩ := hr r
        have := r.isLt
        unfold dA aa
        exact (hh.comp hc.dact).mul (((hg.mul hd).mul hs).sub
          (((hh.comp hc.act).mul (hZ _ (by omega))).mul (plx_cube hs)))
      · obtain ⟨⟨hh, -⟩, hd, hs⟩ := hr r
        unfold gG aa
        exact (hd.mul (hh.comp hc.act)).mul hs

lemma plx_h1 (t : ℕ) (ht : 5 * t ≤ E) : Plx fun v => h1 c (U v) (Zs v) t := (plx_hg hc hU hZ t ht).1

lemma plx_gm (t : ℕ) (ht : 5 * t ≤ E) : Plx fun v => gm c (U v) (Zs v) t := (plx_hg hc hU hZ t ht).2

lemma plx_aa {t : ℕ} (ht : 5 * t ≤ E) : Plx fun v => aa c (U v) (Zs v) t :=
  (plx_h1 hc hU hZ t ht).comp hc.act

lemma plx_x1 {t : ℕ} (ht : 5 * t < E) : Plx fun v => x1 c (U v) (Zs v) t :=
  ((plx_gm hc hU hZ t ht.le).mul (plx_aa hc hU hZ ht.le)).mul (plx_sc hc hZ ht)

omit hc in
lemma plx_h2 {t : ℕ} (ht : 5 * t + 1 < E) : Plx fun v => h2 c (U v) (Zs v) t :=
  (hU _).sub ((plx_const _).mul (hZ _ ht))

lemma plx_gV {r : ℕ} (hr : 5 * r + 2 < E) : Plx fun v => gV c (U v) (Zs v) r :=
  ((hZ _ hr).comp hc.dl).mul ((plx_h2 hU hZ (by omega)).comp hc.act)

lemma plx_vv {t : ℕ} (ht : 5 * t ≤ E) : Plx fun v => vv c (U v) (Zs v) t := by
  unfold vv
  refine (hU 1).sub ((plx_const _).mul (AdamMlp.Plx.sum _ fun s _ => ?_))
  obtain ⟨L, hL⟩ := AdamMlp.adS_pl hc.adam.regA (s + 1)
  refine AdamMlp.Plx.comp_vec hL fun r => plx_gV hc hU hZ ?_
  have := r.isLt
  have := s.isLt
  omega

lemma plx_dd {t : ℕ} (ht : 5 * t + 2 < E) : Plx fun v => dd c (U v) (Zs v) t :=
  (((hZ _ ht).comp hc.dl).mul (plx_vv hc hU hZ (by omega))).mul ((plx_h2 hU hZ (by omega)).comp hc.dact)

lemma plx_phiRow (k : ℕ) (hk : k ≤ E + 2) : Plx fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 5 = 1
  · simp only [if_pos h1]
    exact plx_x1 hc hU hZ (by omega)
  simp only [if_neg h1]
  by_cases h3 : 2 ≤ k ∧ (k - 2) % 5 = 3
  · simp only [if_pos h3]
    exact plx_dd hc hU hZ (by omega)
  simp only [if_neg h3]
  exact plx_const 1

lemma plx_psiRow (k : ℕ) (hk : k ≤ E + 2) : Plx fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 5 = 0
  · simp only [if_pos h0]
    have h := plx_aa hc hU hZ (t := (k - 2) / 5) (by omega)
    exact LocPL.congr (fun _ v => by ring) (h.mul h)
  simp only [if_neg h0]
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 5 = 2
  · simp only [if_pos h2]
    exact (plx_vv hc hU hZ (by omega)).mul ((plx_h2 hU hZ (by omega)).comp hc.act)
  simp only [if_neg h2]
  by_cases h4 : 2 ≤ k ∧ (k - 2) % 5 = 4
  · simp only [if_pos h4]
    exact ((plx_gm hc hU hZ _ (by omega)).mul (plx_dx hU hZ (by omega))).mul (plx_aa hc hU hZ (by omega))
  simp only [if_neg h4]
  exact plx_const 0

end Plx

/-! ### The ideal events are pseudo-Lipschitz -/

section Ideal

variable (hc : Reg c) {Fs Gs : OuterFns} (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs) {m : ℕ}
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
  have := Nat.div_mul_le_self e 5
  have := Nat.mod_add_div e 5
  by_cases h0 : e % 5 = 0
  · simp only [if_pos h0]; exact hM _
  simp only [if_neg h0]
  by_cases h1 : e % 5 = 1
  · simp only [if_pos h1]
    obtain ⟨L, hL⟩ := hF (e / 5)
    exact AdamMlp.Plx.comp_vec hL fun r => plx_dd hc hU hZ (by have := r.isLt; omega)
  simp only [if_neg h1]
  by_cases h2 : e % 5 = 2
  · simp only [if_pos h2]; exact hM _
  simp only [if_neg h2]
  by_cases h3 : e % 5 = 3
  · simp only [if_pos h3]
    obtain ⟨L, hL⟩ := hG (e / 5)
    exact AdamMlp.Plx.comp_vec hL fun r => plx_x1 hc hU hZ (by have := r.isLt; omega)
  simp only [if_neg h3]
  exact hM _

lemma plx_ideal_phiRow (k : ℕ) : Plx fun v => phiRow c k (U v) (idealZ c Fs Gs (U v) (M v)) :=
  plx_phiRow hc hU (E := k) (fun e _ => plx_idealZ hc hF hG hU hM e) k (by omega)

lemma plx_ideal_psiRow (k : ℕ) : Plx fun v => psiRow c k (U v) (idealZ c Fs Gs (U v) (M v)) :=
  plx_psiRow hc hU (E := k) (fun e _ => plx_idealZ hc hF hG hU hM e) k (by omega)

end Ideal

variable (hc : Reg c) {Fs Gs : OuterFns} (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs)
include hc hF hG

/-- **The ideal program's inputs are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPhi : JointPL (idealPhi c Fs Gs) := fun a =>
  (plx_ideal_phiRow hc hF hG (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b) a).pl

/-- **The ideal program's moments are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPsi : JointPL (idealPsi c Fs Gs) := fun a =>
  (plx_ideal_psiRow hc hF hG (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b) a).pl

end TensorEngine.Programs.NormAdamExec
