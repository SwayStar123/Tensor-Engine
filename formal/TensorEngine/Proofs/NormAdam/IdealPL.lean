/- Pseudo-Lipschitz calculus for the NormAdam row functions, and the ideal program is a valid NETSOR⊤+ program
   (`jointPL_idealPhi`) when the limit outer functions are Lipschitz.

   As for `AdamMlp`: the row u and the events z are functions U v, Zs v of a vector v with pseudo-Lipschitz
   coordinates; every row function at step t is pseudo-Lipschitz in v as soon as the events it reads are. The norm
   enters through the program's scale of the RMS event (the network's `NormNet.sN ε`, Lipschitz for ε > 0). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormAdam.Congr
import TensorEngine.Proofs.Programs.Adam.IdealPL

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits

variable {c : Cfg}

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

lemma plx_phiRow (k : ℕ) (hk : k ≤ E + 3) : Plx fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  by_cases h1 : 3 ≤ k ∧ (k - 3) % 5 = 1
  · simp only [ite_eq_left h1]
    exact plx_x1 hc hU hZ (by omega)
  simp only [ite_eq_right h1]
  by_cases h3 : 3 ≤ k ∧ (k - 3) % 5 = 3
  · simp only [ite_eq_left h3]
    exact plx_dd hc hU hZ (by omega)
  simp only [ite_eq_right h3]
  exact plx_const 1

lemma plx_psiRow (k : ℕ) (hk : k ≤ E + 3) : Plx fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  by_cases h0 : 3 ≤ k ∧ (k - 3) % 5 = 0
  · simp only [ite_eq_left h0]
    have h := plx_aa hc hU hZ (t := (k - 3) / 5) (by omega)
    exact LocPL.congr (fun _ v => by ring) (h.mul h)
  simp only [ite_eq_right h0]
  by_cases h2 : 3 ≤ k ∧ (k - 3) % 5 = 2
  · simp only [ite_eq_left h2]
    exact (plx_vv hc hU hZ (by omega)).mul ((plx_h2 hU hZ (by omega)).comp hc.act)
  simp only [ite_eq_right h2]
  by_cases h4 : 3 ≤ k ∧ (k - 3) % 5 = 4
  · simp only [ite_eq_left h4]
    exact ((plx_gm hc hU hZ _ (by omega)).mul (plx_dx hU hZ (by omega))).mul (plx_aa hc hU hZ (by omega))
  simp only [ite_eq_right h4]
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
  · simp only [ite_eq_left h0]
    exact hM _
  simp only [ite_eq_right h0]
  by_cases h1 : e % 5 = 1
  · simp only [ite_eq_left h1]
    obtain ⟨L, hL⟩ := hF (e / 5)
    exact AdamMlp.Plx.comp_vec hL fun r => plx_dd hc hU hZ (by have := r.isLt; omega)
  simp only [ite_eq_right h1]
  by_cases h2 : e % 5 = 2
  · simp only [ite_eq_left h2]
    exact hM _
  simp only [ite_eq_right h2]
  by_cases h3 : e % 5 = 3
  · simp only [ite_eq_left h3]
    obtain ⟨L, hL⟩ := hG (e / 5)
    exact AdamMlp.Plx.comp_vec hL fun r => plx_x1 hc hU hZ (by have := r.isLt; omega)
  simp only [ite_eq_right h3]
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

end TensorEngine.Programs.NormAdamExec
