/- Pseudo-Lipschitz calculus for the batch row functions, and the ideal program is a valid NETSOR⊤+ program
   (`jointPL_idealPhi`) when the limit outer functions Fs t b, Gs t b are Lipschitz.

   Generic form: the row u and the events z are functions U v, Zs v of a vector v ∈ ℝ^m with pseudo-Lipschitz
   coordinates (`GenX.Plx`); then every row function at step t is pseudo-Lipschitz in v as soon as the events it
   reads are (`plx_hh`, `plx_h1`, `plx_x1`, `plx_h2`, `plx_vv`, `plx_dd`, ...). Instances: v = (moments, row) for the
   program nonlinearities; v = ξ (the limit Gaussian row) for the limit row maps. -/
import TensorEngine.Proofs.AdamBatch.Congr
import TensorEngine.Proofs.Programs.Adam.IdealPL

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits

variable {d : ℕ}

/-- Regularity of the configuration: act, act', ℓ'_b (b < B) Lipschitz, act and act' bounded, 0 < β₂ < 1, ε > 0. -/
structure Reg (c : Cfg d) : Prop where
  act : Lip c.act
  dact : Lip c.dact
  dl : ∀ b < c.B, Lip (c.dl b)
  actB : ∃ B, ∀ x, |c.act x| ≤ B
  dactB : ∃ B, ∀ x, |c.dact x| ≤ B
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε

/-- The limit outer functions are Lipschitz (pseudo-Lipschitz of degree 0, sup norm), for the slots of the batch. -/
def OuterPL {B : ℕ} (Fs : OuterFns B) : Prop := ∀ t b, b < B → ∃ L, PseudoLipschitz (Fs t b) L 0

variable {c : Cfg d}

/-- Regularity of the act-generic limit: act, ℓ'_b (b < B) Lipschitz, 0 < β₂ < 1, ε > 0 (act' is a piecewise
    expression, `AdamBatch.PwHyp`). -/
structure RegA (c : Cfg d) : Prop where
  act : Lip c.act
  dl : ∀ b < c.B, Lip (c.dl b)
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε

lemma Reg.regA (hc : Reg c) : RegA c := ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos⟩

lemma RegA.ad (hc : RegA c) : AdamMlp.RegA c.ad :=
  ⟨hc.act, ⟨0, le_rfl, fun x y => by simp [Cfg.ad]⟩, hc.β₂pos, hc.β₂lt, hc.εpos⟩

lemma adS_pl (hc : RegA c) (t : ℕ) : ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => adS c g) L 0 :=
  AdamMlp.adS_pl hc.ad t

/-- The per-sample loss regularity and the three entry-form histories. -/
structure EntryRegA (c : Cfg d) [AdamMlp.Plan c.ad] : Prop where
  ad : AdamMlp.EntryRegA c.ad
  dl : ∀ b < c.B, Lip (c.dl b)

theorem EntryRegA.act [AdamMlp.Plan c.ad] (hc : EntryRegA c) : Lip c.act := hc.ad.act

theorem RegA.entry (hc : RegA c) : EntryRegA c := ⟨hc.ad.entry, hc.dl⟩

instance : Coe (RegA c) (EntryRegA c) := ⟨RegA.entry⟩

section Plx

variable {m : ℕ}

lemma Plx.div_const {f : (Fin m → ℝ) → ℝ} (hf : Plx f) (a : ℝ) : Plx fun v => f v / a := by
  have h := hf.mul (plx_const (m := m) (1 / a))
  have e : (fun v => f v / a) = fun v => f v * (1 / a) := funext fun v => div_eq_mul_one_div (f v) a
  rw [e]
  exact h

variable (hc : Reg c) {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) {E : ℕ}
  (hZ : ∀ e < E, Plx fun v => Zs v e)
include hc hU hZ

lemma plx_d1 {s b : ℕ} (h : eB c.B s b < E) : Plx fun v => d1 c (U v) (Zs v) s b := by
  unfold d1
  exact (hU _).sub ((plx_const _).mul (hZ _ h))

lemma plx_hh : ∀ t, 3 * (t * c.B) ≤ E → ∀ j, Plx fun v => hh c (U v) (Zs v) t j := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro ht j
  cases t with
  | zero =>
    simp only [hh_zero]
    exact hU j
  | succ t =>
      simp only [hh_succ]
      obtain ⟨L, hL⟩ := adS_pl hc.regA (t + 1)
      refine (ih t (Nat.lt_succ_self t) (by have := slot_mono (B := c.B) (s := t) (t := t + 1) (by omega); omega) j).sub
        ((plx_const _).mul (AdamMlp.Plx.comp_vec hL fun r => ?_))
      have hr := r.isLt
      have hm := slot_succ_le (B := c.B) (s := r) (t := t + 1) hr
      refine Plx.div_const (AdamMlp.Plx.sum _ fun b hb => ?_) _
      have hbB := mem_range.1 hb
      have hlt := slot_lt (B := c.B) (r := r) (t := t + 1) (b := b) hr hbB
      refine ((plx_d1 hc hU hZ (by unfold eB; omega)).mul ?_).mul (plx_const _)
      refine Plx.comp ?_ hc.dact
      exact AdamMlp.Plx.sum _ fun j' _ => (plx_const _).mul (ih r hr (by omega) j')

lemma plx_h1 {t : ℕ} (b : ℕ) (ht : 3 * (t * c.B) ≤ E) : Plx fun v => h1 c (U v) (Zs v) t b := by
  unfold h1 h1of
  exact AdamMlp.Plx.sum _ fun j _ => (plx_const _).mul (plx_hh hc hU hZ t ht j)

lemma plx_x1 {t : ℕ} (b : ℕ) (ht : 3 * (t * c.B) ≤ E) : Plx fun v => x1 c (U v) (Zs v) t b :=
  (plx_h1 hc hU hZ b ht).comp hc.act

lemma plx_h2 {t b : ℕ} (h : eF c.B t b < E) : Plx fun v => h2 c (U v) (Zs v) t b := by
  unfold h2
  exact (hU _).sub ((plx_const _).mul (hZ _ h))

lemma plx_gV {r : ℕ} (hr : 3 * ((r + 1) * c.B) ≤ E) : Plx fun v => gV c (U v) (Zs v) r := by
  unfold gV
  refine Plx.div_const (AdamMlp.Plx.sum _ fun b hb => ?_) _
  have hbB := mem_range.1 hb
  have hlt := slot_lt (B := c.B) (r := r) (t := r + 1) (b := b) (by omega) hbB
  exact ((hZ _ (by unfold eO; omega)).comp (hc.dl b hbB)).mul
    ((plx_h2 hc hU hZ (t := r) (b := b) (by unfold eF; omega)).comp hc.act)

lemma plx_vv {t : ℕ} (ht : 3 * (t * c.B) ≤ E) : Plx fun v => vv c (U v) (Zs v) t := by
  unfold vv
  refine (hU d).sub ((plx_const _).mul (AdamMlp.Plx.sum _ fun s _ => ?_))
  obtain ⟨L, hL⟩ := adS_pl hc.regA (s + 1)
  refine AdamMlp.Plx.comp_vec hL fun r => plx_gV hc hU hZ ?_
  have := r.isLt
  have := s.isLt
  have hm := slot_succ_le (B := c.B) (s := r) (t := t) (by omega)
  omega

lemma plx_dd {t b : ℕ} (hb : b < c.B) (h : eO c.B t b < E) : Plx fun v => dd c (U v) (Zs v) t b := by
  unfold dd
  have : 3 * (t * c.B) ≤ E := by unfold eO at h; omega
  exact (((hZ _ h).comp (hc.dl b hb)).mul (plx_vv hc hU hZ this)).mul
    ((plx_h2 hc hU hZ (t := t) (b := b) (by unfold eF eO at *; omega)).comp hc.dact)

lemma plx_phiRow (k : ℕ) (hk : k ≤ E + (d + 1)) : Plx fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  have hdec := slot_decomp c.B ((k - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((k - (d + 1)) / 3)
  have hbB := bOf_lt c.Bpos ((k - (d + 1)) / 3)
  by_cases h0 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0
  · simp only [ite_eq_left h0]
    exact plx_x1 hc hU hZ _ (by omega)
  simp only [ite_eq_right h0]
  by_cases h2 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2
  · simp only [ite_eq_left h2]
    exact plx_dd hc hU hZ hbB (by unfold eO; omega)
  simp only [ite_eq_right h2]
  exact plx_const 1

lemma plx_psiRow (k : ℕ) (hk : k ≤ E + (d + 1)) : Plx fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  have hdec := slot_decomp c.B ((k - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((k - (d + 1)) / 3)
  by_cases h1 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 1
  · simp only [ite_eq_left h1]
    exact (plx_vv hc hU hZ (by omega)).mul ((plx_h2 hc hU hZ (by unfold eF; omega)).comp hc.act)
  simp only [ite_eq_right h1]
  exact plx_const 0

end Plx

/-! ### The ideal events are pseudo-Lipschitz -/

section Ideal

variable (hc : Reg c) {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs) {m : ℕ}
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
  have hdec := slot_decomp c.B (e / 3)
  have hle := tOf_mul_le c.B (e / 3)
  have hbB := bOf_lt c.Bpos (e / 3)
  by_cases h0 : e % 3 = 0
  · simp only [ite_eq_left h0]
    obtain ⟨L, hL⟩ := hF (tOf c.B (e / 3)) (bOf c.B (e / 3)) hbB
    refine AdamMlp.Plx.comp_vec hL fun r => ?_
    have hrt := r.isLt
    have hr1 := tOf_lt (B := c.B) (p := r) hrt
    have hr2 := bOf_lt c.Bpos (r : ℕ)
    have hr3 := slot_decomp c.B (r : ℕ)
    unfold histD
    refine plx_dd hc hU hZ (by unfold tOf bOf at *; omega) ?_
    unfold eO tOf bOf at *
    omega
  simp only [ite_eq_right h0]
  by_cases h1 : e % 3 = 1
  · simp only [ite_eq_left h1]
    exact hM _
  simp only [ite_eq_right h1]
  obtain ⟨L, hL⟩ := hG (tOf c.B (e / 3)) (bOf c.B (e / 3)) hbB
  refine AdamMlp.Plx.comp_vec hL fun r => ?_
  have hrt := r.isLt
  have hr1 := tOf_lt (B := c.B) (p := r) hrt
  have hr3 := slot_decomp c.B (r : ℕ)
  unfold histX
  refine plx_x1 hc hU hZ _ ?_
  have := slot_succ_le (B := c.B) (s := tOf c.B r) (t := tOf c.B (e / 3)) hr1
  unfold tOf at *
  omega

lemma plx_ideal_phiRow (k : ℕ) : Plx fun v => phiRow c k (U v) (idealZ c Fs Gs (U v) (M v)) :=
  plx_phiRow hc hU (E := k) (fun e _ => plx_idealZ hc hF hG hU hM e) k (by omega)

lemma plx_ideal_psiRow (k : ℕ) : Plx fun v => psiRow c k (U v) (idealZ c Fs Gs (U v) (M v)) :=
  plx_psiRow hc hU (E := k) (fun e _ => plx_idealZ hc hF hG hU hM e) k (by omega)

end Ideal

variable (hc : Reg c) {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

/-- **The ideal program's inputs are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPhi : JointPL (idealPhi c Fs Gs) := fun a =>
  (plx_ideal_phiRow hc hF hG (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b) a).pl

end TensorEngine.Programs.AdamBatch
