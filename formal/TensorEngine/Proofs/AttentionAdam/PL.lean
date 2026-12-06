/- Pseudo-Lipschitz calculus for the attention Adam row functions, and the ideal program is a valid NETSOR⊤+
   program (`jointPL_idealPhi`, `jointPL_idealPsi`) when the limit outer functions are Lipschitz.

   Generic form (as `AdamMlp.IdealPL`): the row u and the events z are functions U v, Zs v of a vector v with
   pseudo-Lipschitz coordinates (`GenX.Plx`); every row function of step t is then pseudo-Lipschitz in v as soon as
   the events it reads are (the same major bounds as `Congr.lean`). The causal softmax is 2-Lipschitz in the scores
   (`AttnNet.softmaxRow_lip`) and its backward is a polynomial in the softmax and the moments. -/
import TensorEngine.Proofs.Programs.Adam.History
import TensorEngine.Proofs.AttentionAdam.Ideal
import TensorEngine.Proofs.AttentionLimit.SoftmaxPlx

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Limits Ops

variable {S d : ℕ}

/-- Regularity of the problem: every loss derivative ℓ_p' is Lipschitz, 0 < β₂ < 1, ε > 0. -/
structure Reg (c : Cfg S d) : Prop where
  dl : ∀ p, Lip (c.dl p)
  β₂pos : 0 < c.adam.β₂
  β₂lt : c.adam.β₂ < 1
  εpos : 0 < c.adam.ε

/-- The limit outer functions are Lipschitz (pseudo-Lipschitz of degree 0, sup norm). -/
def OuterPL (Of : OuterFns S) : Prop := ∀ o t, ∃ L, PseudoLipschitz (Of o t) L 0

variable {c : Cfg S d}

/-- The entry histories and loss derivatives used by the attention row law. -/
structure EntryReg (c : Cfg S d) [plan : AdamMlp.Plan c.adam] : Prop where
  dl : ∀ p, Lip (c.dl p)
  matrix : BddLip plan.matrix.2.U
  readout : BddLip plan.readout.2.U

theorem Reg.entry (h : Reg c) : EntryReg c := by
  have hb := AdamMlp.adS_bddLip (c := c.adam) h.β₂pos h.β₂lt h.εpos
  exact ⟨h.dl, hb, hb⟩

instance : Coe (Reg c) (EntryReg c) := ⟨Reg.entry⟩

lemma adS_pl (hc : Reg c) (t : ℕ) : ∃ L, PseudoLipschitz (fun g : Fin t → ℝ => AdamMlp.adS c.adam g) L 0 :=
  AdamMlp.adS_plip hc.β₂pos hc.β₂lt hc.εpos t

variable [AdamMlp.Plan c.adam]

section Plx

variable {m : ℕ} (hc : EntryReg c) {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) {E : ℕ}
  (hZ : ∀ e < E, Plx fun v => Zs v e)
include hc hU hZ

omit hc hU in
/-- A slot of an earlier major is pseudo-Lipschitz. -/
lemma plx_ev {mj : ℕ} (hE : base S d mj ≤ E) (s : Slot S d) (hs : s.major < mj) : Plx fun v => Zs v (idx s) :=
  hZ _ (lt_of_lt_of_le (idx_lt_base_of hs) hE)

omit hc hU in
lemma plx_softmax {t : ℕ} (hE : base S d (8 + 10 * t) ≤ E) (p q : Fin S) :
    Plx fun v => pR (d := d) (Zs v) t p q :=
  AdamMlp.Plx.comp_vec (AttnNet.softmaxRow_pl p q) fun k => plx_ev hZ hE _ (by major_tac)

omit hc hZ in
lemma plx_hR (p : Fin S) : Plx fun v => hR c (U v) p :=
  AdamMlp.Plx.sum _ fun _ _ => (plx_const _).mul (hU _)

omit hc in
lemma plx_xR {t : ℕ} (hE : base S d (7 + 10 * t) ≤ E) (μ : Fin 3) (p : Fin S) : Plx fun v => xR c (U v) (Zs v) μ t p := by
  simp only [xR, AdamMlp.mCarry_eq]
  exact
  ((plx_const _).mul (hU _)).sub ((plx_const _).mul (plx_ev hZ hE _ (by major_tac)))

omit hc in
lemma plx_aR {t : ℕ} (hE : base S d (8 + 10 * t) ≤ E) (p : Fin S) : Plx fun v => aR c (U v) (Zs v) t p :=
  AdamMlp.Plx.sum _ fun q _ => (plx_softmax hZ hE p q).mul
    (plx_xR hU hZ ((base_mono (by omega)).trans hE) 2 q)

omit hc in
lemma plx_yR {t : ℕ} (hE : base S d (10 + 10 * t) ≤ E) (p : Fin S) : Plx fun v => yR c (U v) (Zs v) t p := by
  simp only [yR, AdamMlp.mCarry_eq]
  exact
  ((plx_const _).mul (hU _)).sub ((plx_const _).mul (plx_ev hZ hE _ (by major_tac)))

lemma plx_gvR {r : ℕ} (hE : base S d (11 + 10 * r) ≤ E) : Plx fun v => gvR c (U v) (Zs v) r :=
  AdamMlp.Plx.sum _ fun p _ => ((plx_ev hZ hE _ (by major_tac)).comp (hc.dl p)).mul
    (plx_yR hU hZ ((base_mono (by omega)).trans hE) p)

lemma plx_vR {t : ℕ} (hE : base S d (4 + 10 * t) ≤ E) : Plx fun v => vR c (U v) (Zs v) t := by
  simp only [vR, AdamMlp.vCarry_eq]
  refine ((plx_const _).mul (hU _)).sub ((plx_const _).mul (AdamMlp.Plx.sum _ fun s _ => ?_))
  obtain ⟨L, hL⟩ := AdamMlp.history_pl hc.readout s
  refine (plx_const _).mul (AdamMlp.Plx.comp_vec hL fun r => plx_gvR hc hU hZ ((base_mono ?_).trans hE))
  have := r.isLt
  have := s.isLt
  omega

lemma plx_gyR {t : ℕ} (hE : base S d (11 + 10 * t) ≤ E) (p : Fin S) : Plx fun v => gyR c (U v) (Zs v) t p :=
  ((plx_ev hZ hE _ (by major_tac)).comp (hc.dl p)).mul (plx_vR hc hU hZ ((base_mono (by omega)).trans hE))

lemma plx_gAR {t : ℕ} (hE : base S d (13 + 10 * t) ≤ E) (p : Fin S) : Plx fun v => gAR c (U v) (Zs v) t p := by
  simp only [gAR, AdamMlp.mCarry_eq]
  exact
  ((plx_ev hZ hE _ (by major_tac)).comp (hc.dl p)).mul (((plx_const _).mul (hU _)).sub ((plx_const _).mul (plx_ev hZ hE _ (by major_tac))))

omit hc hU in
lemma plx_dSR {t : ℕ} (hE : base S d (14 + 10 * t) ≤ E) (p q : Fin S) : Plx fun v => dSR (d := d) (Zs v) t p q :=
  AttnNet.plx_softmaxBack (sc := fun k v => scR (d := d) (Zs v) t p k)
    (dp := fun k v => Zs v (idx (.dp t p k : Slot S d)))
    (fun k => plx_ev (mj := 8 + 10 * t) hZ ((base_mono (by omega)).trans hE) (.sc t p k) (by major_tac))
    (fun k => plx_ev hZ hE _ (by major_tac)) p q

section Signals

variable {t : ℕ} (hE : base S d (14 + 10 * t) ≤ E)
include hE

lemma plx_gVR (q : Fin S) : Plx fun v => gVR c (U v) (Zs v) t q :=
  AdamMlp.Plx.sum _ fun p _ => (plx_softmax hZ ((base_mono (by omega)).trans hE) p q).mul
    (plx_gAR hc hU hZ ((base_mono (by omega)).trans hE) p)

omit hc in
lemma plx_gQR (p : Fin S) : Plx fun v => gQR c (U v) (Zs v) t p :=
  AdamMlp.Plx.sum _ fun k _ => (plx_dSR hZ hE p k).mul (plx_xR hU hZ ((base_mono (by omega)).trans hE) 1 k)

omit hc in
lemma plx_gKR (q : Fin S) : Plx fun v => gKR c (U v) (Zs v) t q :=
  AdamMlp.Plx.sum _ fun p _ => (plx_dSR hZ hE p q).mul (plx_xR hU hZ ((base_mono (by omega)).trans hE) 0 p)

lemma plx_lft (μ : Fin 4) (p : Fin S) : Plx fun v => lft c (U v) (Zs v) μ t p := by
  fin_cases μ
  · exact plx_gQR hU hZ hE p
  · exact plx_gKR hU hZ hE p
  · exact plx_gVR hc hU hZ hE p
  · exact plx_gyR hc hU hZ ((base_mono (by omega)).trans hE) p

omit hc in
lemma plx_rgt (μ : Fin 4) (p : Fin S) : Plx fun v => rgt c (U v) (Zs v) μ t p := by
  fin_cases μ
  · exact plx_hR hU p
  · exact plx_hR hU p
  · exact plx_hR hU p
  · exact plx_aR hU hZ ((base_mono (by omega)).trans hE) p

end Signals

lemma plx_oHist (o : Outer S) {t : ℕ} (hE : base S d (4 + 10 * t) ≤ E) (k : Fin (t * S)) :
    Plx fun v => oHist c o t (U v) (Zs v) k := by
  have hr := (unflat k).1.isLt
  have hE' : base S d (14 + 10 * (unflat k).1) ≤ E := (base_mono (by omega)).trans hE
  cases o with
  | fwd μ _ => exact plx_lft hc hU hZ hE' μ _
  | bwd => exact plx_rgt hU hZ hE' 3 _

lemma plx_phiSlot (s : Slot S d) (hE : base S d s.major ≤ E) : Plx fun v => phiSlot c s (U v) (Zs v) := by
  cases s with
  | fw μ p => exact plx_hR hU p
  | fo t p => exact plx_aR hU hZ hE p
  | bo t => exact plx_vR hc hU hZ ((base_mono (by major_tac)).trans hE)
  | _ => exact plx_const 1

lemma plx_psiSlot (s : Slot S d) (hE : base S d s.major ≤ E) : Plx fun v => psiSlot c s (U v) (Zs v) := by
  cases s with
  | sc t p q =>
      simp only [Slot.major] at hE
      exact (plx_xR hU hZ hE 0 p).mul (plx_xR hU hZ hE 1 q)
  | fm t p =>
      simp only [Slot.major] at hE
      exact (plx_vR hc hU hZ ((base_mono (by omega)).trans hE)).mul (plx_yR hU hZ hE p)
  | dp t p q =>
      simp only [Slot.major] at hE
      exact (plx_gAR hc hU hZ hE p).mul (plx_xR hU hZ ((base_mono (by omega)).trans hE) 2 q)
  | _ => exact plx_const 0

lemma plx_phiRow (k : ℕ) (hk : k ≤ E) : Plx fun v => phiRow c k (U v) (Zs v) := by
  unfold phiRow
  rcases h : dec (S := S) (d := d) k with _ | s
  · exact plx_const 1
  · exact plx_phiSlot hc hU hZ s (((idx_of_dec h) ▸ base_le_idx s).trans hk)

lemma plx_psiRow (k : ℕ) (hk : k ≤ E) : Plx fun v => psiRow c k (U v) (Zs v) := by
  unfold psiRow
  rcases h : dec (S := S) (d := d) k with _ | s
  · exact plx_const 0
  · exact plx_psiSlot hc hU hZ s (((idx_of_dec h) ▸ base_le_idx s).trans hk)

end Plx

/-! ### The ideal events are pseudo-Lipschitz -/

section Ideal

variable (hc : EntryReg c) {Of : OuterFns S} (hO : OuterPL Of) {m : ℕ}
  {U M : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) (hM : ∀ b, Plx fun v => M v b)
include hc hO hU hM

/-- Every ideal event of a row is pseudo-Lipschitz in v when the row and the moments are. -/
lemma plx_idealZ : ∀ e, Plx fun v => idealZ c Of (U v) (M v) e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  simp only [idealZ_eq Of _ _ e]
  unfold evIdeal
  rcases h : dec (S := S) (d := d) e with _ | s
  · exact plx_const 0
  · have hb : base S d s.major ≤ e := (idx_of_dec h) ▸ base_le_idx s
    have hZ : ∀ e' < e, Plx fun v => idealZ c Of (U v) (M v) e' := ih
    cases s with
    | zf μ t p =>
        obtain ⟨L, hL⟩ := hO (.fwd μ p) t
        exact AdamMlp.Plx.comp_vec hL fun k =>
          plx_oHist hc hU hZ (.fwd μ p) ((base_mono (by major_tac)).trans hb) k
    | za t =>
        obtain ⟨L, hL⟩ := hO .bwd t
        exact AdamMlp.Plx.comp_vec hL fun k =>
          plx_oHist hc hU hZ .bwd ((base_mono (by major_tac)).trans hb) k
    | sc t p q => exact hM _
    | fm t p => exact hM _
    | dp t p q => exact hM _
    | _ => exact plx_const 0

lemma plx_ideal_phiRow (k : ℕ) : Plx fun v => phiRow c k (U v) (idealZ c Of (U v) (M v)) :=
  plx_phiRow hc hU (E := k) (fun e _ => plx_idealZ hc hO hU hM e) k le_rfl

lemma plx_ideal_psiRow (k : ℕ) : Plx fun v => psiRow c k (U v) (idealZ c Of (U v) (M v)) :=
  plx_psiRow hc hU (E := k) (fun e _ => plx_idealZ hc hO hU hM e) k le_rfl

end Ideal

variable (hc : EntryReg c) {Of : OuterFns S} (hO : OuterPL Of)
include hc hO

/-- **The ideal program's inputs are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPhi : JointPL (idealPhi c Of) := fun a =>
  (plx_ideal_phiRow hc hO (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b) a).pl

/-- **The ideal program's moments are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPsi : JointPL (idealPsi c Of) := fun a =>
  (plx_ideal_psiRow hc hO (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b) a).pl

end TensorEngine.Programs.AttentionAdam.Prog
