/- Causality of the Adam-trained attention program (`Rows.lean`): every row function of step t reads only the G-vars
   and events of the majors before it, a slot's input and event read only indices below the slot, so every input of
   the executed program is a function of the G-vars before it.

   Reading bounds (majors): H below 1; Q/K/V_t below 7 + 10t; P_t, A_t below 8 + 10t; Y_t below 10 + 10t; f_t, gy_t
   below 11 + 10t; v_t below 4 + 10t; gA_t below 13 + 10t; dS_t, gV_t, gQ_t, gK_t below 14 + 10t. -/
import TensorEngine.Proofs.AttentionAdam.Rows

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Ops

variable {S d : ℕ}

/-- Closes a bound between slot majors. -/
macro "major_tac" : tactic => `(tactic| (simp only [Slot.major, Fin.val_castSucc]; omega))

/-- Two rows agree below b. -/
def Agree (b : ℕ) (u u' : ℕ → ℝ) : Prop := ∀ i < b, u i = u' i

lemma Agree.mono {b b' : ℕ} {u u' : ℕ → ℝ} (h : Agree b u u') (hb : b' ≤ b) : Agree b' u u' :=
  fun i hi => h i (lt_of_lt_of_le hi hb)

lemma Agree.below {m m' : ℕ} {u u' : ℕ → ℝ} (h : Agree (base S d m) u u') (hm : m' ≤ m) :
    Agree (base S d m') u u' :=
  h.mono (base_mono hm)

/-- A slot of an earlier major is read identically. -/
lemma Agree.slot {m : ℕ} {u u' : ℕ → ℝ} (h : Agree (base S d m) u u') (s : Slot S d) (hs : s.major < m) :
    u (idx s) = u' (idx s) :=
  h _ (idx_lt_base_of hs)

variable (c : Cfg S d)

/-! ### Row functions -/

section Row

variable {u u' z z' : ℕ → ℝ}

lemma hR_congr (hu : Agree (base S d 1) u u') (p : Fin S) : hR c u p = hR c u' p := by
  unfold hR
  exact Finset.sum_congr rfl fun a _ => by rw [hu.slot _ (by major_tac)]

lemma xR_congr (t : ℕ) (hu : Agree (base S d (7 + 10 * t)) u u') (hz : Agree (base S d (7 + 10 * t)) z z')
    (μ : Fin 3) (p : Fin S) : xR c u z μ t p = xR c u' z' μ t p := by
  unfold xR
  rw [hu.slot _ (by major_tac), hz.slot _ (by major_tac)]

lemma pR_congr (t : ℕ) (hz : Agree (base S d (8 + 10 * t)) z z') (p q : Fin S) :
    pR (d := d) z t p q = pR (d := d) z' t p q := by
  unfold pR scR
  congr 1
  funext k
  rw [hz.slot _ (by major_tac)]

lemma aR_congr (t : ℕ) (hu : Agree (base S d (8 + 10 * t)) u u') (hz : Agree (base S d (8 + 10 * t)) z z')
    (p : Fin S) : aR c u z t p = aR c u' z' t p := by
  unfold aR
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [pR_congr t hz, xR_congr c t (hu.below (by omega)) (hz.below (by omega))]

lemma yR_congr (t : ℕ) (hu : Agree (base S d (10 + 10 * t)) u u') (hz : Agree (base S d (10 + 10 * t)) z z')
    (p : Fin S) : yR c u z t p = yR c u' z' t p := by
  unfold yR
  rw [hu.slot _ (by major_tac), hz.slot _ (by major_tac)]

lemma fR_congr (t : ℕ) (hz : Agree (base S d (11 + 10 * t)) z z') (p : Fin S) :
    fR (d := d) z t p = fR (d := d) z' t p := by
  unfold fR
  rw [hz.slot _ (by major_tac)]

lemma gvR_congr (r : ℕ) (hu : Agree (base S d (11 + 10 * r)) u u') (hz : Agree (base S d (11 + 10 * r)) z z') :
    gvR c u z r = gvR c u' z' r := by
  unfold gvR
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [fR_congr r hz, yR_congr c r (hu.below (by omega)) (hz.below (by omega))]

lemma vR_congr (t : ℕ) (hu : Agree (base S d (4 + 10 * t)) u u') (hz : Agree (base S d (4 + 10 * t)) z z') :
    vR c u z t = vR c u' z' t := by
  unfold vR
  rw [hu.slot _ (by major_tac)]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  congr 1
  funext r
  have := r.isLt
  have := s.isLt
  exact gvR_congr c r (hu.below (by omega)) (hz.below (by omega))

lemma gyR_congr (t : ℕ) (hu : Agree (base S d (11 + 10 * t)) u u') (hz : Agree (base S d (11 + 10 * t)) z z')
    (p : Fin S) : gyR c u z t p = gyR c u' z' t p := by
  unfold gyR
  rw [fR_congr t hz, vR_congr c t (hu.below (by omega)) (hz.below (by omega))]

lemma gAR_congr (t : ℕ) (hu : Agree (base S d (13 + 10 * t)) u u') (hz : Agree (base S d (13 + 10 * t)) z z')
    (p : Fin S) : gAR c u z t p = gAR c u' z' t p := by
  unfold gAR
  rw [fR_congr t (hz.below (by omega)), hu.slot _ (by major_tac), hz.slot _ (by major_tac)]

lemma dSR_congr (t : ℕ) (hz : Agree (base S d (14 + 10 * t)) z z') (p q : Fin S) :
    dSR (d := d) z t p q = dSR (d := d) z' t p q := by
  unfold dSR scR
  congr 1
  · funext k
    rw [hz.slot _ (by major_tac)]
  · funext k
    rw [hz.slot _ (by major_tac)]

section Signals

variable (t : ℕ) (hu : Agree (base S d (14 + 10 * t)) u u') (hz : Agree (base S d (14 + 10 * t)) z z')
include hu hz

lemma gVR_congr (q : Fin S) : gVR c u z t q = gVR c u' z' t q := by
  unfold gVR
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [pR_congr t (hz.below (by omega)), gAR_congr c t (hu.below (by omega)) (hz.below (by omega))]

lemma gQR_congr (p : Fin S) : gQR c u z t p = gQR c u' z' t p := by
  unfold gQR
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [dSR_congr t hz, xR_congr c t (hu.below (by omega)) (hz.below (by omega))]

lemma gKR_congr (q : Fin S) : gKR c u z t q = gKR c u' z' t q := by
  unfold gKR
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [dSR_congr t hz, xR_congr c t (hu.below (by omega)) (hz.below (by omega))]

lemma lft_congr (μ : Fin 4) (p : Fin S) : lft c u z μ t p = lft c u' z' μ t p := by
  unfold lft
  rw [gQR_congr c t hu hz, gKR_congr c t hu hz, gVR_congr c t hu hz,
    gyR_congr c t (hu.below (by omega)) (hz.below (by omega))]

end Signals

/-- The right factor of matrix μ at step r reads below the major of its forward event. -/
lemma rgt_congr (μ : Fin 4) (r : ℕ) (p : Fin S) (hu : Agree (base S d (Slot.zf μ r p : Slot S d).major) u u')
    (hz : Agree (base S d (Slot.zf μ r p : Slot S d).major) z z') : rgt c u z μ r p = rgt c u' z' μ r p := by
  have h1 : 1 ≤ (Slot.zf μ r p : Slot S d).major := by major_tac
  have h3 : (μ : ℕ) = 3 → 8 + 10 * r ≤ (Slot.zf μ r p : Slot S d).major := fun h => by
    simp only [Slot.major, h]
    omega
  unfold rgt
  fin_cases μ
  · exact hR_congr c (hu.below h1) p
  · exact hR_congr c (hu.below h1) p
  · exact hR_congr c (hu.below h1) p
  · exact aR_congr c r (hu.below (h3 rfl)) (hz.below (h3 rfl)) p

lemma phiSlot_congr (s : Slot S d) (hu : Agree (base S d s.major) u u') (hz : Agree (base S d s.major) z z') :
    phiSlot c s u z = phiSlot c s u' z' := by
  cases s with
  | fw μ p => exact hR_congr c (hu.below (by major_tac)) p
  | fo t p => exact aR_congr c t hu hz p
  | bo t => exact vR_congr c t (hu.below (by major_tac)) (hz.below (by major_tac))
  | _ => rfl

lemma psiSlot_congr (s : Slot S d) (hu : Agree (base S d s.major) u u') (hz : Agree (base S d s.major) z z') :
    psiSlot c s u z = psiSlot c s u' z' := by
  cases s with
  | sc t p q =>
      simp only [Slot.major] at hu hz
      exact congrArg₂ (· * ·) (xR_congr c t hu hz 0 p) (xR_congr c t hu hz 1 q)
  | fm t p =>
      simp only [Slot.major] at hu hz
      exact congrArg₂ (· * ·) (vR_congr c t (hu.below (by omega)) (hz.below (by omega)))
        (yR_congr c t hu hz p)
  | dp t p q =>
      simp only [Slot.major] at hu hz
      exact congrArg₂ (· * ·) (gAR_congr c t hu hz p)
        (xR_congr c t (hu.below (by omega)) (hz.below (by omega)) 2 q)
  | _ => rfl

/-- The input of instruction k reads the G-vars and events below k. -/
lemma phiRow_congr (k : ℕ) (hu : Agree k u u') (hz : Agree k z z') : phiRow c k u z = phiRow c k u' z' := by
  unfold phiRow
  rcases h : dec (S := S) (d := d) k with _ | s
  · rfl
  · have hb : base S d s.major ≤ k := (idx_of_dec h) ▸ base_le_idx s
    exact phiSlot_congr c s (hu.mono hb) (hz.mono hb)

end Row

/-! ### Events -/

section Events

variable {n : ℕ}

/-- All rows agree below b. -/
def AgreeAll (b : ℕ) (A A' : Fin n → ℕ → ℝ) : Prop := ∀ l, Agree b (A l) (A' l)

variable {A A' Z Z' : Fin n → ℕ → ℝ}

lemma qM_congr (μ : Fin 4) (s : ℕ) (hA : AgreeAll (base S d (14 + 10 * s)) A A')
    (hZ : AgreeAll (base S d (14 + 10 * s)) Z Z') (i j : Fin n) : qM c μ A Z i j s = qM c μ A' Z' i j s := by
  unfold qM
  congr 1
  funext r
  have := r.isLt
  refine Finset.sum_congr rfl fun p _ => ?_
  have hm : (Slot.zf μ r p : Slot S d).major ≤ 14 + 10 * s := by simp [Slot.major]; omega
  rw [lft_congr c r ((hA i).below (by omega)) ((hZ i).below (by omega)),
    rgt_congr c μ r p ((hA j).below hm) ((hZ j).below hm)]

lemma evSlot_congr (s : Slot S d) (hA : AgreeAll (base S d s.major) A A') (hZ : AgreeAll (base S d s.major) Z Z') :
    evSlot c A Z s = evSlot c A' Z' s := by
  have hq : ∀ μ t, 4 + 10 * t ≤ s.major → ∀ (r : Fin t) (i j : Fin n),
      qM c μ A Z i j r = qM c μ A' Z' i j r := fun μ t ht r i j => by
    have := r.isLt
    exact qM_congr c μ r (fun l => (hA l).below (by omega)) (fun l => (hZ l).below (by omega)) i j
  cases s with
  | zf μ t p =>
      funext i
      simp only [evSlot]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [rgt_congr c μ t p (hA j) (hZ j)]
      simp only [hq μ t (by major_tac)]
  | za t =>
      funext i
      simp only [evSlot]
      congr 1
      refine Finset.sum_congr rfl fun l _ => ?_
      simp only [Slot.major] at hA hZ
      rw [vR_congr c t ((hA l).below (by omega)) ((hZ l).below (by omega))]
      simp only [hq 3 t (by major_tac)]
  | _ =>
      funext i
      simp only [evSlot]
      exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun l _ => psiSlot_congr c _ (hA l) (hZ l))

lemma execZ_unfold (A : Fin n → ℕ → ℝ) (e : ℕ) :
    execZ c A e = evExec c A (fun i e' => if e' < e then execZ c A e' i else 0) e := by
  rw [execZ]
  simp only [dite_eq_ite]

lemma evExec_congr (e : ℕ) (hA : AgreeAll e A A') (hZ : AgreeAll e Z Z') : evExec c A Z e = evExec c A' Z' e := by
  unfold evExec
  rcases h : dec (S := S) (d := d) e with _ | s
  · rfl
  · have hb : base S d s.major ≤ e := (idx_of_dec h) ▸ base_le_idx s
    exact evSlot_congr c s (fun l => (hA l).mono hb) (fun l => (hZ l).mono hb)

/-- Event e of the executed program reads the columns below e only. -/
lemma execZ_congr : ∀ e, AgreeAll e A A' → execZ c A e = execZ c A' e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro hA
  rw [execZ_unfold, execZ_unfold]
  refine evExec_congr c e hA fun l e' he => ?_
  simp only [he, ↓reduceIte, ih e' he fun l b hb => hA l b (by omega)]

/-- The executed events in terms of the full event array. -/
lemma execZ_eq (A : Fin n → ℕ → ℝ) (e : ℕ) : execZ c A e = evExec c A (fun i e' => execZ c A e' i) e := by
  rw [execZ_unfold]
  exact evExec_congr c e (fun _ _ _ => rfl) fun l e' he => by simp only [he, ↓reduceIte]

end Events

end TensorEngine.Programs.AttentionAdam.Prog
