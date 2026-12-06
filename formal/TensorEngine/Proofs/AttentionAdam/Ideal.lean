/- The ideal attention Adam program (Tensor Programs IVb): the executed program with every outer average replaced
   by a deterministic function of the row and every moment event read from the program's moments.

   The outer events (`Outer`): the forward uses of W_Q, W_K, W_V, W_O on position p (`fwd μ p`) and the transposed
   use of W_O (`bwd`), at every step t. The outer row of event (o, t) at row i is its history `oHist` ∈ ℝ^(t·S) (flattened (r, p') by
   `finProdFinEquiv`): the left signals lft_μ,r,p' of row i (forward), the attention outputs A_r,p' of row j
   (transposed). A family of limit outer functions `Of o t : ℝ^(t·S) → ℝ` (`OuterFns`) defines the ideal events
   (`idealZ`), the NETSOR⊤+ inputs `idealPhi` and moments `idealPsi`. -/
import TensorEngine.Proofs.Programs.General.X.Events
import TensorEngine.Proofs.AttentionAdam.Congr
import Mathlib.Logic.Equiv.Fin.Basic

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX

variable (S) in
/-- The outer events of a step: forward uses of the four matrices at a position, transposed use of W_O. -/
inductive Outer : Type
  | fwd (μ : Fin 4) (p : Fin S)
  | bwd

variable {S d : ℕ}

/-- The slot of outer event (o, t). -/
def oSlot : Outer S → ℕ → Slot S d
  | .fwd μ p, t => .zf μ t p
  | .bwd, t => .za t

/-- The step-t history coordinates (r, p') of a flat index. -/
abbrev unflat {t : ℕ} (k : Fin (t * S)) : Fin t × Fin S := finProdFinEquiv.symm k

variable (c : Cfg S d) [AdamMlp.Plan c.adam]

/-- The outer row of event (o, t): lft_μ (forward) or A (transposed) at the steps r < t. -/
def oHist (o : Outer S) (t : ℕ) (u z : ℕ → ℝ) : Fin (t * S) → ℝ := fun k =>
  match o with
  | .fwd μ _ => lft c u z μ (unflat k).1 (unflat k).2
  | .bwd => rgt c u z 3 (unflat k).1 (unflat k).2

variable (S) in
/-- Limit outer functions, one per outer event, of its flattened history. -/
abbrev OuterFns : Type := Outer S → (t : ℕ) → (Fin (t * S) → ℝ) → ℝ

variable (Of : OuterFns S)

/-- A slot's ideal event: the outer function of the row's history, or the program's moment. -/
def evIdealSlot (u m z : ℕ → ℝ) : Slot S d → ℝ
  | .zf μ t p => Of (.fwd μ p) t (oHist c (.fwd μ p) t u z)
  | .za t => Of .bwd t (oHist c .bwd t u z)
  | .sc t p q => m (idx (.sc t p q : Slot S d))
  | .fm t p => m (idx (.fm t p : Slot S d))
  | .dp t p q => m (idx (.dp t p q : Slot S d))
  | _ => 0

def evIdeal (u m z : ℕ → ℝ) (e : ℕ) : ℝ := match dec (S := S) (d := d) e with
  | some s => evIdealSlot c Of u m z s
  | none => 0

/-- The ideal events of a row with moments m. -/
def idealZ (u m : ℕ → ℝ) (e : ℕ) : ℝ :=
  GenX.events (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Of p.1 p.2) (u, m) e

def psiRow (k : ℕ) (u z : ℕ → ℝ) : ℝ := match dec (S := S) (d := d) k with
  | some s => psiSlot c s u z
  | none => 0

/-- The ideal program's inputs (NETSOR⊤+: moments m, row u). -/
def idealPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  phiRow c k (eg u) (idealZ c Of (eg u) (eg m))

/-- The ideal program's moments. -/
def idealPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  psiRow c k (eg u) (idealZ c Of (eg u) (eg m))

/-! ### Causality -/

variable {c}

lemma oHist_congr (o : Outer S) (t : ℕ) {u u' z z' : ℕ → ℝ} (hu : Agree (base S d (4 + 10 * t)) u u')
    (hz : Agree (base S d (4 + 10 * t)) z z') : oHist c o t u z = oHist c o t u' z' := by
  funext k
  have hr := (unflat k).1.isLt
  cases o with
  | fwd μ _ => exact lft_congr c _ (hu.below (by omega)) (hz.below (by omega)) μ _
  | bwd => exact aR_congr c _ (hu.below (by omega)) (hz.below (by omega)) _

lemma psiRow_congr (k : ℕ) {u u' z z' : ℕ → ℝ} (hu : Agree k u u') (hz : Agree k z z') :
    psiRow c k u z = psiRow c k u' z' := by
  unfold psiRow
  rcases h : dec (S := S) (d := d) k with _ | s
  · rfl
  · have hb : base S d s.major ≤ k := (idx_of_dec h) ▸ base_le_idx s
    exact psiSlot_congr c s (hu.mono hb) (hz.mono hb)

lemma psiRow_idx (s : Slot S d) (u z : ℕ → ℝ) : psiRow c (idx s) u z = psiSlot c s u z := by
  simp only [psiRow, dec_idx]

lemma evIdealSlot_congr (s : Slot S d) {u u' m m' z z' : ℕ → ℝ} (hu : Agree (base S d s.major) u u')
    (hm : m (idx s) = m' (idx s)) (hz : Agree (base S d s.major) z z') :
    evIdealSlot c Of u m z s = evIdealSlot c Of u' m' z' s := by
  cases s with
  | zf μ t p =>
      simp only [evIdealSlot]
      rw [oHist_congr _ t (hu.below (by major_tac)) (hz.below (by major_tac))]
  | za t =>
      simp only [evIdealSlot]
      rw [oHist_congr _ t (hu.below (by major_tac)) (hz.below (by major_tac))]
  | sc t p q => exact hm
  | fm t p => exact hm
  | dp t p q => exact hm
  | _ => rfl

lemma evIdeal_congr (e : ℕ) {u u' m m' z z' : ℕ → ℝ} (hu : Agree e u u') (hm : Agree (e + 1) m m')
    (hz : Agree e z z') : evIdeal c Of u m z e = evIdeal c Of u' m' z' e := by
  unfold evIdeal
  rcases h : dec (S := S) (d := d) e with _ | s
  · rfl
  · have he := idx_of_dec h
    have hb : base S d s.major ≤ e := he ▸ base_le_idx s
    exact evIdealSlot_congr Of s (hu.mono hb) (hm _ (by omega)) (hz.mono hb)

/-- Event e of an ideal row reads the row below e and the moments up to e only. -/
lemma idealZ_congr {u u' m m' : ℕ → ℝ} : ∀ e, Agree e u u' → Agree (e + 1) m m' →
    idealZ c Of u m e = idealZ c Of u' m' e := by
  intro j hu hm
  exact GenX.events_congr (ev := (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Of p.1 p.2)) (p := (u, m)) (q := (u', m'))
    (R := fun j => (∀ b < j, u b = u' b) ∧ (∀ b, b < j + 1 → m b = m' b))
    (fun h ⟨hu, hm⟩ => ⟨fun b hb => hu b (by omega), fun b hb => hm b (by omega)⟩)
    (fun j z z' ⟨hu, hm⟩ hZ => evIdeal_congr Of j hu hm hZ) j ⟨hu, hm⟩

lemma idealZ_eq (u m : ℕ → ℝ) (e : ℕ) : idealZ c Of u m e = evIdeal c Of u m (idealZ c Of u m) e := by
  exact GenX.events_eq (ev := (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Of p.1 p.2)) (p := (u, m)) e
    (fun z z' hZ => evIdeal_congr Of e (fun _ _ => rfl) (fun _ _ => rfl) hZ)

end TensorEngine.Programs.AttentionAdam.Prog
