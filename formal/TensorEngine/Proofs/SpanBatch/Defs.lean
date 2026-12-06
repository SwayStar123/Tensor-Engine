/- Batch row maps with a moment-dependent span core and decoupled decay. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.SpanBatch.Cfg
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.UpdateMap

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch (Cfg col_lt col_lt' col_lt'' col_lt''')

/-- A step core in flattened column order. -/
abbrev Core (B : ℕ) :=
  (m : ℕ → ℝ) → (w : ℕ) → Fin ((w + 1) * B) → Fin ((w + 1) * B) → ℝ

/-- The product of decay factors from step `s` up to (excluding) step `t`. -/
def decay (c : ℕ → ℝ) (s t : ℕ) : ℝ := ∏ w ∈ Ico s t, c w

@[simp] lemma decay_one (s t : ℕ) : decay (fun _ => 1) s t = 1 := by simp [decay]

section Row

variable (C : Cfg) (c : ℕ → ℝ) (K : Core C.B)

variable (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ)

/-- h1 of pseudo-column p = t B + b from the G-vars (by index, `u`) and the moments (`m`):
    U_0 x_b − (η/B) Σ_(w < t) Σ_(a < B) ⟨x_a, x_b⟩ δx1_(wB + a) act'(h1_(wB + a)). -/
def h1 (u m : ℕ → ℝ) : ℕ → ℝ
  | p => (∑ k : Fin C.d, C.x (p % C.B) k * u k)
      - η / C.B * ∑ w : Fin (p / C.B), ∑ a : Fin C.B, C.ker a (p % C.B) *
        ((decay c 0 w * u (C.lay.bIdx (w * C.B + a)) - lam * ∑ w' : Fin w, decay c (w' + 1) w * ∑ r : Fin ((w' + 1) * C.B),
            (∑ s : Fin ((w' + 1) * C.B), K m w' s r * m (C.lay.qIdx s (w * C.B + a)))
              * act (h1 u m r))
          * dact (h1 u m (w * C.B + a)))
termination_by p => p
decreasing_by
  all_goals first
    | exact col_lt w.2 w'.2 r.2
    | exact col_lt' w.2 a.2

/-- h2 of pseudo-column p (with v_s and δh2_s inlined). -/
def h2 (u m : ℕ → ℝ) : ℕ → ℝ
  | p => decay c 0 (p / C.B) * u (C.lay.fIdx p) - lam * ∑ w : Fin (p / C.B), decay c (w + 1) (p / C.B) * ∑ s : Fin ((w + 1) * C.B),
      (∑ r : Fin ((w + 1) * C.B), K m w s r * m (C.lay.pIdx r p))
        * (dl ((s : ℕ) % C.B) (m (C.lay.outIdx s))
          * (u C.d - η / C.B * ∑ q : Fin ((s / C.B) * C.B), dl ((q : ℕ) % C.B) (m (C.lay.outIdx q)) * act (h2 u m q))
          * dact (h2 u m s))
termination_by p => p
decreasing_by
  all_goals first
    | exact col_lt'' (col_lt''' w.2 s.2) q.2
    | exact col_lt''' w.2 s.2

/-- The readout weights at step p / B: v = v_0 − (η/B) Σ_(s < (p/B) B) ℓ'_(s mod B)(f_s) act(h2_s). -/
abbrev readout (u m : ℕ → ℝ) (p : ℕ) : ℝ :=
  u C.d - η / C.B * ∑ q : Fin ((p / C.B) * C.B),
    dl ((q : ℕ) % C.B) (m (C.lay.outIdx q)) * act (h2 C c K act dact dl η lam u m q)

/-- δh2_p = ℓ'_(p mod B)(f_p) v act'(h2_p). -/
abbrev delta (u m : ℕ → ℝ) (p : ℕ) : ℝ :=
  dl (p % C.B) (m (C.lay.outIdx p)) * readout C c K act dact dl η lam u m p
    * dact (h2 C c K act dact dl η lam u m p)

-- Keep the same instruction dispatch in the generic program and its Muon specialization.
syntax "spanInput% " term:max term:max term:max : term

macro_rules
  | `(spanInput% $cfg $forward $back) =>
    `(fun k m u =>
      if ($cfg).lay.e ≤ k ∧ ($cfg).lay.posOf k = ($cfg).lay.S then
        $forward (eg u) (eg m) (($cfg).lay.stepOf k)
      else if ($cfg).lay.e ≤ k ∧ ($cfg).lay.posOf k = 2 * ($cfg).lay.S + 2 ∧ ($cfg).lay.stepOf k < ($cfg).lay.S then
        $back (eg u) (eg m) (($cfg).lay.stepOf k)
      else 1)

/-- The input at the next instruction. -/
abbrev phi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  spanInput% C (fun u m p => act (h1 C c K act dact η lam u m p)) (delta C c K act dact dl η lam)

/-- Moments: ⟨x_r, x_p⟩ (r ≤ p, r < S), f_p = ⟨v, act(h2_p)⟩, ⟨δ_r, δ_p⟩, and the mixed moments. -/
abbrev psi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if C.lay.e ≤ k ∧ C.lay.posOf k < C.lay.S ∧ C.lay.posOf k ≤ C.lay.stepOf k then
    act (h1 C c K act dact η lam (eg u) (eg m) (C.lay.posOf k))
      * act (h1 C c K act dact η lam (eg u) (eg m) (C.lay.stepOf k))
  else if C.lay.e ≤ k ∧ C.lay.posOf k = C.lay.S + 1 then
    readout C c K act dact dl η lam (eg u) (eg m) (C.lay.stepOf k)
      * act (h2 C c K act dact dl η lam (eg u) (eg m) (C.lay.stepOf k))
  else if C.lay.e ≤ k ∧ C.lay.S + 2 ≤ C.lay.posOf k ∧ C.lay.posOf k < 2 * C.lay.S + 2
      ∧ C.lay.posOf k - (C.lay.S + 2) ≤ C.lay.stepOf k then
    delta C c K act dact dl η lam (eg u) (eg m) (C.lay.posOf k - (C.lay.S + 2))
      * delta C c K act dact dl η lam (eg u) (eg m) (C.lay.stepOf k)
  else if C.lay.e ≤ k ∧ 2 * C.lay.S + 3 ≤ C.lay.posOf k ∧ C.lay.posOf k < 3 * C.lay.S + 3
      ∧ C.lay.posOf k - (2 * C.lay.S + 3) ≤ C.lay.stepOf k then
    delta C c K act dact dl η lam (eg u) (eg m) (C.lay.posOf k - (2 * C.lay.S + 3))
      * act (h1 C c K act dact η lam (eg u) (eg m) (C.lay.stepOf k))
  else if C.lay.e ≤ k ∧ 3 * C.lay.S + 3 ≤ C.lay.posOf k ∧ C.lay.posOf k < 4 * C.lay.S + 3
      ∧ C.lay.posOf k - (3 * C.lay.S + 3) ≤ C.lay.stepOf k then
    act (h1 C c K act dact η lam (eg u) (eg m) (C.lay.posOf k - (3 * C.lay.S + 3)))
      * delta C c K act dact dl η lam (eg u) (eg m) (C.lay.stepOf k)
  else 0

end Row

/-! ### The program's arrays -/

section Arrays

variable (C : Cfg) (c : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

/-- The program's input map. -/
abbrev input : InMap := xM (fun _ => 1) (phi C c K act dact dl η lam) (psi C c K act dact dl η lam)

/-- The G-vars of the program at width n. -/
abbrev rows : Fin n → Fin C.lay.tK → ℝ :=
  gvarsT C.lay.tMat C.lay.tTr (input C c K act dact dl η lam) n C.lay.tK Ws

/-- The empirical moments, by index. -/
abbrev moments : ℕ → ℝ := fun b => momF (psi C c K act dact dl η lam) (rows C c K act dact dl η lam Ws) b

/-- The row of the full array, by index. -/
abbrev row (j : Fin n) : ℕ → ℝ := eg (rows C c K act dact dl η lam Ws j)

end Arrays

/-- The limit of moment b of the program (the row-map integral of the NETSOR⊤+ master theorem). -/
def limitMoment (C : Cfg) (c : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) (b : ℕ) : ℝ :=
  ∫ ξ, psi C c K act dact dl η lam b
      (fun j : Fin b => pg (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (phi C c K act dact dl η lam)
        (psi C c K act dact dl η lam) C.lay.tK b) 4 j j)
      (zG C.lay.tMat C.lay.tTr (fun _ => 1) (phi C c K act dact dl η lam) b
        (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (phi C c K act dact dl η lam)
          (psi C c K act dact dl η lam) C.lay.tK b) ξ) ∂(stdPi b)

end TensorEngine.Programs.GenX.SpanBatch
