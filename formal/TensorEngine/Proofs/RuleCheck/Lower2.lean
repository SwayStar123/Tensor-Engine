/- Lower bounds for a concatenation's size-weighted mean and the flat update's rank and cap. -/
import TensorEngine.Proofs.RuleCheck.Concat
import TensorEngine.Proofs.RuleCheck.LowerBasic
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Proofs.RuleCheck.RuleRun

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### concatenation -/

/-- **A concatenation's output scale is attained** by a part whose term dominates (claims.CONCAT_FORWARD: the output
    mean square is the size-weighted mean of the parts', at least one part's n_j ms_j over the total N^total;
    `hid`), given that part's lower bound. -/
theorem concat_lower (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (parts : List (Option Exp)) (tot : Exp)
    (htot : dominantInputSize op = pure tot) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (concat op parts).run s = .ok (ts, s')) (x size : Exp)
    (hmem : (x, size) ∈ (parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size))
    (hdom : ts.all (fun t' => t'.le (concatTerm x size tot)) = true)
    (qc qx n : ℝ → ℝ) (hx : Lower A r qx x) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r size) (c : ℝ) (hc : 0 < c)
    (hid : ∀ N : ℝ, 1 ≤ N → c * (n N * qx N) ≤ qc N * N ^ val A r tot) :
    ∀ m, maxList ts = some m → Lower A r qc m := by
  rw [concat_run op parts tot htot s] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h)
  intro m hm
  have hmemt : concatTerm x size tot ∈ (((parts.zip op.inputSizes).filterMap fun (part, size) =>
      part.map fun x => (x, size)).map fun p => concatTerm p.1 p.2 tot) := List.mem_map.mpr ⟨(x, size), hmem, rfl⟩
  refine lower_of_val_eq ?_ (val_maxList_of_dom hr hm hmemt hdom)
  obtain ⟨cx, hcx, hCx⟩ := hx
  refine ⟨c * cx, mul_pos hc hcx, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have htp : 0 < N ^ val A r tot := Real.rpow_pos_of_pos hN0 _
  have hv : 2 * val A r (concatTerm x size tot) = 2 * val A r x + val A r size - val A r tot := by
    simp [concatTerm]; ring
  rw [hv, Real.rpow_sub hN0, Real.rpow_add hN0, ← hn N hN]
  rw [show c * cx * (N ^ (2 * val A r x) * n N / N ^ val A r tot)
      = (c * (n N * (cx * N ^ (2 * val A r x)))) / N ^ val A r tot by ring, div_le_iff₀ htp]
  have hnn : 0 ≤ n N := by rw [hn N hN]; exact Real.rpow_nonneg hN0.le _
  exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hCx N hN) hnn) hc.le).trans (hid N hN)

/-! ### the flat update's rank -/

/-- The rank r = min(n_in, n_out) of two counts n = N^fi, N^fo is at least N^min(fi, fo) (componentwise min): its
    square has the scale min(fi, fo) from below, and it is positive. -/
theorem rank_min_lower (hr : ∀ a, 0 ≤ r a) {fi fo : Exp} {nin nout rq : ℝ → ℝ}
    (hin : ∀ N : ℝ, 1 ≤ N → nin N = N ^ val A r fi) (hout : ∀ N : ℝ, 1 ≤ N → nout N = N ^ val A r fo)
    (hrq : ∀ N : ℝ, 1 ≤ N → rq N = min (nin N) (nout N)) :
    Lower A r (fun N => rq N ^ 2) (fi.min fo) ∧ ∀ N : ℝ, 1 ≤ N → 0 < rq N := by
  have hvi : val A r (fi.min fo) ≤ val A r fi := val_mono A r hr fun x => by rw [get_min]; exact min_le_left _ _
  have hvo : val A r (fi.min fo) ≤ val A r fo := val_mono A r hr fun x => by rw [get_min]; exact min_le_right _ _
  have hge : ∀ N : ℝ, 1 ≤ N → N ^ val A r (fi.min fo) ≤ rq N := fun N hN => by
    rw [hrq N hN, hin N hN, hout N hN]
    exact le_min (Real.rpow_le_rpow_of_exponent_le hN hvi) (Real.rpow_le_rpow_of_exponent_le hN hvo)
  refine ⟨⟨1, one_pos, fun N hN => ?_⟩, fun N hN => lt_of_lt_of_le (Real.rpow_pos_of_pos (by linarith) _) (hge N hN)⟩
  have hN0 : 0 < N := by linarith
  have h1 := hge N hN
  have h0 : 0 ≤ N ^ val A r (fi.min fo) := Real.rpow_nonneg hN0.le _
  rw [one_mul, mul_comm, Real.rpow_mul hN0.le]
  rw [show (N ^ val A r (fi.min fo)) ^ (2 : ℝ) = (N ^ val A r (fi.min fo)) ^ 2 by norm_cast]
  exact pow_le_pow_left₀ h0 h1 2

/-- **The flat update's gains from the sizes**: `updateGains_flat_sound` with its rank hypotheses derived, the rank
    r = min(n_in, n_out) and the cap R (when the update's rank is capped) being counts. -/
theorem updateGains_flat_sound_sizes (hr : ∀ a, 0 ≤ r a) (fi fo pos : Exp) (rk : Option Exp) (gs : List Exp)
    (s s' : Effects) (h : (updateGains fi fo "flat" pos (rk.map .cap)).run s = .ok (gs, s')) (Gq n nout rq Rq : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) (hout : ∀ N : ℝ, 1 ≤ N → nout N = N ^ val A r fo)
    (hrq : ∀ N : ℝ, 1 ≤ N → rq N = min (n N) (nout N))
    (hR : ∀ N : ℝ, 1 ≤ N → Rq N = match rk with
      | some R => N ^ val A r R
      | none => 1) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → Gq N ≤ K * (n N ^ 2 / rq N + (if rk.isSome then n N ^ 2 / Rq N else 0))) :
    UpperSum A r Gq gs := by
  obtain ⟨hlow, hpos⟩ := rank_min_lower hr hn hout hrq
  refine updateGains_flat_sound hr fi fo pos rk gs s s' h Gq n rq Rq hn hlow (fun R hR' => ?_) hpos
    (fun N hN => ?_) K hid
  · subst hR'
    have := lower_count (A := A) (r := r) (n := Rq) (e := R) (fun N hN => by simpa using hR N hN)
    exact this
  · rw [hR N hN]
    cases rk with
    | none => exact one_pos
    | some R => exact Real.rpow_pos_of_pos (by linarith) _

end TensorEngine.Rules
