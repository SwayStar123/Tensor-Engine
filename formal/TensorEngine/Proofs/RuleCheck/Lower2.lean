/- The remaining lower-bound hypotheses of per-op theorems, derived: a concatenation's output scale (the backward rule
   divides by it, `BwdHyp.concatTraining`'s `hcatq`) from its parts' lower bounds and claims.CONCAT_FORWARD's exact
   size-weighted mean, when one part's term dominates the others (a computable check); the flat update's rank and cap
   (`updateGains_flat_sound`'s `hrq`, `hRq`) from the sizes themselves: r = min(fan_in, fan_out) and the cap R are
   counts, exact powers of N. -/
import TensorEngine.Proofs.RuleCheck.Bridge3Rule
import TensorEngine.Proofs.RuleCheck.Concat
import TensorEngine.Proofs.RuleCheck.LowerBasic
import TensorEngine.Proofs.RuleCheck.PerOp4

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- Every term at most `t` on every axis: so is their max. -/
theorem get_maxList_le {ts : List Exp} {m t : Exp} (h : maxList ts = some m)
    (hle : ∀ t' ∈ ts, ∀ x, get t' x ≤ get t x) : ∀ x, get m x ≤ get t x := by
  cases ts with
  | nil => simp [maxList] at h
  | cons e es =>
    simp only [maxList, Option.some.injEq] at h
    subst h
    have key : ∀ (es : List Exp) (acc : Exp), (∀ x, get acc x ≤ get t x) → (∀ t' ∈ es, ∀ x, get t' x ≤ get t x) →
        ∀ x, get (es.foldl Exp.max acc) x ≤ get t x := by
      intro es
      induction es with
      | nil => intro acc hacc _; simpa using hacc
      | cons f fs ih =>
        intro acc hacc hfs
        simp only [List.foldl_cons]
        refine ih _ (fun x => ?_) (fun t' ht' => hfs t' (List.mem_cons_of_mem _ ht'))
        rw [get_max]
        exact max_le (hacc x) (hfs f List.mem_cons_self x)
    exact key es e (hle e List.mem_cons_self) (fun t' ht' => hle t' (List.mem_cons_of_mem _ ht'))

/-- A max whose terms one member dominates has that member's real exponent. -/
theorem val_maxList_of_dom (hr : ∀ a, 0 ≤ r a) {ts : List Exp} {m t : Exp} (h : maxList ts = some m) (ht : t ∈ ts)
    (hdom : ts.all (fun t' => t'.le t) = true) : val A r m = val A r t := by
  have hle : ∀ t' ∈ ts, ∀ x, get t' x ≤ get t x := fun t' ht' => by
    rw [List.all_eq_true] at hdom
    exact (le_true_iff t' t).mp (hdom t' ht')
  exact le_antisymm (val_mono A r hr (get_maxList_le h hle)) (val_mono A r hr (le_maxList h t ht))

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

/-- `concat_lower` in the form `BwdHyp.concatTraining` reads it: the concatenation's terms `cts` of the inputs `xs`
    and their max `cat`. -/
theorem concat_total_lower (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (xs : List Exp) (tot : Exp)
    (htot : dominantInputSize op = pure tot) (cts : List Exp) (hconcat : concat op (xs.map some) = pure cts) (cat : Exp)
    (hcat : maxList cts = some cat) (x size : Exp)
    (hmem : (x, size) ∈ ((xs.map some).zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size))
    (hdom : cts.all (fun t' => t'.le (concatTerm x size tot)) = true)
    (qc qx n : ℝ → ℝ) (hx : Lower A r qx x) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r size) (c : ℝ) (hc : 0 < c)
    (hid : ∀ N : ℝ, 1 ≤ N → c * (n N * qx N) ≤ qc N * N ^ val A r tot) : Lower A r qc cat :=
  concat_lower hr op (xs.map some) tot htot {} cts {} (by rw [hconcat]; rfl) x size hmem hdom qc qx n hx hn c hc hid
    cat hcat

/-- `BwdHyp.concatTraining` with its lower bound on the concatenation's scale derived (`concat_total_lower`) from a
    dominating part's lower bound and claims.CONCAT_FORWARD. -/
theorem bwdHyp_concatTraining_of_parts (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {a : Assumptions} {xs : List Exp}
    {p : Option ParamScales} {f : Option Exp} {qg qc : ℝ → ℝ} {qs : List (ℝ → ℝ)} {cat tot : Exp} {cts : List Exp}
    (hk : op.kind = "concat") (htr : a.gradientScale = "training") (hconcat : concat op (xs.map some) = pure cts)
    (hcat : maxList cts = some cat) (htot : dominantInputSize op = pure tot) (x size : Exp)
    (hmem : (x, size) ∈ ((xs.map some).zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size))
    (hdom : cts.all (fun t' => t'.le (concatTerm x size tot)) = true)
    (qpart n : ℝ → ℝ) (hx : Lower A r qpart x) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r size) (c : ℝ) (hc : 0 < c)
    (hid : ∀ N : ℝ, 1 ≤ N → c * (n N * qpart N) ≤ qc N * N ^ val A r tot) (h0 : Nonneg qg)
    (hlen : xs.length ≤ op.inputSizes.length) (hq : qs.length = xs.length) (qx : List (ℝ → ℝ)) (K : ℝ)
    (hslots : List.Forall₂ (fun x (p : (ℝ → ℝ) × (ℝ → ℝ)) => Upper A r p.2 x ∧ Nonneg p.2 ∧
      ∀ N : ℝ, 1 ≤ N → p.1 N ≤ K * (qg N + qg N * p.2 N / qc N)) xs (qs.zip qx)) :
    BwdHyp A r op xs p f a qg qs :=
  BwdHyp.concatTraining hk htr hconcat hcat
    (concat_total_lower hr op xs tot htot cts hconcat cat hcat x size hmem hdom qc qpart n hx hn c hc hid)
    h0 hlen hq qx K hslots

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
