/- Convergence of `evaluate`'s stream loop (`Rules/Sweep.lean`: at most `MAX_STREAM_ITERATIONS` = 20 sweeps; solve
   reports the non-converged case as "residual stream change grows without bound over depth").

   * The exact condition (`evaluateStreams_converges_iff`): the loop reports convergence iff the iterates of the sweep
     (`iterFrom`: the streams after m sweeps) reach a fixed point within the fuel, i.e. some iterate m < fuel exists
     (no rule failed before) and the sweep from it gives it back. A fixed point once reached stays
     (`iterFrom_fixed_stable`), and the iterates only grow (`iterFrom_grows`).
   * Monotone + bounded in a finite set ⇒ the iterates stabilise, with an explicit bound
     (`iterFrom_reaches_fixed`): if every stream value (prop and prop_grown) of the iterates 1..B+2 lies in a finite
     set V of exponent vectors no two of which have the same coordinates (e.g. canonical vectors over given axes with
     bounded denominators in a box), then some iterate m ∈ [1, B+1] is a fixed point, where B = 2 K (|V| + 1) and K, the
     number of streams, is at most the number of stream ops (`keys_iter_one_length`). The potential is the number of
     members of V below each stream's two values, summed over the streams; every sweep that changes the streams
     raises it.
   * The number of sweeps is not bounded by the graph structure alone: SweepSlow.lean computes one graph structure
     (two embedding steps) needing 40 and 80 sweeps, converging to an O(1) stream change; with 20 sweeps the loop
     reports non-convergence there (`slowStream_sweeps_40_80`).

   Nothing here shows that the loop converges in general: convergence holds when a fixed point is reached within the
   fuel (decided by computation for each concrete graph), or under the finite-set hypothesis above; a stream whose
   change grows on every sweep never converges, and solve then reports non-convergence. -/
import TensorEngine.Proofs.RuleCheck.Sweep

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp

/-! ### the iterates -/

/-- The streams after m sweeps from `S` (`none`: a sweep failed). -/
def iterFrom (strict : Bool) (ops : List GOp) (env : List ChangeVal) : Streams → Nat → Option Streams
  | S, 0 => some S
  | S, m + 1 => (sweep strict ops env S).bind fun r => iterFrom strict ops env r.2 m

variable {strict : Bool} {ops : List GOp} {env : List ChangeVal}

theorem iterFrom_succ' : ∀ (m : Nat) (S : Streams), iterFrom strict ops env S (m + 1) =
    (iterFrom strict ops env S m).bind fun T => (sweep strict ops env T).map (·.2) := by
  intro m
  induction m with
  | zero =>
    intro S
    simp only [iterFrom, Option.bind_some]
    cases sweep strict ops env S <;> rfl
  | succ m ih =>
    intro S
    rw [iterFrom, iterFrom, Option.bind_assoc]
    congr 1
    funext r
    exact ih r.2

/-- **The exact condition for the loop to converge**: it reports convergence (within `F` sweeps, starting from `S`)
    iff the iterates reach a fixed point within the fuel: an iterate m < F exists and the sweep from it gives it back. -/
theorem evaluateStreams_converges_iff : ∀ (F : Nat) (S : Streams) (k0 : Nat),
    (∃ vals S' k, evaluateStreams strict ops env F S k0 = some (vals, S', true, k)) ↔
      ∃ m, m < F ∧ ∃ T vals, iterFrom strict ops env S m = some T ∧ sweep strict ops env T = some (vals, T) := by
  intro F
  induction F with
  | zero => intro S k0; simp [evaluateStreams, iterateStreams]
  | succ F ih =>
    intro S k0
    cases hsw : sweep strict ops env S with
    | none =>
      constructor
      · rintro ⟨vals, S', k, h⟩
        simp [evaluateStreams, iterateStreams, hsw] at h
      · rintro ⟨m, -, T, vals, hT, hfix⟩
        cases m with
        | zero => simp [iterFrom] at hT; subst hT; rw [hsw] at hfix; cases hfix
        | succ m => simp [iterFrom, hsw] at hT
    | some res =>
      obtain ⟨vals0, U⟩ := res
      by_cases hU : U = S
      · subst hU
        constructor
        · intro _; exact ⟨0, Nat.succ_pos _, U, vals0, rfl, hsw⟩
        · intro _; exact ⟨vals0, U, k0 + 1, by simp [evaluateStreams, iterateStreams, hsw]⟩
      · have hstep : ∀ m, iterFrom strict ops env S (m + 1) = iterFrom strict ops env U m := by
          intro m; simp [iterFrom, hsw]
        have hno0 : ¬ ∃ T vals, iterFrom strict ops env S 0 = some T ∧ sweep strict ops env T = some (vals, T) := by
          rintro ⟨T, vals, hT, hfix⟩
          simp [iterFrom] at hT
          subst hT
          rw [hsw] at hfix
          simp only [Option.some.injEq, Prod.mk.injEq] at hfix
          exact hU hfix.2
        by_cases hF : F = 0
        · subst hF
          constructor
          · rintro ⟨vals, S', k, h⟩
            simp [evaluateStreams, iterateStreams, hsw, hU] at h
          · rintro ⟨m, hm, rest⟩
            have : m = 0 := by omega
            subst this
            exact absurd rest hno0
        · have heq : evaluateStreams strict ops env (F + 1) S k0 = evaluateStreams strict ops env F U (k0 + 1) := by
            simp [evaluateStreams, iterateStreams, hsw, hU, hF]
          rw [heq, ih U (k0 + 1)]
          constructor
          · rintro ⟨m, hm, T, vals, hT, hfix⟩
            exact ⟨m + 1, by omega, T, vals, by rw [hstep]; exact hT, hfix⟩
          · rintro ⟨m, hm, rest⟩
            cases m with
            | zero => exact absurd rest hno0
            | succ m =>
              obtain ⟨T, vals, hT, hfix⟩ := rest
              exact ⟨m, by omega, T, vals, by rw [← hstep]; exact hT, hfix⟩

/-- **A larger cap gives the same converged result**: the loop's cap (solve's `MAX_STREAM_ITERATIONS`, a parameter
    here: `Rules.MAX_STREAM_ITERATIONS` = 20 is only the model's default) matters only for runs that have not
    converged; a run converged within F sweeps gives the same values, streams and count with any F' ≥ F. -/
theorem evaluateStreams_fuel_mono : ∀ (F F' : Nat) (S : Streams) (k0 : Nat) (vals : List ChangeVal) (S' : Streams)
    (k : Nat), evaluateStreams strict ops env F S k0 = some (vals, S', true, k) → F ≤ F' →
      evaluateStreams strict ops env F' S k0 = some (vals, S', true, k) := by
  intro F
  induction F with
  | zero => intro F' S k0 vals S' k h; simp [evaluateStreams, iterateStreams] at h
  | succ F ih =>
    intro F' S k0 vals S' k h hF
    obtain ⟨F'', rfl⟩ : ∃ F'', F' = F'' + 1 := ⟨F' - 1, by omega⟩
    cases hsw : sweep strict ops env S with
    | none => simp [evaluateStreams, iterateStreams, hsw] at h
    | some res =>
      obtain ⟨vals0, U⟩ := res
      by_cases hU : U = S
      · subst hU
        simp [evaluateStreams, iterateStreams, hsw] at h ⊢
        exact h
      · by_cases hF0 : F = 0
        · subst hF0; simp [evaluateStreams, iterateStreams, hsw, hU] at h
        · have h' : evaluateStreams strict ops env F U (k0 + 1) = some (vals, S', true, k) := by
            simpa [evaluateStreams, iterateStreams, hsw, hU, hF0] using h
          have hF'' : F'' ≠ 0 := by omega
          simpa [evaluateStreams, iterateStreams, hsw, hU, hF''] using ih F'' U (k0 + 1) vals S' k h' (by omega)

/-- The lax evaluation of `ops` from `nIn` inputs, as `rulecheck`'s `sweep_builtin` runs it for the differential test
    (which checks it equal to solve.evaluate's), converges to the values `vs` after `k` sweeps, at every cap ≥ k.
    The trained theorems state their bounds on it. -/
def EvaluatesTo (nIn : Nat) (ops : List GOp) (vs : List ChangeVal) : Prop :=
  ∃ (S : Streams) (k : Nat), ∀ cap, k ≤ cap →
    evaluateStreams false ops (inputVals nIn) cap [] 0 = some (vs, S, true, k)

/-- The converged values are determined: two convergences agree at the larger of their caps. -/
theorem EvaluatesTo.unique {nIn : Nat} {ops : List GOp} {vs vs' : List ChangeVal} (h : EvaluatesTo nIn ops vs)
    (h' : EvaluatesTo nIn ops vs') : vs = vs' := by
  obtain ⟨S, k, hk⟩ := h
  obtain ⟨S', k', hk'⟩ := h'
  have a := hk (max k k') (le_max_left _ _)
  have b := hk' (max k k') (le_max_right _ _)
  rw [a] at b
  exact (Prod.mk.inj (Option.some.inj b)).1

theorem evaluatesTo_of_run {nIn : Nat} {ops : List GOp} {vs : List ChangeVal} {S : Streams} {k : Nat}
    (h : evaluateStreams false ops (inputVals nIn) k [] 0 = some (vs, S, true, k)) : EvaluatesTo nIn ops vs :=
  ⟨S, k, fun cap hk => evaluateStreams_fuel_mono k cap [] 0 vs S k h hk⟩

/-- **`evaluate`'s propagation is sound, for any cap** (`evaluate_sound` with the loop's cap `F` a parameter):
    run from the graph's `nIn` inputs, when the loop converges within `F` sweeps and every rule's checks hold, the
    values bound the real quantities given each op's claims. -/
theorem evaluate_sound_cap {A : Finset String} {r : String → ℝ} (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (ops : List GOp) (nIn F : Nat) (vals : List ChangeVal) (S : Streams) (k : Nat)
    (h : evaluateStreams true ops (inputVals nIn) F [] 0 = some (vals, S, true, k))
    (hin : ∀ i, i < nIn → ChangeR A r (q i) (Exp.one, none, none, none, none))
    (hnode : ∀ j (hj : j < ops.length), NodeHyp A r ops[j] (ops[j].inputs.map q) (q (nIn + j))) :
    (∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i]) ∧ sweep true ops (inputVals nIn) S = some (vals, S) ∧
      k ≤ F := by
  obtain ⟨hfix, hk⟩ := evaluateStreams_fixed true ops (inputVals nIn) _ [] 0 vals S k h
  refine ⟨sweep_fixed_point_sound hr q ops (inputVals nIn) vals S hfix (fun i hi => ?_) (fun j hj => ?_), hfix,
    by omega⟩
  · simp only [inputVals, List.length_replicate] at hi
    simpa [inputVals] using hin i hi
  · simpa [inputVals] using hnode j hj

/-- A fixed point, once reached, stays. -/
theorem iterFrom_fixed_stable {S T : Streams} {m : Nat} {vals : List ChangeVal}
    (hT : iterFrom strict ops env S m = some T) (hfix : sweep strict ops env T = some (vals, T)) :
    ∀ n, iterFrom strict ops env S (m + n) = some T := by
  intro n
  induction n with
  | zero => exact hT
  | succ n ih => rw [← Nat.add_assoc, iterFrom_succ', ih]; simp [hfix]

/-- The iterates only grow. -/
theorem iterFrom_grows {S T T' : Streams} {m : Nat} (hT : iterFrom strict ops env S m = some T)
    (hT' : iterFrom strict ops env S (m + 1) = some T') : Grows T T' := by
  rw [iterFrom_succ', hT] at hT'
  simp only [Option.bind_some] at hT'
  cases hsw : sweep strict ops env T with
  | none => rw [hsw] at hT'; cases hT'
  | some r =>
    rw [hsw] at hT'
    simp only [Option.map_some, Option.some.injEq] at hT'
    subst hT'
    exact sweep_grows hsw

/-- An iterate after the next one: the sweep from it. -/
theorem iterFrom_sweep {S T T' : Streams} {m : Nat} (hT : iterFrom strict ops env S m = some T)
    (hT' : iterFrom strict ops env S (m + 1) = some T') : ∃ vals, sweep strict ops env T = some (vals, T') := by
  rw [iterFrom_succ', hT] at hT'
  simp only [Option.bind_some] at hT'
  cases hsw : sweep strict ops env T with
  | none => rw [hsw] at hT'; cases hT'
  | some r =>
    rw [hsw] at hT'
    simp only [Option.map_some, Option.some.injEq] at hT'
    exact ⟨r.1, by rw [← hT']⟩

/-! ### the streams' names -/

/-- The stream names, in order. -/
def keysOf (S : Streams) : List String := S.map (·.1)

theorem any_key_iff (S : Streams) (k : String) : S.any (·.1 == k) = true ↔ k ∈ keysOf S := by
  simp [keysOf, List.any_eq_true]

theorem keysOf_set (S : Streams) (k : String) (v : StreamVal) :
    keysOf (S.set k v) = if k ∈ keysOf S then keysOf S else keysOf S ++ [k] := by
  unfold Streams.set
  by_cases h : S.any (·.1 == k) = true
  · rw [if_pos h, if_pos ((any_key_iff S k).mp h)]
    simp only [keysOf, List.map_map]
    congr 1
    funext kv
    by_cases hk : kv.1 = k
    · simp [hk]
    · simp [hk]
  · rw [if_neg h, if_neg (fun hm => h ((any_key_iff S k).mpr hm))]
    simp [keysOf]

theorem mem_keysOf_set {S : Streams} {k k' : String} {v : StreamVal} :
    k' ∈ keysOf (S.set k v) ↔ k' ∈ keysOf S ∨ k' = k := by
  rw [keysOf_set]
  split
  · rename_i h
    constructor
    · exact Or.inl
    · rintro (h' | rfl)
      · exact h'
      · exact h
  · simp

theorem nodup_keysOf_set {S : Streams} {k : String} {v : StreamVal} (h : (keysOf S).Nodup) :
    (keysOf (S.set k v)).Nodup := by
  rw [keysOf_set]
  split
  · exact h
  · rename_i hk
    rw [List.nodup_append]
    exact ⟨h, List.nodup_singleton k, fun a ha b hb => by
      simp at hb; subst hb; exact fun hab => hk (hab ▸ ha)⟩

/-- What a run of ops does to the names of the streams: it keeps those it starts with, adds only the names of its
    stream ops (each of which ends up present), keeps them duplicate-free, and changes nothing if all are present. -/
theorem fold_keys (S : Streams) : ∀ (rest : List GOp) (e : List ChangeVal) (U : Streams) (vals : List ChangeVal)
    (V : Streams), rest.foldlM (sweepOp strict S) (e, U) = some (vals, V) →
      (∀ k ∈ keysOf U, k ∈ keysOf V) ∧
      (∀ k ∈ keysOf V, k ∈ keysOf U ∨ ∃ o ∈ rest, o.stream = some k) ∧
      (∀ o ∈ rest, ∀ s, o.stream = some s → s ∈ keysOf V) ∧
      ((keysOf U).Nodup → (keysOf V).Nodup) ∧
      ((∀ o ∈ rest, ∀ s, o.stream = some s → s ∈ keysOf U) → keysOf V = keysOf U) := by
  intro rest
  induction rest with
  | nil =>
    intro e U vals V h
    simp at h
    obtain ⟨-, rfl⟩ := h
    exact ⟨fun _ h => h, fun k h => Or.inl h, by simp, id, fun _ => rfl⟩
  | cons o rest ih =>
    intro e U vals V h
    rw [List.foldlM_cons] at h
    cases hst : sweepOp strict S (e, U) o with
    | none => simp [hst] at h
    | some st =>
      obtain ⟨e', U'⟩ := st
      simp only [hst, Option.bind_eq_bind, Option.bind_some] at h
      obtain ⟨h1, h2, h3, h4, h5⟩ := ih e' U' vals V h
      obtain ⟨vs, f, tS, tL, tP, tG, -, -, hcase⟩ := sweepOp_ok hst
      -- one op: U' is U, or U with its stream set
      have hone : (∀ k, k ∈ keysOf U' ↔ k ∈ keysOf U ∨ o.stream = some k) ∧ ((keysOf U).Nodup → (keysOf U').Nodup) ∧
          ((∀ s, o.stream = some s → s ∈ keysOf U) → keysOf U' = keysOf U) := by
        cases hs : o.stream with
        | none =>
          rw [hs] at hcase
          dsimp only at hcase
          obtain ⟨-, rfl⟩ := Prod.mk.inj hcase
          exact ⟨fun k => by simp, id, fun _ => rfl⟩
        | some s =>
          rw [hs] at hcase
          dsimp only at hcase
          obtain ⟨-, rfl⟩ := Prod.mk.inj hcase
          refine ⟨fun k => by rw [mem_keysOf_set]; simp [eq_comm], nodup_keysOf_set, fun hin => ?_⟩
          rw [keysOf_set, if_pos (hin s rfl)]
      obtain ⟨hmem, hnd, hsame⟩ := hone
      refine ⟨fun k hk => h1 k ((hmem k).mpr (Or.inl hk)), fun k hk => ?_, fun o' ho' s hs => ?_,
        fun hU => h4 (hnd hU), fun hall => ?_⟩
      · rcases h2 k hk with hk' | ⟨o', ho', hs'⟩
        · rcases (hmem k).mp hk' with hk'' | hs''
          · exact Or.inl hk''
          · exact Or.inr ⟨o, List.mem_cons_self, hs''⟩
        · exact Or.inr ⟨o', List.mem_cons_of_mem _ ho', hs'⟩
      · rcases List.mem_cons.mp ho' with rfl | ho''
        · exact h1 s ((hmem s).mpr (Or.inr hs))
        · exact h3 o' ho'' s hs
      · have hU' := hsame (fun s hs => hall o List.mem_cons_self s hs)
        rw [h5 (fun o' ho' s hs => by rw [hU']; exact hall o' (List.mem_cons_of_mem _ ho') s hs), hU']

theorem sweep_keys {S vals U} (h : sweep strict ops env S = some (vals, U)) :
    (∀ k ∈ keysOf S, k ∈ keysOf U) ∧ (∀ k ∈ keysOf U, k ∈ keysOf S ∨ ∃ o ∈ ops, o.stream = some k) ∧
    (∀ o ∈ ops, ∀ s, o.stream = some s → s ∈ keysOf U) ∧ ((keysOf S).Nodup → (keysOf U).Nodup) ∧
    ((∀ o ∈ ops, ∀ s, o.stream = some s → s ∈ keysOf S) → keysOf U = keysOf S) :=
  fold_keys S ops env S vals U h

/-! ### the potential -/

theorem find_eq_none_of_not_mem {S : Streams} {k : String} (h : k ∉ keysOf S) : S.find k = none := by
  unfold Streams.find
  have : S.find? (·.1 == k) = none := List.find?_eq_none.mpr fun kv hkv => by
    have : kv.1 ≠ k := fun he => h (by rw [← he]; exact List.mem_map_of_mem hkv)
    simpa using this
  rw [this]; rfl

theorem find_ne_none_of_mem {S : Streams} {k : String} (h : k ∈ keysOf S) : S.find k ≠ none := by
  unfold Streams.find
  obtain ⟨kv, hkv, rfl⟩ := List.mem_map.mp h
  intro hn
  have : S.find? (·.1 == kv.1) = none := by
    cases hf : S.find? (·.1 == kv.1) with
    | none => rfl
    | some _ => rw [hf] at hn; cases hn
  exact absurd (List.find?_eq_none.mp this kv hkv) (by simp)

/-- Two streams lists with the same duplicate-free names and the same values are equal. -/
theorem streams_ext : ∀ (S S' : Streams), keysOf S = keysOf S' → (keysOf S).Nodup →
    (∀ k, Streams.find S k = Streams.find S' k) → S = S' := by
  intro S
  induction S with
  | nil => intro S' hk _ _; cases S' with
    | nil => rfl
    | cons _ _ => simp [keysOf] at hk
  | cons kv S ih =>
    intro S' hk hnd hf
    cases S' with
    | nil => simp [keysOf] at hk
    | cons kv' S' =>
      obtain ⟨k, v⟩ := kv
      obtain ⟨k', v'⟩ := kv'
      simp only [keysOf, List.map_cons, List.cons.injEq] at hk
      obtain ⟨rfl, hk⟩ := hk
      have hv : v = v' := by
        have := hf k
        simp [Streams.find] at this
        exact this
      subst hv
      simp only [keysOf, List.map_cons, List.nodup_cons] at hnd
      have htail : ∀ k'', Streams.find S k'' = Streams.find S' k'' := by
        intro k''
        by_cases hkk : k = k''
        · subst hkk
          have hn' : k ∉ keysOf S' := by unfold keysOf; rw [← hk]; exact hnd.1
          rw [find_eq_none_of_not_mem hnd.1, find_eq_none_of_not_mem hn']
        · have := hf k''
          have hb : (k == k'') = false := by simpa using hkk
          simpa [Streams.find, List.find?_cons, hb] using this
      rw [ih S' hk hnd.2 htail]

/-- No two members of V have the same coordinates (true for canonical vectors). -/
def GetInj (V : Finset Exp) : Prop := ∀ v ∈ V, ∀ w ∈ V, (∀ a, get v a = get w a) → v = w

/-- A channel value's potential: 0 with no change; 1 + the number of members of V below its value. -/
def potO (V : Finset Exp) : Option Exp → Nat
  | some v => 1 + (V.filter (fun w => w.le v = true)).card
  | none => 0

/-- A stream's potential: its two propagated channels' (0 for a stream not present). -/
def pot (V : Finset Exp) : Option StreamVal → Nat
  | some a => potO V a.1 + potO V a.2
  | none => 0

def Phi (V : Finset Exp) (K : List String) (S : Streams) : Nat := (K.map fun k => pot V (S.find k)).sum

theorem potO_le_bound (V : Finset Exp) (a : Option Exp) : potO V a ≤ V.card + 1 := by
  match a with
  | some v => simp only [potO]; have := Finset.card_filter_le V (fun w => w.le v = true); omega
  | none => simp [potO]

theorem pot_le_bound (V : Finset Exp) (a : Option StreamVal) : pot V a ≤ 2 * (V.card + 1) := by
  match a with
  | some a => simp only [pot]; have := potO_le_bound V a.1; have := potO_le_bound V a.2; omega
  | none => simp [pot]

theorem Phi_le (V : Finset Exp) (K : List String) (S : Streams) : Phi V K S ≤ K.length * (2 * (V.card + 1)) := by
  unfold Phi
  have := List.sum_le_card_nsmul (K.map fun k => pot V (S.find k)) (2 * (V.card + 1))
    (fun x hx => by obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx; exact pot_le_bound V _)
  simpa using this

theorem le_trans_exp {u v w : Exp} (h1 : u.le v = true) (h2 : v.le w = true) : u.le w = true :=
  (le_true_iff u w).mpr fun x => le_trans ((le_true_iff u v).mp h1 x) ((le_true_iff v w).mp h2 x)

theorem potO_mono (V : Finset Exp) {a b : Option Exp} (h : OLe a b) : potO V a ≤ potO V b := by
  match a, b, h with
  | none, _, _ => simp [potO]
  | some _, none, h => exact h.elim
  | some v, some v', h =>
    simp only [potO]
    have : V.filter (fun w => w.le v = true) ⊆ V.filter (fun w => w.le v' = true) := by
      intro w hw
      simp only [Finset.mem_filter] at hw ⊢
      exact ⟨hw.1, le_trans_exp hw.2 ((le_true_iff v v').mpr h)⟩
    have := Finset.card_le_card this
    omega

theorem potO_strict (V : Finset Exp) (hV : GetInj V) {a b : Option Exp} (h : OLe a b) (hne : a ≠ b)
    (hav : ∀ v, a = some v → v ∈ V) (hbv : ∀ v, b = some v → v ∈ V) : potO V a < potO V b := by
  match a, b, h with
  | none, none, _ => exact absurd rfl hne
  | none, some _, _ => simp [potO]
  | some _, none, h => exact h.elim
  | some v, some v', h =>
    simp only [potO]
    have hvv' : v ≠ v' := fun he => hne (by rw [he])
    have hsub : V.filter (fun w => w.le v = true) ⊂ V.filter (fun w => w.le v' = true) := by
      refine Finset.ssubset_iff_subset_ne.mpr ⟨fun w hw => ?_, fun heq => ?_⟩
      · simp only [Finset.mem_filter] at hw ⊢
        exact ⟨hw.1, le_trans_exp hw.2 ((le_true_iff v v').mpr h)⟩
      · have hv'm : v' ∈ V.filter (fun w => w.le v' = true) :=
          Finset.mem_filter.mpr ⟨hbv v' rfl, (le_true_iff v' v').mpr fun _ => le_refl _⟩
        rw [← heq] at hv'm
        have hle := (le_true_iff v' v).mp (Finset.mem_filter.mp hv'm).2
        exact hvv' (hV v (hav v rfl) v' (hbv v' rfl) fun x => le_antisymm (h x) (hle x))
    have := Finset.card_lt_card hsub
    omega

theorem pot_mono (V : Finset Exp) {a b : StreamVal} (h : SLe a b) : pot V (some a) ≤ pot V (some b) := by
  simp only [pot]
  have := potO_mono V h.1
  have := potO_mono V h.2
  omega

theorem pot_strict (V : Finset Exp) (hV : GetInj V) {a b : StreamVal} (h : SLe a b) (hne : a ≠ b)
    (hav : ∀ v, a.1 = some v ∨ a.2 = some v → v ∈ V) (hbv : ∀ v, b.1 = some v ∨ b.2 = some v → v ∈ V) :
    pot V (some a) < pot V (some b) := by
  simp only [pot]
  have m1 := potO_mono V h.1
  have m2 := potO_mono V h.2
  by_cases h1 : a.1 = b.1
  · have h2 : a.2 ≠ b.2 := fun e => hne (Prod.ext h1 e)
    have := potO_strict V hV h.2 h2 (fun v hv => hav v (Or.inr hv)) (fun v hv => hbv v (Or.inr hv))
    omega
  · have := potO_strict V hV h.1 h1 (fun v hv => hav v (Or.inl hv)) (fun v hv => hbv v (Or.inl hv))
    omega

/-- **One sweep that changes the streams raises the potential**, the names being the same duplicate-free list K and
    the values (before and after) in V. -/
theorem Phi_lt (V : Finset Exp) (hV : GetInj V) {K : List String} {S S' : Streams} (hK : keysOf S = K)
    (hK' : keysOf S' = K) (hnd : K.Nodup) (hg : Grows S S') (hne : S ≠ S')
    (hvals : ∀ k a v, S.find k = some a → a.1 = some v ∨ a.2 = some v → v ∈ V)
    (hvals' : ∀ k a v, S'.find k = some a → a.1 = some v ∨ a.2 = some v → v ∈ V) :
    Phi V K S < Phi V K S' := by
  unfold Phi
  have hpresent : ∀ k ∈ K, ∃ a b, S.find k = some a ∧ S'.find k = some b ∧ SLe a b := by
    intro k hk
    have h1 := find_ne_none_of_mem (S := S) (k := k) (by rw [hK]; exact hk)
    cases ha : S.find k with
    | none => exact absurd ha h1
    | some a =>
      obtain ⟨b, hb, hab⟩ := hg k a ha
      exact ⟨a, b, rfl, hb, hab⟩
  refine List.sum_lt_sum _ _ (fun k hk => ?_) ?_
  · obtain ⟨a, b, ha, hb, hab⟩ := hpresent k hk
    rw [ha, hb]
    exact pot_mono V hab
  · by_contra hall
    push Not at hall
    apply hne
    refine streams_ext S S' (by rw [hK, hK']) (by rw [hK]; exact hnd) fun k => ?_
    by_cases hk : k ∈ K
    · obtain ⟨a, b, ha, hb, hab⟩ := hpresent k hk
      rw [ha, hb]
      by_contra hne'
      have hne'' : a ≠ b := fun h => hne' (by rw [h])
      have := pot_strict V hV hab hne'' (fun v hv => hvals k a v ha hv) (fun v hv => hvals' k b v hb hv)
      have h2 := hall k hk
      rw [ha, hb] at h2
      omega
    · rw [find_eq_none_of_not_mem (by rw [hK]; exact hk), find_eq_none_of_not_mem (by rw [hK']; exact hk)]

/-! ### the bound -/

/-- After the first sweep from no streams, the names are duplicate-free, fixed for good, and at most one per stream
    op. -/
theorem keys_iter_one {T1 : Streams} (h1 : iterFrom strict ops env [] 1 = some T1) :
    (keysOf T1).Nodup ∧ (∀ o ∈ ops, ∀ s, o.stream = some s → s ∈ keysOf T1) ∧
      ∀ k ∈ keysOf T1, ∃ o ∈ ops, o.stream = some k := by
  obtain ⟨vals, hsw⟩ := iterFrom_sweep (m := 0) (S := []) (T := []) (by rfl) h1
  obtain ⟨-, h2, h3, h4, -⟩ := sweep_keys hsw
  refine ⟨h4 (by simp [keysOf]), h3, fun k hk => ?_⟩
  rcases h2 k hk with h | h
  · simp [keysOf] at h
  · exact h

theorem keys_iter_one_length {T1 : Streams} (h1 : iterFrom strict ops env [] 1 = some T1) :
    (keysOf T1).length ≤ (ops.filterMap (·.stream)).length := by
  obtain ⟨hnd, -, hsub⟩ := keys_iter_one h1
  refine (List.Nodup.subperm hnd fun k hk => ?_).length_le
  obtain ⟨o, ho, hs⟩ := hsub k hk
  exact List.mem_filterMap.mpr ⟨o, ho, hs⟩

theorem keys_iter_stable {T1 : Streams} (h1 : iterFrom strict ops env [] 1 = some T1) :
    ∀ (m : Nat) (T : Streams), iterFrom strict ops env [] (m + 1) = some T → keysOf T = keysOf T1 := by
  obtain ⟨-, hall, -⟩ := keys_iter_one h1
  intro m
  induction m with
  | zero => intro T hT; rw [h1] at hT; cases hT; rfl
  | succ m ih =>
    intro T hT
    rw [iterFrom_succ'] at hT
    cases hprev : iterFrom strict ops env [] (m + 1) with
    | none => rw [hprev] at hT; cases hT
    | some T0 =>
      have hk0 := ih T0 hprev
      rw [hprev] at hT
      simp only [Option.bind_some] at hT
      cases hsw : sweep strict ops env T0 with
      | none => rw [hsw] at hT; cases hT
      | some r =>
        rw [hsw] at hT
        simp only [Option.map_some, Option.some.injEq] at hT
        subst hT
        obtain ⟨-, -, -, -, h5⟩ := sweep_keys hsw
        rw [h5 (fun o ho s hs => by rw [hk0]; exact hall o ho s hs), hk0]

/-- **Monotone + bounded ⇒ the stream loop stabilises, with an explicit bound.** If the sweeps from no streams run
    (no rule fails) up to iterate B + 2 and every stream value of iterates 1..B+2 lies in a finite set V of exponent
    vectors no two of which have the same coordinates, where B ≥ 2 K (|V| + 1) with K the number of streams (at most the
    number of stream ops, `keys_iter_one_length`), then an iterate m with 1 ≤ m ≤ B + 1 is a fixed point of the sweep
    (so the loop converges within m + 1 sweeps, `evaluateStreams_converges_iff`, when m < its fuel). -/
theorem iterFrom_reaches_fixed (V : Finset Exp) (hV : GetInj V) (T : Nat → Streams) (B : Nat)
    (hT : ∀ j, j ≤ B + 2 → iterFrom strict ops env [] j = some (T j))
    (hvals : ∀ j, 1 ≤ j → j ≤ B + 2 → ∀ k a v, (T j).find k = some a → a.1 = some v ∨ a.2 = some v → v ∈ V)
    (hB : (keysOf (T 1)).length * (2 * (V.card + 1)) ≤ B) :
    ∃ m, 1 ≤ m ∧ m ≤ B + 1 ∧ ∃ vals, sweep strict ops env (T m) = some (vals, T m) := by
  have h1 := hT 1 (by omega)
  obtain ⟨hnd, -, -⟩ := keys_iter_one h1
  have hkeys : ∀ j, 1 ≤ j → j ≤ B + 2 → keysOf (T j) = keysOf (T 1) := by
    intro j hj1 hj2
    obtain ⟨m, rfl⟩ : ∃ m, j = m + 1 := ⟨j - 1, by omega⟩
    exact keys_iter_stable h1 m (T (m + 1)) (hT (m + 1) hj2)
  by_contra hno
  push Not at hno
  -- every sweep from iterate 1 to B + 2 raises the potential
  have hrise : ∀ j, 1 ≤ j → j ≤ B + 1 → Phi V (keysOf (T 1)) (T j) < Phi V (keysOf (T 1)) (T (j + 1)) := by
    intro j hj1 hj2
    have hTj := hT j (by omega)
    have hTj' := hT (j + 1) (by omega)
    obtain ⟨vals, hsw⟩ := iterFrom_sweep hTj hTj'
    have hne : T j ≠ T (j + 1) := fun he => hno j hj1 hj2 vals (by rw [hsw, ← he])
    exact Phi_lt V hV (hkeys j hj1 (by omega)) (hkeys (j + 1) (by omega) (by omega)) hnd
      (iterFrom_grows hTj hTj') hne (hvals j hj1 (by omega)) (hvals (j + 1) (by omega) (by omega))
  have hacc : ∀ i, i ≤ B + 1 → i ≤ Phi V (keysOf (T 1)) (T (i + 1)) := by
    intro i
    induction i with
    | zero => intro _; exact Nat.zero_le _
    | succ i ih =>
      intro hi
      have := hrise (i + 1) (by omega) hi
      have := ih (by omega)
      omega
  have h1' := hacc (B + 1) le_rfl
  have h2' := Phi_le V (keysOf (T 1)) (T (B + 1 + 1))
  omega

end TensorEngine.Rules
