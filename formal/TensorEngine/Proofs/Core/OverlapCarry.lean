/- Verifies the core's overlap carries (`Core/OverlapCarry.lean`) structurally: each carry `carries` derives has its
   decider's shape in the op's valued term (a plain sum, a weighted average over keys, a factor times a pairwise
   contraction or a parameter map, a copy, a softmax's rows, an RMS norm), its axes the contracted or reduced labels'
   positions among the term's input and output dims. Not proved here: that the term and its dims are the op's (the
   witness binds them, `Core/TermBind.lean`, where one is sent; the `overlap` request reads them as sent), and that a
   causal mask's `Test` annotation is its predicate. -/
import TensorEngine.Core.OverlapCarry

namespace TensorEngine.Core.Overlap

open Term

variable {t : Valued}

theorem inputAt_spec {i a : Nat} {ls : List Nat} (h : inputAt t i a = some ls) : t.nd a = .input i ls := by
  unfold inputAt at h
  split at h
  · split at h
    · cases h
      rename_i j _ he _
      simp_all
    · cases h
  · cases h

theorem leafAt_spec {v : Val} {a : Nat} {ls : List Nat} (h : leafAt t v a = some ls) :
    t.nd a = .leaf ls ∧ (t.val a == v) = true := by
  unfold leafAt at h
  split at h
  · split at h
    · cases h
      simp_all
    · cases h
  · cases h

theorem leafAt_param {a : Nat} {ls : List Nat} (h : leafAt t .param a = some ls) :
    t.nd a = .leaf ls ∧ t.val a = .param := by
  obtain ⟨hn, hv⟩ := leafAt_spec h
  refine ⟨hn, ?_⟩
  cases hw : t.val a <;> rw [hw] at hv <;> first | rfl | cases hv

theorem factorAt_spec {a : Nat} (h : factorAt t a = true) : t.nd a = .leaf [] ∧ t.val a = .factor := by
  unfold factorAt at h
  cases hl : leafAt t .factor a with
  | none => simp [hl] at h
  | some ls =>
    simp only [hl, beq_iff_eq, Option.some.injEq] at h
    subst h
    obtain ⟨hn, hv⟩ := leafAt_spec hl
    refine ⟨hn, ?_⟩
    cases hw : t.val a <;> rw [hw] at hv <;> first | rfl | cases hv

theorem plainSum_sound {n : Nat} (h : plainSum t n = true) :
    ∃ ls args, t.nd t.term.root = .co ls "add" args ∧ (∀ a ∈ args, ∃ i, t.nd a = .input i ls) ∧
      ∀ i < n, ∃ a ∈ args, t.nd a = .input i ls := by
  unfold plainSum at h
  split at h
  · rename_i ls args hr
    simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range] at h
    obtain ⟨hl, hall⟩ := h
    have pick : ∀ a i, (match t.nd a with
        | .input i xs => if xs = ls then some i else none
        | _ => none) = some i → t.nd a = .input i ls := by
      intro a i he
      split at he
      · split at he
        · cases he
          simp_all
        · cases he
      · cases he
    refine ⟨ls, args, hr, fun a ha => ?_, fun i hi => ?_⟩
    · obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp (List.filterMap_length_eq_length.mp hl a ha)
      exact ⟨i, pick a i hi⟩
    · obtain ⟨a, ha, he⟩ := List.mem_filterMap.mp (List.elem_iff.mp (hall i hi))
      exact ⟨a, ha, pick a i he⟩
  · cases h

theorem average_sound (h : average t = true) :
    ∃ ls a b bl q k heads vl, t.nd t.term.root = .ein ls [a, b] ∧ t.nd a = .input 0 (bl :: q :: k :: heads) ∧
      t.nd b = .input 1 vl ∧ (sortOf t bl == .batch) = true ∧ (sortOf t q == .position) = true ∧
      (sortOf t k == .key) = true ∧ vl.take (2 + heads.length) = bl :: k :: heads ∧ ls = bl :: q :: vl.drop 2 ∧
      ∀ l ∈ vl.drop 2, (sortOf t l == .feature) = true := by
  unfold average at h
  split at h
  · rename_i ls a b hr
    split at h
    · rename_i bl q k heads vl ha hb
      simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at h
      obtain ⟨⟨⟨⟨⟨hb', hq⟩, hk⟩, ht⟩, hls⟩, hf⟩ := h
      exact ⟨ls, a, b, bl, q, k, heads, vl, hr, inputAt_spec ha, inputAt_spec hb, by simpa using hb',
        by simpa using hq, by simpa using hk, ht, hls, fun l hl => by simpa using hf l hl⟩
    · cases h
  · cases h

theorem pairwise_sound {xs : List Dims} {qa ka : List Nat} (h : pairwise t xs = some (qa, ka)) :
    ∃ ls d f bd q k rest a b, t.nd t.term.root = .co ls "mul" [d, f] ∧ factorAt t f = true ∧
      t.nd d = .ein (bd :: q :: k :: rest) [a, b] ∧ t.summed (bd :: q :: k :: rest) [a, b] ≠ [] ∧
      (∀ l ∈ t.summed (bd :: q :: k :: rest) [a, b], (sortOf t l == .feature) = true) ∧
      t.nd a = .input 0 (bd :: q :: (rest ++ t.summed (bd :: q :: k :: rest) [a, b])) ∧
      t.nd b = .input 1 (bd :: k :: (rest ++ t.summed (bd :: q :: k :: rest) [a, b])) ∧
      (sortOf t bd == .batch) = true ∧ (sortOf t q == .position) = true ∧ (sortOf t k == .key) = true ∧
      (t.summed (bd :: q :: k :: rest) [a, b]).mapM (axisOf (xs.getD 0 [])) = some qa ∧
      (t.summed (bd :: q :: k :: rest) [a, b]).mapM (axisOf (xs.getD 1 [])) = some ka := by
  unfold pairwise at h
  split at h
  · rename_i ls d f hr
    simp only [bind, guard, pure, failure, Option.bind_eq_some_iff, Option.ite_none_right_eq_some] at h
    obtain ⟨_, ⟨hf, -⟩, h⟩ := h
    split at h
    · split at h
      · rename_i a b _ bd q k rest hd
        simp only [Option.bind_eq_some_iff] at h
        obtain ⟨_, ha, h⟩ := h
        split at h
        · simp only [Option.bind_eq_some_iff] at h
          obtain ⟨_, hb, h⟩ := h
          split at h
          · simp only [Option.bind_eq_some_iff, Option.ite_none_right_eq_some, Option.some.injEq,
              Prod.mk.injEq] at h
            obtain ⟨_, ⟨hg, -⟩, qa', hqa, ka', hka, rfl, rfl⟩ := h
            simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', List.isEmpty_eq_false_iff,
              List.all_eq_true] at hg
            obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hne, hbd⟩, hq⟩, hk⟩, e0⟩, e1⟩, eq⟩, ek⟩, er⟩, es⟩, hfe⟩ := hg
            rw [e0, eq, er] at ha
            rw [e1, ek, es] at hb
            exact ⟨ls, d, f, bd, q, k, rest, a, b, hr, hf, hd, hne, hfe, inputAt_spec ha, inputAt_spec hb, hbd, hq,
              hk, hqa, hka⟩
          · simp at h
        · simp at h
      · cases h
    · cases h
  · cases h

theorem matrix_sound {side : List Nat} (h : matrix t = some side) :
    ∃ ls p f pl a w al wl, t.nd t.term.root = .co ls "mul" [p, f] ∧ factorAt t f = true ∧
      t.nd p = .ein pl [a, w] ∧ t.nd a = .input 0 al ∧ t.nd w = .leaf wl ∧ t.val w = .param ∧
      side = t.summed pl [a, w] ∧ side ≠ [] ∧ (∀ l ∈ side, l ∈ wl) ∧ (∀ l ∈ side, l ∈ al) ∧
      (∀ l ∈ wl, (sortOf t l == .feature) = true) ∧ (∀ l ∈ wl, l ∉ side → l ∉ al) ∧
      (∀ l ∈ pl, l ∈ (al ++ wl).eraseDups.filter (!side.contains ·)) ∧
      ∀ l ∈ (al ++ wl).eraseDups.filter (!side.contains ·), l ∈ pl := by
  unfold matrix at h
  split at h
  · rename_i ls p f hr
    simp only [bind, guard, pure, failure, Option.bind_eq_some_iff, Option.ite_none_right_eq_some] at h
    obtain ⟨_, ⟨hf, -⟩, h⟩ := h
    split at h
    · rename_i pl a w hp
      simp only [Option.bind_eq_some_iff, Option.ite_none_right_eq_some, Option.some.injEq] at h
      obtain ⟨al, ha, wl, hw, _, ⟨hg, -⟩, rfl⟩ := h
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true,
        List.contains_iff_mem, Bool.or_eq_true] at hg
      obtain ⟨⟨⟨⟨⟨⟨hne, hwf⟩, hsw⟩, hsa⟩, hwa⟩, hpl⟩, hrl⟩ := hg
      obtain ⟨hwn, hwv⟩ := leafAt_param hw
      refine ⟨ls, p, f, pl, a, w, al, wl, hr, hf, hp, inputAt_spec ha, hwn, hwv, rfl, hne, hsw, hsa, hwf,
        fun l hl hs => ?_, hpl, hrl⟩
      rcases hwa l hl with hc | hc
      · exact absurd hc hs
      · simpa using hc
    · cases h
  · cases h

theorem mapRole_lookup {x y : Dims} {ids : Bool} {side : List Nat} (h : mapRole x y ids side = some .lookup) :
    ids = true ∧ ∀ d ∈ x, d.2 ∈ side := by
  unfold mapRole at h
  split at h
  · split at h
    · rename_i hi hx
      simp only [List.all_eq_true, List.contains_iff_mem] at hx
      exact ⟨hi, hx⟩
    · cases h
  · simp at h

theorem mapRole_map {x y : Dims} {ids : Bool} {side axes : List Nat} {kept : List (Option Nat)}
    (h : mapRole x y ids side = some (.map axes kept)) :
    ids = false ∧ side.mapM (axisOf x) = some axes ∧ kept = y.map (fun d => axisOf x d.2) := by
  unfold mapRole at h
  split at h
  · split at h <;> cases h
  · rename_i hi
    obtain ⟨a, ha, he⟩ := Option.map_eq_some_iff.mp h
    cases he
    exact ⟨by simpa using hi, ha, rfl⟩

theorem stabilizer_spec {eps : Bool} {c : Nat} (h : stabilizer t eps c = true) :
    t.nd c = .leaf [] ∧ (t.val c = .buffer ∧ eps = true ∨ ∃ q, t.val c = .lit q ∧ 0 < q) := by
  unfold stabilizer at h
  split at h
  · rename_i q hn hv
    exact ⟨hn, .inr ⟨q, hv, by simpa using h⟩⟩
  · rename_i hn hv
    exact ⟨hn, .inl ⟨hv, h⟩⟩
  · cases h

theorem square_spec {x sq : Nat} (h : square t x sq = true) :
    (∃ ls, t.nd sq = .co ls "sq" [x]) ∨ ∃ ls, t.nd sq = .co ls "mul" [x, x] := by
  unfold square at h
  split at h
  · rename_i ls y hn
    obtain rfl : y = x := by simpa using h
    exact .inl ⟨ls, hn⟩
  · rename_i ls y z hn
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact .inr ⟨ls, hn⟩
  · cases h

private theorem how_of_beq {v : Val} {k : How} (h : (v == .how k) = true) : v = .how k := by
  cases v <;> first | cases h | skip
  rename_i k'
  cases k' <;> cases k <;> first | rfl | cases h

private theorem radial_leaf {eps n ls u v x r s m lr rl over sq sm} (hn : t.nd n = .co ls "mul" [u, v])
    (hx : x = u ∧ r = v ∨ x = v ∧ r = u) (hi : (inputAt t 0 x == some ls) = true)
    (hr : t.nd r = .co lr "rsqrt" [s])
    (hs : s = m ∨ ∃ la c, (t.nd s = .co la "add" [m, c] ∨ t.nd s = .co la "add" [c, m]) ∧ stabilizer t eps c = true)
    (hred : t.nd m = .red rl over sq sm)
    (hg : (t.val m == .how .mean && square t x sq && rl.all ls.contains && over.all ls.contains &&
      ls.all (fun l => rl.contains l || over.contains l) && !over.isEmpty && over.all (sortOf t · == .feature) &&
      over.all (!rl.contains ·)) = true) :
    ∃ ls u v x r s m rl sq sm, t.nd n = .co ls "mul" [u, v] ∧ (x = u ∧ r = v ∨ x = v ∧ r = u) ∧
      t.nd x = .input 0 ls ∧ (∃ lr, t.nd r = .co lr "rsqrt" [s]) ∧
      (s = m ∨ ∃ la c, (t.nd s = .co la "add" [m, c] ∨ t.nd s = .co la "add" [c, m]) ∧ stabilizer t eps c = true) ∧
      t.nd m = .red rl over sq sm ∧ t.val m = .how .mean ∧ square t x sq = true ∧
      (∀ l ∈ rl, l ∈ ls) ∧ (∀ l ∈ over, l ∈ ls) ∧ (∀ l ∈ ls, l ∈ rl ∨ l ∈ over) ∧ over ≠ [] ∧
      (∀ l ∈ over, (sortOf t l == .feature) = true) ∧ ∀ l ∈ over, l ∉ rl := by
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true,
    List.contains_iff_mem, Bool.or_eq_true] at hg
  obtain ⟨⟨⟨⟨⟨⟨⟨hv, hsq⟩, hrl⟩, hov⟩, hcov⟩, hne⟩, hf⟩, hdis⟩ := hg
  exact ⟨ls, u, v, x, r, s, m, rl, sq, sm, hn, hx, inputAt_spec (eq_of_beq hi), ⟨lr, hr⟩, hs, hred, how_of_beq hv,
    hsq, hrl, hov, hcov, hne, hf, fun l hl => by simpa using hdis l hl⟩

theorem radial_sound {eps : Bool} {n : Nat} {over : List Nat} (h : radial t eps n = some over) :
    ∃ ls u v x r s m rl sq sm, t.nd n = .co ls "mul" [u, v] ∧ (x = u ∧ r = v ∨ x = v ∧ r = u) ∧
      t.nd x = .input 0 ls ∧ (∃ lr, t.nd r = .co lr "rsqrt" [s]) ∧
      (s = m ∨ ∃ la c, (t.nd s = .co la "add" [m, c] ∨ t.nd s = .co la "add" [c, m]) ∧ stabilizer t eps c = true) ∧
      t.nd m = .red rl over sq sm ∧ t.val m = .how .mean ∧ square t x sq = true ∧
      (∀ l ∈ rl, l ∈ ls) ∧ (∀ l ∈ over, l ∈ ls) ∧ (∀ l ∈ ls, l ∈ rl ∨ l ∈ over) ∧ over ≠ [] ∧
      (∀ l ∈ over, (sortOf t l == .feature) = true) ∧ ∀ l ∈ over, l ∉ rl := by
  unfold radial at h
  split at h
  · rename_i ls u v hn
    simp only [bind, pure, guard, failure, Option.bind_some, Option.bind_none] at h
    repeat' (split at h)
    all_goals try (simp at h; done)
    all_goals
      obtain rfl : _ = over := by simpa using h
      first
      | exact radial_leaf hn (.inl ⟨rfl, rfl⟩) (by assumption) (by assumption) (.inl rfl) (by assumption)
          (by assumption)
      | exact radial_leaf hn (.inr ⟨rfl, rfl⟩) (by assumption) (by assumption) (.inl rfl) (by assumption)
          (by assumption)
      | exact radial_leaf hn (.inl ⟨rfl, rfl⟩) (by assumption) (by assumption)
          (.inr ⟨_, _, .inl (by assumption), by assumption⟩) (by assumption) (by assumption)
      | exact radial_leaf hn (.inr ⟨rfl, rfl⟩) (by assumption) (by assumption)
          (.inr ⟨_, _, .inl (by assumption), by assumption⟩) (by assumption) (by assumption)
      | exact radial_leaf hn (.inl ⟨rfl, rfl⟩) (by assumption) (by assumption)
          (.inr ⟨_, _, .inr (by assumption), by assumption⟩) (by assumption) (by assumption)
      | exact radial_leaf hn (.inr ⟨rfl, rfl⟩) (by assumption) (by assumption)
          (.inr ⟨_, _, .inr (by assumption), by assumption⟩) (by assumption) (by assumption)
  · cases h

theorem norm_sound {gain eps : Bool} {over : List Nat} (h : norm t gain eps = some over) :
    radial t eps t.term.root = some over ∨ gain = true ∧ ∃ ls u v, t.nd t.term.root = .co ls "mul" [u, v] ∧
      ((∃ wl, t.nd v = .leaf wl ∧ t.val v = .param) ∧ radial t eps u = some over ∨
        (∃ wl, t.nd u = .leaf wl ∧ t.val u = .param) ∧ radial t eps v = some over) := by
  unfold norm at h
  cases hr : radial t eps t.term.root with
  | some o =>
    rw [hr] at h
    exact .inl h
  | none =>
    simp only [hr, HOrElse.hOrElse, OrElse.orElse, Option.orElse] at h
    refine .inr ?_
    split at h
    · rename_i ls u v hn
      simp only [bind, guard, pure, failure, Option.bind_eq_some_iff, Option.ite_none_right_eq_some] at h
      obtain ⟨_, ⟨hg, -⟩, h⟩ := h
      refine ⟨hg, ls, u, v, hn, ?_⟩
      split at h
      · rename_i hv
        obtain ⟨wl, hw⟩ := Option.isSome_iff_exists.mp hv
        exact .inl ⟨⟨wl, leafAt_param hw⟩, h⟩
      · split at h
        · rename_i hu
          obtain ⟨wl, hw⟩ := Option.isSome_iff_exists.mp hu
          exact .inr ⟨⟨wl, leafAt_param hw⟩, h⟩
        · cases h
    · cases h

private theorem rows_leaf {ls e s l1 k e' b1 l2 d l3 z st l4 mx l5 k' z' b2}
    (hr : t.nd t.term.root = .co ls "div" [e, s]) (hs : t.nd s = .red l1 [k] e' b1)
    (he : t.nd e = .co l2 "exp" [d]) (hd : t.nd d = .co l3 "sub" [z, st]) (hst : t.nd st = .stop l4 mx)
    (hmx : t.nd mx = .red l5 [k'] z' b2)
    (hg : (e' == e && k' == k && z' == z && t.val s == .how .sum && t.val mx == .how .max &&
      sortOf t k == .key) = true)
    (hz : (∃ xs, t.nd z = .input 0 xs ∧ (xs == ls) = true) ∨ ∃ lw p x hm lp k'' q,
      t.nd z = .co lw "where" [p, x, hm] ∧ t.nd p = .pred lp (.le k'' q) ∧ t.nd hm = .masked ∧
      (inputAt t 0 x == some ls && k'' == k && sortOf t q == .position) = true) :
    ∃ ls e s d z st mx k, t.nd t.term.root = .co ls "div" [e, s] ∧ (∃ l b, t.nd s = .red l [k] e b) ∧
      t.val s = .how .sum ∧ (∃ l, t.nd e = .co l "exp" [d]) ∧ (∃ l, t.nd d = .co l "sub" [z, st]) ∧
      (∃ l, t.nd st = .stop l mx) ∧ (∃ l b, t.nd mx = .red l [k] z b) ∧ t.val mx = .how .max ∧
      (sortOf t k == .key) = true ∧ (t.nd z = .input 0 ls ∨ ∃ lw p x hm lp q, t.nd z = .co lw "where" [p, x, hm] ∧
        t.nd p = .pred lp (.le k q) ∧ (sortOf t q == .position) = true ∧ t.nd hm = .masked ∧ t.nd x = .input 0 ls) := by
  simp only [Bool.and_eq_true, beq_iff_eq] at hg
  obtain ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, hsv⟩, hmv⟩, hk⟩ := hg
  subst e' k' z'
  refine ⟨ls, e, s, d, z, st, mx, k, hr, ⟨l1, b1, hs⟩, how_of_beq hsv, ⟨l2, he⟩, ⟨l3, hd⟩, ⟨l4, hst⟩,
    ⟨l5, b2, hmx⟩, how_of_beq hmv, hk, ?_⟩
  rcases hz with ⟨xs, hx, hxs⟩ | ⟨lw, p, x, hm, lp, k'', q, hw, hp, hh, hc⟩
  · exact .inl (eq_of_beq hxs ▸ hx)
  · simp only [Bool.and_eq_true, beq_iff_eq] at hc
    obtain ⟨⟨hx, rfl⟩, hq⟩ := hc
    exact .inr ⟨lw, p, x, hm, lp, q, hw, hp, hq, hh, inputAt_spec hx⟩

theorem rows_sound (h : rows t = true) :
    ∃ ls e s d z st mx k, t.nd t.term.root = .co ls "div" [e, s] ∧ (∃ l b, t.nd s = .red l [k] e b) ∧
      t.val s = .how .sum ∧ (∃ l, t.nd e = .co l "exp" [d]) ∧ (∃ l, t.nd d = .co l "sub" [z, st]) ∧
      (∃ l, t.nd st = .stop l mx) ∧ (∃ l b, t.nd mx = .red l [k] z b) ∧ t.val mx = .how .max ∧
      (sortOf t k == .key) = true ∧ (t.nd z = .input 0 ls ∨ ∃ lw p x hm lp q, t.nd z = .co lw "where" [p, x, hm] ∧
        t.nd p = .pred lp (.le k q) ∧ (sortOf t q == .position) = true ∧ t.nd hm = .masked ∧ t.nd x = .input 0 ls) := by
  unfold rows at h
  obtain ⟨_, h⟩ := Option.isSome_iff_exists.mp h
  split at h
  · simp only [bind, pure, guard, failure] at h
    repeat' (split at h)
    all_goals try (simp at h; done)
    all_goals first
      | exact rows_leaf (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
          (by assumption) (by assumption) (.inl ⟨_, by assumption, by assumption⟩)
      | exact rows_leaf (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
          (by assumption) (by assumption)
          (.inr ⟨_, _, _, _, _, _, _, by assumption, by assumption, by assumption, by assumption⟩)
  · cases h

theorem copy_sound (h : copy t = true) :
    ∃ ls a, (t.nd t.term.root = .stop ls a ∨ t.nd t.term.root = .co ls "identity" [a]) ∧
      t.nd a = .input 0 ls := by
  unfold copy at h
  split at h
  · rename_i ls a hr
    exact ⟨ls, a, .inl hr, inputAt_spec (eq_of_beq h)⟩
  · rename_i ls a hr
    exact ⟨ls, a, .inr hr, inputAt_spec (eq_of_beq h)⟩
  · cases h

variable {arity : Nat} {xs : List Dims} {y : Dims} {tr : Traced} {cs : List (Option Role) × Dims}

/-- The branch `carries` took, with its decider's verdict. -/
theorem carries_cases (he : carries t arity xs y tr = cs) :
    (tr.factor = false ∧ plainSum t arity = true ∧ cs = (List.replicate arity (some .sum), [])) ∨
    (arity = 2 ∧ average t = true ∧ cs = ([some .weights, some .values], [])) ∨
    (arity = 2 ∧ ∃ qa ka, pairwise t xs = some (qa, ka) ∧
      cs = ([some (.queries qa), some (.keys ka)], xs.getD 0 [])) ∨
    (arity = 1 ∧ tr.iid = true ∧ ∃ side, matrix t = some side ∧ cs = ([mapRole (xs.getD 0 []) y tr.ids side], [])) ∨
    (arity = 1 ∧ copy t = true ∧ cs = ([some .same], [])) ∨
    (arity = 1 ∧ rows t = true ∧ cs = ([some .rows], [])) ∨
    (arity = 1 ∧ ∃ over axes, norm t tr.gain tr.epsilon = some over ∧ over.mapM (axisOf y) = some axes ∧
      cs = ([some (.norm axes)], y)) ∨
    cs = (List.replicate arity none, []) := by
  subst he
  unfold carries
  dsimp only
  split
  · rename_i hc
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
    exact .inl ⟨hc.1, hc.2, rfl⟩
  · split
    · rename_i h2
      have h2 : arity = 2 := by simpa using h2
      split
      · exact .inr (.inl ⟨h2, by assumption, rfl⟩)
      · split
        · rename_i qa ka hp
          exact .inr (.inr (.inl ⟨h2, qa, ka, hp, rfl⟩))
        · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr rfl))))))
    · split
      · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr rfl))))))
      · rename_i h1
        have h1 : arity = 1 := by simpa using h1
        split
        · rename_i side hm
          split
          · exact .inr (.inr (.inr (.inl ⟨h1, by assumption, side, hm, rfl⟩)))
          · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr rfl))))))
        · split
          · exact .inr (.inr (.inr (.inr (.inl ⟨h1, by assumption, rfl⟩))))
          · split
            · exact .inr (.inr (.inr (.inr (.inr (.inl ⟨h1, by assumption, rfl⟩)))))
            · split
              · rename_i axes hb
                obtain ⟨over, hn, hm⟩ := Option.bind_eq_some_iff.mp hb
                exact .inr (.inr (.inr (.inr (.inr (.inr (.inl ⟨h1, over, axes, hn, hm, rfl⟩))))))
              · exact .inr (.inr (.inr (.inr (.inr (.inr (.inr rfl))))))

theorem carries_length : (carries t arity xs y tr).1.length = arity := by
  generalize hc : carries t arity xs y tr = cs
  obtain ⟨-, -, rfl⟩ | ⟨rfl, -, rfl⟩ | ⟨rfl, -, -, -, -, rfl⟩ | ⟨rfl, -, -, -, rfl⟩ | ⟨rfl, -, rfl⟩ | ⟨rfl, -, rfl⟩ |
    ⟨rfl, -, -, -, -, rfl⟩ | rfl := carries_cases hc <;> simp

/-- Every carry `carries` derives came from its decider, which fixes the whole result. -/
theorem carries_sound {r : Role} (h : some r ∈ (carries t arity xs y tr).1) :
    (r = .sum ∧ tr.factor = false ∧ plainSum t arity = true ∧
      carries t arity xs y tr = (List.replicate arity (some .sum), [])) ∨
    ((r = .weights ∨ r = .values) ∧ arity = 2 ∧ average t = true ∧
      carries t arity xs y tr = ([some .weights, some .values], [])) ∨
    (arity = 2 ∧ ∃ qa ka, (r = .queries qa ∨ r = .keys ka) ∧ pairwise t xs = some (qa, ka) ∧
      carries t arity xs y tr = ([some (.queries qa), some (.keys ka)], xs.getD 0 [])) ∨
    (arity = 1 ∧ tr.iid = true ∧ ∃ side, matrix t = some side ∧ mapRole (xs.getD 0 []) y tr.ids side = some r ∧
      carries t arity xs y tr = ([some r], [])) ∨
    (r = .same ∧ arity = 1 ∧ copy t = true ∧ carries t arity xs y tr = ([some .same], [])) ∨
    (r = .rows ∧ arity = 1 ∧ rows t = true ∧ carries t arity xs y tr = ([some .rows], [])) ∨
    (arity = 1 ∧ ∃ over axes, r = .norm axes ∧ norm t tr.gain tr.epsilon = some over ∧ over.mapM (axisOf y) = some axes ∧
      carries t arity xs y tr = ([some (.norm axes)], y)) := by
  rcases carries_cases (t := t) (arity := arity) (xs := xs) (y := y) (tr := tr) rfl with
    ⟨hf, hp, he⟩ | ⟨h2, ha, he⟩ | ⟨h2, qa, ka, hp, he⟩ | ⟨h1, hi, side, hm, he⟩ | ⟨h1, hc, he⟩ | ⟨h1, hr, he⟩ |
    ⟨h1, over, axes, hn, hx, he⟩ | he <;> rw [he] at h ⊢ <;> simp only [List.mem_replicate, List.mem_cons,
      Option.some.injEq, List.not_mem_nil, or_false] at h
  · exact .inl ⟨h.2, hf, hp, rfl⟩
  · exact .inr (.inl ⟨h, h2, ha, rfl⟩)
  · exact .inr (.inr (.inl ⟨h2, qa, ka, h, hp, rfl⟩))
  · exact .inr (.inr (.inr (.inl ⟨h1, hi, side, hm, h.symm, h ▸ rfl⟩)))
  · exact .inr (.inr (.inr (.inr (.inl ⟨h, h1, hc, rfl⟩))))
  · exact .inr (.inr (.inr (.inr (.inr (.inl ⟨h, h1, hr, rfl⟩)))))
  · exact .inr (.inr (.inr (.inr (.inr (.inr ⟨h1, over, axes, h, hn, hx, rfl⟩)))))
  · exact absurd h.2 (by simp)

end TensorEngine.Core.Overlap
