/- Soundness of the slice parity (`Core/SliceParity.lean`) against `Core/TermEval`'s value over ℝ: flipping the sign
   of the coordinates of label `l` in `F l` of the flip target (`Flip`: an op input's node reads, or every parameter
   leaf's; under `pairs` closed under the half roll, under `dst` the preimage of `F m` under the radix digit) leaves
   each node's value (`evalWith`: `TermEval`'s step at the `nodeOk` nodes, any function of the operands' values at
   the others) in the relation its parity names on the term's box (`sliceParity_sound`): an output odd along `m`
   is negated exactly where its `m` coordinate is in `F m` (`sliceParity_odd`), the property a slice carry
   (`Core/Slices.lean`'s `step`) reads; `mem_carries`/`mem_found` say which question each carry, block and regroup
   rests on. -/
import TensorEngine.Core.SliceParity
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.Term

open TensorEngine.Core.Interval (Parity parityOps)
open TensorEngine.Ops

/-- The sign a flip of label `l`'s coordinates `S` puts on the entry at `c`. -/
noncomputable def sgn (S : Nat → Bool) (l : Nat) (c : Coord) : ℝ := if S (c l) then -1 else 1

lemma sgn_cases (S : Nat → Bool) (l : Nat) (c : Coord) : sgn S l c = 1 ∨ sgn S l c = -1 := by
  unfold sgn
  split <;> simp

/-- What a parity says of a value `x` and its flipped value `x'` under the sign `s`. -/
def PR (s : ℝ) : Parity → ℝ → ℝ → Prop
  | .zero, x, x' => x = 0 ∧ x' = 0
  | .even, x, x' => x' = x
  | .odd, x, x' => x' = s * x
  | .unknown, _, _ => True

/-- Entrywise `PR` along lists. -/
def PRs (s : ℝ) : List Parity → List ℝ → List ℝ → Prop
  | [], [], [] => True
  | p :: ps, x :: xs, x' :: xs' => PR s p x x' ∧ PRs s ps xs xs'
  | _, _, _ => False

/-- What a node's parity says of its value and its flipped value at the coordinates `B`: the sign is that of the
    flip `F` along the label it carries. -/
def SRel (B : Coord → Prop) (F : Nat → Nat → Bool) (s : Signed) (v v' : Tensor ℝ) : Prop :=
  ∀ c, B c → PR (sgn (F s.2) s.2 c) s.1 (v c) (v' c)

section Pointwise

variable {s : ℝ}

lemma pr_zeros (P : Parity) : PR s P 0 0 := by cases P <;> simp [PR]

lemma pr_even {P : Parity} {x x' : ℝ} (hP : P.isEven = true) (h : PR s P x x') : x' = x := by
  cases P <;> simp_all [PR, Parity.isEven]

lemma pr_add {a b : Parity} {x x' y y' : ℝ} (ha : PR s a x x') (hb : PR s b y y') :
    PR s (a.add b) (x + y) (x' + y') := by
  cases a <;> cases b <;> simp only [PR, Parity.add] at ha hb ⊢
  all_goals
    try obtain ⟨rfl, rfl⟩ := ha
    try obtain ⟨rfl, rfl⟩ := hb
    try subst_vars
    try simp
    try ring

lemma pr_sub {a b : Parity} {x x' y y' : ℝ} (ha : PR s a x x') (hb : PR s b y y') :
    PR s (a.add b) (x - y) (x' - y') := by
  have h := pr_add ha (b := b) (y := -y) (y' := -y') (by cases b <;> simp_all [PR])
  simpa [sub_eq_add_neg] using h

lemma pr_mul (hs : s = 1 ∨ s = -1) {a b : Parity} {x x' y y' : ℝ} (ha : PR s a x x') (hb : PR s b y y') :
    PR s (a.mul b) (x * y) (x' * y') := by
  have h2 : s * s = 1 := by rcases hs with rfl | rfl <;> norm_num
  cases a <;> cases b <;> simp only [PR, Parity.mul] at ha hb ⊢ <;>
    (try obtain ⟨rfl, rfl⟩ := ha) <;> (try obtain ⟨rfl, rfl⟩ := hb) <;> (try simp) <;>
    first | linear_combination x * y * h2 | ring

lemma pr_neg {a : Parity} {x x' : ℝ} (ha : PR s a x x') : PR s a (-x) (-x') := by
  cases a <;> simp_all [PR]

lemma pr_odd_fn {g : ℝ → ℝ} (hg : ∀ t, g (-t) = -g t) (hs : s = 1 ∨ s = -1) {a : Parity} {x x' : ℝ}
    (ha : PR s a x x') : PR s a (g x) (g x') := by
  have g0 : g 0 = 0 := by have := hg 0; simp at this; linarith
  cases a <;> simp only [PR] at ha ⊢
  · obtain ⟨rfl, rfl⟩ := ha; exact ⟨g0, g0⟩
  · rcases hs with rfl | rfl <;> simp [ha, hg]
  · rw [ha]

lemma prs_map {β : Type} (args : List β) (p : β → Parity) (v v' : β → ℝ) (h : ∀ a ∈ args, PR s (p a) (v a) (v' a)) :
    PRs s (args.map p) (args.map v) (args.map v') := by
  induction args with
  | nil => trivial
  | cons a args ih => exact ⟨h a (by simp), ih fun b hb => h b (by simp [hb])⟩

lemma prs_even {ps : List Parity} {xs xs' : List ℝ} (h : PRs s ps xs xs') (he : ps.all Parity.isEven = true) :
    xs' = xs := by
  induction ps generalizing xs xs' with
  | nil => cases xs <;> cases xs' <;> simp_all [PRs]
  | cons p ps ih =>
    cases xs <;> cases xs' <;> simp only [PRs] at h
    simp only [List.all_cons, Bool.and_eq_true] at he
    rw [pr_even he.1 h.1, ih h.2 he.2]

lemma pr_map (g : List ℝ → ℝ) {ps : List Parity} {xs xs' : List ℝ} (h : PRs s ps xs xs') :
    PR s (Parity.map ps) (g xs) (g xs') := by
  unfold Parity.map
  split
  · rename_i he; simp [PR, prs_even h he]
  · trivial

lemma pr_foldl_mul (hs : s = 1 ∨ s = -1) {ps : List Parity} {xs xs' : List ℝ} (h : PRs s ps xs xs') {q : Parity}
    {a a' : ℝ} (hq : PR s q a a') :
    PR s (ps.foldl Parity.mul q) (xs.foldl (· * ·) a) (xs'.foldl (· * ·) a') := by
  induction ps generalizing xs xs' q a a' with
  | nil => cases xs <;> cases xs' <;> simp_all [PRs]
  | cons p ps ih =>
    cases xs <;> cases xs' <;> simp only [PRs] at h
    exact ih h.2 (pr_mul hs hq h.1)

lemma pr_inv {a : Parity} {x x' : ℝ} (hs : s = 1 ∨ s = -1) (ha : PR s a x x') : PR s a x⁻¹ x'⁻¹ := by
  cases a <;> simp only [PR] at ha ⊢
  · obtain ⟨rfl, rfl⟩ := ha; simp
  · rcases hs with rfl | rfl <;> simp [ha, inv_neg]
  · rw [ha]

lemma pr_abs {a : Parity} {x x' : ℝ} (hs : s = 1 ∨ s = -1) (ha : PR s a x x') :
    PR s (a.mul a) (if x < 0 then -x else x) (if x' < 0 then -x' else x') := by
  have e : ∀ y : ℝ, (if y < 0 then -y else y) = |y| := fun y => by
    split <;> rename_i h
    · exact (abs_of_neg h).symm
    · exact (abs_of_nonneg (not_lt.1 h)).symm
  rw [e, e]
  cases a <;> simp only [PR, Parity.mul] at ha ⊢
  · obtain ⟨rfl, rfl⟩ := ha; simp
  · rcases hs with rfl | rfl <;> simp [ha]
  · rw [ha]

lemma pr_sel {a b : Parity} {y y' z z' : ℝ} (ha : PR s a y y') (hb : PR s b z z') :
    PR s (a.add b) y y' ∧ PR s (a.add b) z z' := by
  cases a <;> cases b <;> simp_all [PR, Parity.add]

lemma prs_one {a : Parity} {xs xs' : List ℝ} (h : PRs s [a] xs xs') : ∃ x x', xs = [x] ∧ xs' = [x'] ∧ PR s a x x' := by
  rcases xs with _ | ⟨x, _ | ⟨_, _⟩⟩ <;> rcases xs' with _ | ⟨x', _ | ⟨_, _⟩⟩ <;> simp [PRs] at h
  exact ⟨x, x', rfl, rfl, h⟩

lemma prs_two {a b : Parity} {xs xs' : List ℝ} (h : PRs s [a, b] xs xs') :
    ∃ x x' y y', xs = [x, y] ∧ xs' = [x', y'] ∧ PR s a x x' ∧ PR s b y y' := by
  rcases xs with _ | ⟨x, _ | ⟨y, _ | ⟨_, _⟩⟩⟩ <;> rcases xs' with _ | ⟨x', _ | ⟨y', _ | ⟨_, _⟩⟩⟩ <;>
    simp [PRs] at h
  exact ⟨x, x', y, y', rfl, rfl, h⟩

lemma prs_three {a b c : Parity} {xs xs' : List ℝ} (h : PRs s [a, b, c] xs xs') :
    ∃ x x' y y' z z', xs = [x, y, z] ∧ xs' = [x', y', z'] ∧ PR s a x x' ∧ PR s b y y' ∧ PR s c z z' := by
  rcases xs with _ | ⟨x, _ | ⟨y, _ | ⟨z, _ | ⟨_, _⟩⟩⟩⟩ <;>
    rcases xs' with _ | ⟨x', _ | ⟨y', _ | ⟨z', _ | ⟨_, _⟩⟩⟩⟩ <;> simp [PRs] at h
  exact ⟨x, x', y, y', z, z', rfl, rfl, h⟩

/-- A `co` node's value keeps the relation `fnParity` names. -/
lemma pr_fn (hs : s = 1 ∨ s = -1) (f : Fn) {ps : List Parity} {xs xs' : List ℝ} (h : PRs s ps xs xs') :
    PR s (Valued.fnParity f ps) (f.apply xs) (f.apply xs') := by
  unfold Valued.fnParity
  cases hsp : Valued.fnSpecial f ps with
  | none => exact pr_map _ h
  | some q =>
    simp only [Option.getD_some]
    unfold Valued.fnSpecial at hsp
    split at hsp <;> (try split at hsp) <;>
      first | (simp only [parityOps, Option.some.injEq] at hsp; subst hsp) | simp at hsp
    · obtain ⟨x, x', y, y', rfl, rfl, ha, hb⟩ := prs_two h; exact pr_add ha hb
    · obtain ⟨x, x', y, y', rfl, rfl, ha, hb⟩ := prs_two h; exact pr_sub ha hb
    · obtain ⟨x, x', y, y', rfl, rfl, ha, hb⟩ := prs_two h; exact pr_mul hs ha hb
    · obtain ⟨x, x', y, y', rfl, rfl, ha, hb⟩ := prs_two h
      simp only [Fn.apply, div_eq_mul_inv]
      exact pr_mul hs ha (pr_inv hs hb)
    · obtain ⟨x, x', rfl, rfl, ha⟩ := prs_one h; exact pr_neg ha
    · obtain ⟨x, x', rfl, rfl, ha⟩ := prs_one h; exact ha
    · obtain ⟨x, x', rfl, rfl, ha⟩ := prs_one h
      simpa [Fn.apply, Netsor.Kernel.apply, tanhAct] using pr_odd_fn Real.tanh_neg hs ha
    · obtain ⟨x, x', rfl, rfl, ha⟩ := prs_one h
      simpa [Fn.apply, Netsor.Kernel.apply] using pr_odd_fn Real.sin_neg hs ha
    · obtain ⟨x, x', rfl, rfl, ha⟩ := prs_one h; exact pr_mul hs ha ha
    · obtain ⟨x, x', rfl, rfl, ha⟩ := prs_one h; exact pr_abs hs ha
    · rename_i he
      obtain ⟨x, x', y, y', z, z', rfl, rfl, hc, ha, hb⟩ := prs_three h
      have e := pr_even he hc
      subst e
      have := pr_sel ha hb
      simp only [Fn.apply]
      split
      · exact this.1
      · exact this.2

end Pointwise


lemma pr_relabel {s s' : ℝ} {P : Parity} {x x' : ℝ} (hP : P ≠ .odd) (h : PR s P x x') : PR s' P x x' := by
  cases P <;> simp_all [PR]

lemma pr_div_const {s : ℝ} {P : Parity} {x x' : ℝ} (h : PR s P x x') (k : ℝ) : PR s P (x / k) (x' / k) := by
  cases P with
  | zero => simp [PR, h.1, h.2]
  | even => simp only [PR] at h ⊢; rw [h]
  | odd => simp only [PR] at h ⊢; rw [h, mul_div_assoc]
  | unknown => trivial

lemma pr_rat (s : ℝ) (q : Rat) : PR s (parityOps.rat q) (ofRat q : ℝ) (ofRat q) := by
  simp only [parityOps]
  split
  · rename_i hq
    have : q = 0 := by simpa using hq
    subst this
    simp [PR, ofRat]
  · rfl

lemma sgn_reads (S : Nat → Bool) (l : Nat) : Reads (sgn S l) (· = l) := fun c c' h => by unfold sgn; rw [h l rfl]

lemma getD_push {β : Type} (a : Array β) (x d : β) (m : Nat) :
    (a.push x).getD m d = if m = a.size then x else a.getD m d := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_push]
  split <;> rfl

lemma put_single (c : Coord) (x : Nat) (xs : List Nat) : c.put [x] xs x = xs.headD 0 := by
  simp [Coord.put, Coord.set]

namespace Valued

variable (t : Valued)

/-- The coordinates inside every term label's extent. -/
def Box (ext : Nat → Nat) (c : Coord) : Prop := ∀ l < t.term.labels.size, c l < ext l

/-- The term's value with `TermEval`'s step at the `nodeOk` nodes and `o` at the others. -/
noncomputable def stepWith (env : Env ℝ) (o : Nat → (Nat → Tensor ℝ) → Tensor ℝ) (at_ : Nat → Tensor ℝ) (n : Nat) : Tensor ℝ :=
  if t.nodeOk n then t.step env at_ n else o n at_

noncomputable def evalWith (env : Env ℝ) (o : Nat → (Nat → Tensor ℝ) → Tensor ℝ) : Tensor ℝ :=
  ((List.range t.term.nodes.size).foldl (fun vs n => vs.push (t.stepWith env o (vs.getD · fun _ => 0) n)) #[]).getD
    t.term.root fun _ => 0

/-- `o` at an `ofOperands` node reads only its operands' values on the box. -/
def Local (e : Nat → Nat) (o : Nat → (Nat → Tensor ℝ) → Tensor ℝ) : Prop :=
  ∀ n, t.ofOperands n = true → ∀ at_ at' : Nat → Tensor ℝ,
    (∀ m ∈ (t.nd n).refs, ∀ c, t.Box e c → at' m c = at_ m c) → ∀ c, t.Box e c → o n at' c = o n at_ c

/-- `env'` is `env` with the flip target's reads negated at the coordinates of label `q.l` that `F q.l` holds (where
    the node has `q.l`; a target node without it reads anything), every other input, leaf and draw kept; parameter
    leaves zero where `q.pz`. Under `q.pairs` the flipped set is closed under the half roll along `q.l`; under
    `q.dst = some m`, a coordinate is flipped as its regrouped digit along `m` is in `F m` (each holds for some `F`:
    any union of the roll's orbits; `F q.l` the preimage of `F m` under the digit), at the term's moves. -/
structure Flip (q : Ask) (F : Nat → Nat → Bool) (env env' : Env ℝ) : Prop where
  ext : env'.ext = env.ext
  draw : env'.draw = env.draw
  input : ∀ n i ls, t.nd n = .input i ls → t.flipped q.tgt n = false → env'.input i = env.input i
  inputFlip : ∀ n i ls, t.nd n = .input i ls → t.flipped q.tgt n = true → q.l ∈ ls →
    ∀ c, env'.input i (ls.map c) = sgn (F q.l) q.l c * env.input i (ls.map c)
  leaf : ∀ n ls, t.nd n = .leaf ls → t.flipped q.tgt n = false → env'.leaf n = env.leaf n
  zero : q.pz = true → ∀ n ls, t.nd n = .leaf ls → t.val n = .param → env.leaf n = fun _ => 0
  leafFlip : ∀ n ls, t.nd n = .leaf ls → t.flipped q.tgt n = true → q.l ∈ ls →
    ∀ c, env'.leaf n (ls.map c) = sgn (F q.l) q.l c * env.leaf n (ls.map c)
  pairs : q.pairs = true → ∀ n ls a tile, t.nd n = .move ls [(a, [q.l], .roll q.l (half q.l) tile)] →
    ∀ c, t.Box env.ext c → ∀ xs, Action.index env.ext (t.flipOf n) [q.l] (.roll q.l (half q.l) tile) [c q.l] = some xs →
      F q.l (xs.headD 0) = F q.l (c q.l)
  radix : ∀ m, q.dst = some m → ∀ n ls a ax outs, t.nd n = .move ls [(a, [q.l], .radix ax outs)] → m ∈ outs →
    ∀ c, t.Box env.ext c → ∀ xs, Action.index env.ext (t.flipOf n) [q.l] (.radix ax outs) (outs.map c) = some xs →
      F q.l (xs.headD 0) = F m (c m)

variable {t} {q : Ask} {F : Nat → Nat → Bool} {env env' : Env ℝ} {e : Nat → Nat}
  {o : Nat → (Nat → Tensor ℝ) → Tensor ℝ}

lemma box_of {c c' : Coord} {ls : List Nat} (hc : t.Box e c) (h1 : ∀ l, l ∉ ls → c' l = c l)
    (h2 : ∀ l ∈ ls, c' l < e l) : t.Box e c' := fun l hl => by
  by_cases h : l ∈ ls
  · exact h2 l h
  · rw [h1 l h]
    exact hc l hl

lemma box_set {c : Coord} (hc : t.Box e c) {l k : Nat} (hk : k < e l ∨ k = 0) : t.Box e (c.set l k) := by
  intro l' hl'
  rw [Coord.set_apply]
  split
  · rename_i h
    subst h
    rcases hk with hk | rfl
    · exact hk
    · exact Nat.lt_of_le_of_lt (Nat.zero_le _) (hc l' hl')
  · exact hc l' hl'

lemma srel_even {P : Parity} {lab : Nat} {g g' : Tensor ℝ} (hg : SRel (t.Box e) F (P, lab) g g')
    (hP : P.isEven = true) : ∀ c, t.Box e c → g' c = g c := fun c hc => pr_even hP (hg c hc)

lemma srel_across {lab : Nat} {ls : List Nat} {P : Parity} {g g' : Tensor ℝ} (hg : SRel (t.Box e) F (P, lab) g g') :
    SRel (t.Box e) F (across lab ls P, lab) (boxSum e ls g) (boxSum e ls g') := by
  intro c hc
  have cong : ∀ {f f' : Tensor ℝ}, (∀ c', t.Box e c' → f' c' = f c') → boxSum e ls f' c = boxSum e ls f c :=
    fun hf => boxSum_congr e ls c fun c' h1 h2 => hf c' (box_of hc h1 h2)
  unfold across
  split
  · by_cases he : P.isEven = true
    · rw [show Parity.map [P] = .even by simp [Parity.map, he]]
      exact cong (srel_even hg he)
    · rw [show Parity.map [P] = .unknown by simp [Parity.map, he]]
      trivial
  · rename_i hl
    have hls : ∀ m ∈ ls, ¬ m = lab := fun m hm h => hl (by simpa [h] using hm)
    cases P with
    | zero =>
      simp only [PR]
      constructor
      · rw [cong (f := fun _ => 0) fun c' h => (hg c' h).1, boxSum_zero]
      · rw [cong (f := fun _ => 0) fun c' h => (hg c' h).2, boxSum_zero]
    | even => exact cong (srel_even hg rfl)
    | odd =>
      simp only [PR]
      rw [cong (f := fun c' => sgn (F lab) lab c' * g c') fun c' h => hg c' h]
      exact (boxSum_mul_left e ls (sgn_reads _ _) hls g c).symm
    | unknown => trivial

lemma boxMax_box {ls : List Nat} {f g : Tensor ℝ} {c : Coord} (hc : t.Box e c)
    (h : ∀ c', t.Box e c' → g c' = f c') : boxMax e ls g c = boxMax e ls f c := by
  induction ls generalizing c with
  | nil => exact h c hc
  | cons l ls ih =>
    rw [boxMax_cons, boxMax_cons, ih (box_set hc (Or.inr rfl))]
    congr 1
    exact List.map_congr_left fun k hk => ih (box_set hc (Or.inl (List.mem_range.1 hk)))

lemma joint_odd {d lab : Nat} {ps : List Signed} (h : joint d ps = some lab) :
    ∀ s ∈ ps, s.1 = .odd → s.2 = lab := by
  intro s hs ho
  have hm : s ∈ ps.filter (·.1 == .odd) := List.mem_filter.2 ⟨hs, by simp [ho]⟩
  unfold joint at h
  split at h
  · rename_i he
    rw [he] at hm
    simp at hm
  · rename_i r rs he
    split at h
    · rename_i hall
      cases h
      rw [he] at hm
      rcases List.mem_cons.1 hm with rfl | hm
      · rfl
      · simpa using (List.all_eq_true.1 hall) s hm
    · cases h

lemma arg_rel {p : Nat → Signed} {at_ at' : Nat → Tensor ℝ} {d lab : Nat} {args : List Nat}
    (hp : ∀ m, SRel (t.Box e) F (p m) (at_ m) (at' m)) (hj : joint d (args.map p) = some lab) :
    ∀ a ∈ args, ∀ c, t.Box e c → PR (sgn (F lab) lab c) (p a).1 (at_ a c) (at' a c) := by
  intro a ha c hc
  by_cases ho : (p a).1 = .odd
  · rw [← joint_odd hj (p a) (List.mem_map_of_mem ha) ho]
    exact hp a c hc
  · exact pr_relabel ho (hp a c hc)

lemma pull_index {n a : Nat} {axes : List Nat} {act : Action} {c p : Coord}
    (h : t.pull e n a axes act c = some p) :
    ∃ xs, act.index e (t.flipOf n) axes (act.reads.map c) = some xs ∧ p = c.put axes xs := by
  unfold pull at h
  cases hi : act.index e (t.flipOf n) axes (act.reads.map c) with
  | none => simp [hi] at h
  | some xs =>
    simp only [hi, Option.bind_some] at h
    split_ifs at h
    cases h
    exact ⟨xs, rfl, rfl⟩

lemma box_pull {n a : Nat} {axes : List Nat} {act : Action} {c p : Coord} (hax : ∀ x ∈ axes, x ∈ t.labelsOf a)
    (h : t.pull e n a axes act c = some p) (hc : t.Box e c) : t.Box e p := fun l hl => by
  by_cases hx : l ∈ axes
  · exact t.pull_some h l (hax l hx)
  · rw [t.pull_not_mem h l hx]
    exact hc l hl

/-- An odd operand moved along the label it carries keeps its sign where `along` takes it. -/
lemma along_sgn (h : t.Flip q F env env') {n a lab x lab' : Nat} {ls : List Nat} {act : Action} {c p : Coord}
    (hn : t.nd n = .move ls [(a, [x], act)]) (hc : t.Box env.ext c) (hal : along q lab x act = some lab') (hpl : t.pull env.ext n a [x] act c = some p) :
    sgn (F lab) lab p = sgn (F lab') lab' c := by
  obtain ⟨xs, hi, rfl⟩ := pull_index hpl
  unfold along at hal
  cases act with
  | roll out s tile =>
    simp only [Bool.and_eq_true, beq_iff_eq] at hal
    split at hal
    · rename_i hk
      obtain ⟨⟨⟨⟨hpairs, rfl⟩, rfl⟩, rfl⟩, rfl⟩ := hk
      cases hal
      unfold sgn
      rw [put_single, h.pairs hpairs n ls a tile hn c hc xs (by simpa [Action.reads] using hi)]
    · cases hal
  | radix ax outs =>
    cases hd : q.dst with
    | none => simp [hd] at hal
    | some m =>
      simp only [hd, Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at hal
      split at hal
      · rename_i hk
        obtain ⟨⟨rfl, rfl⟩, hm⟩ := hk
        cases hal
        unfold sgn
        rw [put_single, h.radix lab' hd n ls a ax outs hn hm c hc xs (by simpa [Action.reads] using hi)]
      · cases hal
  | _ => cases hal

/-- One node: its parity relates its values under `env` and `env'` on the box, given its operands' do. -/
lemma step_rel (h : t.Flip q F env env') (ho : t.Local env.ext o) {p : Nat → Signed} {at_ at' : Nat → Tensor ℝ}
    (hp : ∀ m, SRel (t.Box env.ext) F (p m) (at_ m) (at' m)) (n : Nat) :
    SRel (t.Box env.ext) F (t.sliceStep q p n) (t.stepWith env o at_ n) (t.stepWith env' o at' n) := by
  intro c hc
  unfold sliceStep stepWith
  split
  · rename_i hn
    have hn' : t.nodeOk n = false := by simpa using hn
    simp only [hn', Bool.false_eq_true, ↓reduceIte]
    split
    · rename_i hk
      simp only [Bool.and_eq_true, List.all_eq_true] at hk
      exact ho n hk.1 at_ at'
        (fun m hm c' hc' => srel_even (P := (p m).1) (lab := (p m).2) (hp m) (hk.2 m hm) c' hc') c hc
    · trivial
  rename_i hn
  have hn' : t.nodeOk n = true := by simpa using hn
  simp only [hn', ↓reduceIte]
  unfold step
  rw [h.ext]
  cases hn : t.nd n with
  | input i ls =>
    dsimp only
    split
    · rename_i hf
      split
      · rename_i hl
        exact h.inputFlip n i ls hn hf (by simpa using hl) c
      · trivial
    · rename_i hf
      simp only [PR, h.input n i ls hn (by simpa using hf)]
  | leaf ls =>
    dsimp only
    cases hv : t.val n with
    | lit r =>
      have hnf : t.flipped q.tgt n = false := by
        unfold flipped
        rw [hn]
        cases q.tgt <;> first | rfl | (simp only [hv]; rfl)
      simp only [hnf]
      exact pr_rat _ _
    | param =>
      split
      · rename_i hf
        split
        · rename_i hl
          exact h.leafFlip n ls hn hf (by simpa using hl) c
        · trivial
      · rename_i hf
        rw [h.leaf n ls hn (by simpa using hf)]
        dsimp only
        split
        · rename_i hz
          simp [PR, h.zero hz n ls hn hv]
        · simp [PR]
    | _ =>
      split
      · rename_i hf
        split
        · rename_i hl
          exact h.leafFlip n ls hn hf (by simpa using hl) c
        · trivial
      · rename_i hf
        simp only [PR, h.leaf n ls hn (by simpa using hf)]
  | draw ls => simp only [PR, h.draw]
  | pred ls e =>
    dsimp only
    cases t.val n <;> simp [PR]
  | stop ls a => exact hp a c hc
  | co ls fn args =>
    dsimp only
    cases hf : Fn.ofName fn with
    | none => trivial
    | some f =>
      cases hj : joint q.l (args.map p) with
      | none => trivial
      | some lab =>
        exact pr_fn (sgn_cases _ _ c) f
          (prs_map args (p · |>.1) (at_ · c) (at' · c) fun a ha => arg_rel hp hj a ha c hc)
  | ein ls args =>
    dsimp only
    cases hj : joint q.l (args.map p) with
    | none => trivial
    | some lab =>
      refine srel_across (P := args.foldl (fun r a => r.mul (p a).1) .even) (fun c' hc' => ?_) c hc
      have key := pr_foldl_mul (sgn_cases (F lab) lab c')
        (prs_map args (p · |>.1) (at_ · c') (at' · c') fun a ha => arg_rel hp hj a ha c' hc')
        (q := .even) (a := 1) (a' := 1) rfl
      simpa only [prodList, List.foldl_map] using key
  | red ls over a b =>
    dsimp only
    cases hv : t.val n with
    | how w =>
      cases w with
      | sum => exact srel_across (hp a) c hc
      | mean => exact pr_div_const (srel_across (hp a) c hc) _
      | max =>
        by_cases he : (p a).1.isEven = true
        · rw [show Parity.map [(p a).1] = .even by simp [Parity.map, he]]
          simp only [PR]
          exact boxMax_box hc (srel_even (lab := (p a).2) (hp a) he)
        · rw [show Parity.map [(p a).1] = .unknown by simp [Parity.map, he]]
          trivial
    | _ => exact pr_zeros _
  | move ls es =>
    rcases es with _ | ⟨⟨a, axes, act⟩, _ | ⟨_, _⟩⟩
    · trivial
    · dsimp only
      split
      · trivial
      rename_i hax
      have hax : ∀ x ∈ axes, x ∈ t.labelsOf a := by simpa using hax
      unfold readAt
      cases hq : t.pull env.ext n a axes act c with
      | none =>
        dsimp only
        split
        · exact pr_zeros _
        · split <;> exact pr_zeros _
      | some r =>
        have hr := hp a r (box_pull hax hq hc)
        dsimp only
        split
        · rename_i hk
          by_cases ho : (p a).1 = .odd
          · have hl : (p a).2 ∉ axes := by simpa [ho] using hk
            simp only [sgn, t.pull_not_mem hq _ hl] at hr ⊢
            exact hr
          · exact pr_relabel ho hr
        · rename_i hk
          have ho : (p a).1 = .odd := (by simpa using hk : _ ∧ _).1
          split
          · rename_i x _
            cases hal : along q (p a).2 x act with
            | none => trivial
            | some lab =>
              simp only [Option.map_some, Option.getD_some]
              have := along_sgn h hn hc hal hq
              rw [← this]
              simpa [ho] using hr
          · trivial
    · trivial
  | _ => trivial

/-- `sliceParities` and `values` built side by side keep every node in its parity's relation on the box. -/
lemma fold_rel (h : t.Flip q F env env') (ho : t.Local env.ext o) (L : List Nat) {ps : Array Signed} {vs vs' : Array (Tensor ℝ)}
    (hsz : ps.size = vs.size ∧ vs'.size = vs.size)
    (hr : ∀ m, SRel (t.Box env.ext) F (ps.getD m (.unknown, q.l)) (vs.getD m fun _ => 0)
      (vs'.getD m fun _ => 0)) :
    ∀ m, SRel (t.Box env.ext) F
      ((L.foldl (fun ps n => ps.push (t.sliceStep q (ps.getD · (.unknown, q.l)) n)) ps).getD m (.unknown, q.l))
      ((L.foldl (fun vs n => vs.push (t.stepWith env o (vs.getD · fun _ => 0) n)) vs).getD m fun _ => 0)
      ((L.foldl (fun vs n => vs.push (t.stepWith env' o (vs.getD · fun _ => 0) n)) vs').getD m fun _ => 0) := by
  induction L generalizing ps vs vs' with
  | nil => exact hr
  | cons n L ih =>
    refine ih ⟨by simp [hsz.1], by simp [hsz.2]⟩ fun m => ?_
    simp only [getD_push, hsz.1, hsz.2]
    split
    · exact step_rel h ho hr n
    · exact hr m

/-- Soundness: the output's parity relates its values before and after the flip, on the box. -/
theorem sliceParity_sound (h : t.Flip q F env env') (ho : t.Local env.ext o) :
    SRel (t.Box env.ext) F (t.sliceParity q) (t.evalWith env o) (t.evalWith env' o) :=
  fold_rel h ho _ ⟨rfl, rfl⟩ (fun _ _ _ => pr_zeros _) t.term.root

/-- Odd along `m`: on the box, the output is negated exactly at the coordinates of `m` that `F m` holds. -/
theorem sliceParity_odd (h : t.Flip q F env env') (hl : t.Local env.ext o) {m : Nat} (ho : t.oddAt q m = true)
    {c : Coord} (hc : t.Box env.ext c) : t.evalWith env' o c = sgn (F m) m c * t.evalWith env o c := by
  have hs := sliceParity_sound h hl c hc
  rwa [show t.sliceParity q = (.odd, m) from beq_iff_eq.1 ho] at hs

/-- What `found` asserts of each carry: its question leaves the output odd along `m`, flips along `m` or a label
    regrouped to `m`, and targets the parameter (not zero, `m` at one axis) or an input axis labelled once by the
    flipped label. -/
lemma mem_found {xs : List Dims} {param pz : Bool} {m : Nat} {e : Option (Nat × Nat)} {q : Ask}
    (hm : (e, q) ∈ t.found xs param pz m) :
    t.oddAt q m = true ∧ (q.dst = none ∧ q.l = m ∨ q.dst = some m) ∧
      (e = none → param = true ∧ t.paramOnce m = true ∧ q.tgt = .param ∧ q.pz = false) ∧
      ∀ i ax, e = some (i, ax) → q.tgt = .input i ∧ q.pz = pz ∧
        ∃ x, xs[i]? = some x ∧ (x[ax]?.map (·.2)) = some q.l ∧ once x q.l = true := by
  have fst : ∀ {qs : List Ask} {r : Ask}, qs.find? (t.oddAt · m) = some r → t.oddAt r m = true ∧ r ∈ qs :=
    fun hf => ⟨by simpa using List.find?_some hf, List.mem_of_find?_eq_some hf⟩
  simp only [found, List.mem_append] at hm
  rcases hm with (hm | hm) | hm
  · split at hm
    · rename_i hpar
      simp only [Bool.and_eq_true] at hpar
      cases hb : List.find? (t.oddAt · m) [{ pz := false, tgt := .param, l := m },
          { pz := false, tgt := .param, l := m, pairs := true }] with
      | none => simp [hb] at hm
      | some r =>
        simp only [hb, Option.map_some, Option.toList_some, List.mem_singleton, Prod.mk.injEq] at hm
        obtain ⟨rfl, rfl⟩ := hm
        obtain ⟨ho, hq⟩ := fst hb
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
        refine ⟨ho, ?_, fun _ => ?_, fun _ _ h => by cases h⟩ <;> rcases hq with rfl | rfl <;> simp [hpar]
    · simp at hm
  · simp only [List.mem_filterMap, Option.bind_eq_some_iff, List.mem_zipIdx_iff_getElem?, Prod.exists] at hm
    obtain ⟨x, i, hx, ax, hax, hc⟩ := hm
    split at hc
    · rename_i hon
      cases hb : List.find? (t.oddAt · m) [{ pz := pz, tgt := .input i, l := m },
          { pz := pz, tgt := .input i, l := m, pairs := true }] with
      | none => simp [hb] at hc
      | some r =>
        simp only [hb, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hc
        obtain ⟨rfl, rfl⟩ := hc
        obtain ⟨ho, hq⟩ := fst hb
        rw [List.findIdx?_eq_some_iff_getElem] at hax
        obtain ⟨hlt, hpa, -⟩ := hax
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
        refine ⟨ho, ?_, nofun, fun i' ax' h => ?_⟩
        · rcases hq with rfl | rfl <;> simp
        · simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          rcases hq with rfl | rfl <;>
            exact ⟨rfl, rfl, x, by simpa using hx, by simp [hlt, beq_iff_eq.1 hpa], hon⟩
    · simp at hc
  · simp only [List.mem_flatMap, List.mem_filterMap, List.mem_zipIdx_iff_getElem?, Prod.exists] at hm
    obtain ⟨x, i, hx, d, l, ax, hax, hc⟩ := hm
    split at hc
    · rename_i hon
      simp only [Bool.and_eq_true, bne_iff_ne, ne_eq] at hon
      cases hb : List.find? (t.oddAt · m) [{ pz := pz, tgt := .input i, l := l, dst := some m }] with
      | none => simp [hb] at hc
      | some r =>
        simp only [hb, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hc
        obtain ⟨rfl, rfl⟩ := hc
        obtain ⟨ho, hq⟩ := fst hb
        simp only [List.mem_singleton] at hq
        subst hq
        refine ⟨ho, Or.inr rfl, nofun, fun i' ax' h => ?_⟩
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact ⟨rfl, rfl, x, by simpa using hx, by simp [hax], hon.2⟩
    · simp at hc

/-- What a slice carry asserts: output axis `k` carries a label `m` once, and a question `mem_found` describes leaves
    the output odd along `m` (`sliceParity_odd`); a pair-closed one sets `k`'s class size 2, a regrouped one marks
    `k` regrouped. -/
theorem mem_carries {xs : List Dims} {y : Dims} {param pz : Bool} {k : Nat} {e : Option (Nat × Nat)}
    (hm : (k, e) ∈ (t.carries xs y param pz).carry) :
    ∃ m q, (y[k]?.map (·.2)) = some m ∧ once y m = true ∧ (e, q) ∈ t.found xs param pz m ∧
      (q.pairs = true → (k, 2) ∈ (t.carries xs y param pz).blocks) ∧
      (q.dst.isSome = true → k ∈ (t.carries xs y param pz).regroup) := by
  simp only [carries, List.mem_flatMap, List.mem_map, List.mem_zipIdx_iff_getElem?, Prod.exists] at hm
  obtain ⟨k', fs, ⟨d, m, k'', hy, hk⟩, e', q, hq, he⟩ := hm
  simp only [Prod.mk.injEq] at hk he
  obtain ⟨rfl, rfl⟩ := hk
  obtain ⟨rfl, rfl⟩ := he
  split at hq
  · rename_i hon
    refine ⟨m, q, by simp [hy], hon, hq, fun hp => ?_, fun hd => ?_⟩
    all_goals simp only [carries, List.mem_filterMap, List.mem_map, List.mem_zipIdx_iff_getElem?, Prod.exists]
    · refine ⟨k'', _, ⟨d, m, k'', hy, rfl⟩, ?_⟩
      have hany : (t.found xs param pz m).any (·.2.pairs) = true := List.any_eq_true.2 ⟨_, hq, hp⟩
      simp only [hon, ↓reduceIte, hany]
    · refine ⟨k'', _, ⟨d, m, k'', hy, rfl⟩, ?_⟩
      have hany : (t.found xs param pz m).any (·.2.dst.isSome) = true := List.any_eq_true.2 ⟨_, hq, hd⟩
      simp only [hon, ↓reduceIte, hany]
  · simp at hq

/-- What a joint carry asserts: output axis `k` carries a label `m` once, and flipping every input (two or more,
    as many as `srcs` lists) along `m` leaves the output odd along `m` (`sliceParity_odd`); each listed input axis
    carries `m` once. -/
theorem mem_joint {xs : List Dims} {y : Dims} {param pz : Bool} {k : Nat} {srcs : List (Nat × Nat)}
    (hm : (k, srcs) ∈ (t.carries xs y param pz).joint) :
    ∃ m, (y[k]?.map (·.2)) = some m ∧ once y m = true ∧ 2 ≤ xs.length ∧
      t.oddAt { pz, tgt := .inputs, l := m } m = true ∧ srcs.length = xs.length ∧
      ∀ s ∈ srcs, ∃ x, xs[s.1]? = some x ∧ (x[s.2]?.map (·.2)) = some m ∧ once x m = true := by
  simp only [carries, List.mem_filterMap, List.mem_zipIdx_iff_getElem?, Prod.exists] at hm
  obtain ⟨d, m, k', hy, hk⟩ := hm
  split at hk
  · rename_i hon
    cases hj : t.jointAt xs pz m with
    | none => simp [hj] at hk
    | some r =>
      simp only [hj, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hk
      obtain ⟨rfl, rfl⟩ := hk
      unfold jointAt at hj
      split at hj
      · cases hj
      rename_i hc
      simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.not_eq_true', not_or, Bool.not_eq_false] at hc
      dsimp only at hj
      split at hj
      · rename_i hl
        cases hj
        refine ⟨m, by simp [hy], hon, by omega, hc.2, by simpa using hl, fun s hs => ?_⟩
        simp only [List.mem_filterMap, List.mem_zipIdx_iff_getElem?, Prod.exists] at hs
        obtain ⟨x, i, hx, hs⟩ := hs
        split at hs
        · rename_i hox
          cases hf : x.findIdx? (·.2 == m) with
          | none => simp [hf] at hs
          | some ax =>
            simp only [hf, Option.map_some, Option.some.injEq] at hs
            subst hs
            rw [List.findIdx?_eq_some_iff_getElem] at hf
            obtain ⟨hlt, hpa, -⟩ := hf
            exact ⟨x, by simpa using hx, by simp [hlt, beq_iff_eq.1 hpa], hox⟩
        · cases hs
      · cases hj
  · cases hk

end Valued

end TensorEngine.Core.Term
