/- Soundness of the slice parity (`Core/SliceParity.lean`) against `Core/TermEval`'s value over ℝ: flipping the sign
   of a set `S` of label `l`'s coordinates of the flip target (`Flip`: an op input's node reads, or every parameter
   leaf's) leaves each node's value in the relation its parity names (`sliceParity_sound`): an `odd` output is negated
   exactly where its `l` coordinate is in `S` and unchanged elsewhere (`sliceParity_odd`), the property a slice carry
   (`Core/Slices.lean`'s `step`) reads. -/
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

/-- What a parity says of a node's value and its flipped value. -/
def SRel (S : Nat → Bool) (l : Nat) (P : Parity) (v v' : Tensor ℝ) : Prop := ∀ c, PR (sgn S l c) P (v c) (v' c)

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
      simpa [Fn.apply, tanhAct] using pr_odd_fn Real.tanh_neg hs ha
    · obtain ⟨x, x', rfl, rfl, ha⟩ := prs_one h
      simpa [Fn.apply] using pr_odd_fn Real.sin_neg hs ha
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


namespace Valued

variable (t : Valued)

/-- `env'` is `env` with the flip target's reads negated at label `l`'s coordinates in `S` (where the node has `l`;
    a target node without `l` reads anything), every other input, leaf and draw kept; parameter leaves zero where
    `pz` (at init, for a parameter that starts at zero). -/
structure Flip (pz : Bool) (tgt : Option Nat) (l : Nat) (S : Nat → Bool) (env env' : Env ℝ) : Prop where
  ext : env'.ext = env.ext
  draw : env'.draw = env.draw
  input : ∀ n i ls, t.nd n = .input i ls → t.flipped tgt n = false → env'.input i = env.input i
  inputFlip : ∀ n i ls, t.nd n = .input i ls → t.flipped tgt n = true → l ∈ ls →
    ∀ c, env'.input i (ls.map c) = sgn S l c * env.input i (ls.map c)
  leaf : ∀ n ls, t.nd n = .leaf ls → t.flipped tgt n = false → env'.leaf n = env.leaf n
  zero : pz = true → ∀ n ls, t.nd n = .leaf ls → t.val n = .param → env.leaf n = fun _ => 0
  leafFlip : ∀ n ls, t.nd n = .leaf ls → t.flipped tgt n = true → l ∈ ls →
    ∀ c, env'.leaf n (ls.map c) = sgn S l c * env.leaf n (ls.map c)

variable {t} {pz : Bool} {tgt : Option Nat} {l : Nat} {S : Nat → Bool} {env env' : Env ℝ}

lemma sgn_reads : Reads (sgn S l) (· = l) := fun c c' h => by unfold sgn; rw [h l rfl]

lemma srel_eq {P : Parity} {g g' : Tensor ℝ} (hg : SRel S l P g g') (hP : P.isEven = true) : g' = g :=
  funext fun c => pr_even hP (hg c)

lemma srel_across {ls : List Nat} {P : Parity} {g g' : Tensor ℝ} (hg : SRel S l P g g') (e : Nat → Nat) :
    SRel S l (across l ls P) (boxSum e ls g) (boxSum e ls g') := by
  intro c
  unfold across
  split
  · unfold Parity.map
    split
    · rename_i he
      simp only [List.all_cons, List.all_nil, Bool.and_true] at he
      simp only [PR, srel_eq hg he]
    · trivial
  · rename_i hl
    have hls : ∀ m ∈ ls, ¬ m = l := fun m hm e => hl (by simpa [e] using hm)
    cases P with
    | zero =>
      have h0 : g = fun _ => 0 := funext fun c => (hg c).1
      have h0' : g' = fun _ => 0 := funext fun c => (hg c).2
      simp only [PR, h0, h0', boxSum_zero, and_self]
    | even => simp only [PR, srel_eq hg rfl]
    | odd =>
      have h1 : g' = fun c => sgn S l c * g c := funext fun c => hg c
      simp only [PR, h1]
      exact (boxSum_mul_left e ls sgn_reads hls g c).symm
    | unknown => trivial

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

/-- One node: its parity relates its values under `env` and `env'`, given its operands' do. -/
lemma step_rel (h : t.Flip pz tgt l S env env') {p : Nat → Parity} {at_ at' : Nat → Tensor ℝ}
    (hp : ∀ m, SRel S l (p m) (at_ m) (at' m)) (n : Nat) :
    SRel S l (t.sliceStep pz tgt l p n) (t.step env at_ n) (t.step env' at' n) := by
  intro c
  have hs := sgn_cases S l c
  unfold sliceStep
  split
  · trivial
  unfold step
  rw [h.ext]
  cases hn : t.nd n with
  | input i ls =>
    simp only []
    split
    · rename_i hf
      split
      · rename_i hl
        exact h.inputFlip n i ls hn hf (by simpa using hl) c
      · trivial
    · rename_i hf
      simp only [PR, h.input n i ls hn (by simpa using hf)]
  | leaf ls =>
    simp only []
    cases hv : t.val n with
    | lit q =>
      have hnf : t.flipped tgt n = false := by
        unfold flipped
        rw [hn]
        cases tgt <;> first | rfl | (simp only [hv]; rfl)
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
    simp only []
    cases t.val n <;> simp [PR]
  | stop ls a => exact hp a c
  | co ls fn args =>
    simp only []
    cases hf : Fn.ofName fn with
    | none => trivial
    | some f => exact pr_fn hs f (prs_map args p (at_ · c) (at' · c) fun a _ => hp a c)
  | ein ls args =>
    simp only []
    refine srel_across (fun c' => ?_) _ c
    have key := pr_foldl_mul (sgn_cases S l c') (prs_map args p (at_ · c') (at' · c') fun a _ => hp a c')
      (q := .even) (a := 1) (a' := 1) rfl
    simpa only [prodList, List.foldl_map] using key
  | red ls over a b =>
    simp only []
    cases hv : t.val n with
    | how w =>
      cases w with
      | sum => exact srel_across (hp a) _ c
      | mean => exact pr_div_const (srel_across (hp a) _ c) _
      | max =>
        by_cases he : (p a).isEven = true
        · rw [show Parity.map [p a] = .even by simp [Parity.map, he]]
          simp only [PR, srel_eq (hp a) he]
        · rw [show Parity.map [p a] = .unknown by simp [Parity.map, he]]
          trivial
    | _ => exact pr_zeros _
  | move ls es =>
    rcases es with _ | ⟨⟨a, axes, act⟩, _ | ⟨_, _⟩⟩
    · trivial
    · simp only []
      split
      · trivial
      · rename_i hl
        unfold readAt
        cases hq : t.pull env.ext n a axes act c with
        | none => exact pr_zeros _
        | some q =>
          have hql : q l = c l := t.pull_not_mem hq l (by simpa using hl)
          have := hp a q
          simp only [sgn, hql] at this ⊢
          exact this
    · trivial
  | _ => trivial

lemma getD_push {β : Type} (a : Array β) (x d : β) (m : Nat) :
    (a.push x).getD m d = if m = a.size then x else a.getD m d := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_push]
  split <;> rfl

/-- `sliceParities` and `values` built side by side keep every node in its parity's relation. -/
lemma fold_rel (h : t.Flip pz tgt l S env env') (L : List Nat) {ps : Array Parity} {vs vs' : Array (Tensor ℝ)}
    (hsz : ps.size = vs.size ∧ vs'.size = vs.size)
    (hr : ∀ m, SRel S l (ps.getD m .unknown) (vs.getD m fun _ => 0) (vs'.getD m fun _ => 0)) :
    ∀ m, SRel S l
      ((L.foldl (fun ps n => ps.push (t.sliceStep pz tgt l (ps.getD · .unknown) n)) ps).getD m .unknown)
      ((L.foldl (fun vs n => vs.push (t.step env (vs.getD · fun _ => 0) n)) vs).getD m fun _ => 0)
      ((L.foldl (fun vs n => vs.push (t.step env' (vs.getD · fun _ => 0) n)) vs').getD m fun _ => 0) := by
  induction L generalizing ps vs vs' with
  | nil => exact hr
  | cons n L ih =>
    refine ih ⟨by simp [hsz.1], by simp [hsz.2]⟩ fun m => ?_
    simp only [getD_push, hsz.1, hsz.2]
    split
    · exact step_rel h hr n
    · exact hr m

/-- Soundness: the output's parity relates its values before and after the flip. -/
theorem sliceParity_sound (h : t.Flip pz tgt l S env env') :
    SRel S l (t.sliceParity pz tgt l) (t.eval env) (t.eval env') :=
  fold_rel h _ ⟨rfl, rfl⟩ (fun _ c => pr_zeros (s := sgn S l c) _) t.term.root

/-- An `odd` output is negated exactly at the flipped coordinates of `l`, unchanged elsewhere. -/
theorem sliceParity_odd (h : t.Flip pz tgt l S env env') (ho : t.sliceParity pz tgt l = .odd) (c : Coord) :
    t.eval env' c = sgn S l c * t.eval env c := by
  have := sliceParity_sound h c
  rwa [ho] at this

/-- What a slice carry asserts: output axis `k` and the flipped axis carry one label `l` once each, and the output
    is odd (`sliceParity_odd`) under a flip of that input (`some (i, ax)`) or the parameter (`none`) along `l`. -/
theorem mem_carries {xs : List Dims} {y : Dims} {param : Bool} {k : Nat} {e : Option (Nat × Nat)}
    (hm : (k, e) ∈ t.carries xs y param pz) :
    ∃ l, (y[k]?.map (·.2)) = some l ∧ once y l ∧ (e = none → param ∧ t.sliceParity false none l = .odd) ∧
      ∀ i ax, e = some (i, ax) → ∃ x, xs[i]? = some x ∧ (x[ax]?.map (·.2)) = some l ∧ once x l ∧
        t.sliceParity pz (some i) l = .odd := by
  simp only [carries, List.mem_flatMap, List.mem_zipIdx_iff_getElem?] at hm
  obtain ⟨⟨⟨d, l⟩, k'⟩, hy, hk⟩ := hm
  simp only [Bool.not_eq_true'] at hk
  split at hk
  · simp at hk
  rename_i ho
  have hl : (y[k']?.map (·.2)) = some l := by simp [hy]
  rcases List.mem_append.1 hk with hk | hk
  · split at hk
    · rename_i hp
      simp only [List.mem_singleton, Prod.mk.injEq] at hk
      obtain ⟨rfl, rfl⟩ := hk
      simp only [Bool.and_eq_true, beq_iff_eq] at hp
      exact ⟨l, hl, by simpa using ho, fun _ => hp, fun i ax h => by cases h⟩
    · simp at hk
  · simp only [List.mem_filterMap, Option.bind_eq_some_iff, List.mem_zipIdx_iff_getElem?, Prod.exists] at hk
    obtain ⟨x, i, hx, ax, hax, hc⟩ := hk
    split at hc
    · rename_i hp
      simp only [Option.some.injEq, Prod.mk.injEq] at hc
      obtain ⟨rfl, rfl⟩ := hc
      simp only [Bool.and_eq_true, beq_iff_eq] at hp
      rw [List.findIdx?_eq_some_iff_getElem] at hax
      obtain ⟨hlt, hpa, -⟩ := hax
      refine ⟨l, hl, by simpa using ho, nofun, fun i' ax' h => ?_⟩
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨x, by simpa using hx, by simp [hlt, beq_iff_eq.1 hpa], hp.1, hp.2⟩
    · simp at hc

end Valued

end TensorEngine.Core.Term
