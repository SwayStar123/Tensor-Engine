/- The width body is extent-independent in value and VJP (`compile_slices`): at a successful compile, no body op's value or
   input VJP reads the extent of a batch or position label that is not a literal singleton, so setting it to any number
   of examples or positions leaves them as at extent 1, where `compile_sound` runs the passes. The term law
   (`Unsummed`: the label is in no forward sum and no reverse broadcast into a tracked operand) gives the values
   (`values_ext`) and, through the reverse sweep, every input's cotangent (`vjpInput_ext`); `PositionLocal` and the
   compiled node kinds (`bodyNode`) give the law. -/
import TensorEngine.Proofs.Core.NetsorTermPasses

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor Node Fn labelOf boxSum boxMax)

/-- `env` with label `l` at extent `T`. -/
def withExt (env : Env ℝ) (l T : Nat) : Env ℝ := { env with ext := Function.update env.ext l T }

theorem withExt_ne {env : Env ℝ} {l T m : Nat} (h : m ≠ l) : (withExt env l T).ext m = env.ext m :=
  Function.update_of_ne h _ _

theorem boxSum_ext {e e' : Nat → Nat} :
    ∀ (ls : List Nat), (∀ m ∈ ls, e m = e' m) → ∀ (f : Tensor ℝ) (c : Coord), boxSum e ls f c = boxSum e' ls f c
  | [], _, _, _ => rfl
  | m :: ls, h, f, c => by
    rw [Term.boxSum_cons, Term.boxSum_cons, h m List.mem_cons_self]
    exact Finset.sum_congr rfl fun k _ =>
      boxSum_ext ls (fun m' hm' => h m' (List.mem_cons_of_mem _ hm')) f _

theorem boxMax_ext {e e' : Nat → Nat} :
    ∀ (ls : List Nat), (∀ m ∈ ls, e m = e' m) → ∀ (f : Tensor ℝ) (c : Coord), boxMax e ls f c = boxMax e' ls f c
  | [], _, _, _ => rfl
  | m :: ls, h, f, c => by
    rw [Term.boxMax_cons, Term.boxMax_cons, h m List.mem_cons_self]
    have ih := boxMax_ext ls (fun m' hm' => h m' (List.mem_cons_of_mem _ hm')) f
    simp only [ih]

variable (t : Valued) (l : Nat)

/-- Node `a` carries a cotangent other nodes read: no leaf and no sum of a literal leaf (`SingletonScatter`'s
    exceptions, which send only to a leaf). -/
def Tracked (a : Nat) : Prop :=
  (∀ ls, t.nd a ≠ .leaf ls) ∧ ¬ ∃ over b k ls q, t.nd a = .red [] over b k ∧ t.nd b = .leaf ls ∧ t.val b = .lit q

/-- Every node is a compiled kind and label `l` is in no forward sum, and in no reverse broadcast into a tracked
    operand. -/
def Unsummed : Prop :=
  ∀ k < t.term.nodes.size, match t.nd k with
  | .input .. | .leaf _ | .stop .. => True
  | .red _ over .. => l ∉ over
  | .ein ls args => l ∉ t.summed ls args ∧ ∀ a ∈ args, Tracked t a → l ∈ ls → l ∈ t.labelsOf a
  | .co ls _ args => ∀ a ∈ args, Tracked t a → l ∈ ls → l ∈ t.labelsOf a
  | _ => False

variable {t l}

theorem tracked_of {n : Nat} (h : ∀ ls, t.nd n ≠ .leaf ls) (h' : ∀ ls over b k, t.nd n ≠ .red ls over b k) :
    Tracked t n :=
  ⟨h, fun ⟨_, _, _, _, _, he, _⟩ => h' _ _ _ _ he⟩

theorem step_ext (hU : Unsummed t l) {n : Nat} (hn : n < t.term.nodes.size) (env : Env ℝ) (T : Nat)
    (f : Nat → Tensor ℝ) : t.step (withExt env l T) f n = t.step env f n := by
  have h := hU n hn
  revert h
  unfold Valued.step
  cases t.nd n <;> intro h <;> simp only at h
  case ein ls args =>
    funext c
    exact boxSum_ext _ (fun m hm => withExt_ne (ne_of_mem_of_not_mem hm h.1)) _ c
  case red ls over a s =>
    have he : ∀ m ∈ over, (withExt env l T).ext m = env.ext m := fun m hm => withExt_ne (ne_of_mem_of_not_mem hm h)
    have hc : Valued.count (withExt env l T).ext over = Valued.count env.ext over := by
      simp only [Valued.count, List.map_congr_left he]
    dsimp only
    cases t.val n
    case how w => cases w <;> dsimp only <;> funext c <;> simp only [boxSum_ext _ he, boxMax_ext _ he, hc]
    all_goals rfl
  all_goals rfl

theorem values_ext (hU : Unsummed t l) (env : Env ℝ) (T : Nat) : t.values (withExt env l T) = t.values env := by
  unfold Valued.values Valued.valuesWith
  exact List.foldl_ext _ _ _ fun vs n hn => by
    simp only [step_ext hU (List.mem_range.1 hn)]

theorem v_ext (hU : Unsummed t l) (env : Env ℝ) (T : Nat) : t.v (withExt env l T) = t.v env := by
  funext k
  simp only [Valued.v, values_ext hU]

/-- Two contributions to the same operand, equal where it is tracked. -/
def Agree (t : Valued) (x x' : Nat × Tensor ℝ) : Prop := x.1 = x'.1 ∧ (Tracked t x.1 → x.2 = x'.2)

/-- Two sweep states of equal size, equal at every tracked node. -/
def SweepRel (t : Valued) (cs cs' : Array (Tensor ℝ)) : Prop :=
  cs.size = cs'.size ∧ ∀ j, Tracked t j → cs.getD j (fun _ => 0) = cs'.getD j fun _ => 0

theorem fold_rel {L L' : List (Nat × Tensor ℝ)} (hL : List.Forall₂ (Agree t) L L') :
    ∀ {a b : Array (Tensor ℝ)}, SweepRel t a b →
      SweepRel t (L.foldl (fun cs (x : Nat × Tensor ℝ) => Valued.addAt cs x.1 x.2) a)
        (L'.foldl (fun cs (x : Nat × Tensor ℝ) => Valued.addAt cs x.1 x.2) b) := by
  induction hL with
  | nil => exact fun h => h
  | cons hx _ ih =>
    intro a b h
    simp only [List.foldl_cons]
    refine ih ⟨by rw [Valued.addAt_size, Valued.addAt_size, h.1], fun j hj => ?_⟩
    rw [Valued.addAt_getD, Valued.addAt_getD, ← hx.1, ← h.1]
    split_ifs with hc
    · rw [h.2 j hj, hx.2 (hc.1 ▸ hj)]
    · exact h.2 j hj

theorem forall₂_map {α : Type} (L : List α) {F F' : α → Nat × Tensor ℝ} (h : ∀ x ∈ L, Agree t (F x) (F' x)) :
    List.Forall₂ (Agree t) (L.map F) (L.map F') := by
  induction L with
  | nil => exact .nil
  | cons x L ih => exact .cons (h x List.mem_cons_self) (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

theorem not_mem_scatter {ls : List Nat} {a : Nat} (hl : l ∈ ls → l ∈ t.labelsOf a) :
    l ∉ ls.filter fun m => !(t.labelsOf a).contains m := by
  intro hm
  obtain ⟨hm, hn⟩ := List.mem_filter.1 hm
  simp [hl hm] at hn

theorem send_agree (hU : Unsummed t l) {n : Nat} (hn : n < t.term.nodes.size) (env : Env ℝ) (T : Nat)
    {d d' : Tensor ℝ} (hd : Tracked t n → d = d') :
    List.Forall₂ (Agree t) (t.send (withExt env l T) (t.v env) n d) (t.send env (t.v env) n d') := by
  have h := hU n hn
  revert h
  unfold Valued.send
  cases hk : t.nd n <;> intro h <;> simp only at h
  case ein ls args =>
    obtain rfl := hd (tracked_of (fun _ he => by simp [hk] at he) fun _ _ _ _ he => by simp [hk] at he)
    refine forall₂_map _ fun ⟨a, os⟩ hx => ⟨rfl, fun ha => ?_⟩
    have ha' := (Valued.mem_leaveOut hx).1
    funext c
    exact boxSum_ext _ (fun m hm => withExt_ne (ne_of_mem_of_not_mem hm (not_mem_scatter
      fun hm' => (List.mem_append.1 hm').elim (h.2 a ha' ha) fun hs => absurd hs h.1))) _ c
  case co ls fn args =>
    obtain rfl := hd (tracked_of (fun _ he => by simp [hk] at he) fun _ _ _ _ he => by simp [hk] at he)
    dsimp only
    cases Fn.ofName fn with
    | none => exact .nil
    | some f =>
      refine forall₂_map _ fun ⟨a, k⟩ hx => ⟨rfl, fun ha => ?_⟩
      have ha' := List.fst_mem_of_mem_zipIdx hx
      funext c
      exact boxSum_ext _ (fun m hm => withExt_ne (ne_of_mem_of_not_mem hm (not_mem_scatter (h a ha' ha)))) _ c
  case red ls over a s =>
    have he : ∀ m ∈ over, (withExt env l T).ext m = env.ext m := fun m hm => withExt_ne (ne_of_mem_of_not_mem hm h)
    have hlead : Tracked t a → d = d' := by
      intro ha
      refine hd ⟨fun _ he => by simp [hk] at he, fun ⟨_, _, _, ls', _, he, hb, _⟩ => ?_⟩
      simp only [hk, Node.red.injEq] at he
      obtain ⟨-, -, rfl, -⟩ := he
      exact ha.1 ls' hb
    have hc : Valued.count (withExt env l T).ext over = Valued.count env.ext over := by
      simp only [Valued.count, List.map_congr_left he]
    dsimp only
    cases t.val n
    case how w =>
      cases w <;> dsimp only <;> refine .cons ⟨rfl, fun ha => ?_⟩ .nil <;> obtain rfl := hlead ha <;>
        simp only [hc, boxSum_ext _ he]
    all_goals exact .nil
  all_goals exact .nil

theorem foldr_range_rel {β : Type} (R : β → β → Prop) (G G' : Nat → β → β) (i i' : β) (N : Nat)
    (h0 : R i i') (hs : ∀ n < N, ∀ a b, R a b → R (G n a) (G' n b)) :
    R ((List.range N).foldr G i) ((List.range N).foldr G' i') := by
  have hpair : ∀ L : List Nat, L.foldr (fun n (x : β × β) => (G n x.1, G' n x.2)) (i, i') =
      (L.foldr G i, L.foldr G' i') := by
    intro L
    induction L with
    | nil => rfl
    | cons n L ih => simp only [List.foldr_cons, ih]
  have := Term.foldr_range_inv (fun _ (x : β × β) => R x.1 x.2) (fun n x => (G n x.1, G' n x.2)) (i, i') N h0
    fun n hn x hx => hs n hn _ _ hx
  rw [hpair] at this
  exact this

theorem cotangents_ext (hU : Unsummed t l) (env : Env ℝ) (T : Nat) (dy : Tensor ℝ) {j : Nat} (hj : Tracked t j) :
    (t.cotangents (withExt env l T) dy).getD j (fun _ => 0) = (t.cotangents env dy).getD j fun _ => 0 := by
  let G := fun (e : Env ℝ) (n : Nat) (cs : Array (Tensor ℝ)) =>
    (t.send e (t.v env) n (cs.getD n fun _ => 0)).foldl (fun cs (x : Nat × Tensor ℝ) => Valued.addAt cs x.1 x.2) cs
  let init := (Array.replicate t.term.nodes.size fun _ => (0 : ℝ)).set! t.term.root dy
  have key := foldr_range_rel (SweepRel t) (G (withExt env l T)) (G env) init init t.term.nodes.size
    ⟨rfl, fun _ _ => rfl⟩ fun n hn a b hab => fold_rel (send_agree hU hn env T fun hn' => hab.2 n hn') hab
  have hc : ∀ e : Env ℝ, t.v e = t.v env → t.cotangents e dy = (List.range t.term.nodes.size).foldr (G e) init := by
    intro e he
    show (List.range t.term.nodes.size).foldr (fun n cs => (t.send e (t.v e) n (cs.getD n fun _ => 0)).foldl
      (fun cs (x : Nat × Tensor ℝ) => Valued.addAt cs x.1 x.2) cs) init = _
    rw [he]
  rw [hc _ (v_ext hU env T), hc env rfl]
  exact key.2 j hj

theorem vjpInput_ext (hU : Unsummed t l) (env : Env ℝ) (T : Nat) (dy : Tensor ℝ) (i : Nat) (xs : List Nat) :
    t.vjpInput (withExt env l T) dy i xs = t.vjpInput env dy i xs := by
  unfold Valued.vjpInput
  refine List.foldl_ext _ _ _ fun acc m _ => ?_
  try dsimp only
  cases hk : t.nd m
  case input j ls =>
    dsimp only
    split_ifs
    · rw [cotangents_ext hU env T dy (tracked_of (fun _ he => by simp [hk] at he)
        fun _ _ _ _ he => by simp [hk] at he)]
    · rfl
  all_goals rfl

/-- `PositionLocal` with compiled node kinds is `Unsummed` at every batch or position label that is not a literal
    singleton. -/
theorem unsummed_of (hP : PositionLocal t) (hb : ∀ k < t.term.nodes.size, bodyNode (t.nd k) = true)
    (hs : (labelOf t.term l).sort = .batch ∨ (labelOf t.term l).sort = .position)
    (h1 : (labelOf t.term l).extent ≠ .lit 1) : Unsummed t l := by
  intro k hk
  have hP := hP k hk
  have hb := hb k hk
  revert hP hb
  have hsc : ∀ {ls args}, SingletonScatter t ls args → ∀ a ∈ args, Tracked t a → l ∈ ls → l ∈ t.labelsOf a := by
    intro ls args hS a ha htr hl
    by_contra hn
    rcases hS a ha htr.1 with hr | hS
    · exact htr.2 hr
    · exact h1 (hS l (List.mem_filter.2 ⟨hl, by simpa using hn⟩) hs)
  cases t.nd k <;> intro hP hb <;> simp only [bodyNode] at hb hP ⊢
  case red ls over a b => exact fun hl => h1 (hP l hl hs)
  case ein ls args =>
    exact ⟨fun hl => h1 (hP.1 l hl hs), fun a ha htr hl => hsc hP.2 a ha htr (List.mem_append_left _ hl)⟩
  case co ls fn args => exact hsc hP
  all_goals trivial

theorem foldlM_each {ε α β : Type} (step : β → α → Except ε β) :
    ∀ {l : List α} {b F : β}, l.foldlM step b = .ok F → ∀ x ∈ l, ∃ b b', step b x = .ok b'
  | [], _, _, _, x, hx => absurd hx List.not_mem_nil
  | y :: rest, b, F, h, x, hx => by
    rw [List.foldlM_cons, Time.bind_ok] at h
    obtain ⟨b', h1, h2⟩ := h
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨b, b', h1⟩
    · exact foldlM_each step h2 x hx

theorem node_body {c : Cert} {g : GOp} {D : String} {p : Prog} {fw : Wires} {pre : Array Cls} {k : Nat}
    {cl : Cls} (h : (ctxOf c g t D).node (Entries.lookup p) fw pre k = .ok cl) : bodyNode (t.nd k) = true := by
  unfold Ctx.node at h
  cases hk : t.nd k <;> simp only [bodyNode] <;> simp only [hk] at h <;> refuse h

/-- Every node of a compiled width-body op is a compiled kind: `Ctx.node` accepts it, or the op is the readout's
    bias (`Valued.addsLeaf`). -/
theorem compile_bodyNodes {c : Cert} {p : Prog} (hc : compile c = .ok p) {g : GOp}
    (hg : g ∈ (inputCut c).body.ops) (ht : termOf g = some t) :
    ∀ k < t.term.nodes.size, bodyNode (t.nd k) = true := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, D, f, bw, -, hp, -⟩ := compile_spec hc
  obtain ⟨-, -, -, -, hf, -⟩ := passes_ok hp
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hg
  obtain ⟨b, b', hstep⟩ := foldlM_each _ hf (g, j) (List.mem_zipIdx_iff_getElem?.2 hj)
  rcases (fwdOp_ok hstep).2.2 with ⟨_, _, _, _, -, hadd, -⟩ | ⟨t', cs, ht', -, -, hcs, -⟩
  · rw [ht, Option.any_some] at hadd
    simp only [Valued.addsLeaf, Bool.and_eq_true, List.all_eq_true, List.mem_range] at hadd
    exact hadd.1.2
  · cases Option.some.inj (ht'.symm.trans ht)
    obtain ⟨-, hnode⟩ := foldlM_push_ok _ default hcs
    intro k hk
    obtain ⟨_, -, -, hk'⟩ := hnode k hk
    exact node_body hk'

/-- **Slices.** At a successful compile, a width-body op's value and every input's VJP, in any environment, do not
    change when a batch or position label that is not a literal singleton is set to any extent `T`: in particular they
    are those at extent 1, where `compile_sound` runs the passes. -/
theorem compile_slices {c : Cert} {p : Prog} (hc : compile c = .ok p) {g : GOp}
    (hg : g ∈ (inputCut c).body.ops) (ht : termOf g = some t)
    (hs : (labelOf t.term l).sort = .batch ∨ (labelOf t.term l).sort = .position)
    (h1 : (labelOf t.term l).extent ≠ .lit 1) (env : Env ℝ) (T : Nat) :
    t.eval (withExt env l T) = t.eval env ∧
      ∀ dy i xs, t.vjpInput (withExt env l T) dy i xs = t.vjpInput env dy i xs := by
  obtain ⟨-, -, hl⟩ := compile_positionLocal hc
  have hU := unsummed_of (hl g hg t ht) (compile_bodyNodes hc hg ht) hs h1
  refine ⟨?_, vjpInput_ext hU env T⟩
  unfold Valued.eval
  rw [values_ext hU]

end TensorEngine.Core.Netsor
