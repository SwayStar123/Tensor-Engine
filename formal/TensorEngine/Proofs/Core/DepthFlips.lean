/- The depth decision on an unrolled block. A flip is constructed from single-copy symmetries
   of the initial draws, not assumed for any tensor computed by the graph. -/
import TensorEngine.Proofs.Core.DepthLayer
import TensorEngine.Proofs.Core.DepthTieClaims

noncomputable section

namespace TensorEngine.Core.DepthTie

open Dependence Slices MeasureTheory

variable {ns : List Node} {cs : List Carry} {j : Nat} {n : Node} {c : Carry}

/-- The scheduled stream block, split at update `j`. -/
structure Block (ns : List Node) (cs : List Carry) (j : Nat) (n : Node) (c : Carry) where
  pre : List Nat
  post : List Nat
  k : Nat
  node : ns[j]? = some n
  stream : carryOf cs n = some c
  link : cs[k]? = some c
  order : (pre ++ j :: post).map (fun i => ns[i]?.map (·.out)) = c.block.map some
  ready : ∀ t ∈ n.ins, Ready ns cs c pre t

variable (B : Block ns cs j n c)

/-- The graph data at one outcome. Op functions close over noise, factors and layer-specific buffers. -/
structure Sample where
  θ : Params
  f : Nat → Nat → Op
  initial : State

/-- The state after each successive pass through the block and its carry. -/
def start (x : Sample) : Nat → State
  | 0 => x.initial
  | m + 1 => run ns cs x.f x.θ (layer ns cs x.f m (B.pre ++ j :: B.post) x.θ (start x m)) (.carry B.k)

def slots (x : Sample) (m : Nat) : List Value := inputs ns cs x.f m B.pre n x.θ (start B x m)

/-- The residual branch at an entry: sum the write slots, excluding the stream input. -/
def branch (a : List Nat) (x : Sample) (m : Nat) : ℝ :=
  ((writes ns c n).map fun i => (slots B x m).getD i 0 a).sum

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {X : Ω → Sample} {L : Nat}

/-- A change to parameters only: buffers, input data and op noise are held fixed. -/
def Changes (X : Ω → Sample) (l : Nat) (ps : List String) (σ : Ω → Ω) : Prop :=
  ∀ ω, X (σ ω) = { X ω with θ := twist (X ω).θ l ps }

/-- The sampling contract for `stream ... own`: individual local draws have commuting sign
    symmetries at each layer. The engine samples the draws independently of buffers, op noise and x0,
    which the flips hold fixed. `Fresh` needs only this joint sign symmetry, not full independence. -/
def Fresh (ns : List Node) (c : Carry) (μ : Measure Ω) (X : Ω → Sample) (L : Nat) : Prop :=
  ∀ l : Fin L, ∃ flip : String → Ω → Ω,
    (∀ p q, Function.Commute (flip p) (flip q)) ∧
    ∀ p ∈ c.own, Drawn ns p → MeasurePreserving (flip p) μ μ ∧ Function.Involutive (flip p) ∧
      Changes X l [p] (flip p)

/-- On the draw space itself, with arbitrary side data, it suffices to give the single-copy
    symmetry of the joint law. The transformations commute and are involutions by construction. -/
theorem fresh_of_symmetric {D : Type*} [MeasurableSpace D] (μ : Measure (Params × D))
    (f : D → Nat → Nat → Op) (s : D → State)
    (sym : ∀ l : Fin L, ∀ p ∈ c.own, Drawn ns p →
      μ.map (fun x => (twist x.1 l [p], x.2)) = μ) :
    Fresh ns c μ (fun x => ⟨x.1, f x.2, s x.2⟩) L := by
  intro l
  let flip := fun (p : String) (x : Params × D) => (twist x.1 l [p], x.2)
  refine ⟨flip, fun p q x => ?_, fun p hp hd => ⟨⟨?_, sym l p hp hd⟩, ?_, fun _ => rfl⟩⟩
  · refine Prod.ext ?_ rfl
    funext r m
    simp only [flip, twist]
    split_ifs <;> rfl
  · apply Measurable.prodMk _ measurable_snd
    refine Measurable.of_eval fun q => Measurable.of_eval fun m =>
      Measurable.of_eval fun a => ?_
    have h : Measurable fun x : Params × D => x.1 q m a :=
      (measurable_pi_apply _).comp ((measurable_pi_apply _).comp ((measurable_pi_apply _).comp measurable_fst))
    simp only [twist]
    split <;> first | exact h | exact h.neg
  · intro x
    refine Prod.ext ?_ rfl
    funext q m
    simp only [flip, twist]
    split <;> simp

private theorem simultaneous (fresh : Fresh ns c μ X L) (l : Fin L) {ps : List String}
    (good : ∀ p ∈ ps, p ∈ c.own ∧ Drawn ns p) :
    ∃ σ, MeasurePreserving σ μ μ ∧ Function.Involutive σ ∧ Changes X l ps σ := by
  obtain ⟨flip, commute, single⟩ := fresh l
  suffices ∀ qs : List String, qs.Nodup → (∀ p ∈ qs, p ∈ c.own ∧ Drawn ns p) →
      ∃ σ, MeasurePreserving σ μ μ ∧ Function.Involutive σ ∧ Changes X l qs σ ∧
        ∀ p, Function.Commute (flip p) σ by
    obtain ⟨σ, mp, inv, change, _⟩ := this ps.dedup (List.nodup_dedup _) (by simpa)
    refine ⟨σ, mp, inv, fun ω => ?_⟩
    have eq : twist (X ω).θ l ps.dedup = twist (X ω).θ l ps := by
      funext q m
      simp [twist]
    rw [change ω, eq]
  intro qs nd g
  induction qs with
  | nil =>
    exact ⟨id, MeasurePreserving.id μ, fun _ => rfl, fun ω => by simp [twist_nil], fun _ _ => rfl⟩
  | cons p qs ih =>
    obtain ⟨absent, nd⟩ := List.nodup_cons.mp nd
    obtain ⟨σ, mp, inv, change, comm⟩ := ih nd (fun q hq => g q (List.mem_cons_of_mem _ hq))
    obtain ⟨own, draw⟩ := g p List.mem_cons_self
    obtain ⟨mp', inv', change'⟩ := single p own draw
    refine ⟨flip p ∘ σ, mp'.comp mp, ?_, ?_, fun q ω => ?_⟩
    · intro ω
      simp only [Function.comp_apply, ← comm p (σ ω), inv ω, inv' ω]
    · intro ω
      have eq : twist (twist (X ω).θ l qs) l [p] = twist (X ω).θ l (p :: qs) := by
        funext q m
        by_cases he : q = p <;> simp [twist, he, absent]
      simp only [Function.comp_apply, change' (σ ω), change ω, eq]
    · simp only [Function.comp_apply, commute q p (σ ω), comm q ω]

private theorem layer_earlier {θ : Params} {f : Nat → Nat → Op} {l m : Nat} (hm : m < l)
    (ids : List Nat) (ps : List String) (s : State) :
    layer ns cs f m ids (twist θ l ps) s = layer ns cs f m ids θ s := by
  induction ids generalizing s with
  | nil => rfl
  | cons i ids ih =>
    have eq : run ns cs f (twist θ l ps) s (.op i m) = run ns cs f θ s (.op i m) := by
      simp [run, twist, hm.ne]
    simp only [layer, List.map_cons, exec, List.foldl_cons, eq]
    exact ih _

private theorem start_fixed (x : Sample) {m l : Nat} (hm : m ≤ l) (ps : List String) :
    start B { x with θ := twist x.θ l ps } m = start B x m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    simp only [start, ih (by omega), layer_earlier (show m < l by omega)]
    rfl

/-- One involution negates all the write tensors, fixes the stream slot and preserves every
    intermediate state in every earlier layer. -/
theorem decide_involution (h : (decide ns cs)[j]? = some true) (bound : ∀ ω, Bound ns (X ω).f)
    (fresh : Fresh ns c μ X L) (l : Fin L) :
    ∃ σ, MeasurePreserving σ μ μ ∧ Function.Involutive σ ∧
      (∀ ω i, (slots B (X (σ ω)) l).getD i 0 =
        if i ∈ writes ns c n then -(slots B (X ω) l).getD i 0 else (slots B (X ω) l).getD i 0) ∧
      ∀ m < l.val, ∀ ids ω, layer ns cs (X (σ ω)).f m ids (X (σ ω)).θ (start B (X (σ ω)) m) =
        layer ns cs (X ω).f m ids (X ω).θ (start B (X ω) m) := by
  obtain ⟨u, d, hu, hd, _, _, _, _, _, facts⟩ := decide_sound.{0, 0} h
  obtain rfl := Option.some.inj (hu.symm.trans B.node)
  obtain rfl := Option.some.inj (hd.symm.trans B.stream)
  obtain ⟨ps, good, action⟩ := together (ns := ns) (cs := cs) (n := u) (l := l) (ids := B.pre)
      (is := writes ns d u) (good := (· ∈ d.own)) (by
    intro i hi
    obtain ⟨t, k, ps, b, ht, slice, _, own, through⟩ := facts i hi
    obtain ⟨qs, sub, neg⟩ := sliced_neg slice own (B.ready t (List.mem_iff_getElem?.mpr ⟨i, ht⟩)) l
    exact ⟨qs, fun p hq => own p (sub p hq), fun p hq => through p (sub p hq), fun f hf θ s => by
      simpa [inputs, List.getD_eq_getElem?_getD, ht] using neg f hf θ s⟩)
  obtain ⟨σ, mp, inv, change⟩ := simultaneous (ps := ps) fresh l
    (fun p hp => ⟨(good p hp).1, (good p hp).2.2⟩)
  refine ⟨σ, mp, inv, fun ω i => ?_, fun m hm ids ω => ?_⟩
  · simp only [slots, change ω, start_fixed B _ le_rfl]
    exact action _ (bound ω) _ _ _
  · simp only [change ω, start_fixed B _ hm.le, layer_earlier hm]

/-- The hypothesis of both residual claims, for the unrolled graph at every entry. -/
theorem decide_flips (h : (decide ns cs)[j]? = some true) (bound : ∀ ω, Bound ns (X ω).f)
    (fresh : Fresh ns c μ X L) (a : List Nat) (l : Fin L) :
    Flips μ (fun m ω => branch B a (X ω) m) l := by
  obtain ⟨σ, mp, inv, act, earlier⟩ := decide_involution B h bound fresh l
  refine ⟨σ, mp, inv, fun ω => ?_, fun m hm ω => ?_⟩
  · unfold branch
    rw [List.sum_neg]
    apply congrArg List.sum
    rw [List.map_map]
    exact List.map_congr_left fun i hi => by simp only [act, hi, ↓reduceIte, Pi.neg_apply, Function.comp_apply]
  · simp only [branch, slots, inputs, earlier m hm]

end TensorEngine.Core.DepthTie
