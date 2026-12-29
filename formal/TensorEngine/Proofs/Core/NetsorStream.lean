/- Exact slicing of the repeated init network. The reference semantics evaluates
   the valued terms and sums their VJPs on the unrolled edges. A closed slice is
   equal, not just equal in law, to the corresponding rows of a single tape.
   Its draw view is measure preserving, even when other layers reuse draws. -/
import TensorEngine.Proofs.Core.NetsorGrad

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor.Stream

open TensorEngine.Rules Cert TensorEngine.Programs TensorEngine.Solver TensorEngine.Rate
open _root_.TensorEngine.Core.Term (Valued Env Tensor)

variable {c : Cert} {p : Prog} {d : Depth} {n : ℕ} {μ : Model} {s : Slice} {g : GOp}

/-- A compiled repeated program has disjoint scoped blocks. Each declared
    stream has fixed counts on the ray, including at the earliest layer. -/
theorem compile_scope (hc : compile c = .ok p) (hs : c.streams.isEmpty = false) :
    Dependence.wellFormed (c.ops.map (·.node c)) c.streams = true ∧
    (∀ a r, (a,r) ∈ c.weights → a ∈ ["depth", "seq", "positions", "experts"] → r = 0) ∧
    ∀ a ∈ c.ops, a.out ∈ c.streams.map (·.start) → fixedCounts c a = true := by
  unfold compile at hc
  obtain ⟨_,h,-⟩ := Time.bind_ok.mp hc
  unfold streamCheck at h
  obtain ⟨_,hw,h⟩ := Time.bind_ok.mp h
  simp only [hs, Bool.not_false, ite_true, throw_bind] at h
  obtain ⟨_,h⟩ := ite_throw h
  obtain ⟨hv,-⟩ := ite_throw h
  refine ⟨by simpa using hv, ?_⟩
  simp only [widthOnly, hs, Bool.not_false, ite_true, bind, Except.bind] at hw
  split at hw
  · contradiction
  · rename_i hn
    split at hw
    · contradiction
    · rename_i hf
      constructor
      · intro a r ha he
        have no : c.weights.find? (fun x => x.2 != 0 &&
            ["depth", "seq", "positions", "experts"].contains x.1) = none := by
          apply Option.eq_none_iff_forall_not_mem.mpr
          rintro ⟨b,v⟩
          exact hn b v
        simpa [he] using List.find?_eq_none.mp no (a,r) ha
      · intro a ha he
        by_contra hno
        exact hf (List.any_eq_true.mpr ⟨a,ha,by simp [he,hno]⟩)

/-! The semantics of one Fold, before compilation. The step computes the
    value. Its incoming cotangent goes to the step alone; the port records
    which value is carried and is not an extra summand. -/

open _root_.TensorEngine.Core.Term (node Fn Coord)

/-- One reverse sweep on the original DAG with the Fold's pullback at
    its root. As in `Valued.vjpInput`, sum every occurrence of slot `i`. -/
def foldVjp (t : Valued) (step : ℕ) (E : Env ℝ) (dy : Tensor ℝ) (i : ℕ) (xs : List ℕ) : ℝ :=
  let ns := List.range t.term.nodes.size
  let root := t.term.root
  let atNode := fun (f : ℕ → Tensor ℝ) m => if m = root then f step else t.step E f m
  let vs := ns.foldl (fun (vs : Array (Tensor ℝ)) m => vs.push (atNode (vs.getD · 0) m)) #[]
  let init := (Array.replicate t.term.nodes.size (0 : Tensor ℝ)).set! root dy
  let cs := ns.foldr (fun m cs =>
    let sends := if m = root then [(step, cs.getD m 0)] else t.send E (vs.getD · 0) m (cs.getD m 0)
    sends.foldl (fun cs (a, f) => cs.modify a (· + f)) cs) init
  ns.foldl (fun acc m => match t.nd m with
    | .input j ls => if j = i then acc + cs.getD m 0 (Coord.put (fun _ => 0) ls xs) else acc
    | _ => acc) 0

/-- At every environment, lowering a decoded Fold gives its step's
    original value and the raw Fold sweep at every input and coordinate. -/
theorem iteration_sound {t u : Valued} {ls : List ℕ} {a port : ℕ}
    (ht : t.nd t.term.root = .fold ls a port) (hu : iteration g t = some u)
    (hev : u.evaluable = true) (E : Env ℝ) :
    u.eval E = t.v E a ∧ ∀ dy i xs, u.vjpInput E dy i xs = foldVjp t a E dy i xs := by
  simp only [iteration,ht] at hu
  split at hu
  case isFalse => contradiction
  rename_i h
  have ha := beq_iff_eq.mp (Bool.and_eq_true_iff.mp h).2
  obtain rfl := Option.some.inj hu
  let u := {t with term.nodes := t.term.nodes.setIfInBounds t.term.root (.co ls "identity" [a])}
  have hr : t.term.root < t.term.nodes.size := by
    simpa [u] using u.evaluable_root hev
  have hroot : u.nd t.term.root = .co ls "identity" [a] := by
    simp [u, Valued.nd, node, Array.getD_eq_getD_getElem?, Array.getElem?_setIfInBounds_self_of_lt hr]
  have hnd (m) (hm : m ≠ t.term.root) : u.nd m = t.nd m := by
    simp [u, Valued.nd, node, Array.getD_eq_getD_getElem?, Ne.symm hm]
  have hl : u.labelsOf = t.labelsOf := by
    funext m
    unfold Valued.labelsOf
    by_cases hm : m = t.term.root
    · rw [hm,ht,hroot]
      rfl
    · rw [hnd m hm]
  have hv : u.val = t.val := rfl
  have hp : u.pull = t.pull := by
    funext ext m x axes act z
    simp only [Valued.pull,Valued.flipOf,hl,hv]
  have hstep (f : ℕ → Tensor ℝ) (m) : u.step E f m =
      if m = t.term.root then f a else t.step E f m := by
    by_cases hm : m = t.term.root
    · simp [Valued.step,hm,hroot,Fn.ofName,Fn.apply]
    · simp only [Valued.step,hnd m hm,Valued.summed,hp,hl,hv,hm,ite_false]
  have hsend (f : ℕ → Tensor ℝ) (m) (v : Tensor ℝ) : u.send E f m v =
      if m = t.term.root then [(a,v)] else t.send E f m v := by
    by_cases hm : m = t.term.root
    · have hls : (ls.filter fun l => !decide (l ∈ ls)) = [] := by simp [List.filter_eq_nil_iff]
      simp [Valued.send,hm,hroot,hl,ha,Fn.ofName,Fn.partial,hls]
    · simp only [Valued.send,hnd m hm,Valued.summed,hp,Valued.moved,hl,hv,hm,ite_false]
  have size : u.term.nodes.size = t.term.nodes.size := by simp [u]
  have root : u.term.root = t.term.root := rfl
  change u.eval E = _ ∧ ∀ dy i xs, u.vjpInput E dy i xs = _
  constructor
  · have hlt : a < t.term.root := (u.evaluable_node hev (u.evaluable_root hev)).2.1 a (by
      simp [root,hroot,TensorEngine.Core.Term.Node.operands])
    have hn : t.term.root + 1 = t.term.nodes.size := by
      have := hev
      change u.evaluable = true at this
      simp only [Valued.evaluable,Bool.and_eq_true,beq_iff_eq,size,root] at this
      exact this.1.2
    have same (b : ℕ) (hb : b ≤ t.term.root) :
        (List.range b).foldl (fun (vs : Array (Tensor ℝ)) m => vs.push (u.step E (vs.getD · 0) m)) #[] =
        (List.range b).foldl (fun (vs : Array (Tensor ℝ)) m => vs.push (t.step E (vs.getD · 0) m)) #[] ∧
        ((List.range b).foldl (fun (vs : Array (Tensor ℝ)) m => vs.push (t.step E (vs.getD · 0) m)) #[]).size = b := by
      induction b with
      | zero => exact ⟨rfl,rfl⟩
      | succ b ih =>
        obtain ⟨he,hs⟩ := ih (by omega)
        simp only [List.range_succ,List.foldl_append,List.foldl_cons,List.foldl_nil,he,Array.size_push,hs]
        simp only [hstep, show b ≠ t.term.root by omega,ite_false, and_self]
    obtain ⟨he,hs⟩ := same t.term.root le_rfl
    change u.v E u.term.root = _
    rw [u.v_fix hev E (u.evaluable_root hev),hstep,root,ite_eq_left rfl]
    let pre := fun t' : Valued => (List.range t'.term.nodes.size).foldl
      (fun (vs : Array (Tensor ℝ)) m => vs.push (t'.step E (vs.getD · 0) m)) #[]
    change (pre u).getD a 0 = (pre t).getD a 0
    simp only [pre,size,← hn,List.range_succ,List.foldl_append,List.foldl_cons,List.foldl_nil,he]
    simp only [Array.getD_eq_getD_getElem?] at hs ⊢
    simp only [Array.getElem?_push,hs,Nat.ne_of_lt hlt,ite_false]
  · intro dy i xs
    have read (cs : Array (Tensor ℝ)) (m : ℕ) (acc : ℝ) :
        (match u.nd m with
         | .input j ls => if j = i then acc + cs.getD m 0 (Coord.put (fun _ => 0) ls xs) else acc
         | _ => acc) =
        (match t.nd m with
         | .input j ls => if j = i then acc + cs.getD m 0 (Coord.put (fun _ => 0) ls xs) else acc
         | _ => acc) := by
      by_cases hm : m = t.term.root
      · rw [hm,hroot,ht]
      · rw [hnd m hm]
    simp only [Valued.vjpInput,Valued.cotangents,Valued.cotangentsWith,Valued.valuesWith,
      foldVjp,size,root,hstep,hsend]
    congr 1
    funext acc m
    exact read _ m acc

/-- On each use of the declared start the re-bound input is exactly
    the earlier output; the first copy sees the original start. -/
theorem carry_eq {b : Dependence.Carry} (h : start c b.start = some b)
    (hg : block c g.out = some b.start) (d : Depth) :
    source c d g 0 b.start = (b.start,0) ∧
    ∀ k, source c d g (k+1) b.start = (b.output,k) := by
  simp [source,h,hg]

private theorem snapshot (hc : compile c = .ok p) :
    ∃ D F, ∀ k g, c.ops[k]? = some g → OpDone c p ⟨0,0,1,fun _ => 0⟩ 0 (n := 1) 0 D F k g := by
  obtain ⟨hw, hn, hs, -, -, -, D, f, bw, hd, ht, hr, -⟩ := compile_spec hc
  obtain ⟨hf, -⟩ := passes_ok ht
  have H := fwd_fold (μ := ⟨0,0,1,fun _ => 0⟩) (y := 0) (W := 0) (n := 1)
    Nat.one_pos (Prog.wf_sound hw) hn hs hd hf hr
  exact ⟨D,f,H.1⟩

theorem topological (hc : compile c = .ok p) {i : ℕ} (hi : c.ops[i]? = some g)
    {u : String} (hu : u ∈ g.ins) (hp : produced c u = true) :
    ∃ j < i, ∃ a, c.ops[j]? = some a ∧ a.out = u := by
  obtain ⟨_,_,H⟩ := snapshot hc
  exact (H i g hi).2.1 u hu hp

theorem compile_ports (hc : compile c = .ok p) : ports c = true := by
  unfold compile at hc
  obtain ⟨_,h,-⟩ := Time.bind_ok.mp hc
  unfold streamCheck at h
  obtain ⟨_,_,h⟩ := Time.bind_ok.mp h
  simp only [throw_bind] at h
  obtain ⟨hv,-⟩ := ite_throw h
  simpa using hv

/-- The decoded port selects precisely the input that is wired. The initial
    Fold returns the port itself; an update reads either the inter-layer
    carry or the current layer's earlier update of the same stream. -/
theorem port_source (hc : compile c = .ok p) (hg : g ∈ c.ops)
    {t : Valued} {ls : List ℕ} {a port : ℕ}
    (ht : decoded g = some t) (hf : t.nd t.term.root = .fold ls a port) :
    (∃ u, termOf g = some u ∧ ∀ E : Env ℝ,
      u.eval E = t.v E a ∧ ∀ dy i xs, u.vjpInput E dy i xs = foldVjp t a E dy i xs) ∧
    ∃ b ∈ c.streams, g.stream = some b.start ∧ start c b.start = some b ∧
      ((g.out = b.start ∧ a = port) ∨ (block c g.out = some b.start ∧
        ∃ j labs v, t.nd port = .input j labs ∧ g.ins[j]? = some v ∧
          ((v = b.start ∧ ∀ d, source c d g 0 v = (v,0) ∧
            ∀ k, source c d g (k+1) v = (b.output,k)) ∨
           (∃ z ∈ c.ops, z.out = v ∧ z.stream = some b.start ∧
             ∀ d k, source c d g k v = (v,k))))) := by
  obtain ⟨D,F,H⟩ := snapshot hc
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp hg
  obtain ⟨u,hu,hev⟩ : ∃ u, termOf g = some u ∧ u.evaluable = true := by
    rcases (H i g hi).2.2 with ⟨_,_,_,_,-,-,-,hz,-⟩ | ⟨u,_,hu,-,ho,-⟩
    · obtain ⟨u,hu,hadd⟩ := (Option.any_eq_true _ _).mp hz.1
      exact ⟨u,hu,(Bool.and_eq_true_iff.mp hadd).1⟩
    · exact ⟨u,hu,ho.setup.ev⟩
  refine ⟨⟨u,hu,iteration_sound hf (by simpa [termOf,ht] using hu : iteration g t = some u) hev⟩,?_⟩
  have hw := List.all_eq_true.mp (compile_ports hc) g hg
  cases hs : g.stream with
  | none => simp [termOf,ht,iteration,hf,hs] at hu
  | some name =>
    simp only [wired,hs,Option.all_some,ht,Option.any_some,hf,Bool.and_eq_true,members_eq,
      List.contains_iff_mem] at hw
    obtain ⟨hstart,hw⟩ := hw
    cases hb : start c name with
    | none =>
      obtain ⟨b,hm,he⟩ := List.mem_map.mp hstart
      exact absurd (List.find?_eq_none.mp hb b hm) (by simp [he])
    | some b =>
      have he : b.start = name := by simpa using List.find?_some hb
      subst name
      refine ⟨b,List.mem_of_find?_eq_some hb,rfl,hb,?_⟩
      split at hw
      · exact Or.inl ⟨by simpa using ‹(g.out == b.start) = true›,by simpa using hw⟩
      · obtain ⟨hreg,hp⟩ := Bool.and_eq_true_iff.mp hw
        have hr := beq_iff_eq.mp hreg
        refine Or.inr ⟨hr,?_⟩
        split at hp <;> try contradiction
        rename_i j labs hport
        obtain ⟨v,hv,hv'⟩ := (Option.any_eq_true _ _).mp hp
        refine ⟨j,labs,v,hport,hv,?_⟩
        simp only [Bool.or_eq_true,Bool.and_eq_true,Bool.not_eq_true',beq_iff_eq,
          List.contains_iff_mem] at hv'
        rcases hv' with rfl | ⟨⟨hns,hvreg⟩,hm⟩
        · exact Or.inl ⟨rfl,carry_eq hb hr⟩
        have hvn : start c v = none := by simpa [start,List.find?_eq_none] using hns
        obtain ⟨z,hz,hout⟩ := List.mem_map.mp hm
        obtain ⟨hz,hz'⟩ := List.mem_filter.mp hz
        obtain ⟨tag,hz'⟩ := Option.isSome_iff_exists.mp hz'
        have hzt := List.all_eq_true.mp (compile_ports hc) z hz
        simp only [wired,hz',Option.all_some,Bool.and_eq_true] at hzt
        obtain ⟨tz,_,hfold⟩ := (Option.any_eq_true _ _).mp hzt.2
        have hzreg : block c z.out = some tag := by
          split at hfold <;> try contradiction
          split at hfold
          · rename_i htag
            have heq : v = tag := hout.symm.trans (beq_iff_eq.mp htag)
            have hbad := hzt.1
            rw [members_eq, ← heq, hns] at hbad
            contradiction
          · exact beq_iff_eq.mp (Bool.and_eq_true_iff.mp hfold).1
        rw [hout,hvreg] at hzreg
        obtain rfl := Option.some.inj hzreg
        exact Or.inr ⟨z,hz,hout,hz',fun d k => by simp [source,hvn,hvreg,hr]⟩

def last (c : Cert) (d : Depth) := ((unroll c d).map Prod.snd).foldr max 0

/-- Each slot has a bank of independent copies. A tied slot reads copy zero. -/
abbrev Draw (c : Cert) (p : Prog) (d : Depth) (μ : Model) (n : ℕ) :=
  Idx (p.matrices μ) n → Fin (last c d + 1) → ℝ

def law (c : Cert) (p : Prog) (d : Depth) (μ : Model) (n : ℕ) : Measure (Draw c p d μ n) :=
  Measure.pi fun _ => Measure.pi fun _ => gaussianReal 0 1

def address (c : Cert) (p : Prog) (d : Depth) (k m : ℕ) : Fin (last c d + 1) :=
  ⟨min (slot c p k m) (last c d), Nat.lt_succ_of_le (min_le_right ..)⟩

theorem address_eq {k : ℕ} (h : (g, k) ∈ unroll c d) (m : ℕ) :
    (address c p d k m).val = slot c p k m := by
  have aux (l : List ℕ) (hk : k ∈ l) : k ≤ l.foldr max 0 := by
    induction l with
    | nil => simp at hk
    | cons a l ih =>
      rcases List.mem_cons.mp hk with rfl | hm
      · exact le_max_left ..
      · exact (ih hm).trans (le_max_right ..)
  apply min_eq_left
  have hk : k ≤ last c d := aux _ (List.mem_map.mpr ⟨_, h, rfl⟩)
  unfold slot
  split <;> omega

def view (W : Draw c p d μ n) (k : ℕ) : Idx (p.matrices μ) n → ℝ :=
  fun i => W i (address c p d k i.1)

theorem view_preserving (c : Cert) (p : Prog) (d : Depth) (μ : Model) (n k : ℕ) :
    MeasurePreserving (fun W : Draw c p d μ n => view W k) (law c p d μ n) (matsLaw (p.matrices μ) n) :=
  measurePreserving_pi (fun _ => Measure.pi fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1)
    (f := fun i : Idx (p.matrices μ) n => Function.eval (address c p d k i.1)) fun _ => measurePreserving_eval _ _

/-! Each step of the reference evaluation reads one edge less fuel. A DAG
    of N occurrences has no path with more than N vertices. -/

abbrev Values (n : ℕ) := Key → Fin n → ℝ

variable (y : ℕ → ℝ) (W : Draw c p d μ n)

def env (F : Values n) (g : GOp) (k : ℕ) (t : Valued) : Env ℝ :=
  {envOf c p μ y (view W k) g t with
    input := fun j xs => match g.ins[j]? with
      | some u => if produced c u then
          coord (F (source c d g k u)) (coordWith (axAt c g t) Ax.width (inLabels t j) xs)
        else 1
      | none => 0}

def forward : ℕ → Values n
  | 0 => 0
  | h + 1 => fun (u,k) i =>
    match c.ops.find? (·.out == u) with
    | some a => match termOf a with
      | some t => t.eval (env y W (forward h) a k t) (outCoord c a t i)
      | none => 0
    | none => 0

def horizon (c : Cert) (d : Depth) := (unroll c d).length + c.ops.length

def values := forward y W (horizon c d)

/-- Width-row cotangent, or the loss gradient at the fixed readout.
    As for the straight-line compiler the loss's optional bias starts at zero. -/
def cot (B : Values n) (g : GOp) (k : ℕ) (t : Valued) : Tensor ℝ := fun x =>
  let ax := axAt c g t
  let ls := t.labelsOf t.term.root
  if rootFixed c g t then
    (n : ℝ) ^ (-(readoutGauge : ℝ)) * coord (μ.loss fun r =>
      t.eval (env y W (values y W) g k t) (fixedAt c g t r)) (x (labelWith ax Ax.fixed ls))
  else coord (B (g.out,k)) (x (labelWith ax Ax.width ls))

def pull (B : Values n) (g : GOp) (k : ℕ) (u : String) (i : ℕ) : ℝ :=
  match termOf g with
  | none => 0
  | some t => (((List.range g.ins.length).filter (g.ins[·]? == some u)).map fun j =>
      t.vjpInput (env y W (values y W) g k t) (cot y W B g k t) j
        ((inLabels t j).map fun l => if axAt c g t l = some Ax.width then i else 0)).sum

/-- One contribution per reader and original input name: `pull` already
    adds up all slots with that name. Two names can alias after unrolling. -/
def readers (c : Cert) (d : Depth) (x : Key) : List (GOp × ℕ × String) :=
  (unroll c d).flatMap fun (a,k) =>
    ((a.ins.dedup.filter fun u => source c d a k u == x).map (a,k,·))

def backward : ℕ → Values n
  | 0 => 0
  | h + 1 => fun x i => ((readers c d x).map fun (a,k,u) => pull y W (backward h) a k u i).sum

def gradients := backward y W (horizon c d)

/-! The two closure conditions. -/

def Closed (c : Cert) (p : Prog) (s : Slice) : Prop :=
  closed c p ((widthDim c).getD "") s = true

theorem slice_closed (h : slice c p = some s) : Closed c p s := by
  simp only [slice] at h
  split at h
  · cases h
    assumption
  · contradiction

theorem rows_iff (b : Bool) (u : String) :
    rows p b u = true ↔ (p.rows.any fun r => r.tensor == u && r.backward == b) = true := by
  simp [rows, List.any_eq_true, and_assoc, and_left_comm, and_comm]

theorem Closed.atOp (h : Closed c p s) (hg : g ∈ c.ops) :
    ((block c g.out).isSome = true ∨ members (c.streams.flatMap (·.own)) (g.param.getD "") = false) ∧
    (s.forward g.out = true → ∀ u ∈ g.ins, start c u = none ∧ s.forward u = true ∧
      (produced c u = true → rows p false u = true) ∧ (block c u = none ∨ block c u = block c g.out)) ∧
    (s.reverse g.out = true → block c g.out = none ∧ start c g.out = none ∧
      ∀ b ∈ c.streams, b.output ≠ g.out) ∧
    (∀ u ∈ g.ins, s.reverse u = true → block c g.out = none ∧ s.forward g.out = true ∧
      (s.reverse g.out = true ∧ rows p true g.out = true ∨
        (termOf g).any (rootFixed c g) = true)) := by
  have ho := List.all_eq_true.mp h g hg
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.all_eq_true, Option.isNone_iff_eq_none,
    beq_iff_eq] at ho
  obtain ⟨⟨⟨ha,hf⟩,hb⟩,hs⟩ := ho
  have startEq (u : String) (ht : members (c.streams.map (·.start)) u = false) : start c u = none := by
    simp [start, List.find?_eq_none] at ht ⊢
    exact ht
  refine ⟨ha, fun hf' u hu => ?_, fun hb' => ?_, fun u hu hr => ?_⟩
  · obtain ⟨⟨⟨ht,hfu⟩,hp⟩,hm⟩ := hf.resolve_left (by simp [hf']) u hu
    refine ⟨startEq u ht,hfu,fun hpr => hp.resolve_left ?_,hm⟩
    simpa [produced, List.any_eq_true] using hpr
  · obtain ⟨⟨hr,ht⟩,he⟩ := hb.resolve_left (by simp [hb'])
    exact ⟨hr,startEq _ ht,by simpa using he⟩
  · have hh := hs.resolve_left (by simp; exact ⟨u,hu,hr⟩)
    simp only [sends, Bool.and_eq_true, Bool.or_eq_true, Option.isNone_iff_eq_none, and_assoc] at hh
    exact hh

theorem producer (hc : compile c = .ok p) {i : ℕ} (hi : c.ops[i]? = some g) :
    c.ops.find? (·.out == g.out) = some g := by
  cases h : c.ops.find? (·.out == g.out) with
  | none => exact absurd (List.find?_eq_none.mp h g (List.mem_of_getElem? hi)) (by simp)
  | some a =>
    obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some h)
    obtain rfl := out_idx_inj (compile_spec hc).2.1 hj hi (by simpa using List.find?_some h)
    exact hj.symm.trans hi

/-! Locality of the draw projection. A shared producer can feed a reader
    in any layer. The initial vectors are matrix row sums, not extra laws. -/

theorem shared_draw {q : String} (hq : q ∉ c.streams.flatMap (·.own)) (k l : ℕ)
    {m : ℕ} (hm : (p.mats ++ p.vecs)[m]? ≠ some q →
      (p.mats ++ p.vecs)[m]? = none) (h : m < p.matrices μ) :
    blk (view W k) ⟨m,h⟩ = blk (view W l) ⟨m,h⟩ := by
  have hs : ∀ a, slot c p a m = 0 := by
    intro a
    by_cases he : (p.mats ++ p.vecs)[m]? = some q
    · simp [slot, he, hq]
    · simp [slot, hm he]
  funext i j
  simp [blk, view, address, hs]

theorem shared_col {q : String} (hq : q ∉ c.streams.flatMap (·.own)) (k l : ℕ)
    {a : ℕ} (ha : a < p.vecs.length + μ.dOut) (he : p.vecs[a]? ≠ some q → p.vecs[a]? = none)
    (i : Fin n) : coord (p.exec p.zeroVec μ (view W k) i) a = coord (p.exec p.zeroVec μ (view W l) i) a := by
  cases hz : p.zeroVec a with
  | true => rw [p.exec_zero μ _ ha hz, p.exec_zero μ _ ha hz]
  | false =>
    have hm : p.mats.length + a < p.matrices μ := by unfold Prog.matrices; omega
    have col (j : ℕ) : coord (p.exec p.zeroVec μ (view W j) i) a =
        Ops.linear (1 / Real.sqrt n) (blk (view W j) ⟨_,hm⟩) (fun _ => 1) i :=
      (p.tape p.zeroVec μ.dOut).row_vec μ (view W j) (p.stage_vec μ.dOut ha hz) hm i
    rw [col k,col l,shared_draw W hq k l (by
      rw [List.getElem?_append_right (Nat.le_add_right ..), Nat.add_sub_cancel_left]
      exact he) hm]

theorem shared_param (h : Closed c p s) (hg : g ∈ c.ops) (hb : block c g.out = none)
    (k l : ℕ) (t : Valued) (ls xs : List ℕ) :
    paramAt c p μ y (view W k) g t ls xs = paramAt c p μ y (view W l) g t ls xs := by
  let q := g.param.getD ""
  have hq : q ∉ c.streams.flatMap (·.own) := by
    simpa [hb,q] using (h.atOp hg).1
  have hsq : p.square μ (view W k) q = p.square μ (view W l) q := by
    funext i j
    unfold Prog.square
    split
    · rename_i hq'
      exact congrFun (congrFun (shared_draw W hq k l (fun hn => absurd (by
        rw [List.getElem?_append_left (List.idxOf_lt_length_iff.mpr hq'.1)]
        simp [hq'.1]) hn) hq'.2) i) j
    · rfl
  have hv : p.vector p.zeroVec μ (view W k) q = p.vector p.zeroVec μ (view W l) q := by
    funext i
    unfold Prog.vector
    split
    · rename_i hv
      exact shared_col W hq k l ((List.idxOf_lt_length_iff.mpr hv).trans_le (Nat.le_add_right ..))
        (by simp [hv]) i
    · rfl
  have hr : p.readRows p.zeroVec μ (view W k) = p.readRows p.zeroVec μ (view W l) := by
    funext r i
    exact shared_col W hq k l (Nat.add_lt_add_left r.isLt _) (by simp) i
  unfold paramAt
  dsimp only [q] at hsq hv
  simp only [hsq,hv,hr]

/-- The projection at an arbitrary layer may be used for a shared row. -/
def Same (c : Cert) (u : String) (k l : ℕ) := k = l ∨ block c u = none

theorem env_eq (h : Closed c p s) (hg : g ∈ c.ops) (hf : s.forward g.out = true)
    (F : Values n) (k l : ℕ) (hl : Same c g.out k l) (t : Valued)
    (hF : ∀ u ∈ g.ins, produced c u = true → s.forward u = true → rows p false u = true →
      ∀ a, Same c u a l → F (u,a) = p.val p.zeroVec (modelAt c p μ y n) (view W l) u false) :
    env y W F g k t = envOf c p μ y (view W l) g t := by
  have he : ∀ ls xs, paramAt c p μ y (view W k) g t ls xs = paramAt c p μ y (view W l) g t ls xs := by
    rcases hl with rfl | hb
    · exact fun _ _ => rfl
    · exact shared_param y W h hg hb k l t
  unfold env envOf
  dsimp only
  simp only [he]
  congr 1
  funext j xs
  cases hu : g.ins[j]? with
  | none => rfl
  | some u =>
    by_cases hp : produced c u = true
    · have hm := List.mem_of_getElem? hu
      obtain ⟨hs,hf',hr,ho⟩ := (h.atOp hg).2.1 hf u hm
      have ih := hF u hm hp hf' (hr hp)
      simp only [hp,ite_true]
      congr 1
      unfold source
      rw [hs]
      cases hb : block c u with
      | none => exact ih _ (Or.inr hb)
      | some a =>
        have ha : block c g.out = some a := (ho.resolve_left (by simp [hb])).symm.trans hb
        have hkl := Or.resolve_right hl (by simp [ha])
        simp only [ha, ite_true]
        exact ih _ (Or.inl hkl)
    · simp [hp]

theorem forward_eq (hc : compile c = .ok p) (h : Closed c p s) (hn : 0 < n) {fuel i : ℕ}
    (hi : c.ops[i]? = some g) (ht : i < fuel) (hf : s.forward g.out = true) (hr : rows p false g.out = true)
    (k l : ℕ) (hl : Same c g.out k l) :
    forward y W fuel (g.out,k) = p.val p.zeroVec (modelAt c p μ y n) (view W l) g.out false := by
  induction fuel generalizing i g k l with
  | zero => omega
  | succ fuel ih =>
    have hg := List.mem_of_getElem? hi
    funext x
    have hr' : (p.rows.any fun r => r.tensor == g.out && !r.backward) = true := by
      simpa using (rows_iff ..).mp hr
    obtain ⟨t,ht',he⟩ := (compile_sound hc μ y n hn (view W l)).1 g hg x hr'
    refine Eq.trans ?_ he.symm
    simp only [forward, producer hc hi, ht']
    have henv := env_eq y W h hg hf (forward y W fuel) k l hl t (by
      intro u hu hp hfu hru a ha
      obtain ⟨j,hj,b,hb,rfl⟩ := topological hc hi hu hp
      exact ih hb (by omega) hfu hru a l ha)
    rw [henv]

theorem env_values (hc : compile c = .ok p) (h : Closed c p s) (hn : 0 < n)
    (hg : g ∈ c.ops) (hf : s.forward g.out = true) (t : Valued) (k : ℕ) :
    env y W (values y W) g k t = envOf c p μ y (view W k) g t := by
  refine env_eq y W h hg hf _ k k (Or.inl rfl) t ?_
  intro u hu hp hfu hru a ha
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp hg
  obtain ⟨j,hj,b,hb,rfl⟩ := topological hc hi hu hp
  exact forward_eq y W hc h hn hb (by
    have := (List.getElem?_eq_some_iff.mp hi).1
    unfold horizon
    omega) hfu hru a k ha

/-! Reverse closure. A closed key has exactly the original readers, each
    once, and each summand sees the original inputs and output cotangent. -/

theorem readers_eq (h : Closed c p s) (hg : g ∈ c.ops) (hr : s.reverse g.out = true) :
    readers c d (g.out,0) = (c.ops.filter (·.ins.contains g.out)).map (·,0,g.out) := by
  obtain ⟨hb,ht,he⟩ := (h.atOp hg).2.2.1 hr
  have eq (a : GOp) (k : ℕ) (u : String) :
      (source c d a k u == (g.out,0)) = (u == g.out) := by
    by_cases hu : u = g.out
    · simp [source,hu,ht,hb]
    cases hs : start c u with
    | none =>
      unfold source
      rw [hs]
      cases block c u <;> simp [hu]
    | some b =>
      have hn := he b (List.mem_of_find?_eq_some hs)
      unfold source
      rw [hs]
      by_cases hh : block c a.out = some b.start <;> by_cases ht : k = 0 <;> simp [hh,ht,hu,hn]
  have filt (l : List String) (hl : l.Nodup) :
      (l.filter (· == g.out)) = if g.out ∈ l then [g.out] else [] := by
    induction l with
    | nil => simp
    | cons a l ih =>
      rw [List.nodup_cons] at hl
      by_cases ha : a = g.out
      · subst a
        simp [ih hl.2,hl.1]
      · simp [ha,Ne.symm ha,ih hl.2]
  unfold readers unroll
  rw [List.flatMap_assoc]
  suffices H : ∀ l : List GOp, (∀ a ∈ l, a ∈ c.ops) →
      (l.flatMap fun a => ((layers c d a.out).map (a,·)).flatMap fun (z,k) =>
        (z.ins.dedup.filter fun u => source c d z k u == (g.out,0)).map (z,k,·)) =
      (l.filter (·.ins.contains g.out)).map (·,0,g.out) from H _ (fun _ => id)
  intro l
  induction l with
  | nil => simp
  | cons a l ih =>
    intro hsub
    rw [List.flatMap_cons, ih (fun b h => hsub b (List.mem_cons_of_mem _ h))]
    by_cases hu : g.out ∈ a.ins
    · have ha := ((h.atOp (hsub a List.mem_cons_self)).2.2.2 g.out hu hr).1
      simp [layers,ha,eq,filt _ (List.nodup_dedup _),hu]
    · simp [List.flatMap_map,eq,filt _ (List.nodup_dedup _),hu]

theorem backward_eq (hc : compile c = .ok p) (h : Closed c p s) (hn : 0 < n) {fuel i : ℕ}
    (hi : c.ops[i]? = some g) (ht : c.ops.length ≤ i + fuel)
    (hr : s.reverse g.out = true) (hw : rows p true g.out = true) :
    backward y W fuel (g.out,0) = p.val p.zeroVec (modelAt c p μ y n) (view W 0) g.out true := by
  induction fuel generalizing i g with
  | zero =>
    have := (List.getElem?_eq_some_iff.mp hi).1
    omega
  | succ fuel ih =>
    have hg := List.mem_of_getElem? hi
    obtain ⟨-,g₀,q₀,-,hq,-,-,-,-,hB⟩ := compile_sound hc μ y n hn (view W 0)
    have hw' : (p.rows.any fun r => r.tensor == g.out && r.backward) = true := by
      simpa using (rows_iff ..).mp hw
    funext x
    refine Eq.trans ?_ (hB g.out hw' x).symm
    simp only [backward, readers_eq h hg hr, List.map_map, gaugeAt_ok c g₀ q₀ hq]
    apply congrArg List.sum
    refine List.map_congr_left fun a ha => ?_
    obtain ⟨ha,hu⟩ := List.mem_filter.mp ha
    have hu' := List.contains_iff_mem.mp hu
    obtain ⟨-,hf,hs⟩ := (h.atOp ha).2.2.2 g.out hu' hr
    simp only [Function.comp_apply,pull,vjpOf]
    cases ht' : termOf a with
    | none => rfl
    | some t =>
      have henv := env_values y W hc h hn ha hf t 0
      have hd : cot y W (backward y W fuel) a 0 t = dyOf c p μ y (view W 0) a t readoutGauge := by
        funext z
        unfold cot dyOf yOf
        rw [henv]
        rcases hs with ⟨hb,hw⟩ | he
        · obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp ha
          obtain ⟨k,hk,b,hb',ho⟩ := topological hc hj hu' (produced_of hi)
          obtain rfl := out_idx_inj (compile_spec hc).2.1 hb' hi ho
          rw [ih hj (by omega) hb hw]
          rfl
        · simp only [ht',Option.any_some] at he
          simp [he]
      simp only [henv,hd]

/-! Transfer the actual masks to all occurrences. -/

variable {i k : ℕ}

def row (bw : Bool) : Values n := if bw then gradients y W else values y W

/-- At every width, every LP point and every draw, a marked occurrence
    is exactly its projected one-iteration row. -/
theorem mark_eq (hc : compile c = .ok p) (hs : c.streams.isEmpty = false)
    (hg : c.ops[i]? = some g) (hk : k ∈ layers c d g.out) (bw : Bool)
    (hi : (limitOps c (if bw then .gradient else .forward))[i]? = some true) :
    row y W bw (g.out,k) = p.val p.zeroVec (modelAt c p μ y n) (view W k) g.out bw := by
  by_cases hn : 0 < n
  case neg => exact funext fun x => absurd x.isLt (by omega)
  obtain ⟨-, -, a, ha, -, he⟩ := limitOps_eligible hc hi
  have haeq : a = g := Option.some.inj (ha.symm.trans hg)
  subst a
  have hn' := (List.getElem?_eq_some_iff.mp hg).1
  cases bw with
  | false =>
    simp only [Bool.false_eq_true,ite_false,eligible,hs] at he
    obtain ⟨s,hsl,hf⟩ := (Option.any_eq_true _ _).mp he
    obtain ⟨-, -, a', r, _, ha', hfind, -⟩ := limitOps_row hc hi
    have heq : a' = g := Option.some.inj (ha'.symm.trans hg)
    subst a'
    have hr : rows p false g.out = true := by
      exact (rows_iff ..).mpr (List.any_eq_true.mpr ⟨r,List.mem_of_find?_eq_some hfind,by
        simpa using List.find?_some hfind⟩)
    exact forward_eq y W hc (slice_closed hsl) hn hg (by unfold horizon; omega) hf hr k k (Or.inl rfl)
  | true =>
    simp only [ite_true,eligible,hs,Bool.false_eq_true,ite_false] at he
    obtain ⟨s,hsl,hr⟩ := (Option.any_eq_true _ _).mp he
    have h := slice_closed hsl
    have hb := ((h.atOp (List.mem_of_getElem? hg)).2.2.1 hr).1
    have hk' : k = 0 := by simpa [layers,hb] using hk
    subst k
    obtain ⟨_,r,-,-,hfind⟩ := gradLimitOps_find hc hg hi
    have hw : rows p true g.out = true := by
      exact (rows_iff ..).mpr (List.any_eq_true.mpr ⟨r,List.mem_of_find?_eq_some hfind,by
        simpa using List.find?_some hfind⟩)
    exact backward_eq y W hc h hn hg (by unfold horizon; omega) hr hw

theorem at_solution (u : String) (bw : Bool) (V : Idx (p.matrices μ) n → ℝ) :
    p.val p.zeroVec (modelAt c p μ (solved c) n) V u bw = p.val p.zeroVec μ V u bw := by
  have hh : (fun q => gaugeGain c p (solved c) n q * μ.κ q) = μ.κ := by
    funext q
    simp [gaugeGain]
  unfold modelAt Model.scaleκ
  rw [hh]
  rfl

def rescale (t : ℕ → ℕ → ℝ) (V : Draw c p d μ n) : Draw c p d μ n :=
  fun u a => t u.1 a * V u a

/-- A marked forward occurrence has the exact gauge of its own slot,
    for all rescalings of the draws. -/
theorem mark_gauge (hc : compile c = .ok p) (hs : c.streams.isEmpty = false)
    (hg : c.ops[i]? = some g) (hk : k ∈ layers c d g.out)
    (hi : (limitOps c .forward)[i]? = some true) :
    ∃ j < p.forward, p.gSlot j = true ∧ ∀ (t : ℕ → ℕ → ℝ), (∀ q a, 0 < t q a) →
      ∀ (n : ℕ) (W : Draw c p d μ n) (x : Fin n),
        values (solved c) (rescale t W) (g.out,k) x =
          p.atInit.gain (fun m => t m (address c p d k m)) j * values (solved c) W (g.out,k) x := by
  obtain ⟨a,_,j,ha,-,-,hj,hslot,hgain⟩ := limitOps_gauge hc hi
  have haeq : a = g := Option.some.inj (ha.symm.trans hg)
  subst a
  refine ⟨j,hj,hslot,fun t ht n V x => ?_⟩
  have eq (U : Draw c p d μ n) : values (solved c) U (g.out,k) = p.val p.zeroVec μ (view U k) g.out false :=
    (mark_eq (solved c) U hc hs hg hk false hi).trans (at_solution ..)
  rw [eq,eq]
  exact hgain μ (fun m => t m (address c p d k m)) (fun m => ht _ _) n (view V k) x

/-- For every depth and every layer, the marked forward value or output
    cotangent has positive limiting mean square, with the representative
    program's rate ideal. No independence of the layer views is required. -/
theorem mark_sound (hc : compile c = .ok p) (hs : c.streams.isEmpty = false)
    (hg : c.ops[i]? = some g) (hk : k ∈ layers c d g.out) (bw : Bool)
    (hi : (limitOps c (if bw then .gradient else .forward))[i]? = some true)
    (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {m : ℕ} (hI : RateIdeal I m) :
    ∃ L : ℝ, 0 < L ∧ CvI I (law c p d μ)
      (fun n V => (∑ x, row (solved c) V bw (g.out,k) x ^ 2) / n) L := by
  have cv : ∃ L : ℝ, 0 < L ∧ CvI I (matsLaw (p.matrices μ))
      (fun n V => (∑ x, p.val p.zeroVec μ V g.out bw x ^ 2) / n) L := by
    cases bw with
    | false =>
      obtain ⟨a,ha,h⟩ := limitOps_sound hc hi μ hμ hκ hI
      obtain rfl : a = g := Option.some.inj (ha.symm.trans hg)
      exact h
    | true =>
      obtain ⟨a,_,ha,-,-,h⟩ := gradLimitOps_sound hc hi μ hμ hκ hI
      obtain rfl : a = g := Option.some.inj (ha.symm.trans hg)
      exact h
  obtain ⟨L,hL,hcv⟩ := cv
  have hp := view_preserving c p d μ
  refine ⟨L,hL,CvI.congr (fun n V => ?_) (CvI.transport hI.toRateClosed
    (fun n => (hp n k).measurable) (fun n => (hp n k).map_eq) hcv)⟩
  have eq : row (solved c) V bw (g.out,k) = p.val p.zeroVec μ (view V k) g.out bw :=
    (mark_eq (solved c) V hc hs hg hk bw hi).trans (at_solution ..)
  rw [eq]

end TensorEngine.Core.Netsor.Stream
