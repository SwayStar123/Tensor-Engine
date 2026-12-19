import TensorEngine.Core.SurfaceMatch

namespace TensorEngine.Core.SurfaceMatch

/-- Only the points actually checked: a scalar law supplies the required value at this
    build. A constant uses the same typed value at every point. -/
def Valid (ns : List Node) : Guard → Prop
  | .equal a b => a = b
  | .even n => n % 2 = 0
  | .positive n => 0 < n
  | .rate n d training active => n < d ∧ (active = true ↔ training = true ∧ 0 < n)
  | .law l => 0 < l.q ∧ 0 < l.n ∧ 0 < l.d ∧
      (∀ f ∈ l.factors, 0 < f.1 ∧ 0 < f.2.1) ∧
      l.n ^ l.q * l.product (·.2.1) = l.d ^ l.q * l.product (·.1)
  | .literals vs => (ns.filter (·.opcode.startsWith "lit:")).map Node.opcode =
      vs.map ("lit:" ++ ·)
  | .draws ds => (ns.filter (·.opcode == "Draw")).map Node.source = ds
  | .passthrough => ns.map Node.opcode = ["Input"] ∧ ns.map Node.source = ["i0"]

structure Bound (c : Call) : Prop where
  ports : ∀ p ∈ c.ports, lookup c.ports p.address = some p ∧ p.observed = p.bound ∧
    ∃ n ∈ c.nodes, n.source = p.address
  reads : ∀ n ∈ c.nodes, n.source ≠ "-" → ∃ p, lookup c.ports n.source = some p ∧
    place p.pair p.axes = n.axes
  earlier : ∀ ni ∈ c.nodes.zipIdx, ∀ j ∈ ni.1.args, j < ni.2
  output : c.output.observed = c.output.bound ∧
    c.nodes.getLast?.map Node.axes = some (place c.output.pair c.output.axes)
  uses : c.useAt ≠ "-" → ∃ p, lookup (c.output :: c.ports) c.useAt = some p ∧
    c.uses = ((p.axes.filter (·.role != "feat")).map Axis.extent).prod
  guards : ∀ g ∈ c.guards, Valid c.nodes g

theorem accepts_sound (c : Call) (h : accepts c = true) : Bound c := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    beq_iff_eq, List.any_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨hp,hr⟩,he⟩,ho⟩,hl⟩,hu⟩,hg⟩ := h
  refine ⟨?_, ?_, he, ⟨ho.2,hl⟩, ?_, ?_⟩
  · intro p hm
    obtain ⟨⟨⟨_,hk⟩,hb⟩,hn⟩ := hp p hm
    exact ⟨hk,hb,hn⟩
  · intro n hm hn
    have r := hr n hm
    simp [fits, hn] at r
    cases e : lookup c.ports n.source <;> simp [e] at r ⊢
    exact r
  · intro hn
    simp [hn] at hu
    obtain ⟨p,hp',heq⟩ := hu
    exact ⟨p,hp',heq.symm⟩
  · intro g hm
    have r := hg g hm
    cases g <;> simp_all only [Guard.holds, Valid, Bool.and_eq_true, beq_iff_eq,
      decide_eq_true_eq]
    · simp [← r.2]
    · simp only [Law.valid, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, beq_iff_eq] at r
      obtain ⟨⟨⟨⟨⟨q,_⟩,n⟩,d⟩,fs⟩,eq⟩ := r
      exact ⟨q,n,d,fun f hf => (fs f hf).1,eq⟩
    · exact ⟨trivial,trivial⟩

theorem unique (c : Call) (h : accepts c = true) {p q : Port}
    (hp : p ∈ c.ports) (hq : q ∈ c.ports) (same : p.address = q.address) : p = q := by
  have b := accepts_sound c h
  have e := (b.ports p hp).1
  rw [same, (b.ports q hq).1] at e
  exact Option.some.inj e.symm

/-- Substitution in a topological evaluator. The evaluator may carry arbitrary state
    (including draws, masks, slots and tapes). The same step is used on both sides;
    this says nothing about whether that step implements the external torch function. -/
def evaluate {α : Type} (c : Call) (source : Port → String)
    (step : α → Node → Option String → α) (init : α) : α :=
  c.nodes.foldl (fun s n => step s n ((lookup c.ports n.source).map source)) init

theorem evaluate_sound {α : Type} (c : Call) (h : accepts c = true)
    (step : α → Node → Option String → α) (init : α) :
    evaluate c Port.bound step init = evaluate c Port.observed step init := by
  have e (k : String) : (lookup c.ports k).map Port.bound =
      (lookup c.ports k).map Port.observed := by
    cases hx : lookup c.ports k with
    | none => rfl
    | some p =>
      have hm : p ∈ c.ports := List.mem_of_find?_eq_some hx
      simp [((accepts_sound c h).ports p hm).2.1]
  simp only [evaluate,e]

/-- A fixed formal token on the declared domain. No statement about points
    outside that domain follows from equality, even on many builds. -/
theorem constant_sound {ι : Type} (calls : ι → Call) (actual : ι → String) (fixed : String)
    (accepted : ∀ i, accepts (calls i) = true)
    (formal : ∀ i, Guard.equal (actual i) fixed ∈ (calls i).guards) :
    actual = fun _ => fixed := by
  funext i
  exact (accepts_sound _ (accepted i)).guards _ (formal i)

#print axioms constant_sound
#print axioms accepts_sound
#print axioms unique
#print axioms evaluate_sound
end TensorEngine.Core.SurfaceMatch
