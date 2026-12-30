/- One structural scan for all external windows. Use the top vocabulary
   index for the two upper bounds; the gap is re-chosen in the proof
   on the first *actual* panel. No surrogate examples are trained on. -/
import TensorEngine.Core.AdamSupport

namespace TensorEngine.Core.AdamCompile.Stream

open Plan

variable (b : Stream)

def ceiling : b.Windows := fun _ _ _ => ⟨b.vocab-1, by have := b.nonempty; omega⟩

abbrev layout := b.panel b.ceiling 0

def origin {c : Cert.Cert} (h : compileOrderOpen c = .ok b) : b.layout.Origin c true :=
  ⟨by exact ⟨b,h,b.ceiling,0,rfl⟩, c.ops.toArray, List.toList_toArray⟩

def checkBounds : Bool :=
  b.layout.run.ids.size < b.vocab && b.vocab ≤ b.layout.cap &&
  b.vocab-1 ≤ Support.maxId b.layout && b.vocab-1 ≤ Support.maxLabel b.layout

def checkSupport {c : Cert.Cert} (h : compileOrderOpen c = .ok b) : Bool :=
  b.checkBounds && b.layout.checkSupport (b.origin h)

/-- The valued body and ordered parent occurrences are the same in
    every panel. Retain the actual compileOrderOpen proof in each gate. -/
def gateAt {c : Cert.Cert} (h : compileOrderOpen c = .ok b) {i : b.layout.Key}
    (g : b.layout.Gate c i true) (D : b.Windows) (d : b.Step) : (b.panel D d).Gate c i true :=
  ⟨g.left,g.right,g.op,g.vt,g.parsed,g.body,by exact ⟨b,h,D,d,rfl⟩,
    g.site,g.kind,g.in0,g.in1,g.wire,g.rule⟩

end TensorEngine.Core.AdamCompile.Stream

namespace TensorEngine.Core.AdamCompile

/-- Check the same closure as compileBound, but after compileOrderOpen.
    Only layer and layout fields are used by link and bindFactors. -/
structure Stream.Seal (axis : String) where
  family : Stream
  linked : missingWith family.layout (Link.resolved axis) = none
  batch : 0 < family.header.seq ∧ family.layout.run.ids.size % family.header.seq = 0
  supplied : ∀ i : family.layout.Key, (Link.multiplier (family.layout.layer i)).isSome

def Stream.Seal.atStep {axis : String} (z : Stream.Seal axis) (D : z.family.Windows) (d : z.family.Step) :
    Bound axis := ⟨⟨z.family.panel D d,z.linked,z.batch⟩,z.supplied⟩

private theorem link_plan {axis : String} {p : Plan} {u : Linked axis} (h : link axis p = .ok u) :
    u.plan = p := by
  unfold link at h
  split at h
  · split at h
    · cases h; rfl
    · dsimp only at h
      split at h <;> cases h
  · cases h

private theorem bound_plan {axis : String} {u : Linked axis} {v : Bound axis}
    (h : bindFactors u = .ok v) : v.plan = u.plan := by
  unfold bindFactors at h
  split at h <;> cases h
  rfl

private def packSeal {axis : String} (b : Stream) (v : Bound axis) (h : v.plan = b.layout) :
    {z : Stream.Seal axis // z.family = b} := by
  rcases v with ⟨⟨p,hp,hb⟩,hs⟩
  change p = b.layout at h
  subst p
  exact ⟨⟨b,hp,hb,hs⟩,rfl⟩

def Stream.close (axis : String) (b : Stream) : Except String {z : Stream.Seal axis // z.family = b} :=
  match h : link axis b.layout with
  | .error msg => .error msg
  | .ok u =>
    match e : bindFactors u with
    | .error msg => .error msg
    | .ok v => .ok (packSeal b v ((bound_plan e).trans (link_plan h)))

def compileOrderBound (c : Cert.Cert) : Except String (Stream.Seal c.axis) := do
  let b ← compileOrderOpen c
  return (← b.close c.axis).val

theorem Stream.Seal.origin {c : Cert.Cert} {z : Stream.Seal c.axis}
    (h : compileOrderBound c = .ok z) : compileOrderOpen c = .ok z.family := by
  unfold compileOrderBound at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h <;> try contradiction
  rename_i e
  split at h <;> try contradiction
  rename_i a ha
  cases h
  rw [a.property]
  exact e

end TensorEngine.Core.AdamCompile
