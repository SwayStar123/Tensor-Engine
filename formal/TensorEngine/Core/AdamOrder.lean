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
