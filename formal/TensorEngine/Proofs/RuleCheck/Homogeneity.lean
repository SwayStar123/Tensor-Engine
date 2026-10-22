/- Homogeneity of the identity-shaped primitive rules.  These statements use `forwardPrim` itself,
   rather than a second description of the rules. -/
import TensorEngine.Rules.Model

namespace TensorEngine.Rules

private theorem forwardPrim_identity_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (hkind : op.kind = "stream" ∨ op.kind = "depth_stack" ∨ op.kind = "stop_gradient") :
    (forwardPrim op [x.add shift] p ctx).run effects = .ok ([x.add shift], effects) := by
  rcases hkind with h | h | h <;> simp [forwardPrim, h, nth, need] <;> rfl

/-- The shipped `stream` rule is covariant under an arbitrary common exponent shift. -/
theorem forwardPrim_stream_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (h : op.kind = "stream") :
    (forwardPrim op [x.add shift] p ctx).run effects = .ok ([x.add shift], effects) :=
  forwardPrim_identity_homogeneous op x shift p ctx effects (Or.inl h)

/-- The shipped `depth_stack` rule is covariant under an arbitrary common exponent shift. -/
theorem forwardPrim_depthStack_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (h : op.kind = "depth_stack") :
    (forwardPrim op [x.add shift] p ctx).run effects = .ok ([x.add shift], effects) :=
  forwardPrim_identity_homogeneous op x shift p ctx effects (Or.inr (Or.inl h))

/-- The shipped `stop_gradient` forward rule is covariant under an arbitrary common exponent shift. -/
theorem forwardPrim_stopGradient_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (h : op.kind = "stop_gradient") :
    (forwardPrim op [x.add shift] p ctx).run effects = .ok ([x.add shift], effects) :=
  forwardPrim_identity_homogeneous op x shift p ctx effects (Or.inr (Or.inr h))

end TensorEngine.Rules
