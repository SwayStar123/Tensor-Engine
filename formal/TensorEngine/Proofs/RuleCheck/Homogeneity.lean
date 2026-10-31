/- Homogeneity of the identity-shaped primitive rules.  These statements use `forwardPrim` itself,
   rather than a second description of the rules. -/
import TensorEngine.Rules.Claims.ConcatForward
import TensorEngine.Rules.Forward

namespace TensorEngine.Rules

private theorem forwardPrim_identity_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (hkind : op.kind = "stream" ∨ op.kind = "depth_stack" ∨ op.kind = "stop_gradient") :
    (forwardPrim op [x.add shift] p ctx).run effects =
      ((forwardPrim op [x] p ctx).run effects).map
        (fun result => (result.1.map (·.add shift), result.2)) := by
  rcases hkind with h | h | h <;> simp [forwardPrim, h, nth, need] <;> rfl

theorem forwardPrim_stream_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (h : op.kind = "stream") :
    (forwardPrim op [x.add shift] p ctx).run effects =
      ((forwardPrim op [x] p ctx).run effects).map
        (fun result => (result.1.map (·.add shift), result.2)) :=
  forwardPrim_identity_homogeneous op x shift p ctx effects (Or.inl h)

theorem forwardPrim_depthStack_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (h : op.kind = "depth_stack") :
    (forwardPrim op [x.add shift] p ctx).run effects =
      ((forwardPrim op [x] p ctx).run effects).map
        (fun result => (result.1.map (·.add shift), result.2)) :=
  forwardPrim_identity_homogeneous op x shift p ctx effects (Or.inr (Or.inl h))

theorem forwardPrim_stopGradient_homogeneous
    (op : OpInfo) (x shift : Exp) (p : Option ParamScales) (ctx : Ctx) (effects : Effects)
    (h : op.kind = "stop_gradient") :
    (forwardPrim op [x.add shift] p ctx).run effects =
      ((forwardPrim op [x] p ctx).run effects).map
        (fun result => (result.1.map (·.add shift), result.2)) :=
  forwardPrim_identity_homogeneous op x shift p ctx effects (Or.inr (Or.inr h))

end TensorEngine.Rules
