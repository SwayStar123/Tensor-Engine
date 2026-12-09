/- Soundness of the init-coherence reading (`Core/Coherence.lean`): where `coherenceDecided` is none, the op's coherent
   entry, and so every init-coherence read of the rules (`initCoherent`, `coherentSizeOf`, `averageCoherence`), is the
   recipe's default (`Assumptions.initCoherent` unset), which rests on nothing the engine decided. -/
import TensorEngine.Core.Coherence

namespace TensorEngine.Rules

theorem coherentEntry_default (env : Env) (h : env.coherenceDecided = none) :
    coherentEntry env.op env.ctx.assumptions = coherentEntry env.op { env.ctx.assumptions with initCoherent := none } := by
  unfold Env.coherenceDecided at h
  unfold coherentEntry
  split at h
  · rename_i entries he
    split at h
    · contradiction
    · rename_i hn
      rw [he]
      have : entries.find? (·.1 == env.op.outputName) = none := by
        rw [List.find?_eq_none]
        intro x hx hb
        exact hn (List.any_eq_true.mpr ⟨x, hx, hb⟩)
      simp [this]
  · rename_i he
    rw [he]

theorem initCoherent_default (env : Env) (h : env.coherenceDecided = none) :
    initCoherent env.op env.ctx.assumptions = initCoherent env.op { env.ctx.assumptions with initCoherent := none } := by
  unfold initCoherent coherentSummed
  rw [coherentEntry_default env h]

theorem coherentSizeOf_default (env : Env) (h : env.coherenceDecided = none) :
    coherentSizeOf env.op env.ctx.assumptions =
      coherentSizeOf env.op { env.ctx.assumptions with initCoherent := none } := by
  unfold coherentSizeOf coherentSummed
  rw [coherentEntry_default env h]

theorem averageCoherence_default (env : Env) (h : env.coherenceDecided = none) (otherwise : String) :
    averageCoherence env.op env.ctx.assumptions otherwise =
      averageCoherence env.op { env.ctx.assumptions with initCoherent := none } otherwise := by
  unfold averageCoherence averagedCoherent
  rw [coherentEntry_default env h]

end TensorEngine.Rules
