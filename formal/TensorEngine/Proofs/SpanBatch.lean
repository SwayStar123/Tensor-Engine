import TensorEngine.Generated.SpanBatch

namespace TensorEngine

open Programs.GenX.SpanBatch

theorem span_batch_limit_identity_holds : span_batch_limit_identity := by
  intro C F form act dact dl η hB ha hd ⟨Bd, hdB⟩ hl hcont t ht b hb
  exact output_limit form ha hd hdB hl hB hcont ht hb

theorem span_batch_linear_filters_identity_holds : span_batch_linear_filters_identity := by
  intro C act dact dl η lr β wd hB ha hd ⟨Bd, hdB⟩ hl
  constructor
  · dsimp only
    intro t ht b hb
    exact output_limit ((Programs.LinearFilter.sgd lr).span C.B) ha hd hdB hl hB
      (fun _ _ _ _ => continuousAt_const) ht hb
  · dsimp only
    intro t ht b hb
    exact output_limit ((Programs.LinearFilter.heavyBall lr β wd).span C.B) ha hd hdB hl hB
      (fun _ _ _ _ => continuousAt_const) ht hb

end TensorEngine
