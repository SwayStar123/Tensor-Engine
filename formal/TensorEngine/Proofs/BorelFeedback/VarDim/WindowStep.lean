import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowMatrixTails
import TensorEngine.Proofs.BorelFeedback.VarDim.FixedInduction

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- The same terminal transfer allows nearby deterministic stage-zero seeds. -/
lemma active_master_uniform {J : Finset (Fin L)} {B : Set (Row L)} {x₀ : Row L}
    (hB : IsCompact B) (hx₀ : x₀ ∈ B) (hseed : InitialSeedSlots P J x₀)
    (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (c : C) {f : Row K × Row L → ℝ} (hf : Admitted P p q (P.classTest c f)) :
    UniformWindowTails P v p F q J B x₀ K c f := by
  have hs := active_prefix_induction_uniform hB hx₀ hseed h hl K le_rfl
  have hD := seeded_window_rate_algebra (F := F) J B x₀
  have hr := family_window_transfer hD h le_rfl hs c hf
  have hm : Measurable (P.classTest c f) := by
    cases q <;> exact hf.1
  exact family_matrix_terminal_rate hD (valid_jointBorel h) c hm hr hs.2.2

/-- Terminal assembly from the shared prefix induction. -/
lemma active_master (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (c : C) {f : Row K × Row L → ℝ} (hf : Admitted P p q (P.classTest c f)) :
    P.Tails F v K c f (fun _ => p) (restrictDraw P v p q K) :=
  let hs := active_prefix_induction h hl K le_rfl
  have hr := active_window_transfer h le_rfl hs c hf
  have hB := valid_jointBorel h
  by
    cases q with
    | restricted =>
      exact family_matrix_terminal_rate (q := .restricted) (p := p) (v := v)
        (fixed_window_rate_algebra (F := F)) hB c hf.1 hr hs.2.2
    | hybrid dead b =>
      exact family_matrix_terminal_rate (q := .hybrid dead b) (p := p) (v := v)
        (fixed_window_rate_algebra (F := F)) hB c hf.1 hr hs.2.2

end TensorEngine.BorelFeedback.VarDim
