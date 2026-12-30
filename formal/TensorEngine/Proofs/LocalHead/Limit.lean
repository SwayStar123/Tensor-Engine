/- Joint tests of the Ops forward and backward arrays at trained rows. -/
import TensorEngine.Proofs.LocalHead.Head
import TensorEngine.Proofs.LocalHead.Stream
import TensorEngine.Proofs.AdamNet.ProductLimit

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Mat] [Fintype Vec] {P : Tag → Prop}
  {net : Net Tag Mat Vec} {G S h T t D : ℕ}

/-- The group in the executed Adam pass, with no row independence or rank
    hypothesis. Select arbitrary channels, positions and forward/reverse ports. -/
theorem trained_group (hp : net.Poly) (hw : net.WF) (ht : t ≤ T) (b : Config h)
    (x : Group G S h (Code P Vec)) (a : Fin D → Port G) (p : Fin D → Fin S) (c : Fin D → Fin (h+h))
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} {d : ℕ} (hf : Limits.PseudoLipschitz f L d) :
    RowStats (M := net.nMat T)
      (fun _ W i =>
        let s := net.exRun T W t
        f fun j => execute b (read (atRow net s.W s.w i) x) (a j) (p j) (c j))
      (∫ ξ, f (fun j => net.productRow T t (compile b x (a j) (p j) (c j)).expr ξ)
        ∂stdPi (2 * net.K T)) := by
  simp_rw [← val_compile]
  exact Net.poly_avg_limit hp hw (fun j => ((compile b x (a j) (p j) (c j)).expr, t))
    (fun j => ⟨(compile b x (a j) (p j) (c j)).poly, ht⟩) hf

end TensorEngine.Programs.AdamNet.LocalHead
