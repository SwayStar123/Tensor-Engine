/- One RMS calculus for both normalizations. In the head the moments are
   finite sums of row components. In the stream they are population reads. -/
import TensorEngine.Proofs.LocalHead.Code
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.NormLimit.ScaleFn
import TensorEngine.OpsReal.Rope

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

variable {Tag Vec : Type} {P : Tag → Prop} {d h : ℕ} {ε : ℝ}

def mean (x : Fin d → Code P Vec) : Code P Vec :=
  linear (fun _ => 1 / d) x

@[simp] lemma val_mean (ρ : Env Tag Vec) (x : Fin d → Code P Vec) :
    val ρ (mean x) = (∑ j, val ρ (x j)) / d := by
  rw [mean, val_linear, ← Finset.mul_sum]
  ring

def normalize (he : 0 < ε) (ms x : Code P Vec) : Code P Vec :=
  x * applyLip (NormNet.sN_lip he) ms

/-- u is the cotangent *after* multiplying by the gain; ux is mean(u x). -/
def normBack (he : 0 < ε) (ms ux u x : Code P Vec) : Code P Vec :=
  let r := applyLip (NormNet.sN_lip he) ms
  u * r - x * ux * r * r * r

lemma val_normalize (ρ : Env Tag Vec) (he : 0 < ε) {ms x : Code P Vec}
    {X : Fin d → ℝ} {i : Fin d} (hm : val ρ ms = Ops.meanSquare d X) (hx : val ρ x = X i) :
    val ρ (normalize he ms x) = Ops.rmsnorm ε X i := by
  rw [normalize, val_mul, val_applyLip, hm, hx, NormNet.sN_of_nonneg _ (Ops.meanSquare_nonneg _ _)]
  rfl

lemma val_normBack (ρ : Env Tag Vec) (he : 0 < ε) {ms ux u x : Code P Vec}
    {U X : Fin d → ℝ} {i : Fin d} (hm : val ρ ms = Ops.meanSquare d X)
    (hd : val ρ ux = (∑ j, U j * X j) / d) (hu : val ρ u = U i) (hx : val ρ x = X i) :
    val ρ (normBack he ms ux u x) = Ops.rmsnormVjp ε U X i := by
  simp only [normBack, val_sub, val_mul, val_applyLip, hm, hd, hu, hx,
    NormNet.sN_of_nonneg _ (Ops.meanSquare_nonneg _ _), Ops.rmsnormVjp_apply]
  ring

def localMS (x : Fin d → Code P Vec) : Code P Vec :=
  mean fun i => x i * x i

lemma val_localMS (ρ : Env Tag Vec) (x : Fin d → Code P Vec) :
    val ρ (localMS x) = Ops.meanSquare d (fun i => val ρ (x i)) := by
  simp [localMS, Ops.meanSquare_eq, sq]

/-- Q/K normalization before RoPE, gain-free as in the trace. -/
def rms (he : 0 < ε) (x : Fin d → Code P Vec) (i : Fin d) : Code P Vec :=
  normalize he (localMS x) (x i)

def rmsBack (he : 0 < ε) (u x : Fin d → Code P Vec) (i : Fin d) : Code P Vec :=
  normBack he (localMS x) (mean fun j => u j * x j) (u i) (x i)

@[simp] theorem val_rms (ρ : Env Tag Vec) (he : 0 < ε) (x : Fin d → Code P Vec) (i : Fin d) :
    val ρ (rms he x i) = Ops.rmsnorm ε (fun j => val ρ (x j)) i :=
  val_normalize ρ he (val_localMS ρ x) rfl

@[simp] theorem val_rmsBack (ρ : Env Tag Vec) (he : 0 < ε) (u x : Fin d → Code P Vec) (i : Fin d) :
    val ρ (rmsBack he u x i) =
      Ops.rmsnormVjp ε (fun j => val ρ (u j)) (fun j => val ρ (x j)) i :=
  val_normBack ρ he (val_localMS ρ x) (by simp) rfl rfl

/-- Rotate-half on the *last*, fixed dimension. inv = true gives the transpose. -/
def rotate (freq : Fin h → ℝ) (scale : ℝ) (inv : Bool) (t : ℕ) (x : Fin (h+h) → Code P Vec) :
    Fin (h+h) → Code P Vec :=
  let θ := Ops.ropeTurn freq scale inv t
  Fin.addCases
    (fun j => x (Fin.castAdd h j) * const (Real.cos (θ j)) - x (Fin.natAdd h j) * const (Real.sin (θ j)))
    (fun j => x (Fin.castAdd h j) * const (Real.sin (θ j)) + x (Fin.natAdd h j) * const (Real.cos (θ j)))

@[simp] theorem val_rotate (ρ : Env Tag Vec) (freq : Fin h → ℝ) (scale : ℝ) (inv : Bool)
    (t : ℕ) (x : Fin (h+h) → Code P Vec) (i : Fin (h+h)) :
    val ρ (rotate freq scale inv t x i) =
      Ops.ropeFreq freq scale inv t (fun j => val ρ (x j)) i := by
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · simp only [rotate, Fin.addCases_left, Ops.ropeFreq_left, val_sub, val_mul, val_const]
  · simp only [rotate, Fin.addCases_right, Ops.ropeFreq_right, val_add, val_mul, val_const]

end TensorEngine.Programs.AdamNet.LocalHead
