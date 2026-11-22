import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.SchedulesWd

open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

variable {H d B : ℕ}

/-- The optional threshold caps the divisor in the printed TP4b rule [eq:update_eqn_grad_clip]. -/
inductive Rule (H : ℕ) where
  | unscaled
  | update (threshold : Option (Layer H → ℝ))
  | current (threshold : Option (Layer H → ℝ))

def cap (θ : Option (Layer H → ℝ)) (l : Layer H) (r : ℝ) : ℝ :=
  match θ with
  | none => r
  | some v => min r (v l)

def Rule.exponent (mode : Rule H) (p : AbcdParam (H+1)) (l : Layer H) : ℝ :=
  match mode with
  | .unscaled => 0
  | .update _ => NT.countExponent l
  | .current _ => NT.countExponent l - p.b l

def Rule.param (mode : Rule H) (p : AbcdParam (H+1)) : AbcdParam (H+1) :=
  { p with c := fun l => p.c l - mode.exponent p l }

def Rule.divisor (mode : Rule H) (l : Layer H) (updateNorm weightNorm : ℝ) : ℝ :=
  match mode with
  | .unscaled => 1
  | .update θ => cap θ l updateNorm
  | .current θ => cap θ l weightNorm

/-- Both Frobenius norms are measured on the actual finite tensors [TP4b:2410–2417,2549–2555]. -/
def Rule.finite (mode : Rule H) (p : AbcdParam (H+1)) : Divisor H d :=
  fun n _ w u l =>
    let scale := (n : ℝ) ^ mode.exponent p l
    scale * mode.divisor l (Real.sqrt (layerSum (fun e => u e ^ 2) l) / scale)
      (Real.sqrt (layerSum (fun e => w e ^ 2) l) / scale)

/-- Adding the norm exponent recovers the original physical learning rate [defn:NTPgradclip, defn:muPgradclip, defn:muPgradclip2]. -/
theorem effective_step (mode : Rule H) (p : AbcdParam (H+1)) (l : Layer H)
    (n : ℕ) (hn : 0 < n) (ν : ℝ) :
    (n : ℝ) ^ (-((mode.param p).a l + (mode.param p).c l)) /
        ((n : ℝ) ^ mode.exponent p l * ν) =
      (n : ℝ) ^ (-(p.a l + p.c l)) / ν := by
  sorry

/-- The default engine decay radius makes the per-step shrink invariant [eq:update_eqn_weight_decay]. -/
theorem coupled_decay_scale (c : ℝ) (n : ℕ) (hn : 0 < n) (η λwd : ℝ) (hη : η ≠ 0) :
    (η * (n : ℝ) ^ (-c)) * (λwd / η * (n : ℝ) ^ c) = λwd := by
  sorry

/-- The engine's default radius sets q = 0 in its certified coupled decay exponent [TP4b:2336–2344]. -/
theorem default_decay_exponent (N c : ℝ) (hN : 0 < N) :
    (N ^ (0 : ℝ)) ^ 2 / N ^ (-c) = N ^ c := by
  simpa using SchedWd.scaling N 0 (-c) hN

/-- The whole-tensor RMS multiplier used by Clipped.execute in update_norms.py. -/
def engineMultiplier (threshold rms : ℝ) : ℝ := (max 1 (rms / threshold))⁻¹

/-- A limiting RMS gives the executed engine clip factor, including at threshold equality. -/
theorem engine_clip_limit {r : ℕ → ℝ} {q θ : ℝ} (hθ : 0 < θ)
    (h : Filter.Tendsto r Filter.atTop (nhds q)) :
    Filter.Tendsto (fun n => engineMultiplier θ (r n)) Filter.atTop (nhds (engineMultiplier θ q)) ∧
      (q ≤ θ → engineMultiplier θ q = 1) := by
  sorry

end TensorEngine.TP4bLimits.Clip
