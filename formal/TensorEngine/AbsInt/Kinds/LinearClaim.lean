/- claims.LINEAR_INIT_FORWARD's identity at a use the engine decides (`Claim.per_use`): the hypotheses are what
   `measurable.independent_of_weight` establishes there, in the abstract interpreter's terms (the weight `p` a draw
   whose rows come from its own source, the input a function of sources `D` without `p`), plus the model premises the
   engine documents but does not check: the sources mutually independent (`Sources`: the init draws and the data) and
   the input's mean square integrable (finite second moments). -/
import TensorEngine.AbsInt.Kinds.Linear

namespace TensorEngine.AbsInt

open MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω]

/-- **`linear_init_forward` at a decided use**: rows of second moment `s²` from the draw `p` (`SrcRows`) against an
    input of the sources `D ∌ p` with an integrable mean square give, on every output row of the executed
    `Ops.linear`, E y_i² = k² s² ∑_l E x_l² (`linear_init_forward_identity_holds`, its independence hypothesis from
    `freshRows_of_srcRows`). -/
theorem linear_init_forward_of_sources {μ : Measure Ω} [IsProbabilityMeasure μ] {S : String → ℝ → MeasurableSpace Ω}
    (hS : Sources S μ) {p : String} {D : List String} (hp : p ∉ D) {d m : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ}
    {W : ℝ → Ω → ℕ → ℕ → ℝ} {s kf : ℝ → ℝ} {N : ℝ} (hW : SrcRows S μ p d m W s N)
    (hv : Measurable[⨆ l ∈ D, S l N] fun ω (l : Fin (d N)) => v N ω l)
    (hms : Integrable (fun ω => ms (d N) (v N ω)) μ) (i : Fin (m N)) :
    ∫ ω, (Ops.linear (kf N) (fun (i' : Fin (m N)) (l : Fin (d N)) => W N ω i' l) (fun l => v N ω l) i) ^ 2 ∂μ
      = kf N ^ 2 * (s N ^ 2 * ∑ l : Fin (d N), ∫ ω, v N ω l ^ 2 ∂μ) := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  obtain ⟨hx, hrow⟩ := freshRows_of_srcRows hS hp hW hv hms
  exact linear_init_forward_identity_holds (m N) (d N) (kf N) (s N) (fun i' l ω => W N ω i' l) (fun l ω => v N ω l) i
    (hrow i).1 hx (hrow i).2.1 (hrow i).2.2.1 (hrow i).2.2.2

end TensorEngine.AbsInt
