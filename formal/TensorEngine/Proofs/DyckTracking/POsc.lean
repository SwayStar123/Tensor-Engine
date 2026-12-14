/- Parametrised oscillations (P484 (14)-(16)): jet-valued families on a parameter cube, reducing to `Osc` at no parameters. -/
import TensorEngine.Proofs.DyckTracking.JetCalc
import TensorEngine.Proofs.DyckTracking.Kernel

open MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {k p : ℕ} {A : ℝ} {q : ℕ} {w : Mask p → ℕ → ℝ} {F : Row k → Jet p}

/-- Mixed parameter derivatives indexed by masks, each with the growth of `Osc` and coordinate oscillations of
mask-monotone weights (the downward envelope (16)). -/
structure POsc (A : ℝ) (q : ℕ) (w : Mask p → ℕ → ℝ) (F : Row k → Jet p) : Prop where
  nonneg : 0 ≤ A
  weights : ∀ a i, 0 ≤ w a i
  mono : ∀ i, Monotone fun a => w a i
  meas : JM F
  reg : ∀ u, JReg (F u)
  growth : ∀ u a x, inside x → |F u a x| ≤ A * (1 + ‖u‖)^q
  osc : ∀ j < k, ∀ u v, apart j u v → ∀ a x, inside x →
    |F u a x - F v a x| ≤ A * w a j * (1 + ‖(u,v)‖)^q

/-- The regularity of a parametrised test that the local sampling event reads: measurable, absolutely continuous jets and
polynomial growth, without oscillation. -/
structure PFam (A : ℝ) (q : ℕ) (F : Row k → Jet p) : Prop where
  nonneg : 0 ≤ A
  meas : JM F
  reg : ∀ u, JReg (F u)
  growth : ∀ u a x, inside x → |F u a x| ≤ A * (1 + ‖u‖)^q

lemma POsc.toPFam (h : POsc A q w F) : PFam A q F :=
  ⟨h.nonneg, h.meas, h.reg, h.growth⟩

/-- One mask and one parameter of a parametrised family is a measurable test of polynomial growth. -/
lemma PFam.at (h : PFam A q F) (a : Mask p) {x : Param p} (hx : inside x) :
    Measurable (fun u => F u a x) ∧ ∀ u, |F u a x| ≤ A * (1 + ‖u‖)^q :=
  ⟨(h.meas a).comp (measurable_id.prodMk measurable_const), fun u => h.growth u a x hx⟩

lemma POsc.relax {A' : ℝ} (h : POsc A q w F) (hA : A ≤ A') : POsc A' q w F where
  nonneg := h.nonneg.trans hA
  weights := h.weights
  mono := h.mono
  meas := h.meas
  reg := h.reg
  growth u a x hx := (h.growth u a x hx).trans (mul_le_mul_of_nonneg_right hA (by positivity))
  osc j hj u v huv a x hx := (h.osc j hj u v huv a x hx).trans
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hA (h.weights a j)) (by positivity))

/-- One mask and one parameter of a parametrised family is an `Osc`. -/
lemma POsc.at (h : POsc A q w F) (a : Mask p) {x : Param p} (hx : inside x) :
    Osc A q (w a) fun u => F u a x where
  meas := (h.meas a).comp (measurable_id.prodMk measurable_const)
  nonneg := h.nonneg
  weights := h.weights a
  growth u := h.growth u a x hx
  osc j hj u v huv := h.osc j hj u v huv a x hx

/-- Without parameters an `Osc` is a parametrised family. -/
lemma Osc.toPOsc {f : Row k → ℝ} {w : Mask 0 → ℕ → ℝ} (h : Osc A q (w (base 0)) f) (hw : ∀ a, w a = w (base 0)) :
    POsc A q w fun u _ _ => f u where
  nonneg := h.nonneg
  weights a i := by rw [hw a]; exact h.weights i
  mono i := fun a b _ => by
    show w a i ≤ w b i
    rw [hw a, hw b]
  meas _ := h.meas.comp measurable_fst
  reg _ := trivial
  growth u _ _ _ := h.growth u
  osc j hj u v huv a x _ := by rw [hw a]; exact h.osc j hj u v huv

/-- The inactive branch: evaluation at the zero coordinate. -/
lemma POsc.dead {F : Row (k+1) → Jet p} (h : POsc A q w F) : POsc A q w fun u => F (append u 0) where
  nonneg := h.nonneg
  weights := h.weights
  mono := h.mono
  meas a := (h.meas a).comp (((measurable_snoc k).comp (measurable_fst.prodMk measurable_const)).prodMk
    measurable_snd)
  reg u := h.reg _
  growth u a x hx := by
    have h1 : ‖append u 0‖ ≤ ‖u‖ + |(0 : ℝ)| := Limits.norm_snoc_le u 0
    simp only [abs_zero, add_zero] at h1
    exact (h.growth _ a x hx).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith) q) h.nonneg)
  osc j hj u v huv a x hx := by
    have ha : apart j (append u 0) (append v 0) := by
      intro i hi
      cases i using Fin.lastCases with
      | last => simp [append]
      | cast i => simpa [append] using huv i hi
    refine (h.osc j (by omega) _ _ ha a x hx).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      ?_ q) (mul_nonneg h.nonneg (h.weights a j)))
    have := snoc_pair u v (y := 0) (z := 0) le_rfl
    simp only [abs_zero, add_zero] at this
    linarith

end TensorEngine.DyckTracking
