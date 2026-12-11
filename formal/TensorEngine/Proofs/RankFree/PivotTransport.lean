import TensorEngine.Proofs.RankFree.SinglePivotDefs
import TensorEngine.Proofs.RankFree.AnswerTransport
import TensorEngine.Proofs.RankFree.ExecMoments

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- A Borel statistic of the first k answers has the same fast bound on either space. -/
lemma res_bdd_of_answers {k : ℕ} (hX : GenX.Meas P.input)
    (f : ∀ n, (Fin n → Row k) → ℝ) (hf : ∀ n, Measurable (f n))
    (h : Mode.fast.bdd fun n W => f n (GenX.ansR P.mat P.tr P.input k W)) :
    ResBdd fun n E => f n (GenX.ansS P.mat P.tr P.input k E) := by
  obtain ⟨B, hB⟩ := h
  refine ⟨B, ?_⟩
  have he (n : ℕ) :
      Limits.weightLaw n k {E | B < f n (GenX.ansS P.mat P.tr P.input k E)} =
        matsLaw M n {W | B < f n (GenX.ansR P.mat P.tr P.input k W)} := by
    let S : Set (Fin n → Row k) := {a | B < f n a}
    have hS : MeasurableSet S := measurableSet_lt measurable_const (hf n)
    change Limits.weightLaw n k (GenX.ansS P.mat P.tr P.input k ⁻¹' S) =
      matsLaw M n (GenX.ansR P.mat P.tr P.input k ⁻¹' S)
    rw [← Measure.map_apply (GenX.measurable_ansS P.mat P.tr P.input hX k) hS,
      ← answer_law_eq P.mat P.tr P.input hX,
      Measure.map_apply (GenX.measurable_ansR P.mat P.tr P.input hX k) hS]
  simpa only [he] using hB

/-- Pivot measurability at any earlier use, via the existing Cholesky calculus. -/
lemma measurable_pivot_from_rows {k n : ℕ} (hX : GenX.Meas P.input) (t : ℕ)
    {Ω : Type*} [MeasurableSpace Ω] {G : Ω → Fin n → Row k} (hG : Measurable G) :
    Measurable (fun ω => gsNrm (cls P.mat P.tr) (GenX.xin P.input (G ω)) t) := by
  simp only [(gs_chol (cls P.mat P.tr) _ t).2]
  exact measurable_cholRec (cls P.mat P.tr)
    (fun a b => measurable_ip (GenX.measurable_xin_of hX hG a) (GenX.measurable_xin_of hX hG b)) t t

/-- Evaluation of the substituted gate using an arbitrary row array and its answers. -/
def Program.substitutedOn {n k t : ℕ} (ht : t < k) (G A : Fin n → Row k) : Row n :=
  let p := gsNrm (cls P.mat P.tr) (GenX.xin P.input G) t
  fun i => P.φ k (Function.update (G i) ⟨t, ht⟩ (G i ⟨t, ht⟩ - p * A i ⟨t, ht⟩),
    fun l => P.emp G l)

lemma Program.substitutedOn_measurable {k t n : ℕ} {S : Set ℕ} (hm : P.Mixed S) (hk : k < K)
    (ht : t < k) {Ω : Type*} [MeasurableSpace Ω] {G A : Ω → Fin n → Row k}
    (hG : Measurable G) (hA : Measurable A) :
    Measurable fun ω => P.substitutedOn ht (G ω) (A ω) := by
  have hX := input_measurable P S hm
  have hp := measurable_pivot_from_rows P hX t hG
  apply measurable_pi_iff.2
  intro i
  have hg := (measurable_pi_apply i).comp hG
  have ha := (measurable_pi_apply i).comp hA
  let j : Fin k := ⟨t, ht⟩
  let v (ω : Ω) := G ω i j - gsNrm (cls P.mat P.tr) (GenX.xin P.input (G ω)) t * A ω i j
  have hv : Measurable v := ((measurable_pi_apply j).comp hg).sub
    (hp.mul ((measurable_pi_apply j).comp ha))
  have hu : Measurable (fun ω => Function.update (G ω i) j (v ω)) := by
    change Measurable ((fun p : Row k × ℝ => Function.update p.1 j p.2) ∘
      (fun ω => (G ω i, v ω)))
    exact measurable_update'.comp (hg.prodMk hv)
  exact (hm.gate k hk).1.comp (hu.prodMk
    (measurable_pi_iff.2 fun l => (P.emp_measurable S hm n k l).comp hG))

end TensorEngine.Programs.RankFree
