/- `parity_t_even_w_odd`: under R ↦ -R the frozen-residual gradient (R L)ᵀ r0 and an odd step ψ change sign, so the
   tangent T = -R L d is even and the second jet W = R (dᵀ Q_i d)_i odd; a law invariant under the flip averages an odd
   function to zero. -/
import TensorEngine.Generated.KappaKernel

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaKernel

variable {Ω : Type*} [MeasureSpace Ω]

local instance {m n : Type*} [Countable m] [Countable n] : SecondCountableTopology (Matrix m n ℝ) :=
  inferInstanceAs (SecondCountableTopology (m → n → ℝ))

/-- An odd function of the flipped variable has mean zero under a flip-invariant law. -/
lemma integral_odd {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] [AddGroup α] (X : Ω → α) (Y : Ω → β)
    (F : α × β → ℝ) (hF : Measurable F) (hodd : ∀ x y, F (-x, y) = -F (x, y))
    (h : IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω))) : ∫ ω, F (X ω, Y ω) = 0 := by
  have e := (h.comp hF).integral_eq
  simp only [Function.comp_def, hodd, integral_neg] at e
  linarith

set_option maxHeartbeats 1000000 in
theorem parity_t_even_w_odd : parity_t_even_w_odd_identity := by
  refine ⟨?_, ?_⟩
  · intro K n P ψ η r0 hψ d T W
    have hd : ∀ R L, d (-R) L = -d R L := by
      intro R L
      simp only [d, Matrix.neg_mul, Matrix.transpose_neg, Matrix.neg_mulVec, hψ, smul_neg]
    refine ⟨fun R L Q => ⟨?_, ?_⟩, ?_⟩
    · simp only [T, hd, Matrix.neg_mul, Matrix.neg_mulVec, Matrix.mulVec_neg, neg_neg]
    · simp only [W, hd, Matrix.neg_mulVec, Matrix.mulVec_neg, dotProduct_neg, neg_dotProduct, neg_neg]
    · intro Ω _ _ R L Q hmeas h
      have hcont : Continuous (fun x : Matrix (Fin K) (Fin n) ℝ × Matrix (Fin n) (Fin P) ℝ =>
          Matrix.mulVec (x.1 * x.2).transpose r0) := by fun_prop
      have hdm : Measurable (fun x : Matrix (Fin K) (Fin n) ℝ × Matrix (Fin n) (Fin P) ℝ => d x.1 x.2) :=
        (hmeas.comp hcont.measurable).const_smul η
      have hW : ∀ R L Q, r0 ⬝ᵥ W R L Q = r0 ⬝ᵥ Matrix.mulVec R (fun i => d R L ⬝ᵥ Matrix.mulVec (Q i) (d R L)) :=
        fun _ _ _ => rfl
      have hodd : ∀ R L Q, r0 ⬝ᵥ W (-R) L Q = -(r0 ⬝ᵥ W R L Q) := fun R L Q => by
        simp only [W, hd, Matrix.neg_mulVec, Matrix.mulVec_neg, dotProduct_neg, neg_dotProduct, neg_neg]
      clear_value W T d
      have hG : Continuous (fun x : Matrix (Fin K) (Fin n) ℝ × (Fin n → Matrix (Fin P) (Fin P) ℝ) × (Fin P → ℝ) =>
          r0 ⬝ᵥ Matrix.mulVec x.1 (fun i => x.2.2 ⬝ᵥ Matrix.mulVec (x.2.1 i) x.2.2)) := by fun_prop
      have hg : Measurable (fun x : Matrix (Fin K) (Fin n) ℝ × Matrix (Fin n) (Fin P) ℝ ×
          (Fin n → Matrix (Fin P) (Fin P) ℝ) => (x.1, x.2.2, d x.1 x.2.1)) :=
        measurable_fst.prodMk (measurable_snd.snd.prodMk (hdm.comp (measurable_fst.prodMk measurable_snd.fst)))
      have hF : Measurable (fun x : Matrix (Fin K) (Fin n) ℝ × Matrix (Fin n) (Fin P) ℝ ×
          (Fin n → Matrix (Fin P) (Fin P) ℝ) => r0 ⬝ᵥ W x.1 x.2.1 x.2.2) := by
        simp only [hW]
        exact hG.measurable.comp hg
      have key := integral_odd (Ω := Ω) R (fun ω => (L ω, Q ω)) (fun x => r0 ⬝ᵥ W x.1 x.2.1 x.2.2) hF
        (fun R' y => hodd R' y.1 y.2)
      exact key h
  · intro Ω _ _ K n R A h H hid k
    have hF : Measurable (fun x : Matrix (Fin K) (Fin n) ℝ × Matrix (Fin n) (Fin n) ℝ × (Fin n → ℝ) =>
        Matrix.mulVec (x.1 * x.2.1 * x.1.transpose * H) (Matrix.mulVec x.1 x.2.2) k) := by
      have : Continuous (fun x : Matrix (Fin K) (Fin n) ℝ × Matrix (Fin n) (Fin n) ℝ × (Fin n → ℝ) =>
          Matrix.mulVec (x.1 * x.2.1 * x.1.transpose * H) (Matrix.mulVec x.1 x.2.2) k) := by fun_prop
      exact this.measurable
    exact integral_odd R (fun ω => (A ω, h ω))
      (fun x => Matrix.mulVec (x.1 * x.2.1 * x.1.transpose * H) (Matrix.mulVec x.1 x.2.2) k) hF
      (fun R' y => by simp [Matrix.neg_mul, Matrix.mul_neg, Matrix.transpose_neg, Matrix.neg_mulVec,
        Matrix.mulVec_neg]) hid

end KappaKernel
end TensorEngine
