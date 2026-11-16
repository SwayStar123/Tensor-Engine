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

theorem parity_t_even_w_odd : parity_t_even_w_odd_identity := by
  refine ⟨?_, ?_, ?_⟩
  · intro K n P Ξ _ d hd W
    have hodd : ∀ R ξ Q, W (-R) ξ Q = -W R ξ Q := fun R ξ Q => by
      simp only [W, hd, Matrix.neg_mulVec, Matrix.mulVec_neg, dotProduct_neg, neg_dotProduct, neg_neg]
    refine ⟨hodd, ?_⟩
    intro Ω _ _ R ξ Q r' hdm h
    have hW : ∀ R ξ Q, W R ξ Q = Matrix.mulVec R (fun i => d R ξ ⬝ᵥ Matrix.mulVec (Q i) (d R ξ)) :=
      fun _ _ _ => rfl
    clear_value W
    have hG : Continuous (fun x : (Matrix (Fin K) (Fin n) ℝ × (Fin n → Matrix (Fin P) (Fin P) ℝ) × (Fin K → ℝ)) ×
        (Fin P → ℝ) => x.1.2.2 ⬝ᵥ Matrix.mulVec x.1.1 (fun i => x.2 ⬝ᵥ Matrix.mulVec (x.1.2.1 i) x.2)) := by
      fun_prop
    have hg : Measurable (fun x : Matrix (Fin K) (Fin n) ℝ × Ξ × (Fin n → Matrix (Fin P) (Fin P) ℝ) × (Fin K → ℝ) =>
        ((x.1, x.2.2.1, x.2.2.2), d x.1 x.2.1)) :=
      (measurable_fst.prodMk (measurable_snd.snd.fst.prodMk measurable_snd.snd.snd)).prodMk
        (hdm.comp (measurable_fst.prodMk measurable_snd.fst))
    have hF : Measurable (fun x : Matrix (Fin K) (Fin n) ℝ × Ξ × (Fin n → Matrix (Fin P) (Fin P) ℝ) × (Fin K → ℝ) =>
        x.2.2.2 ⬝ᵥ W x.1 x.2.1 x.2.2.1) := by
      simp only [hW]
      exact hG.measurable.comp hg
    have key := integral_odd (Ω := Ω) R (fun ω => (ξ ω, Q ω, r' ω))
      (fun x => x.2.2.2 ⬝ᵥ W x.1 x.2.1 x.2.2.1) hF (fun R y => by rw [hodd, dotProduct_neg])
    exact key h
  · intro K n P B ψ η hψ d
    have hd : ∀ R ξ, d (-R) ξ = -d R ξ := by
      intro R ξ
      simp only [d, Matrix.neg_mul, Matrix.transpose_neg, Matrix.neg_mulVec, Finset.sum_neg_distrib, hψ, smul_neg]
    refine ⟨hd, fun R ξ L' => ?_, fun hm => ?_⟩
    · rw [hd, Matrix.neg_mul, Matrix.neg_mulVec, Matrix.mulVec_neg, neg_neg]
    · have hc : Continuous (fun x : Matrix (Fin K) (Fin n) ℝ ×
          ((Fin B → Matrix (Fin n) (Fin P) ℝ) × (Fin B → Fin K → ℝ)) =>
          ∑ b, Matrix.mulVec (x.1 * x.2.1 b).transpose (x.2.2 b)) := by fun_prop
      exact (hm.comp hc.measurable).const_smul η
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
