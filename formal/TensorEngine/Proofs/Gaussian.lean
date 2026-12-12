/- Proofs of the generated claim statements of area Gaussian (`TensorEngine/Generated/Gaussian.lean`, generated
   from `tensor_engine/claims/gaussian.py`). One `<claim>_identity_holds` per claim; `TensorEngine/Axioms/Gaussian.lean`
   checks they use no `sorry`. General lemmas are in `Proofs/Gaussian/Basic.lean`. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Gaussian
import TensorEngine.Proofs.Gaussian.Basic
import TensorEngine.Proofs.Limits.Defs

open MeasureTheory ProbabilityTheory Matrix

namespace TensorEngine

namespace GaussianCond

/-- The variance-1 law is the Limits area's weight law (same nested product measure). -/
theorem law_one_eq_weightLaw (n m : ℕ) : law n m 1 = Limits.weightLaw n m := rfl

end GaussianCond

open GaussianCond

theorem gaussian_conditioning_one_sided_identity_holds : gaussian_conditioning_one_sided_identity := by
  intro n m k v X hX
  have hobs : ∀ W : Fin n → Fin m → ℝ,
      Matrix.of (fun i a => Ops.linear 1 W (Xᵀ a) i) = Matrix.of W * X := by
    intro W
    ext i a
    simp [Ops.linear_apply, Matrix.mul_apply]
  have hdec : ∀ W : Fin n → Fin m → ℝ,
      Matrix.of W = Matrix.of W * X * (Xᵀ * X)⁻¹ * Xᵀ + Matrix.of W * perp X := by
    intro W
    simp only [perp, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
    abel
  have hind0 := indepFun_sandwich v (1 : Matrix (Fin n) (Fin n) ℝ) X (1 : Matrix (Fin n) (Fin n) ℝ)
    (perp X) (Or.inr (transpose_mul_perp X hX))
  let T : Matrix (Fin n) (Fin k) ℝ → Fin k → Fin n → ℝ := fun M a i => M i a
  have hT : Measurable T := by unfold T; fun_prop
  have hind1 := hind0.comp hT measurable_id
  have e1 : T ∘ sandwich (1 : Matrix (Fin n) (Fin n) ℝ) X
      = fun W : Fin n → Fin m → ℝ => fun a => Ops.linear 1 W (Xᵀ a) := by
    funext W a i
    have := congrFun (congrFun (hobs W) i) a
    simp only [Matrix.of_apply] at this
    simp only [Function.comp_apply, T, sandwich, Matrix.one_mul]
    rw [this]
  have e2 : (id ∘ sandwich (1 : Matrix (Fin n) (Fin n) ℝ) (perp X))
      = fun W : Fin n → Fin m → ℝ => Matrix.of W * perp X := by
    funext W
    simp [sandwich]
  rw [e1, e2] at hind1
  refine ⟨fun W => by rw [hobs W]; exact hdec W, hind1, ?_⟩
  let F : (Fin k → Fin n → ℝ) × Matrix (Fin n) (Fin m) ℝ → (Fin k → Fin n → ℝ) × Matrix (Fin n) (Fin m) ℝ :=
    fun x => (x.1, Matrix.of (fun i a => x.1 a i) * (Xᵀ * X)⁻¹ * Xᵀ + x.2)
  have hF : Measurable F := by
    refine Measurable.prodMk measurable_fst (Measurable.of_eval_matrix _ fun i j => ?_)
    simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.of_apply]
    fun_prop
  have hf : Measurable (fun W : Fin n → Fin m → ℝ => fun a => Ops.linear 1 W (Xᵀ a)) := by
    rw [← e1]
    exact hT.comp (measurable_sandwich _ _)
  have hg : Measurable (fun W : Fin n → Fin m → ℝ => Matrix.of W * perp X) := by
    refine Measurable.of_eval_matrix _ fun i j => ?_
    simp only [Matrix.mul_apply, Matrix.of_apply]
    fun_prop
  have hmap := map_eq_of_indepFun (μ := law n m v) hf hg hind1 hF
  have e : (fun W : Fin n → Fin m → ℝ => (fun a => Ops.linear 1 W (Xᵀ a), Matrix.of W))
      = fun W => F ((fun a => Ops.linear 1 W (Xᵀ a)), Matrix.of W * perp X) := by
    funext W
    simp only [F]
    rw [hobs W, ← hdec W]
  rw [e, hmap]

theorem gaussian_conditioning_two_sided_identity_holds : gaussian_conditioning_two_sided_identity := by
  intro n m k l v X Y hX hY
  dsimp only
  have hobsX : ∀ W : Fin n → Fin m → ℝ,
      (Matrix.of (fun a => Ops.linear 1 W (Xᵀ a)))ᵀ = Matrix.of W * X := by
    intro W
    ext i a
    simp [Ops.linear_apply, Matrix.mul_apply]
  have hobsY : ∀ W : Fin n → Fin m → ℝ,
      Matrix.of (fun c => Ops.linearT 1 W (Yᵀ c)) = Yᵀ * Matrix.of W := by
    intro W
    ext c j
    simp [Ops.linearT_apply, Matrix.mul_apply]
  have hdec : ∀ W : Fin n → Fin m → ℝ,
      Matrix.of W = Matrix.of W * X * (Xᵀ * X)⁻¹ * Xᵀ + Y * (Yᵀ * Y)⁻¹ * (Yᵀ * Matrix.of W)
        - Y * (Yᵀ * Y)⁻¹ * Yᵀ * (Matrix.of W * X) * (Xᵀ * X)⁻¹ * Xᵀ
        + perp Y * Matrix.of W * perp X := by
    intro W
    simp only [perp, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, Matrix.mul_assoc]
    abel
  have hYperp : Yᵀ * (perp Y)ᵀ = 0 := by
    rw [← Matrix.transpose_mul, perp_mul Y hY, Matrix.transpose_zero]
  have hXperp := transpose_mul_perp X hX
  -- the three pieces: W X, Yᵀ W P_X^⊥, P_Y^⊥ W P_X^⊥
  have h12 := indepFun_sandwich v (1 : Matrix (Fin n) (Fin n) ℝ) X Yᵀ (perp X) (Or.inr hXperp)
  have h123 := indepFun_sandwich_pair v (1 : Matrix (Fin n) (Fin n) ℝ) X Yᵀ (perp X) (perp Y) (perp X)
    (Or.inr hXperp) (Or.inl hYperp)
  simp only [sandwich_eq, Matrix.one_mul] at h12 h123
  -- the observations are a function of the first two pieces
  let Φ : Matrix (Fin n) (Fin k) ℝ × Matrix (Fin l) (Fin m) ℝ → (Fin k → Fin n → ℝ) × (Fin l → Fin m → ℝ) :=
    fun d => (fun a i => d.1 i a, fun c j => (Yᵀ * d.1 * (Xᵀ * X)⁻¹ * Xᵀ + d.2) c j)
  have hΦ : Measurable Φ := by
    refine Measurable.prodMk ?_ ?_
    · fun_prop
    · refine measurable_pi_iff.2 fun c => measurable_pi_iff.2 fun j => ?_
      simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply]
      fun_prop
  have hobs : ∀ W : Fin n → Fin m → ℝ,
      ((fun a => Ops.linear 1 W (Xᵀ a)), (fun c => Ops.linearT 1 W (Yᵀ c)))
        = Φ (Matrix.of W * X, Yᵀ * Matrix.of W * perp X) := by
    intro W
    have hx := hobsX W
    have hy := hobsY W
    refine Prod.ext ?_ ?_
    · funext a i
      have := congrFun (congrFun hx i) a
      simpa [Φ] using this
    · funext c j
      have hyw : Yᵀ * Matrix.of W
          = Yᵀ * (Matrix.of W * X) * (Xᵀ * X)⁻¹ * Xᵀ + Yᵀ * Matrix.of W * perp X := by
        simp only [perp, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc]
        abel
      have := congrFun (congrFun (hy.trans hyw) c) j
      simpa [Φ] using this
  have h4 := h123.comp hΦ measurable_id
  have e4 : Φ ∘ (fun W : Fin n → Fin m → ℝ => (Matrix.of W * X, Yᵀ * Matrix.of W * perp X))
      = fun W => ((fun a => Ops.linear 1 W (Xᵀ a)), (fun c => Ops.linearT 1 W (Yᵀ c))) := by
    funext W
    exact (hobs W).symm
  rw [e4] at h4
  refine ⟨fun W => ?_, h12, h123, h4, ?_⟩
  · rw [hobsX W, hobsY W]
    exact hdec W
  let F : ((Fin k → Fin n → ℝ) × (Fin l → Fin m → ℝ)) × Matrix (Fin n) (Fin m) ℝ →
      ((Fin k → Fin n → ℝ) × (Fin l → Fin m → ℝ)) × Matrix (Fin n) (Fin m) ℝ :=
    fun x => (x.1, (Matrix.of x.1.1)ᵀ * (Xᵀ * X)⁻¹ * Xᵀ + Y * (Yᵀ * Y)⁻¹ * Matrix.of x.1.2
      - Y * (Yᵀ * Y)⁻¹ * Yᵀ * (Matrix.of x.1.1)ᵀ * (Xᵀ * X)⁻¹ * Xᵀ + x.2)
  have hF : Measurable F := by
    refine Measurable.prodMk measurable_fst (Measurable.of_eval_matrix _ fun i j => ?_)
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.mul_apply, Matrix.of_apply, Matrix.transpose_apply]
    fun_prop
  have hf : Measurable (fun W : Fin n → Fin m → ℝ =>
      ((fun a => Ops.linear 1 W (Xᵀ a)), (fun c => Ops.linearT 1 W (Yᵀ c)))) := by
    rw [← e4]
    refine hΦ.comp (Measurable.prodMk ?_ ?_)
    · have h := measurable_sandwich (1 : Matrix (Fin n) (Fin n) ℝ) X
      simpa [sandwich_eq] using h
    · exact measurable_sandwich Yᵀ (perp X)
  have hg : Measurable (fun W : Fin n → Fin m → ℝ => perp Y * Matrix.of W * perp X) := by
    refine Measurable.of_eval_matrix _ fun i j => ?_
    simp only [Matrix.mul_apply, Matrix.of_apply]
    fun_prop
  have hmap := map_eq_of_indepFun (μ := law n m v) hf hg h4 hF
  have e : (fun W : Fin n → Fin m → ℝ =>
      (((fun a => Ops.linear 1 W (Xᵀ a)), (fun c => Ops.linearT 1 W (Yᵀ c))), Matrix.of W))
      = fun W => F (((fun a => Ops.linear 1 W (Xᵀ a)), (fun c => Ops.linearT 1 W (Yᵀ c))),
          perp Y * Matrix.of W * perp X) := by
    funext W
    simp only [F]
    rw [hobsX W, hobsY W, ← hdec W]
  rw [e, hmap]

theorem gaussian_conditioning_projections_identity_holds : gaussian_conditioning_projections_identity := by
  intro n m v P Q hPt hPP hQt hQQ
  have h1 : Pᵀ * (1 - P) = 0 := by rw [hPt, Matrix.mul_sub, Matrix.mul_one, hPP, sub_self]
  have h2 : Q * (1 - Q)ᵀ = 0 := by
    rw [Matrix.transpose_sub, Matrix.transpose_one, hQt, Matrix.mul_sub, Matrix.mul_one, hQQ, sub_self]
  have hind := indepFun_sandwich_pair v (1 : Matrix (Fin n) (Fin n) ℝ) P Q
    (1 : Matrix (Fin m) (Fin m) ℝ) (1 - Q) (1 - P) (Or.inr h1) (Or.inl h2)
  simp only [sandwich, Matrix.one_mul, Matrix.mul_one] at hind
  refine ⟨hind, ?_⟩
  let F : (Matrix (Fin n) (Fin m) ℝ × Matrix (Fin n) (Fin m) ℝ) × Matrix (Fin n) (Fin m) ℝ →
      (Matrix (Fin n) (Fin m) ℝ × Matrix (Fin n) (Fin m) ℝ) × Matrix (Fin n) (Fin m) ℝ :=
    fun x => (x.1, x.1.1 + x.1.2 * (1 - P) + x.2)
  have hF : Measurable F := by
    refine Measurable.prodMk measurable_fst (Measurable.of_eval_matrix _ fun i j => ?_)
    simp only [Matrix.add_apply, Matrix.mul_apply]
    fun_prop
  have hdec : ∀ W : Fin n → Fin m → ℝ,
      Matrix.of W = Matrix.of W * P + Q * Matrix.of W * (1 - P) + (1 - Q) * Matrix.of W * (1 - P) := by
    intro W
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul]
    abel
  have hf : Measurable (fun W : Fin n → Fin m → ℝ => (Matrix.of W * P, Q * Matrix.of W)) := by
    refine Measurable.prodMk (Measurable.of_eval_matrix _ fun i j => ?_)
      (Measurable.of_eval_matrix _ fun i j => ?_) <;>
    · simp only [Matrix.mul_apply, Matrix.of_apply]
      fun_prop
  have hg : Measurable (fun W : Fin n → Fin m → ℝ => (1 - Q) * Matrix.of W * (1 - P)) := by
    refine Measurable.of_eval_matrix _ fun i j => ?_
    simp only [Matrix.mul_apply, Matrix.of_apply]
    fun_prop
  have hmap := map_eq_of_indepFun (μ := law n m v) hf hg hind hF
  have e : (fun W : Fin n → Fin m → ℝ => ((Matrix.of W * P, Q * Matrix.of W), Matrix.of W))
      = fun W => F ((Matrix.of W * P, Q * Matrix.of W), (1 - Q) * Matrix.of W * (1 - P)) := by
    funext W
    simp only [F]
    rw [← hdec W]
  rw [e, hmap]

theorem gaussian_conditioning_rank_one_identity_holds : gaussian_conditioning_rank_one_identity := by
  intro n m v κ x hx
  have hs : (∑ j, x j ^ 2) ≠ 0 := by
    intro h0
    apply hx
    funext j
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (x i))).1 h0 j (Finset.mem_univ j)
    simpa using this
  set Pp : Matrix (Fin m) (Fin m) ℝ := 1 - (∑ j, x j ^ 2)⁻¹ • Matrix.vecMulVec x x with hPp
  let col : Matrix (Fin m) (Fin 1) ℝ := Matrix.of fun j _ => x j
  have horth : colᵀ * Pp = 0 := by
    ext a j
    have hsum : ∑ l, x l * ((∑ i, x i ^ 2)⁻¹ * (x l * x j)) = x j := by
      have : ∑ l, x l * ((∑ i, x i ^ 2)⁻¹ * (x l * x j))
          = (∑ i, x i ^ 2)⁻¹ * (∑ l, x l ^ 2) * x j := by
        rw [mul_assoc, Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun l _ => ?_
        ring
      rw [this, inv_mul_cancel₀ hs, one_mul]
    simp only [hPp, col, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Matrix.sub_apply,
      Matrix.one_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul, mul_sub, Finset.sum_sub_distrib,
      Matrix.zero_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, hsum, sub_self]
  have hind0 := indepFun_sandwich v (1 : Matrix (Fin n) (Fin n) ℝ) col (1 : Matrix (Fin n) (Fin n) ℝ) Pp
    (Or.inr horth)
  let T : Matrix (Fin n) (Fin 1) ℝ → Fin n → ℝ := fun M i => M i 0 * κ
  have hT : Measurable T := by unfold T; fun_prop
  have hind1 := hind0.comp hT measurable_id
  have e1 : T ∘ sandwich (1 : Matrix (Fin n) (Fin n) ℝ) col = fun W => Ops.linear κ W x := by
    funext W i
    simp [T, col, sandwich, Ops.linear_apply, Matrix.mul_apply]
  have e2 : id ∘ sandwich (1 : Matrix (Fin n) (Fin n) ℝ) Pp = fun W => Matrix.of W * Pp := by
    funext W
    simp [sandwich]
  rw [e1, e2] at hind1
  have hf : Measurable (fun W : Fin n → Fin m → ℝ => Ops.linear κ W x) := by
    rw [← e1]
    exact hT.comp (measurable_sandwich _ _)
  have hg : Measurable (fun W : Fin n → Fin m → ℝ => Matrix.of W * Pp) := by
    rw [← e2]
    exact measurable_id.comp (measurable_sandwich _ _)
  rw [(indepFun_iff_map_prod_eq_prod_map_map hf.aemeasurable hg.aemeasurable).1 hind1, map_linear_law]

theorem adaptive_gaussian_identity_holds : adaptive_gaussian_identity := by
  intro A X _ _ _ q x m b hb k
  exact open Gaussian.AdaptiveQueries in
    ⟨measurable_observe q k, measurable_projection q k, measurable_residual q k,
    measurable_measuredPart q b k, fun h => ⟨rfl, projection_spec q x k h⟩,
    fun G => measuredPart_eq q x m G hb k, adaptive_gaussian q x m hb k⟩

theorem adaptive_matrix_gaussian_identity_holds : adaptive_matrix_gaussian_identity := by
  intro M N X _ _ _ _ _ q x m b hb k
  exact ⟨q.measurable_affineKnownPart_joint m b k, q.measurable_inputProjection_joint k,
    q.measurable_outputProjection_joint k,
    fun h => ⟨q.inputProjection_spec x h, q.outputProjection_spec x h⟩,
    q.transcript_apply x k, q.affineKnownPart_add_residual x m hb k,
    Gaussian.AdaptiveQueries.adaptive_affine_matrix_gaussian q x m hb k⟩

end TensorEngine
