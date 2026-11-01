/- The Gaussian part of the general transpose/reuse row recursion. Its covariance is the input Gram matrix
   within each oriented matrix class, including singular Gram matrices and zero pivots. This supplies the square
   kernel used by the rectangular block embedding; `zG_eq_hatG_add` identifies it in the actual limit row. -/
import TensorEngine.Proofs.Programs.Degenerate.Kernel
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The Gaussian part of the row map, read at one common stage. -/
def hatG (u : ℕ) (θ : ParG u) (ξ : Fin u → ℝ) (a : Fin u) : ℝ :=
  mv (fun a b : Fin u => cholRec (cls mat tr) (gramG mat tr σ φ u θ) a b) ξ a

lemma hatG_pl (u : ℕ) (θ : ParG u) (a : Fin u) :
    Plx (fun ξ => hatG mat tr σ φ u θ ξ a) :=
  LocPL.of_pl (PseudoLipschitz.comp_mv (pseudoLipschitz_coord a) _)

lemma integrable_hatG_mul (u : ℕ) (θ : ParG u) (a b : Fin u) :
    Integrable (fun ξ => hatG mat tr σ φ u θ ξ a * hatG mat tr σ φ u θ ξ b) (stdPi u) :=
  integrable_mul_plx (hatG_pl mat tr σ φ u θ a) (hatG_pl mat tr σ φ u θ b)

lemma hasGaussianLaw_hatG (u : ℕ) (θ : ParG u) :
    HasGaussianLaw (hatG mat tr σ φ u θ) (stdPi u) := by
  let L : (Fin u → ℝ) →ₗ[ℝ] (Fin u → ℝ) :=
    { toFun := hatG mat tr σ φ u θ
      map_add' := by
        intro ξ η
        ext a
        simp [hatG, mv, mul_add, sum_add_distrib]
      map_smul' := by
        intro c ξ
        ext a
        simp [hatG, mv, Finset.mul_sum, mul_left_comm] }
  exact (IsGaussian.hasGaussianLaw_id (μ := stdG (Fin u))).map_fun
    (LinearMap.toContinuousLinearMap L)

lemma integral_hatG (u : ℕ) (θ : ParG u) (a : Fin u) :
    ∫ ξ, hatG mat tr σ φ u θ ξ a ∂stdPi u = 0 := by
  have hint : ∀ s : Fin u, Integrable (fun ξ : Fin u → ℝ => ξ s) (stdPi u) := fun s => by
    rw [← stdG_fin]
    exact (memLp_coord s).integrable (by norm_num)
  unfold hatG mv
  rw [integral_finsetSum _ fun s _ => (hint s).const_mul _]
  simp only [integral_const_mul, integral_coord, mul_zero, sum_const_zero]

/-- The Gaussian kernel is valid for every parameter value, with no rank assumption. -/
theorem hatG_kernel (hφ : JointPL φ) (u : ℕ) (θ : ParG u) (a b : Fin u) :
    ∫ ξ, hatG mat tr σ φ u θ ξ a * hatG mat tr σ φ u θ ξ b ∂stdPi u
      = if cls mat tr a = cls mat tr b then gramG mat tr σ φ u θ a b else 0 := by
  have hXpl : ∀ c, Plx fun ξ => inpM σ φ θ u c (zG mat tr σ φ u θ ξ) := fun c => by
    obtain ⟨L, p, h⟩ := (locPL_inp_zGM mat tr σ φ hφ θ c).pl_at
    exact LocPL.of_pl h
  let X : ℕ → plSub u := fun c =>
    ⟨fun ξ => inpM σ φ θ u c (zG mat tr σ φ u θ ξ), hXpl c⟩
  have hΓ : gramB (l2Form u) X = gramG mat tr σ φ u θ := rfl
  have hsymm : ∀ f g, l2Form u f g = l2Form u g f := fun f g => by
    simp only [l2Form_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ l2Form u f f := fun f => by
    rw [l2Form_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  unfold hatG
  rw [integral_mv_mul]
  by_cases hm : cls mat tr (a : ℕ) = cls mat tr b
  · rw [if_pos hm]
    rcases lt_trichotomy (b : ℕ) a with h | h | h
    · rw [← hΓ]
      exact cholRec_inner_offdiag0 (cls mat tr) (l2Form u) X hsymm hpos h a.isLt hm.symm
    · have hab : a = b := Fin.ext h.symm
      subst hab
      exact cholRec_inner_diag (cls mat tr) (gramG mat tr σ φ u θ) a.isLt
        (gram_radicand_nonneg (l2Form u) (cls mat tr) X hsymm hpos a)
    · have hsym : gramG mat tr σ φ u θ a b = gramG mat tr σ φ u θ b a := by
        simp only [gramG, mul_comm]
      rw [hsym, ← hΓ,
        ← cholRec_inner_offdiag0 (cls mat tr) (l2Form u) X hsymm hpos h b.isLt hm]
      exact sum_congr rfl fun t _ => mul_comm _ _
  · rw [if_neg hm]
    exact cholRec_inner_ne (cls mat tr) (gramG mat tr σ φ u θ) hm

lemma covariance_hatG (hφ : JointPL φ) (u : ℕ) (θ : ParG u) (a b : Fin u) :
    cov[fun ξ => hatG mat tr σ φ u θ ξ a, fun ξ => hatG mat tr σ φ u θ ξ b; stdPi u]
      = if cls mat tr a = cls mat tr b then gramG mat tr σ φ u θ a b else 0 := by
  have hG := hasGaussianLaw_hatG mat tr σ φ u θ
  rw [covariance_eq_sub
    (hG.eval (X := fun a ξ => hatG mat tr σ φ u θ ξ a) a).memLp_two
    (hG.eval (X := fun a ξ => hatG mat tr σ φ u θ ξ a) b).memLp_two,
    integral_hatG, integral_hatG, mul_zero, sub_zero]
  exact hatG_kernel mat tr σ φ hφ u θ a b

variable (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- At the limit parameters, the common-stage hat is the Gaussian term in `zG_decomp`. -/
lemma hatG_star_eq (hφ : JointPL φ) {K u k : ℕ} (hk : k < u) (ξ : Fin u → ℝ) :
    hatG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨k, hk⟩
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
          pg (thetaStarG mat tr σ φ ψ K u) 0 k s * eg ξ s else 0)
        + pg (thetaStarG mat tr σ φ ψ K u) 0 k k * eg ξ k := by
  let Γ := gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)
  have he : (∑ s : Fin u, cholRec (cls mat tr) Γ k s * ξ s)
      = ∑ s : Fin u, cholRec (cls mat tr) Γ k s * eg ξ s := by
    exact sum_congr rfl fun s _ => by rw [eg_of_lt ξ s]
  unfold hatG mv
  change (∑ s : Fin u, cholRec (cls mat tr) Γ k s * ξ s) = _
  rw [he, sum_fin_eq_range (fun s => cholRec (cls mat tr) Γ k s * eg ξ s),
    ← sum_range_add_sum_Ico _ (Nat.succ_le_of_lt hk), sum_range_succ]
  have htail : (∑ s ∈ Ico (k + 1) u, cholRec (cls mat tr) Γ k s * eg ξ s) = 0 := by
    refine sum_eq_zero fun s hs => ?_
    rw [cholRec_gt (cls mat tr) Γ (show k < s from (mem_Ico.mp hs).1), zero_mul]
  rw [htail, add_zero]
  have hlow : (∑ s ∈ range k, cholRec (cls mat tr) Γ k s * eg ξ s)
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
          pg (thetaStarG mat tr σ φ ψ K u) 0 k s * eg ξ s else 0 := by
    rw [← sum_fin_eq_range]
    refine sum_congr rfl fun s _ => ?_
    by_cases hs : cls mat tr s = cls mat tr k
    · rw [if_pos hs, pg_star_chol mat tr σ ψ hφ hk s.isLt.le]
    · rw [if_neg hs, cholRec_eq_zero_of_ne (cls mat tr) Γ hs, zero_mul]
  rw [hlow, pg_star_chol mat tr σ ψ hφ hk le_rfl]

/-- The actual transpose/reuse limit row is its Gaussian hat plus the revealed-direction correction. -/
theorem zG_eq_hatG_add (hφ : JointPL φ) {K u k : ℕ} (hu : u ≤ K) (hk : k < u)
    (ξ : Fin u → ℝ) :
    zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨k, hk⟩
      = hatG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ ⟨k, hk⟩
        + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            cxU mat tr σ φ ψ K u k t *
              sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) 1 t else 0 := by
  rw [hatG_star_eq mat tr σ φ ψ hφ hk ξ]
  exact zG_decomp mat tr σ φ ψ hφ hu hk ξ

end TensorEngine.Programs.GenX
