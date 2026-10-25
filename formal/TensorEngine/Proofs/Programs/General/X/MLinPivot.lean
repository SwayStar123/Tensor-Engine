/- Pivots of inputs that are linear in fixed row coordinates.

   If the limit inputs of u's class (u included) are ξ ↦ Σ_c a_s,c g_c(ξ) for a surjective coordinate map g, the earlier
   pivots of the class are nonzero and a_u is outside the span of the earlier a_s, then the pivot of u is nonzero
   (`pivot_ne_of_linear`): the limit directions of the class are fixed linear combinations of its inputs
   (`sg_dir_rec`), so the Gram-Schmidt residual is ξ ↦ Σ_c w_c g_c(ξ) with w ≠ 0, nonzero at a row g⁻¹(w), and its L²
   norm is the pivot (`pivot_sq_eq`). -/
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.General.X.MStein

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- The linear map w ↦ (ξ ↦ Σ_c w_c g_c(ξ)). -/
def linCoord {u m : ℕ} (g : (Fin u → ℝ) → Fin m → ℝ) : (Fin m → ℝ) →ₗ[ℝ] ((Fin u → ℝ) → ℝ) :=
  ∑ c, (LinearMap.proj c : (Fin m → ℝ) →ₗ[ℝ] ℝ).smulRight (fun ξ => g ξ c)

lemma linCoord_apply {u m : ℕ} (g : (Fin u → ℝ) → Fin m → ℝ) (w : Fin m → ℝ) (ξ : Fin u → ℝ) :
    linCoord g w ξ = ∑ c, w c * g ξ c := by
  simp [linCoord, Finset.sum_apply]

/-- The limit directions of u's class lie in the span of the class's limit inputs. -/
lemma dir_mem_span {u : ℕ} (θ : ParG u) :
    ∀ s < u, (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s) ∈ Submodule.span ℝ
      {f | ∃ t ≤ s, cls mat tr t = cls mat tr s ∧ f = fun ξ => inpM σ φ θ u t (zG mat tr σ φ u θ ξ)} := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs
  have he : (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s) = pg θ 3 s s •
      ((fun ξ => inpM σ φ θ u s (zG mat tr σ φ u θ ξ)) - ∑ t : Fin s, if cls mat tr t = cls mat tr s then
        pg θ 0 s t • (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 t) else 0) := by
    funext ξ
    rw [sg_dir_rec mat tr σ φ hs θ ξ]
    simp only [Pi.smul_apply, Pi.sub_apply, Finset.sum_apply, smul_eq_mul]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs <;> simp
  rw [he]
  refine Submodule.smul_mem _ _ (Submodule.sub_mem _ (Submodule.subset_span ⟨s, le_rfl, rfl, rfl⟩)
    (Submodule.sum_mem _ fun t _ => ?_))
  split_ifs with hc
  · refine Submodule.smul_mem _ _ (Submodule.span_mono ?_ (ih t t.isLt (t.isLt.trans hs)))
    rintro f ⟨r, hr, hrc, rfl⟩
    exact ⟨r, hr.trans t.isLt.le, hrc.trans hc, rfl⟩
  · exact Submodule.zero_mem _

/-- **Pivot of linear inputs.** If the limit inputs of u's class are linear, ξ ↦ Σ_c a_s,c g_c(ξ), in a surjective
    coordinate map g, the earlier pivots of the class are nonzero, and a_u is not in the span of the earlier a_s, then
    the limit pivot of u is nonzero. -/
theorem pivot_ne_of_linear (hφ : JointPL φ) {K u m : ℕ} (hu : u < K)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s ≠ 0)
    (g : (Fin u → ℝ) → Fin m → ℝ) (hg : Function.Surjective g) (a : ℕ → Fin m → ℝ)
    (hX : ∀ s ≤ u, cls mat tr s = cls mat tr u → ∀ ξ,
      inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) = ∑ c, a s c * g ξ c)
    (ha : a u ∉ Submodule.span ℝ (a '' {s | s < u ∧ cls mat tr s = cls mat tr u})) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  set V := Submodule.span ℝ (a '' {s | s < u ∧ cls mat tr s = cls mat tr u})
  -- the earlier directions are images of the span
  have hD : ∀ s : Fin u, cls mat tr s = cls mat tr u →
      (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s) ∈ V.map (linCoord g) := by
    intro s hs
    refine Submodule.span_le.2 ?_ (dir_mem_span mat tr σ θ s s.isLt)
    rintro f ⟨t, ht, htc, rfl⟩
    refine ⟨a t, Submodule.subset_span ⟨t, ⟨lt_of_le_of_lt ht s.isLt, htc.trans hs⟩, rfl⟩, ?_⟩
    funext ξ
    rw [linCoord_apply, hX t (ht.trans s.isLt.le) (htc.trans hs) ξ]
  have hsum : (fun ξ => ∑ s : Fin u, if cls mat tr s = cls mat tr u then
      cholRec (cls mat tr) (gramG mat tr σ φ u θ) u s * sg (stG mat tr σ φ u θ ξ) 1 s else 0) ∈ V.map (linCoord g) := by
    have : (fun ξ => ∑ s : Fin u, if cls mat tr s = cls mat tr u then
        cholRec (cls mat tr) (gramG mat tr σ φ u θ) u s * sg (stG mat tr σ φ u θ ξ) 1 s else 0)
        = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          cholRec (cls mat tr) (gramG mat tr σ φ u θ) u s • (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 s) else 0 := by
      funext ξ
      simp only [Finset.sum_apply]
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs <;> simp
    rw [this]
    refine Submodule.sum_mem _ fun s _ => ?_
    split_ifs with hc
    · exact Submodule.smul_mem _ _ (hD s hc)
    · exact Submodule.zero_mem _
  obtain ⟨v, hv, hvf⟩ := hsum
  -- the residual is linear in g with coefficients a_u − v ≠ 0
  have hres : ∀ ξ, resStar mat tr σ φ ψ K u ξ = ∑ c, (a u c - v c) * g ξ c := by
    intro ξ
    have h1 := congrFun hvf ξ
    rw [linCoord_apply] at h1
    unfold resStar
    rw [hX u le_rfl rfl ξ, ← h1, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun c _ => by ring
  have hw : a u - v ≠ 0 := fun h => ha (by rw [sub_eq_zero.1 h]; exact hv)
  obtain ⟨c0, hc0⟩ : ∃ c, (a u - v) c ≠ 0 := by
    by_contra h
    push Not at h
    exact hw (funext h)
  obtain ⟨y, hy⟩ := hg (a u - v)
  have hry : resStar mat tr σ φ ψ K u y ≠ 0 := by
    rw [hres, hy]
    refine (Finset.sum_pos' (fun c _ => mul_self_nonneg _) ⟨c0, Finset.mem_univ _, ?_⟩).ne'
    simp only [Pi.sub_apply] at hc0 ⊢
    exact mul_self_pos.2 hc0
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K u
  have := isOpenPosMeasure_stdPi u
  have hpos := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := y)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hry hry)
  by_contra h0
  have hsq := pivot_sq_eq mat tr σ ψ hφ hu hprev
  rw [h0] at hsq
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at hsq
  exact absurd hsq hpos.ne'

end TensorEngine.Programs.GenX
