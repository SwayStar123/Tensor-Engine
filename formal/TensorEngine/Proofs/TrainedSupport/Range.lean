/- Steering the *whole* Z, not just Ẑ. In each matrix/orientation class we can
   simultaneously prescribe all outputs to be a multiple of the corresponding
   inputs at another row. Includes arbitrary reuse, transposes and singular Grams. -/
import TensorEngine.Proofs.Programs.Degenerate.Rank

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (hφ : JointPL φ) (hψ : JointPL ψ) (hm : MomentFree φ)
include hφ hψ hm

/-- Pass an exact relation in the frozen execution to every point of the limit row. -/
private lemma limit_rel {k : ℕ} (β : ℕ → ℝ) (F : ℕ → (Fin K → ℝ) → ℝ) (hp : ∀ a, Plx (F a))
    (h : ∀ n (W : Idx M n → ℝ) i, let u := gvarsT mat tr (xM σ φ ψ) n K W i
      F k u = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * F s u else 0)
    (ξ : Fin K → ℝ) :
    let z := zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ
    F k z = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * F s z else 0 := by
  let f := fun z => F k z - ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * F s z else 0
  have hf : Plx f := by
    refine LocPL.sub (hp k) (LocPL.finset_sum (F := fun (s : Fin k) (_ : ℝ) z =>
      if cls mat tr s = cls mat tr k then β s * F s z else 0) _ fun s _ => ?_)
    split
    · exact LocPL.mul (LocPL.const _) (hp _)
    · exact LocPL.const _
  have hz : ∀ n (W : Idx M n → ℝ) i, f (gvarsT mat tr (xM σ φ ψ) n K W i) = 0 :=
    fun n W i => sub_eq_zero.mpr (h n W i)
  have ho := pivotsOK_of_rankStable mat tr σ (rankStableG_of_momentFree mat tr σ hφ hψ hm K) K
  obtain ⟨_, _, hsq⟩ := (hf.mul hf).pl
  refine sub_eq_zero.mp (mul_self_eq_zero.mp
    (limit_zero_of_avg mat tr σ hφ hψ le_rfl ho hsq (fun u => mul_self_nonneg (f u)) ?_ ξ))
  intro ε hε
  simp [hz, hε.not_ge]

/-- Every singular use obeys one and the same exact relation on limit inputs and outputs. -/
private lemma same_rel {k : ℕ} (hk : k < K)
    (hz : pg (thetaStarG mat tr σ φ ψ K K) 0 k k = 0) :
    let θ := thetaStarG mat tr σ φ ψ K K
    ∃ β : ℕ → ℝ, ∀ ξ,
      let z := zG mat tr σ φ K θ ξ
      (eg z k = ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * eg z s else 0) ∧
      (inpM σ φ θ K k z = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
        β s * inpM σ φ θ K s z else 0) := by
  intro θ
  rw [pg_star_chol mat tr σ ψ hφ hk le_rfl, chol_stage mat tr σ ψ hφ hk] at hz
  obtain ⟨β, hβ⟩ := exact_of_momentFree mat tr σ hφ hψ
    (degMomentFree_of_momentFree mat tr σ φ ψ hm K) k hk hz
  refine ⟨β, fun ξ => ⟨limit_rel mat tr σ hφ hψ hm β (fun a z => eg z a)
    (fun a => locPL_eg a) (fun n W i => gvar_rel_of_input_rel mat tr _ hk W β (hβ n W) i) ξ,
    limit_rel mat tr σ hφ hψ hm β (inpM σ φ θ K) ?_ ?_ ξ⟩⟩
  · intro a
    exact locPL_inpM σ φ hφ (P := fun _ : ℝ => θ) (fun _ _ _ => LocPL.const _)
      (u := fun _ z => z) (fun j => plx_coord j) a
  · intro n W i
    let X : InMap := xM σ φ ψ
    have e (a : ℕ) (ha : a ≤ k) :
        inpM σ φ θ K a (gvarsT mat tr X n K W i) = xin X (gvarsT mat tr X n k W) a i := by
      rw [← xin_gvarsT_stage mat tr X ha hk.le]
      unfold X
      rw [xin_xM σ φ ψ _ (ha.trans hk.le) i, inpM,
        dite_eq_left (ha.trans hk.le)]
      exact congrArg (σ a * ·) (hm a _ _ _)
    dsimp only [X]
    rw [e k le_rfl, hβ n W i]
    exact sum_congr rfl fun s _ => by rw [e s s.isLt.le]

/-- Classwise probing. The output history can be steered to sample the input history,
    with one source point and one multiplier per matrix and orientation. Crucially this
    conclusion is about Z including the projection corrections, even at zero pivots. -/
theorem probe_classes (a : Fin M → Bool → ℝ) (x : Fin M → Bool → Fin K → ℝ) :
    let θ := thetaStarG mat tr σ φ ψ K K
    let Z := zG mat tr σ φ K θ
    ∃ ξ, ∀ k (hk : k < K), Z ξ ⟨k, hk⟩ =
      a (mat k) (tr k) * inpM σ φ θ K k (Z (x (mat k) (tr k))) := by
  intro θ Z
  classical
  let β := fun k => if h : k < K ∧ pg θ 0 k k = 0 then
    (same_rel mat tr σ hφ hψ hm h.1 h.2).choose else fun _ => 0
  have rel (k) (hk : k < K) (h0 : pg θ 0 k k = 0) :
      β k = (same_rel mat tr σ hφ hψ hm hk h0).choose := dite_eq_left ⟨hk, h0⟩
  let g : Fin K → ℝ := fun k =>
    a (mat k) (tr k) * inpM σ φ θ K k (Z (x (mat k) (tr k)))
  suffices ∃ ξ, Z ξ = g by
    obtain ⟨ξ, e⟩ := this
    exact ⟨ξ, fun k hk => congrFun e ⟨k, hk⟩⟩
  refine rowmap_surj mat tr σ φ θ β ?_ g ?_
  · intro k hk h0 ξ
    rw [rel k hk h0]
    exact ((same_rel mat tr σ hφ hψ hm hk h0).choose_spec ξ).1
  · intro k hk h0
    rw [rel k hk h0, eg_fin _ hk]
    dsimp only [g]
    have h := ((same_rel mat tr σ hφ hψ hm hk h0).choose_spec (x (mat k) (tr k))).2
    rw [h, mul_sum]
    refine sum_congr rfl fun s _ => ?_
    split_ifs with hc
    · obtain ⟨h₁, h₂⟩ := (cls_eq_iff mat tr).mp hc
      rw [eg_fin _ (s.isLt.trans hk)]
      dsimp only
      rw [h₁, h₂, mul_left_comm]
    · rw [mul_zero]

end TensorEngine.Programs.GenX
