/- Generic tools for the pivots of a NETSOR⊤+ program (any matrices, transposes, input and moment maps), beyond round
   2's later-use pivot lemma `pivot_ne_of_dep` (which needs a row coordinate that comes after EVERY earlier use of the
   class):

   * `pivot_ne_of_shift`: the pivot of use u is nonzero if two rows exist that give the same inputs to every earlier
     use of u's class but different inputs to u (the Gram-Schmidt residual is x̃^u − Σ c_s x̃^s with constants c_s, so
     it cannot vanish identically).
   * `exists_coords`: finitely many row coordinates j_0 < .. < j_(m−1) with nonzero slopes (pivots) can be moved so
     that the G-var of each takes any prescribed value, the other coordinates being unchanged (triangular: move them in
     increasing order; the G-var of j_k is affine in its own coordinate and does not read later coordinates).
   * `zG_congr_lt`: the G-vars below j do not read the row coordinates from j on. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MPivot

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **Pivot from two rows.** If the earlier pivots of u's class are nonzero and two rows ξ, ξ' give every earlier use of
    u's class the same limit input but give u different ones, the pivot of u is nonzero. -/
theorem pivot_ne_of_shift (hφ : JointPL φ) {K u : ℕ} (hu : u < K)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s ≠ 0)
    (hdep : ∃ ξ ξ' : Fin u → ℝ,
      (∀ s < u, cls mat tr s = cls mat tr u →
        inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ')
          = inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)) ∧
      inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ')
        ≠ inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 := by
  obtain ⟨ξ, ξ', hsame, hne⟩ := hdep
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  have hdir : ∀ s : ℕ, s < u → cls mat tr s = cls mat tr u →
      sg (stG mat tr σ φ u θ ξ') 1 s = sg (stG mat tr σ φ u θ ξ) 1 s := by
    intro s
    induction s using Nat.strong_induction_on with
    | _ s ih =>
    intro hs hc
    have key : ∀ t : Fin s, (if cls mat tr t = cls mat tr s then pg θ 0 s t * sg (stG mat tr σ φ u θ ξ') 1 t else 0)
        = (if cls mat tr t = cls mat tr s then pg θ 0 s t * sg (stG mat tr σ φ u θ ξ) 1 t else 0) := by
      intro t
      split_ifs with hct
      · rw [ih t t.isLt (t.isLt.trans hs) (hct.trans hc)]
      · rfl
    rw [sg_dir_rec mat tr σ φ hs θ ξ', sg_dir_rec mat tr σ φ hs θ ξ, hsame s hs hc,
      Finset.sum_congr rfl fun t _ => key t]
  have hres : resStar mat tr σ φ ψ K u ξ' ≠ resStar mat tr σ φ ψ K u ξ := by
    unfold resStar
    have hsum : (∑ s : Fin u, if cls mat tr s = cls mat tr u then
          cholRec (cls mat tr) (gramG mat tr σ φ u θ) u s * sg (stG mat tr σ φ u θ ξ') 1 s else 0)
        = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          cholRec (cls mat tr) (gramG mat tr σ φ u θ) u s * sg (stG mat tr σ φ u θ ξ) 1 s else 0 := by
      refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs with hc
      · rw [hdir s s.isLt hc]
      · rfl
    rw [hsum]
    intro h
    exact hne (by linarith)
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K u
  have hnz : ∃ y, resStar mat tr σ φ ψ K u y ≠ 0 := by
    by_cases h0 : resStar mat tr σ φ ψ K u ξ = 0
    · exact ⟨_, fun h => hres (h.trans h0.symm)⟩
    · exact ⟨ξ, h0⟩
  obtain ⟨y, hy⟩ := hnz
  have := isOpenPosMeasure_stdPi u
  have hpos := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi u) (x := y)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hy hy)
  by_contra h0
  have hsq := pivot_sq_eq mat tr σ ψ hφ hu hprev
  rw [h0] at hsq
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at hsq
  exact absurd hsq hpos.ne'

/-- The G-vars below j do not read the row coordinates from j on. -/
lemma zG_congr_lt {u : ℕ} (θ : ParG u) (ξ ξ' : Fin u → ℝ) (j : ℕ)
    (h : ∀ i : Fin u, (i : ℕ) < j → ξ' i = ξ i) (i : Fin u) (hi : (i : ℕ) < j) :
    zG mat tr σ φ u θ ξ' i = zG mat tr σ φ u θ ξ i := by
  have hs : (i : ℕ) + 1 ≤ u := i.isLt
  have hcs : i = Fin.castLE hs (Fin.last i) := rfl
  unfold zG
  rw [hcs, stG_castLE, stG_castLE]
  have : (fun c : Fin (i + 1) => ξ' (Fin.castLE hs c)) = fun c : Fin (i + 1) => ξ (Fin.castLE hs c) := by
    funext c
    refine h _ ?_
    have := c.isLt
    simp only [Fin.coe_castLE]
    omega
  rw [this]

/-- **Triangular moves.** Finitely many row coordinates J 0 < .. < J (m − 1) < u with nonzero slopes can be moved so
    that the G-var of each takes any prescribed value; the coordinates outside the family are unchanged. -/
theorem exists_coords {u : ℕ} (θ : ParG u) (J : ℕ → ℕ) (hJ : StrictMono J) :
    ∀ (m : ℕ), (∀ i < m, J i < u) → (∀ i < m, pg θ 0 (J i) (J i) ≠ 0) → ∀ (ξ : Fin u → ℝ) (tg : ℕ → ℝ),
      ∃ ξ' : Fin u → ℝ, (∀ i : Fin u, (∀ k < m, (i : ℕ) ≠ J k) → ξ' i = ξ i) ∧
        ∀ k < m, eg (zG mat tr σ φ u θ ξ') (J k) = tg k := by
  intro m
  induction m with
  | zero =>
      intro _ _ ξ tg
      exact ⟨ξ, fun _ _ => rfl, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | succ m ih =>
      intro hlt hsl ξ tg
      obtain ⟨ξ₁, h1, h2⟩ := ih (fun i hi => hlt i (by omega)) (fun i hi => hsl i (by omega)) ξ tg
      have hm : J m < u := hlt m (Nat.lt_succ_self m)
      set j : Fin u := ⟨J m, hm⟩ with hj
      have hL : pg θ 0 (J m) (J m) ≠ 0 := hsl m (Nat.lt_succ_self m)
      set x : ℝ := ξ₁ j + (tg m - zG mat tr σ φ u θ ξ₁ j) / pg θ 0 (J m) (J m) with hx
      refine ⟨Function.update ξ₁ j x, fun i hi => ?_, fun k hk => ?_⟩
      · have hij : i ≠ j := fun h => hi m (Nat.lt_succ_self m) (by rw [h])
        rw [Function.update_of_ne hij]
        exact h1 i fun k hk' => hi k (by omega)
      · rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk' | rfl
        · have hkj : (⟨J k, hlt k hk⟩ : Fin u) < j := by
            show J k < J m
            exact hJ hk'
          have := stG_update_lt mat tr σ φ θ ξ₁ j x ⟨J k, hlt k hk⟩ hkj 0
          simp only [eg, dif_pos (hlt k hk)]
          rw [← h2 k hk']
          simp only [eg, dif_pos (hlt k hk)]
          exact this
        · simp only [eg, dif_pos hm]
          have := zG_update_self mat tr σ φ θ ξ₁ j x
          rw [show (⟨J k, hm⟩ : Fin u) = j from rfl, this, hx]
          field_simp
          ring

end TensorEngine.Programs.GenX.MuonBatch
