/- Rank stability of moment-free programs with piecewise nonlinearities, part 1: the limit relations (round 6).

   For jointly pseudo-Lipschitz programs a zero limit pivot is a linear relation between limit inputs at EVERY
   Gaussian row (`limit_span_of_pivot_zero`, continuity). With unit steps the L² residual is only zero almost
   everywhere: a relation at every row is false in general (1[g > 0] + 1[−g > 0] = 1 except at g = 0). Here:
   * `limit_span_pw`: a zero limit pivot makes the limit input of u a fixed combination of the earlier limit inputs
     of its class at almost every Gaussian row;
   * `ExactInProb`: the executed input of u is that combination at every coordinate, with probability → 1;
   * `limit_grel_pw`: if so, the limit G-vars obey the same relation at almost every row (master theorem at the
     stage after u, `netsorPW_master_stage`, on the squared residual). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Exact
import TensorEngine.Proofs.Programs.NonSmooth.PivPW
import TensorEngine.Proofs.Programs.NonSmooth.Thm

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The executed input of use u is Σ_s β_s x^s (earlier uses s of its class) at every coordinate, with probability
    → 1. -/
def ExactInProb (u : ℕ) (β : ℕ → ℝ) : Prop :=
  Tendsto (fun n => matsLaw M n {Ws | ¬ ∀ j, xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) u j
      = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
          β s * xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws) s j else 0}) atTop (𝓝 0)

variable {eφ eψ : (a : ℕ) → PExpr (a + a)} (hφ : PWF eφ)
include hφ

/-- **A zero limit pivot is an almost-everywhere linear relation** between the limit inputs (piecewise
    nonlinearities): Gram-Schmidt in L² with zero pivots, the residual has zero mean square. -/
theorem limit_span_pw {K u : ℕ} (hu : u < K)
    (h0 : cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) u u = 0) :
    ∃ β : ℕ → ℝ, ∀ᵐ ξ ∂stdPi u,
      inpM σ (pwFun eφ) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) u u
          (zG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) ξ)
        = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
            β s * inpM σ (pwFun eφ) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) u s
              (zG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) ξ)
          else 0 := by
  set θ := thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u with hθ
  let X : ℕ → pbSub u := fun a => ⟨fun ξ => inpM σ (pwFun eφ) θ u a (zG mat tr σ (pwFun eφ) u θ ξ),
    pb_inp_zG mat tr σ hφ θ a⟩
  let D : ℕ → pbSub u := fun s => ⟨fun ξ => sg (stG mat tr σ (pwFun eφ) u θ ξ) 1 s, pb_sg mat tr σ hφ θ 1 s⟩
  have hΓ : gramB (l2FormPB u) X = gramG mat tr σ (pwFun eφ) u θ := rfl
  have hD : ∀ s < u, cls mat tr s = cls mat tr u → D s = (cholRec (cls mat tr) (gramB (l2FormPB u) X) s s)⁻¹ •
      (X s - ∑ t : Fin s, if cls mat tr t = cls mat tr u then
        cholRec (cls mat tr) (gramB (l2FormPB u) X) s t • D t else 0) := by
    intro s hs hc
    rw [hΓ]
    apply Subtype.ext
    funext ξ
    simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
      Finset.sum_apply, smul_eq_mul]
    rw [sg_dir_rec mat tr σ (pwFun eφ) hs θ ξ, pg_star_inv_pw mat tr σ hφ hs hu ((cls_eq_iff mat tr).1 hc).1.symm]
    congr 2
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [hc]
    split_ifs with htc
    · rw [pg_star_chol_pw mat tr σ hφ hs t.isLt.le]
      simp [hθ]
    · simp
  have hsymm : ∀ f g, l2FormPB u f g = l2FormPB u g f := fun f g => by
    simp only [l2FormPB_apply]
    congr 1
    funext ξ
    ring
  have hpos : ∀ f, 0 ≤ l2FormPB u f f := fun f => by
    rw [l2FormPB_apply]
    exact integral_nonneg fun ξ => mul_self_nonneg _
  obtain ⟨-, -, hR, -⟩ := gs_bilin0 (l2FormPB u) (cls mat tr) X hsymm hpos D hD
  have hRu := hR u le_rfl rfl
  set L := cholRec (cls mat tr) (gramB (l2FormPB u) X) with hL
  have hLuu : L u u = 0 := by rw [hL, hΓ]; exact h0
  rw [hLuu] at hRu
  set res : pbSub u := X u - ∑ t : Fin u, if cls mat tr t = cls mat tr u then L u t • D t else 0 with hres
  have hint : ∫ ξ, (res : (Fin u → ℝ) → ℝ) ξ * (res : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u) = 0 := by
    rw [← l2FormPB_apply, hRu]
    ring
  have hres0 : ∀ᵐ ξ ∂stdPi u, (res : (Fin u → ℝ) → ℝ) ξ = 0 := by
    have h := (integral_eq_zero_iff_of_nonneg (fun ξ => mul_self_nonneg _) (PB.integrable_mul res.2 res.2)).1 hint
    filter_upwards [h] with ξ hξ
    exact mul_self_eq_zero.1 hξ
  have hmem := dir_mem_span (c := cls mat tr) X L (fun s => (L s s)⁻¹) D hD
  have hSmem : (∑ t : Fin u, if cls mat tr t = cls mat tr u then L u t • D t else 0)
      ∈ Submodule.span ℝ (Set.range fun t : Fin u => if cls mat tr t = cls mat tr u then X t else 0) := by
    refine Submodule.sum_mem _ fun t _ => ?_
    split_ifs with htc
    · exact Submodule.smul_mem _ _ (hmem t t.isLt htc)
    · exact Submodule.zero_mem _
  obtain ⟨f, hf⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hSmem
  refine ⟨fun s => if h : s < u then f ⟨s, h⟩ else 0, ?_⟩
  filter_upwards [hres0] with ξ hξ
  have hev := congrArg (fun F : pbSub u => (F : (Fin u → ℝ) → ℝ) ξ) hf
  simp only [Submodule.coe_sum, Submodule.coe_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at hev
  have hX : (X u : (Fin u → ℝ) → ℝ) ξ
      = ((∑ t : Fin u, if cls mat tr t = cls mat tr u then L u t • D t else 0 : pbSub u) : (Fin u → ℝ) → ℝ) ξ := by
    have : (res : (Fin u → ℝ) → ℝ) ξ = (X u : (Fin u → ℝ) → ℝ) ξ
        - ((∑ t : Fin u, if cls mat tr t = cls mat tr u then L u t • D t else 0 : pbSub u) : (Fin u → ℝ) → ℝ) ξ := rfl
    linarith
  show (X u : (Fin u → ℝ) → ℝ) ξ = _
  rw [hX]
  simp only [Submodule.coe_sum, Finset.sum_apply]
  rw [← hev]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [Fin.is_lt, ↓reduceDIte, Fin.eta]
  split_ifs with htc
  · rfl
  · simp

/-- **Exact uses give limit relations.** If the executed input of k is Σ β_s x^s with probability → 1, the limit
    G-var of k is Σ β_s Z^s at almost every row of the stage-u limit row map (k < u ≤ K, pivots before u). -/
theorem limit_grel_pw (hψ : PWF eψ) {K k u : ℕ} (hku : k < u) (huK : u ≤ K)
    (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K u) (hKO : KinksOK mat tr σ eφ eψ K) {β : ℕ → ℝ}
    (hex : ExactInProb mat tr σ (pwFun eφ) (pwFun eψ) k β) :
    ∀ᵐ ξ ∂stdPi u, eg (zG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) ξ) k
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
          β s * eg (zG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) ξ) s else 0 := by
  set θ := thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u with hθ
  set ℓ : (Fin u → ℝ) → ℝ := fun z => eg z k
    - ∑ s : Fin k, if cls mat tr s = cls mat tr k then β s * eg z s else 0 with hℓdef
  have hℓ : Plx ℓ := by
    refine LocPL.sub (locPL_eg k) (LocPL.finset_sum (F := fun (s : Fin k) (_ : ℝ) (z : Fin u → ℝ) =>
      if cls mat tr s = cls mat tr k then β s * eg z s else 0) _ fun s _ => ?_)
    by_cases hc : cls mat tr s = cls mat tr k
    · simp only [hc, ↓reduceIte]
      exact LocPL.mul (LocPL.const (β s)) (locPL_eg s)
    · simp only [hc, ↓reduceIte]
      exact LocPL.const 0
  obtain ⟨Lf, pf, hf⟩ := (hℓ.mul hℓ).pl
  set f : PExpr u := .comp (fun z => ℓ z * ℓ z) PExpr.var
  have hfe : ∀ z, f.eval z = ℓ z * ℓ z := fun z => rfl
  have hm := netsorPW_master_stage mat tr σ hφ hψ huK hOK hKO f ⟨⟨Lf, pf, hf⟩, fun _ => trivial⟩
    (fun _ => trivial)
  simp only [hfe] at hm
  have hpb : PB fun ξ => ℓ (zG mat tr σ (pwFun eφ) u θ ξ) :=
    PB.comp_pl hℓ.pl.choose_spec.choose_spec (f := fun j ξ => zG mat tr σ (pwFun eφ) u θ ξ j)
      fun j => pb_stG mat tr σ hφ u θ j 0
  have hI : ∫ ξ, ℓ (zG mat tr σ (pwFun eφ) u θ ξ) * ℓ (zG mat tr σ (pwFun eφ) u θ ξ) ∂(stdPi u) = 0 := by
    by_contra hne
    have h1 := hm _ (abs_pos.2 hne)
    have hsub : ∀ n, {Ws : Idx M n → ℝ | ¬ ¬ ∀ j, xin (xM σ (pwFun eφ) (pwFun eψ))
          (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) k j
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * xin (xM σ (pwFun eφ) (pwFun eψ)) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) s j else 0}
        ⊆ {Ws | |∫ ξ, ℓ (zG mat tr σ (pwFun eφ) u θ ξ) * ℓ (zG mat tr σ (pwFun eφ) u θ ξ) ∂(stdPi u)|
          ≤ |(∑ i, ℓ (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws i)
              * ℓ (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws i)) / n
            - ∫ ξ, ℓ (zG mat tr σ (pwFun eφ) u θ ξ) * ℓ (zG mat tr σ (pwFun eφ) u θ ξ) ∂(stdPi u)|} := by
      intro n Ws hWs
      simp only [not_not, Set.mem_ofPred_eq] at hWs ⊢
      have h0 : ∀ i, ℓ (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws i) = 0 := fun i => by
        show eg _ k - _ = 0
        rw [gvar_rel_of_input_rel mat tr _ hku Ws β hWs i, sub_self]
      simp [h0]
    have h2 : Tendsto (fun n => matsLaw M n {Ws | |∫ ξ, ℓ (zG mat tr σ (pwFun eφ) u θ ξ)
          * ℓ (zG mat tr σ (pwFun eφ) u θ ξ) ∂(stdPi u)|
          ≤ |(∑ i, ℓ (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws i)
              * ℓ (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws i)) / n
            - ∫ ξ, ℓ (zG mat tr σ (pwFun eφ) u θ ξ) * ℓ (zG mat tr σ (pwFun eφ) u θ ξ) ∂(stdPi u)|}
        + matsLaw M n {Ws | ¬ ∀ j, xin (xM σ (pwFun eφ) (pwFun eψ))
          (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) k j
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * xin (xM σ (pwFun eφ) (pwFun eψ)) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) s j else 0})
        atTop (𝓝 0) := by
      simpa using h1.add hex
    have h3 : ∀ n, (1 : ENNReal) ≤ matsLaw M n {Ws | |∫ ξ, ℓ (zG mat tr σ (pwFun eφ) u θ ξ)
          * ℓ (zG mat tr σ (pwFun eφ) u θ ξ) ∂(stdPi u)|
          ≤ |(∑ i, ℓ (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws i)
              * ℓ (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n u Ws i)) / n
            - ∫ ξ, ℓ (zG mat tr σ (pwFun eφ) u θ ξ) * ℓ (zG mat tr σ (pwFun eφ) u θ ξ) ∂(stdPi u)|}
        + matsLaw M n {Ws | ¬ ∀ j, xin (xM σ (pwFun eφ) (pwFun eψ))
          (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) k j
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * xin (xM σ (pwFun eφ) (pwFun eψ)) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) s j
          else 0} := fun n => by
      rw [← measure_univ (μ := matsLaw M n)]
      refine (measure_mono fun Ws _ => ?_).trans (measure_union_le _ _)
      by_cases h : Ws ∈ {Ws : Idx M n → ℝ | ¬ ∀ j, xin (xM σ (pwFun eφ) (pwFun eψ))
          (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) k j
        = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            β s * xin (xM σ (pwFun eφ) (pwFun eψ)) (gvarsT mat tr (xM σ (pwFun eφ) (pwFun eψ)) n k Ws) s j else 0}
      · exact Or.inr h
      · exact Or.inl (hsub n (by simpa only [Set.mem_ofPred_eq] using h))
    have := ge_of_tendsto h2 (Eventually.of_forall h3)
    exact absurd this (by norm_num)
  have hae := (integral_eq_zero_iff_of_nonneg (fun ξ => mul_self_nonneg _) (PB.integrable_mul hpb hpb)).1 hI
  filter_upwards [hae] with ξ hξ
  exact sub_eq_zero.1 (mul_self_eq_zero.1 hξ)

end TensorEngine.Programs.GenX.NonSmooth
