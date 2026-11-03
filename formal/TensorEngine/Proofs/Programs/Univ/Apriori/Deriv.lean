/- Scaled partial derivatives of functions of the matrix entries W ∈ ℝ^(Idx M n): `dir κ F = √n ∂F/∂W_κ` is the
   derivative in A = W/√n, in which every quantity of the a-priori moment bounds is O(1). `spd es F` iterates
   `dir` along a list of entries, head first. This file has the definitions and the calculus rules (smoothness,
   sum, product, chain rule, coordinates). -/
import Mathlib.Analysis.Calculus.Deriv.Pi
import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ}

/-- The scaled partial derivative `√n ∂F/∂W_κ`. -/
def dir (κ : Idx M n) (F : (Idx M n → ℝ) → ℝ) (W : Idx M n → ℝ) : ℝ :=
  Real.sqrt n * fderiv ℝ F W (Pi.single κ 1)

/-- Iterated scaled partials along a list of entries, head applied first. -/
def spd : List (Idx M n) → ((Idx M n → ℝ) → ℝ) → (Idx M n → ℝ) → ℝ
  | [], F => F
  | κ :: es, F => spd es (dir κ F)

/-- Rescale the entry γ by θ. -/
def scaleAt (γ : Idx M n) (θ : ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ :=
  Function.update W γ (θ * W γ)

variable {F G X : (Idx M n → ℝ) → ℝ} {κ : Idx M n}

theorem spd_append (es es' : List (Idx M n)) (F : (Idx M n → ℝ) → ℝ) :
    spd (es ++ es') F = spd es' (spd es F) := by
  induction es generalizing F with
  | nil => rfl
  | cons κ es ih => exact ih (dir κ F)

private theorem diffAt {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {F : E → ℝ}
    (hF : ContDiff ℝ ∞ F) (x : E) : DifferentiableAt ℝ F x :=
  hF.differentiable (by simp) x

theorem _root_.ContDiff.dir (hF : ContDiff ℝ ∞ F) (κ : Idx M n) : ContDiff ℝ ∞ (dir κ F) :=
  contDiff_const.mul ((hF.fderiv_right le_rfl).clm_apply contDiff_const)

theorem _root_.ContDiff.spd (hF : ContDiff ℝ ∞ F) (es : List (Idx M n)) : ContDiff ℝ ∞ (spd es F) := by
  induction es generalizing F with
  | nil => exact hF
  | cons κ es ih => exact ih (hF.dir κ)

theorem dir_add (hF : ContDiff ℝ ∞ F) (hG : ContDiff ℝ ∞ G) (κ : Idx M n) :
    dir κ (fun W => F W + G W) = fun W => dir κ F W + dir κ G W := by
  funext W
  simp [dir, fderiv_fun_add (diffAt hF W) (diffAt hG W), mul_add]

theorem dir_const_mul (c : ℝ) (hF : ContDiff ℝ ∞ F) (κ : Idx M n) :
    dir κ (fun W => c * F W) = fun W => c * dir κ F W := by
  funext W
  simp [dir, fderiv_const_mul (diffAt hF W), mul_left_comm]

theorem dir_sum {ι : Type*} (s : Finset ι) {F : ι → (Idx M n → ℝ) → ℝ} (hF : ∀ i ∈ s, ContDiff ℝ ∞ (F i))
    (κ : Idx M n) : dir κ (fun W => ∑ i ∈ s, F i W) = fun W => ∑ i ∈ s, dir κ (F i) W := by
  funext W
  simp [dir, fderiv_fun_sum (fun i hi => diffAt (hF i hi) W), Finset.mul_sum]

theorem dir_mul (hF : ContDiff ℝ ∞ F) (hG : ContDiff ℝ ∞ G) (κ : Idx M n) :
    dir κ (fun W => F W * G W) = fun W => dir κ F W * G W + F W * dir κ G W := by
  funext W
  simp only [dir, fderiv_fun_mul (diffAt hF W) (diffAt hG W), add_apply, smul_apply, smul_eq_mul]
  ring

theorem spd_add (hF : ContDiff ℝ ∞ F) (hG : ContDiff ℝ ∞ G) (es : List (Idx M n)) :
    spd es (fun W => F W + G W) = fun W => spd es F W + spd es G W := by
  induction es generalizing F G with
  | nil => rfl
  | cons κ es ih => exact (congrArg (spd es) (dir_add hF hG κ)).trans (ih (hF.dir κ) (hG.dir κ))

theorem spd_const_mul (c : ℝ) (hF : ContDiff ℝ ∞ F) (es : List (Idx M n)) :
    spd es (fun W => c * F W) = fun W => c * spd es F W := by
  induction es generalizing F with
  | nil => rfl
  | cons κ es ih => exact (congrArg (spd es) (dir_const_mul c hF κ)).trans (ih (hF.dir κ))

theorem spd_sum {ι : Type*} (s : Finset ι) {F : ι → (Idx M n → ℝ) → ℝ} (hF : ∀ i ∈ s, ContDiff ℝ ∞ (F i))
    (es : List (Idx M n)) : spd es (fun W => ∑ i ∈ s, F i W) = fun W => ∑ i ∈ s, spd es (F i) W := by
  induction es generalizing F with
  | nil => rfl
  | cons κ es ih =>
    exact (congrArg (spd es) (dir_sum s hF κ)).trans (ih fun i hi => (hF i hi).dir κ)

theorem dir_comp {j : ℕ} {f : (Fin j → ℝ) → ℝ} (hf : ContDiff ℝ ∞ f) {u : Fin j → (Idx M n → ℝ) → ℝ}
    (hu : ∀ a, ContDiff ℝ ∞ (u a)) (κ : Idx M n) :
    dir κ (fun W => f (fun a => u a W)) = fun W => ∑ a, pdv f a (fun a => u a W) * dir κ (u a) W := by
  funext W
  have hU : HasFDerivAt (fun W a => u a W) (ContinuousLinearMap.pi fun a => fderiv ℝ (u a) W) W :=
    hasFDerivAt_pi'.2 fun a => (diffAt (hu a) W).hasFDerivAt
  have hfd := (diffAt hf (fun a => u a W)).hasFDerivAt.comp W hU
  have hv : (ContinuousLinearMap.pi fun a => fderiv ℝ (u a) W) (Pi.single κ 1)
      = ∑ a, fderiv ℝ (u a) W (Pi.single κ 1) • Pi.single a 1 := by
    ext b
    simp [Finset.sum_apply, Pi.single_apply]
  have hder : fderiv ℝ (fun W => f fun a => u a W) W = _ := hfd.fderiv
  simp only [dir, hder, ContinuousLinearMap.comp_apply]
  rw [hv, map_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp [pdv, map_smul]
  ring

theorem dir_comp_real {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (hF : ContDiff ℝ ∞ F) (κ : Idx M n) :
    dir κ (fun W => h (F W)) = fun W => deriv h (F W) * dir κ F W := by
  funext W
  have hfd := (hh.differentiable (by simp) (F W)).hasFDerivAt.comp W (diffAt hF W).hasFDerivAt
  have hr : ∀ r : ℝ, fderiv ℝ h (F W) r = r * deriv h (F W) := fun r => by
    rw [fderiv_eq_smul_deriv, smul_eq_mul]
  have hder : fderiv ℝ (fun W => h (F W)) W = _ := hfd.fderiv
  simp only [dir, hder, ContinuousLinearMap.comp_apply, hr]
  ring

theorem dir_coord (e κ : Idx M n) : dir κ (fun W => W e) = fun _ => if κ = e then Real.sqrt n else 0 := by
  funext W
  simp [dir, (hasFDerivAt_apply (𝕜 := ℝ) e W).fderiv, Pi.single_apply, eq_comm]

theorem spd_coord_mul (e : Idx M n) (hX : ContDiff ℝ ∞ X) (es : List (Idx M n)) :
    spd es (fun W => W e * X W) = fun W => W e * spd es X W
      + Real.sqrt n * ∑ i : Fin es.length, if es.get i = e then spd (es.eraseIdx i) X W else 0 := by
  induction es generalizing X with
  | nil => simp [spd]
  | cons κ es ih =>
    have hc : ContDiff ℝ ∞ fun W : Idx M n → ℝ => W e := contDiff_apply ℝ ℝ e
    have h1 : dir κ (fun W => W e * X W)
        = fun W => (if κ = e then Real.sqrt n else 0) * X W + W e * dir κ X W := by
      rw [dir_mul hc hX, dir_coord]
    have h2 := spd_add (F := fun W => (if κ = e then Real.sqrt n else 0) * X W)
      (G := fun W => W e * dir κ X W) (contDiff_const.mul hX) (hc.mul (hX.dir κ)) es
    rw [spd, h1, h2, spd_const_mul _ hX, ih (hX.dir κ)]
    funext W
    show _ + _ = _ + _ * ∑ i : Fin (es.length + 1), _
    rw [Fin.sum_univ_succ]
    by_cases h : κ = e
    · simp [spd, h]
      ring
    · simp [spd, h]

/-- `scaleAt γ θ` is linear. -/
private def scaleL (γ : Idx M n) (θ : ℝ) : (Idx M n → ℝ) →L[ℝ] (Idx M n → ℝ) :=
  LinearMap.toContinuousLinearMap
    { toFun := scaleAt γ θ
      map_add' := fun W V => by
        ext e
        by_cases h : e = γ <;> simp [scaleAt, h, mul_add]
      map_smul' := fun c W => by
        ext e
        by_cases h : e = γ <;> simp [scaleAt, h]
        ring }

private theorem scaleL_apply (γ : Idx M n) (θ : ℝ) (W : Idx M n → ℝ) : scaleL γ θ W = scaleAt γ θ W := rfl

private theorem scaleAt_single (γ κ : Idx M n) (θ : ℝ) :
    scaleAt γ θ (Pi.single κ 1) = (if κ = γ then θ else 1) • Pi.single κ 1 := by
  ext e
  by_cases h : e = γ <;> by_cases h' : κ = γ <;> simp [scaleAt, Pi.single_apply, h, h']

theorem contDiff_scaleAt (γ : Idx M n) (θ : ℝ) : ContDiff ℝ ∞ (scaleAt γ θ) :=
  (scaleL γ θ).contDiff

theorem dir_comp_scaleAt (hF : ContDiff ℝ ∞ F) (γ κ : Idx M n) (θ : ℝ) :
    dir κ (fun W => F (scaleAt γ θ W)) = fun W => (if κ = γ then θ else 1) * dir κ F (scaleAt γ θ W) := by
  funext W
  have hfd := (diffAt hF (scaleL γ θ W)).hasFDerivAt.comp W (scaleL γ θ).hasFDerivAt
  have hder : fderiv ℝ (fun W => F (scaleAt γ θ W)) W = _ := hfd.fderiv
  simp only [dir, hder, ContinuousLinearMap.comp_apply, scaleL_apply, scaleAt_single, map_smul, smul_eq_mul]
  ring

theorem spd_comp_scaleAt (γ : Idx M n) (θ : ℝ) (hF : ContDiff ℝ ∞ F) (es : List (Idx M n)) :
    spd es (fun W => F (scaleAt γ θ W)) = fun W => θ ^ es.count γ * spd es F (scaleAt γ θ W) := by
  induction es generalizing F with
  | nil => simp [spd]
  | cons κ es ih =>
    have hs : ContDiff ℝ ∞ fun W => dir κ F (scaleAt γ θ W) := (hF.dir κ).comp (contDiff_scaleAt γ θ)
    rw [spd, dir_comp_scaleAt hF, spd_const_mul _ hs, ih (hF.dir κ)]
    funext W
    by_cases h : κ = γ
    · simp [spd, h, pow_succ]
      ring
    · simp [spd, h]

theorem sub_update_zero_eq {Z : (Idx M n → ℝ) → ℝ} (hn : 1 ≤ n) (hZ : ContDiff ℝ ∞ Z) (γ : Idx M n)
    (W : Idx M n → ℝ) :
    Z W - Z (Function.update W γ 0)
      = ∫ θ in (0 : ℝ)..1, W γ / Real.sqrt n * dir γ Z (scaleAt γ θ W) := by
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 hn)
  have hc : ∀ t : ℝ, scaleAt γ t W = Function.update W γ 0 + t • Pi.single γ (W γ) := fun t => by
    ext e
    by_cases h : e = γ <;> simp [scaleAt, h]
  have hcd : ∀ t : ℝ, HasDerivAt (scaleAt γ · W) (Pi.single γ (W γ)) t := fun t => by
    simp_rw [hc]
    simpa using ((hasDerivAt_id t).smul_const (Pi.single γ (W γ))).const_add (Function.update W γ 0)
  have hder : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun t => Z (scaleAt γ t W)) (W γ / Real.sqrt n * dir γ Z (scaleAt γ t W)) t := by
    intro t _
    refine ((diffAt hZ (scaleAt γ t W)).hasFDerivAt.comp_hasDerivAt t (hcd t)).congr_deriv ?_
    have : (Pi.single γ (W γ) : Idx M n → ℝ) = W γ • Pi.single γ 1 := by
      ext e
      simp [Pi.single_apply]
    rw [this, map_smul, dir]
    field_simp
    rfl
  have hcont : Continuous fun t : ℝ => scaleAt γ t W := by
    simp_rw [hc]
    fun_prop
  have hint : Continuous fun t : ℝ => W γ / Real.sqrt n * dir γ Z (scaleAt γ t W) :=
    continuous_const.mul ((hZ.dir γ).continuous.comp hcont)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hder (hint.intervalIntegrable 0 1)]
  simp [scaleAt]

theorem spd_replicate_update (hF : ContDiff ℝ ∞ F) (κ : Idx M n) (W : Idx M n → ℝ) (t : ℝ) (j : ℕ) :
    spd (List.replicate j κ) F (Function.update W κ t)
      = Real.sqrt n ^ j * iteratedDeriv j (fun x => F (Function.update W κ x)) t := by
  induction j generalizing F with
  | zero => simp [spd]
  | succ j ih =>
    have key : ∀ x, dir κ F (Function.update W κ x)
        = Real.sqrt n * deriv (fun x => F (Function.update W κ x)) x := fun x => by
      have := (diffAt hF (Function.update W κ x)).hasFDerivAt.comp_hasDerivAt x (hasDerivAt_update W κ x)
      rw [show deriv (fun x => F (Function.update W κ x)) x = _ from this.deriv, dir]
    rw [List.replicate_succ, spd, ih (hF.dir κ)]
    simp_rw [key]
    rw [iteratedDeriv_const_mul_field, iteratedDeriv_succ', pow_succ]
    ring

end TensorEngine.Programs.Univ
