/- P484 §4.2 and Lemma 4.1: parametrised Gaussian transitions, their evaluation at one parameter, and one backward
step. -/
import TensorEngine.Proofs.DyckTracking.KernelPOsc
import TensorEngine.Proofs.DyckTracking.Regular

open MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k p d : ℕ} {ρ V S l : ι → ℝ} {b : ι → ℕ → ℝ} {μ : ι → Param p → Measure (Row k)}
  {ν : ι → Param p → Measure (Row (k+1))} {M : ι → Row k → Jet p} {Sj : ι → Jet p}

local notation "γ" => gaussianReal 0 1

/-- A transition for every parameter: mean and std are jets in the parameter, and the std is live or the step is
the zero extension. -/
structure PTransition (μ : ι → Param p → Measure (Row k)) (ν : ι → Param p → Measure (Row (k+1))) (d : ℕ)
    (V l S : ι → ℝ) (b : ι → ℕ → ℝ) (M : ι → Row k → Jet p) (Sj : ι → Jet p) : Prop where
  mean : ∀ i, POsc (V i) d (fun _ => b i) (M i)
  degree : 1 ≤ d
  low_pos : ∀ i, 0 < l i
  scale_nonneg : ∀ i, 0 ≤ S i
  branch : (∀ i, Std (S i) (l i) (Sj i)) ∨ ((∀ i u a x, M i u a x = 0) ∧ ∀ i a x, Sj i a x = 0)
  next : ∀ i x, inside x → ν i x = ((μ i x).prod γ).map (extend (fun u => M i u (base p) x) (Sj i (base p) x))
  poly : ∀ i x, inside x → PolyMoments (ν i x)

/-- The mean of the parametrised transition at one parameter. -/
abbrev meanAtP (M : ι → Row k → Jet p) (x : Param p) (i : ι) : Row k → ℝ := fun u => M i u (base p) x

/-- The std of the parametrised transition at one parameter. -/
abbrev scaleAtP (Sj : ι → Jet p) (x : Param p) (i : ι) : ℝ := Sj i (base p) x

section At

variable (H : PTransition μ ν d V l S b M Sj) {x : Param p} (hx : inside x)
include H hx

lemma PTransition.osc_at (i : ι) : Osc (V i) d (b i) (meanAtP M x i) := (H.mean i).at (base p) hx

lemma PTransition.scale_bounds (i : ι) : 0 ≤ scaleAtP Sj x i ∧ scaleAtP Sj x i ≤ S i := by
  rcases H.branch with hs | ⟨_, hz⟩
  · exact ⟨((H.low_pos i).trans_le ((hs i).low x hx)).le, (le_abs_self _).trans ((hs i).bd (base p) x hx)⟩
  · rw [scaleAtP, hz]
    exact ⟨le_rfl, H.scale_nonneg i⟩

lemma PTransition.branch_at (i : ι) :
    l i ≤ scaleAtP Sj x i ∨ (scaleAtP Sj x i = 0 ∧ meanAtP M x i = 0) := by
  rcases H.branch with hs | ⟨hm, hz⟩
  · exact .inl ((hs i).low x hx)
  · exact .inr ⟨hz i _ _, funext fun u => hm i u _ _⟩

lemma PTransition.live_at : (∀ i, 0 < scaleAtP Sj x i) ∨ ∀ i, scaleAtP Sj x i = 0 := by
  rcases H.branch with hs | ⟨_, hz⟩
  · exact .inl fun i => (H.low_pos i).trans_le ((hs i).low x hx)
  · exact .inr fun i => hz i _ _

lemma PTransition.mean_dead (hz : ∀ i, scaleAtP Sj x i = 0) (i : ι) : meanAtP M x i = 0 :=
  ((H.branch_at hx i).resolve_left (not_le_of_gt (by rw [hz i]; exact H.low_pos i))).2

lemma PTransition.measurable_extend (i : ι) : Measurable (extend (meanAtP M x i) (scaleAtP Sj x i)) :=
  (measurable_snoc _).comp
    (measurable_fst.prodMk (((H.osc_at hx i).meas.comp measurable_fst).add (measurable_const.mul measurable_snd)))

lemma PTransition.integral [∀ i, IsProbabilityMeasure (μ i x)] (i : ι) {f : Row (k+1) → ℝ} (hf : Measurable f)
    (hg : PolyBounded f) : ∫ u, f u ∂ν i x = ∫ u, kernel (meanAtP M x i) (scaleAtP Sj x i) f u ∂μ i x := by
  have hm := H.measurable_extend hx i
  have hi := (H.poly i x hx).integrable hf.aestronglyMeasurable hg
  rw [H.next i x hx] at hi ⊢
  rw [integral_map hm.aemeasurable hf.aestronglyMeasurable]
  exact integral_prod _ ((integrable_map_measure hf.aestronglyMeasurable hm.aemeasurable).mp hi)

omit H hx in
private lemma gaussian_affine_null {c a : ℝ} (ha : a ≠ 0) (B : Set ℝ) :
    γ ((fun z => c + a*z) ⁻¹' B) = 0 ↔ MeasureTheory.volume B = 0 := by
  have he : (fun z => c + a*z) ⁻¹' B = (fun z => a*z) ⁻¹' ((fun y => c + y) ⁻¹' B) := rfl
  have hv : MeasureTheory.volume ((fun z => c + a*z) ⁻¹' B) = ENNReal.ofReal |a⁻¹| * MeasureTheory.volume B := by
    rw [he, Real.volume_preimage_mul_left ha, measure_preimage_add]
  have hn : MeasureTheory.volume ((fun z => c + a*z) ⁻¹' B) = 0 ↔ MeasureTheory.volume B = 0 := by
    rw [hv, mul_eq_zero]
    simp [ha]
  rw [← hn]
  exact ⟨fun h => gaussianReal_absolutelyContinuous' 0 one_ne_zero h,
    fun h => gaussianReal_absolutelyContinuous 0 one_ne_zero h⟩

/-- Positive noise makes mutually absolutely continuous inputs give mutually absolutely continuous outputs. -/
lemma PTransition.equiv (hμ : ∀ i j, μ i x ≪ μ j x) (i j : ι) : ν i x ≪ ν j x := by
  rcases H.live_at hx with hp | hz
  · refine Measure.AbsolutelyContinuous.mk fun A hA hj => ?_
    let N := fun a : ι => fun u : Row k => γ (Prod.mk u ⁻¹' (extend (meanAtP M x a) (scaleAtP Sj x a) ⁻¹' A))
    have hN (a) : ν a x A = ∫⁻ u, N a u ∂μ a x := by
      rw [H.next a x hx, Measure.map_apply (H.measurable_extend hx a) hA,
        Measure.prod_apply ((H.measurable_extend hx a) hA)]
    have hnull (a u) : N a u = 0 ↔ MeasureTheory.volume {y | append u y ∈ A} = 0 :=
      gaussian_affine_null (c := meanAtP M x a u) (hp a).ne' {y | append u y ∈ A}
    have hj' := (lintegral_eq_zero_iff (measurable_measure_prodMk_left
      ((H.measurable_extend hx j) hA))).mp ((hN j).symm.trans hj)
    have hi' : ∀ᵐ u ∂μ i x, N i u = 0 :=
      (hμ i j).ae_le (hj'.mono fun u hu => (hnull i u).mpr ((hnull j u).mp hu))
    rw [hN, lintegral_congr_ae hi', lintegral_zero]
  · have he (a) : extend (meanAtP M x a) (scaleAtP Sj x a) = extend (meanAtP M x i) (scaleAtP Sj x i) := by
      simp [H.mean_dead hx hz, hz]
    rw [H.next i x hx, H.next j x hx, he j]
    exact ((hμ i j).prod (Measure.AbsolutelyContinuous.refl _)).map (H.measurable_extend hx i)

/-- Constants controlled by the size carry the regular laws through a transition. -/
lemma PTransition.regular (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S)
    [∀ i, IsProbabilityMeasure (μ i x)] (hμ : RegularLaws ρ fun i => μ i x) : RegularLaws ρ fun i => ν i x := by
  refine ⟨fun i => H.poly i x hx, fun p' => ?_, fun i j => H.equiv hx hμ.equiv i j⟩
  refine ((ctl_kernelCost h1 hV hS p').mul h1 (hμ.moments (d*p'))).mono fun i => ?_
  let f := fun u : Row (k+1) => (1 + ‖u‖)^p'
  have hu (u) : |f u| ≤ 1 * (1 + ‖u‖)^p' := by
    unfold f
    rw [abs_of_nonneg (by positivity), one_mul]
  have hc := H.osc_at hx i
  have hk : 0 ≤ kernelCost (V i) (S i) p' := by
    have := gauss_moment_nonneg p'
    have := hc.nonneg
    have := (H.scale_bounds hx i).1.trans (H.scale_bounds hx i).2
    unfold kernelCost
    positivity
  have hI : 0 ≤ ∫ u, (1 + ‖u‖)^(d*p') ∂μ i x := integral_nonneg fun _ => by positivity
  rw [abs_of_nonneg (integral_nonneg fun _ => by positivity), abs_mul, abs_of_nonneg hk, abs_of_nonneg hI]
  rw [H.integral hx i (f := f) (by
    unfold f
    fun_prop) ⟨1,p',hu⟩, ← integral_const_mul]
  refine integral_mono_of_nonneg (ae_of_all _ fun u => integral_nonneg fun _ => by positivity)
    (((hμ.poly i) (d*p')).const_mul _) (ae_of_all _ fun u => ?_)
  refine (le_abs_self _).trans ((hc.growth_kernel H.degree (H.scale_bounds hx i).1 (H.scale_bounds hx i).2
    zero_le_one hu u).trans ?_)
  rw [one_mul]

end At

lemma ctl_kc (h1 : ∀ i, 1 ≤ ρ i) (hl : Ctl ρ fun i => (l i)⁻¹) (q p n : ℕ) : Ctl ρ fun i => kc q (l i) p n := by
  induction p generalizing n with
  | zero =>
    have e : (fun i => kc q (l i) 0 n) = fun i => hCost n q * (l i)⁻¹ ^ n := by
      funext i
      rw [kc, div_eq_mul_inv, inv_pow]
    rw [e]
    exact (Ctl.const ρ (hCost n q)).mul h1 (hl.pow h1 n)
  | succ p ih =>
    simp only [kc]
    exact ((ih n).add h1 ((Ctl.const ρ (2^p)).mul h1 (ih (n+1)))).add h1 ((Ctl.const ρ (4^p)).mul h1 (ih (n+2)))

lemma ctl_dk (h1 : ∀ i, 1 ≤ ρ i) (hl : Ctl ρ fun i => (l i)⁻¹) (q p n : ℕ) : Ctl ρ fun i => dk q (l i) p n := by
  induction p generalizing n with
  | zero =>
    have e : (fun i => dk q (l i) 0 n) = fun i => hCost (n+1) q * (l i)⁻¹ ^ (n+1) := by
      funext i
      rw [dk, div_eq_mul_inv, inv_pow]
    rw [e]
    exact (Ctl.const ρ (hCost (n+1) q)).mul h1 (hl.pow h1 (n+1))
  | succ p ih =>
    simp only [dk]
    exact (((ih n).add h1 ((Ctl.const ρ (2^p)).mul h1 (ctl_kc h1 hl q p (n+1)))).add h1
      ((Ctl.const ρ (2^p)).mul h1 (ih (n+1)))).add h1 ((Ctl.const ρ (4^p)).mul h1 (ih (n+2)))

lemma ctl_posCost (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S) (hl : Ctl ρ fun i => (l i)⁻¹) (q p : ℕ) :
    Ctl ρ fun i => posCost (V i) (S i) (l i) q p :=
  ((((Ctl.const ρ 1).add h1 hV).add h1 hS).pow h1 (q + 2*p)).mul h1
    ((ctl_kc h1 hl q p 0).add h1 (hV.mul h1 (ctl_dk h1 hl q p 0)))

/-- The step jet evaluated at a parameter is the shipped kernel of the evaluated test. -/
lemma stepRow_base {F : Row (k+1) → Jet p} {M : Row k → Jet p} {Sj : Jet p} {x : Param p}
    (hF : ∀ a, Measurable (F · a x)) (hs : 0 < Sj (base p) x) (u : Row k) :
    stepRow F M Sj u (base p) x = kernel (fun v => M v (base p) x) (Sj (base p) x) (fun z => F z (base p) x) u := by
  have hG : Measurable fun y => F (append u y) (base p) x :=
    (hF (base p)).comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
  change kerJ 0 (fun y => F (append u y)) (M u) Sj (base p) x = _
  rw [kerJ_base]
  change _ = ∫ z, F (append u (M u (base p) x + Sj (base p) x * z)) (base p) x ∂γ
  rw [integral_mul_hn (G := fun y => F (append u y) (base p) x) hG hs 0 (M u (base p) x)]
  simp [he]

/-- Lemma 4.1: one step of a parametrised transition maps parametrised oscillations to parametrised oscillations,
and is the kernel at every parameter. -/
theorem PTransition.step (H : PTransition μ ν d V l S b M Sj) (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S)
    (hl : Ctl ρ fun i => (l i)⁻¹) (q : ℕ) :
    ∃ (q' : ℕ) (c : ι → ℝ), Ctl ρ c ∧ ∀ (i : ι) (A : ℝ) (w : Mask p → ℕ → ℝ) (F : Row (k+1) → Jet p),
      POsc A q w F → ∃ (w' : Mask p → ℕ → ℝ) (F' : Row k → Jet p), POsc (A * c i) q' w' F' ∧
        (∀ a j, w' a j ≤ w a j + b i j * w a k) ∧
        ∀ x, inside x → ∀ u, F' u (base p) x =
          kernel (fun v => M i v (base p) x) (Sj i (base p) x) (fun z => F z (base p) x) u := by
  rcases H.branch with hs | ⟨hm, hz⟩
  · refine ⟨d * (q + 2*p + 1), fun i => posCost (V i) (S i) (l i) q p, ctl_posCost h1 hV hS hl q p,
      fun i A w F hF => ⟨_, stepRow F (M i) (Sj i), kernel_posc hF (H.mean i) (hs i) H.degree, fun _ _ => le_rfl,
        fun x hx u => stepRow_base (x := x) (fun a => (hF.meas a).comp (measurable_id.prodMk measurable_const))
          ((H.low_pos i).trans_le ((hs i).low x hx)) u⟩⟩
  · refine ⟨q, fun _ => 1, Ctl.const ρ 1, fun i A w F hF => ⟨w, fun u => F (append u 0), by simpa using hF.dead,
      fun a j => le_add_of_nonneg_right (mul_nonneg ((H.mean i).weights (base p) j) (hF.weights a k)), ?_⟩⟩
    intro x hx u
    simp [kernel, hm, hz]
end TensorEngine.DyckTracking
