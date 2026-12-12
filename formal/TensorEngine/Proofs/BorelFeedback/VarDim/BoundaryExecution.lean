import Mathlib.Data.Rat.Denumerable
import TensorEngine.Proofs.BorelFeedback.VarDim.BoundaryModel
import TensorEngine.Proofs.BorelFeedback.VarDim.BoundarySwitch
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeOperators
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation
import TensorEngine.Proofs.BorelFeedback.C3Decoder
import TensorEngine.Proofs.BorelFeedback.GaussianColumn
import TensorEngine.Proofs.Programs.Degenerate.Cvp

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
open Blocks.RectangularTranspose (output)

variable (n : PosProfile (Fin 2))

private def bRead (W : Draw 3 n) (x : Row (n.1 0)) :=
  Ops.linear (1/√(n.1 0:ℝ)) (boundaryMatrix n 1 W) x

open Polynomial in
private lemma bRead_injective {x : Draw 3 n → Row (n.1 0)} (hm : Measurable x)
    (hi : ∀ W W', boundaryMatrix n 0 W = boundaryMatrix n 0 W' → x W = x W')
    (hx : ∀ W, ∃ l, x W l ≠ 0) : ∀ᵐ W ∂matsLaw 3 (Width n), Function.Injective (bRead n W (x W)) := by
  let m := n.1 0
  let d := n.1 1
  let κ (i : Fin d) (j : Fin m) : Idx 3 (Width n) :=
    (1,Fin.castLE (le_outerWidth n.1 1) i,Fin.castLE (le_outerWidth n.1 0) j)
  let a := 1/√(m:ℝ)
  have ha : a ≠ 0 := (one_div_pos.2 (Real.sqrt_pos.2 (Nat.cast_pos.2 (n.2 _)))).ne'
  let y (W : Draw 3 n) := bRead n W (x W)
  have hy (W : Draw 3 n) (i : Fin d) : y W i = (∑ j, W (κ i j) * x W j) * a :=
    Ops.linear_apply _ _ _ _
  have hcol (i : Fin d) : Measurable (fun W => y W i) := by
    simp only [hy]
    fun_prop
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have hh (i j : Fin d) (hij : i ≠ j) (l : Fin m) :
      ∀ᵐ W ∂matsLaw 3 (Width n), x W l ≠ 0 → y W i ≠ y W j := by
    let f (W : Draw 3 n) := if x W l = 0 then 1 else y W i - y W j
    have hf : Measurable f :=
      Measurable.ite (measurableSet_eq_fun ((measurable_pi_apply l).comp hm) measurable_const)
        measurable_const ((hcol i).sub (hcol j))
    have hpoly (W : Draw 3 n) : ∃ p : Polynomial ℝ, p ≠ 0 ∧
        ∀ z, f (Function.update W (κ i l) z) = p.eval z := by
      let V := fun z => Function.update W (κ i l) z
      have he (z) : x (V z) = x W := by
        apply hi
        funext r b
        unfold boundaryMatrix
        exact Function.update_of_ne (by simp [κ]) _ _
      by_cases hl : x W l = 0
      · refine ⟨1,one_ne_zero,fun z => ?_⟩
        change f (V z) = _
        simp [f,he,hl]
      have hentry (z) (r : Fin d) (b : Fin m) :
          V z (κ r b) = V 0 (κ r b) + if r = i ∧ b = l then z else 0 := by
        have hκ : κ r b = κ i l ↔ r = i ∧ b = l := by
          simp only [κ,Prod.mk.injEq,true_and]
          exact and_congr (Fin.castLE_injective _).eq_iff (Fin.castLE_injective _).eq_iff
        simp only [V,Function.update_apply,hκ]
        split <;> simp
      have hr (z) (r : Fin d) : y (V z) r =
          y (V 0) r + (if r = i then z * x W l * a else 0) := by
        rw [hy,hy]
        simp only [he]
        simp_rw [hentry z r,add_mul,Finset.sum_add_distrib,add_mul]
        by_cases h : r = i <;> simp [h,ite_mul]
      let p := C (y (V 0) i - y (V 0) j) + C (x W l*a)*X
      refine ⟨p,?_,fun z => ?_⟩
      · intro hp
        have h := congrArg (fun p : Polynomial ℝ => p.coeff 1) hp
        simp [p,hl,ha] at h
      · change f (V z) = _
        simp [f,he,hl,hr z,hij.symm,p]
        ring
    filter_upwards [ae_ne_zero_of_polynomial_fibre (κ i l) (gaussianReal 0 1) hf hpoly] with W hW h
    simpa [f,h,sub_eq_zero] using hW
  have hall : ∀ᵐ W ∂matsLaw 3 (Width n), ∀ i j : Fin d, i ≠ j → y W i ≠ y W j := by
    refine ae_all_iff.2 fun i => ae_all_iff.2 fun j => ?_
    by_cases h : i = j
    · exact ae_of_all _ fun _ he => (he h).elim
    filter_upwards [ae_all_iff.2 (hh i j h)] with W hw _
    obtain ⟨l,hl⟩ := hx W
    exact hw l hl
  exact hall.mono fun W h i j he => Classical.byContradiction fun hij => h i j hij he

private def tilted (W : Draw 3 n) (i : Fin (n.1 0)) :=
  1 + max (1/2-boundaryMean n W) 0 * output (boundaryMatrix n 0 W) i

private lemma boundary_injective : ∀ᵐ W ∂matsLaw 3 (Width n),
    Function.Injective (bRead n W 1) ∧ Function.Injective (bRead n W (tilted n W)) := by
  have h1 := bRead_injective n (x := fun _ => 1) measurable_const (fun _ _ _ => rfl)
    (fun _ => ⟨⟨0,n.2 0⟩,one_ne_zero⟩)
  refine h1.and (bRead_injective n ?_ ?_ ?_)
  · apply measurable_pi_iff.2
    intro i
    simp only [tilted,boundaryMean,Blocks.RectangularTranspose.avg,output,Ops.linearT_apply,
      Ops.linear_apply,boundaryMatrix]
    fun_prop
  · intro W W' he
    funext j
    simp only [tilted,boundaryMean,he]
  · intro W
    let A := boundaryMatrix n 0 W
    have hm : 0 < (n.1 0:ℝ) := Nat.cast_pos.2 (n.2 _)
    have hnn : 0 ≤ Blocks.RectangularTranspose.avg A := by
      rw [Blocks.RectangularTranspose.avg_eq (n.2 _),Ops.meanSquare_eq]
      positivity
    have ho : 0 ≤ ∑ j, output A j := by
      unfold Blocks.RectangularTranspose.avg at hnn
      simpa using (le_div_iff₀ hm).1 hnn
    by_contra! h
    have hs : ∑ j, tilted n W j = 0 := Finset.sum_eq_zero fun j _ => h j
    simp only [tilted,Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fin,
      nsmul_eq_mul,mul_one,← Finset.mul_sum] at hs
    linarith [mul_nonneg (le_max_right (1/2-boundaryMean n W) 0) ho]

def delta6A (m : ℝ) := max (1/2-m) 0

def steer6A (F : Row 3 → ℝ) (t : Row 3) : ℝ := F ![delta6A (t 0),t 1,t 2]

private lemma bRead_sub (W : Draw 3 n) (i : Fin (n.1 1)) :
    bRead n W (tilted n W) i - bRead n W 1 i =
      delta6A (boundaryMean n W) * bRead n W (output (boundaryMatrix n 0 W)) i := by
  simp only [bRead,Ops.linear_apply,tilted,Pi.one_apply,delta6A]
  rw [← sub_mul,← Finset.sum_sub_distrib,← mul_assoc,Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

private lemma boundary_reads (Φ : Row 3 → ℝ) (W : Draw 3 n) :
    let P := program6A Φ
    let i₀ := Fin.castLE (le_outerWidth n.1 0)
    (∀ k (hk : 2 ≤ k), ∀ i, P.run .source n k W (i₀ i) ⟨1,hk⟩ = output (boundaryMatrix n 0 W) i) ∧
    ∀ k ≥ 2, P.scalars n (P.run .source n k W) 0 = boundaryMean n W := by
  intro P i₀
  let m := n.1 0
  let d := n.1 1
  let i₁ := Fin.castLE (le_outerWidth n.1 1)
  let A := boundaryMatrix n 0 W
  let a := 1/√(m:ℝ)
  let y := Ops.linear a A (fun _ => 1)
  let X : GenX.InMap := P.paddedWith .source n (fun _ => none)
  have he : √((m:ℝ)⁻¹) = a := by simp [a,Real.sqrt_inv]
  have h0 (i : Fin d) : P.run .source n 1 W (i₁ i) 0 = y i := by
    refine (window_run_active_last P .source n 0 W i).trans ?_
    change √((m:ℝ)⁻¹) * (∑ j, A i j * 1) = Ops.linear a A (fun _ => 1) i
    rw [he,Ops.linear_apply,mul_comm]
  have h1 (j : Fin m) : P.run .source n 2 W (i₀ j) 1 = output A j := by
    refine (window_run_active_last P .source n 1 W j).trans ?_
    change √((m:ℝ)⁻¹) * (∑ i : Fin d, A i j * P.run .source n 1 W (i₁ i) 0) = Ops.linearT a A y j
    rw [he,Ops.linearT_apply,mul_comm]
    simp_rw [h0,mul_comm (A _ j)]
    rfl
  have hh (k : ℕ) (hk : k ≥ 2) (j : Fin m) :
      P.run .source n k W (i₀ j) ⟨1,hk⟩ = output A j :=
    (congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X hk W) (i₀ j)) 1).trans (h1 j)
  refine ⟨hh,fun k hk => ?_⟩
  refine (windowScalars_instruction (P := P) n (fun _ => none) (P.run .source n k W) 0 hk).trans ?_
  change winAvg m (fun i => P.run .source n k W i ⟨1,hk⟩) = Blocks.RectangularTranspose.avg A
  rw [winAvg_eq (le_outerWidth n.1 0),Blocks.RectangularTranspose.avg,div_eq_inv_mul]
  exact congrArg ((m:ℝ)⁻¹ * ·) (Finset.sum_congr rfl fun j _ => hh k hk j)

set_option maxHeartbeats 950000 in
private lemma steering_test (q : ℕ ≃ ℚ) (F : Row 3 → ℝ)
    (hF : ∀ d > 0, ∀ x y : Row d, Function.Injective x → Function.Injective y →
      ∀ t : Row 3, t 0 ≠ 0 → t 1 = sampleCode x → t 2 = sampleCode y →
      ∀ i j, (1 + F t) * ((y j - x i) / t 0) ∈ selectorTarget q)
    (W : Draw 3 n) (hx : Function.Injective (bRead n W 1))
    (hy : Function.Injective (bRead n W (tilted n W))) (hW : boundaryMean n W < 1/2) :
    (program6A (steer6A F)).average .source n 1 (test6A q) W = 1 := by
  let P := program6A (steer6A F)
  let X : GenX.InMap := P.paddedWith .source n (fun _ => none)
  let G (j : ℕ) := P.run .source n j W
  let i₀ := Fin.castLE (le_outerWidth n.1 0)
  let i₁ := Fin.castLE (le_outerWidth n.1 1)
  let d := n.1 1
  let m := n.1 0
  let x := bRead n W 1
  let y := bRead n W (tilted n W)
  let z := output (boundaryMatrix n 0 W)
  let t := P.scalars n (G 5)
  let a := 1/√(m:ℝ)
  have he : √((m:ℝ)⁻¹) = a := by simp [a,Real.sqrt_inv]
  obtain ⟨h1,hmean⟩ := boundary_reads n (steer6A F) W
  have hB (k : ℕ) (hk : k = 3 ∨ k = 4 ∨ k = 5) (g : Row m)
      (hg : ∀ j, P.gate k (G k (i₀ j)) (P.scalars n (G k)) = g j) (i : Fin d) :
      G (k+1) (i₁ i) (Fin.last k) = bRead n W g i := by
    have hl : G (k+1) (i₁ i) (Fin.last k) =
        √((m:ℝ)⁻¹) * (∑ j : Fin m, boundaryMatrix n 1 W i j *
          P.gate k (G k (i₀ j)) (P.scalars n (G k))) := by
      rcases hk with rfl|rfl|rfl
      · exact window_run_active_last P .source n 3 W i
      · exact window_run_active_last P .source n 4 W i
      · exact window_run_active_last P .source n 5 W i
    rw [hl,he,bRead,Ops.linear_apply,mul_comm]
    simp_rw [hg]
    rfl
  have h3 (i : Fin d) : G 5 (i₁ i) 3 = x i := by
    have heq := congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X
      (by decide : 4 ≤ 5) W) (i₁ i)) (Fin.last 3)
    exact heq.trans (hB 3 (.inl rfl) 1 (fun _ => rfl) i)
  have h4 (i : Fin d) : G 5 (i₁ i) 4 = y i := by
    apply hB 4 (.inr (.inl rfl)) (tilted n W) _ i
    intro j
    let b := P.scalars n (G 4) 0
    change 1 + max (1/2-b) 0 * G 4 (i₀ j) 1 + max (b-1/2) 0 * G 4 (i₀ j) 2 = _
    rw [show b = boundaryMean n W from hmean 4 (by decide),
      max_eq_right (sub_nonpos.2 hW.le),zero_mul,add_zero,show G 4 (i₀ j) 1 = z j from h1 4 (by decide) j]
    rfl
  have ht1 : t 1 = sampleCode x := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) (G 5) 1 le_rfl).trans ?_
    change winAvg d (fun i => independentMoment (G 5 i 3)) = _
    rw [winAvg_eq (le_outerWidth n.1 1),sampleCode,div_eq_inv_mul]
    exact congrArg ((d:ℝ)⁻¹ * ·) (Finset.sum_congr rfl fun i _ => congrArg independentMoment (h3 i))
  have ht2 : t 2 = sampleCode y := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) (G 5) 2 le_rfl).trans ?_
    change winAvg d (fun i => independentMoment (G 5 i 4)) = _
    rw [winAvg_eq (le_outerWidth n.1 1),sampleCode,div_eq_inv_mul]
    exact congrArg ((d:ℝ)⁻¹ * ·) (Finset.sum_congr rfl fun i _ => congrArg independentMoment (h4 i))
  let r := delta6A (boundaryMean n W)
  let u := ![r,sampleCode x,sampleCode y]
  have hr : r ≠ 0 := (lt_max_of_lt_left (sub_pos.2 hW) : 0 < r).ne'
  have ht : t 3 = F u := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) (G 5) 3 le_rfl).trans ?_
    change F ![delta6A (t 0),t 1,t 2] = _
    rw [ht1,ht2,show t 0 = boundaryMean n W from hmean 5 (by decide)]
  have h5 (i : Fin d) : G 6 (i₁ i) 5 ∈ selectorTarget q := by
    have hh := hF d (n.2 _) x y hx hy u hr rfl rfl i i
    let g (j : Fin m) := (1+F u) * z j
    have hg (j : Fin m) : P.gate 5 (G 5 (i₀ j)) t = g j := by
      change (1+t 3) * G 5 (i₀ j) 1 = _
      rw [ht,show G 5 (i₀ j) 1 = z j from h1 5 (by decide) j]
    have hdiff : y i - x i = r * bRead n W z i := bRead_sub n W i
    change (1+F u) * ((y i-x i)/r) ∈ selectorTarget q at hh
    rw [hdiff,mul_div_cancel_left₀ _ hr] at hh
    have heq : bRead n W g i = (1+F u)*bRead n W z i := by
      simp only [bRead,Ops.linear_apply,g,← mul_assoc,Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun _ _ => by ring
    exact (hB 5 (.inr (.inr rfl)) g hg i).trans heq ▸ hh
  change winAvg d (fun i => if G 6 i 5 ∈ selectorTarget q then (1:ℝ) else 0) = _
  rw [winAvg_eq (le_outerWidth n.1 1)]
  have hd : (n.1 1:ℝ) ≠ 0 := (Nat.cast_pos.2 (n.2 1)).ne'
  simp only [show ∀ i : Fin d, G 6 (Fin.castLE (le_outerWidth n.1 1) i) 5 ∈ selectorTarget q from h5,
    ite_true,Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,mul_one,inv_mul_cancel₀ hd]

lemma boundary_dilation :
    ∃ (q : ℕ ≃ ℚ) (F : Row 3 → ℝ),
      Measurable F ∧ (∀ t, |F t| ≤ min |t 0| (1/2)) ∧
      ∀ᶠ j in atTop, let n := profile6A j
        (1/3 : ℝ≥0∞) ≤ matsLaw 3 (Width n)
          {W | 1 ≤ |(program6A (steer6A F)).average .source n 1 (test6A q) W|} := by
  let q := Denumerable.eqv ℚ |>.symm
  obtain ⟨F,hm,hb,hf⟩ := exists_coded_dilation q
  refine ⟨q,F,hm,hb,?_⟩
  filter_upwards [boundary_switch] with j hj
  refine hj.trans (measure_mono_ae ?_)
  filter_upwards [boundary_injective (profile6A j)] with W hw
  intro hW
  change 1 ≤ |(program6A (steer6A F)).average .source (profile6A j) 1 (test6A q) W|
  rw [steering_test _ q F hf W hw.1 hw.2 hW,abs_one]

end TensorEngine.BorelFeedback.VarDim
