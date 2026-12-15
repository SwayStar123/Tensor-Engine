import TensorEngine.Proofs.DyckRegion.PathSum
import TensorEngine.Proofs.BorelFeedback.VarDim.ChainWalk

open Finset MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
variable (U : Usage C M 0) (n : PosProfile C)

/-- Restrict a padded walk to the active rows without evaluating the matrix draw. -/
abbrev Dyck.windowRows (c : C) (X : WalkRow M n) (i : Fin (n.1 c)) :=
  X (Fin.castLE (le_outerWidth n.1 c) i)

open Dyck

private lemma step_integral {x : WalkRow M n} {d e : ℕ} (hx : ∀ i, PosPoly d (x i))
    {f : Draw M n → ℝ} (hf : PosPoly e f) (a : ℕ) (i : Fin (Width n)) :
    (∫ W, f W * walkStep U n x a i W ∂matsLaw M (Width n)) =
      √((n.1 (U.skeleton.inputClass a):ℝ)⁻¹) *
        ∑ j : Fin (n.1 (U.skeleton.inputClass a)),
          let l := Fin.castLE (le_outerWidth n.1 (U.skeleton.inputClass a)) j
          ∫ W, (W (walkIndex U n a i l) * f W) * x l W ∂matsLaw M (Width n) := by
  let c := √((n.1 (U.skeleton.inputClass a):ℝ)⁻¹)
  let q (j : Fin (n.1 (U.skeleton.inputClass a))) (W : Draw M n) :=
    let l := Fin.castLE (le_outerWidth n.1 (U.skeleton.inputClass a)) j
    W (walkIndex U n a i l) * f W * x l W
  have he (W : Draw M n) : f W * walkStep U n x a i W = c * ∑ j, q j W := by
    unfold walkStep
    rw [mul_left_comm,Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    dsimp only [q]
    ring
  have hi (j) : Integrable (q j) (matsLaw M (Width n)) :=
    ((PosPoly.step _ hf).mul (hx _)).integrable
  simp_rw [he]
  rw [integral_const_mul,integral_finsetSum _ (fun j _ => hi j)]

/-- Domination after testing against every nonnegative-coefficient polynomial. -/
private def Covers (c : C) (x : WalkRow M n) (p : ℝ) (y : WalkRow M n) : Prop :=
  ∀ i : Fin (Width n), i.val < n.1 c → ∀ {d : ℕ} {f : Draw M n → ℝ}, PosPoly d f →
    p * (∫ W, f W * y i W ∂matsLaw M (Width n)) ≤ ∫ W, f W * x i W ∂matsLaw M (Width n)

private lemma covers_step {x y : WalkRow M n} {d e : ℕ}
    (hx : ∀ i, PosPoly d (x i)) (hy : ∀ i, PosPoly e (y i)) (a : ℕ)
    {p : ℝ} (h : Covers n (U.skeleton.inputClass a) x p y) :
    Covers n (U.skeleton.outputClass a) (walkStep U n x a) p (walkStep U n y a) := by
  intro i _ k f hf
  rw [step_integral U n hx hf,step_integral U n hy hf,mul_left_comm p]
  conv_lhs =>
    rhs
    rw [Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ =>
    h (Fin.castLE (le_outerWidth n.1 _) j) j.isLt (PosPoly.step _ hf)) (Real.sqrt_nonneg _)

private lemma opp_inputs {s t : ℕ} (ho : U.Opp t s) :
    U.skeleton.inputClass t = U.skeleton.outputClass s ∧
    ∀ i j, walkIndex U n t i j = walkIndex U n s j i := by
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff U.skeleton.mat U.skeleton.tr).1 ho.2
  cases h₁ : U.skeleton.tr t <;> cases h₂ : U.skeleton.tr s <;>
    simp_all [inputClass_eq,outputClass_eq,walkIndex]

/-- Retain the diagonal Wick contraction; every other path contributes nonnegatively. -/
private lemma covers_pair {x : WalkRow M n} {d : ℕ} (hx : ∀ i, PosPoly d (x i)) {s t : ℕ}
    (ho : U.Opp t s) :
    Covers n (U.skeleton.outputClass s)
      (walkStep U n (walkStep U n x t) s) (U.edgeRatio s n) x := by
  intro i hi e f hf
  obtain ⟨hclass,hidx⟩ := opp_inputs U n ho
  let m := n.1 (U.skeleton.inputClass t)
  let l := n.1 (U.skeleton.inputClass s)
  let c := √((m:ℝ)⁻¹)
  let E := ∫ W, f W * x i W ∂matsLaw M (Width n)
  have hdiag (j : Fin (Width n)) : c*E ≤
      ∫ W, (W (walkIndex U n s i j) * f W) * walkStep U n x t j W ∂matsLaw M (Width n) := by
    let a := walkIndex U n s i j
    let F (W : Draw M n) := W a * f W
    have hF : PosPoly (e+1) F := PosPoly.step a hf
    let g (b : Fin m) :=
      let k := Fin.castLE (le_outerWidth n.1 (U.skeleton.inputClass t)) b
      ∫ W, (W (walkIndex U n t j k) * F W) * x k W ∂matsLaw M (Width n)
    have hg (b) : 0 ≤ g b := ((PosPoly.step _ hF).mul (hx _)).integral_nonneg
    let b : Fin m := ⟨i.val,by
      unfold m
      rw [hclass]
      exact hi⟩
    rw [step_integral U n hx hF]
    refine mul_le_mul_of_nonneg_left (le_trans ?_ (Finset.single_le_sum (f := g) (fun b _ => hg b)
      (Finset.mem_univ b))) (Real.sqrt_nonneg _)
    change E ≤ ∫ W, (W (walkIndex U n t j i) * (W a * f W)) * x i W ∂matsLaw M (Width n)
    rw [hidx]
    simp only [mul_assoc]
    exact (hf.mul (hx i)).pair a
  rw [step_integral U n (walkStep_poly U n hx t) hf s i]
  have hsum := Finset.sum_le_sum (s := Finset.univ) fun (j : Fin l) _ =>
    hdiag (Fin.castLE (le_outerWidth n.1 (U.skeleton.inputClass s)) j)
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul] at hsum
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left hsum (Real.sqrt_nonneg _))
  have hl : 0 < (l:ℝ) := Nat.cast_pos.2 (n.2 _)
  have he : U.edgeRatio s n = √((l:ℝ)/m) := by
    unfold Usage.edgeRatio m
    rw [hclass]
  rw [he,Real.sqrt_div hl.le]
  change √(l:ℝ)/√(m:ℝ)*E = √((l:ℝ)⁻¹)*((l:ℝ)*(√((m:ℝ)⁻¹)*E))
  rw [Real.sqrt_inv,Real.sqrt_inv,div_eq_mul_inv]
  calc
    _ = (√(l:ℝ))⁻¹ * (√(l:ℝ)^2 * ((√(m:ℝ))⁻¹ * E)) := by
      field_simp [Real.sqrt_ne_zero'.2 hl]
    _ = _ := by rw [Real.sq_sqrt hl.le]

private lemma covers_derivation {k r : ℕ} (D : Derivation U k r)
    {x : WalkRow M n} {d : ℕ} (hx : ∀ i, PosPoly d (x i)) :
    Covers n (U.skeleton.inputClass k) (walk U n D.chain x)
      (D.weight U n) (walkStep U n x r) := by
  induction D generalizing x d with
  | leaf =>
    intro i _ e f _
    simp [Derivation.weight_leaf,Derivation.chain,walk]
  | @node k r s t hs ho D₁ D₂ ih₁ ih₂ =>
    let y := walk U n D₂.chain x
    have hy := walk_poly U n hx D₂.chain
    have h₁ := covers_step U n (walk_poly U n hy D₁.chain) (walkStep_poly U n hy t) s (ih₁ hy)
    have h₂ := covers_pair U n hy ho
    have h₃ := ih₂ hx
    have hclass := (U.causal _ _ hs).2
    have hin := (opp_inputs U n ho).1
    intro i hi e f hf
    have hi' : i.val < n.1 (U.skeleton.outputClass s) := by
      rw [hclass]
      exact hi
    have hi'' : i.val < n.1 (U.skeleton.inputClass t) := by
      rw [hin]
      exact hi'
    have hpos := (D₁.weight_pos U n).le
    simp only [Derivation.chain, Derivation.weight_node, walk_append]
    refine le_trans ?_ (h₁ i hi' hf)
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (h₂ i hi' hf) hpos)
    refine le_trans ?_ (mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (h₃ i hi'' hf) (U.edgeRatio_pos s n).le) hpos)
    exact le_of_eq (by ring)

/-- The selected nested pairing contributes the full product of closing ratios. -/
lemma refocusing_wick {k r : ℕ} (T : Refocusing U k r) (n : PosProfile C) :
    Refocusing.monomial U T n ≤ ∫ W, chainMean U T.chain k n W ∂matsLaw M (Width n) := by
  let x : WalkRow M n := fun _ _ => 1
  have hx (i) : PosPoly 0 (x i) := .one
  have h₁ := covers_step U n (walk_poly U n hx T.derive.chain) (walkStep_poly U n hx r)
    k (covers_derivation U n T.derive hx)
  have h₂ := covers_pair U n hx T.root
  let y := walk U n T.chain x
  let d := n.1 (U.skeleton.outputClass k)
  let i₀ := Fin.castLE (le_outerWidth n.1 (U.skeleton.outputClass k))
  let z := windowRows n (U.skeleton.outputClass k) y
  have hi (j : Fin d) : T.monomial U n ≤ ∫ W, z j W ∂matsLaw M (Width n) := by
    have hpos := (T.derive.weight_pos U n).le
    have h := le_trans (mul_le_mul_of_nonneg_left (h₂ (i₀ j) j.isLt .one) hpos)
      (h₁ (i₀ j) j.isLt .one)
    simp only [x,one_mul,integral_const,probReal_univ,one_smul,mul_one] at h
    rw [T.monomial_eq, mul_comm]
    unfold z windowRows y Refocusing.chain
    rw [walk_append]
    exact h
  obtain ⟨ho,_,hc⟩ := refocusing_chain_order U T
  change _ ≤ ∫ W, chainPower U (T.derive.chain ++ [k]) k 1 n W ∂matsLaw M (Width n)
  rw [chain_average U n T.derive.chain ho hc 1]
  simp only [pow_one]
  change _ ≤ ∫ W, (d:ℝ)⁻¹ * ∑ i : Fin d, z i W ∂matsLaw M (Width n)
  have hy (j : Fin d) : Integrable (z j) (matsLaw M (Width n)) := (walk_poly U n hx T.chain (i₀ j)).integrable
  rw [integral_const_mul,integral_finsetSum _ (fun j _ => hy j)]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (Finset.sum_le_sum (s := Finset.univ)
    (fun j _ => hi j)) (by positivity : 0 ≤ (d:ℝ)⁻¹))
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
  exact le_of_eq (inv_mul_cancel_left₀ (Nat.cast_pos.2 (n.2 _)).ne' _).symm

end TensorEngine.BorelFeedback.VarDim
