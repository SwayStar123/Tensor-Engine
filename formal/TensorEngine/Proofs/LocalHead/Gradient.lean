/- The VJP in execute, as a derivative including QK normalization, RoPE
   and KV sharing. The cotangent is held fixed in the pairing. -/
import TensorEngine.Proofs.LocalHead.Head
import TensorEngine.Proofs.Blocks.HeadGrad
import TensorEngine.Proofs.PreNormLimit.GradTail

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

variable {S h G : ℕ} (b : Config h)

private abbrev Face (S h : ℕ) := Fin S → Fin (h+h) → ℝ

private def prep (x : Face S h) (p : Fin S) :=
  Ops.ropeFreq b.freq b.scale false p (Ops.rmsnorm b.ε (x p))

private def push (x dx : Face S h) (p : Fin S) :=
  Ops.ropeFreq b.freq b.scale false p (PreNorm.nzD b.ε 1 (x p) (dx p))

private def pull (x u : Face S h) (p : Fin S) :=
  Ops.rmsnormVjp b.ε (Ops.ropeFreq b.freq b.scale true p (u p)) (x p)

private def pair (x y : Face S h) : ℝ := ∑ p, ∑ c, x p c * y p c

private lemma turn_adj (p : ℕ) (u v : Fin (h+h) → ℝ) :
    ∑ c, u c * Ops.ropeFreq b.freq b.scale false p v c =
      ∑ c, Ops.ropeFreq b.freq b.scale true p u c * v c := by
  rw [Fin.sum_univ_add, Fin.sum_univ_add, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun c _ => ?_
  simp only [Ops.ropeFreq_left, Ops.ropeFreq_right, Ops.ropeTurn, Bool.false_eq_true,
    ↓reduceIte, Real.cos_neg, Real.sin_neg]
  ring

private lemma prep_adj (x dx u : Face S h) :
    pair u (push b x dx) = pair (pull b x u) dx := by
  refine sum_congr rfl fun p _ => ?_
  unfold push pull
  rw [turn_adj, PreNorm.nzD_adjoint]
  simp only [Ops.rmsnormGainVjp, mul_one]
  exact sum_congr rfl fun _ _ => mul_comm _ _

private lemma prep_deriv (X : ℝ → Face S h) (dx : Face S h)
    (hx : ∀ p c, HasDerivAt (fun t => X t p c) (dx p c) 0) (p : Fin S) (c : Fin (h+h)) :
    HasDerivAt (fun t => prep b (X t) p c) (push b (X 0) dx p c) 0 := by
  have hr (j : Fin (h+h)) : HasDerivAt (fun t => Ops.rmsnorm b.ε (X t p) j)
      (PreNorm.nzD b.ε 1 (X 0 p) (dx p) j) 0 := by
    simpa only [Ops.rmsnormGain, mul_one, PreNorm.nzD] using NormNet.hasDerivAt_rmsGain_path
      (Fin.pos c) b.ε (fun _ => 1) (fun t => X t p) (dx p) (hx p)
      (add_pos_of_nonneg_of_pos (Ops.meanSquare_nonneg _ _) b.floor) j
  unfold prep push
  refine Fin.addCases (fun j => ?_) (fun j => ?_) c
  · simp only [Ops.ropeFreq_left]
    exact ((hr _).mul_const _).sub ((hr _).mul_const _)
  · simp only [Ops.ropeFreq_right]
    exact ((hr _).mul_const _).add ((hr _).mul_const _)

private lemma copies_adj (u : Fin G → Face S h) (dx : Face S h) :
    (∑ r, pair (u r) dx) = pair (fun p c => Ops.expandVjp (fun i r => u r p i) c) dx := by
  unfold pair
  rw [sum_comm]
  refine sum_congr rfl fun p _ => ?_
  rw [sum_comm]
  simp only [Ops.expandVjp_eq, sum_mul]

/-- At every joint input and tangent, the three input signals in execute
    differentiate the pairing with its forward outputs. -/
theorem group_gradient (X : ℝ → Group G S h ℝ) (dx : Group G S h ℝ)
    (hx : ∀ a p c, HasDerivAt (fun t => X t a p c) (dx a p c) 0) :
    HasDerivAt (fun t => ∑ r, ∑ p, ∑ c, X 0 (.out r) p c * execute b (X t) (.out r) p c)
      ((∑ r, ∑ p, ∑ c, execute b (X 0) (.q r) p c * dx (.q r) p c) +
        (∑ p, ∑ c, execute b (X 0) .k p c * dx .k p c) +
        ∑ p, ∑ c, execute b (X 0) .v p c * dx .v p c) 0 := by
  let A := fun a t => prep b (X t a)
  let dA := fun a => push b (X 0 a) (dx a)
  have ha (a) : ∀ p c, HasDerivAt (fun t => A a t p c) (dA a p c) 0 :=
    prep_deriv b (fun t => X t a) (dx a) (hx a)
  have hhead (r : Fin G) := Blocks.head_hasDerivAt b.τ (A (.q r)) (A .k) (fun t => X t .v)
    (dA (.q r)) (dA .k) (dx .v) (ha (.q r)) (ha .k) (hx .v)
  have hh := HasDerivAt.fun_sum (u := univ) fun r _ =>
    HasDerivAt.fun_sum (u := univ) fun p _ =>
      HasDerivAt.fun_sum (u := univ) fun c _ => (hhead r p c).const_mul (X 0 (.out r) p c)
  refine hh.congr_deriv ?_
  let u := fun r => X 0 (.out r)
  let q := fun r => A (.q r) 0
  let k := A .k 0
  let v := X 0 .v
  let dk := fun r => Blocks.headDK S (h+h) b.τ (q r) k v (u r)
  let dv := fun r => Blocks.headDV S (h+h) b.τ (q r) k v (u r)
  have hadj (r : Fin G) :
      pair (u r) (Blocks.headTan b.τ (q r) k v (dA (.q r)) (dA .k) (dx .v)) =
        pair (execute b (X 0) (.q r)) (dx (.q r)) + pair (dk r) (dA .k) + pair (dv r) (dx .v) := by
    refine (Blocks.head_adj b.τ (q r) k v (dA (.q r)) (dA .k) (dx .v) (u r)).trans ?_
    exact congrArg (fun z => z + pair (dk r) (dA .k) + pair (dv r) (dx .v))
      (prep_adj b (X 0 (.q r)) _ _)
  refine (sum_congr rfl fun r _ => hadj r).trans ?_
  rw [sum_add_distrib, sum_add_distrib, copies_adj dk, copies_adj dv]
  exact congrArg (fun z => (∑ r, pair (execute b (X 0) (.q r)) (dx (.q r))) + z +
    pair (execute b (X 0) .v) (dx .v)) (prep_adj b (X 0 .k) _ _)

end TensorEngine.Programs.AdamNet.LocalHead
