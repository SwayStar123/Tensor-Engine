import TensorEngine.Proofs.Rates.PairDefs
import TensorEngine.Proofs.TPCor.NTK.Gradient
import TensorEngine.Proofs.TPCor.Rows

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK

open Programs
open Programs.NoRank.Initial (Draw GaussianDraws)

/-- A coordinate of a forward activation or a scaled reverse-mode adjoint [M:340-365]. -/
structure Signal (l : ℕ) where
  val : (Fin l → ℝ) → ℝ
  borel : Measurable val
  bound : Programs.Measurable.PolyBounded val

/-- The reverse pass emits an outer product per use and one accumulated adjoint per vector parameter. -/
structure BackwardPass (α : Type) (b : ℕ) where
  matrices : ℕ
  uses : ℕ
  vectors : ℕ
  owner : Fin uses → Fin matrices
  source : Fin b → Fin uses → α
  adjoint : Fin b → Fin uses → α
  vector : Fin b → Fin vectors → α

def assemble {u m v : ℕ} (owner : Fin u → Fin m) (D C : Fin u → Fin u → ℝ) (V : Fin v → ℝ) : ℝ :=
  (∑ s, ∑ t, if owner s = owner t then D s t * C s t else 0) + ∑ j, V j

/-- Physical axes of the trainable tensors in [M:340-365]. -/
structure Axes (C : Type) (m v : ℕ) where
  dst : Fin m → C
  src : Fin m → C
  vec : Fin v → C

namespace Axes

variable {α C : Type} {b m v : ℕ}

abbrev Parameter (A : Axes C m v) (N : C → ℕ) :=
  (Σ w : Fin m, Fin (N (A.dst w)) × Fin (N (A.src w))) ⊕ (Σ j : Fin v, Fin (N (A.vec j)))

variable (B : BackwardPass α b) (A : Axes C B.matrices B.vectors)

def coordinate (N : C → ℕ) (read : (c : C) → Fin (N c) → α → ℝ) (a : Fin b) :
    A.Parameter N → ℝ
  | .inl ⟨w, i, j⟩ =>
    (∑ s, if B.owner s = w then
      read (A.dst w) i (B.adjoint a s) * read (A.src w) j (B.source a s) else 0) /
      (Real.sqrt (N (A.dst w)) * Real.sqrt (N (A.src w)))
  | .inr ⟨v, i⟩ => read (A.vec v) i (B.vector a v) / Real.sqrt (N (A.vec v))

/-- Shared parameters contribute all ordered pairs of uses on their physical axes [M:382-384]. -/
def contraction (pair : C → α → α → ℝ) (a a' : Fin b) : ℝ :=
  assemble B.owner (fun s t => pair (A.dst (B.owner s)) (B.adjoint a s) (B.adjoint a' t))
    (fun s t => pair (A.src (B.owner s)) (B.source a s) (B.source a' t))
    (fun v => pair (A.vec v) (B.vector a v) (B.vector a' v))

end Axes

/-- Reorder the Gram of normalized outer products into pairings on the two axes. -/
private theorem sum_normalized_outer {u r c : ℕ}
    (adj adj' : Fin u → Fin r → ℝ) (src src' : Fin u → Fin c → ℝ) :
    (∑ p : Fin r × Fin c,
      ((∑ s, adj s p.1 * src s p.2) / (Real.sqrt r * Real.sqrt c)) *
        ((∑ t, adj' t p.1 * src' t p.2) / (Real.sqrt r * Real.sqrt c))) =
      ∑ s, ∑ t, Rates.meanProd r (adj s) (adj' t) * Rates.meanProd c (src s) (src' t) := by
  have hscale :
      (Real.sqrt r * Real.sqrt c) * (Real.sqrt r * Real.sqrt c) = (r : ℝ) * c := by
    calc
      _ = Real.sqrt r ^ 2 * Real.sqrt c ^ 2 := by ring
      _ = _ := by rw [Real.sq_sqrt (Nat.cast_nonneg r), Real.sq_sqrt (Nat.cast_nonneg c)]
  calc
    _ = ∑ p : Fin r × Fin c, ∑ st : Fin u × Fin u,
        (adj st.1 p.1 * adj' st.2 p.1 / r) * (src st.1 p.2 * src' st.2 p.2 / c) := by
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [div_mul_div_comm, hscale, Finset.sum_mul_sum, Fintype.sum_prod_type, Finset.sum_div]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [div_mul_div_comm]
      exact congrArg (fun x : ℝ => x / ((r : ℝ) * c)) (by ring)
    _ = ∑ st : Fin u × Fin u, ∑ p : Fin r × Fin c,
        (adj st.1 p.1 * adj' st.2 p.1 / r) * (src st.1 p.2 * src' st.2 p.2 / c) :=
      Finset.sum_comm
    _ = _ := by
      simp only [Fintype.sum_prod_type, Rates.meanProd, Finset.sum_div]
      refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => ?_
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]

/-- Factor the finite Gram in physical parameter coordinates, including rectangular and empty blocks. -/
theorem empirical_eq_contraction {α C : Type} {b : ℕ} (B : BackwardPass α b)
    (A : Axes C B.matrices B.vectors) (N : C → ℕ) (read : (c : C) → Fin (N c) → α → ℝ)
    (a a' : Fin b) :
    (∑ j, Axes.coordinate B A N read a j * Axes.coordinate B A N read a' j) =
      Axes.contraction B A (fun c x y =>
        Rates.meanProd (N c) (fun i => read c i x) (fun i => read c i y)) a a' := by
  classical
  let pair (c : C) (x y : α) : ℝ :=
    Rates.meanProd (N c) (fun i => read c i x) (fun i => read c i y)
  let contribution (w : Fin B.matrices) (s t : Fin B.uses) : ℝ :=
    if B.owner s = w ∧ B.owner t = w then
      pair (A.dst w) (B.adjoint a s) (B.adjoint a' t) *
        pair (A.src w) (B.source a s) (B.source a' t)
    else 0
  have hmatrix (w : Fin B.matrices) :
      (∑ p : Fin (N (A.dst w)) × Fin (N (A.src w)),
        Axes.coordinate B A N read a (.inl ⟨w, p⟩) *
          Axes.coordinate B A N read a' (.inl ⟨w, p⟩)) =
        ∑ s, ∑ t, contribution w s t := by
    let adj (i : Fin b) (s : Fin B.uses) (j : Fin (N (A.dst w))) : ℝ :=
      if B.owner s = w then read (A.dst w) j (B.adjoint i s) else 0
    let src (i : Fin b) (s : Fin B.uses) (j : Fin (N (A.src w))) : ℝ :=
      read (A.src w) j (B.source i s)
    have hcoord (i : Fin b) (p : Fin (N (A.dst w)) × Fin (N (A.src w))) :
        Axes.coordinate B A N read i (.inl ⟨w, p⟩) =
          (∑ s, adj i s p.1 * src i s p.2) /
            (Real.sqrt (N (A.dst w)) * Real.sqrt (N (A.src w))) := by
      rcases p with ⟨row, col⟩
      simp only [Axes.coordinate]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases hs : B.owner s = w <;> simp [adj, src, hs]
    simp only [hcoord]
    rw [sum_normalized_outer (adj a) (adj a') (src a) (src a')]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => ?_
    by_cases hs : B.owner s = w <;> by_cases ht : B.owner t = w <;>
      simp [adj, src, contribution, pair, Rates.meanProd, hs, ht]
  change _ = Axes.contraction B A pair a a'
  simp only [Fintype.sum_sum_type, Fintype.sum_sigma, Axes.contraction, assemble]
  congr 1
  · calc
      _ = ∑ w, ∑ s, ∑ t, contribution w s t :=
        Finset.sum_congr rfl fun w _ => hmatrix w
      _ = ∑ s, ∑ w, ∑ t, contribution w s t := Finset.sum_comm
      _ = ∑ s, ∑ t, ∑ w, contribution w s t :=
        Finset.sum_congr rfl fun s _ => Finset.sum_comm
      _ = _ := by
        refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => ?_
        rw [Finset.sum_eq_single_of_mem (B.owner s) (Finset.mem_univ _)]
        · by_cases hst : B.owner s = B.owner t
          · simp [contribution, hst]
          · simp [contribution, hst, Ne.symm hst]
        · intro w _ hw
          simp [contribution, Ne.symm hw]
  · refine Finset.sum_congr rfl fun v _ => ?_
    simp only [Axes.coordinate, pair, Rates.meanProd, div_mul_div_comm,
      Real.mul_self_sqrt (Nat.cast_nonneg (N (A.vec v))), Finset.sum_div]

variable {M d k b : ℕ} (P : RowProgram M d) (B : BackwardPass (Signal (d + k)) b)

private abbrev squareAxes (m v : ℕ) : Axes Unit m v := ⟨fun _ => (), fun _ => (), fun _ => ()⟩

abbrev Parameter (m v n : ℕ) := (squareAxes m v).Parameter (fun _ => n)

def coordinate {n : ℕ} (q : Draw M d n) (a : Fin b) : Parameter B.matrices B.vectors n → ℝ :=
  Axes.coordinate B (squareAxes _ _) (fun _ => n) (fun _ i f => f.val (P.row k q i)) a

def empirical {n : ℕ} (q : Draw M d n) (a a' : Fin b) : ℝ :=
  ∑ j, coordinate P B q a j * coordinate P B q a' j

def contraction {α : Type} {b : ℕ} (B : BackwardPass α b) (pair : α → α → ℝ) :=
  Axes.contraction B (squareAxes _ _) (fun _ => pair)

def samplePair {n : ℕ} (q : Draw M d n) (x y : Signal (d + k)) : ℝ :=
  Rates.meanProd n (fun i => x.val (P.row k q i)) (fun i => y.val (P.row k q i))

def limitPair (x y : Signal (d + k)) : ℝ := P.meanTest (fun u => x.val u * y.val u)

variable {ro : Fin d → Bool} (hb : P.BackpropLike ro k)
  (hφ : ∀ t < k, Programs.Measurable.PolyBounded (P.φ t))
  {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (q : ∀ n, Ω → Draw M d n)
  (hq : GaussianDraws (fun _ => ν) P.μ P.S q)

include hb hφ hq in
theorem signal_pair_ae (x y : Signal (d + k)) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => samplePair P (q n ω) x y) atTop (𝓝 (limitPair P x y)) := by
  have hm := x.borel.mul y.borel
  have h := P.polynomial_test_rate hφ hm (x.bound.mul y.bound)
  rw [P.regressionMean_eq hm (P.backprop_row_law hφ hb)] at h
  exact P.testRate_ae h ν q hq

theorem contraction_ae (h : ∀ x y : Signal (d + k), ∀ᵐ ω ∂ν,
    Tendsto (fun n => samplePair P (q n ω) x y) atTop (𝓝 (limitPair P x y))) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => empirical P B (q n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) := by
  have hmatrix := ae_all_iff.2 fun a : Fin b => ae_all_iff.2 fun a' : Fin b =>
    ae_all_iff.2 fun s : Fin B.uses => ae_all_iff.2 fun t : Fin B.uses =>
      (h (B.adjoint a s) (B.adjoint a' t)).and (h (B.source a s) (B.source a' t))
  have hvector := ae_all_iff.2 fun a : Fin b => ae_all_iff.2 fun a' : Fin b =>
    ae_all_iff.2 fun v : Fin B.vectors => h (B.vector a v) (B.vector a' v)
  filter_upwards [hmatrix, hvector] with ω hm hv
  intro a a'
  have he (n : ℕ) :
      empirical P B (q n ω) a a' = contraction B (samplePair P (q n ω)) a a' :=
    empirical_eq_contraction B (squareAxes _ _) (fun _ => n)
      (fun _ i f => f.val (P.row k (q n ω) i)) a a'
  simp only [he, contraction, Axes.contraction, assemble]
  refine Tendsto.add (tendsto_finsetSum Finset.univ fun s _ => ?_)
    (tendsto_finsetSum Finset.univ fun v _ => hv a a' v)
  refine tendsto_finsetSum Finset.univ fun t _ => ?_
  by_cases hst : B.owner s = B.owner t
  · simp only [if_pos hst]
    exact (hm a a' s t).1.mul (hm a a' s t).2
  · simpa only [if_neg hst] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (0 : ℝ)) atTop (𝓝 0))

include hb hφ hq in
/-- The Gram assembled from the BP-like tape converges on every coupling [F:201-214]. -/
theorem bplike_ntk_at_init :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => empirical P B (q n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) :=
  contraction_ae P B ν q (signal_pair_ae P hb hφ ν q hq)

/-- The interpretation of a backward program as a derivative is a finite-width chain-rule identity [M:345-365]. -/
theorem tangentKernel_eq_empirical {n : ℕ} {ι : Type} [Fintype ι] [DecidableEq ι]
    (e : ι ≃ Parameter B.matrices B.vectors n) {u : ι → ℝ}
    {f : (ι → ℝ) → Fin b → ℝ} {z : Draw M d n}
    (h : ∀ a j, gradient f u a j = coordinate P B z a (e j)) (a a' : Fin b) :
    tangentKernel f u a a' = empirical P B z a a' := by
  simpa only [tangentKernel, h, empirical] using
    e.sum_comp (fun j => coordinate P B z a j * coordinate P B z a' j)

include hb hφ hq in
/-- A BP-like signal Gram gives the Jacobian limit when its coordinates certify the finite derivative. -/
theorem network_ntk_at_init
    {ι : ℕ → Type} [∀ n, Fintype (ι n)] [∀ n, DecidableEq (ι n)]
    (e : ∀ n, ι n ≃ Parameter B.matrices B.vectors n)
    (f : ∀ n, (ι n → ℝ) → Fin b → ℝ) (u : ∀ n, Ω → ι n → ℝ)
    (hgrad : ∀ n, ∀ᵐ ω ∂ν, ∀ a, HasCoordinates (fun w => f n w a) (u n ω)
      (fun j => coordinate P B (q n ω) a (e n j))) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => tangentKernel (f n) (u n ω) a a') atTop
      (𝓝 (contraction B (limitPair P) a a')) := by
  filter_upwards [ae_all_iff.2 hgrad, bplike_ntk_at_init P B hb hφ ν q hq] with ω hg hK
  intro a a'
  exact (hK a a').congr' (Filter.Eventually.of_forall fun n =>
    (tangentKernel_eq_empirical P B (e n) (fun i j => (hg n i).gradient_eq j) a a').symm)

end TensorEngine.TPCor.NTK
