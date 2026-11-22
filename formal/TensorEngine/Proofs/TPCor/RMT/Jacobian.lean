import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Matrix.PosDef
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.TPCor.RMT.FreeProductMoments

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

variable {d n : ℕ}

/-- The square weights start after the fixed-fan-in input layer of Limits.pre [J:27–39]. -/
def bodyRaw (d n : ℕ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Square n
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Square n) (bodyRaw d n s p.1) (Matrix.of p.2)

def gates (φ g : ℝ → ℝ) (x : Fin d → ℝ) :
    (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Fin n → ℝ
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Fin n → ℝ) (gates φ g x s p.1)
      (fun i => g (Limits.pre d n 1 φ x s p.1 i))

theorem gates_apply (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (j : Fin s) (i : Fin n) : gates φ g x s p j i = g (gates φ id x s p j i) := by
  sorry

/-- The ordered body product uses the supplied gate at each executed preactivation. -/
def bodyGateProduct (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    Square n :=
  ((List.ofFn fun j : Fin s => ((Real.sqrt n)⁻¹ • bodyRaw d n s p j) *
    Matrix.diagonal (gates φ g x s p j)).reverse).prod

def bodyGram (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  let J := bodyGateProduct φ g x s p
  J.conjTranspose * J

theorem bodyGram_hermitian (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    (bodyGram φ g x s p).IsHermitian := Matrix.isHermitian_conjTranspose_mul_self _

def bodyMap (φ : ℝ → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → (Fin n → ℝ) → Fin n → ℝ
  | 0, _ => id
  | s + 1, p => fun h => Ops.linear ((Real.sqrt n)⁻¹) p.2 (fun i => φ (bodyMap φ s p.1 h i))

def firstPre (φ : ℝ → ℝ) (x : Fin d → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin n → ℝ
  | 0, p => Limits.pre d n 1 φ x 0 p
  | s + 1, p => firstPre φ x s p.1

def derivativeMatrix (φ : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  Matrix.of fun i j => (fderiv ℝ (bodyMap φ s p) (firstPre φ x s p)) (Pi.single j 1) i

/-- At differentiable executed preactivations the matrix product is the derivative of the body [J:27–36]. -/
theorem bodyGateProduct_derivative (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (hg : ∀ j i, HasDerivAt φ (g (gates φ id x s p j i)) (gates φ id x s p j i)) :
    ∃ L : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ), HasFDerivAt (bodyMap φ s p) L (firstPre φ x s p) ∧
      ∀ v, L v = (bodyGateProduct φ g x s p).mulVec v := by
  sorry

def gateMoment (φ g : ℝ → ℝ) (x : Fin d → ℝ) (j k : ℕ) : ℝ :=
  let q := Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j
  Limits.gaussAvg (fun z => g z ^ (2 * k)) q.toNNReal

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [probP : IsProbabilityMeasure P]

structure MLPDraw (P : Measure Ω) (d s : ℕ) where
  raw : (n : ℕ) → Ω → Limits.Space d (n + 1) (s + 1)
  law : ∀ n, MeasurePreserving (raw n) P (Limits.law d (n + 1) (s + 1))

/-- A marginal of the executed product law supplies exactly the independent body matrices [J:39]. -/
theorem body_weight_law {s : ℕ} (X : MLPDraw P d s) (n : ℕ) :
    MeasurePreserving (fun ω (a : Programs.Idx s (n + 1)) =>
      bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2) P (Programs.matsLaw s (n + 1)) := by
  sorry

/-- The gate may be a bounded Borel version of a weak derivative, including a specified value at an atom. -/
structure GateData (φ g : ℝ → ℝ) : Prop where
  activation_measurable : Measurable φ
  activation_growth : ∃ C : ℝ, ∃ p : ℕ, ∀ x, |φ x| ≤ C * (1 + |x|) ^ p
  gate_measurable : Measurable g
  gate_bound : ∃ R : ℝ, ∀ x, |g x| ≤ R

/-- Gaussian layers avoid derivative exceptions except at zero-variance inputs [N:60–71, J:73–76]. -/
theorem bodyGateProduct_eq_derivative_as {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
      let p := X.raw n ω
      DifferentiableAt ℝ (bodyMap φ s p) (firstPre φ x s p) ∧
        derivativeMatrix φ x s p = bodyGateProduct φ g x s p := by
  sorry

/-- The Borel forward master theorem gives each squared-gate marginal, including zero variances [N:60–71, J:58]. -/
theorem mlp_gate_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (j : Fin s) (k : ℕ) :
    ASLimit P (fun n ω => (∑ i, gates φ g x s (X.raw n ω) j i ^ (2 * k)) / (n + 1 : ℕ))
      (gateMoment φ g x j k) := by
  sorry

/-- The normalized body Gram power is the matrix word to which the joint planar law applies [J:32–36]. -/
theorem bodyGram_word (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s k : ℕ) (p : Limits.Space d n (s + 1)) :
    normalizedTrace (bodyGram φ g x s p ^ k) =
      wordTrace (gramWord s k) (fun j => (Real.sqrt n)⁻¹ • bodyRaw d n s p j)
        (fun j => Matrix.diagonal (gates φ g x s p j)) := by
  let W := fun j => (Real.sqrt n)⁻¹ • bodyRaw d n s p j
  let ev := Letter.eval W (fun j => Matrix.diagonal (gates φ g x s p j))
  have hbody : ((bodyWord s).map ev).prod = bodyGateProduct φ g x s p := by
    simp only [bodyWord, bodyGateProduct, List.map_flatten, List.prod_flatten, List.map_reverse,
      List.map_ofFn, Function.comp_def, List.map_cons, List.map_nil, List.prod_cons,
      List.prod_nil, ev, W, Letter.eval, mul_one]
  have hadj (f : Letter s s → Letter s s) (hf : ∀ l, ev (f l) = (ev l).conjTranspose) :
      (((bodyWord s).reverse.map f).map ev).prod = (bodyGateProduct φ g x s p).conjTranspose := by
    rw [← hbody, Matrix.conjTranspose_list_prod]
    simp only [List.map_reverse, List.map_map, Function.comp_def, hf]
  change normalizedTrace _ = normalizedTrace (((gramWord s k).map ev).prod)
  apply congrArg normalizedTrace
  simp only [bodyGram, gramWord, List.map_flatten, List.prod_flatten, List.map_replicate,
    List.prod_replicate, List.map_append, List.prod_append]
  rw [hadj, hbody]
  intro l
  cases l with
  | weight j tr =>
    cases tr with
    | false => rfl
    | true =>
      change W j = (W j).conjTranspose.conjTranspose
      exact (Matrix.conjTranspose_conjTranspose _).symm
  | external j =>
    change Matrix.diagonal (gates φ g x s p j) = (Matrix.diagonal (gates φ g x s p j)).conjTranspose
    rw [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.diagonal_transpose]

/-- Each permutation contributes a finite product of marginal moments over its cycles. -/
private theorem tendsto_freeWishart {u v : ℕ → ℕ → ℝ} {a b : ℕ → ℝ}
    (hu : ∀ r, Tendsto (fun n => u n r) atTop (𝓝 (a r)))
    (hv : ∀ r, Tendsto (fun n => v n r) atTop (𝓝 (b r))) (k : ℕ) :
    Tendsto (fun n => freeWishart (u n) (v n) k) atTop (𝓝 (freeWishart a b k)) := by
  classical
  by_cases hk : k = 0
  · simpa only [freeWishart, if_pos hk] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
  simp only [freeWishart, if_neg hk]
  refine tendsto_finsetSum Finset.univ fun π _ => ?_
  by_cases hπ : π.partition.parts.card + (π⁻¹ * finRotate k).partition.parts.card = k + 1
  · simp only [if_pos hπ]
    exact (tendsto_multiset_prod π.partition.parts (fun r _ => hv r)).mul
      (tendsto_multiset_prod (π⁻¹ * finRotate k).partition.parts (fun r _ => hu r))
  · simp only [if_neg hπ]
    exact tendsto_const_nhds

/-- Pointwise convergence of the layer moments passes through the finite depth recursion. -/
private theorem tendsto_productMoments {s : ℕ} :
    ∀ {u : ℕ → Fin s → ℕ → ℝ} {a : Fin s → ℕ → ℝ},
      (∀ j r, Tendsto (fun n => u n j r) atTop (𝓝 (a j r))) →
      ∀ k, Tendsto (fun n => productMoments (u n) k) atTop (𝓝 (productMoments a k)) := by
  induction s with
  | zero =>
    intro u a hu k
    simpa only [productMoments, List.ofFn_zero, List.foldr_nil] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
  | succ s ih =>
    intro u a hu k
    have htail := ih (u := fun n j => u n j.succ) (a := fun j => a j.succ)
      (fun j r => hu j.succ r)
    simpa only [productMoments, List.ofFn_succ, List.foldr_cons] using
      tendsto_freeWishart (fun r => hu 0 r) htail k

/-- The finite Gram moment polynomial preserves almost-sure convergence of the separate gate moments [J:46–57]. -/
theorem gram_word_limit {s : ℕ} {W : (n : ℕ) → Ω → Fin s → Square (n + 1)}
    {b : (n : ℕ) → Ω → Fin s → Fin (n + 1) → ℝ} {a : Fin s → ℕ → ℝ}
    (h : PlanarAS P W (fun n ω j => Matrix.diagonal (b n ω j)))
    (hm : ∀ j k, ASLimit P (fun n ω => (∑ i, b n ω j i ^ (2 * k)) / (n + 1 : ℕ)) (a j k))
    (k : ℕ) : ASLimit P (fun n ω => wordTrace (gramWord s k) (W n ω)
      (fun j => Matrix.diagonal (b n ω j))) (productMoments a k) := by
  have hall : ∀ᵐ ω ∂P, ∀ j r, Tendsto
      (fun n => (∑ i, b n ω j i ^ (2 * r)) / (n + 1 : ℕ)) atTop (𝓝 (a j r)) :=
    ae_all_iff.mpr fun j => ae_all_iff.mpr fun r => hm j r
  filter_upwards [h (gramWord s k), hall] with ω herror hω
  have hp : Tendsto (fun n => planarTrace (gramWord s k) (fun j => Matrix.diagonal (b n ω j)))
      atTop (𝓝 (productMoments a k)) := by
    have heval (n : ℕ) := planar_gram_moments s (n + 1) k (Nat.zero_lt_succ n) (b n ω)
    simp only [heval]
    exact tendsto_productMoments hω k
  simpa only [sub_add_cancel, zero_add] using herror.add hp

/-- The squared singular moments of the body follow from its gate marginals and circular weights [J:46–57]. -/
theorem bodyGram_trace_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x s (X.raw n ω) ^ k))
      (productMoments (fun j : Fin s => gateMoment φ g x j) k) := by
  let Y : SquareDraw P s :=
    ⟨fun n ω a => bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2, body_weight_law X⟩
  let b := fun n ω => gates φ g x s (X.raw n ω)
  obtain ⟨R, hR⟩ := hg.gate_bound
  have hb (n ω j i) : |b n ω j i| ≤ R := by
    change |gates φ g x s (X.raw n ω) j i| ≤ R
    rw [gates_apply φ g x s (X.raw n ω) j i]
    exact hR _
  have h := gram_word_limit (diagonal_planarAS Y b R hb) (mlp_gate_moments X hd hg x) k
  simp only [bodyGram_word]
  exact h

/-- Uniformly bounded gates and the Gaussian operator tail bound the eventual Gram spectra [X:73–77]. -/
theorem bodyGram_spectral_bound {s : ℕ} (X : MLPDraw P d s) {φ g : ℝ → ℝ}
    (hg : ∃ R : ℝ, ∀ z, |g z| ≤ R)
    (x : Fin d → ℝ) : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i,
      (bodyGram_hermitian φ g x s (X.raw n ω)).eigenvalues i ∈ Set.Icc 0 R := by
  sorry

include probP in
/-- Compact Gram spectra and convergent moments give a unique compactly supported positive law [R:21–37]. -/
theorem existsUnique_gram_law {A : (n : ℕ) → Ω → Square (n + 1)}
    (hA : ∀ n ω, (A n ω).IsHermitian) {a : ℕ → ℝ}
    (hb : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R)
    (hm : ∀ k, ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) (a k)) :
    ∃! ν : Measure ℝ, CompactLaw ν ∧ (∀ᵐ x ∂ν, 0 ≤ x) ∧ ∀ k, moment ν k = a k := by
  sorry

/-- Positive Gram ESD convergence pushes forward to the singular values by square root [J:32–36]. -/
theorem weakAS_sqrt {μ : ℕ → Ω → Measure ℝ} {ν : Measure ℝ}
    (h : WeakAS P μ ν) (hp : ∀ n ω, ∀ᵐ x ∂(μ n ω), 0 ≤ x) (hν : ∀ᵐ x ∂ν, 0 ≤ x) :
    WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  sorry

/-- The body Gram ESD and singular-value ESD converge to the squared-gate free product and its square root [J:73–83, thm:JacSVMLP corrected]. -/
theorem mlp_body_gate_spectra {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) :
    let μ := fun n ω => esd (bodyGram_hermitian φ g x s (X.raw n ω))
    ∃! ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  let hA := fun n ω => bodyGram_hermitian φ g x s (X.raw n ω)
  have hm := bodyGram_trace_moments X hd hg x
  obtain ⟨ν, hν, hu⟩ := existsUnique_gram_law hA (bodyGram_spectral_bound X (φ := φ) hg.gate_bound x) hm
  have hw := weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n)
    (fun n ω => bodyGram φ g x s (X.raw n ω)) hA hν.1
    (fun k => by
      rw [hν.2.2 k]
      exact hm k)
  refine ⟨ν, ⟨hν, hw, weakAS_sqrt hw ?_ hν.2.1⟩, fun y hy => hu y hy.1⟩
  intro n ω
  exact ae_esd_of_eigenvalues (hA n ω)
    (Matrix.eigenvalues_conjTranspose_mul_self_nonneg (bodyGateProduct φ g x s (X.raw n ω)))

/-- The classical derivative has the Gram and singular-value limits of [J:73–83] with squared gates. -/
theorem mlp_body_derivative_esd {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    let μ := fun n ω => esd (Matrix.isHermitian_conjTranspose_mul_self
      (derivativeMatrix φ x s (X.raw n ω)))
    ∃ ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  obtain ⟨ν, ⟨hν, hw, hs⟩, _⟩ := mlp_body_gate_spectra X hd hg x
  have he : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, esd (bodyGram_hermitian φ g x s (X.raw n ω)) =
      esd (Matrix.isHermitian_conjTranspose_mul_self (derivativeMatrix φ x s (X.raw n ω))) := by
    filter_upwards [bodyGateProduct_eq_derivative_as X hd hg x hder hzero] with ω hω
    exact hω.mono fun n hn => congrArg
      (fun J : Square (n + 1) => esd (Matrix.isHermitian_conjTranspose_mul_self J)) hn.2.symm
  refine ⟨ν, hν, hw.congr he, hs.congr ?_⟩
  filter_upwards [he] with ω hω
  exact hω.mono fun n hn => congrArg (fun ξ : Measure ℝ => ξ.map Real.sqrt) hn

/- [J:79] \Spec{J^{\trsp}J}\asto\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots\boxtimes\mu_{\phi'(Z^{h^{L-1}})}\boxtimes\mump^{\boxtimes(L-1)}
   [J:81] “$\mu_{\phi'(Z^{h^{l}})}$ is the distribution of the random variable $\phi'(Z^{h^{l}})$”.
   L = 2, φ(z) = 2z, g = 2 everywhere: a smooth activation with bounded derivative,
   independent weights [J:39]. J is twice the second-layer matrix. The printed law is MP(1) scaled by 2. -/
theorem linear_gate_square_counterexample (X : MLPDraw P 1 1) :
    let φ := fun z : ℝ => 2 * z
    let g := fun _ : ℝ => (2 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let μ := fun n ω => esd (bodyGram_hermitian φ g x 1 (X.raw n ω))
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x 1 (X.raw n ω))) 4 ∧
      WeakAS P μ ((marchenkoPastur 1).map (fun z => 4 * z)) ∧
      ¬ WeakAS P μ ((marchenkoPastur 1).map (fun z => 2 * z)) := by
  sorry

/- [J:85] “When $\phi$ is identity, \cref{thm:JacSVMLP} just recovers the Marchenko-Pastur Law.”
   L = 3, φ = id, g = 1, independent [J:39] weights. Matching moment two forces ρ = 2,
   where the third MP moment is 11 and the executed limit is 12. -/
theorem identity_two_weights_counterexample (X : MLPDraw P 1 2) :
    let g := fun _ : ℝ => (1 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let T := fun k : ℕ => fun n ω => normalizedTrace (bodyGram id g x 2 (X.raw n ω) ^ k)
    ASLimit P (T 2) 3 ∧ ASLimit P (T 3) 12 ∧
      ∀ ρ : ℝ, 0 < ρ → ¬ WeakAS P
        (fun n ω => esd (bodyGram_hermitian id g x 2 (X.raw n ω))) (marchenkoPastur ρ) := by
  sorry

/- [J:77] “Then its Jacobian $J=\partial h^L/\partial {h^1} \in \R^{n\times n}$ on a fixed input $\xi \in \R^d$ has the $n\to\infty$ limit”.
   ReLU is the explicit example in [J:75]. With ξ=0 and L=2 the first preactivation is exactly zero. -/
theorem relu_zero_input_body_nondifferentiable (X : MLPDraw P 1 1) (n : ℕ) :
    ∀ᵐ ω ∂P, ¬ DifferentiableAt ℝ (bodyMap (fun z => max z 0) 1 (X.raw n ω))
      (firstPre (fun z => max z 0) (fun _ : Fin 1 => 0) 1 (X.raw n ω)) := by
  sorry

end TensorEngine.TPCor.RMT
