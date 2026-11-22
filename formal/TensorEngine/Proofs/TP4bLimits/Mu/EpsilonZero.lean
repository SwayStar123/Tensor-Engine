import TensorEngine.Proofs.TP4bLimits.Mu.MLP
import TensorEngine.Proofs.TP4bLimits.Mu.Adam
import TensorEngine.Proofs.LearningRateTransfer.SPTanh.Events
import TensorEngine.Proofs.Programs.Adam.Eps0SignDefs
import TensorEngine.Proofs.Programs.Adam.Eps0Limit
import TensorEngine.Proofs.Programs.NonSmooth.PB
import Mathlib.Logic.Equiv.Fin.Basic

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS
open Limits (PseudoLipschitz)

variable {V B D T : ℕ}

abbrev Seed (V : ℕ) := Fin V → ℝ

/-- With no matrix primitives the ket is iterated integration over fresh inner seeds [defn:ket]. -/
def population (μ : Measure (Seed V)) : Row 0 V 0 → Seed V → ℝ
  | .vector v => fun x => x v
  | .scalar s => Fin.elim0 s
  | .mul m _ _ => Fin.elim0 m
  | .outer (r := r) f es => fun x =>
    ∫ y : Fin r → Seed V, f (fun a j => population μ (es j) (Fin.cases x y a))
      ∂(Measure.pi fun _ : Fin r => μ)

/-- Apply the repo's Borel polynomial-growth condition to the joint tuple of outer slots. -/
def SlotsPB {a k : ℕ} (f : (Fin a → Fin k → ℝ) → ℝ) : Prop :=
  GenX.NonSmooth.PB (fun z : Fin (a*k) → ℝ => f (fun i j => z (finProdFinEquiv (i, j))))

/-- Discontinuities are tested on the joint arguments, including all independent inner slots. -/
def GoodAt (μ : Measure (Seed V)) : Row 0 V 0 → Prop
  | .vector _ => True
  | .scalar s => Fin.elim0 s
  | .mul m _ _ => Fin.elim0 m
  | .outer (r := r) f es =>
    (∀ j, GoodAt μ (es j)) ∧ SlotsPB f ∧
    ∀ᵐ x ∂(Measure.pi fun _ : Fin (r+1) => μ),
      ContinuousAt f (fun a j => population μ (es j) (x a))

private theorem GoodAt.borel {μ : Measure (Seed V)} :
    (e : Row 0 V 0) → GoodAt μ e → e.kernels (fun f => Measurable f)
  | .vector _, _ => trivial
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer (r := r) (k := k) f es, h => by
    refine ⟨?_, fun j => GoodAt.borel (es j) (h.1 j)⟩
    let pack (z : Fin (r+1) → Fin k → ℝ) (b : Fin ((r+1)*k)) :=
      z (finProdFinEquiv.symm b).1 (finProdFinEquiv.symm b).2
    have hm : Measurable pack := measurable_pi_iff.2 fun b =>
      (measurable_pi_apply (finProdFinEquiv.symm b).2).comp
        (measurable_pi_apply (finProdFinEquiv.symm b).1)
    simpa only [Function.comp_def, pack, Equiv.symm_apply_apply] using h.2.1.1.comp hm

/-- The exceptional set belongs to the joint gradient *history* at one trainable entry. -/
def HistoryContinuity (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (T : ℕ) : Prop :=
  ∀ t, t < T → ∀ v, GenX.NonSmooth.PB (u.vectorQ v t) ∧
    ∀ᵐ x ∂stdPi V, ContinuousAt (u.vectorQ v t)
      (fun j => population (stdPi V) (((assignments u o (t+1)).2 j).vector v) x)

def seedMeasure {n : ℕ} (x : Fin n → Seed V) : Measure (Seed V) :=
  (n : ℝ≥0∞)⁻¹ • ∑ i, Measure.dirac (x i)

theorem empirical_population {n : ℕ} (x : PrimitiveDraw 0 V n) (e : Row 0 V 0)
    (he : e.kernels (fun f => Measurable f)) (i : Fin n) :
    e.eval (initial Fin.elim0 x) i = population (seedMeasure x.1) e (x.1 i) := by
  sorry

/-- One given-space event of Gaussian input quadrature, before introducing any discontinuous Q. -/
theorem seed_quadrature {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω}
    (X : ∀ n, Ω → PrimitiveDraw 0 V n) (hX : ∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 V n)) :
    ∀ᵐ ω ∂ν, ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f ((X n ω).1 i)) / n) atTop (𝓝 (∫ x, f x ∂stdPi V)) := by
  sorry

abbrev SeedPair (V : ℕ) := Seed V × Seed V

def Marginals {n : ℕ} (x : Fin n → Seed V) (γ : Measure (SeedPair V)) : Prop :=
  MeasurePreserving Prod.fst γ (seedMeasure x) ∧ MeasurePreserving Prod.snd γ (stdPi V)

/-- Match the common mass in each Gaussian continuity box, coupling the remainders arbitrarily. -/
theorem seed_grid_coupling (x : (n : ℕ) → Fin n → Seed V)
    (h : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V)))
    (ε : ℝ) (hε : 0 < ε) :
    ∀ᶠ n in atTop, ∃ γ : Measure (SeedPair V), Marginals (x n) γ ∧
      γ {z | ε ≤ ‖z.1 - z.2‖} ≤ ENNReal.ofReal ε := by
  sorry

/-- A diagonal choice of finite box couplings has vanishing displacement in probability. -/
theorem seed_coupling (x : (n : ℕ) → Fin n → Seed V)
    (h : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V))) :
    ∃ γ : ℕ → Measure (SeedPair V), (∀ n, 0 < n → Marginals (x n) (γ n)) ∧
      CvP γ (fun _ z => ‖z.1 - z.2‖) 0 := by
  sorry

/-- Evaluating a good row on paired seeds preserves convergence in every finite mean. -/
theorem tame_pair_transfer {a k : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (ν : Measure (Fin a → Fin k → ℝ)) [IsProbabilityMeasure ν]
    (U Z : ∀ n, Ω n → Fin a → Fin k → ℝ) (hU : ∀ n, Measurable (U n))
    (hZ : ∀ n, 0 < n → MeasurePreserving (Z n) (μ n) ν)
    (hd : CvP μ (fun n w => ‖U n w - Z n w‖) 0)
    (hm : ∀ b : ℕ, ∃ C : ℝ, ∀ n, 0 < n →
      Integrable (fun w => (1 + ‖U n w‖ + ‖Z n w‖)^b) (μ n) ∧
      (∫ w, (1 + ‖U n w‖ + ‖Z n w‖)^b ∂μ n) ≤ C)
    (f : (Fin a → Fin k → ℝ) → ℝ) (hf : SlotsPB f) (hc : ∀ᵐ z ∂ν, ContinuousAt f z)
    (p : ℕ) (hp : 0 < p) :
    Tendsto (fun n => ∫ w, |f (U n w) - f (Z n w)|^p ∂μ n) atTop (𝓝 0) := by
  sorry

/-- Integrating inner slots contracts their paired Lᵖ error before the next instruction. -/
theorem population_coupling (x : (n : ℕ) → Fin n → Seed V) (γ : ℕ → Measure (SeedPair V))
    (hmarg : ∀ n, 0 < n → Marginals (x n) (γ n)) (hz : CvP γ (fun _ z => ‖z.1-z.2‖) 0)
    (hm : ∀ p : ℕ, ∃ C : ℝ, ∀ n, (∑ i, ‖x n i‖^p) / n ≤ C)
    (e : Row 0 V 0) (he : GoodAt (stdPi V) e) (p : ℕ) (hp : 0 < p) :
    Tendsto (fun n => ∫ z, |population (seedMeasure (x n)) e z.1 -
      population (stdPi V) e z.2|^p ∂γ n) atTop (𝓝 0) := by
  sorry

/-- A finite joint selection on empirical Gaussian seeds inherits a.e.-continuous quadrature. -/
theorem good_quadrature (x : (n : ℕ) → Fin n → Seed V)
    (hx : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V)))
    (es : Fin D → Row 0 V 0) (he : ∀ j, GoodAt (stdPi V) (es j))
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Tendsto (fun n => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i)) / n) atTop
      (𝓝 (∫ z, f (fun j => population (stdPi V) (es j) z) ∂stdPi V)) := by
  sorry

/-- Finite Gaussian quadrature on independent widths gives summable failures at each fixed tolerance. -/
theorem seed_transfer_complete (F : (n : ℕ) → (Fin n → Seed V) → ℝ) (a : ℝ)
    (hm : ∀ n, Measurable (F n))
    (h : ∀ x : (n : ℕ) → Fin n → Seed V,
      (∀ (g : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz g L p →
        Tendsto (fun n => (∑ i, g (x n i)) / n) atTop (𝓝 (∫ z, g z ∂stdPi V))) →
      Tendsto (fun n => F n (x n)) atTop (𝓝 a)) :
    Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n V) F a := by
  sorry

/-- Finite empirical evaluation needs only Borel instruction kernels and a Borel test. -/
theorem measurable_readout (es : Fin D → Row 0 V 0) (he : ∀ j, (es j).kernels (fun f => Measurable f))
    {f : (Fin D → ℝ) → ℝ} (hf : Measurable f) (n : ℕ) :
    Measurable (fun x : Fin n → Seed V => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i)) / n) := by
  sorry

theorem selected_good (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL) :
    ∀ j, GoodAt (stdPi V) (selected u o q j) := by
  sorry

def particleLimit (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (q : Selection 0 V 0 T D)
    (f : (Fin D → ℝ) → ℝ) : ℝ :=
  ∫ x, f (fun j => population (stdPi V) (selected u o q j) x) ∂stdPi V

/-- A.e.-continuous history updates at every finite horizon for the matrix-free μ-limit [TP4b:981-1000,1419-1425]. -/
theorem history_mu_limit (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL)
    {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw 0 V n)
    (hX : ∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 V n)) :
    ∀ᵐ ω ∂ν, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => empirical u o q f Fin.elim0 (X n ω)) atTop (𝓝 (particleLimit u o q f)) := by
  filter_upwards [seed_quadrature X hX] with ω hω
  intro f L p hf
  have h := good_quadrature (fun n => (X n ω).1) hω (selected u o q)
    (selected_good u o ho hε hc q hq) f L p hf
  have hx (n : ℕ) : (Prod.mk (X n ω).1 (fun e : Idx 0 n => Fin.elim0 e.1)) = X n ω := by
    refine Prod.ext rfl ?_
    funext e
    exact Fin.elim0 e.1
  simpa only [empirical_selected u o ho, particleLimit, hx] using h

/-- Complete and hence in-probability matrix-free μ-limit for a fixed PL readout [TP4b:981-1000,1419-1425]. -/
theorem history_mu_limit_complete (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL)
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n V)
      (fun _ x => empirical u o q f Fin.elim0 (x, fun e => Fin.elim0 e.1)) (particleLimit u o q f) := by
  have hg := selected_good u o ho hε hc q hq
  simp only [empirical_selected u o ho]
  apply seed_transfer_complete
  · exact measurable_readout _ (fun j => GoodAt.borel _ (hg j)) hf.continuous.measurable
  · intro x hx
    exact good_quadrature x hx _ hg f L p hf

/-- With positive second-moment weights the only possible discontinuity of ε-free Adam is zero history. -/
theorem adam_history_continuity (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (hn : ∀ t, t < T → ∀ v, ∀ᵐ x ∂stdPi V, ∃ j : Fin (t+1),
      population (stdPi V) (((assignments u o (t+1)).2 j).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  sorry

/-- The first gradient remains in every Adam history when 0 < β₂ < 1 [eqn:Adam]. -/
theorem adam_initial_nonzero (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (h₀ : ∀ v, ∀ᵐ x ∂stdPi V, population (stdPi V) ((reverseBatch u o 0 .init).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  sorry

/-- A kernel with only the anchor slot needs no averaging. -/
private theorem population_outer_zero (μ : Measure (Seed V)) [IsProbabilityMeasure μ]
    (f : (Fin 1 → Fin D → ℝ) → ℝ) (es : Fin D → Row 0 V 0) (x : Seed V) :
    population μ (.outer (r := 0) f es) x = f (fun _ j => population μ (es j) x) := by
  have h (y : Fin 0 → Seed V) (a : Fin 1) : Fin.cases x y a = x := by
    rw [Subsingleton.elim a (0 : Fin 1)] <;> rfl
  simp only [population, h, integral_const, probReal_univ, one_smul]

/-- Without inner slots, reverse mode multiplies the cotangent by the coordinate partial. -/
private theorem population_point_adjoint (μ : Measure (Seed V)) [IsProbabilityMeasure μ]
    (f : (Fin 1 → Fin D → ℝ) → ℝ) (es : Fin D → Row 0 V 0) (bar : Row 0 V 0)
    (j : Fin D) (x : Seed V) :
    population μ (outerAdjoint f es bar j) x =
      population μ bar x * slotPartial f 0 j (fun _ l => population μ (es l) x) := by
  simp only [outerAdjoint, population_outer_zero, Fin.sum_univ_one, Equiv.swap_self,
    Equiv.refl_apply, Fin.snoc_last, Fin.snoc_castSucc]

/-- Reading an anchor coordinate composes the slot and coordinate projections. -/
private theorem hasFDerivAt_point_coord (i : Fin D) (z : Fin 1 → Fin D → ℝ) :
    HasFDerivAt (𝕜 := ℝ) (fun w : Fin 1 → Fin D → ℝ => w 0 i)
      ((ContinuousLinearMap.proj i).comp (ContinuousLinearMap.proj (0 : Fin 1))) z :=
  (hasFDerivAt_apply (𝕜 := ℝ) i (z 0)).comp z (hasFDerivAt_apply (0 : Fin 1) z)

/-- The projection kernel passes the cotangent to the selected coordinate. -/
private theorem slotPartial_point_coord (i j : Fin D) (z : Fin 1 → Fin D → ℝ) :
    slotPartial (fun w => w 0 i) 0 j z = if i = j then 1 else 0 := by
  rw [slotPartial, (hasFDerivAt_point_coord i z).fderiv]
  simp

/-- Each factor of the readout product supplies the derivative in the other factor. -/
private theorem slotPartial_point_mul (j : Fin 2) (z : Fin 1 → Fin 2 → ℝ) :
    slotPartial (fun w => w 0 0 * w 0 1) 0 j z =
      z 0 0 * (if 1 = j then 1 else 0) + z 0 1 * (if 0 = j then 1 else 0) := by
  have h : fderiv ℝ (fun w : Fin 1 → Fin 2 → ℝ => w 0 0 * w 0 1) z = _ :=
    ((hasFDerivAt_point_coord 0 z).mul (hasFDerivAt_point_coord 1 z)).fderiv
  rw [slotPartial, h]
  simp [smul_eq_mul]

/-- Unit input and error give the opposite weight as each gradient [eqn:1LP_u_update, eqn:1LP_v_update]. -/
private theorem linear_adam_gradient (η : ℝ) (q : HistoryMap) (t : ℕ) (A : Fields 0 2 0)
    (v : Fin 2) (x : Seed 2) :
    let g := reverseBatch (sharedRoutine (B := 1) η (fun _ _ _ => 1) q)
      (fun _ => mlpOutput 0 id (![1] : Fin 1 → ℝ)) t A
    population (stdPi 2) (g.vector v) x = population (stdPi 2) (A.vector v.rev) x := by
  fin_cases v <;>
    simp [reverseBatch, sharedRoutine, mlpOutput, preactivation, Row.times, Row.point, Row.const,
      Fields.combine, Fields.subst, pull, population_outer_zero, population_point_adjoint,
      Fin.sum_univ_one, Fin.sum_univ_two, slotPartial_point_coord, slotPartial_point_mul,
      show (0 : Fin 2).rev = 1 from rfl, show (1 : Fin 2).rev = 0 from rfl,
      show Fin.last 1 = (1 : Fin 2) from rfl,
      show (0 : Fin 1).castSucc = (0 : Fin 2) from rfl]

/-- Both gradient histories change after the first positive-rate Adam step of the linear neuron. -/
theorem linear_adam_history (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (T : ℕ) :
    let u : Routine 0 2 0 1 := sharedRoutine c.η (fun _ _ _ => 1) (fun _ g => AdamMlp.adS c g)
    let o : Outputs 0 2 0 1 := fun _ => mlpOutput 0 id (![1] : Fin 1 → ℝ)
    let hist := (assignments u o 2).2
    HistoryContinuity u o T ∧ (0 < c.η → c.β₁ ≠ 1 → ∀ v : Fin 2, ∀ᵐ x ∂stdPi 2,
      population (stdPi 2) ((hist 1).vector v) x ≠ population (stdPi 2) ((hist 0).vector v) x) := by
  intro u o hist
  have hgrad (t : ℕ) (A : Fields 0 2 0) (v : Fin 2) (x : Seed 2) :
      population (stdPi 2) ((reverseBatch u o t A).vector v) x =
        population (stdPi 2) (A.vector v.rev) x :=
    linear_adam_gradient c.η (fun _ g => AdamMlp.adS c g) t A v x
  have hne (i : Fin 2) : ∀ᵐ x ∂stdPi 2, x i ≠ 0 := by
    rw [ae_iff]
    simpa only [stdPi, ne_eq, not_not] using
      TensorEngine.LearningRateTransfer.SPTanh.pi_coord_eq_zero (V := 1) one_ne_zero i
  let g₀ := reverseBatch u o 0 Fields.init
  have h₀ (v : Fin 2) : ∀ᵐ x ∂stdPi 2, population (stdPi 2) (g₀.vector v) x ≠ 0 := by
    filter_upwards [hne v.rev] with x hx
    change population (stdPi 2) ((reverseBatch u o 0 Fields.init).vector v) x ≠ 0
    rw [hgrad 0 Fields.init v x]
    exact hx
  refine ⟨adam_initial_nonzero c he h₂ h₂' u o (fun _ _ _ => rfl) h₀, ?_⟩
  intro hη hβ
  let A := (assignments u o 1).1
  have hsingle (j : Fin 1) : (assignments u o 1).2 j = g₀ := by
    change Fin.snoc (α := fun _ => Fields 0 2 0) Fin.elim0 g₀ j = g₀
    rw [Fin.snoc_zero]
  have hhist₀ : hist 0 = reverseBatch u o 0 Fields.init := by
    change Fin.snoc (α := fun _ => Fields 0 2 0) (assignments u o 1).2
      (reverseBatch u o 1 A) (0 : Fin 1).castSucc = g₀
    rw [Fin.snoc_castSucc, hsingle]
  have hhist₁ : hist 1 = reverseBatch u o 1 A := by
    change Fin.snoc (α := fun _ => Fields 0 2 0) (assignments u o 1).2
      (reverseBatch u o 1 A) (Fin.last 1) = reverseBatch u o 1 A
    rw [Fin.snoc_last]
  have hweight (v : Fin 2) (x : Seed 2) :
      population (stdPi 2) (A.vector v) x =
        x v + (-c.η) * Real.sign (population (stdPi 2) (g₀.vector v) x) := by
    change population (stdPi 2) (Row.plusScaled (.vector v) (-c.η)
      (Row.point (fun g : Fin 1 → ℝ => AdamMlp.adS c g)
        (fun j => ((assignments u o 1).2 j).vector v))) x = _
    simp only [Row.plusScaled, Row.point, population_outer_zero, Matrix.cons_val_zero,
      Matrix.cons_val_one, AdamMlp.adS_one_eps0 he hβ h₂'.ne, hsingle] <;> rfl
  have hmove (v : Fin 2) : ∀ᵐ x ∂stdPi 2, population (stdPi 2) (A.vector v) x ≠ x v := by
    filter_upwards [h₀ v] with x hx
    rw [hweight]
    intro h
    have hs : Real.sign (population (stdPi 2) (g₀.vector v) x) ≠ 0 :=
      fun hz => hx (Real.sign_eq_zero_iff.mp hz)
    exact mul_ne_zero (neg_ne_zero.mpr (ne_of_gt hη)) hs
      (add_left_cancel (h.trans (add_zero (x v)).symm))
  intro v
  filter_upwards [hmove v.rev] with x hx
  rw [hhist₁, hhist₀, hgrad 1 A v x, hgrad 0 Fields.init v x]
  exact hx

/- [TP4b:1422], “the pseudo-Lipschitz conditions can likely be relaxed to allow $\phi=\relu$ and $Q^l_t=\sgn$”.
   The conjecture concerns §2.8. This boundary for the analogous PL-readout extension uses smooth tanh,
   squared loss at zero target, iid Gaussian μP weights, unit learning rate and a single sign step. -/
/-- The executed one-step PL test has no deterministic limit under the iid network law [TP4b:1419-1425]. -/
theorem sign_degenerate_readout (a : ℝ) :
    ¬ CvP (fun n => GenX.netLawD 2 n) (fun _ x => AdamMlp.eps0Avg (AdamMlp.eps0Cfg 1 0 0 0) x) a :=
  AdamMlp.eps0_no_limit_netLaw (by norm_num) (by norm_num) (by norm_num) a

end TensorEngine.Programs.Mu
