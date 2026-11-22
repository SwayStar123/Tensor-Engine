import TensorEngine.Proofs.TP4bLimits.Mu.MLP
import TensorEngine.Proofs.TP4bLimits.Mu.Adam
import TensorEngine.Proofs.Programs.Adam.Eps0Limit
import TensorEngine.Proofs.Programs.NonSmooth.PB
import TensorEngine.Proofs.ProgramsAS.Coupling
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.MeasureTheory.Integral.Pi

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

/-- Integrating the inner Gaussian slots preserves polynomial growth in the anchor. -/
private theorem population_pb : (e : Row 0 V 0) → GoodAt (stdPi V) e →
    GenX.NonSmooth.PB (population (stdPi V) e)
  | .vector v, _ => GenX.NonSmooth.PB.coord v
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer (r := r) (k := k) f es, he => by
    classical
    choose hm C q hC hb using fun j => population_pb (es j) (he.1 j)
    obtain ⟨_, A, s, hA, hf⟩ := he.2.1
    let C₀ := ∑ j, C j
    let Q := ∑ j, q j
    have hC₀ : 0 ≤ C₀ := Finset.sum_nonneg fun j _ => hC j
    let K (w : Seed V × (Fin r → Seed V)) :=
      f (fun a j => population (stdPi V) (es j) (Fin.cases w.1 w.2 a))
    have hK : Measurable K := (GoodAt.borel (.outer f es) he).1.comp
      (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j => (hm j).comp (by
        refine Fin.cases ?_ (fun b => ?_) a
        · exact measurable_fst
        · exact (measurable_pi_apply b).comp measurable_snd))
    let P := A * (1 + C₀) ^ s
    let d := Q * s
    have hP : 0 ≤ P := by
      dsimp only [P]
      positivity
    have hKg (w : Seed V × (Fin r → Seed V)) : |K w| ≤ P * (1 + ‖w‖) ^ d := by
      let z (b : Fin ((r + 1) * k)) :=
        population (stdPi V) (es (finProdFinEquiv.symm b).2)
          (Fin.cases w.1 w.2 (finProdFinEquiv.symm b).1)
      have hslot (a : Fin (r + 1)) : ‖Fin.cases w.1 w.2 a‖ ≤ ‖w‖ := by
        rw [Prod.norm_def]
        refine Fin.cases ?_ (fun b => ?_) a
        · exact le_max_left _ _
        · exact (norm_le_pi_norm w.2 b).trans (le_max_right _ _)
      have hz : ‖z‖ ≤ C₀ * (1 + ‖w‖) ^ Q := by
        refine (pi_norm_le_iff_of_nonneg (mul_nonneg hC₀ (by positivity))).2 fun b => ?_
        let j := (finProdFinEquiv.symm b).2
        let a := (finProdFinEquiv.symm b).1
        have hjC : C j ≤ C₀ := Finset.single_le_sum (f := C) (fun l _ => hC l) (Finset.mem_univ j)
        have hjq : q j ≤ Q := Finset.single_le_sum (f := q) (fun l _ => Nat.zero_le (q l)) (Finset.mem_univ j)
        rw [Real.norm_eq_abs]
        calc |z b| ≤ C j * (1 + ‖Fin.cases w.1 w.2 a‖) ^ q j := hb j _
          _ ≤ C j * (1 + ‖w‖) ^ q j := mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (by positivity) (add_le_add_left (hslot a) 1) _) (hC j)
          _ ≤ C₀ * (1 + ‖w‖) ^ Q := mul_le_mul hjC
            (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg w)) hjq)
            (by positivity) hC₀
      have hw : 1 ≤ (1 + ‖w‖) ^ Q := one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg w))
      have hsum : 1 + ‖z‖ ≤ (1 + C₀) * (1 + ‖w‖) ^ Q := by
        calc 1 + ‖z‖ ≤ (1 + ‖w‖) ^ Q + C₀ * (1 + ‖w‖) ^ Q := add_le_add hw hz
          _ = (1 + C₀) * (1 + ‖w‖) ^ Q := by ring
      calc |K w| ≤ A * (1 + ‖z‖) ^ s := by
            simpa only [K, z, Equiv.symm_apply_apply] using hf z
        _ ≤ A * ((1 + C₀) * (1 + ‖w‖) ^ Q) ^ s :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsum s) hA
        _ = P * (1 + ‖w‖) ^ d := by simp only [P, d, mul_pow, pow_mul, mul_assoc]
    let ν := Measure.pi fun _ : Fin r => stdPi V
    let W (y : Fin r → Seed V) := ∏ a, (1 + ‖y a‖) ^ d
    have hW : Integrable W ν := Integrable.fintype_prod
      (f := fun (_ : Fin r) (y : Seed V) => (1 + ‖y‖) ^ d)
      (fun _ => integrable_one_add_norm_pow_stdPi V d)
    have hW₀ : 0 ≤ ∫ y, W y ∂ν := integral_nonneg fun y =>
      Finset.prod_nonneg fun _ _ => pow_nonneg (by positivity) d
    refine ⟨(hK.stronglyMeasurable.integral_prod_right' (ν := ν)).measurable,
      P * (∫ y, W y ∂ν), d, mul_nonneg hP hW₀, fun x => ?_⟩
    have hdom (y : Fin r → Seed V) : |K (x, y)| ≤ (P * (1 + ‖x‖) ^ d) * W y := by
      have hsplit := (Outer.one_add_norm_prod_le x y).trans
        (mul_le_mul_of_nonneg_left (Outer.one_add_norm_pi_le y) (by positivity))
      calc |K (x, y)| ≤ P * (1 + ‖(x, y)‖) ^ d := hKg _
        _ ≤ P * ((1 + ‖x‖) * ∏ a, (1 + ‖y a‖)) ^ d :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsplit d) hP
        _ = (P * (1 + ‖x‖) ^ d) * W y := by
          simp only [W, Finset.prod_pow, mul_pow, mul_assoc]
    have hi := hW.const_mul (P * (1 + ‖x‖) ^ d)
    change |∫ y, K (x, y) ∂ν| ≤ (P * (∫ y, W y ∂ν)) * (1 + ‖x‖) ^ d
    calc |∫ y, K (x, y) ∂ν| ≤ ∫ y, |K (x, y)| ∂ν := abs_integral_le_integral_abs
      _ ≤ ∫ y, (P * (1 + ‖x‖) ^ d) * W y ∂ν :=
        integral_mono_of_nonneg (Eventually.of_forall fun _ => abs_nonneg _) hi
          (Eventually.of_forall hdom)
      _ = (P * (∫ y, W y ∂ν)) * (1 + ‖x‖) ^ d := by
        rw [integral_const_mul]
        ring

/-- Integration over the empirical seed law is a finite average. -/
private theorem integrate_seedMeasure {n : ℕ} (hn : 0 < n) (x : Fin n → Seed V) (g : Seed V → ℝ) :
    Integrable g (seedMeasure x) ∧ (∫ z, g z ∂seedMeasure x) = (∑ i, g (x i)) / n := by
  have hi : ∀ i ∈ (Finset.univ : Finset (Fin n)), Integrable g (Measure.dirac (x i)) :=
    fun i _ => integrable_dirac (by simp)
  have hn' : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  refine ⟨(integrable_finsetSum_measure.2 hi).smul_measure (ENNReal.inv_ne_top.2 hn'), ?_⟩
  rw [seedMeasure, integral_smul_measure, integral_finsetSum_measure hi]
  simp only [integral_dirac, ENNReal.toReal_inv, ENNReal.toReal_natCast, smul_eq_mul, div_eq_mul_inv, mul_comm]

/-- A finite joint selection on empirical Gaussian seeds inherits a.e.-continuous quadrature. -/
theorem good_quadrature (x : (n : ℕ) → Fin n → Seed V)
    (hx : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V)))
    (es : Fin D → Row 0 V 0) (he : ∀ j, GoodAt (stdPi V) (es j))
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Tendsto (fun n => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i)) / n) atTop
      (𝓝 (∫ z, f (fun j => population (stdPi V) (es j) z) ∂stdPi V)) := by
  obtain ⟨γ, hγ, hz⟩ := seed_coupling x hx
  have hm (b : ℕ) : ∃ C : ℝ, ∀ n, (∑ i, ‖x n i‖ ^ b) / n ≤ C := by
    let M (n : ℕ) := (∑ i, (1 + ‖x n i‖) ^ (b + 1)) / (n : ℝ)
    have hM : Tendsto M atTop (𝓝 (∫ z : Seed V, (1 + ‖z‖) ^ (b + 1) ∂stdPi V)) :=
      hx _ _ _ (Limits.pseudoLipschitz_one_add_norm_pow b)
    obtain ⟨C, hC⟩ := isBounded_iff_forall_norm_le.1 (Metric.isBounded_range_of_tendsto M hM)
    refine ⟨C, fun n => ?_⟩
    calc (∑ i, ‖x n i‖ ^ b) / (n : ℝ) ≤ M n := by
          apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
          refine Finset.sum_le_sum fun i _ => ?_
          exact (pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) b).trans
            (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg _)) (Nat.le_succ b))
      _ ≤ C := (le_abs_self _).trans (hC _ ⟨n, rfl⟩)
  let e := Row.point f es
  have he' : GoodAt (stdPi V) e := by
    refine ⟨he, ?_, Eventually.of_forall fun _ => ?_⟩
    · exact GenX.NonSmooth.PB.comp_pl hf (fun j => GenX.NonSmooth.PB.coord (finProdFinEquiv (0, j)))
    · exact (hf.continuous.comp (continuous_apply (0 : Fin 1))).continuousAt
  let U (n : ℕ) := population (seedMeasure (x n)) e
  let Z := population (stdPi V) e
  have hZ : Integrable Z (stdPi V) := by
    obtain ⟨hZm, C, q, _, hbound⟩ := population_pb e he'
    exact integrable_stdPi_of_growth hZm.aestronglyMeasurable hbound
  have hpop (z : Seed V) : Z z = f (fun j => population (stdPi V) (es j) z) := by
    simp [Z, e, Row.point, population, integral_const]
  have hdiff := population_coupling x γ hγ hz hm e he' 1 Nat.one_pos
  let A (n : ℕ) := (∑ i, f (fun j => (es j).eval
    (initial Fin.elim0 (x n, fun b => Fin.elim0 b.1)) i)) / (n : ℝ)
  have hmean (n : ℕ) (hn : 0 < n) : (∫ z, U n z ∂seedMeasure (x n)) = A n := by
    rw [(integrate_seedMeasure hn (x n) (U n)).2]
    unfold A
    apply congrArg (fun s : ℝ => s / (n : ℝ))
    refine Finset.sum_congr rfl fun i _ => ?_
    let draw : PrimitiveDraw 0 V n := (x n, fun b => Fin.elim0 b.1)
    change population (seedMeasure draw.1) e (draw.1 i) = _
    rw [← empirical_population draw e (GoodAt.borel e he') i]
    simp [e, Row.point, Row.eval, Fintype.sum_unique]
  have hbound (n : ℕ) (hn : 0 < n) :
      |A n - (∫ z, Z z ∂stdPi V)| ≤ ∫ z, |U n z.1 - Z z.2| ^ (1 : ℕ) ∂γ n := by
    have hU := (integrate_seedMeasure hn (x n) (U n)).1
    have hi := hU.comp_measurePreserving (hγ n hn).1
    have hj := hZ.comp_measurePreserving (hγ n hn).2
    have hleft : (∫ z, U n z.1 ∂γ n) = ∫ z, U n z ∂seedMeasure (x n) :=
      (hγ n hn).1.hasLaw.integral_comp hU.aestronglyMeasurable
    have hright : (∫ z, Z z.2 ∂γ n) = ∫ z, Z z ∂stdPi V :=
      (hγ n hn).2.hasLaw.integral_comp hZ.aestronglyMeasurable
    rw [← hmean n hn, ← hleft, ← hright, ← integral_sub hi hj, pow_one]
    exact abs_integral_le_integral_abs
  change Tendsto A atTop (𝓝 (∫ z, f (fun j => population (stdPi V) (es j) z) ∂stdPi V))
  simp_rw [← hpop]
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 hdiff ε hε
  refine ⟨max N 1, fun n hn => ?_⟩
  rw [Real.dist_eq]
  refine (hbound n (lt_of_lt_of_le Nat.zero_lt_one ((le_max_right N 1).trans hn))).trans_lt ?_
  have hsmall := hN n ((le_max_left N 1).trans hn)
  rw [Real.dist_eq, sub_zero] at hsmall
  exact (le_abs_self _).trans_lt hsmall

/-- Finite Gaussian quadrature on independent widths gives summable failures at each fixed tolerance. -/
theorem seed_transfer_complete (F : (n : ℕ) → (Fin n → Seed V) → ℝ) (a : ℝ)
    (hm : ∀ n, Measurable (F n))
    (h : ∀ x : (n : ℕ) → Fin n → Seed V,
      (∀ (g : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz g L p →
        Tendsto (fun n => (∑ i, g (x n i)) / n) atTop (𝓝 (∫ z, g z ∂stdPi V))) →
      Tendsto (fun n => F n (x n)) atTop (𝓝 a)) :
    Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n V) F a := by
  let μ := fun n => primitiveLaw 0 V n
  have hX (n : ℕ) : MeasurePreserving (fun ω : ∀ m, PrimitiveDraw 0 V m => ω n)
      (Measure.infinitePi μ) (μ n) := measurePreserving_eval_infinitePi μ n
  have hpath : ∀ᵐ ω ∂(Measure.infinitePi μ),
      Tendsto (fun n => F n (ω n).1) atTop (𝓝 a) := by
    filter_upwards [seed_quadrature _ hX] with ω hω
    exact h (fun n => (ω n).1) hω
  have hcomplete := (ProgramsAS.ae_tendsto_product_iff (μ := μ)
    (X := fun n x => F n x.1) (fun n => (hm n).comp measurable_fst)).1 hpath
  intro ε hε
  have hprob (n : ℕ) : μ n {x | ε ≤ |F n x.1 - a|} =
      Limits.weightLaw n V {x | ε ≤ |F n x - a|} := by
    have hfst : MeasurePreserving Prod.fst (μ n) (Limits.weightLaw n V) := measurePreserving_fst
    exact hfst.measure_preimage
      (measurableSet_le measurable_const ((hm n).sub_const a).abs).nullMeasurableSet
  simpa only [Rate.SummableRate, ← hprob] using hcomplete ε hε

/-- Each finite row is Borel in the seed array. -/
private theorem measurable_seed_row (n : ℕ) : (e : Row 0 V 0) →
    e.kernels (fun f => Measurable f) → (i : Fin n) →
    Measurable (fun x : Fin n → Seed V => e.eval
      (initial Fin.elim0 (x, fun b => Fin.elim0 b.1)) i)
  | .vector v, _, i => (measurable_pi_apply v).comp (measurable_pi_apply i)
  | .scalar s, _, _ => Fin.elim0 s
  | .mul m _ _, _, _ => Fin.elim0 m
  | .outer (r := r) f es, he, i => by
    simp only [Row.eval]
    refine (Finset.measurable_sum _ fun b _ => he.1.comp ?_).div_const ((n : ℝ) ^ r)
    exact measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j =>
      measurable_seed_row n (es j) (he.2 j) (Fin.cases i b a)

/-- Finite empirical evaluation needs only Borel instruction kernels and a Borel test. -/
theorem measurable_readout (es : Fin D → Row 0 V 0) (he : ∀ j, (es j).kernels (fun f => Measurable f))
    {f : (Fin D → ℝ) → ℝ} (hf : Measurable f) (n : ℕ) :
    Measurable (fun x : Fin n → Seed V => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i)) / n) := by
  refine (Finset.measurable_sum _ fun i _ => hf.comp ?_).div_const (n : ℝ)
  exact measurable_pi_iff.2 fun j => measurable_seed_row n (es j) (he j) i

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

/-- Both gradient histories change after the first positive-rate Adam step of the linear neuron. -/
theorem linear_adam_history (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (T : ℕ) :
    let u : Routine 0 2 0 1 := sharedRoutine c.η (fun _ _ _ => 1) (fun _ g => AdamMlp.adS c g)
    let o : Outputs 0 2 0 1 := fun _ => mlpOutput 0 id (![1] : Fin 1 → ℝ)
    let hist := (assignments u o 2).2
    HistoryContinuity u o T ∧ (0 < c.η → c.β₁ ≠ 1 → ∀ v : Fin 2, ∀ᵐ x ∂stdPi 2,
      population (stdPi 2) ((hist 1).vector v) x ≠ population (stdPi 2) ((hist 0).vector v) x) := by
  sorry

/- [TP4b:1422], “the pseudo-Lipschitz conditions can likely be relaxed to allow $\phi=\relu$ and $Q^l_t=\sgn$”.
   The conjecture concerns §2.8. This boundary for the analogous PL-readout extension uses smooth tanh,
   squared loss at zero target, iid Gaussian μP weights, unit learning rate and a single sign step. -/
/-- The executed one-step PL test has no deterministic limit under the iid network law [TP4b:1419-1425]. -/
theorem sign_degenerate_readout (a : ℝ) :
    ¬ CvP (fun n => GenX.netLawD 2 n) (fun _ x => AdamMlp.eps0Avg (AdamMlp.eps0Cfg 1 0 0 0) x) a :=
  AdamMlp.eps0_no_limit_netLaw (by norm_num) (by norm_num) (by norm_num) a

end TensorEngine.Programs.Mu
