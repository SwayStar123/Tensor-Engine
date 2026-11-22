import TensorEngine.Proofs.TP4bLimits.Mu.MLP
import TensorEngine.Proofs.TP4bLimits.Mu.Adam
import TensorEngine.Proofs.Programs.Adam.AdamMap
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

open GenX.NonSmooth

/-- Flattening the slots preserves the kernel's polynomial bound. -/
private theorem slotsPB_of_pl {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    (hf : KernelPL f) : SlotsPB f := by
  obtain ⟨L, p, h⟩ := hf
  let expand (z : Fin ((r+1)*k) → ℝ) (a : Fin (r+1)) (j : Fin k) :=
    z (finProdFinEquiv (a, j))
  have hcont : Continuous expand :=
    continuous_pi fun a => continuous_pi fun j => continuous_apply (finProdFinEquiv (a, j))
  refine ⟨h.continuous.measurable.comp hcont.measurable, |f 0| + |L|, p+1,
    add_nonneg (abs_nonneg _) (abs_nonneg _), fun z => ?_⟩
  have hnorm : ‖expand z‖ ≤ ‖z‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun a =>
      (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j => norm_le_pi_norm z (finProdFinEquiv (a, j))
  exact (h.growth (expand z)).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (add_le_add_left hnorm 1) (p+1))
    (add_nonneg (abs_nonneg _) (abs_nonneg _)))

/-- An everywhere continuous outer kernel needs no check on the law of its slots. -/
private theorem goodAt_outer {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    {es : Fin k → Row 0 V 0} (hf : SlotsPB f) (hc : Continuous f)
    (hes : ∀ j, GoodAt (stdPi V) (es j)) : GoodAt (stdPi V) (.outer f es) :=
  ⟨hes, hf, Filter.Eventually.of_forall fun _ => hc.continuousAt⟩

/-- An order-zero kernel reads the history at the anchor alone. -/
private theorem goodAt_point {k : ℕ} {f : (Fin k → ℝ) → ℝ} {es : Fin k → Row 0 V 0}
    (hf : PB f) (hc : ∀ᵐ x ∂stdPi V, ContinuousAt f (fun j => population (stdPi V) (es j) x))
    (hes : ∀ j, GoodAt (stdPi V) (es j)) : GoodAt (stdPi V) (Row.point f es) := by
  have hp : SlotsPB (fun z : Fin 1 → Fin k → ℝ => f (z 0)) :=
    hf.comp_lip (r := fun (z : Fin (1*k) → ℝ) j => z (finProdFinEquiv ((0 : Fin 1), j)))
      (measurable_pi_iff.2 fun j => measurable_pi_apply (finProdFinEquiv (0, j)))
      (fun z => (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j =>
        norm_le_pi_norm z (finProdFinEquiv (0, j)))
  refine ⟨hes, hp, ?_⟩
  have hmap := measurePreserving_eval (fun _ : Fin 1 => stdPi V) (0 : Fin 1)
  have hc' : ∀ᵐ y ∂((Measure.pi fun _ : Fin 1 => stdPi V).map (Function.eval (0 : Fin 1))),
      ContinuousAt f (fun j => population (stdPi V) (es j) y) := by
    simpa only [hmap.map_eq] using hc
  filter_upwards [ae_of_ae_map hmap.aemeasurable hc'] with x hx
  exact hx.comp' (continuous_apply (0 : Fin 1)).continuousAt

/-- Continuous point operations specialize the anchor-only rule. -/
private theorem goodAt_point_cont {k : ℕ} {f : (Fin k → ℝ) → ℝ} {es : Fin k → Row 0 V 0}
    (hf : PB f) (hc : Continuous f) (hes : ∀ j, GoodAt (stdPi V) (es j)) :
    GoodAt (stdPi V) (Row.point f es) :=
  goodAt_point hf (Filter.Eventually.of_forall fun _ => hc.continuousAt) hes

/-- Finite sums retain regularity when combining contributions to a shared parameter. -/
private theorem goodAt_sum {k : ℕ} {es : Fin k → Row 0 V 0}
    (hes : ∀ j, GoodAt (stdPi V) (es j)) : GoodAt (stdPi V) (Row.sum es) :=
  goodAt_point_cont (f := fun z : Fin k → ℝ => ∑ j, z j)
    (PB.finset_sum Finset.univ fun j _ => PB.coord j)
    (continuous_finsetSum _ fun j _ => continuous_apply j) hes

/-- Substitution only changes the children of a source kernel. -/
private theorem subst_good (A : Fields 0 V 0) (hA : ∀ v, GoodAt (stdPi V) (A.vector v)) :
    (e : Row 0 V 0) → e.kernels KernelPL → GoodAt (stdPi V) (A.subst e)
  | .vector v, _ => hA v
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer f es, h => by
    obtain ⟨L, p, hf⟩ := h.1
    exact goodAt_outer (slotsPB_of_pl ⟨L, p, hf⟩) hf.continuous
      (fun j => subst_good A hA (es j) (h.2 j))

/-- Slot permutations preserve growth of the partials multiplied by the incoming cotangent. -/
private theorem outerAdjoint_good {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    {es : Fin k → Row 0 V 0} {bar : Row 0 V 0} (hf : SmoothKernel f)
    (hes : ∀ j, GoodAt (stdPi V) (es j)) (hbar : GoodAt (stdPi V) bar) (j : Fin k) :
    GoodAt (stdPi V) (outerAdjoint f es bar j) := by
  let perm (a : Fin (r+1)) := Equiv.swap (0 : Fin (r+1)) a
  let gather (a : Fin (r+1)) (z : Fin (r+1) → Fin (k+1) → ℝ) (b : Fin (r+1)) (l : Fin k) :=
    z (perm a b) l.castSucc
  change GoodAt (stdPi V) (Row.outer
    (fun z => ∑ a, z (perm a 0) (Fin.last k) * slotPartial f a j (gather a z))
    (Fin.snoc (α := fun _ => Row 0 V 0) es bar))
  apply goodAt_outer
  · unfold SlotsPB
    apply PB.finset_sum Finset.univ
    intro a _
    refine (PB.coord (finProdFinEquiv (perm a 0, Fin.last k))).mul ?_
    let pick (i : Fin ((r+1)*k)) : Fin ((r+1)*(k+1)) :=
      finProdFinEquiv (perm a (finProdFinEquiv.symm i).1, (finProdFinEquiv.symm i).2.castSucc)
    have hp := PB.comp_lip (f := fun z : Fin ((r+1)*k) → ℝ =>
      slotPartial f a j (fun b l => z (finProdFinEquiv (b, l))))
      (slotsPB_of_pl (hf.2 a j)) (r := fun z i => z (pick i))
      (measurable_pi_iff.2 fun i => measurable_pi_apply (pick i))
      (fun z => (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun i => norm_le_pi_norm z (pick i))
    simpa only [pick, gather, Equiv.symm_apply_apply] using hp
  · apply continuous_finsetSum
    intro a _
    obtain ⟨L, p, h⟩ := hf.2 a j
    have hg : Continuous (gather a) := continuous_pi fun b => continuous_pi fun l =>
      (continuous_apply l.castSucc).comp (continuous_apply (perm a b))
    exact ((continuous_apply (Fin.last k)).comp (continuous_apply (perm a 0))).mul
      (h.continuous.comp hg)
  · intro l
    refine Fin.lastCases ?_ (fun i => ?_) l
    · simpa only [Fin.snoc_last] using hbar
    · simpa only [Fin.snoc_castSucc] using hes i

/-- Smooth source rows have PL kernels before any assignment is substituted. -/
private theorem smooth_row_kernels_pl : (e : Row 0 V 0) → e.kernels SmoothKernel → e.kernels KernelPL
  | .vector _, _ => trivial
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer _ es, h => ⟨smooth_kernel_pl h.1, fun i => smooth_row_kernels_pl (es i) (h.2 i)⟩

/-- The vector VJP uses smooth source partials with the supplied cotangent. -/
private theorem pull_good (A : Fields 0 V 0) (hA : ∀ v, GoodAt (stdPi V) (A.vector v)) :
    (e bar : Row 0 V 0) → e.kernels SmoothKernel → GoodAt (stdPi V) bar →
      ∀ v, GoodAt (stdPi V) ((pull A e bar).vector v)
  | .vector j, bar, _, hb, v => by
    change GoodAt (stdPi V) (if v = j then bar else Row.const 0)
    split
    · exact hb
    · exact goodAt_point_cont (PB.const (m := 0) 0) continuous_const Fin.elim0
  | .scalar s, _, _, _, _ => Fin.elim0 s
  | .mul m _ _, _, _, _, _ => Fin.elim0 m
  | .outer f es, bar, h, hb, v =>
    goodAt_sum fun j => pull_good A hA (es j) _ (h.2 j)
      (outerAdjoint_good h.1 (fun i => subst_good A hA (es i) (smooth_row_kernels_pl (es i) (h.2 i))) hb j) v

/-- Average is the outer kernel that projects the first inner slot. -/
private theorem avg_good {e : Row 0 V 0} (he : GoodAt (stdPi V) e) : GoodAt (stdPi V) e.avg := by
  unfold Row.avg
  exact goodAt_outer (PB.coord (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1))))
    ((continuous_apply (0 : Fin 1)).comp (continuous_apply (1 : Fin 2))) (fun _ => he)

/-- Summing over examples preserves regularity of the chronological gradient inputs. -/
private theorem reverseBatch_good (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (t : ℕ) (A : Fields 0 V 0) (hA : ∀ v, GoodAt (stdPi V) (A.vector v)) (v : Fin V) :
    GoodAt (stdPi V) ((reverseBatch u o t A).vector v) := by
  change GoodAt (stdPi V) (Row.sum (fun b : Fin B =>
    (pull A (o b) (Row.point (fun z => u.error t z b) (fun i => (A.subst (o i)).avg))).vector v))
  refine goodAt_sum fun b => ?_
  obtain ⟨L, p, h⟩ := hε t b
  apply pull_good A hA (o b) _ (ho b) _ v
  exact goodAt_point_cont (PB.of_pl h) h.continuous fun i =>
    avg_good (subst_good A hA (o i) (smooth_row_kernels_pl (o i) (ho i)))

/-- The unrolling appends one gradient and updates with the extended history. -/
private theorem assignments_succ_eq (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (t : ℕ) :
    assignments u o (t+1) =
      let A := (assignments u o t).1
      let gs := Fin.snoc (α := fun _ => Fields 0 V 0) (assignments u o t).2 (reverseBatch u o t A)
      (update u t A gs, gs) := by
  cases h : assignments u o t with
  | mk A past => simp only [assignments, h]

theorem selected_good (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL) :
    ∀ j, GoodAt (stdPi V) (selected u o q j) := by
  have hassign : ∀ t, t ≤ T →
      (∀ v, GoodAt (stdPi V) ((assignments u o t).1.vector v)) ∧
      ∀ j v, GoodAt (stdPi V) (((assignments u o t).2 j).vector v) := by
    intro t
    induction t with
    | zero => exact fun _ => ⟨fun _ => trivial, fun j => Fin.elim0 j⟩
    | succ t ih =>
      intro ht
      have hpast := ih (by omega)
      let A := (assignments u o t).1
      let gs := Fin.snoc (α := fun _ => Fields 0 V 0) (assignments u o t).2 (reverseBatch u o t A)
      have hgs (j : Fin (t+1)) (v : Fin V) : GoodAt (stdPi V) ((gs j).vector v) := by
        refine Fin.lastCases ?_ (fun i => ?_) j
        · simpa only [gs, Fin.snoc_last] using reverseBatch_good u o ho hε t A hpast.1 v
        · simpa only [gs, Fin.snoc_castSucc] using hpast.2 i v
      rw [assignments_succ_eq u o t]
      change (∀ v, GoodAt (stdPi V) ((update u t A gs).vector v)) ∧
        ∀ j v, GoodAt (stdPi V) ((gs j).vector v)
      refine ⟨fun v => ?_, hgs⟩
      obtain ⟨hPB, hcont⟩ := hc t (by omega) v
      have hQ : GoodAt (stdPi V) (Row.point (u.vectorQ v t) (fun j => (gs j).vector v)) :=
        goodAt_point hPB (by simpa only [assignments_succ_eq u o t] using hcont) (fun j => hgs j v)
      change GoodAt (stdPi V) (Row.point (fun z : Fin 2 → ℝ => z 0 + (-u.eta) * z 1)
        ![A.vector v, Row.point (u.vectorQ v t) (fun j => (gs j).vector v)])
      apply goodAt_point_cont
      · exact (PB.coord (0 : Fin 2)).add ((PB.const (-u.eta)).mul (PB.coord (1 : Fin 2)))
      · exact (continuous_apply (0 : Fin 2)).add (continuous_const.mul (continuous_apply (1 : Fin 2)))
      · intro j
        fin_cases j
        · exact hpast.1 v
        · exact hQ
  intro j
  exact subst_good _ (hassign (q j).1.val (Nat.le_of_lt_succ (q j).1.isLt)).1 (q j).2 (hq j)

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

/-- At zero damping the weighted numerator bound survives totalized division. -/
private theorem adam_eps_zero_regular (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (k : ℕ) :
    PB (AdamMlp.adS c : (Fin k → ℝ) → ℝ) ∧
    ∀ g : Fin k → ℝ, (∃ j, g j ≠ 0) → ContinuousAt (AdamMlp.adS c) g := by
  let correction : ℝ := 1 / (1 - c.β₁ ^ k)
  let numerator (g : Fin k → ℝ) := ∑ j, AdamMlp.wa c k j * g j
  let denominator (g : Fin k → ℝ) := Real.sqrt (∑ j, AdamMlp.wd c k j * g j ^ 2)
  let bound : ℝ := ∑ j, |AdamMlp.wa c k j| / Real.sqrt (AdamMlp.wd c k j)
  have hd (j : Fin k) : 0 < AdamMlp.wd c k j := AdamMlp.wd_pos h₂ h₂' j
  have hb : 0 ≤ bound := Finset.sum_nonneg fun j _ => div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)
  have hm : Continuous numerator := continuous_finsetSum _ fun j _ =>
    continuous_const.mul (continuous_apply j)
  have hn : Continuous denominator := Real.continuous_sqrt.comp
    (continuous_finsetSum _ fun j _ => continuous_const.mul ((continuous_apply j).pow 2))
  have hrepr : (AdamMlp.adS c : (Fin k → ℝ) → ℝ) = fun g => correction * (numerator g / denominator g) := by
    funext g
    rw [AdamMlp.adS_eq_ratio, he]
    simp only [AdamMlp.ratio, add_zero, correction, numerator, denominator]
  rw [hrepr]
  refine ⟨⟨measurable_const.mul (hm.measurable.div hn.measurable), |correction| * bound, 0,
    mul_nonneg (abs_nonneg _) hb, ?_⟩, ?_⟩
  · intro g
    rw [pow_zero, mul_one, abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
    by_cases hz : denominator g = 0
    · rw [hz, div_zero, abs_zero]
      exact hb
    have hpos : 0 < denominator g := lt_of_le_of_ne (Real.sqrt_nonneg _) hz.symm
    rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
    exact AdamMlp.ratio_num_le (a := AdamMlp.wa c k) hd g
  · rintro g ⟨j, hj⟩
    have hpos : 0 < denominator g := Real.sqrt_pos.2 <| calc
      0 < AdamMlp.wd c k j * g j ^ 2 := mul_pos (hd j) (sq_pos_of_ne_zero hj)
      _ ≤ ∑ i, AdamMlp.wd c k i * g i ^ 2 :=
        Finset.single_le_sum (f := fun i => AdamMlp.wd c k i * g i ^ 2)
          (fun i _ => mul_nonneg (hd i).le (sq_nonneg _)) (Finset.mem_univ j)
    exact continuousAt_const.mul (hm.continuousAt.div hn.continuousAt hpos.ne')

/-- With positive second-moment weights the only possible discontinuity of ε-free Adam is zero history. -/
theorem adam_history_continuity (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (hn : ∀ t, t < T → ∀ v, ∀ᵐ x ∂stdPi V, ∃ j : Fin (t+1),
      population (stdPi V) (((assignments u o (t+1)).2 j).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  intro t ht v
  have hEq : u.vectorQ v t = (AdamMlp.adS c : (Fin (t+1) → ℝ) → ℝ) := funext (hQ v t)
  rw [hEq]
  obtain ⟨hPB, hcont⟩ := adam_eps_zero_regular c he h₂ h₂' (t+1)
  refine ⟨hPB, ?_⟩
  filter_upwards [hn t ht v] with x hx
  exact hcont _ hx

/-- The first gradient remains in every Adam history when 0 < β₂ < 1 [eqn:Adam]. -/
theorem adam_initial_nonzero (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (h₀ : ∀ v, ∀ᵐ x ∂stdPi V, population (stdPi V) ((reverseBatch u o 0 .init).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  have hfirst (t : ℕ) : (assignments u o (t+1)).2 0 = reverseBatch u o 0 .init := by
    induction t with
    | zero => simp only [assignments_succ_eq u o 0, assignments, Fin.snoc_zero]
    | succ t ih => simpa only [assignments_succ_eq u o (t+1), Fin.snoc_apply_zero] using ih
  apply adam_history_continuity c he h₂ h₂' u o hQ
  intro t _ v
  filter_upwards [h₀ v] with x hx
  exact ⟨0, by simpa only [hfirst t] using hx⟩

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
