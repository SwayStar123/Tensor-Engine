import TensorEngine.Proofs.TP4bLimits.Mu.EpsilonZero

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS ProbabilityTheory
open Limits (PseudoLipschitz)

variable {V d B D T : ℕ}

/-- Both limit laws observe the same finite readout on the product of the one-width Gaussian laws. -/
theorem matrixFree_limit_eq_particleLimit (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL)
    (C : Encoding (selected u o q)) {f : (Fin D → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) : C.limit f Fin.elim0 = particleLimit u o q f := by
  let μ := fun n => primitiveLaw 0 V n
  have hX (n : ℕ) : MeasurePreserving (fun ω : ∀ m, PrimitiveDraw 0 V m => ω n)
      (Measure.infinitePi μ) (μ n) := measurePreserving_eval_infinitePi μ n
  have hk := random_scalar_mu_limit u o ho q C _ hX (fun _ _ => Fin.elim0)
    (fun _ => Fin.elim0) (ae_of_all _ fun _ => tendsto_const_nhds)
  have hp := history_mu_limit u o ho hε hc q hq _ hX
  obtain ⟨ω, hket, hparticle⟩ := (hk.and hp).exists
  exact tendsto_nhds_unique (hket f L p hf) (hparticle f L p hf)

/-- The first d coordinates are input columns and the last is the readout under the joint Gaussian seed. -/
abbrev ShallowKets (d : ℕ) := Fin (d+1) → Seed (d+1) → ℝ

def shallowPre (w : ShallowKets d) (ξ : Fin d → ℝ) (x : Seed (d+1)) : ℝ :=
  ∑ i, w i.castSucc x * ξ i

/-- The integrand of the prediction ⟨v_t|x_t⟩ [TP4b:955-961]. -/
def shallowContribution (φ : ℝ → ℝ) (w : ShallowKets d) (ξ : Fin d → ℝ) (x : Seed (d+1)) : ℝ :=
  w (Fin.last d) x * φ (shallowPre w ξ x)

/-- The two batch contractions under the bars in eqn:1LP_u_update and eqn:1LP_v_update [TP4b:963-968]. -/
def shallowGradient (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (χ : Fin B → ℝ)
    (w : ShallowKets d) (v : Fin (d+1)) (x : Seed (d+1)) : ℝ :=
  ∑ b, χ b * Fin.lastCases (motive := fun _ => ℝ) (φ (shallowPre w (ξ b) x))
    (fun i => w (Fin.last d) x * deriv φ (shallowPre w (ξ b) x) * ξ b i) v

/-- TP4b Thms 2.5.2–2.5.3 with independent standard Gaussian columns and chronological Q [TP4b:949-975,981-1000]. -/
def shallowRecursion (u : Routine 0 (d+1) 0 B) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) :
    (t : ℕ) → ShallowKets d × (Fin t → ShallowKets d)
  | 0 => (fun v x => x v, Fin.elim0)
  | t+1 =>
    let w := (shallowRecursion u φ ξ t).1
    let χ := u.error t (fun b => ∫ x, shallowContribution φ w (ξ b) x ∂stdPi (d+1))
    let gs := Fin.snoc (α := fun _ => ShallowKets d) (shallowRecursion u φ ξ t).2
      (shallowGradient φ ξ χ w)
    (fun v x => w v x - u.eta * u.vectorQ v t (fun s => gs s v x), gs)

/-- A stationary memoryless Q takes just the current two batch contractions [TP4b:963-968]. -/
theorem shallow_stationary_step (η : ℝ) (error : ℕ → (Fin B → ℝ) → Fin B → ℝ) (Q φ : ℝ → ℝ)
    (ξ : Fin B → Fin d → ℝ) (t : ℕ) :
    let u : Routine 0 (d+1) 0 B := sharedRoutine η error (stationary Q)
    let w := (shallowRecursion u φ ξ t).1
    let χ := error t (fun b => ∫ x, shallowContribution φ w (ξ b) x ∂stdPi (d+1))
    ∀ v x, (shallowRecursion u φ ξ (t+1)).1 v x = w v x - η * Q (shallowGradient φ ξ χ w v x) := by
  intro u w χ v x
  simp only [shallowRecursion, w, χ, u, sharedRoutine, stationary, Fin.snoc_last]

private def fieldKets (A : Fields 0 (d+1) 0) : ShallowKets d :=
  fun v => population (stdPi (d+1)) (A.vector v)

private theorem population_shallow_output (A : Fields 0 (d+1) 0) (φ : ℝ → ℝ)
    (ξ : Fin d → ℝ) (x : Seed (d+1)) :
    population (stdPi (d+1)) (A.subst (mlpOutput 0 φ ξ)) x =
      shallowContribution φ (fieldKets A) ξ x := by
  simp [mlpOutput, preactivation, Row.times, Row.point, Fields.subst, population_outer_zero,
    shallowContribution, shallowPre, fieldKets]

private theorem population_avg (e : Row 0 V 0) (x : Seed V) :
    population (stdPi V) e.avg x = ∫ y, population (stdPi V) e y ∂stdPi V := by
  change (∫ y : Fin 1 → Seed V, population (stdPi V) e (y 0)
    ∂Measure.pi (fun _ : Fin 1 => stdPi V)) = _
  exact (measurePreserving_funUnique (stdPi V) (Fin 1)).integral_comp' (population (stdPi V) e)

private theorem slotPartial_dot (ξ : Fin d → ℝ) (j : Fin d) (z : Fin 1 → Fin d → ℝ) :
    slotPartial (fun w : Fin 1 → Fin d → ℝ => ∑ i, w 0 i * ξ i) 0 j z = ξ j := by
  have hd := HasFDerivAt.fun_sum (u := Finset.univ) (fun (i : Fin d) _ =>
    (hasFDerivAt_point_coord i z).mul_const (ξ i))
  rw [slotPartial, hd.fderiv]
  simp [smul_eq_mul, mul_ite]

private theorem slotPartial_activation (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (z : Fin 1 → Fin 1 → ℝ) :
    slotPartial (fun w : Fin 1 → Fin 1 → ℝ => φ (w 0 0)) 0 0 z = deriv φ (z 0 0) := by
  have hd : HasFDerivAt (fun w : Fin 1 → Fin 1 → ℝ => φ (w 0 0)) _ z :=
    (hφ (z 0 0)).hasDerivAt.comp_hasFDerivAt z (hasFDerivAt_point_coord 0 z)
  rw [slotPartial, hd.fderiv]
  simp [smul_eq_mul]

private theorem population_pull_vector (A : Fields 0 V 0) (v j : Fin V) (bar : Row 0 V 0)
    (x : Seed V) : population (stdPi V) ((pull A (.vector j) bar).vector v) x =
      if v = j then population (stdPi V) bar x else 0 := by
  by_cases h : v = j <;> simp [pull, h, Row.const, Row.point, population_outer_zero]

private theorem population_pull_point {k : ℕ} (A : Fields 0 V 0)
    (f : (Fin 1 → Fin k → ℝ) → ℝ) (es : Fin k → Row 0 V 0) (bar : Row 0 V 0)
    (v : Fin V) (x : Seed V) :
    population (stdPi V) ((pull A (.outer f es) bar).vector v) x =
      ∑ j, population (stdPi V) ((pull A (es j)
        (outerAdjoint f (fun l => A.subst (es l)) bar j)).vector v) x := by
  simp only [pull, Fields.combine, Row.point, population_outer_zero]

private theorem shallow_pull (A : Fields 0 (d+1) 0) (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin d → ℝ) (bar : Row 0 (d+1) 0) (v : Fin (d+1)) (x : Seed (d+1)) :
    population (stdPi (d+1)) ((pull A (mlpOutput 0 φ ξ) bar).vector v) x =
      population (stdPi (d+1)) bar x * Fin.lastCases (motive := fun _ => ℝ) (φ (shallowPre (fieldKets A) ξ x))
        (fun i => fieldKets A (Fin.last d) x * deriv φ (shallowPre (fieldKets A) ξ x) * ξ i) v := by
  have hne (i : Fin d) : Fin.last d ≠ i.castSucc := (Fin.castSucc_ne_last i).symm
  refine Fin.lastCases ?_ (fun i => ?_) v <;>
    simp [mlpOutput, preactivation, Row.times, Row.point, population_pull_point,
      Fin.sum_univ_two, population_pull_vector, population_point_adjoint,
      Fields.subst, population_outer_zero, slotPartial_point_mul, slotPartial_activation φ hφ,
      slotPartial_dot, Fin.castSucc_inj, Fin.castSucc_ne_last, hne, shallowPre, fieldKets, mul_assoc]

private theorem shallow_reverse (u : Routine 0 (d+1) 0 B) (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin B → Fin d → ℝ) (t : ℕ) (A : Fields 0 (d+1) 0) :
    fieldKets (reverseBatch u (fun b => mlpOutput 0 φ (ξ b)) t A) =
      shallowGradient φ ξ (u.error t (fun b =>
        ∫ x, shallowContribution φ (fieldKets A) (ξ b) x ∂stdPi (d+1))) (fieldKets A) := by
  funext v x
  change population (stdPi (d+1)) ((reverseBatch u (fun b => mlpOutput 0 φ (ξ b)) t A).vector v) x = _
  simp only [reverseBatch, Fields.combine, Row.point, population_outer_zero, shallow_pull A φ hφ,
    population_avg, population_shallow_output, shallowGradient]

private theorem shallow_assignments (u : Routine 0 (d+1) 0 B) (φ : ℝ → ℝ)
    (hφ : Differentiable ℝ φ) (ξ : Fin B → Fin d → ℝ) (t : ℕ) :
    let a := assignments u (fun b => mlpOutput 0 φ (ξ b)) t
    fieldKets a.1 = (shallowRecursion u φ ξ t).1 ∧
      ∀ j, fieldKets (a.2 j) = (shallowRecursion u φ ξ t).2 j := by
  let o : Outputs 0 (d+1) 0 B := fun b => mlpOutput 0 φ (ξ b)
  induction t with
  | zero => exact ⟨rfl, fun j => Fin.elim0 j⟩
  | succ t ih =>
    let a := assignments u o t
    let w := (shallowRecursion u φ ξ t).1
    let χ := u.error t (fun b => ∫ x, shallowContribution φ w (ξ b) x ∂stdPi (d+1))
    let gs := Fin.snoc (α := fun _ => Fields 0 (d+1) 0) a.2 (reverseBatch u o t a.1)
    let hist := Fin.snoc (α := fun _ => ShallowKets d) (shallowRecursion u φ ξ t).2
      (shallowGradient φ ξ χ w)
    have hw : fieldKets a.1 = w := ih.1
    have hgs (j : Fin (t+1)) : fieldKets (gs j) = hist j := by
      refine Fin.lastCases ?_ (fun i => ?_) j
      · simpa only [gs, hist, Fin.snoc_last, χ, ← hw] using shallow_reverse u φ hφ ξ t a.1
      · simpa only [gs, hist, Fin.snoc_castSucc] using ih.2 i
    rw [assignments_succ_eq]
    refine ⟨?_, hgs⟩
    funext v x
    change population _ ((a.1.vector v).plusScaled (-u.eta)
      (Row.point (u.vectorQ v t) (fun j => (gs j).vector v))) x =
      w v x - u.eta * u.vectorQ v t (fun s => hist s v x)
    simp only [Row.plusScaled, Row.point, population_outer_zero, Matrix.cons_val_zero,
      Matrix.cons_val_one, neg_mul, sub_eq_add_neg]
    change fieldKets a.1 v x + -(u.eta * u.vectorQ v t (fun j => fieldKets (gs j) v x)) = _
    simp only [hw, hgs]

/-- This algebraic identification also applies to the ε-free particle law whenever its convergence holds. -/
theorem shallow_particle_recursion (u : Routine 0 (d+1) 0 B) (φ : ℝ → ℝ)
    (hφ : Differentiable ℝ φ) (ξ : Fin B → Fin d → ℝ) (t : Fin D → Fin (T+1))
    (test : Fin D → Fin d → ℝ) (f : (Fin D → ℝ) → ℝ) :
    particleLimit u (fun b => mlpOutput 0 φ (ξ b)) (fun j => (t j, mlpOutput 0 φ (test j))) f =
      ∫ x, f (fun j => shallowContribution φ (shallowRecursion u φ ξ (t j).val).1 (test j) x)
        ∂stdPi (d+1) := by
  simp only [particleLimit, selected, population_shallow_output, fun s => (shallow_assignments u φ hφ ξ s).1]

/-- Every encoding in the shallow MLP law yields the printed recursion, including on held-out inputs. -/
theorem shallow_mu_recursion (u : Routine 0 (d+1) 0 B) (hu : u.Regular) (φ : ℝ → ℝ)
    (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ) (t : Fin D → Fin (T+1))
    (test : Fin D → Fin d → ℝ)
    (C : Encoding (selected u (fun b => mlpOutput 0 φ (ξ b)) (fun j => (t j, mlpOutput 0 φ (test j)))))
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    C.limit f Fin.elim0 = ∫ x, f (fun j =>
      shallowContribution φ (shallowRecursion u φ ξ (t j).val).1 (test j) x) ∂stdPi (d+1) := by
  have hc : HistoryContinuity u (fun b => mlpOutput 0 φ (ξ b)) T := by
    intro s _ v
    obtain ⟨K, k, h⟩ := hu.2.2.1 v s
    exact ⟨GenX.NonSmooth.PB.of_pl h, Filter.Eventually.of_forall fun _ => h.continuous.continuousAt⟩
  exact (matrixFree_limit_eq_particleLimit u _ (fun b => mlp_output_smooth φ hφ (ξ b))
    hu.1 hc _ (fun j => mlp_output_pl φ hφ (test j)) C hf).trans
    (shallow_particle_recursion u φ hφ.1 ξ t test f)

/-- TP4b Thms 2.5.2-2.5.3 [TP4b:949-975,981-1000]: executed held-out predictions converge a.s. to the recursion. -/
theorem shallow_mu_limit.{w} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
    (u : Routine 0 (d+1) 0 B) (hu : u.Regular) (t : Fin D → Fin (T+1)) (test : Fin D → Fin d → ℝ)
    {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw 0 (d+1) n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw 0 (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n j => (mlpOutput 0 φ (test j)).mean
        (run u (fun b => mlpOutput 0 φ (ξ b)) (initial Fin.elim0 (X n ω)) (t j).val).1) atTop
      (𝓝 (fun j => ∫ x, shallowContribution φ (shallowRecursion u φ ξ (t j).val).1 (test j) x
        ∂stdPi (d+1))) := by
  obtain ⟨C, -, h⟩ := mlp_test_predictions.{w} φ hφ ξ u hu t test
  have hC : (fun j => C.limit (fun z => z j) Fin.elim0) = fun j =>
      ∫ x, shallowContribution φ (shallowRecursion u φ ξ (t j).val).1 (test j) x ∂stdPi (d+1) :=
    funext fun j => shallow_mu_recursion u hu φ hφ ξ t test C (pseudoLipschitz_coord j)
  rw [← hC]
  exact h X hX

/-- At initialization the readout column is independent of the preactivation, so the mean prediction is 0. -/
private theorem initial_prediction (φ : ℝ → ℝ) (hφ : Continuous φ) (ξ : Fin d → ℝ) :
    ∫ x, shallowContribution φ (fieldKets (Fields.init : Fields 0 (d+1) 0)) ξ x ∂stdPi (d+1) = 0 := by
  let flip (i : Fin (d+1)) : ℝ → ℝ := if i = Fin.last d then fun a => -a else id
  have hflip (i : Fin (d+1)) : MeasurePreserving (flip i) (gaussianReal 0 1) (gaussianReal 0 1) := by
    by_cases hi : i = Fin.last d
    · simp only [flip, if_pos hi]
      exact ⟨measurable_neg, by simpa only [neg_zero] using gaussianReal_map_neg (μ := 0) (v := 1)⟩
    · simp only [flip, if_neg hi]
      exact MeasurePreserving.id _
  have hR := measurePreserving_pi _ _ hflip
  let g := shallowContribution φ (fieldKets (Fields.init : Fields 0 (d+1) 0)) ξ
  have hg : Continuous g := by
    change Continuous fun x : Seed (d+1) => x (Fin.last d) * φ (∑ i : Fin d, x i.castSucc * ξ i)
    fun_prop
  have hodd (x : Seed (d+1)) : g (fun i => flip i (x i)) = -g x := by
    simp [g, shallowContribution, shallowPre, fieldKets, Fields.init, population, flip,
      Fin.castSucc_ne_last]
  have h := integral_map hR.measurable.aemeasurable hg.aestronglyMeasurable (μ := stdPi (d+1))
  rw [show Measure.pi (fun _ => gaussianReal 0 1) = stdPi (d+1) from rfl] at hR
  rw [hR.map_eq] at h
  simp only [hodd, integral_neg] at h
  change ∫ x, g x ∂stdPi (d+1) = 0
  linarith

/-- A primitive sufficient condition for the first-gradient hypothesis of ε-free Adam: one example with
    nonzero inputs, a nonzero initial error and nowhere-vanishing φ and φ′. -/
theorem shallow_firstGradient (u : Routine 0 (d+1) 0 1) (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (ξ : Fin d → ℝ) (hξ : ∀ i, ξ i ≠ 0) (hp : ∀ z, φ z ≠ 0) (hd : ∀ z, deriv φ z ≠ 0)
    (he : u.error 0 (fun _ => 0) 0 ≠ 0) :
    ∀ v, ∀ᵐ x ∂stdPi (d+1),
      population (stdPi (d+1)) ((reverseBatch u (fun _ => mlpOutput 0 φ ξ) 0 .init).vector v) x ≠ 0 := by
  have hmean := initial_prediction φ hφ.continuous ξ
  have hg := shallow_reverse u φ hφ (fun _ => ξ) 0 Fields.init
  have hlast : ∀ᵐ x ∂stdPi (d+1), x (Fin.last d) ≠ 0 := by
    rw [ae_iff]
    simpa only [stdPi, ne_eq, not_not, Set.mem_singleton_iff] using
      LearningRateTransfer.SPNet.pi_coord_countable_null (v := 1) one_ne_zero (Set.countable_singleton 0) (Fin.last d)
  intro v
  filter_upwards [hlast] with x hx
  change fieldKets (reverseBatch u (fun _ => mlpOutput 0 φ ξ) 0 Fields.init) v x ≠ 0
  rw [hg]
  simp only [shallowGradient, Fin.sum_univ_one, hmean]
  refine mul_ne_zero he ?_
  refine Fin.lastCases ?_ (fun i => ?_) v
  · simpa only [Fin.lastCases_last] using hp _
  · simp only [Fin.lastCases_castSucc]
    exact mul_ne_zero (mul_ne_zero (by simpa [fieldKets, Fields.init, population] using hx) (hd _)) (hξ i)

end TensorEngine.Programs.Mu
