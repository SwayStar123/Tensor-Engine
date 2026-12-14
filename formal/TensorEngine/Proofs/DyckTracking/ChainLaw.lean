/- The row law of the fitted chain: Gaussian steps with mean and std given by jets evaluated at one parameter. -/
import TensorEngine.Proofs.DyckTracking.PTransition
import TensorEngine.Proofs.DyckTracking.AffineChain

open MeasureTheory ProbabilityTheory Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k p : ℕ}

local notation "γ" => gaussianReal 0 1

/-- The law of the first `k` rows when step `j` extends by the mean `Mn j i` and std `Sd j i` at the parameter. -/
def chainLaw (Mn : ∀ k : ℕ, ι → Row k → Jet p) (Sd : ℕ → ι → Jet p) : ∀ k : ℕ, ι → Param p → Measure (Row k)
  | 0, _, _ => Measure.dirac 0
  | k+1, i, x => ((chainLaw Mn Sd k i x).prod γ).map (extend (fun u => Mn k i u (base p) x) (Sd k i (base p) x))

/-- A Gaussian step with a polynomially bounded mean keeps every polynomial moment finite. -/
lemma polyMoments_next {μ : Measure (Row k)} (hμ : PolyMoments μ) {m : Row k → ℝ} {s A : ℝ} {d : ℕ}
    (hm : Measurable m) (hA : 0 ≤ A) (hs : 0 ≤ s) (hb : ∀ u, |m u| ≤ A * (1 + ‖u‖) ^ d) :
    PolyMoments (((μ.prod γ)).map (extend m s)) := by
  intro q
  have hmeas : Measurable (extend m s) :=
    (measurable_snoc _).comp (measurable_fst.prodMk ((hm.comp measurable_fst).add (measurable_const.mul measurable_snd)))
  refine (integrable_map_measure (by fun_prop) hmeas.aemeasurable).2 ?_
  refine Integrable.mono' (((hμ ((d + 1) * q)).mul_prod (Limits.integrable_one_add_abs_pow q 1)).const_mul
    ((1 + A + s) ^ q)) ((by fun_prop : Continuous fun u : Fin (k + 1) → ℝ => (1 + ‖u‖) ^ q).measurable.comp
      hmeas).aestronglyMeasurable (Filter.Eventually.of_forall fun x => ?_)
  rw [Function.comp_apply, Real.norm_eq_abs, abs_of_nonneg (by positivity), pow_mul, ← mul_pow, ← mul_pow,
    ← mul_assoc]
  exact pow_le_pow_left₀ (by positivity) (one_add_norm_snoc_le hA hs hb x.1 x.2) q

section Chain

variable {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p} {x : Param p}

lemma isProbability_chainLaw (i : ι) : ∀ k, (∀ j < k, Measurable fun u => Mn j i u (base p) x) →
    IsProbabilityMeasure (chainLaw Mn Sd k i x)
  | 0, _ => by
    rw [chainLaw]
    infer_instance
  | k+1, hm => by
    have := isProbability_chainLaw i k fun j hj => hm j (hj.trans (Nat.lt_succ_self k))
    rw [chainLaw]
    have : IsProbabilityMeasure ((chainLaw Mn Sd k i x).prod γ) := inferInstance
    exact (Measure.isProbabilityMeasure_map_iff ((measurable_snoc _).comp
      (measurable_fst.prodMk (((hm k (Nat.lt_succ_self k)).comp measurable_fst).add
        (measurable_const.mul measurable_snd)))).aemeasurable).mpr this

/-- Polynomially bounded means and nonnegative stds give a chain with all polynomial moments. -/
lemma polyMoments_chainLaw (i : ι) : ∀ k, (∀ j < k, Measurable fun u => Mn j i u (base p) x) →
    (∀ j < k, ∃ A d, 0 ≤ A ∧ ∀ u, |Mn j i u (base p) x| ≤ A * (1 + ‖u‖) ^ d) →
    (∀ j < k, 0 ≤ Sd j i (base p) x) → PolyMoments (chainLaw Mn Sd k i x)
  | 0, _, _, _ => fun q => by
    have h : (fun u : Row 0 => (1 + ‖u‖) ^ q) = fun _ => 1 :=
      funext fun u => by rw [Subsingleton.elim u 0, norm_zero, add_zero, one_pow]
    rw [h, chainLaw]
    exact integrable_const 1
  | k+1, hm, hb, hs => by
    have hlt (j : ℕ) (hj : j < k) : j < k + 1 := hj.trans (Nat.lt_succ_self k)
    obtain ⟨A, d, hA, hbk⟩ := hb k (Nat.lt_succ_self k)
    rw [chainLaw]
    exact polyMoments_next (polyMoments_chainLaw i k (fun j hj => hm j (hlt j hj)) (fun j hj => hb j (hlt j hj))
      fun j hj => hs j (hlt j hj)) (hm k (Nat.lt_succ_self k)) hA (hs k (Nat.lt_succ_self k)) hbk

/-- A live step of the chain with an affine mean and an affine std is a parametrised transition. -/
theorem PTransition.affine {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p} {d : ℕ} {V l S : ι → ℝ}
    {b : ι → ℕ → ℝ} {f : ι → Row k → ℝ} {κ κ' : Fin p} {c r cs rs : ι → ℝ}
    (hd : 1 ≤ d) (hf : ∀ i, Osc (V i) d (b i) (f i))
    (hMn : ∀ i, Mn k i = fun u a x => f i u * affJ κ (c i) (r i) a x) (hSd : ∀ i, Sd k i = affJ κ' (cs i) (rs i))
    (hl : ∀ i, 0 < l i) (h0 : ∀ i, l i ≤ cs i) (h1 : ∀ i, l i ≤ cs i + rs i) (hS : ∀ i, |cs i| + |rs i| ≤ S i)
    (hpoly : ∀ i x, inside x → PolyMoments (chainLaw Mn Sd (k+1) i x)) :
    PTransition (chainLaw Mn Sd k) (chainLaw Mn Sd (k+1)) d (fun i => V i * (|c i| + |r i|)) l S b (Mn k) (Sd k) where
  mean i := by
    rw [hMn i]
    exact (hf i).affine κ (c i) (r i)
  degree := hd
  low_pos := hl
  scale_nonneg i := (Std.affine κ' (hl i) (h0 i) (h1 i) (hS i)).nonneg
  branch := .inl fun i => by
    rw [hSd i]
    exact Std.affine κ' (hl i) (h0 i) (h1 i) (hS i)
  next _ _ _ := rfl
  poly := hpoly

end Chain

end TensorEngine.DyckTracking
