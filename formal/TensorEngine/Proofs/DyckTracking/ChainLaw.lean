/- The row law of the fitted chain: Gaussian steps with mean and std given by jets evaluated at one parameter, and at the
   cube centre the population. -/
import TensorEngine.Proofs.DyckTracking.PTransition
import TensorEngine.Proofs.DyckTracking.Affine
import TensorEngine.Proofs.DyckTracking.Population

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
    have hmeas : Measurable (extend (fun u => Mn k i u (base p) x) (Sd k i (base p) x)) :=
      (measurable_snoc _).comp (measurable_fst.prodMk (((hm k (Nat.lt_succ_self k)).comp measurable_fst).add
        (measurable_const.mul measurable_snd)))
    exact polyMoments_step (m := fun u => Mn k i u (base p) x) (s := Sd k i (base p) x)
      (polyMoments_chainLaw i k (fun j hj => hm j (hlt j hj)) (fun j hj => hb j (hlt j hj))
      fun j hj => hs j (hlt j hj)) hmeas hA (hs k (Nat.lt_succ_self k)) hbk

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

section Centre

open BorelFeedback.VarDim VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M k p : ℕ} {U : Usage C M} {N : ι → PosProfile C}
  {ρ : ι → ℝ} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

/-- A parameter giving every step the population mean and std makes the chain the population law. -/
theorem chainLaw_centre {z : Param p} (hpop : ∀ j < k, BoundedStep U N ρ j)
    (hmean : ∀ j < k, ∀ i u, Mn j i u (base p) z = meanAt U (N i) j u)
    (hstd : ∀ j < k, ∀ i, Sd j i (base p) z = √(pivot U (N i) j)) (i : ι) :
    chainLaw Mn Sd k i z = lawAt U (N i) k := by
  induction k with
  | zero =>
    rw [chainLaw]
    exact congrArg Measure.dirac (Subsingleton.elim _ _)
  | succ k ih =>
    have hlt (j : ℕ) (hj : j < k) : j < k + 1 := hj.trans (Nat.lt_succ_self k)
    obtain ⟨d, V, l, S, -, -, -, -, H⟩ := hpop k (Nat.lt_succ_self k)
    have e := H.next i 0 inside_zero
    simp only [popLaws, popMean, popStd] at e
    rw [chainLaw, ih (fun j hj => hpop j (hlt j hj)) (fun j hj => hmean j (hlt j hj))
      (fun j hj => hstd j (hlt j hj)), e]
    have hm : (fun u => Mn k i u (base p) z) = fun u => meanAt U (N i) k u := funext (hmean k (Nat.lt_succ_self k) i)
    rw [hm, hstd k (Nat.lt_succ_self k) i]

end Centre

end TensorEngine.DyckTracking
