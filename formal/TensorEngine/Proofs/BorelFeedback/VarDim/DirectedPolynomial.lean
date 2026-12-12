import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedProducts
import TensorEngine.Proofs.BorelFeedback.VarDim.Generalizations

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- Conditional tracking with one draw and one sub-sigma algebra per profile. -/
def LatticeConditional (E : Set (Edge C)) (R D : ℝ) : Prop :=
  ∀ {Ω : Type u} [m : MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (W : ∀ n : PosProfile C, Ω → Draw M n) (A : PosProfile C → MeasurableSpace Ω),
    (∀ n ∈ directedBox E R ∩ lattice D, Measurable (W n)) →
    (∀ n ∈ directedBox E R ∩ lattice D, μ.map (W n) = matsLaw M (Width n)) →
    (∀ n ∈ directedBox E R ∩ lattice D, A n ≤ m) →
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ b : ℕ,
      ∀ n ∈ directedBox E R ∩ lattice D, b ≤ minDim n.1 →
      |(μ[(fun w => P.average .input n c f (W n w)) | A n]) ω -
        P.realLimit (P.edgeScales (edgeRatios E n)) c f| < ε

/-- Bounded and globally polynomial mode conclusions with their separate directed domains. -/
def DirectedModes (E : Set (Edge C)) (R : ℝ) : Prop :=
    DirectedProductTracking P E R K ∧
    (TestBounded f → MarginalModes P .input c f
      (comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal (directedBox E R)) id
      (P.edgeScales ∘ edgeRatios E)) ∧
    (P.globalPoly K → ∀ D ≥ (1 : ℝ),
      (∀ b, EnvelopeMoments P .input b (K := K) (fun n : ↥(directedBox E R ∩ lattice D) => n.val)) ∧
      (GlobalPoly f → MarginalModes P .input c f (comap (fun n : PosProfile C => minDim n.1) atTop ⊓
        Filter.principal (directedBox E R ∩ lattice D)) id (P.edgeScales ∘ edgeRatios E) ∧
      LatticeConditional.{u} P c f E R D))

/-- Directed-box bounded modes hold on the full box, unbounded moments only on polynomial lattices. -/
lemma directed_bounded_polynomial_modes {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R)
    (hE : P.steinEdges K ⊆ E)
    (h : ∀ g ∈ gammaBox E R, ExactHyp P (P.edgeScales g) K c f ∨ HybridHyp P (P.edgeScales g) K c f)
    (ht : DirectedBoxRate P c f E R) : DirectedModes.{u} P c f E R := by
  have hh (r) (hr : r ∈ gammaBox E R) := (h r hr).elim comp_to_hybrid id
  let n₀ : PosProfile C := ⟨1,fun _ => Nat.zero_lt_one⟩
  have hn := (directed_geometry E R).2.2.1 n₀ (unit_profile_directed _ hR)
  have hp := hybrid_joint_borel P c f (hh _ hn)
  have hm : Measurable (P.classTest c f) := by
    obtain ⟨_,_,_,_,htest⟩ := hh _ hn
    exact htest.1
  refine ⟨directed_product_tracking P c f hE hh,
    fun hb => bounded_marginal_modes_of_tails P .input c f _ id _ hp hm hb
      (profile_average_tendsto P .input c f ht.2),?_⟩
  intro hg D hD
  let B := directedBox E R ∩ lattice D
  let p := P.edgeScales ∘ edgeRatios E
  have hres {a : C} {g : Row K × Row L → ℝ} (h : DirectedBoxRate P a g E R) :
      (∃ A : ℝ, 0 ≤ A ∧ ∀ n ∈ B, |P.realLimit (p n) a g| ≤ A) ∧
      P.Tails (Filter.principal B) .input K a g p (allDraws M) := by
    obtain ⟨hG,_,hmap,_⟩ := directed_geometry E R
    obtain ⟨A,hA⟩ := hG.exists_bound_of_continuousOn h.1.2
    refine ⟨⟨|A|,abs_nonneg _,fun n hn => ?_⟩,?_⟩
    · simpa only [Real.norm_eq_abs,p,Function.comp_apply] using (hA _ (hmap n hn.1)).trans (le_abs_self A)
    · intro ε hε s
      obtain ⟨H,hH,hh⟩ := h.2 ε hε s
      exact ⟨H,hH,hh.filter_mono (principal_mono.2 Set.inter_subset_left)⟩
  have hEnv (a : C) : EnvelopeMoments P .input a (K := K) (fun n : B => n.val) := by
    obtain ⟨d,hd⟩ := exists_nat_gt D
    apply polynomial_envelope_moments (p := p) hp hg (by norm_num : (0 : ℝ) ≤ 2) d
    · intro n hn
      obtain ⟨i,_,hi⟩ := Finset.exists_mem_eq_sup Finset.univ Finset.univ_nonempty n.1
      have hmin : (1 : ℝ) ≤ minDim n.1 := by exact_mod_cast minDim_pos n.2
      have hi' : (n.1 i : ℝ) ≤ (minDim n.1 : ℝ) ^ D := hn.2 i
      rw [show Width n = n.1 i from hi,two_mul]
      exact add_le_add (one_le_pow₀ hmin) (hi'.trans
        ((Real.rpow_le_rpow_of_exponent_le hmin hd.le).trans_eq (Real.rpow_natCast _ _)))
    intro q
    obtain ⟨⟨A,_,hA⟩,ht⟩ := hres (directed_box P a _ hE (fun r hr =>
      Or.inr (hybrid_envelope_power P a f (hh r hr) q)))
    exact ⟨⟨A,hA⟩,ht⟩
  obtain ⟨⟨A,hA,hb⟩,ht'⟩ := hres ht
  refine ⟨hEnv,fun hf => ⟨polynomial_marginal_on_box hp hm hg hf (hEnv c) hA hb ht',?_⟩⟩
  intro Ω m μ hμ W T hW hLaw hT
  let err (n : PosProfile C) (w : Ω) :=
    |(μ[(fun z => P.average .input n c f (W n z)) | T n]) w - P.realLimit (p n) c f|
  apply ae_lattice_of_rate (B := directedBox E R) hD μ err
  intro ε hε s
  have htail (δ : ℝ) (hδ : 0 < δ) (k : ℕ) :=
    profile_average_tail P .input c f ht' δ hδ k
  obtain ⟨H,hH,hB⟩ := polynomial_conditional_rate hp hm hg hf
    (fun j : B => j.val) (fun j => p j.val) (hEnv c) hA (fun j => hb _ j.property)
    (fun δ hδ k => by
      obtain ⟨C,hC,hc⟩ := htail δ hδ k
      exact ⟨C,hC,fun j => hc _ j.property⟩)
    μ (fun j => W j.val) ⟨fun j => hW _ j.property,fun j => hLaw _ j.property⟩
    (fun j => T j.val) (fun j => hT _ j.property) ε hε s
  refine ⟨ENNReal.ofReal H,ENNReal.ofReal_ne_top,fun n hn => ?_⟩
  rw [← ENNReal.ofReal_toReal (measure_ne_top μ _)]
  refine (ENNReal.ofReal_le_ofReal (hB ⟨n,hn⟩)).trans_eq ?_
  rw [ENNReal.ofReal_mul hH,ENNReal.ofReal_pow (by positivity),
    ENNReal.ofReal_inv_of_pos (Nat.cast_pos.2 (minDim_pos n.2)),ENNReal.ofReal_natCast,
    ← ENNReal.inv_pow,div_eq_mul_inv]

end TensorEngine.BorelFeedback.VarDim
