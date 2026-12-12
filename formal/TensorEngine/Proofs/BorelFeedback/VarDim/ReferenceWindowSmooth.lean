import TensorEngine.Proofs.BorelFeedback.VarDim.WindowMagnitude
import TensorEngine.Proofs.BorelFeedback.VarDim.SmoothWindowOsc
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassAppend

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {q : StagePolicy L}

lemma featureMean_mask (c d : ℕ → ℝ) (u : Row k) (t : Row L) :
    featureMean P p k c d (P.mask (P.outputClass k) u,t) = featureMean P p k c d (u,t) := by
  unfold featureMean
  congr 1
  · apply Finset.sum_congr rfl
    intro j hj
    have hlt := (mem_retained_iff.1 hj).1
    have hc := outputClass_eq_of_same (P := P) (mem_retained_iff.1 hj).2.1
    simp only [eg,dite_eq_left hlt,Program.mask,hc,ite_true]
  · apply Finset.sum_congr rfl
    intro j hj
    have hlt := (mem_retained_iff.1 hj).1
    have hc := window_opposite_inputClass (P := P) (p := p) hj
    simp only [windowSeedGate,dite_eq_left hlt.le]
    rw [show GenX.restrRow hlt.le (P.mask (P.outputClass k) u) =
      P.mask (P.outputClass k) (GenX.restrRow hlt.le u) from rfl,← hc]
    congr 2
    unfold Program.gate
    rw [mask_idempotent]

/-- Each component of the mean is one of the admitted retained features. -/
lemma featureMean_admitted (h : Valid P p q K) (hk : k < K) (c d : ℕ → ℝ) :
    Admitted P p q (featureMean P p k c d) := by
  let A := Admitted P p q (k := k)
  have hAlg : ObservableAlgebra A := by
    cases q with
    | restricted => exact programOsc_algebra (dead := Set.univ) (b := fun j _ => P.coef p j) (valid_reduced_moments h hk.le)
    | hybrid dead b => exact programOsc_algebra (dead := dead) (b := b) (valid_reduced_moments h hk.le)
  have hScale (a : ℝ) {f : Row k × Row L → ℝ} (hf : A f) : A (fun x => a*f x) := by
    simpa only [zero_mul,add_zero] using (hAlg.2 f (fun _ => 0) hf (hAlg.1 0)).1 a 0
  have hAdd {f g : Row k × Row L → ℝ} (hf : A f) (hg : A g) : A (fun x => f x+g x) := by
    simpa only [one_mul] using (hAlg.2 f g hf hg).1 1 1
  have hSum (J : Finset ℕ) (f : ℕ → Row k × Row L → ℝ)
      (hF : ∀ j ∈ J, A (f j)) : A (fun x => ∑ j ∈ J, f j x) := by
    induction J using Finset.induction_on with
    | empty => simpa only [sum_empty] using hAlg.1 0
    | @insert j J hj ih =>
      simpa only [sum_insert hj] using hAdd (hF j (mem_insert_self _ _))
        (ih fun i hi => hF i (mem_insert_of_mem hi))
  unfold featureMean
  apply hAdd
  · apply hSum
    intro a ha
    apply hScale
    have hm := (mem_keep_iff_positive_of_memLp (valid_jointBorel h)
      (fun j hj => valid_population_inp_memLp h hj) hk).1 ha
    let j : Fin k := ⟨a,hm.1⟩
    change Admitted P p q (fun x => eg x.1 j)
    have he : j ∈ P.pos p k := Finset.mem_filter.2 ⟨mem_univ _,hm.2.2⟩
    cases q with
    | restricted => exact positive_eg_osc he
    | hybrid dead b => exact positive_eg_osc he
  · apply hSum
    intro a ha
    apply hScale
    have he : windowSeedGate (k := k) P p a = fun x => p.σ a * gateAt P a x := by
      funext x
      unfold windowSeedGate gateAt
      split_ifs <;> simp
    rw [he]
    exact hScale _ (lifted_window_gate_admitted h hk a)

/-- Only the output class's old reduced coordinates and its unpadded mean enter the kernel. -/
def referenceWindowTest (P : Program C M L) (p : Scales) (k : ℕ)
    (g : Row (Fintype.card ↑(featureWindow P p k)+1) → ℝ)
    (x : Row k × Row L) : ℝ :=
  smooth (fun y => g (Fin.snoc y.1 y.2)) (pick (featureWindow P p k) x.1)
    (featureMean P p k (P.coef p k) (P.stein p k) x) √(P.pivot p k)

lemma referenceWindowTest_mask (g : Row (Fintype.card ↑(featureWindow P p k)+1) → ℝ) (u : Row k) (t : Row L) :
    referenceWindowTest P p k g (P.mask (P.outputClass k) u,t) =
      referenceWindowTest P p k g (u,t) := by
  unfold referenceWindowTest
  rw [featureMean_mask]
  congr 1
  funext i
  let j := (Fintype.equivFin ↑(featureWindow P p k)).symm i
  have h : P.outputClass j.val = P.outputClass k := (Finset.mem_filter.1 j.property).2
  change P.mask (P.outputClass k) u j.val = u j.val
  simp [Program.mask,h]

/-- The frozen regression smoothing is an admissible old-prefix test. -/
lemma referenceWindowTest_admitted (h : Valid P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {g : Row (Fintype.card ↑(featureWindow P p k)+1) → ℝ} (hm : Measurable g) (hg : PolyBounded g) :
    Admitted P p q (P.classTest (P.outputClass k) (referenceWindowTest P p k g)) := by
  let c := P.outputClass k
  let J := P.pos p k
  let Q := selectedPrefix (featureWindow P p k) J
  let f := featureMean P p k (P.coef p k) (P.stein p k)
  have hf := featureMean_admitted h hk (P.coef p k) (P.stein p k)
  have hproof (dead : Set ℕ) (b : Coefficients L) (hM : P.osc p dead b f) :
      P.osc p dead b (P.classTest c (referenceWindowTest P p k g)) := by
    have he : P.classTest c (referenceWindowTest P p k g) = referenceWindowTest P p k g := by
      funext x
      exact referenceWindowTest_mask g x.1 x.2
    rw [he]
    refine ⟨(measurable_window_smooth hm _).comp
      (((measurable_pick _).comp measurable_fst).prodMk hM.1),?_⟩
    have hQ (u : Row (Fintype.card ↑J)) : ‖Q u‖ ≤ ‖u‖ := selectedPrefix_norm_le _ _ _
    have hE (t : Row L) (u : Row (Fintype.card ↑J))
        (z : Row (Fintype.card ↑(P.deadAt p dead k))) :
        pick (featureWindow P p k) (P.embed p dead b k t u z) = Q u := by
      have hpack := classPack_pick (P := P) J (P.embed p dead b k t u z) c
      change classPack P (P.pos p k) _ c = _ at hpack
      rw [pick_window_embed_pos] at hpack
      exact hpack.symm
    simpa only [referenceWindowTest,hE,f] using
      smooth_window_oscillation (valid_reduced_moments h hk.le) (P.surrogate p dead k)
        (P.pop p k).θ Q hQ hm hg hM.2 (Real.sqrt_pos.2 hp)
  cases q with
  | restricted => exact hproof Set.univ (fun j _ => P.coef p j) hf
  | hybrid dead b => exact hproof dead b hf

/-- Averaging the frozen conditional kernel gives the next class's population mean. -/
lemma referenceWindowTest_limit (h : Valid P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ}
    (hm : Measurable g) (hg : PolyBounded g) :
    P.realLimit p (P.outputClass k)
      (referenceWindowTest P p k (g ∘ classPositiveJoin hp rfl)) =
      ∫ u, g u ∂classPosLaw P p (k+1) (P.outputClass k) := by
  let c := P.outputClass k
  let μ := (P.pop p k).law
  let ν := gaussianReal 0 1
  let T := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
  let J := classPos P p (k+1) c
  let G := g ∘ pick J
  have hmG : Measurable G := hm.comp (measurable_pick _)
  have hG : PolyBounded G := hg.comp _ (norm_pick_le_reduced _)
  have hT : Measurable T := measurable_population_step (valid_jointBorel h) hk
  have hI : Integrable (G ∘ T) (μ.prod ν) := by
    apply (integrable_map_measure hmG.aestronglyMeasurable hT.aemeasurable).1
    change Integrable G (((P.pop p k).law.prod (gaussianReal 0 1)).map T)
    rw [← population_step_law]
    exact (valid_polynomial_population h (Nat.succ_le_iff.2 hk)).integrable hmG.aestronglyMeasurable hG
  unfold classPosLaw
  rw [integral_map (measurable_pick _).aemeasurable hm.aestronglyMeasurable,
    population_step_law]
  change _ = ∫ y, G y ∂(μ.prod ν).map T
  rw [integral_map hT.aemeasurable hmG.aestronglyMeasurable]
  change _ = ∫ x, (G ∘ T) x ∂μ.prod ν
  letI : IsProbabilityMeasure μ := population_probability (valid_jointBorel h) hk.le
  rw [integral_prod _ hI]
  apply integral_congr_ae
  refine ae_of_all _ fun u => ?_
  change referenceWindowTest P p k (g ∘ classPositiveJoin hp rfl) (P.mask c u,(P.pop p k).θ) = _
  rw [referenceWindowTest_mask]
  have ha : featureMean P p k (P.coef p k) (P.stein p k) (u,(P.pop p k).θ) =
      meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ u := by
    simp only [featureMean,meanStar,Program.coef,Program.stein,windowSeedGate_population]
    rfl
  unfold referenceWindowTest smooth
  rw [ha]
  apply integral_congr_ae
  refine ae_of_all _ fun z => ?_
  change _ = g (pick J (T (u,z)))
  rw [show T (u,z) = Fin.snoc u
    (meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ u + √(P.pivot p k)*z) from rfl]
  rw [pick_classPositive_snoc hp rfl]
  rfl

end TensorEngine.BorelFeedback.VarDim
