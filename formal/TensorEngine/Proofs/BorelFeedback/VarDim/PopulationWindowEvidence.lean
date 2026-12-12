import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation
import TensorEngine.Proofs.BorelFeedback.VarDim.RetainedProjection
import TensorEngine.Proofs.BorelFeedback.VarDim.NullRegression

open Set Filter Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales} {dead : Set ℕ} {b : Coefficients L}

/-- Only almost-everywhere reconstructed rows need polynomial growth in a hybrid population. -/
structure PopulationWindowEvidence (P : Program C M L) (p : Scales) (dead : Set ℕ)
    (b : Coefficients L) (k : ℕ) : Prop where
  moments : PolyMoments (P.pop p k).law
  reconstruction : ∀ᵐ u ∂(P.pop p k).law,
    u = P.embed p dead b k (P.pop p k).θ (pick (P.pos p k) u) (pick (P.deadAt p dead k) u)

/-- Polynomial growth on the reference law suffices for each finite population moment. -/
def AEPolyBounded {k : ℕ} (μ : Measure (Row k)) (f : Row k → ℝ) : Prop :=
  ∃ A : ℝ, 0 ≤ A ∧ ∃ d : ℕ, ∀ᵐ u ∂μ, |f u| ≤ A*(1+‖u‖)^d

lemma PolyBounded.aePolyBounded {μ : Measure (Row k)} {f : Row k → ℝ} (h : PolyBounded f) :
    AEPolyBounded μ f := by
  obtain ⟨A,hA,d,h⟩ := h.exists_nonneg
  exact ⟨A,hA,d,ae_of_all _ h⟩

lemma AEPolyBounded.const_mul {μ : Measure (Row k)} {f : Row k → ℝ}
    (h : AEPolyBounded μ f) (c : ℝ) : AEPolyBounded μ (fun u => c*f u) := by
  obtain ⟨A,hA,d,h⟩ := h
  refine ⟨|c| * A,mul_nonneg (abs_nonneg _) hA,d,?_⟩
  filter_upwards [h] with u hu
  rw [abs_mul,mul_assoc]
  exact mul_le_mul_of_nonneg_left hu (abs_nonneg _)

lemma AEPolyBounded.add {μ : Measure (Row k)} {f g : Row k → ℝ}
    (hf : AEPolyBounded μ f) (hg : AEPolyBounded μ g) : AEPolyBounded μ (fun u => f u+g u) := by
  obtain ⟨A,hA,d,hf⟩ := hf
  obtain ⟨B,hB,e,hg⟩ := hg
  refine ⟨A+B,add_nonneg hA hB,max d e,?_⟩
  filter_upwards [hf,hg] with u hu hv
  have hb : 1 ≤ 1+‖u‖ := le_add_of_nonneg_right (norm_nonneg u)
  exact (abs_add_le _ _).trans ((add_le_add
    (hu.trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hb (le_max_left _ _)) hA))
    (hv.trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hb (le_max_right _ _)) hB))).trans_eq
      (add_mul _ _ _).symm)

lemma AEPolyBounded.sum {μ : Measure (Row k)} {ι : Type*} (S : Finset ι)
    {f : ι → Row k → ℝ} (h : ∀ i ∈ S, AEPolyBounded μ (f i)) :
    AEPolyBounded μ (fun u => ∑ i ∈ S, f i u) := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    simpa only [Finset.sum_empty] using PolyBounded.aePolyBounded (μ := μ) (PolyBounded.const (k := k) 0)
  | @insert i S hi ih =>
    simpa only [Finset.sum_insert hi] using (h i (Finset.mem_insert_self i S)).add
      (ih (fun j hj => h j (Finset.mem_insert_of_mem hj)))

/-- On the population support, an H2(b) observable has all moments at its frozen centre. -/
lemma osc_frozen_ae_poly_of_evidence (h : PopulationWindowEvidence P p dead b k)
    {f : Row k × Row L → ℝ} (hf : P.osc p dead b f) :
    AEPolyBounded (P.pop p k).law (fun u => f (u,(P.pop p k).θ)) := by
  obtain ⟨r,A,d,N,D,hO⟩ := hf.2
  let θ := (P.pop p k).θ
  let B := A*2^d
  let f₀ (u : Row k) := f (u,θ)
  have hA : 0 ≤ A := by
    have hA := hO.growth 0 0 θ (by dsimp only [θ]; simpa using hO.envelope.positive.le)
    exact (abs_nonneg _).trans (by simpa using hA)
  have hB : 0 ≤ B := by dsimp [B]; positivity
  have hbound : ∀ᵐ u ∂(P.pop p k).law, |f₀ u| ≤ B*(1+‖u‖)^d := by
    filter_upwards [h.reconstruction] with u hu
    have hg := hO.growth (pick (P.pos p k) u) (pick (P.deadAt p dead k) u) θ
      (by dsimp only [θ]; simpa using hO.envelope.positive.le)
    rw [← hu] at hg
    refine hg.trans ?_
    calc
      _ ≤ A*(2*(1+‖u‖))^d := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [norm_pick_le_reduced (P.pos p k) u,norm_pick_le_reduced (P.deadAt p dead k) u]) _) hA
      _ = _ := by rw [mul_pow,mul_assoc]
  exact ⟨B,hB,d,hbound⟩

/-- On the population support, an H2(b) observable has all moments at its frozen centre. -/
lemma osc_frozen_moments_of_evidence (h : PopulationWindowEvidence P p dead b k)
    {f : Row k × Row L → ℝ} (hf : P.osc p dead b f) (s : ℕ) :
    Integrable (fun u => |f (u,(P.pop p k).θ)|^s) (P.pop p k).law := by
  obtain ⟨B,hB,d,hbound⟩ := osc_frozen_ae_poly_of_evidence h hf
  have hM := hf.1.comp (measurable_id.prodMk (measurable_const (a := (P.pop p k).θ)))
  have hI := (h.moments (d*s)).const_mul (B^s)
  refine hI.mono' (hM.abs.pow_const _).aestronglyMeasurable ?_
  filter_upwards [hbound] with u hu
  rw [Real.norm_of_nonneg (pow_nonneg (abs_nonneg _) _)]
  exact (pow_le_pow_left₀ (abs_nonneg _) hu s).trans_eq (by rw [mul_pow,← pow_mul])

/-- Read a frozen earlier input using the marginal law at its own instruction. -/
lemma window_inp_memLp_of_freeze (hB : P.jointBorel K) (hk : k ≤ K)
    (hf : ∀ a ≤ k, MemLp (P.freeze p a) 2 (P.pop p a).law) :
    ∀ a, MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law := by
  intro a
  by_cases ha : a ≤ k
  · have hL := hf a ha
    have hMP : MeasurePreserving (GenX.restrRow ha) (P.pop p k).law (P.pop p a).law :=
      ⟨GenX.measurable_restrRow ha,population_window_restrRow hB ha hk⟩
    have hM := (hL.comp_measurePreserving hMP).const_mul (p.σ a)
    have he : inp p.σ (P.freeze p) k a = fun u => p.σ a * P.freeze p a (GenX.restrRow ha u) := by
      funext u
      rw [inp,dite_eq_left ha]
      rfl
    rw [he]
    exact hM
  · have he : inp p.σ (P.freeze p) k a = 0 := by
      funext u
      exact dite_eq_right ha
    rw [he]
    exact MemLp.zero

lemma window_inp_memLp_from_evidence (hB : P.jointBorel K) (hk : k ≤ K)
    (hPop : ∀ j ≤ k, PopulationWindowEvidence P p dead b j)
    (hGate : ∀ j ≤ k, P.osc p dead b (fun x : Row j × Row L => P.gate j x.1 x.2)) :
    ∀ a, MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law := by
  apply window_inp_memLp_of_freeze hB hk
  intro a ha
  have hm : Measurable (P.freeze p a) := (hGate a ha).1.comp (measurable_id.prodMk measurable_const)
  apply (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
  simpa only [Program.freeze,sq_abs] using osc_frozen_moments_of_evidence (hPop a ha) (hGate a ha) 2

/-- Clipping a frozen gate off its population support does not change a population update. -/
lemma scaled_stepLaw_congr_ae (μ : Measure (Row k)) (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (σ γ : ℕ → ℝ) {f g : (a : ℕ) → Row a → ℝ}
    (h : ∀ a, inp σ f k a =ᵐ[μ] inp σ g k a) :
    (μ.prod (gaussianReal 0 1)).map (stepRow mat tr σ f γ μ) =
      (μ.prod (gaussianReal 0 1)).map (stepRow mat tr σ g γ μ) := by
  have hΓ : popGram σ f μ = popGram σ g μ := by
    funext a b
    unfold popGram
    apply integral_congr_ae
    filter_upwards [h a,h b] with u ha hb
    exact congrArg₂ (· * ·) ha hb
  have hkeep (w : Fin (2*M)) : retained mat tr σ f μ w = retained mat tr σ g μ w := by
    unfold retained
    rw [hΓ]
  have hc : cStar mat tr σ f μ = cStar mat tr σ g μ := by
    simp only [cStar,hΓ,hkeep]
  have hi : ∀ᵐ u ∂μ, ∀ a, inp σ f k a u = inp σ g k a u := ae_all_iff.2 h
  have hR : resStar mat tr σ f μ =ᵐ[μ] resStar mat tr σ g μ := by
    filter_upwards [hi] with u hu
    simp only [resStar,hu,hc,hkeep]
  have hq : qStar mat tr σ f μ = qStar mat tr σ g μ := by
    unfold qStar
    exact integral_congr_ae (hR.mono fun u hu => congrArg (· ^ (2 : ℕ)) hu)
  have hd : dStar mat tr σ f γ μ = dStar mat tr σ g γ μ := by
    unfold dStar
    rw [hΓ,hkeep]
    congr 1
    funext a
    rw [integral_congr_ae (hR.mono fun u hu => congrArg (eg u a * ·) hu)]
  have hm : meanStar mat tr σ f γ μ =ᵐ[μ] meanStar mat tr σ g γ μ := by
    filter_upwards [hi] with u hu
    simp only [meanStar,hkeep,hc,hd,hu]
  have hM : MeasurePreserving (Prod.fst : Row k × ℝ → Row k) (μ.prod (gaussianReal 0 1)) μ :=
    measurePreserving_fst
  apply Measure.map_congr
  filter_upwards [hM.quasiMeasurePreserving.ae hm] with x hx
  simp only [stepRow,Function.comp_apply] at hx ⊢
  rw [hx,hq]

/-- The Gaussian moment calculus only needs growth on the current population support. -/
lemma population_moments_step_ae (hB : P.jointBorel K) (hk : k < K)
    (hμ : PolyMoments (P.pop p k).law) {A : ℝ} (hA : 0 ≤ A) {d : ℕ}
    (hm : ∀ᵐ u ∂(P.pop p k).law,
      |meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law u| ≤ A*(1+‖u‖)^d) :
    PolyMoments (P.pop p (k+1)).law := by
  let μ := (P.pop p k).law
  let ν := gaussianReal 0 1
  let s := √(P.pivot p k)
  let T := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
  have hmT : Measurable T := measurable_population_step hB hk
  have hMP : MeasurePreserving (Prod.fst : Row k × ℝ → Row k) (μ.prod ν) μ := measurePreserving_fst
  have hcomp := hMP.quasiMeasurePreserving.ae hm
  intro r
  rw [population_step_law]
  change Integrable (fun u => (1+‖u‖)^r) ((μ.prod ν).map T)
  have hf : Measurable (fun u : Row (k+1) => (1+‖u‖)^r) := by fun_prop
  apply (integrable_map_measure hf.aestronglyMeasurable hmT.aemeasurable).2
  refine Integrable.mono' (((hμ ((d+1)*r)).mul_prod (Limits.integrable_one_add_abs_pow r 1)).const_mul
    ((1+A+s)^r)) ((hf.comp hmT).aestronglyMeasurable) ?_
  filter_upwards [hcomp] with x hx
  rw [Function.comp_apply,Real.norm_eq_abs,abs_of_nonneg (by positivity),pow_mul,← mul_pow,← mul_pow,← mul_assoc]
  change (1 + ‖Fin.snoc (α := fun _ => ℝ) x.1 (meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ x.1 + s*x.2)‖)^r ≤ _
  have hlocal :
      1 + ‖Fin.snoc (α := fun _ => ℝ) x.1 (meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ x.1 + s*x.2)‖ ≤
        (1+A+s)*(1+‖x.1‖)^(d+1)*(1+|x.2|) := by
    let a := meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ x.1
    let m (u : Row k) := if u = x.1 then a else 0
    have hb (u : Row k) : |m u| ≤ A*(1+‖u‖)^d := by
      by_cases h : u = x.1
      · subst u
        simpa [m,a] using hx
      · simp only [m,if_neg h,abs_zero]
        exact mul_nonneg hA (pow_nonneg (by positivity) _)
    simpa [m,a] using one_add_norm_snoc_le hA (Real.sqrt_nonneg _) hb x.1 x.2
  exact pow_le_pow_left₀ (by positivity) hlocal r

/-- Earlier gate growth on its own reference support lifts through population marginals. -/
lemma ae_poly_window_inp (hB : P.jointBorel K) (hk : k ≤ K)
    (hPop : ∀ j ≤ k, PopulationWindowEvidence P p dead b j)
    (hGate : ∀ j ≤ k, P.osc p dead b (fun x : Row j × Row L => P.gate j x.1 x.2)) :
    ∀ a, AEPolyBounded (P.pop p k).law (inp p.σ (P.freeze p) k a) := by
  intro a
  by_cases ha : a ≤ k
  · obtain ⟨B,hB',d,h⟩ := osc_frozen_ae_poly_of_evidence (hPop a ha) (hGate a ha)
    have hm : MeasurePreserving (GenX.restrRow ha) (P.pop p k).law (P.pop p a).law :=
      ⟨GenX.measurable_restrRow ha,population_window_restrRow hB ha hk⟩
    have hUp : AEPolyBounded (P.pop p k).law (fun u => P.freeze p a (GenX.restrRow ha u)) := by
      refine ⟨B,hB',d,?_⟩
      filter_upwards [hm.quasiMeasurePreserving.ae h] with u hu
      have hnorm : ‖GenX.restrRow ha u‖ ≤ ‖u‖ :=
        (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun _ => norm_le_pi_norm u _
      exact hu.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hB')
    have he : inp p.σ (P.freeze p) k a = fun u => p.σ a * P.freeze p a (GenX.restrRow ha u) := by
      funext u
      rw [inp,dite_eq_left ha]
      rfl
    rw [he]
    exact hUp.const_mul (p.σ a)
  · have he : inp p.σ (P.freeze p) k a = 0 := by
      funext u
      exact dite_eq_right ha
    rw [he]
    exact PolyBounded.aePolyBounded (PolyBounded.const (k := k) 0)

/-- The population drift is a finite linear combination of earlier rows and frozen inputs. -/
lemma ae_poly_window_mean (hB : P.jointBorel K) (hk : k ≤ K)
    (hPop : ∀ j ≤ k, PopulationWindowEvidence P p dead b j)
    (hGate : ∀ j ≤ k, P.osc p dead b (fun x : Row j × Row L => P.gate j x.1 x.2)) :
    AEPolyBounded (P.pop p k).law (meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law) := by
  unfold meanStar
  apply AEPolyBounded.add
  · exact AEPolyBounded.sum _ (fun j _ => (PolyBounded.aePolyBounded (polyBounded_eg j)).const_mul _)
  · exact AEPolyBounded.sum _ (fun j _ => (ae_poly_window_inp hB hk hPop hGate j).const_mul _)

/-- Earlier exact coefficients at their reference centres determine the hybrid centre embedding. -/
lemma hybrid_window_embed_at_center (hc : P.toProgram.Causal b K) (hk : k ≤ K)
    (h : ∀ j < k, P.pivot p j = 0 → j ∉ dead →
      ∀ a ∈ P.keep p j (cls P.mat P.tr j), b j (P.pop p j).θ a = P.coef p j a)
    (u : Row (Fintype.card ↑(P.pos p k))) :
    P.embed p dead b k (P.pop p k).θ u (P.surrogate p dead k u) = P.frozenEmbed p k u := by
  funext i
  by_cases hp : i ∈ P.pos p k
  · simp only [Program.embed,Program.frozenEmbed,hp,ite_true]
  · have hz : P.pivot p i = 0 := le_antisymm
      (le_of_not_gt fun hh => hp (Finset.mem_filter.2 ⟨Finset.mem_univ _,hh⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have he : i ∉ P.deadAt p (∅ : Set ℕ) k := by simp [Program.deadAt]
    by_cases hd : i.val ∈ dead
    · have hi : i ∈ P.deadAt p dead k := by simp [Program.deadAt,hz,hd]
      simp only [Program.frozenEmbed,Program.embed,hp,hi,he,ite_false,ite_true]
      exact surrogate_picked_coordinate dead u i hi
    · have hi : i ∉ P.deadAt p dead k := by simp [Program.deadAt,hd]
      simp only [Program.frozenEmbed,Program.embed,hp,hi,he,ite_false]
      have hclip : b i (P.pop p k).θ = b i (P.pop p i.val).θ := hc i (i.isLt.trans_le hk) _ _
        (fun j hj => windowPopulation_slot_preserved p i.isLt.le j hj)
      exact Finset.sum_congr rfl fun a ha => by rw [hclip,h i i.isLt hz hd a ha]

/-- Hybrid population coefficients at a live zero step are its regression coefficients. -/
lemma hybrid_window_center_coefficient (hB : P.jointBorel K) (h : ExactCore P p K dead b)
    (hk : k < K) (hz : P.pivot p k = 0) (hd : k ∉ dead)
    (hL : ∀ j ≤ k, ∀ a, MemLp (inp p.σ (P.freeze p) j a) 2 (P.pop p j).law)
    (hPrev : ∀ j < k, P.pivot p j = 0 → j ∉ dead →
      ∀ a ∈ P.keep p j (cls P.mat P.tr j), b j (P.pop p j).θ a = P.coef p j a) :
    ∀ a ∈ P.keep p k (cls P.mat P.tr k), b k (P.pop p k).θ a = P.coef p k a := by
  let μ := (P.pop p k).law
  let t := (P.pop p k).θ
  let J := P.keep p k (cls P.mat P.tr k)
  obtain ⟨r,hr,N,hNm,hN,hSpan,hex⟩ := h.exact k hk hz hd
  obtain ⟨σ,hσ,hScale⟩ := hSpan
  have hF (a : ℕ) : Measurable (inp p.σ (P.freeze p) k a) := by
    unfold inp
    split_ifs with ha
    · exact ((hB.1.1 a (ha.trans_lt hk)).comp
        ((GenX.measurable_restrRow ha).prodMk measurable_const)).const_mul _
    · exact measurable_const
  have hRel : ∀ᵐ u ∂μ, inp p.σ (P.freeze p) k k u =
      ∑ j ∈ J, b k t j * inp p.σ (P.freeze p) k j u := by
    have hBk : P.jointBorel k := ⟨⟨fun a ha => hB.1.1 a (ha.trans hk),hB.1.2⟩,hB.2⟩
    have hPush := scaled_reduced_frozen_pushforward_of_memLp (P := P) (p := p) (k := k)
      hBk (fun j hj => hL j hj.le) le_rfl
    change ∀ᵐ u ∂(P.pop p k).law, _
    rw [← hPush]
    have hMe : MeasurableSet {u | inp p.σ (P.freeze p) k k u =
        ∑ j ∈ J, b k t j * inp p.σ (P.freeze p) k j u} :=
      measurableSet_eq_fun (hF k) (Finset.measurable_sum _ fun a _ => (hF a).const_mul _)
    apply (ae_map_iff (p := fun u => u ∈ {u | inp p.σ (P.freeze p) k k u =
        ∑ j ∈ J, b k t j * inp p.σ (P.freeze p) k j u}) measurable_frozenEmbed.aemeasurable hMe).2
    have hn : ∀ᵐ u ∂(P.reducedLaw p k), u ∉ N :=
      ae_iff.2 (by simpa only [not_not,Set.setOf_mem_eq] using hN)
    filter_upwards [hn] with u hu
    let w := P.frozenEmbed p k u
    have he := hex u hu (P.surrogate p dead k u) t (by simpa [t] using hr.le)
    rw [hybrid_window_embed_at_center h.causal hk.le hPrev] at he
    change inp p.σ (P.freeze p) k k w = ∑ j ∈ J, b k t j * inp p.σ (P.freeze p) k j w
    rw [frozen_window_inputAt p le_rfl]
    have hRestr : GenX.restrRow (le_rfl : k ≤ k) w = w := rfl
    rw [hRestr,he,Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro a ha
    have hA := (mem_retained_iff.1 ha).1.le
    have hsc : p.σ a = p.σ k := by rw [congrFun hScale a,congrFun hScale k,(mem_retained_iff.1 ha).2.1]
    rw [frozen_window_inputAt p hA,dite_eq_left hA,hsc]
    ring
  exact exact_coefficients_of_ae μ J subset_rfl (hL k le_rfl) (fun j => b k t j) hRel

/-- Reading any set of zero coordinates from the canonical embedding gives its surrogate. -/
lemma frozenEmbed_dead_projection (u : Row (Fintype.card ↑(P.pos p k))) (dead : Set ℕ) :
    pick (P.deadAt p dead k) (P.frozenEmbed p k u) = P.surrogate p dead k u := by
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt p dead k)).symm i
  have hz : P.pivot p a.val = 0 := (Finset.mem_filter.1 a.property).2.1
  have hp : a.val ∉ P.pos p k := by simp [Program.pos,hz]
  have he : a.val ∉ P.deadAt p (∅ : Set ℕ) k := by simp [Program.deadAt]
  change P.frozenEmbed p k u a.val = _
  simp only [Program.frozenEmbed,Program.embed,hp,he,ite_false]
  have hEq := surrogate_picked_coordinate (P := P) (p := p) dead u a.val a.property
  rw [show picked (P.deadAt p dead k) (P.surrogate p dead k u) a.val =
      P.surrogate p dead k u i by simp [picked,a.val.isLt,a.property,a]] at hEq
  exact hEq.symm

/-- Hybrid population evidence and reference coefficients are obtained together: each gate
    is controlled only on the previously reconstructed population support. -/
lemma hybrid_population_window_data (h : Valid P p (.hybrid dead b) K) :
    ∀ k ≤ K, PopulationWindowEvidence P p dead b k ∧
      (k < K → (∀ a, MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law) ∧
        (P.pivot p k = 0 → k ∉ dead → ∀ a ∈ P.keep p k (cls P.mat P.tr k),
          b k (P.pop p k).θ a = P.coef p k a)) := by
  have hB := valid_jointBorel h
  have hG (j : ℕ) (hj : j < K) := h.2.1 j hj
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro hk
    have hMem (j : ℕ) (hj : j < k) := ((ih j hj (hj.trans_le hk).le).2 (hj.trans_le hk)).1
    have hCoef (j : ℕ) (hj : j < k) := ((ih j hj (hj.trans_le hk).le).2 (hj.trans_le hk)).2
    have hμ : PolyMoments (P.pop p k).law := by
      cases k with
      | zero =>
        intro a
        change Integrable (fun u : Row 0 => (1+‖u‖)^a) (Measure.dirac (Fin.elim0 : Row 0))
        have he : (fun u : Row 0 => (1+‖u‖)^a) = fun _ => (1 : ℝ) := by
          funext u
          rw [Subsingleton.elim u 0,norm_zero,add_zero,one_pow]
        rw [he]
        exact integrable_const 1
      | succ k =>
        have h₀ (j : ℕ) (hj : j ≤ k) : PopulationWindowEvidence P p dead b j :=
          (ih j (Nat.lt_succ_of_le hj) (hj.trans (Nat.le_of_succ_le hk))).1
        have hk' : k < K := hk
        obtain ⟨A,hA,d,hm⟩ := ae_poly_window_mean hB hk'.le h₀ (fun j hj => hG j (hj.trans_lt hk'))
        exact population_moments_step_ae hB hk' (h₀ k le_rfl).moments hA hm
    have he : PopulationWindowEvidence P p dead b k := by
      refine ⟨hμ,?_⟩
      have hBk : P.jointBorel k := ⟨⟨fun a ha => hB.1.1 a (ha.trans_le hk),hB.1.2⟩,hB.2⟩
      filter_upwards [scaled_population_frozen_ae_of_memLp hBk hMem le_rfl] with u hu
      change P.frozenEmbed p k (pick (P.pos p k) u) = u at hu
      have hd : pick (P.deadAt p dead k) u = P.surrogate p dead k (pick (P.pos p k) u) := by
        conv_lhs => rw [← hu]
        exact frozenEmbed_dead_projection _ _
      rw [hd,hybrid_window_embed_at_center h.1.causal hk hCoef]
      exact hu.symm
    refine ⟨he,fun hk' => ?_⟩
    have hAll (j : ℕ) (hj : j ≤ k) : PopulationWindowEvidence P p dead b j := by
      rcases hj.lt_or_eq with hj' | rfl
      · exact (ih j hj' (hj'.le.trans hk)).1
      · exact he
    have hMem' := window_inp_memLp_from_evidence hB hk hAll (fun j hj => hG j (hj.trans_lt hk'))
    refine ⟨hMem',fun hz hd => ?_⟩
    apply hybrid_window_center_coefficient hB h.1 hk' hz hd _ hCoef
    intro j hj
    rcases hj.lt_or_eq with hj' | rfl
    · exact hMem j hj'
    · exact hMem'

/-- The two policies provide population polynomial moments without requiring full-row growth
    away from the hybrid reconstruction. -/
lemma valid_polynomial_population {q : StagePolicy L} (h : Valid P p q K) (hk : k ≤ K) :
    PolyMoments (P.pop p k).law := by
  cases q with
  | restricted =>
    exact polynomial_population (valid_jointBorel (q := .restricted) h)
      (fun j hj => restricted_frozen_growth h hj) hk
  | hybrid dead b => exact (hybrid_population_window_data h k hk).1.moments

lemma valid_population_inp_memLp {q : StagePolicy L} (h : Valid P p q K) (hk : k < K) :
    ∀ a, MemLp (inp p.σ (P.freeze p) k a) 2 (P.pop p k).law := by
  cases q with
  | restricted =>
    exact population_inp_memLp (valid_jointBorel (q := .restricted) h)
      (fun j hj => restricted_frozen_growth h hj) hk
  | hybrid dead b => exact ((hybrid_population_window_data h k hk.le).2 hk).1

lemma valid_reduced_moments {q : StagePolicy L} (h : Valid P p q K) (hk : k ≤ K) :
    PolyMoments (P.reducedLaw p k) := by
  intro s
  unfold Program.reducedLaw
  have hP : Measurable (pick (P.pos p k)) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  apply (integrable_map_measure (by fun_prop) hP.aemeasurable).2
  refine ((valid_polynomial_population h hk) s).mono' (by fun_prop) (ae_of_all _ fun u => ?_)
  change ‖(1+‖pick (P.pos p k) u‖)^s‖ ≤ _
  rw [Real.norm_of_nonneg (by positivity)]
  exact pow_le_pow_left₀ (by positivity) (by linarith [norm_pick_le_reduced (P.pos p k) u]) _

end TensorEngine.BorelFeedback.VarDim
