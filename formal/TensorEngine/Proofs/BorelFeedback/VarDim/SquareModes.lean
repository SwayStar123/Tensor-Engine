import TensorEngine.Proofs.BorelFeedback.ModeGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.RatioModes
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareTests
import TensorEngine.Proofs.ProgramsModes.Measurable

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward ProgramsModes

universe u

variable {M L K : ℕ} (P : BorelFeedback.Program M L) {c : Coefficients L}

private lemma eventually_width {p : ℕ → Prop} (h : ∀ᶠ j in atTop, p (Width (sequence j))) :
    ∀ᶠ n in atTop, p n := by
  obtain ⟨N,hN⟩ := eventually_atTop.1 h
  refine eventually_atTop.2 ⟨N+1,fun n hn => ?_⟩
  have he : Width (sequence (n-1)) = n := by rw [sequence_width]; omega
  exact he ▸ hN (n-1) (by omega)

private lemma all_width {p : ℕ → Prop} (n : ℕ) (hn : 0 < n)
    (h : ∀ j, p (Width (sequence j))) : p n := by
  have he : Width (sequence (n-1)) = n := by rw [sequence_width]; omega
  exact he ▸ h (n-1)

private lemma marginal {bounded : Bool} (h : BorelFeedback.HybridHyp P K ∅ c)
    (hg : bounded = false → GlobalProgram P K)
    {g : Row (K+L) → ℝ} (ht : g ∈ ModeTests P c K bounded) :
    MarginalModes (squareInstance P) .source () (fun x => g (Fin.append x.1 x.2))
      atTop sequence (fun _ => unitScales) := by
  let f (x : Row K × Row L) := g (Fin.append x.1 x.2)
  have he : ExactHyp (squareInstance P) ((squareInstance P).balanced 1) K () f := by
    rw [square_balanced]
    exact square_exact_hyp P h (ht.1.comp (Fin.continuous_append K L).measurable) ht.2.2
  have hm := vardim_feedback_ratio_modes.{0} _ _ _ (ρ := 1) (fun _ => one_pos) he
    sequence sequenceWidth sequence_ratio sequence_tendsto
  rw [square_balanced] at hm
  cases bounded
  · apply hm.2.2.2.1 (square_global_program P (hg rfl))
    have hpoly : PolyBounded g := ht.2.1
    simpa only [GlobalPoly,f,Fin.append_castAdd_natAdd] using hpoly
  · obtain ⟨B,hB⟩ := ht.2.1
    exact hm.2.1 ⟨B,fun x => hB _⟩

lemma square_row_modes (h : BorelFeedback.HybridHyp P K ∅ c)
    (hp : IsProbabilityMeasure (P.pop K).law) (he : AugmentedExchangeable P K)
    (bounded : Bool) (hg : bounded = false → GlobalProgram P K) :
    (P.modeModel K hp).Modes.{u} (ModeTests P c K bounded) := by
  let D := P.modeModel K hp
  have hs : D.SymmetricRows (ModeTests P c K bounded) := by
    refine ⟨packed_rows_measurable h.standing hp,packed_limit_measurable hp,?_,
      packed_exchangeable h.standing hp he⟩
    intro g ht
    have hpoly : PolyBounded g := by
      cases bounded
      · exact ht.2.1
      · obtain ⟨B,hB⟩ := ht.2.1
        exact ⟨B,0,fun x => by simpa using hB x⟩
    obtain ⟨B,p,hB⟩ := hpoly
    exact ((packed_limit_moments h.standing hp p).const_mul B).mono'
      (ht.1.comp (packed_limit_measurable hp)).aestronglyMeasurable
      (ae_of_all _ fun u => (Real.norm_eq_abs _).trans_le (hB _))
  apply D.modes_of_estimates (packed_test_class h bounded) tendsto_id hs
  · intro g ht n i
    have hi := (marginal P h hg ht).2.1
    revert i
    by_cases hn : 0 < n
    · refine all_width (p := fun m => ∀ i, Integrable (fun W => g (D.row m W i)) (D.law m)) n hn ?_
      intro j i
      have hh := hi j i (by rw [square_active_width]; exact i.isLt)
      simpa only [Program.observe,Program.parameters,square_mask,square_run_same,square_scalars,D,
        BorelFeedback.Program.modeModel,BorelFeedback.Program.augmented] using hh
    · exact fun i => (hn (Nat.zero_lt_of_lt i.isLt)).elim
  · intro g ht r hr
    have hr' : 1 ≤ (r : ℝ) := by exact_mod_cast hr
    have hm := (marginal P h hg ht).1 r hr'
    let f (x : Row K × Row L) := g (Fin.append x.1 x.2)
    have hAvg (j : ℕ) (W : Draw M (sequence j)) :
        (squareInstance P).average .source (sequence j) () f W =
          D.average g (Width (sequence j)) W :=
      (square_track_same P _ f W).1.trans (packed_average_eq_stat hp g _ W).symm
    have hC : (squareInstance P).realLimit unitScales () f = D.expectation g := by
      simp only [Program.realLimit,square_mask,square_population,RowModel.expectation,
        D,BorelFeedback.Program.modeModel,f]
    change (∀ᶠ j in atTop, Integrable (fun W =>
      |(squareInstance P).average .source (sequence j) () f W -
        (squareInstance P).realLimit unitScales () f|^(r : ℝ)) _) ∧
      Tendsto (fun j => ∫ W, |(squareInstance P).average .source (sequence j) () f W -
        (squareInstance P).realLimit unitScales () f|^(r : ℝ) ∂matsLaw M (Width (sequence j))) atTop (𝓝 0) at hm
    simp only [hAvg,hC,Real.rpow_natCast] at hm
    refine ⟨eventually_width (p := fun m => Integrable
      (fun W => |D.average g m W - D.expectation g|^r) (D.law m)) hm.1,?_⟩
    apply (tendsto_add_atTop_iff_nat 1).1
    exact hm.2.congr fun j => congrArg (fun m => ∫ W, |D.average g m W - D.expectation g|^r ∂D.law m)
      (sequence_width j)
  · intro g ht ε hε
    let f (x : Row K × Row L) := g (Fin.append x.1 x.2)
    have hr := ((square_exact_from_active.{0} P h
      f (ht.1.comp (Fin.continuous_append K L).measurable) ht.2.2).1 ε hε).invSqRate
    rw [show (P.modeModel K hp).expectation g = P.center f from rfl]
    simp only [D,packed_average_eq_stat]
    simpa only [BorelFeedback.Program.badRate,Set.univ_inter,Set.preimage_ofPred_eq,
      f,BorelFeedback.Program.modeModel] using hr

lemma square_setwise (h : BorelFeedback.ConstantHyp P K) : SetwiseRows P K := by
  intro N hN ε hε
  have hc : ConstantHyp (squareInstance P) ((squareInstance P).balanced 1) K := by
    rw [square_balanced]
    exact (square_constant P h.standing).2 h
  have hr := ratio_setwise_rows (squareInstance P) () (ρ := 1) (fun _ => one_pos) hc
    sequence sequenceWidth sequence_ratio sequence_tendsto N hN ε hε
  have hμ : (squareInstance P).classLaw ((squareInstance P).balanced 1) K () = (P.pop K).law := by
    rw [Program.classLaw,square_balanced,square_population,
      show (squareInstance P).mask (k := K) () = id from funext (square_mask P),Measure.map_id]
  apply eventually_width
  filter_upwards [hr] with j hj i
  simpa only [Program.observe,square_mask,square_run_same,hμ] using
    hj i (by rw [square_active_width]; exact i.isLt)

lemma square_poly_moments (h : BorelFeedback.HybridHyp P K ∅ c) (hg : GlobalProgram P K)
    (hp : IsProbabilityMeasure (P.pop K).law) (p : ℕ) :
    (P.modeModel K hp).PolyRowMoments p := by
  let Q := squareInstance P
  let D := P.modeModel K hp
  have hB := valid_jointBorel ((square_valid P h.standing (.hybrid ∅ c)).2 h)
  have hG := square_global_program P hg
  have hE : EnvelopeMoments Q .source () (K := K) sequence := by
    let F : Row K × Row L → ℝ := fun _ => 0
    have he : ExactHyp Q (Q.balanced 1) K () F := by
      rw [square_balanced]
      exact square_exact_hyp P h measurable_const (h1_const _ _ 0)
    exact (vardim_feedback_ratio_modes.{0} Q () F (ρ := 1) (fun _ => one_pos) he
      sequence sequenceWidth sequence_ratio sequence_tendsto).2.2.1 hG ()
  let g (x : Row (K+L)) := (1+‖x‖)^p
  let f (x : Row K × Row L) := g (Fin.append x.1 x.2)
  have hm : Measurable g := by unfold g; fun_prop
  have hpoly : GlobalPoly f := by
    have hg : PolyBounded g := ⟨1,p,fun x => by
      unfold g
      rw [abs_of_nonneg (by positivity),one_mul]⟩
    simpa only [GlobalPoly,f,Fin.append_castAdd_natAdd] using hg
  have hmf : Measurable (Q.classTest () f) := by
    rw [square_classTest]
    exact hm.comp (Fin.continuous_append K L).measurable
  constructor
  · intro n
    by_cases hn : 0 < n
    · refine all_width (p := fun m => ∀ i, Integrable (fun W => g (D.row m W i)) (D.law m)) n hn ?_
      intro j i
      let l : Fin ((sequence j).1 ()) := ⟨i.val,by rw [square_active_width]; exact i.isLt⟩
      have hh := polynomial_active_row_integrable (v := .source) hB hG hpoly hmf (sequence j) l
      rw [show Fin.castLE (le_outerWidth (sequence j).1 ()) l = i from Fin.ext rfl] at hh
      simpa only [Program.observe,Program.parameters,square_mask,square_run_same,square_scalars,
        D,f,g,BorelFeedback.Program.modeModel,BorelFeedback.Program.augmented] using hh
    · exact fun i => (hn (Nat.zero_lt_of_lt i.isLt)).elim
  intro q
  obtain ⟨A,hA⟩ := hE p q
  refine ⟨A,eventually_width (Eventually.of_forall fun j => ?_)⟩
  let N := sequence j
  let E := empiricalEnvelope Q .source () K p N
  let X := D.average g (Width N)
  have hmX : Measurable X :=
    D.measurable_average hm _ (packed_rows_measurable h.standing hp _)
  have hle (W) : 0 ≤ X W ∧ X W ≤ E W := by
    dsimp only [X,E,D,Q]
    rw [packed_average_eq_stat]
    simp only [BorelFeedback.Program.stat,avg,empiricalEnvelope,Program.observe,
      Program.parameters,square_run_same,square_mask,square_active_width,square_scalars,g]
    refine ⟨winAvg_nonneg _ (fun _ => by positivity),winAvg_mono _ fun i _ =>
      pow_le_pow_left₀ (by positivity) ?_ _⟩
    linarith [Programs.norm_append_le (P.run (Width N) K W i) (P.evalScalars (P.run (Width N) K W))]
  have hint : Integrable (fun W => X W ^ q) (D.law (Width N)) :=
    (hA j).1.mono' (hmX.pow_const q).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_of_nonneg (pow_nonneg (hle W).1 _)]
      exact pow_le_pow_left₀ (hle W).1 (hle W).2 q)
  exact ⟨hint,(integral_mono hint (hA j).1
    (fun W => pow_le_pow_left₀ (hle W).1 (hle W).2 q)).trans (hA j).2⟩

end TensorEngine.BorelFeedback.VarDim
