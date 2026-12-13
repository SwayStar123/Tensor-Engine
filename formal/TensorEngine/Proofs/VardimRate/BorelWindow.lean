/- The moment-free padded program as a family with no scalar registers. -/
import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledStep
import TensorEngine.Proofs.Programs.Measurable.Square
import TensorEngine.Proofs.Programs.Measurable.Invariant
import TensorEngine.Proofs.VardimRate.BorelLimit

open MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable BorelFeedback.VarDim

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {S : Spec C} {T : ℕ}
  {tr : ℕ → Bool} {σc : Fin (2 * S.M) → ℝ} {θ : ℕ → ℝ} {F : Filter (PosProfile C)}

private def windowProgram (S : Spec C) (tr : ℕ → Bool) (T : ℕ) : Program C S.M 0 where
  toProgram := rowProgram S.mat tr 1 (rowGate S T)
  source := S.source
  target := S.target
  momentClass := Fin.elim0

private lemma window_limits (hσ : ∀ c, 0 < σc c) (hL : WeightLimits S tr σc θ F) (k : ℕ) :
    ActiveLimits (windowProgram S tr T) .source ⟨fun a => σc (cls S.mat tr a), θ⟩ F k := by
  refine ⟨fun _ _ => hσ _, fun _ _ _ _ h => congrArg σc h, ?_, ?_⟩
  · intro a _
    refine (hL.gram a).congr fun z => ?_
    rw [sq, padScale_mul_div (fun c => (hσ c).ne') z.2 rfl, classWin_cls, classMat_cls, ← sq]
    rfl
  · intro a _ j hj he
    change cls S.mat tr j = oppClass S.mat tr a at he
    have hm := (classMat_cls S tr a).trans (classMat_opp S tr a).symm
    refine (hL.dscale a ⟨j,hj,he⟩).congr fun z => ?_
    rw [padScale_mul_div (fun c => (hσ c).ne') z.2 hm, classWin_cls, classMat_cls]
    change _ = _ / (√(z.1 (S.source (S.mat a)) : ℝ) * √(z.1 (S.source (S.mat j)) : ℝ) *
      σc (cls S.mat tr a) * σc (cls S.mat tr j))
    rw [(cls_eq_opp_iff S.mat tr).1 he |>.1, he, Real.mul_self_sqrt (Nat.cast_nonneg _), mul_assoc]
    rfl

/-- Agreement of padded queries needs only the scheduled orientations, even past the horizon. -/
private lemma window_resampling (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T)
    (hg : ∀ a u t, (windowProgram S tr T).gate a u t = rowGate S T a u)
    (z : PosProfile C) (k : ℕ) :
    (fun E : Fin (Width z) → Fin k → ℝ => (windowProgram S tr T).resampled .source z E) =
      GenX.resGen S.mat tr (paddedInput S T z.1) k := by
  let Q := windowProgram S tr T
  apply resampling_of_xin_eq S.mat tr (Q.paddedWith .source z (fun _ => none))
    (paddedInput S T z.1) k (Width z) k le_rfl
  intro i _ G
  funext a j
  unfold GenX.xin
  split_ifs with ha
  · dsimp only
    rw [paddedInput_momentFree S P.momentFree, Program.paddedWith, hg]
    by_cases h : a < T
    · have hI : Q.inputClass a = S.inputClass a := by
        change (if tr a then S.target (S.mat a) else S.source (S.mat a)) = _
        rw [htr a h]
        rfl
      rw [hI, Real.sqrt_div (Nat.cast_nonneg _)]
      rfl
    · simp [rowGate,h]
  · rfl

/-- Transfer a class observable back to the design's unmasked, resampled rows. -/
lemma vardim_window_rate (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T)
    (hσ : ∀ c, 0 < σc c) (hL : WeightLimits S tr σc θ F)
    {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hm : Measurable f) (c : C)
    (ha : (vardimDesign htr P (fun i => (hσ i).ne') hL).Adm c f)
    (hg : ((∀ a, PolyBounded (rowGate S T a)) ∧ PolyBounded f) ∨
      (tr = (fun _ => false) ∧ σc = 1 ∧ θ = 1 ∧ (∀ a, Controlled (rowGate S T a)) ∧ Controlled f)) :
    ∀ ε > (0 : ℝ), Rate.FilterRate F (fun z => minDim z.1) fun z =>
      Limits.weightLaw (outerWidth z.1) k
        (devEvent (vardimDesign htr P (fun i => (hσ i).ne') hL) k z c f ε) := by
  let D := vardimDesign htr P (fun i => (hσ i).ne') hL
  let Q := windowProgram S tr T
  let p : Scales := ⟨fun a => σc (cls S.mat tr a),θ⟩
  have hw (a : ℕ) : D.oOut a = Q.outputClass a := classWin_opp S tr a
  have hgate (a : ℕ) (u : Fin a → ℝ) (t) : Q.gate a u t = rowGate S T a u := by
    change 1 * rowGate S T a (Q.mask (Q.inputClass a) u) = _
    rw [one_mul]
    apply D.reads
    intro j hj
    exact if_pos ((hw j).symm.trans (hj.trans (classWin_cls S tr a)))
  have hmask (u : Fin k → ℝ) : f (Q.mask c u) = f u :=
    ha _ _ fun j hj => if_pos ((hw j).symm.trans hj)
  have hM (a : ℕ) (_ : a < k) : Measurable (fun u => Q.gate a u 0) := by
    simp only [hgate]
    exact measurable_rowGate S P a
  let g := fun x : (Fin k → ℝ) × (Fin 0 → ℝ) => f x.1
  have htest : Q.classTest c g = g := funext fun x => hmask x.1
  have hl : ActiveLimits Q .source p F k := window_limits hσ hL k
  have hr : ∃ dead b, FamilyTerminalRows (P := Q) (v := .source) (p := p) (WindowFamily.fixed F) (.hybrid dead b) c g := by
    rcases hg with ⟨hφ,hf⟩ | ⟨he,hσ',hθ,hφ,hf⟩
    · have hC := moment_free_constant Q p hM (fun a _ => by simpa only [hgate] using hφ a)
        ⟨σc,fun a => (hσ a).ne',rfl⟩
      have ht : BorelFeedback.H1 (Q.pop p k).law (Q.pop p k).θ (Q.classTest c g) := by
        rw [htest]
        exact BorelFeedback.h1_parameterFree hm hf _ _
      obtain ⟨dead,b,hCore,hi,hf'⟩ := comp_to_hybrid (constant_to_exact hC ht)
      have hv : Valid Q p (.hybrid dead b) k := ⟨hCore,hi⟩
      exact ⟨dead,b,family_window_transfer (D := WindowFamily.fixed F) (rateClosed_profile F) hv le_rfl
        (active_prefix_induction hv hl k le_rfl) c hf'⟩
    · have hp : p = unitScales := by simp [p,hσ',hθ,unitScales,Pi.one_def]
      rw [hp] at hl ⊢
      have ho : BorelFeedback.VarDim.OneOrientation Q k := fun a _ b _ _ => congrFun he a |>.trans (congrFun he b).symm
      have hc := moment_free_controlled Q ho hM (fun a _ => by simpa only [hgate] using hφ a)
      let b : BorelFeedback.Coefficients 0 := fun j _ => Q.coef unitScales j
      have ht : CtrlTest Q b (Q.classTest c g) := by
        rw [htest]
        exact ctrl_parameter_free Q hm hf
      have hs : InvariantFor Q .source unitScales F ctrlGrowth (ctrlPolicy b) k :=
        active_prefix_of_steps active_empty (fun _ hk => hc.step hl hk) k le_rfl
      exact ⟨∅,b,hc.terminal (D := WindowFamily.fixed F) (rateClosed_profile F) le_rfl hs c ht⟩
  obtain ⟨dead,b,hr⟩ := hr
  have hpop : (Q.pop p k).law = limLaw S.mat tr p.σ (rowGate S T) θ k :=
    pop_law_of_frozen Q p _ (fun j _ => funext fun u => (hgate j u _).symm)
  have hres (z : PosProfile C) (E : Fin (Width z) → Fin k → ℝ) :
      Q.resampled .source z E = GenX.resGen S.mat tr (paddedInput S T z.1) k E :=
    congrFun (window_resampling htr P hgate z k) E
  intro ε hε
  have ht := hr ε hε
  change resRate F (fun z => Set.univ ∩ {E | ε ≤
    |winAvg (z.1 c) (fun i => f (Q.mask c (Q.resampled .source z E i))) -
      ∫ u, f (Q.mask c u) ∂(Q.pop p k).law|}) at ht
  simp only [Set.univ_inter,hmask,hres,hpop] at ht
  exact ht

lemma vardim_poly_rates (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T)
    (hσ : ∀ c, 0 < σc c) (hL : WeightLimits S tr σc θ F) (hg : ∀ a, PolyBounded (rowGate S T a)) :
    (vardimDesign htr P (fun i => (hσ i).ne') hL).polyRates :=
  fun _ _ hm hf c ha => vardim_window_rate htr P hσ hL hm c ha (.inl ⟨hg,hf⟩)

/-- Transfer a resampled window estimate to the rectangular execution law. -/
theorem vardimDesign_rate (htr : ∀ k < T, tr k = S.tr k) (P : MeasProgram S T) {σc : Fin (2 * S.M) → ℝ}
    (hσ : ∀ c, 0 < σc c) {θ : ℕ → ℝ} {F : Filter (PosProfile C)} (hL : WeightLimits S tr σc θ F)
    (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψm : Measurable ψ)
    (hg : ((∀ a, PolyBounded (rowGate S T a)) ∧ PolyBounded (classTest S c ψ)) ∨
      (tr = (fun _ => false) ∧ σc = 1 ∧ θ = 1 ∧ (∀ a, Controlled (rowGate S T a)) ∧ Controlled (classTest S c ψ)))
    {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0∞, K ≠ ∞ ∧ ∀ᶠ z in F, law S z.1 {W | ε ≤ |empiricalAverage S z.1 (execute S z.1 W T) c ψ -
      ∫ u, classTest S c ψ u ∂limLaw S.mat tr (fun a => σc (cls S.mat tr a)) (rowGate S T) θ T|}
        ≤ K / (minDim z.1 : ℝ≥0∞) ^ s := by
  set a := ∫ u, classTest S c ψ u ∂limLaw S.mat tr (fun a => σc (cls S.mat tr a)) (rowGate S T) θ T
  obtain ⟨K, hK, h⟩ := vardim_window_rate htr P hσ hL (measurable_classTest S c hψm) c
    (adm_classTest htr P (fun i => (hσ i).ne') hL c ψ) hg ε hε s
  refine ⟨K, hK, h.mono fun ⟨n, hn⟩ hz => le_of_eq_of_le ?_ hz⟩
  exact executed_tail_eq_resampled P c hψm htr n hn a ε

end TensorEngine.VardimReal.Forward
