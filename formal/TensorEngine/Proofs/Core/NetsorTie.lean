/- The point-to-network tie (O34): at each LP point `y` respecting the given pins, the network the engine's rules
   describe there (each weight its base constant times n^(σ_y + α_y + its fixed factor)) is `compile`'s program at x* run with its base constants
   moved by `gaugeGain` (`compile_sound`, `CompileSound` at `y`), the program `ub_lift` lifts (`gaugeGain_bwdClass`). -/
import TensorEngine.Proofs.Core.NetsorTermPasses

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Solver TensorEngine.Rules TensorEngine.Core.Cert

variable {c : Cert} {p : Prog}

/-- The move `gaugeGain` is the abc rescaling with draws unscaled (τ = 1) and rates kept (η' = η) in `BwdClass`, the
    class `ub_lift` lifts over, and its model is `CompileSound`'s (`modelAt`). -/
theorem gaugeGain_bwdClass (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) :
    BwdClass μ (fun n => (modelAt c p μ y n).κ) (fun _ => μ.η) (fun _ _ => 1) (gaugeGain c p y) where
  pos n q := Real.rpow_pos_of_pos (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _
  κ _ _ := mul_one _
  η _ _ := by simp

/-- **The forward mask at every LP point.** Scaling the base constants as the compiler does gives
    exactly the product of the marked row's gauge factors, at every draw and width. -/
theorem limitOps_modelAt (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .forward)[i]? = some true)
    (μ : Model) (y : ℕ → ℝ) :
    ∃ g r j, c.ops[i]? = some g ∧
      p.rows.find? (fun row => row.tensor == g.out && !row.backward) = some r ∧
      r.expr.init p.zeroVec = .g j ∧ j < p.forward ∧ ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
      p.val p.zeroVec (modelAt c p μ y n) W g.out false x =
        p.atInit.gainK (gaugeGain c p y n) j * p.val p.zeroVec μ W g.out false x := by
  obtain ⟨-, -, g, r, j, hg, hf, he, hj, -, hh⟩ := limitOps_row hc hi
  refine ⟨g, r, j, hg, hf, he, hj, fun n W x => ?_⟩
  have hv : ∀ (ν : Model) (V : Idx (p.matrices ν) n → ℝ),
      p.val p.zeroVec ν V g.out false x = p.ev p.zeroVec ν V (.g j) x := by
    intro ν V
    rw [Prog.val_forward V _ x hf, ← p.ev_init ν V r.expr, he]
  exact (hv (modelAt c p μ y n) W).trans
    ((Prog.ev_gainK (μ := μ) (compile_wf hc) ((gaugeGain_bwdClass c p μ y).pos n) W j hj hh x).trans
      (congrArg (_ * ·) (hv μ W).symm))

open MeasureTheory TensorEngine.Rate
open scoped ENNReal
open _root_.TensorEngine.Core.Term (Valued)

/-- At the solved point evaluate the actual op term with its rectangular table drawn
    independently of the fixed feature. The table entries are those of `compile_realized`. -/
def tableMean (c : Cert) (p : Prog) (ν : Model) (g : GOp) (t : Valued)
    (n : ℕ) (s : Projection.Sample c p ν n) : ℝ :=
  let μ := Projection.sampled c p ν s
  let W := Projection.draw c p ν n s
  let env := envOf c p (Projection.model c p μ) (solved c) W g t
  (∑ j : Fin n, t.eval env (outCoord c g t j) ^ 2) / n

/-- A marked forward op of the original network, not just the abstract tape.
    Condition on a single example with live projected features and consistent supplied
    layouts. Under independent Gaussian tables its executed mean square has positive limit.
    Transport directly through the packed law: even a nonmeasurable observation needs
    no additional measurability premise for this outer-probability upper bound. -/
theorem limitOps_atInputs (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .forward)[i]? = some true) (d : Inputs.Data) (μ : Model)
    (hl : d.Live c p) (ha : d.Aligned c p μ hl)
    (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {order : ℕ} (hI : RateIdeal I order) :
    let a := (inputCut c).body
    let ν := d.condition c p μ hl
    ∃ g t L, c.ops[i]? = some g ∧ termOf g = some t ∧ 0 < L ∧
      CvI I (Projection.tableLaw a p ν) (tableMean a p ν g t) L := by
  intro a ν
  let m := Projection.model a p ν
  obtain ⟨g, hg, L, hpos, hcv⟩ :=
    limitOps_sound hc hi m hμ (Projection.nonzero a p ν hκ) hI
  obtain ⟨_, _, g', r, _, hg', hr, _⟩ := limitOps_row hc hi
  have hgg : g' = g := Option.some.inj (hg'.symm.trans hg)
  subst g'
  have hrprop := List.find?_some hr
  have hrow : (p.rows.any fun x => x.tensor == g.out && !x.backward) = true :=
    List.any_eq_true.mpr ⟨r, List.mem_of_find?_eq_some hr, hrprop⟩
  have hmem := List.mem_of_getElem? hg
  have hbody : g ∈ a.ops := by
    refine (Inputs.partition c g hmem).resolve_left fun h => ?_
    have he := hrprop
    simp only [Bool.and_eq_true, beq_iff_eq] at he
    exact ((compile_sound hc).separated g h).2 (List.mem_map.mpr ⟨r, List.mem_of_find?_eq_some hr, he.1⟩)
  obtain ⟨t, ht, _⟩ := (compile_width hc).2.2.2 g hmem
  refine ⟨g, t, L, hg, ht, hpos, CvI.congr ?_ (CvI.transport hI.toRateClosed
    (Projection.measurable_draw a p ν) (Projection.pack_law a p ν) hcv)⟩
  intro n s
  apply congrArg (· / (n : ℝ))
  refine Finset.sum_congr rfl fun j _ => ?_
  let sampled := Projection.sampled a p ν s
  let W := Projection.draw a p ν n s
  have hw : WidthSound a p (Projection.model a p sampled) :=
    (compile_realized hc d {μ with table := sampled.table} hl ha).1
  obtain ⟨t', ht', he⟩ := (hw (solved a) n (Nat.zero_lt_of_lt j.isLt) W).1 g hbody j hrow
  obtain rfl : t' = t := Option.some.inj (ht'.symm.trans ht)
  have hval : p.val p.zeroVec (Projection.model a p sampled) W g.out false j =
      t'.eval (envOf a p (Projection.model a p sampled) (solved a) W g t') (outCoord a g t' j) := by
    have hk : (fun q => gaugeGain a p (solved a) n q * (Projection.model a p sampled).κ q) =
        (Projection.model a p sampled).κ := by
      funext q
      simp [gaugeGain]
    unfold modelAt Model.scaleκ Model.rescale at he
    rw [hk] at he
    exact he
  have hv : p.val p.zeroVec (Projection.model a p sampled) W = p.val p.zeroVec m W :=
    Projection.val_table p m (Projection.model a p sampled).table W
  rw [hv] at hval
  exact congrArg (· ^ 2) hval

end TensorEngine.Core.Netsor
