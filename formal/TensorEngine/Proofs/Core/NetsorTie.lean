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

/-- **The forward mask at every LP point.** The producing matrix's law given its
    instruction input needs no pin. Homogeneous chains also have a pointwise product gain. -/
theorem limitOps_modelAt (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .forward)[i]? = some true) :
    ∃ g r, c.ops[i]? = some g ∧
      p.rows.find? (fun row => row.tensor == g.out && !row.backward) = some r ∧
      ∀ j, r.expr.init p.zeroVec = .g j → j < p.forward ∧
      (∀ (μ : Model) (y : ℕ → ℝ), μ.Proved c → ∀ n, p.forwardLaw (modelAt c p μ y n) (fun _ => 1) n j g.out) ∧
      (p.atInit.scales j = true → ∀ (μ : Model) (y : ℕ → ℝ) (n : ℕ)
          (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
        p.val p.zeroVec (modelAt c p μ y n) W g.out false x =
          p.atInit.gainK (gaugeGain c p y n) j * p.val p.zeroVec μ W g.out false x) := by
  obtain ⟨g, r, hg, hf, hm⟩ := limitOps_gauge hc hi
  refine ⟨g, r, hg, hf, fun j he => ?_⟩
  obtain ⟨hj, -, law, -⟩ := hm j he
  refine ⟨hj, fun μ y hμ n =>
    law (modelAt c p μ y n) (Model.Proved.loss hc hμ).1 _ n, fun hh μ y n W x => ?_⟩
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
  obtain ⟨_, _, g', r, hg', hr, _⟩ := limitOps_row hc hi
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

private theorem forward_operands {g : GOp} {r : Row}
    (ht : (p.forwardTies p.atInit c).read g = true)
    (hr : p.rows.find? (fun row => row.tensor == g.out && !row.backward) = some r) :
    ∃ j q x i s f, r.expr.init p.zeroVec = .g j ∧ g.param = some q ∧ g.ins = [x] ∧ p.instrs[j]? = some i ∧
      q ∈ p.mats ∧ i.mat = p.mats.idxOf q ∧ q ∈ p.params ∧ i.scale = p.params.idxOf q ∧
      p.rows.find? (fun row => row.tensor == x && !row.backward) = some s ∧ s.expr = i.input ∧
      (size c g "pin").toOption = some 1 ∧ gaugeForm c q = some f ∧
      Solver.eval f c.lp.at + fixedFactor c g = -1/2 := by
  have hout : p.atInit.findRow g.out false = some {r with expr := r.expr.init p.zeroVec} := by
    simp only [Prog.findRow_false, Prog.atInit, List.find?_map, Function.comp_def, hr, Option.map_some]
  simp only [Prog.forwardTies, hout] at ht
  simp only [paramIndex_eq, indexedGauge_eq, List.getElem?_toArray,
    Prog.findRow_false, Intern.equalRows_eq] at ht
  split at ht
  · rename_i q x _ _ k hq hx hrow
    have he : r.expr.init p.zeroVec = .g k := by
      simpa using (congrArg (fun o => o.map Row.expr) hrow)
    simp only [Option.any_eq_true, Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq,
      decide_eq_true_eq, List.cons.injEq, and_true] at ht
    obtain ⟨i, hi, ⟨⟨⟨⟨hm, em⟩, hp, ep⟩, s, hs, es⟩, hn⟩, f, hf, ef⟩ := ht
    have point : (fun k => c.lp.point[k]?.getD 0) = c.lp.at := by
      funext k
      simp only [Certificate.at, List.getD_eq_getElem?_getD]
    rw [point] at ef
    exact ⟨k, q, x, i, s, f, he, hq, hx, hi, hm, em, hp, ep, hs, congrArg Row.expr es, hn, hf, ef⟩
  · contradiction

private theorem forward_scale {g : GOp} {q : String} {f : Form} (hc : compile c = .ok p)
    (hg : g ∈ c.ops) (hq : g.param = some q) (hp : q ∈ p.params)
    (hf : gaugeForm c q = some f) (he : Solver.eval f c.lp.at + fixedFactor c g = -1/2)
    (μ : Model) (y : ℕ → ℝ) {n : ℕ} (hn : 0 < n) :
    (modelAt c p μ y n).κ (p.params.idxOf q) / Real.sqrt n =
      μ.κ (p.params.idxOf q) * (n : ℝ) ^ (sigmaAt c y q + factorAt c y g) := by
  have hgo : gaugeOf c p (p.params.idxOf q) = f := by
    simp [gaugeOf, List.getElem?_idxOf hp, hf]
  have hfind := find?_param (by simpa [sharedParam] using (compile_spec hc).2.2.1) hg hq
  have hy := gaugeForm_eval hfind hf y
  have hz : evalR f (solved c) + fixedFactor c g = -1/2 := by
    unfold solved
    rw [evalR_cast]
    exact_mod_cast he
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  unfold modelAt Model.scaleκ Model.rescale gaugeGain
  simp only [hgo, max_eq_left (show 1 ≤ n from hn)]
  rw [div_eq_mul_inv, Real.sqrt_eq_rpow, ← Real.rpow_neg hn'.le, mul_comm _ (μ.κ _), mul_assoc,
    ← Real.rpow_add hn']
  congr 2
  linarith

/-- At every replacement in `restsOn`, the valued output uses the call's own
    matrix, its σ and factor, and its sole input at the same LP point.
    Equality of the term's value with this fresh matrix product justifies
    the swap for every forward claim at the op that reads these premises. -/
theorem withLimit_forward {i : ℕ} (hi : (withLimit c).1.limit.replaces i = true) :
    ∃ p g q x, compile c = .ok p ∧ c.ops[i]? = some g ∧ g.param = some q ∧ g.ins = [x] ∧
      q ∈ p.mats ∧ q ∈ p.params ∧ (size c g "pin").toOption = some 1 ∧
      ∀ μ : Model, μ.Proved c → ∀ (y : ℕ → ℝ) (n : ℕ), 0 < n →
        ∃ (t : _root_.TensorEngine.Core.Term.Valued) (hm : p.mats.idxOf q < p.matrices μ),
          termOf g = some t ∧
          FreshRow (n := n) ⟨p.mats.idxOf q, hm⟩
            (μ.κ (p.params.idxOf q) * (n : ℝ) ^ (sigmaAt c y q + factorAt c y g))
            (fun W => p.val p.zeroVec (modelAt c p μ y n) W x false)
            (fun W z => t.eval (envOf (inputCut c).body p μ y W g t) (outCoord (inputCut c).body g t z)) := by
  obtain ⟨hmask, hop⟩ := Bool.and_eq_true_iff.mp hi
  have h := withLimit_limit hmask
  cases hc : compile c with
  | error why => simp [limitOps, hc, List.getElem?_replicate] at h
  | ok p =>
    obtain ⟨g, r, hg, hr, hm⟩ := limitOps_modelAt hc h
    obtain ⟨hu, hk, -⟩ := limitOps_marked hc h
    have htie : (p.forwardTies p.atInit c).read g = true := by
      simpa only [withLimit, limitOf, hc, hu, hk, Bool.and_self, ite_true, List.getElem?_toArray,
        List.getElem?_map, hg, Option.map_some, Option.getD_some] using hop
    obtain ⟨j, q, x, ins, s, f, he, hq, hx, hins, hmat, em, hp, ep, hs, es, hpin, hf, ef⟩ :=
      forward_operands htie hr
    obtain ⟨-, hlaw, -⟩ := hm j he
    refine ⟨p, g, q, x, rfl, hg, hq, hx, hmat, hp, hpin, fun μ hμ y n hn => ?_⟩
    have ha := List.any_eq_true.mpr ⟨r, List.mem_of_find?_eq_some hr, List.find?_some hr⟩
    have eq (W : Idx (p.matrices μ) n → ℝ) (z : Fin n) :=
      compile_forward hc μ y hn W (List.mem_of_getElem? hg) z ha
    obtain ⟨t, ht, -⟩ := eq 0 ⟨0, hn⟩
    obtain ⟨m, sc, e, hm, hi', law⟩ := hlaw μ y hμ n
    obtain rfl := Option.some.inj (hins.symm.trans hi')
    simp only at em ep es
    subst m sc e
    have one (W : Idx (p.matrices (modelAt c p μ y n)) n → ℝ) : scaleDraw (fun _ => 1) W = W := by
      funext a
      simp [scaleDraw]
    have input (W : Idx (p.matrices (modelAt c p μ y n)) n → ℝ) :
        p.ev p.zeroVec (modelAt c p μ y n) W s.expr =
          p.val p.zeroVec (modelAt c p μ y n) W x false :=
      funext fun z => (Prog.val_forward W _ z hs).symm
    simp only [one, one_mul, input, forward_scale hc (List.mem_of_getElem? hg) hq hp hf ef μ y hn] at law
    refine ⟨t, hm, ht, law.measurable, law.independent, fun W => Eq.trans ?_ (law.linear W)⟩
    funext z
    obtain ⟨u, hu, hz⟩ := eq W z
    obtain rfl := Option.some.inj (ht.symm.trans hu)
    exact hz.symm

-- Probe the same claim at a matrix and its zero-bias alias. Both outputs
-- are marked, but only the producer may replace the forward premises.
#guard
  let x := Expr.act .tanh (.mul (.c 0) (.v 0))
  let p : Prog :=
    { mats := ["W"], vecs := ["v", "b"], zvecs := ["b"], params := ["v", "W", "b"]
      instrs := [⟨0, false, 1, x, false⟩], forward := 1, readout := .g 0
      rows := [⟨"x", false, x⟩, ⟨"y", false, .g 0⟩, ⟨"z", false, .add (.g 0) (.mul (.c 2) (.v 1))⟩] }
  match Cert.parse ("axis w\nop 0 in=x out=y pname=W pin=w:1 law=gaussian\n" ++
      "op 1 in=y out=z pname=b law=zero\nvar 0 sigma W\npoint -1/2") with
  | .error _ => false
  | .ok c =>
    let l := (limitOf c (.ok p)).1
    let reads := fun i => (restsOn {c with limit := l} i .forward ["linear_init_forward"]).map Prod.snd
    l.mask == [true, true] && l.operands == #[true, false] &&
      (reads 0).contains limitPremise && !(reads 1).contains limitPremise &&
      independentPremises.all fun q => !(reads 0).contains q && (reads 1).contains q

end TensorEngine.Core.Netsor
