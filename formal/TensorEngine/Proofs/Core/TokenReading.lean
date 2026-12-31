/- Connect substitution on a particular use to the graph, explicit loss
   derivative and quantitative step-zero theorem. The leading sizes,
   encoding of the executed terms, draw laws and pullback semantics remain
   premises. The energy comparison is not an entrywise moment identity. -/
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Proofs.Core.Spectral
import TensorEngine.Proofs.Core.TokenSignal

namespace TensorEngine.Core.Cert.Spectral

open TensorEngine.Rules MeasureTheory
noncomputable section

/-- The arrays computed by the parser, reused across coefficient sweeps. -/
def Indexed (c : Cert) : Prop :=
  c.tokenSites = (if c.streams.isEmpty then tokenIndex c.ops c.indep c.decidedOps else #[]) ∧
  c.indep = (Coherence.decide (c.ops.map (·.node c)) c.streams).2.2

structure Site (c : Cert) (j : ℕ) (g : GOp) (p : String) (d : Family) (t : Tokens) : Prop where
  graph : c.ops[j]? = some g
  explicit : c.streams = []
  source : g.param = some p
  single : ((c.ops.map GOp.tokenOp).filterMap (·.param)).count p = 1
  fresh : Dependence.Independent.{0,0} (c.ops.map (·.node c)) c.streams (g.node c) p
  matrix : g.ins.length = 1 ∧ ∃ axes kept, g.overlap.roles = [some (.map axes kept)] ∧
    axes ≠ [] ∧ kept ≠ [] ∧ ∀ k ∈ kept, k = none
  raw : g.draw = true ∧ g.mapped = false ∧ Protocol.str g.fields "law" = "gaussian" ∧
    Protocol.str g.fields "kernel" = "_" ∧
    ∀ k ∈ ["groups","ball","pview","weightRead","detached","depthTied","transpose"], g.fields.lookup k = some "0"
  losses : (∃ o ∈ c.ops.map GOp.tokenOp, o.loss = true) ∧
    ∀ o ∈ c.ops.map GOp.tokenOp, Token.boundary o = true
  pointwise : ∀ o ∈ (c.ops.map GOp.tokenOp).drop j, Token.localOp o = true
  shape : family g = some d ∧ tokens g = some t ∧ d.fans.matchesRay c g = true
  growth : t.Valid d
  ray : (∀ x, (0 : ℝ) ≤ c.weights.get x) ∧ (∃ x ∈ t.axes, (0 : ℝ) < c.weights.get x)

theorem site_of_true {c : Cert} {j : ℕ} {pass : Pass} {g : GOp} (hi : Indexed c)
    (hx : c.tokenSites.getD j none = some g) (h : tokenEligible c g pass = true) :
    pass = .backward ∧ ∃ p d t, Site c j g p d t := by
  simp only [tokenEligible, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', List.isEmpty_iff,
    Option.any_eq_true, List.all_eq_true, List.contains_iff_mem, Option.isSome_iff_exists, and_assoc] at h
  obtain ⟨hpass, hs, hn, ⟨p,hp⟩, hdraw, hmap, hl, hk, hraw, hrole,
    d, hf, hgr, hr, t, htok, hv, haxes⟩ := h
  rw [hi.1, hs] at hx
  simp only [List.isEmpty_nil, ite_true, tokenIndex, Array.getD_eq_getD_getElem?,
    Array.getElem?_map, List.getElem?_toArray, Option.getD_eq_iff, Option.map_eq_some_iff,
    List.getElem?_zip_eq_some, reduceCtorEq, and_false, or_false] at hx
  obtain ⟨⟨ok,o,fresh⟩, ⟨ha,hg,hd⟩, hx⟩ := hx
  dsimp only at ha hg hd hx
  split at hx <;> try contradiction
  rename_i htest
  obtain ⟨⟨hok,hi'⟩,_⟩ := Bool.and_eq_true_iff.mp htest |>.imp_left Bool.and_eq_true_iff.mp
  have he : o = g := Option.some.inj hx
  subst o
  subst ok fresh
  have hx : (c.ops.map GOp.tokenOp)[j]? = some g.tokenOp := by simp [hg]
  obtain ⟨honce, hex, hall, hsuf⟩ := Token.flags_sound ha hx hp
  have hind : Dependence.independentAt (c.ops.map (·.node c))
      (Dependence.analyse (c.ops.map (·.node c)) c.streams) j = true := by
    have hj : j < c.ops.length := (List.getElem?_eq_some_iff.mp hg).1
    rw [hi.2] at hd
    simpa [Coherence.decide, List.getElem?_range hj] using hd
  have hp' : (g.node c).param = some p := hp
  have hnode : (c.ops.map (·.node c))[j]? = some (g.node c) := by simp [hg]
  have hfresh : (Dependence.analyse (c.ops.map (·.node c)) c.streams).fresh (g.node c) p = true := by
    unfold Dependence.independentAt at hind
    simp only [hnode, hp', Option.any_some, Bool.and_eq_true] at hind
    exact hind.1
  refine ⟨hpass, p, d, t, hg, hs, hp, honce, Dependence.fresh_independent hfresh, ⟨hn, ?_⟩,
    ⟨hdraw, hmap, hl, hk, hraw⟩, ⟨hex, hall⟩, hsuf, ⟨hf, htok, hr⟩, Tokens.valid hv,
    (Fans.grows_sound hgr).1, ?_⟩
  · split at hrole <;> try contradiction
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
      List.all_eq_true, Option.isNone_iff_eq_none] at hrole
    exact ⟨_, _, by assumption, hrole.1.1, hrole.1.2, hrole.2⟩
  · obtain ⟨x, _, hx⟩ := List.any_eq_true.mp (Bool.and_eq_true_iff.mp hgr).2
    have hpos := (Bool.and_eq_true_iff.mp hx).2
    have hw : 0 < c.weights.get x := of_decide_eq_true hpos
    have hx : x ∈ c.weights.axes := by
      by_contra he
      simp [Exp.get_eq_zero_of_not_mem _ _ he] at hw
    exact ⟨x, haxes x hx, by exact_mod_cast hw⟩

theorem token_table :
    Generated.rests.filter (·.1 == tokenClaim) =
      [(tokenClaim, limitPremise), (tokenClaim, "matrix fan leading sizes"),
        (tokenClaim, "product scale coefficient"), (tokenClaim, "step-zero token pullback")] := by decide

/-- Only the random backward product can disappear. The training law
    is still charged on the input list by `training_guard`. -/
theorem tokenReading_sound {c : Cert} {j : ℕ} {pass : Pass} {claims : List String} {cl : String}
    (hi : Indexed c) (hc : cl ∈ claims) (hn : cl ∉ tokenReading c j pass claims) :
    cl = Claims.LINEAR_BACKWARD_RANDOM.name ∧ tokenClaim ∈ tokenReading c j pass claims ∧
      pass = .backward ∧ ∃ g p d t, Site c j g p d t := by
  unfold tokenReading at hn ⊢
  split at hn <;> try contradiction
  rename_i h
  simp only [h, ite_true]
  have hp : randomProduct cl = true := by
    by_contra hx
    exact hn (List.mem_map.mpr ⟨cl,hc,ite_eq_right hx⟩)
  have he : (cl, bwdPremise) ∈ Generated.rests.filter (·.2 == bwdPremise) :=
    List.mem_filter.mpr ⟨List.contains_iff_mem.mp hp, by simp⟩
  rw [reading_table.1, List.mem_singleton] at he
  obtain ⟨g, hg, hel⟩ := (Option.any_eq_true _ _).mp (Bool.and_eq_true_iff.mp h).2
  obtain ⟨hb, ha⟩ := site_of_true hi hg hel
  exact ⟨(Prod.mk.inj he).1, List.mem_map.mpr ⟨cl,hc,ite_eq_left hp⟩, hb, g, ha⟩

/-- The selected source's actual input in the dependence semantics can
    be evaluated with any fixed replacement for its matrix draw. This
    supplies the θ-only version of the row in the product representation. -/
theorem Site.input_eq {c : Cert} {j : ℕ} {g : GOp} {p : String} {d : Family} {t : Tokens}
    (site : Site c j g p d t) {A W : Type} (f : ℕ → ℕ → Option W → List A → A)
    (θ : String → ℕ → W) (w : ℕ → W) (tr : List Dependence.Step) (init : String → A)
    (x : String) (hx : x ∈ g.ins) :
    Dependence.exec (c.ops.map (·.node c)) c.streams f θ tr init x =
      Dependence.exec (c.ops.map (·.node c)) c.streams f (Function.update θ p w) tr init x :=
  (site.fresh f θ (Function.update θ p w) tr init).2 (by simp [site.explicit])
    (fun q _ h => by rw [Function.update_of_ne h]) x hx

/-- A concrete build in the family's monomial envelope. The bound concerns
    every token jointly; its gradient is evaluated from the actual suffix
    with the selected source's output as the cut. -/
theorem Site.band {c : Cert} {j : ℕ} {g : GOp} {p : String} {d : Family} {t : Tokens}
    (site : Site c j g p d t) (s : String → ℝ) (hs : ∀ x, 0 ≤ s x)
    {n m Q : ℕ} (hQ : 0 < Q)
    (hc : (Q : ℝ) ≤ t.count * Real.exp (Exp.val t.axes.toFinset s t.powers))
    (hi : (d.fans.cols : ℝ) * Real.exp (Exp.val t.axes.toFinset s d.fans.inp) ≤ n)
    (ho : (d.fans.rows : ℝ) * Real.exp (Exp.val t.axes.toFinset s d.fans.out) ≤ m)
    {Θ : Type} [MeasurableSpace Θ] (ν : Measure Θ) [IsProbabilityMeasure ν]
    (h : Fin Q → Θ → Fin n → ℝ) (P : Θ → Token.Model Q m)
    (hh : ∀ q, Measurable (h q))
    (hm : Token.PullMeasurable P g.tokenOp ((c.ops.map GOp.tokenOp).drop (j+1))) :
    t.eps d.fans < 1 ∧
    ((Limits.weightLaw m n).prod ν) (Token.bad h P g.tokenOp ((c.ops.map GOp.tokenOp).drop (j+1)) (t.eps d.fans)) ≤
      ENNReal.ofReal (1 / 1000000) := by
  obtain ⟨he, hw, hu⟩ := site.growth.finite s hs hQ hc hi ho
  exact ⟨he, (Token.signal_band ν h P _ _
    (fun o h => site.pointwise o (List.drop_subset_drop_left _ (Nat.le_succ j) h)) hh hm hw).trans (ENNReal.ofReal_le_ofReal hu)⟩

end
end TensorEngine.Core.Cert.Spectral
