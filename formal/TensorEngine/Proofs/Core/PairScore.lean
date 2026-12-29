/- The forward-only exception for block parity. The product decision is
   structural; the charged moments concern the post-transform rows themselves.
   No conditional law of a network is inferred from marginal exponents. -/
import TensorEngine.Core.Cert
import TensorEngine.Proofs.Core.Product
import TensorEngine.Proofs.Core.Overlap
import TensorEngine.Proofs.Core.Lookup
import TensorEngine.Proofs.AttnCond.Contract
import TensorEngine.Proofs.AttnCond.Norm
import TensorEngine.Proofs.AttnCond.Rope

namespace TensorEngine.Core.Cert

open TensorEngine.Rules MeasureTheory

/-- The extra seed must come from the valued column check, use a raw draw
    in storage orientation, and read graph-input ids. A lookup encoding by
    itself is not evidence that the consumer actually selects columns. -/
theorem column_guard {c : Cert} {g : GOp} (h : (g.overlapOp c (Overlap.members (c.ops.map (·.out)))).data.column) :
    g.overlap.column = true ∧ g.draw = true ∧ g.mapped = false ∧ g.param.isSome = true ∧
    g.factor.isSome = true ∧ Protocol.str g.fields "law" "-" = "gaussian" ∧
    g.tableLayout = true ∧
    (∀ k ∈ ["ball", "groups", "reused", "transpose", "execTranspose"], g.fields.lookup k = some "0") ∧
    ∃ t e, g.ins.head? = some t ∧ g.encs.head? = some e ∧ (∀ op ∈ c.ops, op.out ≠ t) ∧ e ∈ Lookup.encodings := by
  have hi : (Overlap.members (c.ops.map (·.out))).query = produced c := by
    funext x
    apply Bool.eq_iff_iff.mpr
    simp [Overlap.members_iff, produced]
  rw [hi] at h
  simpa only [GOp.overlapOp, GOp.rawTable, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true,
    beq_iff_eq, Lookup.selects_iff, produced, List.any_eq_false, bne_iff_ne, and_assoc, beq_eq_false_iff_ne] using h

/-- At a viewed table the raw order itself passed the injectivity guard.
    A map's nominal axes alone cannot witness this. -/
theorem viewed_order {c : Cert} {g : GOp} (h : (g.overlapOp c (Overlap.members (c.ops.map (·.out)))).data.column)
    (hv : g.fields.lookup "pview" = some "1") :
    ∃ order, g.order = some order ∧ ValueRows.orderOk g.overlap.tableRank order = true := by
  obtain ⟨_, _, _, _, _, _, hg, _⟩ := column_guard h
  simpa [GOp.tableLayout, hv, Option.any_eq_true] using hg

/-- A new lower side is local to the divisor and requires the lead's share. -/
theorem divisorAverage_extra {c : Cert} {j : Nat} (ha : c.coreAverage j ≠ some true)
    (h : c.divisorAverage j = some true) :
    c.averages.getD j none = some false ∧ (c.leads.getD j none).isSome = true ∧
    c.ledTied j = true ∧ c.coreUpperOnly j = true := by
  unfold Cert.divisorAverage at h
  split at h
  · rename_i he
    obtain ⟨hl, hm⟩ := Bool.and_eq_true_iff.mp he
    exact ⟨eq_of_beq hl, hm, Option.some.inj h, by simp [Cert.coreUpperOnly, Cert.coreAverage, eq_of_beq hl]⟩
  · contradiction

private theorem pairVolume_sound {d : Overlap.Data} {v : Exp} (h : pairVolume d = some v) :
    ∃ axes sizes, d.roles = [some (.queries axes), some (.keys axes)] ∧ axes ≠ [] ∧
      axes.mapM (d.sizes[·]?) = some sizes ∧ v = sizes.foldl (· + ·) Exp.one := by
  unfold pairVolume at h
  split at h <;> try contradiction
  simp only [bind, Option.bind_eq_some_iff, guard, pure, Option.some.injEq] at h
  obtain ⟨_, hg, sizes, hs, rfl⟩ := h
  split at hg <;> try contradiction
  clear hg
  rename_i h
  simp at h
  obtain ⟨hne, rfl⟩ := h
  exact ⟨_, _, by assumption, hne, hs, rfl⟩

/-- If the replay stops blocking a formerly upper-only call it is an ordinary
    forward recipe call, not an exact-input rerun, emission or delta. The only
    term is the two operands plus factor plus half the joined volume; the same
    reading charges its post-transform moments and uses the product decision.
    The usual witness search and premise checks are still required. -/
theorem blocksWitness_sound {c : Cert} {k : Nat} {call : Call} {g : GOp}
    {claims : List String} {xs : List Exp} {factor : Option Exp} {ts : List (Exp × Exp)} {ordinary : Bool}
    (hu : c.coreUpperOnly call.op = true)
    (h : blocksWitness c k call g claims xs factor ts ordinary = false) :
    ordinary = true ∧ call.fn = "forward" ∧ c.coreAverage call.op = none ∧
    recipeCall c "F" call.op "forward" k = true ∧
    c.product[call.op]? = some true ∧ c.premised g.out pairMoments = true ∧
    (∃ cl, (cl, pairMoments) ∈ restsOn c call.op .forward claims ∧
      (cl, productPremise) ∈ claimRests c call.op claims) ∧
    ∃ x y f axes sizes, xs = [x,y] ∧ factor = some f ∧
      g.overlap.roles = [some (.queries axes), some (.keys axes)] ∧ axes ≠ [] ∧
      axes.mapM (g.overlap.sizes[·]?) = some sizes ∧
      let e := f + x + y + (sizes.foldl (· + ·) Exp.one).smul (1/2)
      ts = [(e,e)] := by
  simp only [blocksWitness, hu, Bool.true_and, Bool.not_eq_false', Bool.and_eq_true, beq_iff_eq,
    Option.isNone_iff_eq_none, and_assoc] at h
  obtain ⟨ho, hf, ha, hr, h⟩ := h
  unfold pairWitness at h
  split at h <;> try contradiction
  rename_i x y f d hd
  obtain ⟨axes, sizes, hm, hn, hs, rfl⟩ := pairVolume_sound hd
  simp only [Bool.and_eq_true, beq_iff_eq, List.any_eq_true, List.contains_iff_mem,
    List.getD_eq_getElem?_getD] at h
  obtain ⟨⟨⟨ht, hp⟩, hpr⟩, ⟨cl, p⟩, hc, h⟩ := h
  simp only at h
  obtain ⟨rfl, hcl⟩ := h
  exact ⟨ho, hf, ha, hr, by cases he : c.product[call.op]? <;> simp_all,
    hpr, ⟨cl, hc, hcl⟩, x, y, f, axes, sizes, rfl, rfl, hm, hn, hs, ht⟩

/-- The RMS factor in this term has two sides. Condition on the common input;
    only the first row needs the isotropic matrix, the second just its trace.
    The numerical assumptions are the retained contraction moments, with
    row-wise constants expressed on the RMS rather than squared scale. -/
theorem pair_rms {X P Q : Type*} [MeasurableSpace X] [MeasurableSpace P] [MeasurableSpace Q]
    (μX : Measure X) (μP : Measure P) (μQ : Measure Q)
    [IsProbabilityMeasure μX] [IsProbabilityMeasure μP] [IsProbabilityMeasure μQ]
    {Tq Tk d : ℕ} (f : ℝ) (sa sb : X → ℝ)
    (A : X → P → Fin Tq → Fin d → ℝ) (B : X → Q → Fin Tk → Fin d → ℝ) (q : Fin Tq) (k : Fin Tk)
    (hAm : ∀ c, Measurable fun z : X × P => A z.1 z.2 q c)
    (hBm : ∀ c, Measurable fun z : X × Q => B z.1 z.2 k c)
    (hA2 : ∀ x c, MemLp (fun p => A x p q c) 2 μP)
    (hB2 : ∀ x c, MemLp (fun w => B x w k c) 2 μQ)
    (hiso : ∀ x c c', ∫ p, A x p q c * A x p q c' ∂μP = if c = c' then sa x ^ 2 else 0)
    (htr : ∀ x, ∑ c, ∫ w, B x w k c ^ 2 ∂μQ = d * sb x ^ 2)
    (hint : Integrable (fun x => sa x ^ 2 * sb x ^ 2) μX)
    {a b A' B' : ℝ} (ha : 0 < a) (hb : 0 < b) (ha' : 0 < A') (hb' : 0 < B')
    (hA : ∀ x, a ^ 2 ≤ sa x ^ 2 ∧ sa x ^ 2 ≤ A' ^ 2)
    (hB : ∀ x, b ^ 2 ≤ sb x ^ 2 ∧ sb x ^ 2 ≤ B' ^ 2) :
    let rms := Real.sqrt (∫ z, (Ops.contract f (A z.1 z.2.1) (B z.1 z.2.2) q k) ^ 2 ∂(μX.prod (μP.prod μQ)))
    |f| * a * b * Real.sqrt d ≤ rms ∧ rms ≤ |f| * A' * B' * Real.sqrt d := by
  obtain ⟨hl, hu⟩ := (AttnCond.contract_init_forward_conditional μX μP μQ Tq Tk d f sa sb A B q k
    hAm hBm hA2 hB2 hiso htr hint).2.2 _ _ _ _ (sq_nonneg _) (sq_nonneg _) hA hB
  have eq (s t : ℝ) (hs : 0 < s) (ht : 0 < t) :
      Real.sqrt (f^2 * (d * (s^2 * t^2))) = |f| * s * t * Real.sqrt d := by
    rw [show f^2 * (d * (s^2 * t^2)) = (|f| * s * t * Real.sqrt d)^2 by
      simp only [mul_pow, sq_abs, Real.sq_sqrt (Nat.cast_nonneg d)]; ring]
    exact Real.sqrt_sq (by positivity)
  exact ⟨(eq a b ha hb).symm.le.trans (Real.sqrt_le_sqrt hl),
    (Real.sqrt_le_sqrt hu).trans (eq A' B' ha' hb').le⟩

/-- For a fixed input to a fresh Gaussian map, uniform-gain RMS normalisation
    and pair rotations retain an isotropic matrix. This proves the *shape* of
    the moment, not a uniform positive lower bound on its diagonal. -/
theorem rotated_projection {h n : ℕ} (u : Fin n → ℝ) (k eps γ : ℝ)
    (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) :
    let μ := Limits.weightLaw (h+h) n
    let row := fun W : Fin (h+h) → Fin n → ℝ => Ops.rmsnormGain eps (fun _ => γ) (Ops.linear k W u)
    let rot := fun W => Ops.ropeFreq freq scale inverse t (row W)
    let m := (∑ c, ∫ W, row W c ^ 2 ∂μ) / (↑(h+h) : ℝ)
    (∀ c, MemLp (fun W => row W c) 2 μ) →
    ∀ c c', ∫ W, rot W c * rot W c' ∂μ = if c = c' then m else 0 := by
  intro μ row rot m h2
  have hm : 0 ≤ m := div_nonneg (Finset.sum_nonneg fun _ _ =>
    integral_nonneg fun _ => sq_nonneg _) (Nat.cast_nonneg _)
  have he := rope_isotropy μ freq scale inverse t row (Real.sqrt m) h2 (by
    intro c c'
    rw [Real.sq_sqrt hm]
    exact qknorm_row_isotropy _ _ _ _ _ _ c c')
  simp only [Real.sq_sqrt hm] at he
  exact he

end TensorEngine.Core.Cert
