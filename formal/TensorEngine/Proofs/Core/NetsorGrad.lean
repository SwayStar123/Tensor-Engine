/- The gradient route at init reads Gaussian gate chains and direct seeds through the master theorem
   where their rules' form is tied to the row (`gradNode_route_sound`). Only the homogeneous class
   (`chainGauge`) also has the lift across bounded-gain rescalings. -/
import TensorEngine.Proofs.Core.NetsorRowTie

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate
  TensorEngine.Solver TensorEngine.Core.Cert

variable {p : Prog}

/-- On a homogeneous chain the marked op's output cotangent is `HomGrad`.
    Its parameter names a matrix or vector, possibly zero-start. -/
theorem gradLift_row {c : Cert} (hl : p.chainGauge = true) (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .gradient)[i]? = some true) :
    ∃ g q r, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs ∨ q ∈ p.zmats) ∧ p.HomGrad g.out r := by
  obtain ⟨hU, hK, g, hg, hm, -⟩ := limitOps_marked hc hi
  simp only [Prog.marked, Prog.markedTable, Prog.gradientTable, hl, ite_true,
    Prog.gradMarkedTable, Prog.findRow_true] at hm
  simp only [Prog.chainGauge, Prog.bwdGauge, Bool.and_eq_true] at hl
  obtain ⟨hp, hh, hro⟩ := hl
  rcases hpar : g.param with _ | q
  · simp [hpar] at hm
  simp only [hpar, Bool.and_eq_true, members_eq, List.contains_iff_mem, List.mem_append] at hm
  obtain ⟨hq, hany⟩ := hm
  rcases hfind' : p.atInit.rows.find? (fun r => r.tensor == g.out && r.backward) with _ | r'
  · simp [hfind'] at hany
  rw [hfind', Option.any_some] at hany
  obtain ⟨r, hfind, he⟩ := p.atInit_find (fun _ => rfl) hfind'
  rw [he] at hany
  have hq' : q ∈ p.mats ∨ q ∈ p.vecs ∨ q ∈ p.zmats := by simpa [Prog.atInit, or_assoc] using hq
  exact ⟨g, q, r, hg, hpar, hq', hU, hK, hp, hh, hro, hfind, hany⟩

/-- On a homogeneous chain, a bounded logits gain preserves the positive
    limit of the op-output cotangent's normalised mean square. -/
theorem gradLimitOps_lift_bounded {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hl : p.chainGauge = true) (hi : (limitOps c .gradient)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {κ' η' τ e : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ e) (B : ℝ)
    (hB : ∀ n, e n p.scale * p.atInit.readout.facK (e n) (p.atInit.gainK (e n)) ≤ B) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs ∨ q ∈ p.zmats) ∧
      BwdLift (I := I) p μ κ' η' τ e g.out := by
  obtain ⟨g, q, r, hg, hq, hm, h⟩ := gradLift_row hl hc hi
  exact ⟨g, q, hg, hq, hm, h.lift_bounded hc μ hμ hκ hI hcl B hB⟩

/-- A matrix or vector parameter (including a zero-start matrix or bias) whose op-output
    cotangent has a direct seed or Gaussian gate certificate at init. -/
theorem Prog.seedMarked_row {g : GOp} (h : p.seedMarked g = true) :
    ∃ q r, g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs ∨ q ∈ p.zmats) ∧
      p.rows.find? (fun r => r.tensor == g.out && r.backward) = some r ∧
      ((r.expr.init p.zeroVec).support (fun _ => .unknown) (fun _ => .unknown) p.params.length .diffuse = .diffuse ∨
      p.plain = true ∧ (r.expr.init p.zeroVec).cot p.params.length p.vecs.length p.forward p.atInit.bwdOk = true) := by
  simp only [Prog.seedMarked, Bool.and_eq_true, Prog.findRow_true] at h
  obtain ⟨hq, hr⟩ := h
  obtain ⟨q, hq, hm⟩ := (Option.any_eq_true _ _).mp hq
  obtain ⟨e, he, hs⟩ := (Option.any_eq_true _ _).mp hr
  obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp he
  exact ⟨q, r, hq, by simpa using hm, hr, by simpa using hs⟩

theorem Prog.seed_cv (hU : p.unshared = true) (hK : p.atInit.kinkFree = true) {t : String} {r : Row}
    (hfind : p.rows.find? (fun r => r.tensor == t && r.backward) = some r)
    (he : (r.expr.init p.zeroVec).support (fun _ => .unknown) (fun _ => .unknown) p.params.length .diffuse = .diffuse)
    (μ : Model) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hne : ∀ v, ∃ i, μ.loss v i ≠ 0)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ L : ℝ, 0 < L ∧ CvI I (matsLaw (p.matrices μ))
      (fun n W => (∑ x, p.val p.zeroVec μ W t true x ^ 2) / n) L := by
  have hr := List.mem_of_find?_eq_some hfind
  have conv := Prog.rows_converge hI hℓ (Prog.noKink hU hK hκ)
    (Prog.pivots hU (Prog.kinkFree_iff.mp hK).1 hκ hI) hr hr
  refine ⟨_, ?pos, CvI.congr (fun n W => ?cv) conv⟩
  case cv =>
    simp only [Prog.val_backward W t _ hfind, sq]
    rfl
  case pos =>
    have hF := Prog.unshared_forward hU
    have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
      p.tape_length (z := p.zeroVec) μ.dOut hF
    obtain ⟨j, hlead⟩ := Prog.seed_lead_at (μ := μ) hU (s := (p.denote p.zeroVec μ).K)
      (by
        unfold Prog.vectors
        omega) (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b)
      (hne _)
    let S := p.denote p.zeroVec μ
    let m := coord fun b : Fin (S.K + 1) => S.mstar b
    let U := fun ξ : Fin S.K → ℝ => coord (S.row S.K ξ)
    have hs : Support.Holds .diffuse Fin.val (fun ξ => (p.lower μ.dOut .seed).eval μ (U ξ) m 0) := by
      refine fun _ => ⟨hlead.1, ?_⟩
      rw [ae_iff]
      simpa only [not_not] using NonSmooth.stdPi_zero_null_of_affine j hlead.1.1 hlead.2
    have h := Prog.support_with_seed (p := p) (g := fun _ => .unknown) (v := fun _ => .unknown) hκ U m 0 hs
      (fun _ => Support.unknown_holds) (fun _ => Support.unknown_holds) (r.expr.init p.zeroVec)
    rw [he] at h
    refine lt_of_lt_of_eq (h.integral_pos rfl one_ne_zero) (integral_congr_ae (ae_of_all _ fun ξ => ?_))
    simp only [one_mul, Prog.rowMap, Prog.lower_init (u := U ξ) μ μ.dOut
      (fun i hi => Prog.row_zero hU hi ξ)]
    rfl

/-- A gradient mark locates a matrix or vector parameter, possibly zero-start (`zmats`, `zvecs`).
    For the declared loss and nonzero base constants, its op-output cotangent
    has a positive limit mean square at init. This is not a parameter derivative. -/
theorem gradLimitOps_sound {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .gradient)[i]? = some true) (μ : Model) (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs ∨ q ∈ p.zmats) ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W g.out true x ^ 2) / n) L := by
  obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
  by_cases hl : p.chainGauge = true
  · obtain ⟨g, q, r, hg, hq, hm, h⟩ := gradLift_row hl hc hi
    exact ⟨g, q, hg, hq, hm, h.cv hc μ hℓ (hne _) hκ hI⟩
  · obtain ⟨hU, hK, g, hg, hm, -⟩ := limitOps_marked hc hi
    simp [Prog.marked, Prog.markedTable, Prog.gradientTable, hl, Prog.seedTable_eq] at hm
    obtain ⟨q, r, hq, hqm, hf, hr⟩ := Prog.seedMarked_row hm
    refine ⟨g, q, hg, hq, hqm, ?_⟩
    rcases hr with hs | ⟨hp, hcot⟩
    · exact Prog.seed_cv hU hK hf hs μ hℓ hne hκ hI
    · exact (Prog.env_of_plain hc hU hK hp hℓ (hne _) hκ).cot_cv hf hcot hI

/-- Every candidate cotangent has a limit mark and a matching rule form. -/
theorem withLimit_grad {c : Cert} {j : ℕ} (h : (withLimit c).1.limit.grad.getD j false = true) :
    ∃ p g, compile c = .ok p ∧ c.ops[j]? = some g ∧ (limitOps c .gradient)[j]? = some true ∧ p.gradTie c g = true := by
  simp only [withLimit, limitOf] at h
  cases hc : compile c with
  | error e => simp [hc] at h
  | ok p =>
    simp only [hc] at h
    by_cases hu : (p.unshared && p.atInit.kinkFree) = true
    · by_cases hs : c.streams.isEmpty = true
      · simp only [hu, ite_true, gradientReport, hs, List.getD_eq_getElem?_getD, List.getElem?_zipWith] at h
        rw [← Prog.chainGauge] at h
        rcases hg : c.ops[j]? with _ | g
        · simp [hg] at h
        simp only [List.getElem?_map, hg, Option.map_some, Option.getD_some, Bool.and_eq_true] at h
        exact ⟨p, g, rfl, rfl, by
          simp [limitOps, hc, Prog.limitOps, hu, Prog.marked, Prog.markedTable, hg, h.1, Stream.eligible, hs], h.2⟩
      · simp [hu, gradientReport, hs] at h
    · simp [hu] at h

/-- A routed node reads the stated Gaussian premise. Its op has a matrix or
    vector parameter (including zero-start ones). Its output cotangent has
    positive limit mean square at init under the declared loss and nonzero base
    constants. The rule-form identity is for the unknown-dependent part of the
    gauge (axis constants trusted); it is not a bounded-gain lift. -/
theorem gradNode_route_sound {c : Cert} {nd : Gradient.Node Source} {ps : List Source}
    (hn : nd ∈ gradNodes (withLimit c).1) (hg : nd.grad = some ps) :
    ∃ j, ps = [{ premise := limitPremise, site := some (j, .gradient) }] ∧ c.stated.contains limitPremise = true ∧
      ∃ p g q row f, compile c = .ok p ∧ c.ops[j]? = some g ∧ g.out = nd.out ∧ nd.param = some q ∧
        (q ∈ p.mats ∨ q ∈ p.vecs ∨ q ∈ p.zmats) ∧ p.rows.find? (fun r => r.tensor == g.out && r.backward) = some row ∧
        bwdForm c g.out = some f ∧
        (∀ y, evalR f y = ((row.expr.atoms p.gainAtoms).map fun q => evalR (gaugeOf c p q) y).sum) ∧
        ∀ μ : Model, μ.Proved c → (∀ q < p.params.length, μ.κ q ≠ 0) → ∀ {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ},
          RateIdeal I s → ∃ L : ℝ, 0 < L ∧
            CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W g.out true x ^ 2) / n) L := by
  obtain ⟨j, hj, rfl⟩ := List.mem_mapIdx.mp hn
  simp only [gradNode, routeGrad] at hg ⊢
  split at hg
  · rename_i hr
    simp only [Bool.and_eq_true] at hr
    obtain ⟨⟨hm, hs⟩, -⟩ := hr
    obtain ⟨p, g, hc, hgj, hl, ht⟩ := withLimit_grad hm
    obtain ⟨q, r, hq, hqm, hfind⟩ : ∃ q r, g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs ∨ q ∈ p.zmats) ∧
        p.rows.find? (fun r => r.tensor == g.out && r.backward) = some r := by
      by_cases hgau : p.chainGauge = true
      · obtain ⟨g', q, r, hg', hq, hqm, h⟩ := gradLift_row hgau hc hl
        obtain rfl : g = g' := Option.some.inj (hgj.symm.trans hg')
        exact ⟨q, r, hq, hqm, h.find⟩
      · obtain ⟨-, -, g', hg', hm, -⟩ := limitOps_marked hc hl
        obtain rfl : g = g' := Option.some.inj (hgj.symm.trans hg')
        simp [Prog.marked, Prog.markedTable, Prog.gradientTable, hgau, Prog.seedTable_eq] at hm
        obtain ⟨q, r, hq, hqm, hf, -⟩ := Prog.seedMarked_row hm
        exact ⟨q, r, hq, hqm, hf⟩
    simp only [Prog.gradTie, tieCheck, Prog.tiedRows_eq, Bool.and_eq_true, members_eq, List.contains_iff_mem] at ht
    obtain ⟨htie, hch⟩ := ht
    rw [Prog.findRow_true, hfind, Option.any_some] at hch
    obtain ⟨f, hf, hfe⟩ := bwdForm_eval hc htie hfind (chainRow_sound hch)
    have he : (withLimit c).1.ops[j] = g := by simpa [withLimit, hgj] using (List.getElem?_eq_getElem hj).symm
    refine ⟨j, (Option.some.inj hg).symm, by simpa [Cert.statedFor, wholePremises, withLimit] using hs,
      p, g, q, r, f, hc, hgj, by rw [he], by rw [he, hq], hqm, hfind, hf, hfe, fun μ hμ hκ I s hI => ?_⟩
    obtain ⟨g', _, hg', -, -, cv⟩ := gradLimitOps_sound hc hl μ hμ hκ hI
    obtain rfl : g = g' := Option.some.inj (hgj.symm.trans hg')
    exact cv
  · cases hg

end TensorEngine.Core.Netsor
