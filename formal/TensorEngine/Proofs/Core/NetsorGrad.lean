/- The gradient route at init reads homogeneous chains and direct seeds through the master theorem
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

/-- With homogeneous logits, an op `limitOps` marks for the gradient has a drawn parameter (a matrix or a vector of the compiled program) whose
    op output's first gradient row is `HomGrad`. -/
theorem gradLift_row {c : Cert} (hl : p.chainGauge = true) (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .gradient)[i]? = some true) :
    ∃ g q r, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧ p.HomGrad g.out r := by
  obtain ⟨hU, hK, g, hg, hm⟩ := limitOps_marked hc hi
  simp only [Prog.marked, Prog.markedTable, hl, ite_true, Prog.gradMarkedTable, Prog.findRow_true] at hm
  simp only [Prog.chainGauge, Bool.and_eq_true] at hl
  obtain ⟨⟨hp, hh⟩, hro⟩ := hl
  rcases hpar : g.param with _ | q
  · simp [hpar] at hm
  simp only [hpar, Bool.and_eq_true, members_eq, List.contains_iff_mem, List.mem_append] at hm
  obtain ⟨hq, hany⟩ := hm
  rcases hfind' : p.atInit.rows.find? (fun r => r.tensor == g.out && r.backward) with _ | r'
  · simp [hfind'] at hany
  rw [hfind', Option.any_some] at hany
  obtain ⟨r, hfind, he⟩ := p.atInit_find (fun _ => rfl) hfind'
  rw [he] at hany
  have hq' : q ∈ p.mats ∨ q ∈ p.vecs := by simpa [Prog.atInit] using hq
  exact ⟨g, q, r, hg, hpar, hq', hU, hK, hp, hh, hro, hfind, hany⟩

/-- **The gradient route across the LP's rescalings**: on a homogeneous chain, every abc rescaling in the class whose logits
    gain stays bounded keeps the gradient's normalised mean square converging to a positive limit
    (`Prog.HomGrad.lift_bounded`). -/
theorem gradLimitOps_lift_bounded {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hl : p.chainGauge = true) (hi : (limitOps c .gradient)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {κ' η' τ e : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ e) (B : ℝ)
    (hB : ∀ n, e n p.scale * p.atInit.readout.facK (e n) (p.atInit.gainK (e n)) ≤ B) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧
      BwdLift (I := I) p μ κ' η' τ e g.out := by
  obtain ⟨g, q, r, hg, hq, hm, h⟩ := gradLift_row hl hc hi
  exact ⟨g, q, hg, hq, hm, h.lift_bounded hc μ hμ hκ hI hcl B hB⟩

/-- A drawn parameter's output reads the direct seed. Unlike the lift, this init result
    needs no scaling law for the readout's input. -/
theorem Prog.seedMarked_row {g : GOp} (h : p.seedMarked g = true) :
    ∃ q r, g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧
      p.rows.find? (fun r => r.tensor == g.out && r.backward) = some r ∧
      (r.expr.init p.zeroVec).support (fun _ => .unknown) (fun _ => .unknown) p.params.length .diffuse = .diffuse := by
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
      (by unfold Prog.vectors; omega) (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b)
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

/-- **The gradient route.** If `limitOps` marks op `i` of a certificate that compiles to `p` for the gradient, its
    parameter `q` is a drawn matrix or vector and, for a model whose loss is the certificate's proved law and nonzero
    base constants, the init gradient at the op's output (its first gradient row) has a mean square
    converging, at any rate ideal, to a positive limit. -/
theorem gradLimitOps_sound {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .gradient)[i]? = some true) (μ : Model) (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W g.out true x ^ 2) / n) L := by
  obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
  by_cases hl : p.chainGauge = true
  · obtain ⟨g, q, r, hg, hq, hm, h⟩ := gradLift_row hl hc hi
    exact ⟨g, q, hg, hq, hm, h.cv hc μ hℓ (hne _) hκ hI⟩
  · obtain ⟨hU, hK, g, hg, hm⟩ := limitOps_marked hc hi
    simp only [Prog.marked, Prog.markedTable, hl, ↓reduceIte] at hm
    obtain ⟨q, r, hq, hqm, hf, hr⟩ := Prog.seedMarked_row hm
    exact ⟨g, q, hg, hq, hqm, Prog.seed_cv hU hK hf hr μ hℓ hne hκ hI⟩

/-- `withLimit`'s gradient mask marks only ops `limitOps` marks for the gradient whose row tie holds
    (`Prog.gradTie`). -/
theorem withLimit_grad {c : Cert} {j : ℕ} (h : (withLimit c).1.limit.grad.getD j false = true) :
    ∃ p g, compile c = .ok p ∧ c.ops[j]? = some g ∧ (limitOps c .gradient)[j]? = some true ∧ p.gradTie c g = true := by
  simp only [withLimit, limitOf] at h
  cases hc : compile c with
  | error e => simp [hc] at h
  | ok p =>
    simp only [hc] at h
    by_cases hu : (p.unshared && p.atInit.kinkFree) = true
    · simp only [hu, ite_true, List.getD_eq_getElem?_getD, List.getElem?_zipWith] at h
      rcases hl : (p.limitOps c .gradient)[j]? with _ | m
      · simp [hl] at h
      rcases hg : c.ops[j]? with _ | g
      · simp [hl, hg] at h
      simp only [hl, hg, Option.getD_some, Bool.and_eq_true] at h
      obtain ⟨rfl, ht⟩ := h
      exact ⟨p, g, rfl, rfl, by simp [limitOps, hc, hl], ht⟩
    · simp [hu] at h

/-- **The gradient route credits an attained gradient.** A node of the update-attainment decision on `withLimit`'s
    certificate (as `prepare` builds it) whose output gradient is read as attained directly (`routeGrad`) reads only
    `limitPremise`, stated for the whole derivation. Its op trains a drawn matrix or vector; the engine's backward rules
    give its output's gradient one form, at every LP point the sum of the gauges of that gradient's compiled row's base
    constants (`bwdForm_eval`: the rules' unknowns part matches the compiled row; axis constants are trusted), and for a
    model whose loss is the certificate's proved law under Gaussian init draws with nonzero base constants that row's
    mean square converges at any rate ideal to a positive limit (`Prog.HomGrad.cv` or `Prog.seed_cv`). -/
theorem gradNode_route_sound {c : Cert} {nd : Gradient.Node Source} {ps : List Source}
    (hn : nd ∈ gradNodes (withLimit c).1) (hg : nd.grad = some ps) :
    ∃ j, ps = [{ premise := limitPremise, site := some (j, .gradient) }] ∧ c.stated.contains limitPremise = true ∧
      ∃ p g q row f, compile c = .ok p ∧ c.ops[j]? = some g ∧ g.out = nd.out ∧ nd.param = some q ∧
        (q ∈ p.mats ∨ q ∈ p.vecs) ∧ p.rows.find? (fun r => r.tensor == g.out && r.backward) = some row ∧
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
    obtain ⟨q, r, hq, hqm, hfind⟩ : ∃ q r, g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧
        p.rows.find? (fun r => r.tensor == g.out && r.backward) = some r := by
      by_cases hgau : p.chainGauge = true
      · obtain ⟨g', q, r, hg', hq, hqm, h⟩ := gradLift_row hgau hc hl
        obtain rfl : g = g' := Option.some.inj (hgj.symm.trans hg')
        exact ⟨q, r, hq, hqm, h.find⟩
      · obtain ⟨-, -, g', hg', hm⟩ := limitOps_marked hc hl
        obtain rfl : g = g' := Option.some.inj (hgj.symm.trans hg')
        simp only [Prog.marked, Prog.markedTable, hgau, ↓reduceIte] at hm
        obtain ⟨q, r, hq, hqm, hf, -⟩ := Prog.seedMarked_row hm
        exact ⟨q, r, hq, hqm, hf⟩
    simp only [Prog.gradTie, tieCheck, Prog.tiedRows_eq, Bool.and_eq_true] at ht
    obtain ⟨⟨htie, hrd⟩, hch⟩ := ht
    rw [Prog.findRow_true, hfind, Option.any_some] at hch
    obtain ⟨f, hf, hfe⟩ := bwdForm_eval hc htie (readsFrom_sound hrd) hfind (chainRow_sound hch)
    have he : (withLimit c).1.ops[j] = g := by simpa [withLimit, hgj] using (List.getElem?_eq_getElem hj).symm
    refine ⟨j, (Option.some.inj hg).symm, by simpa [Cert.statedFor, wholePremises, withLimit] using hs,
      p, g, q, r, f, hc, hgj, by rw [he], by rw [he, hq], hqm, hfind, hf, hfe, fun μ hμ hκ I s hI => ?_⟩
    obtain ⟨g', _, hg', -, -, cv⟩ := gradLimitOps_sound hc hl μ hμ hκ hI
    obtain rfl : g = g' := Option.some.inj (hgj.symm.trans hg')
    exact cv
  · cases hg

end TensorEngine.Core.Netsor
