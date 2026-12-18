/- The gradient route (`Core/NetsorLimit.lean`'s `limitOps .gradient`): a marked parameter's init gradient at its op's
   output is a `Prog.HomGrad` row, so the master theorem gives it a positive mean-square limit without random backward
   independence, and the lift carries it across the LP's bounded-gain rescalings. The update-attainment decision reads
   it at x* where the row is tied to its rules' form (`Prog.gradTie`, `gradNode_route_sound`). -/
import TensorEngine.Proofs.Core.NetsorRowTie

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate
  TensorEngine.Solver TensorEngine.Core.Cert

variable {p : Prog}

/-- An op `limitOps` marks for the gradient has a drawn parameter (a matrix or a vector of the compiled program) whose
    op output's first gradient row is `HomGrad`. -/
theorem gradLimitOps_row {c : Cert} (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .gradient)[i]? = some true) :
    ∃ g q r, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧ p.HomGrad g.out r := by
  obtain ⟨hU, hK, g, hg, hm⟩ := limitOps_marked hc hi
  simp only [Prog.marked, Prog.gradMarked] at hm
  rcases hpar : g.param with _ | q
  · simp [hpar] at hm
  simp only [hpar, Bool.and_eq_true, Bool.or_eq_true, List.contains_iff_mem] at hm
  obtain ⟨⟨hh, hro⟩, hq, hany⟩ := hm
  rcases hfind' : p.atInit.rows.find? (fun r => r.tensor == g.out && r.backward) with _ | r'
  · simp [hfind'] at hany
  rw [hfind', Option.any_some] at hany
  obtain ⟨r, hfind, he⟩ := p.atInit_find (fun _ => rfl) hfind'
  rw [he] at hany
  have hq' : q ∈ p.mats ∨ q ∈ p.vecs := by simpa [Prog.atInit] using hq
  exact ⟨g, q, r, hg, hpar, hq', hU, hK, hh, hro, hfind, hany⟩

/-- **The gradient route.** If `limitOps` marks op `i` of a certificate that compiles to `p` for the gradient, its
    parameter `q` is a drawn matrix or vector and, for a model whose loss is the certificate's proved law and nonzero
    base constants, the init gradient at the op's output (its first gradient row, `HomGrad`) has a mean square
    converging, at any rate ideal, to a positive limit. -/
theorem gradLimitOps_sound {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .gradient)[i]? = some true) (μ : Model) (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W g.out true x ^ 2) / n) L := by
  obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
  obtain ⟨g, q, r, hg, hq, hm, h⟩ := gradLimitOps_row hc hi
  exact ⟨g, q, hg, hq, hm, h.cv hc μ hℓ (hne _) hκ hI⟩

/-- **The gradient route across the LP's rescalings**: at a marked op, every abc rescaling in the class whose logits
    gain stays bounded keeps the gradient's normalised mean square converging to a positive limit
    (`Prog.HomGrad.lift_bounded`). -/
theorem gradLimitOps_lift_bounded {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .gradient)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {κ' η' τ e : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ e) (B : ℝ)
    (hB : ∀ n, e n p.scale * p.atInit.readout.facK (e n) (p.atInit.gainK (e n)) ≤ B) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧
      BwdLift (I := I) p μ κ' η' τ e g.out := by
  obtain ⟨g, q, r, hg, hq, hm, h⟩ := gradLimitOps_row hc hi
  exact ⟨g, q, hg, hq, hm, h.lift_bounded hc μ hμ hκ hI hcl B hB⟩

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
    mean square converges at any rate ideal to a positive limit (`Prog.HomGrad.cv`). -/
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
    obtain ⟨g', q, r, hg', hq, hqm, h⟩ := gradLimitOps_row hc hl
    obtain rfl : g = g' := Option.some.inj (hgj.symm.trans hg')
    simp only [Prog.gradTie, Bool.and_eq_true] at ht
    obtain ⟨⟨htie, hrd⟩, hch⟩ := ht
    rw [rowOf_true, h.find, Option.map_some, Option.any_some] at hch
    obtain ⟨f, hf, hfe⟩ := bwdForm_eval hc htie (readsFrom_sound hrd) h.find (chainRow_sound hch)
    have he : (withLimit c).1.ops[j] = g := by simpa [withLimit, hgj] using (List.getElem?_eq_getElem hj).symm
    refine ⟨j, (Option.some.inj hg).symm, by simpa [Cert.statedFor, wholePremises, withLimit] using hs,
      p, g, q, r, f, hc, hgj, by rw [he], by rw [he, hq], hqm, h.find, hf, hfe, fun μ hμ hκ I s hI => ?_⟩
    obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
    exact h.cv hc μ hℓ (hne _) hκ hI
  · cases hg

end TensorEngine.Core.Netsor
