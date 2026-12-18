/- The gradient route (`Core/NetsorLimit.lean`'s `limitOps .gradient`): a marked parameter's init gradient at its op's
   output is a `Prog.HomGrad` row, so the master theorem gives it a positive mean-square limit without random backward
   independence, and the lift carries it across the LP's bounded-gain rescalings. The update-attainment decision reads
   it at x* (`gradNode_route_sound`); the lift at order-one logits is unproved (`bwdRefusal`). -/
import TensorEngine.Core.Attained
import TensorEngine.Proofs.Core.NetsorGain

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate
  TensorEngine.Core.Cert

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
    base constants, the init gradient at the op's output (the same row, read at init) has a mean square converging, at
    any rate ideal, to a positive limit. -/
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

/-- `withLimit`'s gradient mask marks only ops `limitOps` marks for the gradient. -/
theorem withLimit_grad {c : Cert} {j : ℕ} (h : (withLimit c).1.limit.grad.getD j false = true) :
    (limitOps c .gradient)[j]? = some true := by
  simp only [withLimit, limitOf, limitOps] at h ⊢
  cases hc : compile c with
  | error e => simp [hc] at h
  | ok p =>
    simp only [hc] at h ⊢
    by_cases hu : (p.unshared && p.atInit.kinkFree) = true
    · simp only [hu, ite_true, List.getD_eq_getElem?_getD] at h
      cases hl : (Prog.limitOps p c .gradient)[j]? <;> simp_all
    · simp [hu] at h

/-- **The gradient route credits an attained gradient.** A node of the update-attainment decision on `withLimit`'s
    certificate (as `prepare` builds it) whose output gradient is read as attained directly (`routeGrad`) reads only the
    stated `limitPremise`, and its op's init gradient at that output, for a model whose loss is the certificate's proved
    law under Gaussian init draws with nonzero base constants, has a mean square converging at any rate ideal to a
    positive limit (`gradLimitOps_sound`). -/
theorem gradNode_route_sound {c : Cert} {nd : Gradient.Node Source} {ps : List Source}
    (hn : nd ∈ gradNodes (withLimit c).1) (hg : nd.grad = some ps) :
    ∃ j, ps = [{ premise := limitPremise, site := some (j, .gradient) }] ∧
      (withLimit c).1.statedAny limitPremise = true ∧ ∃ p, compile c = .ok p ∧
      ∀ μ : Model, μ.Proved c → (∀ q < p.params.length, μ.κ q ≠ 0) → ∀ {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ},
        RateIdeal I s → ∃ g q, c.ops[j]? = some g ∧ g.out = nd.out ∧ nd.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧
          ∃ L : ℝ, 0 < L ∧
            CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W g.out true x ^ 2) / n) L := by
  obtain ⟨j, hj, rfl⟩ := List.mem_mapIdx.mp hn
  simp only [gradNode, routeGrad] at hg ⊢
  split at hg
  · rename_i hr
    simp only [Bool.and_eq_true] at hr
    obtain ⟨⟨hm, hs⟩, -⟩ := hr
    have hl := withLimit_grad hm
    cases hc : compile c with
    | error e =>
      have hj' : j < c.ops.length := by simpa [withLimit] using hj
      simp [limitOps, hc, hj'] at hl
    | ok p =>
      refine ⟨j, (Option.some.inj hg).symm, hs, p, rfl, fun μ hμ hκ I s hI => ?_⟩
      obtain ⟨g, q, hgj, hq, hm, L, hL, hcv⟩ := gradLimitOps_sound hc hl μ hμ hκ hI
      have he : (withLimit c).1.ops[j] = g := by simpa [withLimit, hgj] using (List.getElem?_eq_getElem hj).symm
      exact ⟨g, q, hgj, by rw [he], by rw [he, hq], hm, L, hL, hcv⟩
  · cases hg

end TensorEngine.Core.Netsor
