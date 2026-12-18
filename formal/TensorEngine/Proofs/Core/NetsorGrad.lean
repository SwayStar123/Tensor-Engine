/- The gradient route (`Core/NetsorLimit.lean`'s `gradOps`): a marked parameter's init gradient at its op's output is
   a `Prog.HomGrad` row, so the master theorem gives it a positive mean-square limit without random backward
   independence, and the lift carries it across the LP's bounded-gain rescalings. No row reads it until the lift at
   order-one logits is proved (`bwdRefusal`). -/
import TensorEngine.Proofs.Core.NetsorGain

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate
  TensorEngine.Core.Cert

variable {p : Prog}

/-- A `gradOps`-marked op has a drawn parameter (a matrix or a vector of the compiled program) whose op output's first
    gradient row is `HomGrad`. -/
theorem gradOps_row {c : Cert} (hc : compile c = .ok p) {i : ℕ} (hi : (gradOps c)[i]? = some true) :
    ∃ g q r, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧ p.HomGrad g.out r := by
  simp only [gradOps, Prog.gradOps, hc] at hi
  split_ifs at hi with hup
  · simp only [Bool.and_eq_true] at hup
    simp only [List.getElem?_map, Option.map_eq_some_iff] at hi
    obtain ⟨g, hg, hm⟩ := hi
    unfold Prog.gradMarked at hm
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
    exact ⟨g, q, r, hg, hpar, hq', hup.1, hup.2, hh, hro, hfind, hany⟩
  · simp [List.getElem?_replicate] at hi

/-- **The gradient route.** If `gradOps` marks op `i` of a certificate that compiles to `p`, its parameter `q` is a
    drawn matrix or vector and, for a model whose loss is the certificate's proved law and nonzero base constants, the
    init gradient at the op's output (the row `Prog.delta_spec` steps `q` by) has a mean square converging, at any
    rate ideal, to a positive limit. -/
theorem gradOps_sound {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hi : (gradOps c)[i]? = some true) (μ : Model) (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ (q ∈ p.mats ∨ q ∈ p.vecs) ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W g.out true x ^ 2) / n) L := by
  obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
  obtain ⟨g, q, r, hg, hq, hm, h⟩ := gradOps_row hc hi
  exact ⟨g, q, hg, hq, hm, h.cv hc μ hℓ (hne _) hκ hI⟩

/-- **The gradient route across the LP's rescalings**: at a marked op, every abc rescaling in the class whose logits
    gain stays bounded keeps the gradient's normalised mean square converging to a positive limit
    (`Prog.HomGrad.lift_bounded`). -/
theorem gradOps_lift_bounded {c : Cert} (hc : compile c = .ok p) {i : ℕ}
    (hi : (gradOps c)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {κ' η' τ e : ℕ → ℕ → ℝ} (hcl : BwdClass μ κ' η' τ e) (B : ℝ)
    (hB : ∀ n, e n p.scale * p.atInit.readout.facK (e n) (p.atInit.gainK (e n)) ≤ B) :
    ∃ g q, c.ops[i]? = some g ∧ g.param = some q ∧ BwdLift (I := I) p μ κ' η' τ e g.out := by
  obtain ⟨g, q, r, hg, hq, -, h⟩ := gradOps_row hc hi
  exact ⟨g, q, hg, hq, h.lift_bounded hc μ hμ hκ hI hcl B hB⟩

end TensorEngine.Core.Netsor
