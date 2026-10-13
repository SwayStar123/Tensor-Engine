/- The Gaussian (natural) form of the trained pre-norm stack theorems: the 2L + 2 init matrices are sd times matrices Z of
   independent standard Gaussians; the operator-norm event E is the intersection of the per-matrix events
   (`Trained.GaussEv`) over the embedding, the L blocks' two matrices and the readout. On E every init matrix has its
   operator-norm bound (`pnHop_of_gauss`), and the complement of E has probability at most the union bound: one tail
   (9 e^-8)^(fan-in + fan-out) per matrix, 2L + 2 of them. The bounded quantities are the trained network's own changes
   truncated to E (`EQT`); no truncated network is needed. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.ThmHalf
import TensorEngine.Proofs.TrainedRules.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp Trained

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-- The init matrices are sd times the Gaussian matrices Ze, Za l, Zb l (blocks l < L(N)), Zo. -/
def PNIsGauss (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ)
    (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ) (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ)
    (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ) : Prop :=
  (∀ N i j ω, M.We.W0 N i j ω = M.We.sd N * Ze N i j ω) ∧
  (∀ N, ∀ l < Lb N, ∀ i j ω, (M.Wa l).W0 N i j ω = (M.Wa l).sd N * Za l N i j ω) ∧
  (∀ N, ∀ l < Lb N, ∀ i j ω, (M.Wb l).W0 N i j ω = (M.Wb l).sd N * Zb l N i j ω) ∧
  (∀ N i j ω, M.Wo.W0 N i j ω = M.Wo.sd N * Zo N i j ω)

/-- The operator-norm event of all 2L + 2 Gaussian matrices. -/
def PNEvent (Lb : ℝ → ℕ) (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ)
    (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ) (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ)
    (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ) (N : ℝ) : Set (Ω N) :=
  GaussEv Ze N ∩ (⋂ l ∈ Finset.range (Lb N), (GaussEv (Za l) N ∩ GaussEv (Zb l) N)) ∩ GaussEv Zo N

theorem mem_pnEvent {Lb : ℝ → ℕ} {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ}
    {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ} {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ}
    {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ} {N : ℝ} {ω : Ω N} :
    ω ∈ PNEvent Lb Ze Za Zb Zo N ↔ ω ∈ GaussEv Ze N ∧
      (∀ l < Lb N, ω ∈ GaussEv (Za l) N ∧ ω ∈ GaussEv (Zb l) N) ∧ ω ∈ GaussEv Zo N := by
  simp only [PNEvent, Set.mem_inter_iff, Set.mem_iInter, Finset.mem_range]
  tauto

/-- **Gaussian init matrices have the operator-norm bounds on `PNEvent`.** -/
theorem pnHop_of_gauss {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ}
    {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ} {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ}
    {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ} (hg : PNIsGauss M Lb Ze Za Zb Zo) :
    PNHop M Lb (PNEvent Lb Ze Za Zb Zo) := by
  obtain ⟨he, ha, hb, ho⟩ := hg
  intro N ω hω
  obtain ⟨hωe, hωb, hωo⟩ := mem_pnEvent.1 hω
  refine ⟨?_, fun l hl => ⟨?_, ?_⟩, ?_⟩
  · have e : M.We.W0' N ω = fun i j => M.We.sd N * Ze N i j ω := funext fun i => funext fun j => he N i j ω
    rw [e]; exact opBound_of_gaussEv Ze (M.We.sd N) N ω hωe
  · have e : (M.Wa l).W0' N ω = fun i j => (M.Wa l).sd N * Za l N i j ω :=
      funext fun i => funext fun j => ha N l hl i j ω
    rw [e]; exact opBound_of_gaussEv (Za l) ((M.Wa l).sd N) N ω (hωb l hl).1
  · have e : (M.Wb l).W0' N ω = fun i j => (M.Wb l).sd N * Zb l N i j ω :=
      funext fun i => funext fun j => hb N l hl i j ω
    rw [e]; exact opBound_of_gaussEv (Zb l) ((M.Wb l).sd N) N ω (hωb l hl).2
  · have e : M.Wo.W0' N ω = fun i j => M.Wo.sd N * Zo N i j ω := funext fun i => funext fun j => ho N i j ω
    rw [e]; exact opBound_of_gaussEv Zo (M.Wo.sd N) N ω hωo

/-- The event's measurability and tail at ONE width (the Gaussian hypotheses of a block's matrices hold only for l < L(N)). -/
theorem measurableSet_gaussEv_at {m' nn : ℝ → ℕ} (Z : ∀ N, Fin (m' N) → Fin (nn N) → Ω N → ℝ) (N : ℝ)
    (hZ : ∀ i j, Measurable (Z N i j)) : MeasurableSet (GaussEv Z N) :=
  by
    let C : Set (Fin (m' N) → Fin (nn N) → ℝ) :=
      {M | ∀ u : Fin (nn N) → ℝ, ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((nn N : ℝ) + m' N) * ∑ j, u j ^ 2}
    have hC : IsClosed C := by
      have : C = ⋂ u : Fin (nn N) → ℝ, {M | ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((nn N : ℝ) + m' N) * ∑ j, u j ^ 2} := by
        ext M; simp [C]
      rw [this]
      refine isClosed_iInter fun u => isClosed_le ?_ continuous_const
      fun_prop
    have hmeas : Measurable fun ω : Ω N => fun i j => Z N i j ω :=
      measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => hZ i j
    exact hC.measurableSet.preimage hmeas

theorem measure_gaussEv_compl_at {m' nn : ℝ → ℕ} (Z : ∀ N, Fin (m' N) → Fin (nn N) → Ω N → ℝ) (N : ℝ)
    (hind : iIndepFun (fun q : Fin (m' N) × Fin (nn N) => Z N q.1 q.2))
    (hlaw : ∀ i j, HasLaw (Z N i j) (gaussianReal 0 1)) :
    volume (GaussEv Z N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (nn N + m' N)) :=
  Comp3.gaussian_rect_opNorm (Z N) hind hlaw

theorem measurableSet_pnEvent {Lb : ℝ → ℕ} {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ}
    {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ} {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ}
    {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j)) (N : ℝ) :
    MeasurableSet (PNEvent Lb Ze Za Zb Zo N) := by
  refine ((measurableSet_gaussEv Ze hme N).inter ?_).inter (measurableSet_gaussEv Zo hmo N)
  refine Finset.measurableSet_biInter _ fun l hl => ?_
  have hl' := Finset.mem_range.1 hl
  exact (measurableSet_gaussEv_at (Za l) N (hma N l hl')).inter (measurableSet_gaussEv_at (Zb l) N (hmb N l hl'))

/-- **The union bound**: P(E^c) ≤ one tail per matrix, 2 L + 2 of them. -/
theorem measure_pnEvent_compl {Lb : ℝ → ℕ} {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ}
    {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ} {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ}
    {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) (N : ℝ) :
    volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N)) := by
  have hsub : (PNEvent Lb Ze Za Zb Zo N)ᶜ ⊆ (GaussEv Ze N)ᶜ
      ∪ (⋃ l ∈ Finset.range (Lb N), ((GaussEv (Za l) N)ᶜ ∪ (GaussEv (Zb l) N)ᶜ)) ∪ (GaussEv Zo N)ᶜ := by
    intro ω hω
    by_contra hcon
    apply hω
    refine mem_pnEvent.2 ⟨?_, fun l hl => ?_, ?_⟩
    · by_contra h; exact hcon (Or.inl (Or.inl h))
    · refine ⟨?_, ?_⟩
      · by_contra h
        exact hcon (Or.inl (Or.inr (Set.mem_biUnion (Finset.mem_range.2 hl) (Or.inl h))))
      · by_contra h
        exact hcon (Or.inl (Or.inr (Set.mem_biUnion (Finset.mem_range.2 hl) (Or.inr h))))
    · by_contra h; exact hcon (Or.inr h)
  have h1 := measure_gaussEv_compl Ze hinde hlawe N
  have h3 := measure_gaussEv_compl Zo hindo hlawo N
  have hb : volume (⋃ l ∈ Finset.range (Lb N), ((GaussEv (Za l) N)ᶜ ∪ (GaussEv (Zb l) N)ᶜ))
      ≤ (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N))) := by
    refine (measure_biUnion_finset_le _ _).trans ?_
    calc ∑ l ∈ Finset.range (Lb N), volume ((GaussEv (Za l) N)ᶜ ∪ (GaussEv (Zb l) N)ᶜ)
        ≤ ∑ _l ∈ Finset.range (Lb N), 2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)) := by
          refine Finset.sum_le_sum fun l hl => ?_
          have hl' := Finset.mem_range.1 hl
          have ha := measure_gaussEv_compl_at (Za l) N (hinda N l hl') (hlawa N l hl')
          have hb' := measure_gaussEv_compl_at (Zb l) N (hindb N l hl') (hlawb N l hl')
          rw [add_comm (m N) (n N)] at hb'
          refine (measure_union_le _ _).trans ?_
          rw [two_mul]
          exact add_le_add ha hb'
      _ = _ := by simp
  calc volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ volume ((GaussEv Ze N)ᶜ
        ∪ (⋃ l ∈ Finset.range (Lb N), ((GaussEv (Za l) N)ᶜ ∪ (GaussEv (Zb l) N)ᶜ)) ∪ (GaussEv Zo N)ᶜ) :=
        measure_mono hsub
    _ ≤ volume ((GaussEv Ze N)ᶜ ∪ (⋃ l ∈ Finset.range (Lb N), ((GaussEv (Za l) N)ᶜ ∪ (GaussEv (Zb l) N)ᶜ)))
        + volume (GaussEv Zo N)ᶜ := measure_union_le _ _
    _ ≤ volume (GaussEv Ze N)ᶜ + volume (⋃ l ∈ Finset.range (Lb N), ((GaussEv (Za l) N)ᶜ ∪ (GaussEv (Zb l) N)ᶜ))
        + volume (GaussEv Zo N)ᶜ := add_le_add_left (measure_union_le _ _) _
    _ ≤ _ := by
        refine add_le_add (add_le_add ?_ hb) ?_
        · exact h1
        · exact h3

/-- **alpha = 1, Gaussian init, trained by Adam, no orthogonality hypothesis** (natural form). For ANY network of the
    shape (`PNNet`: L(N) blocks, the layers' steps and grown parts Adam's executed directions of arbitrary gradient
    sequences, `PNAdam`) whose init matrices are sd times independent standard Gaussian matrices and that satisfies the
    base hypotheses `PNBase0` with the engine's alpha = 1 scales: on the operator-norm event of all 2L + 2 matrices
    (probability at least 1 - the union bound) every tensor's and channel change's truncated expected mean square is
    at most a constant times N^(2 e) for the exponent e the kernel computes (`PreNorm.vals`). -/
theorem prenorm_trained_one_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_one hr ⟨H0, pnHop_of_gauss hg⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1/2, Gaussian init, trained by Adam, under the depth-sum hypothesis** (natural form): as
    `prenorm_trained_one_natural` with the engine's alpha = 1/2 scales (blocks' learning rate depth^-1/2 width^-1,
    branch multiplier depth^-1/2), plus `PNHalf0` on the operator-norm event: the matrices' measurability, the base
    point's forward orthogonality of each block's branch to the stream, and the depth-sum hypothesis on the trained
    network's propagated changes. -/
theorem prenorm_trained_half_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (Hh : PNHalf0 M Lb (PNEvent Lb Ze Za Zb Zo)) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half hr ⟨H0, pnHop_of_gauss hg⟩ ⟨Hh, measurableSet_pnEvent hme hma hmb hmo⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end TensorEngine.Rules.TrainedDeep
