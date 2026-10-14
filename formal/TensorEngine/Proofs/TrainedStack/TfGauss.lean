/- The Gaussian (natural) form of the trained transformer theorem: the init matrices are sd times matrices Z of
   independent standard Gaussians (the embedding, and every block's W_q, W_k, W_v, W_o, W_up, W_down); the operator-norm
   event is the intersection of the per-matrix events (`Trained.GaussEv`), on which every init matrix has its bound
   (`ptHop_of_gauss`), and its complement has probability at most the union bound, one tail (9 e^-8)^(fan-in + fan-out)
   per matrix, 6L + 1 of them (`measure_ptEvent_compl`). -/
import TensorEngine.Proofs.TrainedStack.TfNet
import TensorEngine.Proofs.TrainedDeep.Gauss

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp Trained

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m D : ℝ → ℕ} {H : ℕ} {A : Finset String} {r : String → ℝ}

/-- The init matrices' Gaussian matrices: the embedding's and, per block, the attention's and the MLP's. -/
structure PTZ (Ω : ℝ → Type) (d0 n m : ℝ → ℕ) where
  e : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ
  q : ℕ → ∀ N, Fin (n N) → Fin (n N) → Ω N → ℝ
  k : ℕ → ∀ N, Fin (n N) → Fin (n N) → Ω N → ℝ
  v : ℕ → ∀ N, Fin (n N) → Fin (n N) → Ω N → ℝ
  o : ℕ → ∀ N, Fin (n N) → Fin (n N) → Ω N → ℝ
  u : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ
  d : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ

/-- The init matrices are sd times the Gaussian matrices (blocks l < L(N)). -/
def PTIsGauss (Mt : PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (Z : PTZ Ω d0 n m) : Prop :=
  (∀ N i j ω, Mt.We.W0 N i j ω = Mt.We.sd N * Z.e N i j ω) ∧
  (∀ N, ∀ l < Lb N, ∀ i j ω, (Mt.Wq l).W0 N i j ω = (Mt.Wq l).sd N * Z.q l N i j ω ∧
    (Mt.Wk l).W0 N i j ω = (Mt.Wk l).sd N * Z.k l N i j ω ∧ (Mt.Wv l).W0 N i j ω = (Mt.Wv l).sd N * Z.v l N i j ω ∧
    (Mt.Wo l).W0 N i j ω = (Mt.Wo l).sd N * Z.o l N i j ω) ∧
  (∀ N, ∀ l < Lb N, ∀ i j ω, (Mt.Wu l).W0 N i j ω = (Mt.Wu l).sd N * Z.u l N i j ω) ∧
  (∀ N, ∀ l < Lb N, ∀ i j ω, (Mt.Wd l).W0 N i j ω = (Mt.Wd l).sd N * Z.d l N i j ω)

/-- One block's six per-matrix events. -/
def blockEv (Z : PTZ Ω d0 n m) (l : ℕ) (N : ℝ) : Set (Ω N) :=
  GaussEv (Z.q l) N ∩ GaussEv (Z.k l) N ∩ GaussEv (Z.v l) N ∩ GaussEv (Z.o l) N ∩ GaussEv (Z.u l) N ∩
    GaussEv (Z.d l) N

/-- The operator-norm event of all 6L + 1 Gaussian matrices. -/
def PTEvent (Lb : ℝ → ℕ) (Z : PTZ Ω d0 n m) (N : ℝ) : Set (Ω N) :=
  GaussEv Z.e N ∩ ⋂ l ∈ Finset.range (Lb N), blockEv Z l N

theorem mem_ptEvent {Lb : ℝ → ℕ} {Z : PTZ Ω d0 n m} {N : ℝ} {ω : Ω N} :
    ω ∈ PTEvent Lb Z N ↔ ω ∈ GaussEv Z.e N ∧ ∀ l < Lb N, ω ∈ blockEv Z l N := by
  simp only [PTEvent, Set.mem_inter_iff, Set.mem_iInter, Finset.mem_range]

theorem opBound_of_eq {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} {Z : ∀ N, Fin (m' N) → Fin (nn N) → Ω N → ℝ} {N : ℝ}
    {ω : Ω N} (h : ∀ i j, L.W0 N i j ω = L.sd N * Z N i j ω) (hω : ω ∈ GaussEv Z N) :
    OpBound (m' N) (nn N) (64 * L.sd N ^ 2) (L.W0' N ω) := by
  have e : L.W0' N ω = fun i j => L.sd N * Z N i j ω := funext fun i => funext fun j => h i j
  rw [e]
  exact opBound_of_gaussEv Z (L.sd N) N ω hω

/-- **Gaussian init matrices have their operator-norm bounds on `PTEvent`.** -/
theorem ptHop_of_gauss {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ} {Z : PTZ Ω d0 n m} (hg : PTIsGauss Mt Lb Z) :
    PTHop Mt Lb (PTEvent Lb Z) := by
  obtain ⟨he, ha, hu, hd⟩ := hg
  refine ⟨fun N ω hω l hl => ?_, fun N ω hω => ⟨?_, fun l hl => ⟨?_, ?_⟩⟩⟩
  · obtain ⟨-, hb⟩ := mem_ptEvent.1 hω
    obtain ⟨⟨⟨⟨⟨hq, hk⟩, hv⟩, ho⟩, -⟩, -⟩ := hb l hl
    exact ⟨opBound_of_eq (fun i j => (ha N l hl i j ω).1) hq, opBound_of_eq (fun i j => (ha N l hl i j ω).2.1) hk,
      opBound_of_eq (fun i j => (ha N l hl i j ω).2.2.1) hv, opBound_of_eq (fun i j => (ha N l hl i j ω).2.2.2) ho⟩
  · exact opBound_of_eq (fun i j => he N i j ω) (mem_ptEvent.1 hω).1
  · exact opBound_of_eq (fun i j => hu N l hl i j ω) ((mem_ptEvent.1 hω).2 l hl).1.2
  · exact opBound_of_eq (fun i j => hd N l hl i j ω) ((mem_ptEvent.1 hω).2 l hl).2

/-- The Gaussian matrices' independence and laws (blocks l < L(N)). -/
def PTLaw (Lb : ℝ → ℕ) (Z : PTZ Ω d0 n m) : Prop :=
  (∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Z.e N q.1 q.2) ∧ ∀ i j, HasLaw (Z.e N i j) (gaussianReal 0 1)) ∧
  ∀ N, ∀ l < Lb N,
    (iIndepFun (fun q : Fin (n N) × Fin (n N) => Z.q l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.q l N i j) (gaussianReal 0 1)) ∧
    (iIndepFun (fun q : Fin (n N) × Fin (n N) => Z.k l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.k l N i j) (gaussianReal 0 1)) ∧
    (iIndepFun (fun q : Fin (n N) × Fin (n N) => Z.v l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.v l N i j) (gaussianReal 0 1)) ∧
    (iIndepFun (fun q : Fin (n N) × Fin (n N) => Z.o l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.o l N i j) (gaussianReal 0 1)) ∧
    (iIndepFun (fun q : Fin (m N) × Fin (n N) => Z.u l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.u l N i j) (gaussianReal 0 1)) ∧
    (iIndepFun (fun q : Fin (n N) × Fin (m N) => Z.d l N q.1 q.2) ∧ ∀ i j, HasLaw (Z.d l N i j) (gaussianReal 0 1))

/-- The union bound's tail: one term (9 e^-8)^(fan-in + fan-out). -/
noncomputable def gtail (a b : ℕ) : ENNReal := ENNReal.ofReal ((9 * Real.exp (-8)) ^ (a + b))

/-- **The union bound**: P(E^c) ≤ the embedding's tail + L (4 attention tails + 2 MLP tails). -/
theorem measure_ptEvent_compl {Lb : ℝ → ℕ} {Z : PTZ Ω d0 n m} (hz : PTLaw Lb Z) (N : ℝ) :
    volume (PTEvent Lb Z N)ᶜ ≤ gtail (d0 N) (n N) + (Lb N : ENNReal) * (4 * gtail (n N) (n N) + 2 * gtail (n N) (m N)) := by
  have hsub : (PTEvent Lb Z N)ᶜ ⊆ (GaussEv Z.e N)ᶜ ∪ ⋃ l ∈ Finset.range (Lb N), (blockEv Z l N)ᶜ := by
    intro ω hω
    simp only [PTEvent, Set.compl_inter, Set.compl_iInter, Set.mem_union, Set.mem_iUnion] at hω
    simpa only [Set.mem_union, Set.mem_iUnion] using hω
  have hb : ∀ l < Lb N, volume (blockEv Z l N)ᶜ ≤ 4 * gtail (n N) (n N) + 2 * gtail (n N) (m N) := by
    intro l hl
    obtain ⟨⟨iq, lq⟩, ⟨ik, lk⟩, ⟨iv, lv⟩, ⟨io, lo⟩, ⟨iu, lu⟩, ⟨id, ld⟩⟩ := hz.2 N l hl
    have tq := measure_gaussEv_compl_at (Z.q l) N iq lq
    have tk := measure_gaussEv_compl_at (Z.k l) N ik lk
    have tv := measure_gaussEv_compl_at (Z.v l) N iv lv
    have tO := measure_gaussEv_compl_at (Z.o l) N io lo
    have tu := measure_gaussEv_compl_at (Z.u l) N iu lu
    have td := measure_gaussEv_compl_at (Z.d l) N id ld
    rw [add_comm (m N) (n N)] at td
    have e : (blockEv Z l N)ᶜ = (GaussEv (Z.q l) N)ᶜ ∪ (GaussEv (Z.k l) N)ᶜ ∪ (GaussEv (Z.v l) N)ᶜ
        ∪ (GaussEv (Z.o l) N)ᶜ ∪ (GaussEv (Z.u l) N)ᶜ ∪ (GaussEv (Z.d l) N)ᶜ := by
      simp only [blockEv, Set.compl_inter]
    rw [e]
    have u := fun s t : Set (Ω N) => measure_union_le (μ := (volume : Measure (Ω N))) s t
    calc _ ≤ volume (GaussEv (Z.q l) N)ᶜ + volume (GaussEv (Z.k l) N)ᶜ + volume (GaussEv (Z.v l) N)ᶜ
          + volume (GaussEv (Z.o l) N)ᶜ + volume (GaussEv (Z.u l) N)ᶜ + volume (GaussEv (Z.d l) N)ᶜ := by
          refine (u _ _).trans ?_
          gcongr
          refine (u _ _).trans ?_
          gcongr
          refine (u _ _).trans ?_
          gcongr
          refine (u _ _).trans ?_
          gcongr
          exact u _ _
      _ ≤ gtail (n N) (n N) + gtail (n N) (n N) + gtail (n N) (n N) + gtail (n N) (n N) + gtail (n N) (m N)
          + gtail (n N) (m N) := by
          simp only [gtail]
          gcongr
      _ = 4 * gtail (n N) (n N) + 2 * gtail (n N) (m N) := by ring
  calc volume (PTEvent Lb Z N)ᶜ ≤ volume ((GaussEv Z.e N)ᶜ ∪ ⋃ l ∈ Finset.range (Lb N), (blockEv Z l N)ᶜ) :=
        measure_mono hsub
    _ ≤ volume (GaussEv Z.e N)ᶜ + volume (⋃ l ∈ Finset.range (Lb N), (blockEv Z l N)ᶜ) := measure_union_le _ _
    _ ≤ gtail (d0 N) (n N) + ∑ l ∈ Finset.range (Lb N), volume (blockEv Z l N)ᶜ :=
        add_le_add (measure_gaussEv_compl_at Z.e N (hz.1 N).1 (hz.1 N).2) (measure_biUnion_finset_le _ _)
    _ ≤ gtail (d0 N) (n N) + ∑ _l ∈ Finset.range (Lb N), (4 * gtail (n N) (n N) + 2 * gtail (n N) (m N)) := by
        gcongr with l hl
        exact hb l (Finset.mem_range.1 hl)
    _ = _ := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]

/-- **The trained transformer stack at alpha = 1, Gaussian init, Adam** (natural form): `tf_trained_one` on the
    operator-norm event of the 6L + 1 Gaussian init matrices, whose complement has probability at most the union bound. -/
theorem tf_trained_one_natural (hr : ∀ a, 0 ≤ r a) {Mt : PNTf Ω d0 n m H D} {Lb : ℝ → ℕ}
    (Ht : PTAdamW Mt Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) 0) {Z : PTZ Ω d0 n m} (hg : PTIsGauss Mt Lb Z)
    (hz : PTLaw Lb Z) (Cx : ℝ) :
    (∃ S Xs : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ PTEvent Lb Z N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ),
      (∀ i, ms (d0 N) (X i) ≤ Cx) → ∀ j ≤ 2 * Lb N,
        mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) ≤ S ∧
          mxs T (n N) (Mt.fwd false N ω X j) ≤ Xs) ∧
    ∀ N : ℝ, volume (PTEvent Lb Z N)ᶜ ≤ gtail (d0 N) (n N)
      + (Lb N : ENNReal) * (4 * gtail (n N) (n N) + 2 * gtail (n N) (m N)) :=
  ⟨tf_trained_one hr Ht (ptHop_of_gauss hg) Cx, measure_ptEvent_compl hz⟩

end TensorEngine.Rules.TrainedDeep
