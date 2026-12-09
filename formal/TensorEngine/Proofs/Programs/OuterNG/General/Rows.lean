/- G10's two legs for every Def 2.6.1 program on Setup 2.6.4 (Part I §§2, 8): scalar freezing on one draw
   (`nexort_rows_scalar_lp_rate`) and non-Gaussian vs Gaussian draws at frozen scalars (`nexort_rows_nongaussian`). -/
import TensorEngine.Proofs.Programs.OuterNG.Concentration
import TensorEngine.Proofs.Programs.OuterNG.General.Cells
import TensorEngine.Proofs.Programs.OuterNG.General.Moments
import TensorEngine.Proofs.Programs.OuterNG.General.Perturb
import TensorEngine.Proofs.Programs.OuterNG.Gluing
import TensorEngine.Proofs.Programs.OuterNG.Staged.Coupling

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

section ScalarRate

variable {M V d a b : ℕ} {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]

/-- Scalar freezing for every smooth program (Part I §1.1): on Setup 2.6.4 draws, rows at `L^p`-root-rate scalars
    stay at that rate from rows at the limit `c'`, pathwise on the same draw. -/
theorem nexort_rows_scalar_lp_rate (N : Nexort M V d a b) (hS : N.Smooth) {E : EntryLaws M}
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    {c : ℕ → S → Fin b → ℝ} {c' : Fin b → ℝ} (hc : LpRootRate μ fun n ω => ‖c n ω - c'‖)
    (hm : ∀ n, AEMeasurable (c n) μ) :
    LpRootRate μ fun n ω =>
      traceDistance ((N.prog hS.pl).rows a (c n ω) (X n ω)) ((N.prog hS.pl).rows a c' (X n ω)) :=
  smooth_rows_scalar_lp_rate (N.prog_smooth hS hS.pl) hX hc hm

end ScalarRate

section FrozenNonGaussian

variable {M : ℕ}

/-- Non-degeneracy (Part I §2 Def 2.2): per `(w, t)`, the `(w, t)`-MatMul input kets `ketIn` are L²-linearly
    independent; `ketIn` carries the MatMul scale, so a scale-0 MatMul counts as degenerate. -/
def NonDegenerateKets {V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) : Prop :=
  ∀ (w : Fin M) (t : Bool) (u : Fin K → ℝ),
    (∀ k : Fin K, u k ≠ 0 → ∃ s, P.step k = .matMul w t s) →
    (∫ ξ, (∑ k : Fin K, u k * P.encoded.ketIn c ξ k) ^ 2 ∂stdPi K) = 0 → u = 0

/-- **Corollary G10** at frozen scalars (Part I §8): for every smooth prefix of length `K` and column selection,
    the Setup 2.6.4 and Setup 2.6.3 laws are `Õ(n^(-1/2))` apart in tensor `W_q`. -/
def FrozenG10 (E : EntryLaws M) (V d K : ℕ) : Prop :=
  ∀ (P : PrimitiveProgram M V d), SmoothPrefix P.encoded K → ∀ (c : Fin d → ℝ) {m : ℕ}
    (σ : Fin m → Fin (K + K)) {q : ℝ}, 1 ≤ q → ∀ {ε : ℝ}, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) atTop (𝓝 0)

private lemma tensorWasserstein_self {n k : ℕ} {q : ℝ} (hq : 0 < q) (ν : Measure (Rows n k)) :
    tensorWasserstein q ν ν = 0 := by
  refine le_antisymm ?_ zero_le
  let diag : Rows n k → Rows n k × Rows n k := fun R => (R, R)
  have hdiag : Measurable diag := measurable_id.prodMk measurable_id
  have h1 : (ν.map diag).map Prod.fst = ν := by
    rw [Measure.map_map measurable_fst hdiag]
    exact Measure.map_id
  have h2 : (ν.map diag).map Prod.snd = ν := by
    rw [Measure.map_map measurable_snd hdiag]
    exact Measure.map_id
  refine (tensorWasserstein_le hq h1 h2).trans ?_
  rw [eLpNorm_map_measure measurable_traceDistance.aestronglyMeasurable hdiag.aemeasurable]
  have h0 : (fun v : Rows n k × Rows n k => traceDistance v.1 v.2) ∘ diag = fun _ => 0 := by
    funext R
    simp only [Function.comp_apply, diag, traceDistance, sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero,
      not_false_eq_true, zero_pow, Finset.sum_const_zero, zero_div, Real.sqrt_zero]
  rw [h0, eLpNorm_fun_zero]

private lemma traceDistance_symm {n k : ℕ} (A B : Rows n k) : traceDistance A B = traceDistance B A := by
  unfold traceDistance Stab.ms
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun α _ => ?_
  ring

/-- **Corollary G10, base case** (Part I §8): with no MatMul lines below `K`, the Setup 2.6.4 and Setup 2.6.3
    laws coincide identically. -/
theorem frozen_g10_no_matMul {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (E : EntryLaws M) (c : Fin d → ℝ)
    (hno : ∀ k < K, ∀ w t s, P.step k ≠ .matMul w t s) {m : ℕ} (σ : Fin m → Fin (K + K))
    {q : ℝ} (hq : 1 ≤ q) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) atTop (𝓝 0) := by
  have heq (n : ℕ) :
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j)) =
        (primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j) := by
    let f : (Fin n → Fin V → ℝ) → Rows n m := fun x₀ α j => P.rows K c (x₀, 0) α (σ j)
    have hf : Measurable f :=
      measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
        (measurable_pi_apply (σ j)).comp ((measurable_pi_apply α).comp
          ((measurable_rows P K c n).comp (measurable_id.prodMk measurable_const)))
    have hcomp : (fun x : PrimitiveDraw M V n => fun α j => P.rows K c x α (σ j)) = f ∘ Prod.fst := by
      funext x α j
      have hr : P.rows K c x = P.rows K c (x.1, 0) :=
        rows_congr_draw P c rfl fun k hk w t s hs => absurd hs (hno k hk w t s)
      simp only [Function.comp_apply, f, hr]
    have : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
      unfold Univ.prodLaw
      infer_instance
    have hfstE : MeasurePreserving Prod.fst (drawLaw E V n) (Measure.pi fun _ : Fin n => stdPi V) :=
      measurePreserving_fst
    have hfstG : MeasurePreserving Prod.fst (primitiveLaw M V n) (Measure.pi fun _ : Fin n => stdPi V) :=
      measurePreserving_fst
    rw [hcomp, ← Measure.map_map hf measurable_fst, ← Measure.map_map hf measurable_fst, hfstE.map_eq, hfstG.map_eq]
  have hzero : (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) = fun _ => 0 := by
    funext n
    rw [heq n, tensorWasserstein_self (zero_lt_one.trans_le hq), mul_zero]
  rw [hzero]
  exact tendsto_const_nhds

/-- **Theorem T, conditional coupling** (Part I §§3–8): for a non-degenerate smooth frozen prefix, off an
    `x⁰`-bad event of probability `≤ C_B n^(-M_pow)`, conditional `W_q` of `S(W)` and `S(G)` is `≤ C n^(-1/2+δ)`. -/
theorem theorem_T_cond {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (hnd : NonDegenerateKets P K c)
    {q : ℝ} (hq : 1 ≤ q) {δ : ℝ} (hδ : 0 < δ) (M_pow : ℕ) :
    ∃ (B : ∀ n, Set (Fin n → Fin V → ℝ)) (C_B C : ℝ),
      (∀ n, MeasurableSet (B n)) ∧
      (∀ᶠ n in atTop, (Measure.pi fun _ : Fin n => stdPi V) (B n) ≤
        ENNReal.ofReal (C_B * (n : ℝ) ^ (-(M_pow : ℝ)))) ∧
      (∀ᶠ n in atTop, ∀ x₀ ∉ B n, tensorWasserstein q
        ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
        ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) ≤
          ENNReal.ofReal (C * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ))) := by
  -- Remaining: Malliavin divergence / Meyer inequalities, AGS Thm 8.3.1, and Talagrand / Latała concentration.
  sorry

/-- **Theorem T, glued coupling** (Part I §8): `theorem_T_cond` at countable x⁰-cell representatives, glued over x⁰
    (`exists_cell_coupling`), gives a joint `(x⁰, S(W), S(G))` coupling with exact marginals and `L^p` cost
    `≤ C n^(-1/2 + δ)`. -/
theorem theorem_T {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (hnd : NonDegenerateKets P K c)
    {p : ℝ} (hp : 1 ≤ p) {δ : ℝ} (hδ : 0 < δ) :
    ∃ (π : ∀ n, Measure ((Fin n → Fin V → ℝ) × Rows n K × Rows n K)) (C : ℝ),
      (∀ n, IsProbabilityMeasure (π n)) ∧
      (∀ n, (π n).map (fun z => (z.1, z.2.1)) =
        (drawLaw E V n).map fun x => (x.1, matMulOutputs P K c x)) ∧
      (∀ n, (π n).map (fun z => (z.1, z.2.2)) =
        (primitiveLaw M V n).map fun x => (x.1, matMulOutputs P K c x)) ∧
      (∀ᶠ n in atTop, eLpNorm (fun z => traceDistance z.2.1 z.2.2) (ENNReal.ofReal p) (π n) ≤
        ENNReal.ofReal (C * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ))) := by
  obtain ⟨_B, _C_B, _C, _hBm, _hBprob, _hcond⟩ :=
    theorem_T_cond P hs E c hnd hp hδ ⌈p * (1 + 2 * δ)⌉₊
  -- Remaining: measurable selection of W_p plans off `_B n`, independent coupling on `_B n`, gluing over `x⁰`.
  sorry

/-- Carrier space of Theorem T's glued `(x⁰, S(W), S(G))` coupling. -/
private abbrev CouplingSpace (V K n : ℕ) := (Fin n → Fin V → ℝ) × Rows n K × Rows n K

/-- Pushing a coupling marginal of `(x⁰, S(x))` through the W-free replay `Φ` recovers the law of `P.rows K c`. -/
private lemma replay_marginal_law {V d K n : ℕ} (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} {L : Measure (PrimitiveDraw M V n)}
    {proj : Ω → (Fin n → Fin V → ℝ) × Rows n K} (hproj : Measurable proj)
    (hmarg : ν.map proj = L.map fun x => (x.1, matMulOutputs P K c x)) :
    ν.map (fun z => wFreeRows P K c (proj z).1 (proj z).2 K) = L.map (P.rows K c) := by
  have hΦ : Measurable fun p : (Fin n → Fin V → ℝ) × Rows n K => wFreeRows P K c p.1 p.2 K :=
    measurable_wFreeRows P K c n K
  have hmapS : Measurable fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x) :=
    measurable_fst.prodMk (measurable_matMulOutputs P K c n)
  have hreplay : (fun p : (Fin n → Fin V → ℝ) × Rows n K => wFreeRows P K c p.1 p.2 K) ∘
      (fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x)) = P.rows K c :=
    funext fun x => wFreeRows_matMulOutputs P K c x le_rfl
  calc ν.map (fun z => wFreeRows P K c (proj z).1 (proj z).2 K)
      = (ν.map proj).map (fun p => wFreeRows P K c p.1 p.2 K) := (Measure.map_map hΦ hproj).symm
    _ = (L.map fun x => (x.1, matMulOutputs P K c x)).map (fun p => wFreeRows P K c p.1 p.2 K) := by rw [hmarg]
    _ = L.map ((fun p : (Fin n → Fin V → ℝ) × Rows n K => wFreeRows P K c p.1 p.2 K) ∘
          fun x => (x.1, matMulOutputs P K c x)) := Measure.map_map hΦ hmapS
    _ = L.map (P.rows K c) := by rw [hreplay]

/-- Transfer an `Õ(1)` sup-norm bound along equality of pushforward row laws. -/
private lemma otilde_norm_of_map_eq {V d K : ℕ} (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ν : ∀ n, Measure (Ω n)}
    {L : ∀ n, Measure (PrimitiveDraw M V n)} {F : ∀ n, Ω n → Rows n (K + K)}
    (hF : ∀ n, Measurable (F n)) (hlaw : ∀ n, (ν n).map (F n) = (L n).map (P.rows K c))
    (hmax : OTilde L 0 fun _ x => ‖P.rows K c x‖) :
    OTilde ν 0 fun n z => ‖F n z‖ := fun p hp δ hδ => by
  obtain ⟨C, hC⟩ := hmax p hp δ hδ
  refine ⟨C, hC.mono fun n hn => ?_⟩
  have h1 : eLpNorm (fun R : Rows n (K + K) => ‖R‖) (ENNReal.ofReal p) ((ν n).map (F n)) =
      eLpNorm (fun z => ‖F n z‖) (ENNReal.ofReal p) (ν n) :=
    eLpNorm_map_measure continuous_norm.aestronglyMeasurable (hF n).aemeasurable
  have h2 : eLpNorm (fun R : Rows n (K + K) => ‖R‖) (ENNReal.ofReal p) ((L n).map (P.rows K c)) =
      eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal p) (L n) :=
    eLpNorm_map_measure continuous_norm.aestronglyMeasurable (measurable_rows P K c n).aemeasurable
  rw [hlaw n] at h1
  exact (h1.symm.trans h2).trans_le hn

/-- Single-width Π-Lipschitz + Hölder bound on `tensorWasserstein q` for a replayed `(x⁰, S, S')` coupling. -/
private lemma tensorWasserstein_replay_le {V d K m n : ℕ} (P : PrimitiveProgram M V d) (c : Fin d → ℝ)
    (σ : Fin m → Fin (K + K)) {q : ℝ} (hq : 1 ≤ q) {A : ℝ} {D : ℕ} (hA : 0 ≤ A)
    (hlip : ∀ (x₀ : Fin n → Fin V → ℝ) (S S' : Rows n K),
      traceDistance (wFreeRows P K c x₀ S K) (wFreeRows P K c x₀ S' K) ≤
        A * (1 + ‖c‖ + ‖wFreeRows P K c x₀ S K‖ + ‖wFreeRows P K c x₀ S' K‖) ^ D * traceDistance S S')
    {L₁ L₂ : Measure (PrimitiveDraw M V n)} {π : Measure (CouplingSpace V K n)}
    (hΦ₁_law : π.map (fun z => wFreeRows P K c z.1 z.2.1 K) = L₁.map (P.rows K c))
    (hΦ₂_law : π.map (fun z => wFreeRows P K c z.1 z.2.2 K) = L₂.map (P.rows K c)) :
    tensorWasserstein q (L₁.map fun x α j => P.rows K c x α (σ j))
        (L₂.map fun x α j => P.rows K c x α (σ j)) ≤
      ENNReal.ofReal (Real.sqrt m * A) *
        (eLpNorm (fun z => |1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖| ^ (D + 1))
            (2 * ENNReal.ofReal q) π *
          eLpNorm (fun z => traceDistance z.2.1 z.2.2) (2 * ENNReal.ofReal q) π) := by
  have hq0 : 0 < q := zero_lt_one.trans_le hq
  have : ENNReal.HolderTriple (2 * ENNReal.ofReal q) (2 * ENNReal.ofReal q) (ENNReal.ofReal q) := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  have hsel : Measurable fun R : Rows n (K + K) => fun α j => R α (σ j) :=
    measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (σ j)).comp (measurable_pi_apply α)
  have hΦ₁ : Measurable fun z : CouplingSpace V K n => wFreeRows P K c z.1 z.2.1 K :=
    (measurable_wFreeRows P K c n K).comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))
  have hΦ₂ : Measurable fun z : CouplingSpace V K n => wFreeRows P K c z.1 z.2.2 K :=
    (measurable_wFreeRows P K c n K).comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))
  have hpair : Measurable fun z : CouplingSpace V K n =>
      ((fun α j => wFreeRows P K c z.1 z.2.1 K α (σ j)),
       (fun α j => wFreeRows P K c z.1 z.2.2 K α (σ j))) :=
    (hsel.comp hΦ₁).prodMk (hsel.comp hΦ₂)
  have hγ₁ : (π.map fun z : CouplingSpace V K n =>
      ((fun α j => wFreeRows P K c z.1 z.2.1 K α (σ j)),
       (fun α j => wFreeRows P K c z.1 z.2.2 K α (σ j)))).map Prod.fst =
      L₁.map fun x α j => P.rows K c x α (σ j) := by
    calc _ = π.map ((fun R : Rows n (K + K) => fun α j => R α (σ j)) ∘
              fun z => wFreeRows P K c z.1 z.2.1 K) := Measure.map_map measurable_fst hpair
      _ = (π.map fun z => wFreeRows P K c z.1 z.2.1 K).map fun R α j => R α (σ j) :=
          (Measure.map_map hsel hΦ₁).symm
      _ = (L₁.map (P.rows K c)).map fun R α j => R α (σ j) := by rw [hΦ₁_law]
      _ = L₁.map ((fun R : Rows n (K + K) => fun α j => R α (σ j)) ∘ P.rows K c) :=
          Measure.map_map hsel (measurable_rows P K c n)
  have hγ₂ : (π.map fun z : CouplingSpace V K n =>
      ((fun α j => wFreeRows P K c z.1 z.2.1 K α (σ j)),
       (fun α j => wFreeRows P K c z.1 z.2.2 K α (σ j)))).map Prod.snd =
      L₂.map fun x α j => P.rows K c x α (σ j) := by
    calc _ = π.map ((fun R : Rows n (K + K) => fun α j => R α (σ j)) ∘
              fun z => wFreeRows P K c z.1 z.2.2 K) := Measure.map_map measurable_snd hpair
      _ = (π.map fun z => wFreeRows P K c z.1 z.2.2 K).map fun R α j => R α (σ j) :=
          (Measure.map_map hsel hΦ₂).symm
      _ = (L₂.map (P.rows K c)).map fun R α j => R α (σ j) := by rw [hΦ₂_law]
      _ = L₂.map ((fun R : Rows n (K + K) => fun α j => R α (σ j)) ∘ P.rows K c) :=
          Measure.map_map hsel (measurable_rows P K c n)
  have hWle : tensorWasserstein q (L₁.map fun x α j => P.rows K c x α (σ j))
      (L₂.map fun x α j => P.rows K c x α (σ j)) ≤
      eLpNorm (fun z : CouplingSpace V K n =>
        traceDistance (fun α j => wFreeRows P K c z.1 z.2.1 K α (σ j))
          (fun α j => wFreeRows P K c z.1 z.2.2 K α (σ j))) (ENNReal.ofReal q) π :=
    (tensorWasserstein_le hq0 hγ₁ hγ₂).trans_eq
      (eLpNorm_map_measure measurable_traceDistance.aestronglyMeasurable hpair.aemeasurable)
  have hpt (z : CouplingSpace V K n) :
      ‖traceDistance (fun α j => wFreeRows P K c z.1 z.2.1 K α (σ j))
        (fun α j => wFreeRows P K c z.1 z.2.2 K α (σ j))‖ ≤
      (Real.sqrt m * A) *
        (|1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖| ^ (D + 1) *
          traceDistance z.2.1 z.2.2) := by
    rw [Real.norm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
    have h1 := traceDistance_cols_le σ (wFreeRows P K c z.1 z.2.1 K) (wFreeRows P K c z.1 z.2.2 K)
    have h2 := hlip z.1 z.2.1 z.2.2
    set b := 1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖
    have hb1 : 1 ≤ b := by
      dsimp only [b]
      linarith [norm_nonneg c, norm_nonneg (wFreeRows P K c z.1 z.2.1 K),
        norm_nonneg (wFreeRows P K c z.1 z.2.2 K)]
    have h3 : b ^ D ≤ |b| ^ (D + 1) := by
      rw [abs_of_nonneg (zero_le_one.trans hb1)]
      exact pow_le_pow_right₀ hb1 D.le_succ
    have h4 : A * b ^ D * traceDistance z.2.1 z.2.2 ≤ A * |b| ^ (D + 1) * traceDistance z.2.1 z.2.2 :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h3 hA) (Real.sqrt_nonneg _)
    calc traceDistance (fun α j => wFreeRows P K c z.1 z.2.1 K α (σ j))
          (fun α j => wFreeRows P K c z.1 z.2.2 K α (σ j))
        ≤ Real.sqrt m * traceDistance (wFreeRows P K c z.1 z.2.1 K) (wFreeRows P K c z.1 z.2.2 K) := h1
      _ ≤ Real.sqrt m * (A * |b| ^ (D + 1) * traceDistance z.2.1 z.2.2) :=
          mul_le_mul_of_nonneg_left (h2.trans h4) (Real.sqrt_nonneg _)
      _ = _ := by ring
  have hBm : AEStronglyMeasurable
      (fun z : CouplingSpace V K n => 1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖) π :=
    (aestronglyMeasurable_const.add hΦ₁.norm.aestronglyMeasurable).add hΦ₂.norm.aestronglyMeasurable
  have hBpowm : AEStronglyMeasurable
      (fun z : CouplingSpace V K n =>
        |1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖| ^ (D + 1)) π :=
    (continuous_abs.comp_aestronglyMeasurable hBm).pow (D + 1)
  have hTm : AEStronglyMeasurable (fun z : CouplingSpace V K n => traceDistance z.2.1 z.2.2) π :=
    (measurable_traceDistance.comp measurable_snd).aestronglyMeasurable
  refine hWle.trans ?_
  calc eLpNorm (fun z : CouplingSpace V K n =>
          traceDistance (fun α j => wFreeRows P K c z.1 z.2.1 K α (σ j))
            (fun α j => wFreeRows P K c z.1 z.2.2 K α (σ j))) (ENNReal.ofReal q) π
      ≤ eLpNorm ((Real.sqrt m * A) • fun z : CouplingSpace V K n =>
          |1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖| ^ (D + 1) *
            traceDistance z.2.1 z.2.2) (ENNReal.ofReal q) π :=
        eLpNorm_mono_real (measurable_traceDistance.comp hpair).aestronglyMeasurable fun z => by
          simpa only [Pi.smul_apply, smul_eq_mul] using hpt z
    _ = ENNReal.ofReal (Real.sqrt m * A) *
          eLpNorm (fun z : CouplingSpace V K n =>
            |1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖| ^ (D + 1) *
              traceDistance z.2.1 z.2.2) (ENNReal.ofReal q) π := by
        rw [eLpNorm_const_smul, Real.enorm_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) hA)]
    _ ≤ _ := by
        refine mul_le_mul' le_rfl ?_
        refine (eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * ENNReal.ofReal q) (q := 2 * ENNReal.ofReal q)
          (fun u v : ℝ => u * v) 1 continuous_mul hBpowm hTm
          (ae_of_all _ fun _ => by simp [norm_mul])).trans_eq ?_
        rw [ENNReal.coe_one, one_mul]

/-- **Corollary G10, non-degenerate post-processing** (Part I §8): Theorem T at `2q`, `wFreeRows_lipschitz`,
    and `smooth_maxRow` give the `Õ(n^(-1/2))` tensor `W_q` rate for any columns of a non-degenerate prefix. -/
theorem nondegenerate_rows_nongaussian {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ}
    (hs : SmoothPrefix P.encoded K) (E : EntryLaws M) (c : Fin d → ℝ)
    (hnd : NonDegenerateKets P K c) {m : ℕ} (σ : Fin m → Fin (K + K))
    {q : ℝ} (hq : 1 ≤ q) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) atTop (𝓝 0) := by
  obtain ⟨π, C_T, hprob, hleft, hright, hcost⟩ :=
    theorem_T P hs E c hnd (p := 2 * q) (by linarith) (δ := ε / 3) (by positivity)
  have : ∀ n, IsProbabilityMeasure (π n) := hprob
  obtain ⟨A, D, hA, hlip⟩ := wFreeRows_lipschitz P K
  have hproj₁ (n : ℕ) : Measurable fun z : CouplingSpace V K n => (z.1, z.2.1) :=
    measurable_fst.prodMk (measurable_fst.comp measurable_snd)
  have hproj₂ (n : ℕ) : Measurable fun z : CouplingSpace V K n => (z.1, z.2.2) :=
    measurable_fst.prodMk (measurable_snd.comp measurable_snd)
  have hΦ₁ (n : ℕ) : Measurable fun z : CouplingSpace V K n => wFreeRows P K c z.1 z.2.1 K :=
    (measurable_wFreeRows P K c n K).comp (hproj₁ n)
  have hΦ₂ (n : ℕ) : Measurable fun z : CouplingSpace V K n => wFreeRows P K c z.1 z.2.2 K :=
    (measurable_wFreeRows P K c n K).comp (hproj₂ n)
  have hΦ₁_law (n : ℕ) : (π n).map (fun z => wFreeRows P K c z.1 z.2.1 K) = (drawLaw E V n).map (P.rows K c) :=
    replay_marginal_law P c (hproj₁ n) (hleft n)
  have hΦ₂_law (n : ℕ) :
      (π n).map (fun z => wFreeRows P K c z.1 z.2.2 K) = (primitiveLaw M V n).map (P.rows K c) :=
    replay_marginal_law P c (hproj₂ n) (hright n)
  have hM₁ : OTilde π 0 fun n z => ‖wFreeRows P K c z.1 z.2.1 K‖ :=
    otilde_norm_of_map_eq P c hΦ₁ hΦ₁_law (smooth_maxRow hs E c le_rfl)
  have hmaxG : OTilde (fun n => primitiveLaw M V n) 0 fun _ x => ‖P.rows K c x‖ := by
    have hlaw : (fun n => drawLaw (gaussianEntries M) V n) = fun n => primitiveLaw M V n :=
      funext fun n => drawLaw_gaussianEntries M V n
    rw [← hlaw]
    exact smooth_maxRow hs (gaussianEntries M) c le_rfl
  have hM₂ : OTilde π 0 fun n z => ‖wFreeRows P K c z.1 z.2.2 K‖ :=
    otilde_norm_of_map_eq P c hΦ₂ hΦ₂_law hmaxG
  have hBm (n : ℕ) : AEStronglyMeasurable
      (fun z : CouplingSpace V K n => 1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖)
      (π n) :=
    (aestronglyMeasurable_const.add (hΦ₁ n).norm.aestronglyMeasurable).add (hΦ₂ n).norm.aestronglyMeasurable
  have hBpow : OTilde π 0 fun n z =>
      |1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖| ^ (D + 1) :=
    ((((OTilde.const (ν := π) (1 + ‖c‖)).add hM₁).add hM₂).pow hBm (D + 1) D.succ_pos).mono_exp (by simp)
  obtain ⟨C_B, hCB⟩ := hBpow (2 * q) (by linarith) (ε / 3) (by positivity)
  have h2q : ENNReal.ofReal (2 * q) = 2 * ENNReal.ofReal q := by
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  let M_const : ℝ := Real.sqrt m * A * max C_B 0 * max C_T 0
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (M_const * (n : ℝ) ^ (-(ε / 3)))) atTop (𝓝 0) := by
    simpa only [mul_zero, ENNReal.ofReal_zero, Function.comp_def] using ENNReal.tendsto_ofReal
      (((tendsto_rpow_neg_atTop (by positivity : (0 : ℝ) < ε / 3)).comp tendsto_natCast_atTop_atTop).const_mul M_const)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [hCB, hcost, eventually_ge_atTop 1] with n hCBn hcostn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  rw [h2q] at hCBn hcostn
  have hW := tensorWasserstein_replay_le P c σ hq hA (hlip c (n := n)) (hΦ₁_law n) (hΦ₂_law n)
  have hCBn' : eLpNorm (fun z : CouplingSpace V K n =>
      |1 + ‖c‖ + ‖wFreeRows P K c z.1 z.2.1 K‖ + ‖wFreeRows P K c z.1 z.2.2 K‖| ^ (D + 1))
      (2 * ENNReal.ofReal q) (π n) ≤ ENNReal.ofReal (max C_B 0 * (n : ℝ) ^ (0 + ε / 3)) :=
    hCBn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left _ _) (Real.rpow_nonneg hn₀.le _)))
  have hcostn' : eLpNorm (fun z : CouplingSpace V K n => traceDistance z.2.1 z.2.2) (2 * ENNReal.ofReal q) (π n) ≤
      ENNReal.ofReal (max C_T 0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 3)) :=
    hcostn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left _ _) (Real.rpow_nonneg hn₀.le _)))
  rw [natCast_rpow hn₁]
  calc ENNReal.ofReal ((n : ℝ) ^ ((1 / 2 : ℝ) - ε)) *
        tensorWasserstein q ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
          ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))
      ≤ ENNReal.ofReal ((n : ℝ) ^ ((1 / 2 : ℝ) - ε)) *
          (ENNReal.ofReal (Real.sqrt m * A) *
            (ENNReal.ofReal (max C_B 0 * (n : ℝ) ^ (0 + ε / 3)) *
              ENNReal.ofReal (max C_T 0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 3)))) :=
        mul_le_mul' le_rfl (hW.trans (mul_le_mul' le_rfl (mul_le_mul' hCBn' hcostn')))
    _ = ENNReal.ofReal (M_const * (n : ℝ) ^ (-(ε / 3))) := by
        rw [← ENNReal.ofReal_mul (mul_nonneg (le_max_right C_B 0) (Real.rpow_nonneg hn₀.le _)),
          ← ENNReal.ofReal_mul (mul_nonneg (Real.sqrt_nonneg _) hA),
          ← ENNReal.ofReal_mul (Real.rpow_nonneg hn₀.le _)]
        congr 1
        have hexp : (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * (n : ℝ) ^ (0 + ε / 3) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 3) =
            (n : ℝ) ^ (-(ε / 3)) := by
          rw [← Real.rpow_add hn₀, ← Real.rpow_add hn₀]
          congr 1
          ring
        dsimp only [M_const]
        calc (n : ℝ) ^ ((1 / 2 : ℝ) - ε) *
              (Real.sqrt m * A * (max C_B 0 * (n : ℝ) ^ (0 + ε / 3) *
                (max C_T 0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 3))))
            = Real.sqrt m * A * max C_B 0 * max C_T 0 *
                ((n : ℝ) ^ ((1 / 2 : ℝ) - ε) * (n : ℝ) ^ (0 + ε / 3) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 3)) := by ring
          _ = Real.sqrt m * A * max C_B 0 * max C_T 0 * (n : ℝ) ^ (-(ε / 3)) := by rw [hexp]

/-- **Lemma RED** (Part I §2): given `FrozenG10` on every prefix `K' < K`, `(P, K)` reduces to a non-degenerate
    smooth prefix `(P_red, K_red)` matching all columns up to `Õ(n^(-1/2))` under both draw laws. -/
theorem lemma_red {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (ih : ∀ K' < K, FrozenG10 E V d K') :
    ∃ (K_red : ℕ) (P_red : PrimitiveProgram M V d) (ι : Fin (K + K) → Fin (K_red + K_red)),
      SmoothPrefix P_red.encoded K_red ∧
      NonDegenerateKets P_red K_red c ∧
      OTilde (fun n => drawLaw E V n) (-(1 / 2))
        (fun _ x => traceDistance (P.rows K c x) fun α j => P_red.rows K_red c x α (ι j)) ∧
      OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
        (fun _ x => traceDistance (P.rows K c x) fun α j => P_red.rows K_red c x α (ι j)) := by
  -- RED(a) ket invariance + RED(b): non-Gaussian leg uses `ih` at length `a` with `abs_reg_sub_le`, `smooth_maxRow`
  -- (not `a + 1`), and `opNorm_otilde` for matrix operator-norm moments.
  sorry

/-- **Corollary G10 at frozen scalars** (Part I §8): strong induction on `K` via `frozen_g10_no_matMul`,
    `lemma_red`, `nondegenerate_rows_nongaussian`, and the tensor `W_q` triangle inequality. -/
theorem frozen_g10 (E : EntryLaws M) (V d K : ℕ) : FrozenG10 E V d K := by
  induction K using Nat.strong_induction_on with
  | h K ih =>
    unfold FrozenG10
    intro P hs c m σ q hq ε hε
    by_cases hno : ∀ k < K, ∀ w t s, P.step k ≠ .matMul w t s
    · exact frozen_g10_no_matMul P E c hno σ hq hε
    · obtain ⟨K_red, P_red, ι, hs_red, hnd_red, hW_red, hG_red⟩ := lemma_red P hs E c ih
      have hRP (n : ℕ) : Measurable fun x : PrimitiveDraw M V n => P.rows K c x := measurable_rows P K c n
      have hRred (n : ℕ) : Measurable fun x : PrimitiveDraw M V n =>
          fun α j => P_red.rows K_red c x α (ι j) :=
        measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
          (measurable_pi_apply (ι j)).comp ((measurable_pi_apply α).comp (measurable_rows P_red K_red c n))
      -- Leg 1: non-Gaussian reduction P ↔ P_red.
      have h₁ := hW_red.tensorWasserstein
        (A := fun _ x => P.rows K c x) (B := fun _ x α j => P_red.rows K_red c x α (ι j))
        (fun n => (hRP n).aemeasurable) (fun n => (hRred n).aemeasurable) σ hq hε
      -- Leg 2: non-degenerate Theorem T + Π-Lipschitz post-processing on P_red.
      have h₂ := nondegenerate_rows_nongaussian P_red hs_red E c hnd_red (fun j => ι (σ j)) hq hε
      -- Leg 3: Gaussian reduction P_red ↔ P.
      have hG_symm : OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
          fun _ x => traceDistance (fun α j => P_red.rows K_red c x α (ι j)) (P.rows K c x) := by
        have hsymm : (fun n (x : PrimitiveDraw M V n) =>
            traceDistance (fun α j => P_red.rows K_red c x α (ι j)) (P.rows K c x)) =
            fun _ x => traceDistance (P.rows K c x) fun α j => P_red.rows K_red c x α (ι j) :=
          funext fun _ => funext fun _ => traceDistance_symm _ _
        rw [hsymm]
        exact hG_red
      have h₃ := hG_symm.tensorWasserstein
        (A := fun _ x α j => P_red.rows K_red c x α (ι j)) (B := fun _ x => P.rows K c x)
        (fun n => (hRred n).aemeasurable) (fun n => (hRP n).aemeasurable) σ hq hε
      -- Middle-measure probability instances for the two tensor W_q triangle inequalities.
      have hsel_red (n : ℕ) : Measurable fun x : PrimitiveDraw M V n =>
          fun α j => P_red.rows K_red c x α (ι (σ j)) :=
        measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
          (measurable_pi_apply (ι (σ j))).comp ((measurable_pi_apply α).comp (measurable_rows P_red K_red c n))
      have : ∀ n, IsProbabilityMeasure ((drawLaw E V n).map fun x α j => P_red.rows K_red c x α (ι (σ j))) :=
        fun n => (Measure.isProbabilityMeasure_map_iff (hsel_red n).aemeasurable).2 inferInstance
      have : ∀ n, IsProbabilityMeasure ((primitiveLaw M V n).map fun x α j => P_red.rows K_red c x α (ι (σ j))) :=
        fun n => (Measure.isProbabilityMeasure_map_iff (hsel_red n).aemeasurable).2 inferInstance
      -- Final triangle: μ_P(W) ↔ μ_red(W) ↔ μ_red(G) ↔ μ_P(G).
      beta_reduce at h₁ h₃
      have hlim := (h₁.add h₂).add h₃
      rw [add_zero, add_zero] at hlim
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le) fun n => ?_
      rw [← mul_add, ← mul_add]
      refine mul_le_mul' le_rfl ?_
      exact (tensorWasserstein_triangle hq _
          ((primitiveLaw M V n).map fun x α j => P_red.rows K_red c x α (ι (σ j))) _).trans
        (add_le_add (tensorWasserstein_triangle hq _
          ((drawLaw E V n).map fun x α j => P_red.rows K_red c x α (ι (σ j))) _) le_rfl)

/-- **Theorem T and Corollary G10** at fixed scalars (Part I §8): for every smooth program (unrestricted matrix
    reuse), its Setup 2.6.4 and Setup 2.6.3 row laws are `Õ(n^(-1/2))` apart in tensor `W_q` for all `q ≥ 1`. -/
theorem nexort_rows_nongaussian {V d a b : ℕ} (N : Nexort M V d a b) (hS : N.Smooth) (E : EntryLaws M)
    (c : Fin b → ℝ) {q : ℝ} (hq : 1 ≤ q) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => (N.prog hS.pl).rows a c x α (N.col j))
      ((primitiveLaw M V n).map fun x α j => (N.prog hS.pl).rows a c x α (N.col j))) atTop (𝓝 0) :=
  frozen_g10 E V b a (N.prog hS.pl) (N.prog_smooth hS hS.pl) c N.col hq hε

end FrozenNonGaussian

end TensorEngine.Programs.OuterNG
