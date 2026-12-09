/- G10's two legs for every Def 2.6.1 program on Setup 2.6.4 (docs/research/g10_nongaussian_vector_rate.md):
   freezing the scalars on one draw (A Lemmas 3(b), 8, `nexort_rows_scalar_lp_rate`) and the non-Gaussian against the
   Gaussian draw at frozen scalars (Part I Theorem T and Corollary G10, `nexort_rows_nongaussian`). -/
import TensorEngine.Proofs.Programs.OuterNG.Concentration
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

/-- A Lemmas 3(b) and 8 for every program: on Setup 2.6.4 draws, the rows at scalars c_n converging to c' at an Lᵖ root rate
    stay at that rate from the rows at c', pathwise on the same draw (the scalars may read the draw). -/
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

/-- **Definition 2.2** (Part I §2, non-degeneracy): for every matrix `w` and orientation `t`, the limit Gram of the
    `(w, t)`-MatMul input kets `x̃^k` (`k < K`) is nonsingular (linearly independent in L²). -/
def NonDegenerate {V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) : Prop :=
  ∀ (w : Fin M) (t : Bool) (u : Fin K → ℝ),
    (∀ k : Fin K, u k ≠ 0 → ∃ s, P.step k = .matMul w t s) →
    (∫ ξ, (∑ k : Fin K, u k * P.encoded.ketIn c ξ k) ^ 2 ∂stdPi K) = 0 → u = 0

/-- **Corollary G10 induction statement at frozen scalars** (Part I §8): for every smooth prefix of length `K` and
    every column selection, the Setup 2.6.4 and Setup 2.6.3 laws are `Õ(n^(-1/2))` apart in tensor `W_q`. -/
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
  exact le_rfl

private lemma traceDistance_symm {n k : ℕ} (A B : Rows n k) : traceDistance A B = traceDistance B A := by
  unfold traceDistance Stab.ms
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun α _ => ?_
  ring

/-- **Corollary G10, base case** (Part I §8): if a frozen prefix has no MatMul lines below `K`, its rows depend
    only on the initial vectors `x⁰`, so its Setup 2.6.4 and Setup 2.6.3 laws coincide identically. -/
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
    rw [hcomp, ← Measure.map_map hf measurable_fst, ← Measure.map_map hf measurable_fst]
    congr 1
    rw [(measurePreserving_fst (μ := Measure.pi fun _ : Fin n => stdPi V)
          (ν := Univ.prodLaw (E.law n))).map_eq,
        (measurePreserving_fst (μ := Measure.pi fun _ : Fin n => stdPi V)
          (ν := matsLaw M n)).map_eq]
  have hzero : (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) = fun _ => 0 := by
    funext n
    rw [heq n, tensorWasserstein_self (zero_lt_one.trans_le hq), mul_zero]
  rw [hzero]
  exact tendsto_const_nhds

/-- **Theorem T, conditional transport coupling** (Part I §§3–8): for a non-degenerate smooth frozen prefix, at every
    `q ≥ 1`, `δ > 0`, and tail order `M_pow`, there is an `x⁰`-bad event `B n` of probability `≤ C_B n^(-M_pow)` off
    which the conditional laws of `S(W)` and `S(G)` given `x⁰` are within `C n^(-1/2 + δ)` in tensor `W_q`. -/
theorem theorem_T_cond {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (hnd : NonDegenerate P K c)
    {q : ℝ} (hq : 1 ≤ q) {δ : ℝ} (hδ : 0 < δ) (M_pow : ℕ) :
    ∃ (B : ∀ n, Set (Fin n → Fin V → ℝ)) (C_B C : ℝ),
      (∀ n, MeasurableSet (B n)) ∧
      (∀ᶠ n in atTop, (Measure.pi fun _ : Fin n => stdPi V) (B n) ≤
        ENNReal.ofReal (C_B * (n : ℝ) ^ (-(M_pow : ℝ)))) ∧
      (∀ᶠ n in atTop, ∀ x₀ ∉ B n, tensorWasserstein q
        ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
        ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) ≤
          ENNReal.ofReal (C * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ))) := by
  -- Missing outside theory: Malliavin divergence & Meyer's inequalities (Nualart §1.5), AGS Thm 8.3.1, Talagrand & Latała concentration.
  sorry

/-- **Theorem T, glued `(x⁰, S(W), S(G))` coupling** (Part I §8, [fix a-M7], [fix2 a-r5]): measurable selection of
    optimal conditional plans from `theorem_T_cond` (independent coupling on the bad event `B n`) glued with `x⁰`
    gives a joint coupling with exact `(x⁰, S(W))` and `(x⁰, S(G))` marginals and `L^p` cost `≤ C n^(-1/2 + δ)`. -/
theorem theorem_T {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (hnd : NonDegenerate P K c)
    {p : ℝ} (hp : 1 ≤ p) {δ : ℝ} (hδ : 0 < δ) :
    ∃ (π : ∀ n, Measure ((Fin n → Fin V → ℝ) × Rows n K × Rows n K)) (C : ℝ),
      (∀ n, IsProbabilityMeasure (π n)) ∧
      (∀ n, (π n).map (fun z => (z.1, z.2.1)) =
        (drawLaw E V n).map fun x => (x.1, matMulOutputs P K c x)) ∧
      (∀ n, (π n).map (fun z => (z.1, z.2.2)) =
        (primitiveLaw M V n).map fun x => (x.1, matMulOutputs P K c x)) ∧
      (∀ᶠ n in atTop, eLpNorm (fun z => traceDistance z.2.1 z.2.2) (ENNReal.ofReal p) (π n) ≤
        ENNReal.ofReal (C * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ))) := by
  -- Missing outside theory: Villani Cor 5.22 measurable selection of optimal conditional W_p plans and gluing over x⁰ from `theorem_T_cond`.
  sorry

/-- **Corollary G10, non-degenerate post-processing** (Part I §8, [fix a-M7], [fix4 R2 m4]): from Theorem T's
    `(x⁰, S(W), S(G))` coupling at exponent `2q`, the Π-Lipschitz bound (`wFreeRows_lipschitz`) and `Õ(1)` max-row
    moments (`smooth_maxRow`) yield the `Õ(n^(-1/2))` tensor `W_q` rate for any columns of a non-degenerate prefix. -/
theorem nondegenerate_rows_nongaussian {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ}
    (hs : SmoothPrefix P.encoded K) (E : EntryLaws M) (c : Fin d → ℝ)
    (hnd : NonDegenerate P K c) {m : ℕ} (σ : Fin m → Fin (K + K))
    {q : ℝ} (hq : 1 ≤ q) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) atTop (𝓝 0) := by
  obtain ⟨π, C_T, hprob, hleft, hright, hcost⟩ :=
    theorem_T P hs E c hnd (p := 2 * q) (by linarith) (δ := ε / 3) (by positivity)
  have : ∀ n, IsProbabilityMeasure (π n) := hprob
  obtain ⟨A, D, hA, hlip⟩ := wFreeRows_lipschitz P K
  let Z (n : ℕ) := (Fin n → Fin V → ℝ) × Rows n K × Rows n K
  let Φ (n : ℕ) (p : (Fin n → Fin V → ℝ) × Rows n K) : Rows n (K + K) := wFreeRows P K c p.1 p.2 K
  let sel (n : ℕ) (R : Rows n (K + K)) : Rows n m := fun α j => R α (σ j)
  let Φ₁ (n : ℕ) (z : Z n) : Rows n (K + K) := Φ n (z.1, z.2.1)
  let Φ₂ (n : ℕ) (z : Z n) : Rows n (K + K) := Φ n (z.1, z.2.2)
  have hΦ (n : ℕ) : Measurable (Φ n) := measurable_wFreeRows P K c n K
  have hsel (n : ℕ) : Measurable (sel n) :=
    measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (σ j)).comp (measurable_pi_apply α)
  have hproj₁ (n : ℕ) : Measurable fun z : Z n => (z.1, z.2.1) :=
    measurable_fst.prodMk (measurable_fst.comp measurable_snd)
  have hproj₂ (n : ℕ) : Measurable fun z : Z n => (z.1, z.2.2) :=
    measurable_fst.prodMk (measurable_snd.comp measurable_snd)
  have hΦ₁ (n : ℕ) : Measurable (Φ₁ n) := (hΦ n).comp (hproj₁ n)
  have hΦ₂ (n : ℕ) : Measurable (Φ₂ n) := (hΦ n).comp (hproj₂ n)
  have hmapS (n : ℕ) : Measurable fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x) :=
    measurable_fst.prodMk (measurable_matMulOutputs P K c n)
  have hreplay (n : ℕ) : Φ n ∘ (fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x)) = P.rows K c :=
    funext fun x => wFreeRows_matMulOutputs P K c x le_rfl
  have hΦ₁_law (n : ℕ) : (π n).map (Φ₁ n) = (drawLaw E V n).map (P.rows K c) := by
    calc (π n).map (Φ₁ n)
        = ((π n).map fun z => (z.1, z.2.1)).map (Φ n) := (Measure.map_map (hΦ n) (hproj₁ n)).symm
      _ = ((drawLaw E V n).map fun x => (x.1, matMulOutputs P K c x)).map (Φ n) := by rw [hleft n]
      _ = (drawLaw E V n).map (Φ n ∘ fun x => (x.1, matMulOutputs P K c x)) := Measure.map_map (hΦ n) (hmapS n)
      _ = (drawLaw E V n).map (P.rows K c) := by rw [hreplay n]
  have hΦ₂_law (n : ℕ) : (π n).map (Φ₂ n) = (primitiveLaw M V n).map (P.rows K c) := by
    calc (π n).map (Φ₂ n)
        = ((π n).map fun z => (z.1, z.2.2)).map (Φ n) := (Measure.map_map (hΦ n) (hproj₂ n)).symm
      _ = ((primitiveLaw M V n).map fun x => (x.1, matMulOutputs P K c x)).map (Φ n) := by rw [hright n]
      _ = (primitiveLaw M V n).map (Φ n ∘ fun x => (x.1, matMulOutputs P K c x)) :=
          Measure.map_map (hΦ n) (hmapS n)
      _ = (primitiveLaw M V n).map (P.rows K c) := by rw [hreplay n]
  -- Both replayed row sup-norms inherit `Õ(1)` from `smooth_maxRow` via the exact marginals.
  have hM₁ : OTilde π 0 fun n z => ‖Φ₁ n z‖ := fun p hp δ hδ => by
    obtain ⟨C, hC⟩ := smooth_maxRow hs E c le_rfl p hp δ hδ
    refine ⟨C, hC.mono fun n hn => ?_⟩
    have h1 : eLpNorm (fun R : Rows n (K + K) => ‖R‖) (ENNReal.ofReal p) ((π n).map (Φ₁ n)) =
        eLpNorm (fun z => ‖Φ₁ n z‖) (ENNReal.ofReal p) (π n) :=
      eLpNorm_map_measure continuous_norm.aestronglyMeasurable (hΦ₁ n).aemeasurable
    have h2 : eLpNorm (fun R : Rows n (K + K) => ‖R‖) (ENNReal.ofReal p) ((drawLaw E V n).map (P.rows K c)) =
        eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal p) (drawLaw E V n) :=
      eLpNorm_map_measure continuous_norm.aestronglyMeasurable (measurable_rows P K c n).aemeasurable
    rw [hΦ₁_law n] at h1
    exact (h1.symm.trans h2).trans_le hn
  have hM₂ : OTilde π 0 fun n z => ‖Φ₂ n z‖ := fun p hp δ hδ => by
    obtain ⟨C, hC⟩ := smooth_maxRow hs (gaussianEntries M) c le_rfl p hp δ hδ
    refine ⟨C, hC.mono fun n hn => ?_⟩
    have h1 : eLpNorm (fun R : Rows n (K + K) => ‖R‖) (ENNReal.ofReal p) ((π n).map (Φ₂ n)) =
        eLpNorm (fun z => ‖Φ₂ n z‖) (ENNReal.ofReal p) (π n) :=
      eLpNorm_map_measure continuous_norm.aestronglyMeasurable (hΦ₂ n).aemeasurable
    have h2 : eLpNorm (fun R : Rows n (K + K) => ‖R‖) (ENNReal.ofReal p) ((primitiveLaw M V n).map (P.rows K c)) =
        eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal p) (primitiveLaw M V n) :=
      eLpNorm_map_measure continuous_norm.aestronglyMeasurable (measurable_rows P K c n).aemeasurable
    rw [hΦ₂_law n] at h1
    rw [drawLaw_gaussianEntries] at hn
    exact (h1.symm.trans h2).trans_le hn
  -- Lift the Lipschitz factor `B = 1 + ‖c‖ + ‖Φ₁‖ + ‖Φ₂‖` to power `D + 1` in `L^(2q)`.
  let B (n : ℕ) (z : Z n) : ℝ := 1 + ‖c‖ + ‖Φ₁ n z‖ + ‖Φ₂ n z‖
  have hB1 (n : ℕ) (z : Z n) : 1 ≤ B n z := by
    dsimp only [B]
    linarith [norm_nonneg c, norm_nonneg (Φ₁ n z), norm_nonneg (Φ₂ n z)]
  have hBm (n : ℕ) : AEStronglyMeasurable (B n) (π n) :=
    (aestronglyMeasurable_const.add (hΦ₁ n).norm.aestronglyMeasurable).add (hΦ₂ n).norm.aestronglyMeasurable
  have hB : OTilde π 0 B := ((OTilde.const (ν := π) (1 + ‖c‖)).add hM₁).add hM₂
  have hBpow : OTilde π 0 fun n z => |B n z| ^ (D + 1) := (hB.pow hBm (D + 1) D.succ_pos).mono_exp (by simp)
  obtain ⟨C_B, hCB⟩ := hBpow (2 * q) (by linarith) (ε / 3) (by positivity)
  have hq0 : 0 < q := zero_lt_one.trans_le hq
  have h2q : ENNReal.ofReal (2 * q) = 2 * ENNReal.ofReal q := by
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  have : ENNReal.HolderTriple (2 * ENNReal.ofReal q) (2 * ENNReal.ofReal q) (ENNReal.ofReal q) := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  let M_const : ℝ := Real.sqrt m * A * max C_B 0 * max C_T 0
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (M_const * (n : ℝ) ^ (-(ε / 3)))) atTop (𝓝 0) := by
    simpa only [mul_zero, ENNReal.ofReal_zero, Function.comp_def] using ENNReal.tendsto_ofReal
      (((tendsto_rpow_neg_atTop (by positivity : (0 : ℝ) < ε / 3)).comp tendsto_natCast_atTop_atTop).const_mul M_const)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [hCB, hcost, eventually_ge_atTop 1] with n hCBn hcostn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  rw [h2q] at hCBn hcostn
  let pair : Z n → Rows n m × Rows n m := fun z => (sel n (Φ₁ n z), sel n (Φ₂ n z))
  have hpair : Measurable pair := ((hsel n).comp (hΦ₁ n)).prodMk ((hsel n).comp (hΦ₂ n))
  have hγ₁ : ((π n).map pair).map Prod.fst = (drawLaw E V n).map fun x α j => P.rows K c x α (σ j) := by
    calc ((π n).map pair).map Prod.fst
        = (π n).map (sel n ∘ Φ₁ n) := Measure.map_map measurable_fst hpair
      _ = ((π n).map (Φ₁ n)).map (sel n) := (Measure.map_map (hsel n) (hΦ₁ n)).symm
      _ = ((drawLaw E V n).map (P.rows K c)).map (sel n) := by rw [hΦ₁_law n]
      _ = (drawLaw E V n).map (sel n ∘ P.rows K c) := Measure.map_map (hsel n) (measurable_rows P K c n)
  have hγ₂ : ((π n).map pair).map Prod.snd = (primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j) := by
    calc ((π n).map pair).map Prod.snd
        = (π n).map (sel n ∘ Φ₂ n) := Measure.map_map measurable_snd hpair
      _ = ((π n).map (Φ₂ n)).map (sel n) := (Measure.map_map (hsel n) (hΦ₂ n)).symm
      _ = ((primitiveLaw M V n).map (P.rows K c)).map (sel n) := by rw [hΦ₂_law n]
      _ = (primitiveLaw M V n).map (sel n ∘ P.rows K c) := Measure.map_map (hsel n) (measurable_rows P K c n)
  have hWle : tensorWasserstein q ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j)) ≤
      eLpNorm (fun z => traceDistance (sel n (Φ₁ n z)) (sel n (Φ₂ n z))) (ENNReal.ofReal q) (π n) := by
    refine (tensorWasserstein_le hq0 hγ₁ hγ₂).trans_eq ?_
    exact eLpNorm_map_measure measurable_traceDistance.aestronglyMeasurable hpair.aemeasurable
  have hpt (z : Z n) : ‖traceDistance (sel n (Φ₁ n z)) (sel n (Φ₂ n z))‖ ≤
      (Real.sqrt m * A) * (|B n z| ^ (D + 1) * traceDistance z.2.1 z.2.2) := by
    rw [Real.norm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
    have h1 := traceDistance_cols_le σ (Φ₁ n z) (Φ₂ n z)
    have h2 := hlip c z.1 z.2.1 z.2.2
    have h3 : B n z ^ D ≤ |B n z| ^ (D + 1) := by
      rw [abs_of_nonneg (zero_le_one.trans (hB1 n z))]
      exact pow_le_pow_right₀ (hB1 n z) D.le_succ
    have h4 : A * B n z ^ D * traceDistance z.2.1 z.2.2 ≤
        A * |B n z| ^ (D + 1) * traceDistance z.2.1 z.2.2 :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h3 hA) (Real.sqrt_nonneg _)
    calc traceDistance (sel n (Φ₁ n z)) (sel n (Φ₂ n z))
        ≤ Real.sqrt m * traceDistance (Φ₁ n z) (Φ₂ n z) := h1
      _ ≤ Real.sqrt m * (A * |B n z| ^ (D + 1) * traceDistance z.2.1 z.2.2) :=
          mul_le_mul_of_nonneg_left (h2.trans h4) (Real.sqrt_nonneg _)
      _ = _ := by ring
  have hBpowm : AEStronglyMeasurable (fun z : Z n => |B n z| ^ (D + 1)) (π n) :=
    (continuous_abs.comp_aestronglyMeasurable (hBm n)).pow (D + 1)
  have hTm : AEStronglyMeasurable (fun z : Z n => traceDistance z.2.1 z.2.2) (π n) :=
    (measurable_traceDistance.comp measurable_snd).aestronglyMeasurable
  have hLp : eLpNorm (fun z => traceDistance (sel n (Φ₁ n z)) (sel n (Φ₂ n z))) (ENNReal.ofReal q) (π n) ≤
      ENNReal.ofReal (Real.sqrt m * A) *
        (eLpNorm (fun z => |B n z| ^ (D + 1)) (2 * ENNReal.ofReal q) (π n) *
          eLpNorm (fun z => traceDistance z.2.1 z.2.2) (2 * ENNReal.ofReal q) (π n)) := by
    calc eLpNorm (fun z => traceDistance (sel n (Φ₁ n z)) (sel n (Φ₂ n z))) (ENNReal.ofReal q) (π n)
        ≤ eLpNorm ((Real.sqrt m * A) • fun z : Z n => |B n z| ^ (D + 1) * traceDistance z.2.1 z.2.2)
            (ENNReal.ofReal q) (π n) :=
          eLpNorm_mono_real (measurable_traceDistance.comp hpair).aestronglyMeasurable fun z => by
            simpa only [Pi.smul_apply, smul_eq_mul] using hpt z
      _ = ENNReal.ofReal (Real.sqrt m * A) *
            eLpNorm (fun z : Z n => |B n z| ^ (D + 1) * traceDistance z.2.1 z.2.2) (ENNReal.ofReal q) (π n) := by
          rw [eLpNorm_const_smul, Real.enorm_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) hA)]
      _ ≤ ENNReal.ofReal (Real.sqrt m * A) *
            (eLpNorm (fun z => |B n z| ^ (D + 1)) (2 * ENNReal.ofReal q) (π n) *
              eLpNorm (fun z => traceDistance z.2.1 z.2.2) (2 * ENNReal.ofReal q) (π n)) := by
          refine mul_le_mul' le_rfl ?_
          refine (eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * ENNReal.ofReal q) (q := 2 * ENNReal.ofReal q)
            (fun u v : ℝ => u * v) 1 continuous_mul hBpowm hTm
            (ae_of_all _ fun _ => by simp [norm_mul])).trans_eq ?_
          rw [ENNReal.coe_one, one_mul]
  have hCBn' : eLpNorm (fun z => |B n z| ^ (D + 1)) (2 * ENNReal.ofReal q) (π n) ≤
      ENNReal.ofReal (max C_B 0 * (n : ℝ) ^ (0 + ε / 3)) :=
    hCBn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left _ _) (Real.rpow_nonneg hn₀.le _)))
  have hcostn' : eLpNorm (fun z => traceDistance z.2.1 z.2.2) (2 * ENNReal.ofReal q) (π n) ≤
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
        mul_le_mul' le_rfl (hWle.trans (hLp.trans (mul_le_mul' le_rfl (mul_le_mul' hCBn' hcostn'))))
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

/-- **Lemma RED** (Part I §2, reduction of degenerate MatMul inputs): given the frozen G10 rate on every strictly
    shorter prefix `K' < K`, every smooth prefix `(P, K)` reduces to a non-degenerate smooth prefix `(P_red, K_red)`
    with a slot map `ι` matching every row column up to `Õ(n^(-1/2))` in `traceDistance` under both Setup 2.6.4 and
    Setup 2.6.3 draws. -/
theorem lemma_red {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (ih : ∀ K' < K, FrozenG10 E V d K') :
    ∃ (K_red : ℕ) (P_red : PrimitiveProgram M V d) (ι : Fin (K + K) → Fin (K_red + K_red)),
      SmoothPrefix P_red.encoded K_red ∧
      NonDegenerate P_red K_red c ∧
      OTilde (fun n => drawLaw E V n) (-(1 / 2))
        (fun _ x => traceDistance (P.rows K c x) fun α j => P_red.rows K_red c x α (ι j)) ∧
      OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
        (fun _ x => traceDistance (P.rows K c x) fun α j => P_red.rows K_red c x α (ι j)) := by
  -- Missing pieces: RED(a) construction with degenerate Gaussian IBP ket invariance, and RED(b) defect induction from prefix G10 (`ih`).
  sorry

/-- **Corollary G10 at frozen scalars** (Part I §8): strong induction on prefix length `K`, combining the no-MatMul
    base case (`frozen_g10_no_matMul`), Lemma RED (`lemma_red`), Theorem T's non-degenerate post-processing
    (`nondegenerate_rows_nongaussian`), and the tensor `W_q` triangle inequality. -/
theorem frozen_g10 (E : EntryLaws M) (V d K : ℕ) : FrozenG10 E V d K := by
  induction K using Nat.strong_induction_on with
  | h K ih =>
    intro P hs c m σ q hq ε hε
    by_cases hno : ∀ k < K, ∀ w t s, P.step k ≠ .matMul w t s
    · exact frozen_g10_no_matMul P E c hno σ hq hε
    · obtain ⟨K_red, P_red, ι, hs_red, hnd_red, hW_red, hG_red⟩ := lemma_red P hs E c ih
      let R_P (n : ℕ) (x : PrimitiveDraw M V n) : Rows n (K + K) := P.rows K c x
      let R_red (n : ℕ) (x : PrimitiveDraw M V n) : Rows n (K + K) := fun α j => P_red.rows K_red c x α (ι j)
      have hRP (n : ℕ) : Measurable (R_P n) := measurable_rows P K c n
      have hRred (n : ℕ) : Measurable (R_red n) :=
        measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
          (measurable_pi_apply (ι j)).comp ((measurable_pi_apply α).comp (measurable_rows P_red K_red c n))
      -- Leg 1: non-Gaussian reduction P ↔ P_red.
      have h₁ := hW_red.tensorWasserstein (fun n => (hRP n).aemeasurable) (fun n => (hRred n).aemeasurable) σ hq hε
      -- Leg 2: non-degenerate Theorem T + Π-Lipschitz post-processing on P_red.
      have h₂ := nondegenerate_rows_nongaussian P_red hs_red E c hnd_red (fun j => ι (σ j)) hq hε
      -- Leg 3: Gaussian reduction P_red ↔ P.
      have hG_symm : OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
          fun n x => traceDistance (R_red n x) (R_P n x) := by
        have hsymm : (fun n x => traceDistance (R_red n x) (R_P n x)) =
            fun n x => traceDistance (R_P n x) (R_red n x) :=
          funext fun _ => funext fun _ => traceDistance_symm _ _
        rw [hsymm]
        exact hG_red
      have h₃ := hG_symm.tensorWasserstein (fun n => (hRred n).aemeasurable) (fun n => (hRP n).aemeasurable) σ hq hε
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
      dsimp only [R_P, R_red] at h₁ h₃
      have hlim := (h₁.add h₂).add h₃
      rw [add_zero, add_zero] at hlim
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le) fun n => ?_
      rw [← mul_add, ← mul_add]
      refine mul_le_mul' le_rfl ?_
      exact (tensorWasserstein_triangle hq _
          ((primitiveLaw M V n).map fun x α j => P_red.rows K_red c x α (ι (σ j))) _).trans
        (add_le_add (tensorWasserstein_triangle hq _
          ((drawLaw E V n).map fun x α j => P_red.rows K_red c x α (ι (σ j))) _) le_rfl)

/-- Part I Theorem T and Corollary G10 at fixed scalars: for every polynomially smooth program (any reuse of a
    matrix: on its own outputs, in both orientations, tied, in a backward pass), its vectors at fixed scalars c have
    laws under Setup 2.6.4 and Setup 2.6.3 draws are Õ(n^-1/2) apart in the tensor W_q, every finite real q ≥ 1. -/
theorem nexort_rows_nongaussian {V d a b : ℕ} (N : Nexort M V d a b) (hS : N.Smooth) (E : EntryLaws M)
    (c : Fin b → ℝ) {q : ℝ} (hq : 1 ≤ q) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => (N.prog hS.pl).rows a c x α (N.col j))
      ((primitiveLaw M V n).map fun x α j => (N.prog hS.pl).rows a c x α (N.col j))) atTop (𝓝 0) :=
  frozen_g10 E V b a (N.prog hS.pl) (N.prog_smooth hS hS.pl) c N.col hq hε

end FrozenNonGaussian

end TensorEngine.Programs.OuterNG
