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

/-- Raw carrier space `(x⁰, W, G)` of `exists_cell_coupling`. -/
private abbrev RawCouplingSpace (M' V n : ℕ) :=
  (Fin n → Fin V → ℝ) × (Idx M' n → ℝ) × (Idx M' n → ℝ)

private lemma measurable_matOpNorm {V : ℕ} (n : ℕ) (w : Fin M) :
    Measurable fun x : PrimitiveDraw M V n => matOpNorm x w := by
  unfold matOpNorm
  exact Univ.continuous_opNorm.measurable.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
    ((measurable_pi_apply (w, i, j)).comp measurable_snd).div_const _)

private lemma measurable_sumOpNorm {V : ℕ} (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => sumOpNorm x := by
  unfold sumOpNorm
  exact Finset.measurable_sum Finset.univ fun w _ => measurable_matOpNorm n w

private lemma measurable_lambda {V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => Lambda P K c x := by
  unfold Lambda
  exact ((measurable_sumOpNorm n).const_add 1).add (measurable_rows P K c n).norm

private lemma otilde_sumOpNorm {V : ℕ} (E : EntryLaws M) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => sumOpNorm x := by
  have hfin (s : Finset (Fin M)) :
      OTilde (fun n => drawLaw E V n) 0 fun _ x => ∑ w ∈ s, matOpNorm x w := by
    induction s using Finset.induction_on with
    | empty =>
      have h0 : (fun (n : ℕ) (x : PrimitiveDraw M V n) => ∑ w ∈ (∅ : Finset (Fin M)), matOpNorm x w) =
          fun _ _ => 0 := funext fun _ => funext fun _ => Finset.sum_empty
      rw [h0]
      exact OTilde.zero
    | insert w s hw ih =>
      have hins : (fun (n : ℕ) (x : PrimitiveDraw M V n) => ∑ u ∈ insert w s, matOpNorm x u) =
          fun _ x => matOpNorm x w + ∑ u ∈ s, matOpNorm x u :=
        funext fun _ => funext fun x => Finset.sum_insert hw
      rw [hins]
      exact (opNorm_otilde (V := V) E w).add ih
  exact hfin Finset.univ

/-- Moments of `(1 + ‖c‖ + Λ(x))^D` are `Õ(1)` under any Setup 2.6.4 draw law. -/
private lemma otilde_one_add_lambda_pow {V d K : ℕ} (P : PrimitiveProgram M V d)
    (hs : SmoothPrefix P.encoded K) (E : EntryLaws M) (c : Fin d → ℝ) (D : ℕ) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => (1 + ‖c‖ + Lambda P K c x) ^ D := by
  have hLambda : OTilde (fun n => drawLaw E V n) 0 fun _ x => Lambda P K c x := by
    unfold Lambda
    exact ((OTilde.const (ν := fun n => drawLaw E V n) 1).add (otilde_sumOpNorm E)).add
      (smooth_maxRow hs E c le_rfl)
  have hbase : OTilde (fun n => drawLaw E V n) 0 fun _ x => 1 + ‖c‖ + Lambda P K c x :=
    (OTilde.const (ν := fun n => drawLaw E V n) (1 + ‖c‖)).add hLambda
  have hbm (n : ℕ) : AEStronglyMeasurable (fun x : PrimitiveDraw M V n => 1 + ‖c‖ + Lambda P K c x)
      (drawLaw E V n) :=
    ((measurable_lambda P K c n).const_add (1 + ‖c‖)).aestronglyMeasurable
  cases D with
  | zero =>
    have h0 : (fun (n : ℕ) (x : PrimitiveDraw M V n) => (1 + ‖c‖ + Lambda P K c x) ^ 0) = fun _ _ => 1 :=
      funext fun _ => funext fun _ => pow_zero _
    rw [h0]
    exact OTilde.const (ν := fun n => drawLaw E V n) 1
  | succ D =>
    have hpow : OTilde (fun n => drawLaw E V n) 0 fun _ x => |1 + ‖c‖ + Lambda P K c x| ^ (D + 1) :=
      (hbase.pow hbm (D + 1) D.succ_pos).mono_exp (by simp)
    have heq : (fun (n : ℕ) (x : PrimitiveDraw M V n) => |1 + ‖c‖ + Lambda P K c x| ^ (D + 1)) =
        fun _ x => (1 + ‖c‖ + Lambda P K c x) ^ (D + 1) := by
      funext n x
      have hnn : 0 ≤ 1 + ‖c‖ + Lambda P K c x := by
        linarith [norm_nonneg c, one_le_Lambda P K c x]
      rw [abs_of_nonneg hnn]
    rw [heq] at hpow
    exact hpow

/-- Pointwise four-term split of `traceDistance` via a bad set `S` and cell representatives. -/
private lemma traceDistance_four_terms_le {n K : ℕ} {Ω : Type*} (S : Set Ω)
    (A₀ A₁ B₁ B₀ : Ω → Rows n K) (z : Ω) :
    ‖traceDistance (A₀ z) (B₀ z)‖ ≤
      S.indicator (fun _ => (1 : ℝ)) z * traceDistance (A₀ z) (B₀ z) +
      traceDistance (A₀ z) (A₁ z) +
      Sᶜ.indicator (fun w => traceDistance (A₁ w) (B₁ w)) z +
      traceDistance (B₀ z) (B₁ z) := by
  have h0 : 0 ≤ traceDistance (A₀ z) (B₀ z) := Real.sqrt_nonneg _
  have h1 : 0 ≤ traceDistance (A₀ z) (A₁ z) := Real.sqrt_nonneg _
  have h3 : 0 ≤ traceDistance (B₀ z) (B₁ z) := Real.sqrt_nonneg _
  rw [Real.norm_of_nonneg h0]
  by_cases hz : z ∈ S
  · have hzc : z ∉ Sᶜ := fun h => h hz
    rw [Set.indicator_of_mem hz, one_mul, Set.indicator_of_notMem hzc]
    linarith
  · have hzc : z ∈ Sᶜ := hz
    rw [Set.indicator_of_notMem hz, zero_mul, zero_add, Set.indicator_of_mem hzc]
    have htri₁ := traceDistance_triangle (A₀ z) (A₁ z) (B₀ z)
    have htri₂ := traceDistance_triangle (A₁ z) (B₁ z) (B₀ z)
    rw [traceDistance_symm (B₁ z) (B₀ z)] at htri₂
    linarith

/-- Single-width Hölder bound on the bad-set term of Theorem T's coupling. -/
private lemma eLpNorm_badSet_le {V d n : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (E : EntryLaws M)
    (c : Fin d → ℝ) {p : ℝ} (hp : 1 ≤ p) {B : Set (Fin n → Fin V → ℝ)} (hBm : MeasurableSet B)
    {π : Measure (RawCouplingSpace M V n)}
    (hleft : π.map (fun z => (z.1, z.2.1)) = drawLaw E V n)
    (hright : π.map (fun z => (z.1, z.2.2)) = primitiveLaw M V n) :
    eLpNorm (fun z => (Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n)).indicator (fun _ => (1 : ℝ)) z *
        traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
      (ENNReal.ofReal p) π ≤
      (Measure.pi fun _ : Fin n => stdPi V) B ^ (1 / (2 * p)) *
        (ENNReal.ofReal (Real.sqrt K) *
          (eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) +
           eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n))) := by
  have h2p0 : 0 < 2 * p := by linarith
  have h2p1 : 1 ≤ 2 * p := by linarith
  have h2p : ENNReal.ofReal (2 * p) = 2 * ENNReal.ofReal p := by
    rw [ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2), ENNReal.ofReal_ofNat]
  have : ENNReal.HolderTriple (2 * ENNReal.ofReal p) (2 * ENNReal.ofReal p) (ENNReal.ofReal p) := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  have hproj₁ : Measurable fun z : RawCouplingSpace M V n => (z.1, z.2.1) :=
    measurable_fst.prodMk (measurable_fst.comp measurable_snd)
  have hproj₂ : Measurable fun z : RawCouplingSpace M V n => (z.1, z.2.2) :=
    measurable_fst.prodMk (measurable_snd.comp measurable_snd)
  have htd : Measurable fun z : RawCouplingSpace M V n =>
      traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)) :=
    measurable_traceDistance.comp
      (((measurable_matMulOutputs P K c n).comp hproj₁).prodMk
        ((measurable_matMulOutputs P K c n).comp hproj₂))
  have hBm' : MeasurableSet (Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n)) := measurable_fst hBm
  have hindm : AEStronglyMeasurable
      ((Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n)).indicator fun _ => (1 : ℝ)) π :=
    aestronglyMeasurable_const.indicator hBm'
  have hholder : eLpNorm (fun z : RawCouplingSpace M V n =>
        (Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n)).indicator (fun _ => (1 : ℝ)) z *
          traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
      (ENNReal.ofReal p) π ≤
      eLpNorm ((Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n)).indicator fun _ => (1 : ℝ))
          (ENNReal.ofReal (2 * p)) π *
        eLpNorm (fun z : RawCouplingSpace M V n =>
          traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
          (ENNReal.ofReal (2 * p)) π := by
    rw [h2p]
    refine (eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * ENNReal.ofReal p) (q := 2 * ENNReal.ofReal p)
      (fun u v : ℝ => u * v) 1 continuous_mul hindm htd.aestronglyMeasurable
      (ae_of_all _ fun _ => by simp [norm_mul])).trans_eq ?_
    rw [ENNReal.coe_one, one_mul]
  have hπB : π (Prod.fst ⁻¹' B) = (Measure.pi fun _ : Fin n => stdPi V) B := by
    have : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
      unfold Univ.prodLaw
      infer_instance
    have hfstE : MeasurePreserving Prod.fst (drawLaw E V n) (Measure.pi fun _ : Fin n => stdPi V) :=
      measurePreserving_fst
    have hmap : π.map Prod.fst = Measure.pi fun _ : Fin n => stdPi V := by
      calc π.map Prod.fst
          = π.map (Prod.fst ∘ fun z : RawCouplingSpace M V n => (z.1, z.2.1)) := rfl
        _ = (π.map fun z => (z.1, z.2.1)).map Prod.fst := (Measure.map_map measurable_fst hproj₁).symm
        _ = (drawLaw E V n).map Prod.fst := by rw [hleft]
        _ = Measure.pi fun _ : Fin n => stdPi V := hfstE.map_eq
    rw [← Measure.map_apply measurable_fst hBm, hmap]
  have hind : eLpNorm ((Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n)).indicator fun _ => (1 : ℝ))
      (ENNReal.ofReal (2 * p)) π = (Measure.pi fun _ : Fin n => stdPi V) B ^ (1 / (2 * p)) := by
    rw [eLpNorm_indicator_const hBm'.nullMeasurableSet (ENNReal.ofReal_pos.2 h2p0).ne'
      ENNReal.ofReal_ne_top, Real.enorm_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1), ENNReal.ofReal_one,
      one_mul, ENNReal.toReal_ofReal h2p0.le, hπB]
  have hR₁ : eLpNorm (fun z : RawCouplingSpace M V n => ‖P.rows K c (z.1, z.2.1)‖)
      (ENNReal.ofReal (2 * p)) π =
      eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) := by
    rw [← hleft, eLpNorm_map_measure (measurable_rows P K c n).norm.aestronglyMeasurable hproj₁.aemeasurable]
    rfl
  have hR₂ : eLpNorm (fun z : RawCouplingSpace M V n => ‖P.rows K c (z.1, z.2.2)‖)
      (ENNReal.ofReal (2 * p)) π =
      eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n) := by
    rw [← hright, eLpNorm_map_measure (measurable_rows P K c n).norm.aestronglyMeasurable hproj₂.aemeasurable]
    rfl
  have hd : eLpNorm (fun z : RawCouplingSpace M V n =>
        traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
      (ENNReal.ofReal (2 * p)) π ≤
      ENNReal.ofReal (Real.sqrt K) *
        (eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) +
         eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n)) := by
    calc eLpNorm (fun z : RawCouplingSpace M V n =>
            traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
          (ENNReal.ofReal (2 * p)) π
        ≤ eLpNorm (Real.sqrt K • fun z : RawCouplingSpace M V n =>
            ‖P.rows K c (z.1, z.2.1)‖ + ‖P.rows K c (z.1, z.2.2)‖) (ENNReal.ofReal (2 * p)) π :=
          eLpNorm_mono_real htd.aestronglyMeasurable fun z => by
            rw [Real.norm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _), Pi.smul_apply, smul_eq_mul]
            exact (traceDistance_le _ _).trans (mul_le_mul_of_nonneg_left
              (add_le_add (norm_matMulOutputs_le P K c _) (norm_matMulOutputs_le P K c _)) (Real.sqrt_nonneg _))
      _ = ENNReal.ofReal (Real.sqrt K) *
            eLpNorm (fun z : RawCouplingSpace M V n =>
              ‖P.rows K c (z.1, z.2.1)‖ + ‖P.rows K c (z.1, z.2.2)‖) (ENNReal.ofReal (2 * p)) π := by
          rw [eLpNorm_const_smul, Real.enorm_of_nonneg (Real.sqrt_nonneg (K : ℝ))]
      _ ≤ ENNReal.ofReal (Real.sqrt K) *
            (eLpNorm (fun z : RawCouplingSpace M V n => ‖P.rows K c (z.1, z.2.1)‖) (ENNReal.ofReal (2 * p)) π +
             eLpNorm (fun z : RawCouplingSpace M V n => ‖P.rows K c (z.1, z.2.2)‖) (ENNReal.ofReal (2 * p)) π) :=
          mul_le_mul' le_rfl (eLpNorm_add_le
            (f := fun z : RawCouplingSpace M V n => ‖P.rows K c (z.1, z.2.1)‖)
            (g := fun z : RawCouplingSpace M V n => ‖P.rows K c (z.1, z.2.2)‖) (ENNReal.one_le_ofReal.2 h2p1))
      _ = ENNReal.ofReal (Real.sqrt K) *
            (eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) +
             eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n)) := by
          rw [hR₁, hR₂]
  refine hholder.trans ?_
  rw [hind]
  exact mul_le_mul' le_rfl hd

/-- Single-width `L^p` bound for perturbing `x⁰` to `r x⁰` at fixed matrices, via `lemma_trunc_x0`. -/
private lemma eLpNorm_perturb_x0_le {V d n : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    {p A η : ℝ} (hA : 0 ≤ A) {D : ℕ} (hη0 : 0 ≤ η) (hη1 : η ≤ 1)
    (htrunc : ∀ (x x' : PrimitiveDraw M V n), x.2 = x'.2 → ‖x.1 - x'.1‖ ≤ 1 →
      ‖P.rows K c x - P.rows K c x'‖ ≤
        A * ((n : ℝ) + 1) ^ D * (1 + ‖c‖ + Lambda P K c x) ^ D * ‖x.1 - x'.1‖)
    {r : (Fin n → Fin V → ℝ) → (Fin n → Fin V → ℝ)} (hr : Measurable r) (hr_dist : ∀ x, ‖x - r x‖ ≤ η)
    {Ω : Type*} [MeasurableSpace Ω] {π : Measure Ω} {L : Measure (PrimitiveDraw M V n)}
    {proj : Ω → PrimitiveDraw M V n} (hproj : Measurable proj) (hmarg : π.map proj = L) :
    eLpNorm (fun z => traceDistance (matMulOutputs P K c (proj z))
        (matMulOutputs P K c (r (proj z).1, (proj z).2))) (ENNReal.ofReal p) π ≤
      ENNReal.ofReal (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η) *
        eLpNorm (fun x => (1 + ‖c‖ + Lambda P K c x) ^ D) (ENNReal.ofReal p) L := by
  have hpert : Measurable fun z : Ω => (r (proj z).1, (proj z).2) :=
    (hr.comp (measurable_fst.comp hproj)).prodMk (measurable_snd.comp hproj)
  have htd : Measurable fun z : Ω =>
      traceDistance (matMulOutputs P K c (proj z)) (matMulOutputs P K c (r (proj z).1, (proj z).2)) :=
    measurable_traceDistance.comp
      (((measurable_matMulOutputs P K c n).comp hproj).prodMk
        ((measurable_matMulOutputs P K c n).comp hpert))
  have hn1_0 : (0 : ℝ) ≤ (n : ℝ) + 1 := by positivity
  have hconst0 : 0 ≤ Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η :=
    mul_nonneg (mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) hA) (pow_nonneg hn1_0 D)) hη0
  have hpt (z : Ω) :
      ‖traceDistance (matMulOutputs P K c (proj z)) (matMulOutputs P K c (r (proj z).1, (proj z).2))‖ ≤
        (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η) * (1 + ‖c‖ + Lambda P K c (proj z)) ^ D := by
    rw [Real.norm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
    have h1 := traceDistance_matMulOutputs_le P K c (proj z) (r (proj z).1, (proj z).2)
    have h2 := htrunc (proj z) (r (proj z).1, (proj z).2) rfl ((hr_dist (proj z).1).trans hη1)
    have hbase0 : 0 ≤ 1 + ‖c‖ + Lambda P K c (proj z) := by
      linarith [norm_nonneg c, one_le_Lambda P K c (proj z)]
    have hU0 : 0 ≤ (1 + ‖c‖ + Lambda P K c (proj z)) ^ D := pow_nonneg hbase0 D
    have h3 : A * ((n : ℝ) + 1) ^ D * (1 + ‖c‖ + Lambda P K c (proj z)) ^ D * ‖(proj z).1 - r (proj z).1‖ ≤
        A * ((n : ℝ) + 1) ^ D * (1 + ‖c‖ + Lambda P K c (proj z)) ^ D * η :=
      mul_le_mul_of_nonneg_left (hr_dist (proj z).1)
        (mul_nonneg (mul_nonneg hA (pow_nonneg hn1_0 D)) hU0)
    calc traceDistance (matMulOutputs P K c (proj z)) (matMulOutputs P K c (r (proj z).1, (proj z).2))
        ≤ Real.sqrt K * ‖P.rows K c (proj z) - P.rows K c (r (proj z).1, (proj z).2)‖ := h1
      _ ≤ Real.sqrt K * (A * ((n : ℝ) + 1) ^ D * (1 + ‖c‖ + Lambda P K c (proj z)) ^ D * η) :=
          mul_le_mul_of_nonneg_left (h2.trans h3) (Real.sqrt_nonneg _)
      _ = (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η) * (1 + ‖c‖ + Lambda P K c (proj z)) ^ D := by ring
  have hLm : Measurable fun x : PrimitiveDraw M V n => (1 + ‖c‖ + Lambda P K c x) ^ D :=
    ((measurable_lambda P K c n).const_add (1 + ‖c‖)).pow_const D
  calc eLpNorm (fun z => traceDistance (matMulOutputs P K c (proj z))
          (matMulOutputs P K c (r (proj z).1, (proj z).2))) (ENNReal.ofReal p) π
      ≤ eLpNorm ((Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η) •
          fun z => (1 + ‖c‖ + Lambda P K c (proj z)) ^ D) (ENNReal.ofReal p) π :=
        eLpNorm_mono_real htd.aestronglyMeasurable fun z => by
          simpa only [Pi.smul_apply, smul_eq_mul] using hpt z
    _ = ENNReal.ofReal (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η) *
          eLpNorm (fun z => (1 + ‖c‖ + Lambda P K c (proj z)) ^ D) (ENNReal.ofReal p) π := by
        rw [eLpNorm_const_smul, Real.enorm_of_nonneg hconst0]
    _ = ENNReal.ofReal (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η) *
          eLpNorm (fun x => (1 + ‖c‖ + Lambda P K c x) ^ D) (ENNReal.ofReal p) L := by
        rw [← hmarg, eLpNorm_map_measure hLm.aestronglyMeasurable hproj.aemeasurable]
        rfl

/-- Single-width `L^p` bound on the `Bᶜ` representative term from `exists_cell_coupling`'s integral bound. -/
private lemma eLpNorm_cell_cost_le {V d n : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    {p : ℝ} (hp : 0 < p) {B : Set (Fin n → Fin V → ℝ)} (hBm : MeasurableSet B)
    {r : (Fin n → Fin V → ℝ) → (Fin n → Fin V → ℝ)} (hr : Measurable r)
    {π : Measure (RawCouplingSpace M V n)} {b : ℝ≥0∞}
    (hcost : ∫⁻ z in Prod.fst ⁻¹' Bᶜ, ENNReal.ofReal (traceDistance
        (matMulOutputs P K c (r z.1, z.2.1)) (matMulOutputs P K c (r z.1, z.2.2))) ^ p ∂π ≤ b ^ p) :
    eLpNorm ((Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n))ᶜ.indicator fun z =>
        traceDistance (matMulOutputs P K c (r z.1, z.2.1)) (matMulOutputs P K c (r z.1, z.2.2)))
      (ENNReal.ofReal p) π ≤ b := by
  have hS₁ : Measurable fun z : RawCouplingSpace M V n => matMulOutputs P K c (r z.1, z.2.1) :=
    (measurable_matMulOutputs P K c n).comp
      ((hr.comp measurable_fst).prodMk (measurable_fst.comp measurable_snd))
  have hS₂ : Measurable fun z : RawCouplingSpace M V n => matMulOutputs P K c (r z.1, z.2.2) :=
    (measurable_matMulOutputs P K c n).comp
      ((hr.comp measurable_fst).prodMk (measurable_snd.comp measurable_snd))
  have hf : Measurable fun z : RawCouplingSpace M V n =>
      traceDistance (matMulOutputs P K c (r z.1, z.2.1)) (matMulOutputs P K c (r z.1, z.2.2)) :=
    measurable_traceDistance.comp (hS₁.prodMk hS₂)
  have hBc : MeasurableSet ((Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n))ᶜ) := (measurable_fst hBm).compl
  rw [eLpNorm_indicator_eq_eLpNorm_restrict hBc,
    eLpNorm_eq_lintegral_rpow_enorm_toReal (ENNReal.ofReal_pos.2 hp).ne' ENNReal.ofReal_ne_top
      hf.aestronglyMeasurable,
    ENNReal.toReal_ofReal hp.le]
  have heq : (∫⁻ z in (Prod.fst ⁻¹' B : Set (RawCouplingSpace M V n))ᶜ,
        ‖traceDistance (matMulOutputs P K c (r z.1, z.2.1)) (matMulOutputs P K c (r z.1, z.2.2))‖ₑ ^ p ∂π) =
      ∫⁻ z in Prod.fst ⁻¹' Bᶜ, ENNReal.ofReal (traceDistance
        (matMulOutputs P K c (r z.1, z.2.1)) (matMulOutputs P K c (r z.1, z.2.2))) ^ p ∂π := by
    rw [← Set.preimage_compl]
    refine lintegral_congr fun z => ?_
    rw [Real.enorm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
  rw [heq]
  calc (∫⁻ z in Prod.fst ⁻¹' Bᶜ, ENNReal.ofReal (traceDistance
          (matMulOutputs P K c (r z.1, z.2.1)) (matMulOutputs P K c (r z.1, z.2.2))) ^ p ∂π) ^ (1 / p)
      ≤ (b ^ p) ^ (1 / p) := ENNReal.rpow_le_rpow hcost (one_div_nonneg.2 hp.le)
    _ = b := by rw [← ENNReal.rpow_mul, mul_one_div_cancel hp.ne', ENNReal.rpow_one]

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
  have hp0 : 0 < p := zero_lt_one.trans_le hp
  have hp1 : 1 ≤ ENNReal.ofReal p := ENNReal.one_le_ofReal.2 hp
  have h2p0 : 0 < 2 * p := by linarith
  have h2p1 : 1 ≤ 2 * p := by linarith
  have h2p_inv : 0 ≤ 1 / (2 * p) := one_div_nonneg.2 h2p0.le
  let M_pow : ℕ := ⌈p * (1 + 2 * δ)⌉₊
  obtain ⟨B, C_B, C_cond, hBm, hBprob, hcond⟩ :=
    theorem_T_cond P hs E c hnd hp hδ M_pow
  obtain ⟨A, D, hA, htrunc⟩ := lemma_trunc_x0 P K
  let η (n : ℕ) : ℝ := (((n : ℝ) + 1) ^ (D + 1))⁻¹
  have hη_pos (n : ℕ) : 0 < η n := by
    dsimp only [η]
    positivity
  have hη_le_one (n : ℕ) : η n ≤ 1 := by
    dsimp only [η]
    have h1 : (1 : ℝ) ≤ (n : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) n]
    exact inv_le_one_of_one_le₀ (one_le_pow₀ h1)
  let c2 : ℝ := max C_cond 0 + 1
  have hc2_pos : 0 < c2 := by
    dsimp only [c2]
    linarith [le_max_right C_cond 0]
  have hC_lt : C_cond < c2 := by
    dsimp only [c2]
    linarith [le_max_left C_cond 0]
  let b (n : ℕ) : ℝ≥0∞ := ENNReal.ofReal (c2 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ))
  choose π_raw r hπ_raw_prob hr_meas hr_dist _ hπ_raw_left hπ_raw_right hπ_raw_cost using
    fun n => exists_cell_coupling P K c E hp0 n (B n) (hη_pos n) (b n)
  have hproj₁ (n : ℕ) : Measurable fun z : RawCouplingSpace M V n => (z.1, z.2.1) :=
    measurable_fst.prodMk (measurable_fst.comp measurable_snd)
  have hproj₂ (n : ℕ) : Measurable fun z : RawCouplingSpace M V n => (z.1, z.2.2) :=
    measurable_fst.prodMk (measurable_snd.comp measurable_snd)
  let Ψ (n : ℕ) (z : RawCouplingSpace M V n) : (Fin n → Fin V → ℝ) × Rows n K × Rows n K :=
    (z.1, matMulOutputs P K c (z.1, z.2.1), matMulOutputs P K c (z.1, z.2.2))
  have hΨ (n : ℕ) : Measurable (Ψ n) :=
    measurable_fst.prodMk (((measurable_matMulOutputs P K c n).comp (hproj₁ n)).prodMk
      ((measurable_matMulOutputs P K c n).comp (hproj₂ n)))
  let π (n : ℕ) : Measure ((Fin n → Fin V → ℝ) × Rows n K × Rows n K) := (π_raw n).map (Ψ n)
  have hgauss : (fun n => drawLaw (gaussianEntries M) V n) = fun n => primitiveLaw M V n :=
    funext fun n => drawLaw_gaussianEntries M V n
  have hmaxG : OTilde (fun n => primitiveLaw M V n) 0 fun _ x => ‖P.rows K c x‖ := by
    rw [← hgauss]
    exact smooth_maxRow hs (gaussianEntries M) c le_rfl
  obtain ⟨C_RW, hRW⟩ := smooth_maxRow hs E c le_rfl (2 * p) h2p1 δ hδ
  obtain ⟨C_RG, hRG⟩ := hmaxG (2 * p) h2p1 δ hδ
  obtain ⟨C_LW, hLW⟩ := otilde_one_add_lambda_pow P hs E c D p hp δ hδ
  have hLamG : OTilde (fun n => primitiveLaw M V n) 0 fun _ x => (1 + ‖c‖ + Lambda P K c x) ^ D := by
    rw [← hgauss]
    exact otilde_one_add_lambda_pow P hs (gaussianEntries M) c D
  obtain ⟨C_LG, hLG⟩ := hLamG p hp δ hδ
  let cB0 : ℝ := max C_B 0 ^ (1 / (2 * p)) * (Real.sqrt K * (max C_RW 0 + max C_RG 0))
  let c1 : ℝ := Real.sqrt K * A * max C_LW 0
  let c3 : ℝ := Real.sqrt K * A * max C_LG 0
  have hcB0 : 0 ≤ cB0 :=
    mul_nonneg (Real.rpow_nonneg (le_max_right C_B 0) (1 / (2 * p)))
      (mul_nonneg (Real.sqrt_nonneg (K : ℝ)) (add_nonneg (le_max_right C_RW 0) (le_max_right C_RG 0)))
  have hc1 : 0 ≤ c1 := mul_nonneg (mul_nonneg (Real.sqrt_nonneg (K : ℝ)) hA) (le_max_right C_LW 0)
  have hc3 : 0 ≤ c3 := mul_nonneg (mul_nonneg (Real.sqrt_nonneg (K : ℝ)) hA) (le_max_right C_LG 0)
  have hMp : p ≤ (M_pow : ℝ) := by
    have h12δ : 1 ≤ 1 + 2 * δ := by linarith
    exact (le_mul_of_one_le_right hp0.le h12δ).trans (Nat.le_ceil (p * (1 + 2 * δ)))
  have hexp_B : -(M_pow : ℝ) * (1 / (2 * p)) ≤ -(1 / 2 : ℝ) := by
    rw [one_div, ← div_eq_mul_inv, div_le_iff₀ h2p0]
    linarith
  refine ⟨π, cB0 + c1 + c2 + c3, ?_, ?_, ?_, ?_⟩
  · intro n
    exact (Measure.isProbabilityMeasure_map_iff (hΨ n).aemeasurable).2 (hπ_raw_prob n)
  · intro n
    have hm : Measurable fun z : (Fin n → Fin V → ℝ) × Rows n K × Rows n K => (z.1, z.2.1) :=
      measurable_fst.prodMk (measurable_fst.comp measurable_snd)
    have hS : Measurable fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x) :=
      measurable_fst.prodMk (measurable_matMulOutputs P K c n)
    calc (π n).map (fun z => (z.1, z.2.1))
        = (π_raw n).map ((fun z : (Fin n → Fin V → ℝ) × Rows n K × Rows n K => (z.1, z.2.1)) ∘ Ψ n) :=
          Measure.map_map hm (hΨ n)
      _ = (π_raw n).map ((fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x)) ∘
            fun z => (z.1, z.2.1)) := rfl
      _ = ((π_raw n).map fun z => (z.1, z.2.1)).map (fun x => (x.1, matMulOutputs P K c x)) :=
          (Measure.map_map hS (hproj₁ n)).symm
      _ = (drawLaw E V n).map fun x => (x.1, matMulOutputs P K c x) := by rw [hπ_raw_left n]
  · intro n
    have hm : Measurable fun z : (Fin n → Fin V → ℝ) × Rows n K × Rows n K => (z.1, z.2.2) :=
      measurable_fst.prodMk (measurable_snd.comp measurable_snd)
    have hS : Measurable fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x) :=
      measurable_fst.prodMk (measurable_matMulOutputs P K c n)
    calc (π n).map (fun z => (z.1, z.2.2))
        = (π_raw n).map ((fun z : (Fin n → Fin V → ℝ) × Rows n K × Rows n K => (z.1, z.2.2)) ∘ Ψ n) :=
          Measure.map_map hm (hΨ n)
      _ = (π_raw n).map ((fun x : PrimitiveDraw M V n => (x.1, matMulOutputs P K c x)) ∘
            fun z => (z.1, z.2.2)) := rfl
      _ = ((π_raw n).map fun z => (z.1, z.2.2)).map (fun x => (x.1, matMulOutputs P K c x)) :=
          (Measure.map_map hS (hproj₂ n)).symm
      _ = (primitiveLaw M V n).map fun x => (x.1, matMulOutputs P K c x) := by rw [hπ_raw_right n]
  · filter_upwards [hBprob, hcond, hRW, hRG, hLW, hLG, eventually_ge_atTop 1] with
        n hBn hcondn hRWn hRGn hLWn hLGn hn₁
    have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
    have hpow_pos : 0 < (n : ℝ) ^ (-(1 / 2 : ℝ) + δ) := Real.rpow_pos_of_pos hn₀ _
    have hpowδ_nonneg : 0 ≤ (n : ℝ) ^ (0 + δ) := Real.rpow_nonneg hn₀.le _
    have hpowhalf_nonneg : 0 ≤ (n : ℝ) ^ (-(1 / 2 : ℝ)) := Real.rpow_nonneg hn₀.le _
    have hmap_cost : eLpNorm (fun z : (Fin n → Fin V → ℝ) × Rows n K × Rows n K => traceDistance z.2.1 z.2.2)
        (ENNReal.ofReal p) (π n) =
        eLpNorm (fun z : RawCouplingSpace M V n =>
          traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
          (ENNReal.ofReal p) (π_raw n) :=
      eLpNorm_map_measure (measurable_traceDistance.comp measurable_snd).aestronglyMeasurable (hΨ n).aemeasurable
    let g₀ (z : RawCouplingSpace M V n) : ℝ :=
      (Prod.fst ⁻¹' B n : Set (RawCouplingSpace M V n)).indicator (fun _ => (1 : ℝ)) z *
        traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2))
    let g₁ (z : RawCouplingSpace M V n) : ℝ :=
      traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (r n z.1, z.2.1))
    let g₂ : RawCouplingSpace M V n → ℝ :=
      (Prod.fst ⁻¹' B n : Set (RawCouplingSpace M V n))ᶜ.indicator fun w =>
        traceDistance (matMulOutputs P K c (r n w.1, w.2.1)) (matMulOutputs P K c (r n w.1, w.2.2))
    let g₃ (z : RawCouplingSpace M V n) : ℝ :=
      traceDistance (matMulOutputs P K c (z.1, z.2.2)) (matMulOutputs P K c (r n z.1, z.2.2))
    have htdm : Measurable fun z : RawCouplingSpace M V n =>
        traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)) :=
      measurable_traceDistance.comp
        (((measurable_matMulOutputs P K c n).comp (hproj₁ n)).prodMk
          ((measurable_matMulOutputs P K c n).comp (hproj₂ n)))
    have hsplit : eLpNorm (fun z : RawCouplingSpace M V n =>
          traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
        (ENNReal.ofReal p) (π_raw n) ≤
        eLpNorm g₀ (ENNReal.ofReal p) (π_raw n) + eLpNorm g₁ (ENNReal.ofReal p) (π_raw n) +
          eLpNorm g₂ (ENNReal.ofReal p) (π_raw n) + eLpNorm g₃ (ENNReal.ofReal p) (π_raw n) := by
      calc eLpNorm (fun z : RawCouplingSpace M V n =>
              traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
            (ENNReal.ofReal p) (π_raw n)
          ≤ eLpNorm (g₀ + g₁ + g₂ + g₃) (ENNReal.ofReal p) (π_raw n) :=
            eLpNorm_mono_real htdm.aestronglyMeasurable fun z =>
              traceDistance_four_terms_le (Prod.fst ⁻¹' B n : Set (RawCouplingSpace M V n))
                (fun w => matMulOutputs P K c (w.1, w.2.1))
                (fun w => matMulOutputs P K c (r n w.1, w.2.1))
                (fun w => matMulOutputs P K c (r n w.1, w.2.2))
                (fun w => matMulOutputs P K c (w.1, w.2.2)) z
        _ ≤ eLpNorm (g₀ + g₁ + g₂) (ENNReal.ofReal p) (π_raw n) + eLpNorm g₃ (ENNReal.ofReal p) (π_raw n) :=
            eLpNorm_add_le hp1
        _ ≤ (eLpNorm (g₀ + g₁) (ENNReal.ofReal p) (π_raw n) + eLpNorm g₂ (ENNReal.ofReal p) (π_raw n)) +
              eLpNorm g₃ (ENNReal.ofReal p) (π_raw n) :=
            add_le_add (eLpNorm_add_le hp1) le_rfl
        _ ≤ eLpNorm g₀ (ENNReal.ofReal p) (π_raw n) + eLpNorm g₁ (ENNReal.ofReal p) (π_raw n) +
              eLpNorm g₂ (ENNReal.ofReal p) (π_raw n) + eLpNorm g₃ (ENNReal.ofReal p) (π_raw n) :=
            add_le_add (add_le_add (eLpNorm_add_le hp1) le_rfl) le_rfl
    have hB_rpow : (Measure.pi fun _ : Fin n => stdPi V) (B n) ^ (1 / (2 * p)) ≤
        ENNReal.ofReal (max C_B 0 ^ (1 / (2 * p)) * (n : ℝ) ^ (-(1 / 2 : ℝ))) := by
      have hBn' : (Measure.pi fun _ : Fin n => stdPi V) (B n) ≤
          ENNReal.ofReal (max C_B 0 * (n : ℝ) ^ (-(M_pow : ℝ))) :=
        hBn.trans (ENNReal.ofReal_le_ofReal
          (mul_le_mul_of_nonneg_right (le_max_left C_B 0) (Real.rpow_nonneg hn₀.le (-(M_pow : ℝ)))))
      calc (Measure.pi fun _ : Fin n => stdPi V) (B n) ^ (1 / (2 * p))
          ≤ ENNReal.ofReal (max C_B 0 * (n : ℝ) ^ (-(M_pow : ℝ))) ^ (1 / (2 * p)) :=
            ENNReal.rpow_le_rpow hBn' h2p_inv
        _ = ENNReal.ofReal ((max C_B 0 * (n : ℝ) ^ (-(M_pow : ℝ))) ^ (1 / (2 * p))) :=
            ENNReal.ofReal_rpow_of_nonneg
              (mul_nonneg (le_max_right C_B 0) (Real.rpow_nonneg hn₀.le (-(M_pow : ℝ)))) h2p_inv
        _ = ENNReal.ofReal (max C_B 0 ^ (1 / (2 * p)) * (n : ℝ) ^ (-(M_pow : ℝ) * (1 / (2 * p)))) := by
            rw [Real.mul_rpow (le_max_right C_B 0) (Real.rpow_nonneg hn₀.le (-(M_pow : ℝ))),
              ← Real.rpow_mul hn₀.le]
        _ ≤ ENNReal.ofReal (max C_B 0 ^ (1 / (2 * p)) * (n : ℝ) ^ (-(1 / 2 : ℝ))) :=
            ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left
              (Real.rpow_le_rpow_of_exponent_le hn1 hexp_B)
              (Real.rpow_nonneg (le_max_right C_B 0) (1 / (2 * p))))
    have hsumR : ENNReal.ofReal (Real.sqrt K) *
        (eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) +
         eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n)) ≤
        ENNReal.ofReal (Real.sqrt K * (max C_RW 0 + max C_RG 0) * (n : ℝ) ^ (0 + δ)) := by
      have hRWn' : eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) ≤
          ENNReal.ofReal (max C_RW 0 * (n : ℝ) ^ (0 + δ)) :=
        hRWn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C_RW 0) hpowδ_nonneg))
      have hRGn' : eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n) ≤
          ENNReal.ofReal (max C_RG 0 * (n : ℝ) ^ (0 + δ)) :=
        hRGn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C_RG 0) hpowδ_nonneg))
      calc ENNReal.ofReal (Real.sqrt K) *
            (eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) +
             eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n))
          ≤ ENNReal.ofReal (Real.sqrt K) *
              (ENNReal.ofReal (max C_RW 0 * (n : ℝ) ^ (0 + δ)) +
               ENNReal.ofReal (max C_RG 0 * (n : ℝ) ^ (0 + δ))) :=
            mul_le_mul' le_rfl (add_le_add hRWn' hRGn')
        _ = ENNReal.ofReal (Real.sqrt K * (max C_RW 0 + max C_RG 0) * (n : ℝ) ^ (0 + δ)) := by
            rw [← ENNReal.ofReal_add (mul_nonneg (le_max_right C_RW 0) hpowδ_nonneg)
                (mul_nonneg (le_max_right C_RG 0) hpowδ_nonneg),
              ← ENNReal.ofReal_mul (Real.sqrt_nonneg (K : ℝ))]
            congr 1
            ring
    have hg₀ : eLpNorm g₀ (ENNReal.ofReal p) (π_raw n) ≤
        ENNReal.ofReal (cB0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
      calc eLpNorm g₀ (ENNReal.ofReal p) (π_raw n)
          ≤ (Measure.pi fun _ : Fin n => stdPi V) (B n) ^ (1 / (2 * p)) *
              (ENNReal.ofReal (Real.sqrt K) *
                (eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (drawLaw E V n) +
                 eLpNorm (fun x => ‖P.rows K c x‖) (ENNReal.ofReal (2 * p)) (primitiveLaw M V n))) :=
            eLpNorm_badSet_le P K E c hp (hBm n) (hπ_raw_left n) (hπ_raw_right n)
        _ ≤ ENNReal.ofReal (max C_B 0 ^ (1 / (2 * p)) * (n : ℝ) ^ (-(1 / 2 : ℝ))) *
              ENNReal.ofReal (Real.sqrt K * (max C_RW 0 + max C_RG 0) * (n : ℝ) ^ (0 + δ)) :=
            mul_le_mul' hB_rpow hsumR
        _ = ENNReal.ofReal (cB0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
            rw [← ENNReal.ofReal_mul
              (mul_nonneg (Real.rpow_nonneg (le_max_right C_B 0) (1 / (2 * p))) hpowhalf_nonneg)]
            congr 1
            have hexp : (n : ℝ) ^ (-(1 / 2 : ℝ)) * (n : ℝ) ^ (0 + δ) = (n : ℝ) ^ (-(1 / 2 : ℝ) + δ) := by
              rw [← Real.rpow_add hn₀, zero_add]
            dsimp only [cB0]
            calc max C_B 0 ^ (1 / (2 * p)) * (n : ℝ) ^ (-(1 / 2 : ℝ)) *
                  (Real.sqrt K * (max C_RW 0 + max C_RG 0) * (n : ℝ) ^ (0 + δ))
                = max C_B 0 ^ (1 / (2 * p)) * (Real.sqrt K * (max C_RW 0 + max C_RG 0)) *
                    ((n : ℝ) ^ (-(1 / 2 : ℝ)) * (n : ℝ) ^ (0 + δ)) := by ring
              _ = max C_B 0 ^ (1 / (2 * p)) * (Real.sqrt K * (max C_RW 0 + max C_RG 0)) *
                    (n : ℝ) ^ (-(1 / 2 : ℝ) + δ) := by rw [hexp]
    have hη_bound : ((n : ℝ) + 1) ^ D * η n ≤ (n : ℝ) ^ (-(1 / 2 : ℝ)) := by
      have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
      have hcancel : ((n : ℝ) + 1) ^ D * η n = ((n : ℝ) + 1)⁻¹ := by
        dsimp only [η]
        rw [pow_succ', mul_inv_rev, ← mul_assoc, mul_inv_cancel₀ (pow_ne_zero D hn1_pos.ne'), one_mul]
      have hle1 : (n : ℝ) ≤ (n : ℝ) + 1 := by linarith
      have hneghalf : (-1 : ℝ) ≤ -(1 / 2 : ℝ) := by norm_num
      rw [hcancel]
      calc ((n : ℝ) + 1)⁻¹
          ≤ (n : ℝ)⁻¹ := inv_anti₀ hn₀ hle1
        _ = (n : ℝ) ^ (-1 : ℝ) := (Real.rpow_neg_one (n : ℝ)).symm
        _ ≤ (n : ℝ) ^ (-(1 / 2 : ℝ)) := Real.rpow_le_rpow_of_exponent_le hn1 hneghalf
    have hpre_le : ENNReal.ofReal (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η n) ≤
        ENNReal.ofReal (Real.sqrt K * A * (n : ℝ) ^ (-(1 / 2 : ℝ))) := by
      refine ENNReal.ofReal_le_ofReal ?_
      rw [mul_assoc (Real.sqrt K * A)]
      exact mul_le_mul_of_nonneg_left hη_bound (mul_nonneg (Real.sqrt_nonneg (K : ℝ)) hA)
    have hg₁ : eLpNorm g₁ (ENNReal.ofReal p) (π_raw n) ≤
        ENNReal.ofReal (c1 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
      have hLWn' : eLpNorm (fun x => (1 + ‖c‖ + Lambda P K c x) ^ D) (ENNReal.ofReal p) (drawLaw E V n) ≤
          ENNReal.ofReal (max C_LW 0 * (n : ℝ) ^ (0 + δ)) :=
        hLWn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C_LW 0) hpowδ_nonneg))
      calc eLpNorm g₁ (ENNReal.ofReal p) (π_raw n)
          ≤ ENNReal.ofReal (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η n) *
              eLpNorm (fun x => (1 + ‖c‖ + Lambda P K c x) ^ D) (ENNReal.ofReal p) (drawLaw E V n) :=
            eLpNorm_perturb_x0_le P K c hA (hη_pos n).le (hη_le_one n) (htrunc c (n := n))
              (hr_meas n) (hr_dist n) (hproj₁ n) (hπ_raw_left n)
        _ ≤ ENNReal.ofReal (Real.sqrt K * A * (n : ℝ) ^ (-(1 / 2 : ℝ))) *
              ENNReal.ofReal (max C_LW 0 * (n : ℝ) ^ (0 + δ)) :=
            mul_le_mul' hpre_le hLWn'
        _ = ENNReal.ofReal (c1 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
            rw [← ENNReal.ofReal_mul (mul_nonneg (mul_nonneg (Real.sqrt_nonneg (K : ℝ)) hA) hpowhalf_nonneg)]
            congr 1
            have hexp : (n : ℝ) ^ (-(1 / 2 : ℝ)) * (n : ℝ) ^ (0 + δ) = (n : ℝ) ^ (-(1 / 2 : ℝ) + δ) := by
              rw [← Real.rpow_add hn₀, zero_add]
            dsimp only [c1]
            calc Real.sqrt K * A * (n : ℝ) ^ (-(1 / 2 : ℝ)) * (max C_LW 0 * (n : ℝ) ^ (0 + δ))
                = Real.sqrt K * A * max C_LW 0 * ((n : ℝ) ^ (-(1 / 2 : ℝ)) * (n : ℝ) ^ (0 + δ)) := by ring
              _ = Real.sqrt K * A * max C_LW 0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ) := by rw [hexp]
    have hg₂ : eLpNorm g₂ (ENNReal.ofReal p) (π_raw n) ≤
        ENNReal.ofReal (c2 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
      have hstrict : ∀ x₀ ∉ B n, tensorWasserstein p
          ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
          ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) < b n := by
        intro x₀ hx₀
        have hlt : ENNReal.ofReal (C_cond * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) < b n := by
          dsimp only [b]
          exact (ENNReal.ofReal_lt_ofReal_iff (mul_pos hc2_pos hpow_pos)).2
            (mul_lt_mul_of_pos_right hC_lt hpow_pos)
        exact (hcondn x₀ hx₀).trans_lt hlt
      exact eLpNorm_cell_cost_le P K c hp0 (hBm n) (hr_meas n) (hπ_raw_cost n hstrict)
    have hg₃ : eLpNorm g₃ (ENNReal.ofReal p) (π_raw n) ≤
        ENNReal.ofReal (c3 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
      have hLGn' : eLpNorm (fun x => (1 + ‖c‖ + Lambda P K c x) ^ D) (ENNReal.ofReal p) (primitiveLaw M V n) ≤
          ENNReal.ofReal (max C_LG 0 * (n : ℝ) ^ (0 + δ)) :=
        hLGn.trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C_LG 0) hpowδ_nonneg))
      calc eLpNorm g₃ (ENNReal.ofReal p) (π_raw n)
          ≤ ENNReal.ofReal (Real.sqrt K * A * ((n : ℝ) + 1) ^ D * η n) *
              eLpNorm (fun x => (1 + ‖c‖ + Lambda P K c x) ^ D) (ENNReal.ofReal p) (primitiveLaw M V n) :=
            eLpNorm_perturb_x0_le P K c hA (hη_pos n).le (hη_le_one n) (htrunc c (n := n))
              (hr_meas n) (hr_dist n) (hproj₂ n) (hπ_raw_right n)
        _ ≤ ENNReal.ofReal (Real.sqrt K * A * (n : ℝ) ^ (-(1 / 2 : ℝ))) *
              ENNReal.ofReal (max C_LG 0 * (n : ℝ) ^ (0 + δ)) :=
            mul_le_mul' hpre_le hLGn'
        _ = ENNReal.ofReal (c3 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
            rw [← ENNReal.ofReal_mul (mul_nonneg (mul_nonneg (Real.sqrt_nonneg (K : ℝ)) hA) hpowhalf_nonneg)]
            congr 1
            have hexp : (n : ℝ) ^ (-(1 / 2 : ℝ)) * (n : ℝ) ^ (0 + δ) = (n : ℝ) ^ (-(1 / 2 : ℝ) + δ) := by
              rw [← Real.rpow_add hn₀, zero_add]
            dsimp only [c3]
            calc Real.sqrt K * A * (n : ℝ) ^ (-(1 / 2 : ℝ)) * (max C_LG 0 * (n : ℝ) ^ (0 + δ))
                = Real.sqrt K * A * max C_LG 0 * ((n : ℝ) ^ (-(1 / 2 : ℝ)) * (n : ℝ) ^ (0 + δ)) := by ring
              _ = Real.sqrt K * A * max C_LG 0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ) := by rw [hexp]
    rw [hmap_cost]
    calc eLpNorm (fun z : RawCouplingSpace M V n =>
            traceDistance (matMulOutputs P K c (z.1, z.2.1)) (matMulOutputs P K c (z.1, z.2.2)))
          (ENNReal.ofReal p) (π_raw n)
        ≤ eLpNorm g₀ (ENNReal.ofReal p) (π_raw n) + eLpNorm g₁ (ENNReal.ofReal p) (π_raw n) +
            eLpNorm g₂ (ENNReal.ofReal p) (π_raw n) + eLpNorm g₃ (ENNReal.ofReal p) (π_raw n) := hsplit
      _ ≤ ENNReal.ofReal (cB0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) +
            ENNReal.ofReal (c1 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) +
            ENNReal.ofReal (c2 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) +
            ENNReal.ofReal (c3 * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) :=
          add_le_add (add_le_add (add_le_add hg₀ hg₁) hg₂) hg₃
      _ = ENNReal.ofReal ((cB0 + c1 + c2 + c3) * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
          rw [← ENNReal.ofReal_add (mul_nonneg hcB0 hpow_pos.le) (mul_nonneg hc1 hpow_pos.le),
            ← ENNReal.ofReal_add (add_nonneg (mul_nonneg hcB0 hpow_pos.le) (mul_nonneg hc1 hpow_pos.le))
              (mul_nonneg hc2_pos.le hpow_pos.le),
            ← ENNReal.ofReal_add
              (add_nonneg (add_nonneg (mul_nonneg hcB0 hpow_pos.le) (mul_nonneg hc1 hpow_pos.le))
                (mul_nonneg hc2_pos.le hpow_pos.le)) (mul_nonneg hc3 hpow_pos.le)]
          congr 1
          ring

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
