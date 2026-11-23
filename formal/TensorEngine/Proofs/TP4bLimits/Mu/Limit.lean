import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.TP4bLimits.Mu.Correctness
import TensorEngine.Proofs.TP4bLimits.Mu.Regularity

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS
open Limits (PseudoLipschitz)
open Rate

variable {M V S B D : ℕ}

abbrev Selection (M V S T D : ℕ) := Fin D → Fin (T+1) × Row M V S

def selected {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B) (q : Selection M V S T D)
    (j : Fin D) : Row M V S := (assignments u o (q j).1.val).1.subst (q j).2

def empirical {T n : ℕ} (u : Routine M V S B) (o : Outputs M V S B) (q : Selection M V S T D)
    (f : (Fin D → ℝ) → ℝ) (c : Fin S → ℝ) (x : PrimitiveDraw M V n) : ℝ :=
  (∑ i, f (fun j => (q j).2.eval (run u o (initial c x) (q j).1.val).1 i)) / n

def Encoding.test {es : Fin D → Row M V S} (C : Encoding es) (f : (Fin D → ℝ) → ℝ)
    (z : Fin (C.length + C.length) → ℝ) : ℝ := f (fun j => z (C.slot j))

def Encoding.limit {es : Fin D → Row M V S} (C : Encoding es) (f : (Fin D → ℝ) → ℝ)
    (c : Fin S → ℝ) : ℝ := C.prog.encoded.ketAvg (C.test f) c

theorem selection_pl {k : ℕ} (slot : Fin D → Fin k) {f : (Fin D → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    PseudoLipschitz (fun z => f (fun j => z (slot j))) |L| p := by
  let gather (z : Fin k → ℝ) : Fin D → ℝ := fun j => z (slot j)
  have hnorm (z : Fin k → ℝ) : ‖gather z‖ ≤ ‖z‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j => norm_le_pi_norm z (slot j)
  intro x y
  change |f (gather x) - f (gather y)| ≤ |L| * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖
  have hweight : (1 + ‖gather x‖ + ‖gather y‖) ^ p ≤ (1 + ‖x‖ + ‖y‖) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith only [hnorm x, hnorm y]) p
  calc
    |f (gather x) - f (gather y)| ≤
        L * (1 + ‖gather x‖ + ‖gather y‖) ^ p * ‖gather x - gather y‖ := hf _ _
    _ ≤ |L| * (1 + ‖gather x‖ + ‖gather y‖) ^ p * ‖gather x - gather y‖ :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity))
        (norm_nonneg _)
    _ ≤ |L| * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖ :=
      mul_le_mul (mul_le_mul_of_nonneg_left hweight (abs_nonneg L)) (hnorm (x - y))
        (norm_nonneg _) (by positivity)

theorem empirical_selected {T n : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D)
    (f : (Fin D → ℝ) → ℝ) (c : Fin S → ℝ) (x : PrimitiveDraw M V n) :
    empirical u o q f c x = (∑ i, f (fun j => (selected u o q j).eval (initial c x) i)) / n := by
  unfold empirical
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  apply congrArg f
  funext j
  exact (subst_eval (assignments_correct u o ho (initial c x) i.pos (q j).1.val).1 (q j).2 i).symm

theorem empirical_eq {T n : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    (f : (Fin D → ℝ) → ℝ) (c : Fin S → ℝ) (x : PrimitiveDraw M V n) :
    empirical u o q f c x = C.prog.avg (C.test f) c x := by
  simp only [empirical_selected u o ho, PrimitiveProgram.avg, Encoding.test, C.correct]

/-- One compiled assignment gives the limit for every test and every supplied Gaussian realization. -/
structure ReadoutLaw.{w} {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (q : Selection M V S T D) (C : Encoding (selected u o q)) : Prop where
  inProb : ∀ {Ω : ℕ → Type w} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (X : ∀ n, Ω n → PrimitiveDraw M V n), (∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n)) →
    ∀ (θ : ∀ n, Ω n → Fin S → ℝ) (c : Fin S → ℝ), (∀ s, CvP μ (fun n ω => θ n ω s) (c s)) →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
    CvP μ (fun n ω => empirical u o q f (θ n ω) (X n ω)) (C.limit f c)
  ae : ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n),
    (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
    ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ), (∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) →
    ∀ᵐ ω ∂μ, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => empirical u o q f (θ n ω) (X n ω)) atTop (𝓝 (C.limit f (c ω)))
  sharedInProb : ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n),
    (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
    ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ), Measurable c →
    CvP (fun _ => μ) (fun n ω => ‖θ n ω - c ω‖) 0 →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      CvP (fun _ => μ) (fun n ω => empirical u o q f (θ n ω) (X n ω) - C.limit f (c ω)) 0

def MuLimit.{w} {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B) (q : Selection M V S T D) : Prop :=
  Nonempty (Encoding (selected u o q)) ∧ ∀ C : Encoding (selected u o q), ReadoutLaw.{w} u o q C

/-- A local uniform estimate also bounds the displacement of the limiting expectation. -/
private lemma ket_close_of_local_rate {m K : ℕ} (P : ScalarProgram m S)
    {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p)
    {a b : Fin S → ℝ} {r η : ℝ} (hb : ‖b - a‖ < r)
    (hlocal : InvSqRate fun n => matsLaw m n {W | ∃ s : Fin S → ℝ,
      ‖s - a‖ < r ∧ η ≤ |P.avg f s n W - P.ketAvg f a|}) :
    |P.ketAvg f b - P.ketAvg f a| ≤ η := by
  by_contra! hfar
  let δ := |P.ketAvg f b - P.ketAvg f a| - η
  have hδ : 0 < δ := sub_pos.mpr hfar
  let A (n : ℕ) := {W : Idx m n → ℝ | ∃ s : Fin S → ℝ,
    ‖s - a‖ < r ∧ η ≤ |P.avg f s n W - P.ketAvg f a|}
  let E (n : ℕ) := {W : Idx m n → ℝ | δ ≤ |P.avg f b n W - P.ketAvg f b|}
  have hfixed : InvSqRate (fun n => matsLaw m n (E n)) := fixed_avg_invSq P hf b δ hδ
  have hsmall := (rateIdeal_invSqRate.null (rateIdeal_invSqRate.add hlocal hfixed)).eventually
    (gt_mem_nhds (show (0 : ℝ≥0∞) < 1 by exact zero_lt_one))
  obtain ⟨n, hn⟩ := hsmall.exists
  have hcover : (Set.univ : Set (Idx m n → ℝ)) ⊆ A n ∪ E n := by
    intro W _
    by_cases hW : W ∈ A n
    · exact Or.inl hW
    right
    change δ ≤ |P.avg f b n W - P.ketAvg f b|
    have hnear : |P.avg f b n W - P.ketAvg f a| < η :=
      lt_of_not_ge fun h => hW ⟨b, hb, h⟩
    have htri := abs_sub_le (P.ketAvg f b) (P.avg f b n W) (P.ketAvg f a)
    rw [abs_sub_comm (P.ketAvg f b) (P.avg f b n W)] at htri
    dsimp only [δ]
    linarith only [htri, hnear]
  have hone : (1 : ℝ≥0∞) ≤ matsLaw m n (A n) + matsLaw m n (E n) := by
    rw [← measure_univ (μ := matsLaw m n)]
    exact (measure_mono hcover).trans (measure_union_le _ _)
  exact (not_lt_of_ge hone) hn

/-- Deviations from the ket at a nearby center in a prescribed set. -/
private def scalarReadoutBad {K n : ℕ} (P : PrimitiveProgram M V S)
    (f : (Fin (K + K) → ℝ) → ℝ) (U : Set (Fin S → ℝ)) (δ ε : ℝ) :
    Set (PrimitiveDraw M V n) :=
  {x | ∃ b ∈ U, ∃ s : Fin S → ℝ, ‖s - b‖ < δ ∧
    ε ≤ |P.avg f s x - P.encoded.ketAvg f b|}

/-- A finite cover makes the local readout estimate uniform on compact sets of centers. -/
private lemma compact_readout_rate {K : ℕ} (P : PrimitiveProgram M V S)
    {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p)
    {U : Set (Fin S → ℝ)} (hU : IsCompact U) {ε : ℝ} (hε : 0 < ε) :
    ∃ δ > 0, InvSqRate (fun n => primitiveLaw M V n (scalarReadoutBad P f U δ ε)) := by
  classical
  let Q := P.encoded
  choose r hr hrate using fun a : Fin S → ℝ => local_avg_invSq Q hf a (ε / 2) (half_pos hε)
  let ball (a : Fin S → ℝ) := Metric.ball a (r a)
  have hcover : U ⊆ ⋃ a, ball a := fun a _ =>
    Set.mem_iUnion.2 ⟨a, Metric.mem_ball_self (hr a)⟩
  obtain ⟨t, ht⟩ := hU.elim_finite_subcover ball (fun _ => Metric.isOpen_ball) hcover
  have ht' : U ⊆ ⋃ a : t, ball a := by
    intro b hb
    obtain ⟨a, ha⟩ := Set.mem_iUnion.1 (ht hb)
    obtain ⟨hat, hab⟩ := Set.mem_iUnion.1 ha
    exact Set.mem_iUnion.2 ⟨⟨a, hat⟩, hab⟩
  obtain ⟨δ, hδ, hball⟩ := lebesgue_number_lemma_of_metric hU (fun a : t =>
    show IsOpen (ball a) from Metric.isOpen_ball) ht'
  let A (n : ℕ) (a : Fin S → ℝ) := {W : Idx ((M + 1) + V) n → ℝ | ∃ s : Fin S → ℝ,
    ‖s - a‖ < r a ∧ ε / 2 ≤ |Q.avg f s n W - Q.ketAvg f a|}
  refine ⟨δ, hδ, rateIdeal_invSqRate.mono (fun n => ?_)
    (rateIdeal_invSqRate.finset_sum t (fun a _ => hrate a))⟩
  obtain ⟨lift, hlaw, hmatch⟩ := gaussian_completion M V n
  let E := scalarReadoutBad (n := n) P f U δ ε
  have hsub : E ×ˢ (Set.univ : Set (Residual V n)) ⊆ lift ⁻¹' (⋃ a ∈ t, A n a) := by
    intro z hz
    obtain ⟨b, hb, s, hs, herr⟩ := hz.1
    obtain ⟨a, ha⟩ := hball b hb
    have hba : ‖b - (a : Fin S → ℝ)‖ < r a := by
      simpa only [ball, Metric.mem_ball, dist_eq_norm] using ha (Metric.mem_ball_self hδ)
    have hsa : ‖s - (a : Fin S → ℝ)‖ < r a := by
      have hs' : s ∈ Metric.ball b δ := by rwa [Metric.mem_ball, dist_eq_norm]
      simpa only [ball, Metric.mem_ball, dist_eq_norm] using ha hs'
    have hket := ket_close_of_local_rate Q hf hba (hrate a)
    have hmatch' : Q.avg f s n (lift z) = P.avg f s z.1 :=
      avg_of_completion P (hmatch z.1 z.2) f s
    change lift z ∈ ⋃ a ∈ t, A n a
    refine Set.mem_iUnion.2 ⟨a, Set.mem_iUnion.2 ⟨a.property, s, hsa, ?_⟩⟩
    have htri := abs_sub_le (P.avg f s z.1) (Q.ketAvg f a) (Q.ketAvg f b)
    rw [abs_sub_comm (Q.ketAvg f a) (Q.ketAvg f b)] at htri
    change ε ≤ |P.avg f s z.1 - Q.ketAvg f b| at herr
    rw [hmatch']
    linarith only [herr, htri, hket]
  calc
    primitiveLaw M V n E = ((primitiveLaw M V n).prod (matsLaw (V + 1) n)) (E ×ˢ Set.univ) := by
      rw [Measure.prod_prod, measure_univ, mul_one]
    _ ≤ matsLaw ((M + 1) + V) n (⋃ a ∈ t, A n a) :=
      (measure_mono hsub).trans (hlaw.measure_preimage_le _)
    _ ≤ ∑ a ∈ t, matsLaw ((M + 1) + V) n (A n a) := measure_biUnion_finset_le t (A n)

/-- Integer balls and reciprocal tolerances suffice for a fixed test at any realized center. -/
private lemma readout_ae_at_random_center {K : ℕ} (P : PrimitiveProgram M V S)
    {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p)
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop
      (𝓝 (P.encoded.ketAvg f (c ω))) := by
  let U (m : ℕ) := Metric.closedBall (0 : Fin S → ℝ) (m : ℝ)
  let tol (k : ℕ) : ℝ := 1 / ((k : ℝ) + 1)
  have htol (m k : ℕ) : ∀ᵐ ω ∂μ, c ω ∈ U m → ∀ᶠ n in atTop,
      |P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f (c ω)| < tol k := by
    have hk : 0 < tol k := by
      dsimp [tol]
      positivity
    obtain ⟨δ, hδ, hbad⟩ := compact_readout_rate P hf
      (show IsCompact (U m) from isCompact_closedBall _ _) hk
    have hav := ProgramsAS.ae_eventually_of_summable
      (A := fun n => scalarReadoutBad (n := n) P f (U m) δ (tol k))
      (invSq_summable (fun _ => prob_le_one) hbad) μ X
      (fun n => (hX n).measurable) (fun n => (hX n).map_eq)
    filter_upwards [hθ, hav] with ω hlim havoids
    intro hmem
    filter_upwards [Metric.tendsto_nhds.1 hlim δ hδ, havoids] with n hn havoid
    have hclose : ‖θ n ω - c ω‖ < δ := by simpa only [dist_eq_norm] using hn
    exact lt_of_not_ge fun h => havoid ⟨c ω, hmem, θ n ω, hclose, h⟩
  filter_upwards [ae_all_iff.2 (fun m => ae_all_iff.2 (htol m))] with ω hω
  obtain ⟨m, hm⟩ := exists_nat_ge ‖c ω‖
  have hmem : c ω ∈ U m := by
    simpa only [U, Metric.mem_closedBall, dist_zero_right] using hm
  apply Metric.tendsto_nhds.2
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
  filter_upwards [hω m k hmem] with n hn
  rw [Real.dist_eq]
  exact hn.trans hk

/-- Shared random scalar initialization on the given space [eqn:scalar_param_init, TP4b:2263]. -/
theorem random_scalar_mu_limit {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) :
    ∀ᵐ ω ∂μ, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => empirical u o q f (θ n ω) (X n ω)) atTop (𝓝 (C.limit f (c ω))) := by
  let K := C.length
  let P := C.prog
  let avg (ω : Ω) (f : (Fin (K + K) → ℝ) → ℝ) (n : ℕ) := P.avg f (θ n ω) (X n ω)
  let mean (ω : Ω) (f : (Fin (K + K) → ℝ) → ℝ) := P.encoded.ketAvg f (c ω)
  let weight (d : ℕ) (x : Fin (K + K) → ℝ) := (1 + ‖x‖) ^ (d + 1)
  obtain ⟨g, hg, happrox⟩ := countable_weighted_tests (K + K)
  choose A a hpl using hg
  have hgAE (j : ℕ) : ∀ᵐ ω ∂μ, Tendsto (avg ω (g j)) atTop (𝓝 (mean ω (g j))) :=
    readout_ae_at_random_center P (hpl j) X hX θ c hθ
  have hwAE (d : ℕ) : ∀ᵐ ω ∂μ, Tendsto (avg ω (weight d)) atTop (𝓝 (mean ω (weight d))) :=
    readout_ae_at_random_center P (Limits.pseudoLipschitz_one_add_norm_pow d) X hX θ c hθ
  filter_upwards [ae_all_iff.2 hgAE, ae_all_iff.2 hwAE] with ω hωg hωw
  intro f L p hf
  rw [show (fun n => empirical u o q f (θ n ω) (X n ω)) = avg ω (C.test f) from
    funext fun n => empirical_eq u o ho q C f (θ n ω) (X n ω)]
  change Tendsto (avg ω (C.test f)) atTop (𝓝 (mean ω (C.test f)))
  let Z := P.encoded.ketRow (c ω) K K
  have hZ : Outer.CoordPL Z := (Outer.frRows_good (mat := P.encoded.mat) (tr := P.encoded.tr)
    (σ := P.encoded.scale) (K := K) (kernPL_at P.encoded (c ω)) le_rfl).1
  have htest : PseudoLipschitz (C.test f) |L| p := selection_pl C.slot hf
  apply Metric.tendsto_nhds.2
  intro ε hε
  let m := mean ω (weight (p + 1))
  have hm : 0 ≤ m := integral_nonneg fun _ => by positivity
  have hbounded : ∀ᶠ n in atTop, avg ω (weight (p + 1)) n < m + 1 :=
    (hωw (p + 1)).eventually (gt_mem_nhds (show m < m + 1 by linarith))
  let δ := (ε / 2) / (2 * m + 1)
  have hden : 0 < 2 * m + 1 := by linarith
  have hδ : 0 < δ := div_pos (half_pos hε) hden
  have hbudget : δ * (2 * m + 1) = ε / 2 := div_mul_cancel₀ _ hden.ne'
  obtain ⟨j, hj⟩ := happrox (C.test f) |L| p htest δ hδ
  have hemp (n : ℕ) : |avg ω (C.test f) n - avg ω (g j) n| ≤ δ * avg ω (weight (p + 1)) n := by
    let Y := P.rows K (θ n ω) (X n ω)
    simpa only [avg, PrimitiveProgram.avg, ← Finset.mul_sum, mul_div_assoc, Y] using
      (StableDeg.abs_avg_sub_le (fun i => C.test f (Y i)) (fun i => g j (Y i))
        (fun i => δ * weight (p + 1) (Y i)) (fun i => hj (Y i)))
  have hket : |mean ω (C.test f) - mean ω (g j)| ≤ δ * m := by
    change |(∫ ξ, C.test f (Z ξ) ∂stdPi K) - (∫ ξ, g j (Z ξ) ∂stdPi K)| ≤ δ * m
    rw [← integral_sub (StableDeg.integrable_comp_Z hZ htest) (StableDeg.integrable_comp_Z hZ (hpl j))]
    have hwInt : Integrable (fun ξ => δ * weight (p + 1) (Z ξ)) (stdPi K) :=
      (hZ.integrable_pow (p + 2)).const_mul δ
    have hInt := norm_integral_le_of_norm_le (f := fun ξ => C.test f (Z ξ) - g j (Z ξ)) hwInt
      (Eventually.of_forall fun ξ => by
        rw [Real.norm_eq_abs]
        exact hj (Z ξ))
    simpa only [m, mean, ScalarProgram.ketAvg, Z, Real.norm_eq_abs, integral_const_mul] using hInt
  filter_upwards [Metric.tendsto_nhds.1 (hωg j) (ε / 2) (half_pos hε), hbounded] with n hn hw
  rw [Real.dist_eq] at hn ⊢
  have herr := (hemp n).trans (mul_le_mul_of_nonneg_left hw.le hδ.le)
  have htri := StableDeg.abs_sub_le_three (avg ω (C.test f) n) (avg ω (g j) n)
    (mean ω (g j)) (mean ω (C.test f))
  rw [abs_sub_comm (mean ω (g j)) (mean ω (C.test f))] at htri
  calc
    |avg ω (C.test f) n - mean ω (C.test f)| < δ * (m + 1) + ε / 2 + δ * m := by
      linarith only [htri, herr, hn, hket]
    _ = δ * (2 * m + 1) + ε / 2 := by ring
    _ = ε := by rw [hbudget, add_halves]

/-- Convergence in probability to a measurable random center on the given space [eqn:scalar_param_init]. -/
theorem random_scalar_mu_limit_in_probability {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : CvP (fun _ => μ) (fun n ω => ‖θ n ω - c ω‖) 0)
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) (hc : Measurable c) :
    CvP (fun _ => μ) (fun n ω => empirical u o q f (θ n ω) (X n ω) - C.limit f (c ω)) 0 := by
  haveI : IsProbabilityMeasure μ := by
    apply (Measure.isProbabilityMeasure_map_iff (hX 0).measurable.aemeasurable).1
    rw [(hX 0).map_eq]
    infer_instance
  let R (m : ℕ) : Set Ω := {ω | (m : ℝ) < ‖c ω‖}
  have hR (m : ℕ) : MeasurableSet (R m) := measurableSet_lt measurable_const hc.norm
  have hanti : Antitone R := by
    intro i j hij ω hω
    have hle : (i : ℝ) ≤ (j : ℝ) := by exact_mod_cast hij
    exact hle.trans_lt hω
  have hempty : (⋂ m, R m) = ∅ := by
    refine Set.eq_empty_iff_forall_notMem.2 fun ω hω => ?_
    obtain ⟨m, hm⟩ := exists_nat_ge ‖c ω‖
    exact (not_lt_of_ge hm) (Set.mem_iInter.1 hω m)
  have hmass : Tendsto (fun m => μ (R m)) atTop (𝓝 0) := by
    have hfinite : ∃ m, μ (R m) ≠ ∞ := ⟨0, measure_ne_top μ _⟩
    simpa only [Function.comp_def, hempty, measure_empty] using
      tendsto_measure_iInter_atTop (fun m => (hR m).nullMeasurableSet) hanti hfinite
  intro ε hε
  simp only [sub_zero, empirical_eq u o ho q C, Encoding.limit]
  refine tendsto_order.2 ⟨fun η hη => absurd hη (not_lt_zero), ?_⟩
  intro η hη
  obtain ⟨m, hm⟩ := ((tendsto_order.1 hmass).2 η hη).exists
  let U := Metric.closedBall (0 : Fin S → ℝ) (m : ℝ)
  have htest : PseudoLipschitz (C.test f) |L| p := selection_pl C.slot hf
  obtain ⟨δ, hδ, hbad⟩ := compact_readout_rate C.prog htest
    (show IsCompact U from isCompact_closedBall _ _) hε
  let E (n : ℕ) := scalarReadoutBad (n := n) C.prog (C.test f) U δ ε
  let A (n : ℕ) : Set Ω := {ω | δ ≤ ‖θ n ω - c ω‖}
  have hscalar : Tendsto (fun n => μ (A n)) atTop (𝓝 0) := by
    simpa only [A, sub_zero, abs_norm] using hθ δ hδ
  have hdraw : Tendsto (fun n => primitiveLaw M V n (E n)) atTop (𝓝 0) :=
    rateIdeal_invSqRate.null hbad
  have hconst : Tendsto (fun _ : ℕ => μ (R m)) atTop (𝓝 (μ (R m))) := tendsto_const_nhds
  have hsum : Tendsto (fun n => μ (R m) + (μ (A n) + primitiveLaw M V n (E n)))
      atTop (𝓝 (μ (R m))) := by
    simpa only [add_zero] using hconst.add (hscalar.add hdraw)
  filter_upwards [(tendsto_order.1 hsum).2 η hm] with n hn
  have hsub : {ω | ε ≤ |C.prog.avg (C.test f) (θ n ω) (X n ω) -
      C.prog.encoded.ketAvg (C.test f) (c ω)|} ⊆ R m ∪ (A n ∪ (X n) ⁻¹' E n) := by
    intro ω hω
    by_cases htail : ω ∈ R m
    · exact Or.inl htail
    by_cases hδω : ω ∈ A n
    · exact Or.inr (Or.inl hδω)
    have hnorm : ‖c ω‖ ≤ (m : ℝ) := le_of_not_gt htail
    have hmem : c ω ∈ U := by
      simpa only [U, Metric.mem_closedBall, dist_zero_right] using hnorm
    exact Or.inr (Or.inr ⟨c ω, hmem, θ n ω, lt_of_not_ge hδω, hω⟩)
  have hbound : μ (R m ∪ (A n ∪ (X n) ⁻¹' E n)) ≤
      μ (R m) + (μ (A n) + primitiveLaw M V n (E n)) := by
    refine (measure_union_le _ _).trans (add_le_add le_rfl ?_)
    exact (measure_union_le _ _).trans (add_le_add le_rfl ((hX n).measure_preimage_le (E n)))
  exact ((measure_mono hsub).trans hbound).trans_lt hn

/-- Gaussian μ-limit for a representable architecture [thm:mulimit_anyarch, TP4b:2198-2252,2284-2327]. -/
theorem architecture_mu_limit.{w} {T : ℕ} (u : Routine M V S B) (hu : u.Regular)
    (o : Outputs M V S B) (ho : ∀ b, (o b).kernels SmoothKernel)
    (q : Selection M V S T D) (hq : ∀ j, (q j).2.kernels KernelPL) : MuLimit.{w} u o q := by
  refine ⟨encode_family (es := selected u o q) (fun j => encode_row _ (subst_regular
    (assignments_regular u hu o ho (q j).1.val).1 _ (hq j))), fun C => ⟨?_, ?_, ?_⟩⟩
  · intro Ω _ μ X hX θ c hθ f L p hf
    simpa only [empirical_eq u o ho q C, Encoding.limit] using
      nexort_in_probability C.prog (f := C.test f) (selection_pl C.slot hf) hX hθ
  · intro Ω _ μ X hX θ c hθ
    exact random_scalar_mu_limit u o ho q C X hX θ c hθ
  · intro Ω _ μ X hX θ c hc hθ f L p hf
    exact random_scalar_mu_limit_in_probability u o ho q C X hX θ c hθ f L p hf hc

/-- Coordinate tests on a common event give joint convergence of the actual finite logits. -/
theorem ReadoutLaw.predictions_ae.{w} {T : ℕ} {u : Routine M V S B} {o : Outputs M V S B}
    {q : Selection M V S T D} {C : Encoding (selected u o q)} (h : ReadoutLaw.{w} u o q C)
    {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n j => (q j).2.mean (run u o (initial (θ n ω) (X n ω)) (q j).1.val).1)
      atTop (𝓝 (fun j => C.limit (fun z => z j) (c ω))) := by
  filter_upwards [h.ae X hX θ c hθ] with ω hω
  exact tendsto_pi_nhds.2 fun j => hω (fun z => z j) 1 0 (Programs.pseudoLipschitz_coord j)

/-- A fixed sequence of finite test sets gives one event for the entire prediction trajectory [TP4b:2198-2206]. -/
theorem prediction_trajectory_ae.{w} (u : Routine M V S B) (hu : u.Regular)
    (o : Outputs M V S B) (ho : ∀ b, (o b).kernels SmoothKernel)
    (test : ℕ → Fin D → Row M V S) (ht : ∀ t j, (test t j).kernels KernelPL) :
    let q := fun (t : ℕ) (j : Fin D) => (Fin.last t, test t j)
    ∃ C : (t : ℕ) → Encoding (selected u o (q t)),
      ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n),
      (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
      ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ), (∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) →
      ∀ᵐ ω ∂μ, ∀ t, Tendsto (fun n j => (test t j).mean (run u o (initial (θ n ω) (X n ω)) t).1)
        atTop (𝓝 (fun j => (C t).limit (fun z => z j) (c ω))) := by
  let q (t : ℕ) : Selection M V S t D := fun j => (Fin.last t, test t j)
  have laws (t : ℕ) : MuLimit.{w} u o (q t) := architecture_mu_limit u hu o ho (q t) (ht t)
  let C (t : ℕ) := Classical.choice (laws t).1
  refine ⟨C, ?_⟩
  intro Ω _ μ X hX θ c hθ
  exact ae_all_iff.2 fun t => ((laws t).2 (C t)).predictions_ae X hX θ c hθ

end TensorEngine.Programs.Mu
