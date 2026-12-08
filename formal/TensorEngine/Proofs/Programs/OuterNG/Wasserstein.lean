/- Rem 2.6.11's Wasserstein rate [TP4b:1241-1246, 4413-4423]. Under Def 1.2.5's a.s. Õ the laws of the scalars need not
   approach δ at c̊ at any power rate (`nexort_wasserstein_witness`). Under Õ in every Lᵖ, the fix [TP4b:4421] proposes,
   every scalar of a polynomially smooth program reaches δ at c̊ in every W_q at rate Õ(n^-1/2)
   (`nexort_scalar_wasserstein`). -/
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.Programs.OuterAS.Counterexample
import TensorEngine.Proofs.Programs.OuterNG.Feedback
import TensorEngine.Proofs.Programs.OuterNG.Interleaved
import TensorEngine.Proofs.Programs.OuterNG.KetLaw

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {S : Type*} [MeasurableSpace S] {μ : Measure S}

/-- Def 1.2.5's Õ(n^-1/2) [TP4b:433] read in every Lᵖ, as [TP4b:4421] proposes. -/
def LpRootRate (μ : Measure S) (Y : ℕ → S → ℝ) : Prop :=
  ∀ p : ℝ, 1 ≤ p → ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * eLpNorm (Y n) (ENNReal.ofReal p) μ) atTop (𝓝 0)

theorem LpRootRate.eventually_le_one {Y : ℕ → S → ℝ} (h : LpRootRate μ Y) {p : ℝ} (hp : 1 ≤ p) :
    ∀ᶠ n in atTop, eLpNorm (Y n) (ENNReal.ofReal p) μ ≤ 1 := by
  have ht := h p hp (1 / 2) one_half_pos
  simp only [sub_self, ENNReal.rpow_zero, one_mul] at ht
  exact (ht.eventually (gt_mem_nhds zero_lt_one)).mono fun _ hn => hn.le

private lemma natCast_rpow {n : ℕ} (hn : 0 < n) (s : ℝ) : (n : ℝ≥0∞) ^ s = ENNReal.ofReal ((n : ℝ) ^ s) := by
  rw [← ENNReal.ofReal_natCast, ENNReal.ofReal_rpow_of_pos (Nat.cast_pos.2 hn)]

/-- Markov at a large enough order: an Lᵖ root rate has its tails in every tail ideal. -/
theorem LpRootRate.rootRate [IsProbabilityMeasure μ] {Y : ℕ → S → ℝ} (h : LpRootRate μ Y) (I : TailIdeal) :
    RootRate I (fun _ => μ) Y := by
  intro ε hε δ hδ
  obtain ⟨k, hk⟩ := exists_nat_gt (2 * (I.order : ℝ) / ε)
  have hk₀ : (0 : ℝ) < k := lt_of_le_of_lt (by positivity) hk
  have hkε : (I.order : ℝ) ≤ k * (ε / 2) := by
    rw [div_lt_iff₀ hε] at hk
    linarith
  have hev := (tendsto_add_atTop_nat 1).eventually
    ((h k (by exact_mod_cast hk₀) (ε / 2) (half_pos hε)).eventually (gt_mem_nhds zero_lt_one))
  refine I.ideal.mono_eventually (fun _ => prob_le_one) (hev.mono fun m hm => ?_)
    (I.ideal.inv_pow (ENNReal.ofReal (δ ^ k)⁻¹) ENNReal.ofReal_ne_top)
  rw [ENNReal.ofReal_natCast, natCast_rpow (Nat.succ_pos m)] at hm
  have hN : (0 : ℝ) < ((m + 1 : ℕ) : ℝ) := by positivity
  rw [← ofReal_div_pow]
  set N : ℝ := ((m + 1 : ℕ) : ℝ) with hNdef
  have hN1 : 1 ≤ N := by
    rw [hNdef]
    exact_mod_cast Nat.succ_pos m
  let t := δ * N ^ (-(1 / 2 : ℝ) + ε)
  have ht : 0 < t := mul_pos hδ (Real.rpow_pos_of_pos hN _)
  -- The Lᵏ norm is at most n^-(1/2-ε/2).
  have hE : eLpNorm (Y (m + 1)) (k : ℝ≥0∞) μ ≤ ENNReal.ofReal (N ^ ((1 / 2 : ℝ) - ε / 2))⁻¹ := by
    rw [ENNReal.ofReal_inv_of_pos (Real.rpow_pos_of_pos hN _), ENNReal.le_inv_iff_mul_le, mul_comm]
    exact hm.le
  have hset : {ω | t ≤ |Y (m + 1) ω|} = {ω | ENNReal.ofReal t ≤ ‖Y (m + 1) ω‖ₑ} := by
    ext ω
    simp only [Set.mem_ofPred_eq, Real.enorm_eq_ofReal_abs, ENNReal.ofReal_le_ofReal_iff (abs_nonneg _)]
  have hmk := mul_meas_ge_le_pow_eLpNorm' (μ := μ) (p := (k : ℝ≥0∞)) (by exact_mod_cast hk₀.ne')
    (ENNReal.natCast_ne_top k) (f := Y (m + 1)) (ENNReal.ofReal t)
  rw [ENNReal.toReal_natCast, ← hset, ENNReal.rpow_natCast, ENNReal.rpow_natCast,
    ← ENNReal.ofReal_pow ht.le] at hmk
  -- Markov, then the real exponent count: n^(-(1/2-ε/2)k) / (δ n^(-1/2+ε))^k = δ^-k n^(-εk/2).
  have hpow : N ^ I.order ≤ (N ^ ((1 / 2 : ℝ) - ε / 2)) ^ k * (N ^ (-(1 / 2 : ℝ) + ε)) ^ k := by
    rw [← Real.rpow_natCast N, ← Real.rpow_natCast (N ^ _), ← Real.rpow_natCast (N ^ _), ← Real.rpow_mul hN.le,
      ← Real.rpow_mul hN.le, ← Real.rpow_add hN]
    exact Real.rpow_le_rpow_of_exponent_le hN1 (by nlinarith)
  calc
    μ {ω | t ≤ |Y (m + 1) ω|} ≤ eLpNorm (Y (m + 1)) (k : ℝ≥0∞) μ ^ k / ENNReal.ofReal (t ^ k) := by
      rw [ENNReal.le_div_iff_mul_le (Or.inl (by simpa using pow_pos ht k)) (Or.inl ENNReal.ofReal_ne_top),
        mul_comm]
      exact hmk
    _ ≤ ENNReal.ofReal ((N ^ ((1 / 2 : ℝ) - ε / 2))⁻¹ ^ k) / ENNReal.ofReal (t ^ k) := by
      rw [ENNReal.ofReal_pow (inv_nonneg.2 (Real.rpow_nonneg hN.le ((1 / 2 : ℝ) - ε / 2)))]
      gcongr
    _ = ENNReal.ofReal ((N ^ ((1 / 2 : ℝ) - ε / 2))⁻¹ ^ k / t ^ k) :=
      (ENNReal.ofReal_div_of_pos (pow_pos ht k)).symm
    _ ≤ _ := by
      refine ENNReal.ofReal_le_ofReal ?_
      have hrw : (N ^ ((1 / 2 : ℝ) - ε / 2))⁻¹ ^ k / t ^ k =
          (δ ^ k)⁻¹ / ((N ^ ((1 / 2 : ℝ) - ε / 2)) ^ k * (N ^ (-(1 / 2 : ℝ) + ε)) ^ k) := by
        dsimp only [t]
        rw [inv_pow, mul_pow]
        field_simp
      rw [hrw]
      exact div_le_div_of_nonneg_left (by positivity) (by positivity) hpow

/-- Prepending a coordinate keeps the Lᵖ root rate of the sup-norm error. -/
theorem lpRootRate_cons {r : ℕ} {v : ℕ → S → Fin r → ℝ} {b : Fin r → ℝ} {y : ℕ → S → ℝ} {a : ℝ}
    (hvm : ∀ n, AEMeasurable (v n) μ) (hym : ∀ n, AEMeasurable (y n) μ)
    (hv : LpRootRate μ (fun n ω => ‖v n ω - b‖)) (hy : LpRootRate μ (fun n ω => y n ω - a)) :
    LpRootRate μ (fun n ω => ‖Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω) - Fin.cons a b‖) := by
  intro p hp ε hε
  have hr : 1 ≤ ENNReal.ofReal p := by simpa only [ENNReal.ofReal_one] using ENNReal.ofReal_le_ofReal hp
  have hc : Continuous (fun z : ℝ × (Fin r → ℝ) => Fin.cons (α := fun _ => ℝ) z.1 z.2) :=
    Continuous.finCons (A := fun _ => ℝ) continuous_fst continuous_snd
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (by simpa only [add_zero] using (hy p hp ε hε).add (hv p hp ε hε)) (fun _ => zero_le) fun n => ?_
  rw [← mul_add]
  refine mul_le_mul_right ?_ _
  have hm : AEStronglyMeasurable (fun ω => ‖Fin.cons (α := fun _ => ℝ) (y n ω) (v n ω) - Fin.cons a b‖) μ :=
    ((hc.measurable.comp_aemeasurable ((hym n).prodMk (hvm n))).sub_const _).norm.aestronglyMeasurable
  calc
    _ ≤ eLpNorm ((fun ω => ‖y n ω - a‖) + fun ω => ‖v n ω - b‖) (ENNReal.ofReal p) μ :=
      eLpNorm_mono_real hm fun ω => (norm_norm _).trans_le (norm_cons_sub_le _ _ _ _)
    _ ≤ _ := by
      refine (eLpNorm_add_le hr).trans_eq ?_
      rw [eLpNorm_norm _ ((hym n).sub_const a).aestronglyMeasurable]

variable {M V d K : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M) {f : (Fin (K + K) → ℝ) → ℝ}
    {c₀ : Fin d → ℝ} [IsProbabilityMeasure μ] {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ}

/-- One smooth Avg keeps the Lᵖ root rate of its scalar inputs under any coupling with the draw: its error is the
    fluctuation `uniform_fluctuations`, the mean's slope `mean_scalar_stability` times the input error (Hölder), and
    the bias `mean_ket_bias`. -/
theorem readout_lp_rate (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    LpRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) := by
  intro p hp ε hε
  obtain ⟨k, hk⟩ := exists_nat_ge p
  have hk₀ : 0 < k := by exact_mod_cast zero_lt_one.trans_le (hp.trans hk)
  obtain ⟨D, C, Z, hZm, hZ, hfluct⟩ := uniform_fluctuations P E hs hf k hk₀
  obtain ⟨-, -, B, J, hstab⟩ := mean_scalar_stability P E hs hf
  have hbias := mean_ket_bias P E hs hf c₀ ε hε
  let L := D + J + 1
  let e (n : ℕ) (ω : S) := ‖θ n ω - c₀‖
  let base (n : ℕ) (ω : S) := 1 + 2 * ‖c₀‖ + e n ω
  let T (n : ℕ) (ω : S) := base n ω ^ L
  let bias (n : ℕ) := readoutMean P E f n c₀ - P.encoded.ketAvg f c₀
  have hbase (n : ℕ) (ω : S) : 1 ≤ base n ω := by
    have := norm_nonneg c₀
    have := norm_nonneg (θ n ω - c₀)
    dsimp only [base, e]
    linarith
  have hpt (n : ℕ) (ω : S) : ‖P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀‖ ≤
      |Z n (X n ω)| * T n ω + |B| * (T n ω * e n ω) + |bias n| := by
    have hθn : ‖θ n ω‖ ≤ ‖c₀‖ + e n ω := calc
      ‖θ n ω‖ = ‖(θ n ω - c₀) + c₀‖ := by rw [sub_add_cancel]
      _ ≤ _ := (norm_add_le _ _).trans_eq (add_comm _ _)
    have h₁ : (1 + ‖θ n ω‖) ^ D ≤ T n ω := calc
      _ ≤ base n ω ^ D := pow_le_pow_left₀ (by positivity) (by dsimp only [base]; linarith [norm_nonneg c₀]) D
      _ ≤ _ := pow_le_pow_right₀ (hbase n ω) (by omega)
    have h₂ : (1 + ‖θ n ω‖ + ‖c₀‖) ^ J ≤ T n ω := calc
      _ ≤ base n ω ^ J := pow_le_pow_left₀ (by positivity) (by dsimp only [base]; linarith) J
      _ ≤ _ := pow_le_pow_right₀ (hbase n ω) (by omega)
    have hm₁ := (hfluct n (θ n ω) (X n ω)).trans (mul_le_mul_of_nonneg_left h₁ (abs_nonneg _))
    have hm₂ : |readoutMean P E f n (θ n ω) - readoutMean P E f n c₀| ≤ |B| * (T n ω * e n ω) := by
      refine (hstab n (θ n ω) c₀).trans ?_
      rw [mul_assoc]
      exact mul_le_mul (le_abs_self B) (mul_le_mul_of_nonneg_right h₂ (norm_nonneg _)) (by positivity)
        (abs_nonneg B)
    rw [Real.norm_eq_abs]
    calc
      _ = |((P.avg f (θ n ω) (X n ω) - readoutMean P E f n (θ n ω)) +
          (readoutMean P E f n (θ n ω) - readoutMean P E f n c₀)) + bias n| := by
        congr 1
        dsimp only [bias]
        ring
      _ ≤ _ := ((abs_add_le _ _).trans (add_le_add_left (abs_add_le _ _) _)).trans
        (add_le_add_left (add_le_add hm₁ hm₂) _)
  -- Exponents: Lᵖ of the error, L^{2p} for each Hölder factor.
  let r : ℝ≥0∞ := ENNReal.ofReal p
  have hr : 1 ≤ r := by simpa only [ENNReal.ofReal_one] using ENNReal.ofReal_le_ofReal hp
  have h2r : ENNReal.ofReal (2 * p) = 2 * r := by
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  have : ENNReal.HolderTriple (2 * r) (2 * r) r := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  have hZX (n : ℕ) : AEStronglyMeasurable (fun ω => Z n (X n ω)) μ :=
    ((hZm n).comp (hX n).measurable).aestronglyMeasurable
  have he (n : ℕ) : AEMeasurable (e n) μ := ((hm n).sub_const c₀).norm
  have hbaseM (n : ℕ) : AEStronglyMeasurable (base n) μ := (aemeasurable_const.add (he n)).aestronglyMeasurable
  have hT (n : ℕ) : AEStronglyMeasurable (T n) μ := (hbaseM n).pow L
  have hy (n : ℕ) : AEStronglyMeasurable (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) μ :=
    (((measurable_readout P hf.1.continuous n).comp_aemeasurable
      ((hX n).aemeasurable.prodMk (hm n))).sub_const _).aestronglyMeasurable
  -- The fluctuation is O(n^-1/2) in L^{2k}, hence in L^{2p}.
  let fl (n : ℕ) : ℝ := (max C 0 / ((n : ℝ) + 1) ^ k) ^ (((2 * k : ℕ) : ℝ))⁻¹
  have hfl (n : ℕ) : eLpNorm (fun ω => Z n (X n ω)) (2 * r) μ ≤ ENNReal.ofReal (fl n) := by
    have h2k : 2 * r ≤ ((2 * k : ℕ) : ℝ≥0∞) := by
      rw [← h2r, ← ENNReal.ofReal_natCast]
      exact ENNReal.ofReal_le_ofReal (by push_cast; linarith)
    have hq₀ : ((2 * k : ℕ) : ℝ≥0∞) ≠ 0 := by exact_mod_cast (show 2 * k ≠ 0 by omega)
    have hmem : MemLp (Z n) (2 * k : ℕ) (drawLaw E V n) :=
      (integrable_norm_rpow_iff (hZm n).aestronglyMeasurable hq₀ (ENNReal.natCast_ne_top _)).1 (by
        simpa only [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast] using (hZ n).1)
    rw [show (fun ω => Z n (X n ω)) = Z n ∘ X n from rfl,
      eLpNorm_comp_measurePreserving (hZm n).aestronglyMeasurable (hX n)]
    refine (eLpNorm_le_eLpNorm_of_exponent_le h2k).trans ?_
    rw [hmem.eLpNorm_eq_integral_rpow_norm hq₀ (ENNReal.natCast_ne_top _)]
    simp only [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast]
    exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow (integral_nonneg fun _ => by positivity)
      ((hZ n).2.trans (div_le_div_of_nonneg_right (le_max_left _ _) (by positivity))) (by positivity))
  have hflRate : Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * fl n) atTop (𝓝 0) := by
    let c := max C 0 ^ (((2 * k : ℕ) : ℝ))⁻¹
    have hdecay : Tendsto (fun n : ℕ => c * (n : ℝ) ^ (-ε)) atTop (𝓝 0) := by
      simpa only [mul_zero, Function.comp_def] using
        ((tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop).const_mul c
    refine squeeze_zero' (Eventually.of_forall fun n => by positivity) ?_ hdecay
    filter_upwards [eventually_ge_atTop 1] with n hn
    have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn
    have hroot : (((n : ℝ) + 1) ^ k) ^ (((2 * k : ℕ) : ℝ))⁻¹ = ((n : ℝ) + 1) ^ (1 / 2 : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity)]
      congr 1
      push_cast
      field_simp
    calc
      _ = (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * (c / ((n : ℝ) + 1) ^ (1 / 2 : ℝ)) := by
        dsimp only [fl]
        rw [Real.div_rpow (le_max_right _ _) (by positivity), hroot]
      _ ≤ (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * (c / (n : ℝ) ^ (1 / 2 : ℝ)) := by
        gcongr
        linarith
      _ = _ := by
        rw [div_eq_mul_inv c, ← Real.rpow_neg hn₀.le, mul_left_comm, ← Real.rpow_add hn₀]
        ring_nf
  -- The polynomial envelope stays bounded in L^{2p}.
  let s : ℝ := 2 * p * L
  have hs : 1 ≤ s := by
    have : (1 : ℝ) ≤ L := by exact_mod_cast Nat.succ_pos _
    dsimp only [s]
    nlinarith
  let KT : ℝ≥0∞ := (ENNReal.ofReal (1 + 2 * ‖c₀‖) + 1) ^ (L : ℝ)
  have hKT : KT ≠ ∞ := ENNReal.rpow_ne_top_of_nonneg (Nat.cast_nonneg _)
    (ENNReal.add_ne_top.2 ⟨ENNReal.ofReal_ne_top, ENNReal.one_ne_top⟩)
  have hTle : ∀ᶠ n in atTop, eLpNorm (T n) (2 * r) μ ≤ KT := by
    filter_upwards [hθ.eventually_le_one hs] with n hn
    have hL : (0 : ℝ) < L := by positivity
    have hpow : (fun ω => ‖base n ω‖ ^ (L : ℝ)) = T n := funext fun ω => by
      rw [Real.norm_of_nonneg (zero_le_one.trans (hbase n ω)), Real.rpow_natCast]
    rw [← hpow, eLpNorm_norm_rpow _ (hbaseM n) hL, ← h2r, ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.rpow_le_rpow ((eLpNorm_add_le (p := ENNReal.ofReal s)
      (f := fun _ => 1 + 2 * ‖c₀‖) (g := e n) (by simpa using ENNReal.ofReal_le_ofReal hs)).trans
      (add_le_add (le_of_eq ?_) hn)) (Nat.cast_nonneg _)
    rw [eLpNorm_const' _ (ENNReal.ofReal_pos.2 (by linarith)).ne' ENNReal.ofReal_ne_top, measure_univ,
      ENNReal.one_rpow, mul_one, Real.enorm_eq_ofReal (by positivity)]
  -- Hölder and the triangle inequality on the pointwise bound.
  have hmain (n : ℕ) : eLpNorm (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) r μ ≤
      eLpNorm (fun ω => Z n (X n ω)) (2 * r) μ * eLpNorm (T n) (2 * r) μ +
        ‖|B|‖ₑ * (eLpNorm (T n) (2 * r) μ * eLpNorm (e n) (2 * r) μ) + ‖|bias n|‖ₑ := by
    let g₁ : S → ℝ := fun ω => |Z n (X n ω)| * T n ω
    let g₂ : S → ℝ := fun ω => |B| * (T n ω * e n ω)
    let g₃ : S → ℝ := fun _ => |bias n|
    have h₁ : eLpNorm g₁ r μ ≤ eLpNorm (fun ω => Z n (X n ω)) (2 * r) μ * eLpNorm (T n) (2 * r) μ := by
      refine (eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * r) (q := 2 * r) (r := r)
        (fun u v : ℝ => |u| * v) 1 ((continuous_abs.comp continuous_fst).mul continuous_snd) (hZX n) (hT n)
        (ae_of_all _ fun ω => by simp)).trans_eq ?_
      rw [ENNReal.coe_one, one_mul]
    have h₂ : eLpNorm g₂ r μ ≤ ‖|B|‖ₑ * (eLpNorm (T n) (2 * r) μ * eLpNorm (e n) (2 * r) μ) := by
      rw [show g₂ = |B| • fun ω => T n ω * e n ω from rfl, eLpNorm_const_smul]
      refine mul_le_mul_right ((eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * r) (q := 2 * r) (r := r)
        (fun u v : ℝ => u * v) 1 continuous_mul (hT n) (he n).aestronglyMeasurable
        (ae_of_all _ fun ω => by simp [norm_mul])).trans_eq ?_) _
      rw [ENNReal.coe_one, one_mul]
    have h₃ : eLpNorm g₃ r μ = ‖|bias n|‖ₑ := by
      rw [eLpNorm_const' _ (zero_lt_one.trans_le hr).ne' ENNReal.ofReal_ne_top, measure_univ, ENNReal.one_rpow,
        mul_one]
    calc
      _ ≤ eLpNorm (g₁ + g₂ + g₃) r μ := eLpNorm_mono_real (hy n) (hpt n)
      _ ≤ eLpNorm g₁ r μ + eLpNorm g₂ r μ + eLpNorm g₃ r μ :=
        (eLpNorm_add_le hr).trans (add_le_add_left (eLpNorm_add_le hr) _)
      _ ≤ _ := add_le_add (add_le_add h₁ h₂) h₃.le
  -- Each term of the bound is o(n^{-(1/2-ε)}).
  let w (n : ℕ) : ℝ≥0∞ := (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε)
  have hθ2 : Tendsto (fun n => w n * eLpNorm (e n) (2 * r) μ) atTop (𝓝 0) := by
    simpa only [h2r] using hθ (2 * p) (by linarith) ε hε
  have hfl0 : Tendsto (fun n => w n * ENNReal.ofReal (fl n)) atTop (𝓝 0) := by
    have h : Tendsto (fun n : ℕ => ENNReal.ofReal ((n : ℝ) ^ ((1 / 2 : ℝ) - ε) * fl n)) atTop (𝓝 0) := by
      simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal hflRate
    refine h.congr' ?_
    filter_upwards [eventually_ge_atTop 1] with n hn
    dsimp only [w]
    rw [natCast_rpow hn, ← ENNReal.ofReal_mul (Real.rpow_nonneg (Nat.cast_nonneg _) _)]
  have hbias0 : Tendsto (fun n => w n * ‖|bias n|‖ₑ) atTop (𝓝 0) := by
    have h : Tendsto (fun n : ℕ => ENNReal.ofReal |(n : ℝ) ^ ((1 / 2 : ℝ) - ε) * bias n|) atTop (𝓝 0) := by
      simpa only [abs_zero, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal hbias.abs
    refine h.congr' ?_
    filter_upwards [eventually_ge_atTop 1] with n hn
    dsimp only [w]
    rw [natCast_rpow hn, Real.enorm_eq_ofReal (abs_nonneg _), abs_mul,
      abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg _) _),
      ENNReal.ofReal_mul (Real.rpow_nonneg (Nat.cast_nonneg _) _)]
  have h₁ : Tendsto (fun n => w n * ENNReal.ofReal (fl n) * KT) atTop (𝓝 0) := by
    simpa only [zero_mul] using ENNReal.Tendsto.mul_const hfl0 (Or.inr hKT)
  have h₂ : Tendsto (fun n => ‖|B|‖ₑ * KT * (w n * eLpNorm (e n) (2 * r) μ)) atTop (𝓝 0) := by
    simpa only [mul_zero] using ENNReal.Tendsto.const_mul hθ2 (Or.inr (ENNReal.mul_ne_top enorm_ne_top hKT))
  have hlim := (h₁.add h₂).add hbias0
  rw [add_zero, add_zero] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [hTle] with n hn
  calc
    _ ≤ w n * (ENNReal.ofReal (fl n) * KT + ‖|B|‖ₑ * (KT * eLpNorm (e n) (2 * r) μ) + ‖|bias n|‖ₑ) :=
      mul_le_mul_right ((hmain n).trans (add_le_add (add_le_add (mul_le_mul' (hfl n) hn)
        (mul_le_mul_right (mul_le_mul_left hn _) _)) le_rfl)) _
    _ = _ := by ring

/-- An Lᵖ root rate around v puts the laws within Õ(n^-1/2) of δ at v in every W_q, q ≥ 1. -/
theorem LpRootRate.wasserstein_dirac {b : ℕ} {Y : ℕ → S → Fin b → ℝ} (hY : ∀ n, AEMeasurable (Y n) μ)
    {v : Fin b → ℝ} (h : LpRootRate μ (fun n ω => ‖Y n ω - v‖)) (q : ℝ) (hq : 1 ≤ q) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * wasserstein q (μ.map (Y n)) (Measure.dirac v))
      atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by
    simpa only [mul_zero] using ENNReal.Tendsto.const_mul (a := ENNReal.ofReal (Real.sqrt b)) (h q hq ε hε)
      (Or.inr ENNReal.ofReal_ne_top))
    (fun _ => zero_le) fun n => ?_
  exact (mul_le_mul_right (wasserstein_dirac_le (hY n) _ (zero_lt_one.trans_le hq)) _).trans_eq
    (mul_left_comm _ _ _)

variable {r : ℕ}

/-- Lᵖ root rates propagate through every Avg of a Setup 2.6.4 history, fed-back scalars included. -/
theorem nongaussian_history_lp_rate (H : ScalarHistory M V d r)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) (hm : ∀ n, AEMeasurable (θ n) μ) (hs : H.Smooth)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    LpRootRate μ (fun n ω => ‖H.eval (X n ω) (θ n ω) - H.limit c₀‖) := by
  induction H with
  | inputs => exact hθ
  | @avg r k H P i ih =>
    have hmv := aemeasurable_history H (fun n => (hX n).measurable) hm
    let y (n : ℕ) (ω : S) := P.avg (fun u => u i) (H.eval (X n ω) (θ n ω)) (X n ω)
    have hy (n : ℕ) : AEMeasurable (y n) μ :=
      (measurable_readout (K := k) P (continuous_apply i) n).comp_aemeasurable
        (f := fun ω => ((X n ω, H.eval (X n ω) (θ n ω)) : VectorInput M V r n)) ((hX n).aemeasurable.prodMk (hmv n))
    have hrate : LpRootRate μ (fun n ω => y n ω - P.encoded.ketAvg (fun u => u i) (H.limit c₀)) :=
      readout_lp_rate P E hs.2 (Univ.polySmooth_coord i) hX hmv (ih hs.1)
    exact lpRootRate_cons hmv hy (ih hs.1) hrate

variable {a b : ℕ}

/-- Rem 2.6.11 [TP4b:1241-1246] with initial scalars Õ(n^-1/2) in every Lᵖ [TP4b:4421]: every scalar of a polynomially
    smooth Def 2.6.1 program, Gaussian (`drawLaw_gaussianEntries`) or not, is Õ(n^-1/2) in every Lᵖ, and its law is
    within Õ(n^-1/2) of δ at c̊ in W_q for every finite real q ≥ 1. -/
theorem nexort_scalar_wasserstein (N : Nexort M V d a b) (hS : N.Smooth)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) {v : Fin b → ℝ} (hv : (N.hist hS.pl).KetLimit c₀ v) :
    LpRootRate μ (fun n ω => ‖(N.exec (X n ω) (θ n ω)).2 - v‖) ∧
      ∀ q : ℝ, 1 ≤ q → ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) *
        wasserstein q (μ.map fun ω => (N.exec (X n ω) (θ n ω)).2) (Measure.dirac v)) atTop (𝓝 0) := by
  obtain rfl := (ScalarHistory.ketLimit_iff c₀ _ v).1 hv
  have hscal (n : ℕ) (ω : S) : (N.exec (X n ω) (θ n ω)).2 = (N.hist hS.pl).eval (X n ω) (θ n ω) :=
    (Nexort.compile_exec N hS.pl _ _).1
  simp only [hscal]
  have hrate := nongaussian_history_lp_rate E (N.hist hS.pl) hX hm (N.hist_smooth hS hS.pl) hθ
  exact ⟨hrate, hrate.wasserstein_dirac (aemeasurable_history _ (fun n => (hX n).measurable) hm)⟩

/-- The cutoff 1/log(n+3) of `nexort_wasserstein_witness`. -/
def logCutoff (n : ℕ) : unitInterval :=
  ⟨1 / Real.log ((n : ℝ) + 3), by
    have h : 1 < Real.log ((n : ℝ) + 3) := (Real.lt_log_iff_exp_lt (by positivity)).2
      (Real.exp_one_lt_d9.trans_le (by linarith [Nat.cast_nonneg (α := ℝ) n]))
    exact ⟨(one_div_pos.2 (zero_lt_one.trans h)).le, (div_le_one (zero_lt_one.trans h)).2 h.le⟩⟩

private theorem log_add_three_tendsto : Tendsto (fun n : ℕ => Real.log ((n : ℝ) + 3)) atTop atTop :=
  Real.tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)

private theorem logCutoff_tendsto : Tendsto (fun n => (logCutoff n : ℝ)) atTop (𝓝 0) :=
  log_add_three_tendsto.inv_tendsto_atTop.congr fun _ => (one_div _).symm

/-- log(n+3)^(-1/q) decays slower than every power of n. -/
private theorem log_root_slow {q ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ) ^ ε * Real.log ((n : ℝ) + 3) ^ (-(1 / q))) atTop atTop := by
  have ho := (isLittleO_log_rpow_rpow_atTop (1 / q) hε).tendsto_div_nhds_zero
  have hpos : ∀ᶠ x : ℝ in atTop, Real.log x ^ (1 / q) / x ^ ε ∈ Set.Ioi 0 := by
    filter_upwards [eventually_gt_atTop 1] with x hx
    have := Real.log_pos hx
    exact div_pos (Real.rpow_pos_of_pos this _) (Real.rpow_pos_of_pos (zero_lt_one.trans hx) _)
  have hshift : Tendsto (fun n : ℕ => (n : ℝ) + 3) atTop atTop :=
    tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds
  have h := Tendsto.const_mul_atTop (show (0 : ℝ) < 4 ^ (-ε) by positivity)
    ((tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨ho, hpos⟩)).comp hshift)
  refine tendsto_atTop_mono' atTop ?_ h
  filter_upwards [eventually_ge_atTop 1] with n hn
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hm : (0 : ℝ) < (n : ℝ) + 3 := by positivity
  have hL : 0 < Real.log ((n : ℝ) + 3) := Real.log_pos (by linarith)
  change 4 ^ (-ε) * (Real.log ((n : ℝ) + 3) ^ (1 / q) / ((n : ℝ) + 3) ^ ε)⁻¹ ≤ _
  rw [inv_div, div_eq_mul_inv, ← Real.rpow_neg hL.le, ← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (Real.rpow_nonneg hL.le _)
  rw [Real.rpow_neg (by norm_num), ← Real.inv_rpow (by norm_num), ← Real.mul_rpow (by norm_num) hm.le]
  exact Real.rpow_le_rpow (by positivity) (by linarith) hε.le

/-- Rem 2.6.11's W_q rate fails under Def 1.2.5's a.s. Õ [TP4b:433, 1241-1246] (tp4b 9a#30): in the copy program
    (Setup 2.6.3, and 2.6.4 with smooth kernels) the initial scalar 1{0 < U ≤ 1/log(n+3)} and its Avg are a.s.
    Õ(n^-1/2), yet the Avg's law is at W_q distance log(n+3)^(-1/q) from δ at its ket value, slower than every power. -/
theorem nexort_wasserstein_witness :
    Limits.PseudoLipschitz copyTest 1 0 ∧ SmoothPrefix (copyProgram 1 0 (0 : Fin 1)).encoded 1 ∧
    Univ.PolySmooth copyTest ∧
    (∀ n, MeasurePreserving (fun ω : CopySpace => ω.2 n) copyLaw (primitiveLaw 1 0 n)) ∧
    ASRootRate copyLaw (fun n ω => ‖copyParam logCutoff n ω‖) ∧
    ASRootRate copyLaw (fun n ω => copyAvg logCutoff n ω -
      (copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) copyTest 0) ∧
    ∀ q : ℝ, 1 ≤ q →
      (∀ n, 1 ≤ n → wasserstein q (copyLaw.map fun ω (_ : Fin 1) => copyAvg logCutoff n ω)
          (Measure.dirac fun _ => (copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) copyTest 0) =
        ENNReal.ofReal (Real.log ((n : ℝ) + 3) ^ (-(1 / q)))) ∧
      ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ) ^ ε * Real.log ((n : ℝ) + 3) ^ (-(1 / q))) atTop atTop := by
  rw [(copy_values 1 0 (0 : Fin 1) 0).2]
  refine ⟨Outer.pl_coord (Fin.natAdd 1 (0 : Fin 1)), (smoothPrefix_iff _ _).2 fun _ _ => Univ.polySmooth_coord _,
    Univ.polySmooth_coord _, fun n => (measurePreserving_eval_infinitePi (fun k => primitiveLaw 1 0 k) n).comp
    measurePreserving_snd, copyParam_rate logCutoff_tendsto, ?_, fun q hq => ⟨fun n hn => ?_, fun ε hε => log_root_slow hε⟩⟩
  · refine Eventually.of_forall fun ω ε _ => tendsto_const_nhds.congr' ?_
    filter_upwards [copyParam_eventually_zero logCutoff_tendsto ω, eventually_ge_atTop 1] with n hθ hn
    rw [copyAvg_eq _ n hn, hθ]
    simp
  have hq₀ : 0 < q := zero_lt_one.trans_le hq
  have hY : (fun ω (_ : Fin 1) => copyAvg logCutoff n ω) = copyParam logCutoff n := by
    funext ω i
    rw [copyAvg_eq _ n hn]
    rfl
  have hmeas : Measurable (copyParam logCutoff n) := measurable_pi_iff.2 fun _ =>
    Measurable.ite (p := (· ∈ copyEvent logCutoff n)) (measurable_copyEvent _ n) measurable_const measurable_const
  have hpt (ω : CopySpace) : rowDistance (copyParam logCutoff n ω) (fun _ => (0 : Fin 1 → ℝ) 0) ^ q =
      (copyEvent logCutoff n).indicator 1 ω := by
    by_cases h : ω ∈ copyEvent logCutoff n <;>
      simp [copyParam, h, rowDistance, edist_dist, EuclideanSpace.dist_eq, ENNReal.zero_rpow_of_pos hq₀]
  have hL : 0 < Real.log ((n : ℝ) + 3) := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])
  rw [hY, wasserstein_map_dirac hmeas.aemeasurable, lintegral_congr fun ω => hpt ω,
    lintegral_indicator_one (measurable_copyEvent _ n), copyEvent_mass,
    ENNReal.ofReal_rpow_of_nonneg (logCutoff n).2.1 (by positivity)]
  congr 1
  change (1 / Real.log ((n : ℝ) + 3)) ^ (1 / q) = _
  rw [one_div (Real.log _), Real.inv_rpow hL.le, Real.rpow_neg hL.le]

end TensorEngine.Programs.OuterNG
