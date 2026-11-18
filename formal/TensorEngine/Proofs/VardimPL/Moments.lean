/- P71 Proposition 9 (p7c Theorem 1 with moment feedback) on the shipped evaluator, for programs with no initial
   arrays (the first input reads no vectors): if every input `σ_k φ_k` and moment map `ψ_b` is jointly
   pseudo-Lipschitz in (moments, history row), every executed vector has width-uniform empirical class-averaged
   moments of every natural order, and every scalar moment uniform absolute moments, over every balanced profile;
   no rank hypothesis. Strong induction over instructions, all orders at once: a scalar's moments follow from the
   earlier ones by Jensen (P71 (4.23)); the `K`-clipped program is jointly Lipschitz (moments `O(K^{p k})` per root),
   its gap is bounded by earlier moments, and the layer cake closes. The moment-free theorem is the corollary for the
   program without its moment maps. -/
import TensorEngine.Proofs.VardimPL.LipMoments
import TensorEngine.Proofs.VardimPL.ClipError
import TensorEngine.Proofs.VardimPL.LayerCake
import TensorEngine.Proofs.VardimPL.Witness

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

/-- The step's moment bound: the layer cake at `a = p k + 1`, `β = (k + 1) p + a (q + 1)`. -/
def plMoment (R J B L : ℝ) (p : ℕ) (Mo Ms : ℕ → ℕ → ℝ) (k q : ℕ) : ℝ :=
  1 + 2 ^ (4 * q) * (lipMoment R J B (2 * q) k * ((1 + Real.sqrt R * L) * 3 ^ p) ^ k) ^ (4 * q) +
    4 * q / 3 * clipErr R J L p Mo Ms k ((k + 1) * p + (p * k + 1) * (q + 1))

/-- P71 (4.23): the bound on a scalar's `q`-th absolute moment. -/
def scalarMoment (B L : ℝ) (p : ℕ) (Mo Ms : ℕ → ℕ → ℝ) (b q : ℕ) : ℝ :=
  (B + L) ^ q * budgetBound Mo Ms b ((p + 1) * q)

/-- For `K ≥ 1`, `1 + L (1 + 2K)^p ≤ (1 + L) 3^p K^p`. -/
private theorem one_add_clipLip_le {L : ℝ} (hL : 0 ≤ L) (p : ℕ) {K : ℝ} (hK : 1 ≤ K) :
    1 + L * (1 + 2 * K) ^ p ≤ (1 + L) * 3 ^ p * K ^ p := by
  have h3 : (1 + 2 * K) ^ p ≤ 3 ^ p * K ^ p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by linarith) (by linarith) p
  have h1 : 1 ≤ 3 ^ p * K ^ p :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by norm_num)) (one_le_pow₀ hK)
  nlinarith [mul_le_mul_of_nonneg_left h3 hL]

/-- A nonnegative measurable function with `∫⁻ ≤ c`, `c ≥ 0`, is integrable with integral at most `c`. -/
theorem integrable_integral_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ}
    {c : ℝ} (hf : Measurable f) (hf0 : ∀ ω, 0 ≤ f ω) (hc : 0 ≤ c)
    (h : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal c) :
    Integrable f μ ∧ ∫ ω, f ω ∂μ ≤ c := by
  have hnn : 0 ≤ᵐ[μ] f := ae_of_all _ hf0
  refine ⟨⟨hf.aestronglyMeasurable,
    (hasFiniteIntegral_iff_ofReal hnn).2 (h.trans_lt ENNReal.ofReal_lt_top)⟩, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae hnn hf.aestronglyMeasurable]
  exact ENNReal.toReal_le_of_le_ofReal hc h

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L B R : ℝ} {p : ℕ}

/-- P71 (4.23), pathwise: `|μ_b|^q ≤ (B + L)^q · defectBudget`, by Jensen and pseudo-Lipschitz growth. -/
private theorem abs_outMoment_pow_le (P : FeedbackPLProgram S T L p) (hbB : |S.ψ b 0 0| ≤ B) (hb : b < T)
    {N : C → ℕ} (hn : 0 < N (S.momentClass b)) (W : WIdx S N → ℝ) (q : ℕ) :
    |outMoment S N W b| ^ q ≤ (B + L) ^ q * defectBudget S N W b (S.momentClass b) ((p + 1) * q) := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans hbB
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · simp only [pow_zero, mul_zero, one_mul, defectBudget, zero_tsub]
    have : 0 ≤ ∑ l : Fin b, if S.outputClass l = S.momentClass b then empMoment S N W l 0 else 0 :=
      sum_nonneg fun l _ => by split_ifs <;> simp [empMoment_nonneg]
    have : (0 : ℝ) ≤ ∑ a : Fin b, (1 : ℝ) := by positivity
    linarith
  set c := S.momentClass b
  set n := N c
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set μ := fun a : Fin b => outMoment S N W a
  set u := fun i : Fin n => history S c (execute S N W b) i
  set w := fun i : Fin n => 1 + (∑ a, |μ a| + ∑ l, |u i l|)
  have hw : ∀ i, 0 ≤ w i := fun i => by positivity
  have hx : ∀ i, |S.ψ b μ (u i)| ≤ (B + L) * w i ^ (p + 1) := by
    intro i
    have h := (P.moment_pl b hb).growth (Fin.append μ (u i))
    simp only [Fin.append_left, Fin.append_right] at h
    have hv : ‖(Fin.append μ (u i) : Fin (b + b) → ℝ)‖ ≤ ∑ a, |μ a| + ∑ l, |u i l| :=
      (Limits.pi_norm_le_sum_abs _).trans_eq (sum_abs_append μ (u i))
    refine h.trans ?_
    rw [abs_of_nonneg hL]
    gcongr
    · exact hbB
    · simp only [w]
      linarith
  have hpow : ∀ i, |S.ψ b μ (u i)| ^ q ≤ (B + L) ^ q * w i ^ ((p + 1) * q) := fun i => by
    rw [pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (hx i) q
  have hjensen : (∑ i, |S.ψ b μ (u i)| / n) ^ q ≤ (∑ i, |S.ψ b μ (u i)| ^ q) / n := by
    obtain ⟨r, rfl⟩ : ∃ r, q = r + 1 := ⟨q - 1, by omega⟩
    have h := pow_sum_div_card_le_sum_pow (s := univ) (f := fun i : Fin n => |S.ψ b μ (u i)|)
      (fun i _ => abs_nonneg _) r
    simp only [card_univ, Fintype.card_fin] at h
    rw [← sum_div, div_pow, pow_succ (n : ℝ), ← div_div, div_le_div_iff_of_pos_right hn']
    exact h
  have he : outMoment S N W b = (∑ i, S.ψ b μ (u i)) / n := outMoment_eq S N W b
  calc |outMoment S N W b| ^ q ≤ (∑ i, |S.ψ b μ (u i)| / n) ^ q := by
        rw [he, abs_div, abs_of_pos hn', ← sum_div]
        exact pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) hn'.le) q
    _ ≤ (∑ i, |S.ψ b μ (u i)| ^ q) / n := hjensen
    _ ≤ (∑ i, (B + L) ^ q * w i ^ ((p + 1) * q)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpow i) hn'.le
    _ = (B + L) ^ q * ((∑ i, w i ^ ((p + 1) * q)) / n) := by rw [← mul_sum, mul_div_assoc]
    _ ≤ _ := mul_le_mul_of_nonneg_left (avg_one_add_pow_le N W hn (by nlinarith)) (by positivity)

/-- P71 (4.23): a scalar's absolute moments of every order from the earlier tables. -/
private theorem lintegral_outMoment_step (P : FeedbackPLProgram S T L p)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) {b : ℕ} (hbT : b < T) {N : C → ℕ} {ν : ℝ}
    (hB : Balanced N R ν) {Mo Ms : ℕ → ℕ → ℝ}
    (hMo : ∀ j < b, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤ ENNReal.ofReal (Mo j r))
    (hMs : ∀ a < b, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (|outMoment S N W a| ^ r) ∂law S N ≤ ENNReal.ofReal (Ms a r)) (q : ℕ) :
    0 ≤ scalarMoment B L p Mo Ms b q ∧
      ∫⁻ W, ENNReal.ofReal (|outMoment S N W b| ^ q) ∂law S N ≤
        ENNReal.ofReal (scalarMoment B L p Mo Ms b q) := by
  have hBL : 0 ≤ B + L := add_nonneg ((abs_nonneg _).trans (hb b hbT).2) P.L_nonneg
  have hbb : 0 ≤ budgetBound Mo Ms b ((p + 1) * q) := by
    unfold budgetBound
    positivity
  refine ⟨mul_nonneg (pow_nonneg hBL q) hbb, ?_⟩
  refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal
    (abs_outMoment_pow_le P (hb b hbT).2 hbT (hB.pos _) W q)).trans ?_
  exact lintegral_ofReal_mul_le (pow_nonneg hBL q)
    (P.lintegral_defectBudget_le N hbT.le hMo hMs (S.momentClass b) ((p + 1) * q))

/-- The vector step: the earlier tables give instruction `k`'s empirical moments of every order. -/
private theorem lintegral_empMoment_step (P : FeedbackPLProgram S T L p)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) {k : ℕ} (hk : k < T) {Mo Ms : ℕ → ℕ → ℝ}
    {N : C → ℕ} {ν : ℝ} (hB : Balanced N R ν)
    (hMo : ∀ j < k, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤ ENNReal.ofReal (Mo j r))
    (hMs : ∀ b < k, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (|outMoment S N W b| ^ r) ∂law S N ≤ ENNReal.ofReal (Ms b r)) (q : ℕ) :
    0 ≤ plMoment R (S.M + 1) B L p Mo Ms k q ∧
      ∫⁻ W, ENNReal.ofReal (empMoment S N W k q) ∂law S N ≤
        ENNReal.ofReal (plMoment R (S.M + 1) B L p Mo Ms k q) := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb k hk).1
  have hJ : (S.M : ℝ) ≤ S.M + 1 := by linarith
  have hJ1 : (1 : ℝ) ≤ S.M + 1 := by linarith [Nat.cast_nonneg (α := ℝ) S.M]
  have hKs := Kstar_nonneg R (S.M + 1)
  have hL' : 0 ≤ Real.sqrt R * L := mul_nonneg (Real.sqrt_nonneg _) hL
  set a := p * k + 1
  set β := (k + 1) * p + a * (q + 1)
  set C₁ := (lipMoment R (S.M + 1) B (2 * q) k * ((1 + Real.sqrt R * L) * 3 ^ p) ^ k) ^ (4 * q)
  set C₂ := clipErr R (S.M + 1) L p Mo Ms k β
  have hlm : 0 ≤ lipMoment R (S.M + 1) B (2 * q) k := by
    unfold lipMoment
    positivity
  have hC₁ : 0 ≤ C₁ := by positivity
  have hC₂ : 0 ≤ C₂ := by
    unfold C₂ clipErr budgetBound
    positivity
  have hM0 : 0 ≤ plMoment R (S.M + 1) B L p Mo Ms k q := by
    unfold plMoment
    positivity
  refine ⟨hM0, ?_⟩
  set n := N (S.outputClass k)
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hB.pos (S.outputClass k)
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · have h1 : ∀ W, empMoment S N W k 0 = 1 := fun W => by simp [empMoment, n, hn0.ne']
    simp_rw [h1]
    rw [lintegral_const, measure_univ, mul_one]
    exact ENNReal.ofReal_le_ofReal (by simp [plMoment])
  have : Nonempty (Fin n) := ⟨⟨0, by exact_mod_cast hn0⟩⟩
  have hbK : ∀ K : ℝ, 0 ≤ K → ∀ j < T, |(S.clipped K).σ j * (S.clipped K).φ j 0 0| ≤ B ∧
      |(S.clipped K).ψ j 0 0| ≤ B := fun K hK j hj => by
    rw [(clipped_bias hK j).1, (clipped_bias hK j).2]
    exact hb j hj
  have key := adaptive_clipping_closes_moments (μ := law S N) (ι := Fin n) (a := a) (P := p * k) hq (by omega)
    (by omega) hC₁ hC₂ (y := fun i W => outVec S N W k i)
    (z := fun K i W => outVec (S.clipped (max K 0)) N W k i)
    (fun i => (continuous_outVec_of N (fun _ hj => P.continuous_input hj) (fun _ hb => P.continuous_moment hb)
      hk i).measurable)
    (fun K i => (continuous_outVec_of N (fun _ hj => (P.clipped (le_max_right K 0)).continuous_input hj)
      (fun _ hb => (P.clipped (le_max_right K 0)).continuous_moment hb) hk i).measurable) ?_ ?_
  · simp only [Fintype.card_fin] at key
    exact key
  · intro K hK1
    have hK : max K 0 = K := max_eq_left (by linarith)
    have h := lintegral_empMoment_le (S.clipped (max K 0)) (P.clipped (le_max_right K 0))
      (hbK _ (le_max_right K 0)) hB hJ hJ1 hk (a := 2 * q) (by omega)
    simp only [Fintype.card_fin]
    rw [show 4 * q = 2 * (2 * q) by ring]
    refine h.trans (ENNReal.ofReal_le_ofReal ?_)
    rw [hK]
    have hgrow : 1 + max (L * (1 + 2 * K) ^ p) (Real.sqrt R * (L * (1 + 2 * K) ^ p)) ≤
        (1 + Real.sqrt R * L) * 3 ^ p * K ^ p := by
      rw [max_eq_right (le_mul_of_one_le_left (mul_nonneg hL (pow_nonneg (by linarith) p))
        (Real.one_le_sqrt.2 hB.R_one_le)), ← mul_assoc]
      exact one_add_clipLip_le hL' p hK1
    calc (lipMoment R (S.M + 1) B (2 * q) k * (1 + max (L * (1 + 2 * K) ^ p)
          (Real.sqrt R * (L * (1 + 2 * K) ^ p))) ^ k) ^ (2 * (2 * q))
        ≤ (lipMoment R (S.M + 1) B (2 * q) k * ((1 + Real.sqrt R * L) * 3 ^ p * K ^ p) ^ k) ^ (2 * (2 * q)) :=
          pow_le_pow_left₀ (by positivity)
            (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hgrow k) hlm) _
      _ = C₁ * K ^ (2 * (2 * q) * (p * k)) := by
          simp only [C₁]
          rw [mul_pow (_ * _) (K ^ p), ← pow_mul, show 4 * q = 2 * (2 * q) by ring]
          ring
  · intro K hK1
    have hK : max K 0 = K := max_eq_left (by linarith)
    have hg : ∀ W, (∑ i, (outVec S N W k i - outVec (S.clipped (max K 0)) N W k i) ^ 2) /
        (Fintype.card (Fin n) : ℝ) = clipGap S N (max K 0) W k ^ 2 := fun W => by
      rw [clipGap, div_pow, Real.sq_sqrt hn0.le, EuclideanSpace.real_norm_sq_eq, Fintype.card_fin]
      rfl
    refine (lintegral_congr fun W => congrArg ENNReal.ofReal (hg W)).trans_le
      ((prefix_clipping_error_from_predecessor_moments N P hB hJ hJ1 hk hMo hMs β (hK.symm ▸ hK1)).trans_eq ?_)
    have hK0 : K ≠ 0 := by linarith
    rw [hK, show 2 * β = 2 * ((k + 1) * p) + 2 * a * (q + 1) by ring, pow_add,
      mul_comm (clipErr _ _ _ _ _ _ _ _), mul_div_mul_left _ _ (pow_ne_zero _ hK0)]

/-- Strong induction over instructions: each one has width-uniform tables of every order, for its vector and its
    scalar, depending on the program only through its matrix count, constants and bias bound. -/
private theorem exists_moment_tables (J : ℕ) :
    ∀ k < T, ∃ Mv Ms : ℕ → ℝ, ∀ S' : Spec C, S'.M = J → FeedbackPLProgram S' T L p →
      (∀ k < T, |S'.σ k * S'.φ k 0 0| ≤ B ∧ |S'.ψ k 0 0| ≤ B) → ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ q : ℕ,
      (0 ≤ Mv q ∧ ∫⁻ W, ENNReal.ofReal (empMoment S' N W k q) ∂law S' N ≤ ENNReal.ofReal (Mv q)) ∧
        (0 ≤ Ms q ∧ ∫⁻ W, ENNReal.ofReal (|outMoment S' N W k| ^ q) ∂law S' N ≤ ENNReal.ofReal (Ms q)) := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    choose! Mo Ms hM using fun j (hj : j < k) => ih j hj (by omega)
    refine ⟨plMoment R (J + 1) B L p Mo Ms k, scalarMoment B L p Mo Ms k, fun S' hJ P hb N ν hB q => ?_⟩
    subst hJ
    exact ⟨lintegral_empMoment_step P hb hk hB (fun j hj r => (hM j hj S' rfl P hb N ν hB r).1.2)
        (fun j hj r => (hM j hj S' rfl P hb N ν hB r).2.2) q,
      lintegral_outMoment_step P hb hk hB (fun j hj r => (hM j hj S' rfl P hb N ν hB r).1.2)
        (fun j hj r => (hM j hj S' rfl P hb N ν hB r).2.2) q⟩

/-- P71 Proposition 9 uniformly over a family: tables bounding every instruction's empirical moments and every
    scalar's absolute moments, over every balanced profile, for every program with matrix count J, joint
    pseudo-Lipschitz constants (L, p) and biases at most B. -/
theorem uniform_moments_family (J : ℕ) :
    ∃ Mv Ms : ℕ → ℕ → ℝ, ∀ S' : Spec C, S'.M = J → FeedbackPLProgram S' T L p →
      (∀ k < T, |S'.σ k * S'.φ k 0 0| ≤ B ∧ |S'.ψ k 0 0| ≤ B) → ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν →
      ∀ k < T, ∀ q : ℕ,
        (Integrable (fun W => empMoment S' N W k q) (law S' N) ∧ ∫ W, empMoment S' N W k q ∂law S' N ≤ Mv k q) ∧
        Integrable (fun W => |outMoment S' N W k| ^ q) (law S' N) ∧
          ∫ W, |outMoment S' N W k| ^ q ∂law S' N ≤ Ms k q := by
  choose! Mv Ms hM using exists_moment_tables (T := T) (L := L) (B := B) (R := R) (p := p) (C := C) J
  refine ⟨Mv, Ms, fun S' hJ P hb N ν hB k hk q => ?_⟩
  obtain ⟨⟨h0, h⟩, h0', h'⟩ := hM k hk S' hJ P hb N ν hB q
  exact ⟨integrable_integral_le (measurable_empMoment_of N (fun _ hj => P.continuous_input hj)
      (fun _ hb => P.continuous_moment hb) hk q) (fun W => empMoment_nonneg N W k q) h0 h,
    integrable_integral_le ((continuous_outMoment_of N (fun _ hj => P.continuous_input hj)
      (fun _ hb => P.continuous_moment hb) hk).abs.pow q).measurable (fun W => by positivity) h0' h'⟩

omit [DecidableEq C] in
/-- The biases `|σ_k φ_k(0, 0)|`, `|ψ_k(0, 0)|`, `k < T`, are at most their sum. -/
private theorem bias_le (S : Spec C) (T : ℕ) : ∀ k < T,
    |S.σ k * S.φ k 0 0| ≤ ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) ∧
      |S.ψ k 0 0| ≤ ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) := fun k hk => by
  have h := single_le_sum (f := fun j => |S.σ j * S.φ j 0 0| + |S.ψ j 0 0|)
    (fun j _ => add_nonneg (abs_nonneg _) (abs_nonneg _)) (mem_range.2 hk)
  exact ⟨le_trans (le_add_of_nonneg_right (abs_nonneg _)) h, le_trans (le_add_of_nonneg_left (abs_nonneg _)) h⟩

/-- P71 Proposition 9 (1.1): for a program whose inputs and moment maps are jointly pseudo-Lipschitz in (moments,
    history row), every instruction's empirical class-averaged moments of every natural order are integrable and
    bounded uniformly over all balanced profiles; no rank hypothesis. -/
theorem uniform_moments_feedback {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : FeedbackPLProgram S T L p) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℕ,
      Integrable (fun W => empMoment S N W k q) (law S N) ∧ ∫ W, empMoment S N W k q ∂law S N ≤ M k q := by
  obtain ⟨Mv, _, hM⟩ := uniform_moments_family (C := C) (T := T) (L := L) (B := _) (R := R) (p := p) S.M
  exact ⟨Mv, fun N ν hB k hk q => (hM S rfl P (bias_le S T) N ν hB k hk q).1⟩

/-- P71 Proposition 9 (1.2): the scalar moments' absolute moments of every natural order are integrable and bounded
    uniformly over all balanced profiles. -/
theorem uniform_scalar_moments_feedback {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : FeedbackPLProgram S T L p) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ b < T, ∀ q : ℕ,
      Integrable (fun W => |outMoment S N W b| ^ q) (law S N) ∧
        ∫ W, |outMoment S N W b| ^ q ∂law S N ≤ M b q := by
  obtain ⟨_, Ms, hM⟩ := uniform_moments_family (C := C) (T := T) (L := L) (B := _) (R := R) (p := p) S.M
  exact ⟨Ms, fun N ν hB b hb q => (hM S rfl P (bias_le S T) N ν hB b hb q).2⟩

/-- Relabelling the seed within each class relabels every executed vector within its class. -/
theorem outVec_permute {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ} (π : CoordinatePerm N)
    (W : WIdx S N → ℝ) (k : ℕ) (i : Fin (N (S.outputClass k))) :
    outVec S N (permuteWeights S π W) k i = outVec S N W k (π (S.outputClass k) i) := by
  rw [outVec_apply S _ (Nat.lt_succ_self k), outVec_apply S _ (Nat.lt_succ_self k), execute_permute]
  simp [permuteHistory, coordinateMap]

/-- `|x|^q ≤ 1 + |x|^⌈q⌉` for real `q ≥ 0`. -/
private theorem abs_rpow_le_one_add_pow (x : ℝ) {q : ℝ} (hq : 0 ≤ q) : |x| ^ q ≤ 1 + |x| ^ ⌈q⌉₊ := by
  rcases le_total |x| 1 with h | h
  · linarith [Real.rpow_le_one (abs_nonneg x) h hq, pow_nonneg (abs_nonneg x) ⌈q⌉₊]
  · rw [← Real.rpow_natCast]
    linarith [Real.rpow_le_rpow_of_exponent_le h (Nat.le_ceil q)]

/-- P71 Proposition 9 per coordinate and for real orders: every executed coordinate has `E|h_i^k|^q` bounded
    uniformly over all balanced profiles, `q ≥ 0` real; a class's coordinates are exchangeable, so each one's
    moment is the expected class average. -/
theorem uniform_coord_moments_feedback {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : FeedbackPLProgram S T L p) :
    ∃ M : ℕ → ℝ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℝ, 0 ≤ q →
      ∀ i : Fin (N (S.outputClass k)), Integrable (fun W => |outVec S N W k i| ^ q) (law S N) ∧
        ∫ W, |outVec S N W k i| ^ q ∂law S N ≤ M k q := by
  obtain ⟨M, hM⟩ := uniform_moments_feedback S P
  refine ⟨fun k q => 1 + M k ⌈q⌉₊, fun N ν hB k hk q hq i => ?_⟩
  obtain ⟨hI, hle⟩ := hM N ν hB k hk ⌈q⌉₊
  have hc : ∀ j, Continuous fun W => outVec S N W k j := fun j =>
    continuous_outVec_of N (fun _ hj => P.continuous_input hj) (fun _ hb => P.continuous_moment hb) hk j
  have hn : (0 : ℝ) < N (S.outputClass k) := by exact_mod_cast hB.pos _
  have hint : ∀ j, Integrable (fun W => |outVec S N W k j| ^ ⌈q⌉₊) (law S N) := fun j =>
    (hI.const_mul (N (S.outputClass k))).mono' ((hc j).abs.pow _).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), empMoment, mul_div_cancel₀ _ hn.ne']
      exact single_le_sum (f := fun j => |outVec S N W k j| ^ ⌈q⌉₊) (fun _ _ => by positivity) (mem_univ j))
  have heq : ∀ j, ∫ W, |outVec S N W k j| ^ ⌈q⌉₊ ∂law S N = ∫ W, |outVec S N W k i| ^ ⌈q⌉₊ ∂law S N := fun j => by
    have hmp := permuteWeights_measurePreserving S (Function.update (fun _ => 1) (S.outputClass k) (Equiv.swap i j))
    conv_rhs => rw [← hmp.map_eq]
    rw [integral_map (f := fun W => |outVec S N W k i| ^ ⌈q⌉₊) hmp.measurable.aemeasurable
      ((hc i).abs.pow _).aestronglyMeasurable]
    simp [outVec_permute]
  have hi : ∫ W, |outVec S N W k i| ^ ⌈q⌉₊ ∂law S N ≤ M k ⌈q⌉₊ := by
    refine le_of_eq_of_le ?_ hle
    simp only [empMoment]
    rw [integral_div, integral_finsetSum _ fun j _ => hint j]
    simp only [heq, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hpt := fun W => abs_rpow_le_one_add_pow (outVec S N W k i) hq
  have hdom : Integrable (fun W => 1 + |outVec S N W k i| ^ ⌈q⌉₊) (law S N) := (integrable_const 1).add (hint i)
  have hqi : Integrable (fun W => |outVec S N W k i| ^ q) (law S N) :=
    hdom.mono' ((hc i).abs.rpow_const fun _ => Or.inr hq).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact hpt W)
  refine ⟨hqi, (integral_mono hqi hdom hpt).trans ?_⟩
  rw [integral_add (integrable_const 1) (hint i)]
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
  linarith

/-- p7c Theorem 1 for vector-only, moment-free programs with no initial arrays (the first input is the constant
    f₀·1): the feedback theorem without the unread moment maps. -/
theorem uniform_moments_pl {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : PLProgram S T L p) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℕ,
      Integrable (fun W => empMoment S N W k q) (law S N) ∧ ∫ W, empMoment S N W k q ∂law S N ≤ M k q := by
  obtain ⟨M, hM⟩ := uniform_moments_feedback (R := R) S.dropMoments P.dropMoments
  refine ⟨M, fun N ν hB k hk q => ?_⟩
  have e : (fun W => empMoment S.dropMoments N W k q) = fun W => empMoment S N W k q :=
    funext fun W => empMoment_dropMoments S P.momentFree N W hk q
  obtain ⟨h1, h2⟩ := hM N ν hB k hk q
  rw [e] at h1 h2
  exact ⟨h1, h2⟩

/-- Theorem 1 for the SwiGLU-type witness (pseudo-Lipschitz of degree 1). -/
theorem swiglu_uniform_moments (R : ℝ) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : Bool → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < 5, ∀ q : ℕ,
      Integrable (fun W => empMoment swigluSpec N W k q) (law swigluSpec N) ∧
        ∫ W, empMoment swigluSpec N W k q ∂law swigluSpec N ≤ M k q :=
  uniform_moments_pl swigluSpec swigluSpec_pl

/-- Theorem 1 for the transpose-reusing `Aᵀ ReLU(A·1)` witness. -/
theorem reluGram_uniform_moments (R : ℝ) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < 2, ∀ q : ℕ,
      Integrable (fun W => empMoment reluGramSpec N W k q) (law reluGramSpec N) ∧
        ∫ W, empMoment reluGramSpec N W k q ∂law reluGramSpec N ≤ M k q :=
  uniform_moments_pl reluGramSpec reluGramSpec_pl

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.uniform_moments_family
#print axioms TensorEngine.VardimReal.uniform_moments_feedback
#print axioms TensorEngine.VardimReal.uniform_scalar_moments_feedback
#print axioms TensorEngine.VardimReal.uniform_coord_moments_feedback
#print axioms TensorEngine.VardimReal.uniform_moments_pl
#print axioms TensorEngine.VardimReal.swiglu_uniform_moments
#print axioms TensorEngine.VardimReal.reluGram_uniform_moments
