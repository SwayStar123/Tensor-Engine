/- P71 (4.17), (4.20): the `K`-clipping defects of a feedback program's maps, their fourth powers against the moment
   budget of the instructions they read, and that budget's expectation from predecessor moment tables. -/
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.VardimPL.Clip
import TensorEngine.Proofs.VardimReal.ComplementPart
import TensorEngine.Proofs.VardimReal.UniformMoments

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open TensorEngine.Limits (clip)

/-! ### Fourth powers of the defects (P71 (4.17)) -/

/-- `(Σ f)^(q+1) ≤ |s|^q Σ f^(q+1)` for nonnegative `f`. -/
theorem sum_pow_le {ι : Type*} (s : Finset ι) {f : ι → ℝ} (hf : ∀ i ∈ s, 0 ≤ f i) (q : ℕ) :
    (∑ i ∈ s, f i) ^ (q + 1) ≤ (s.card : ℝ) ^ q * ∑ i ∈ s, f i ^ (q + 1) := by
  rcases s.eq_empty_or_nonempty with rfl | hs
  · simp
  · have h := pow_sum_div_card_le_sum_pow hf q
    rwa [div_le_iff₀' (pow_pos (Nat.cast_pos.2 hs.card_pos) q)] at h

theorem one_add_sum_pow_le {j : ℕ} {x : Fin j → ℝ} (hx : ∀ l, 0 ≤ x l) (q : ℕ) :
    (1 + ∑ l, x l) ^ (q + 1) ≤ ((j : ℝ) + 1) ^ q * (1 + ∑ l, x l ^ (q + 1)) := by
  have h := sum_pow_le univ (f := (Fin.cons 1 x : Fin (j + 1) → ℝ))
    (fun i _ => Fin.cases zero_le_one (fun l => hx l) i) q
  simpa [Fin.sum_univ_succ] using h

/-- The exponent `4 d_j(β) = 4 (p + 1 + β)` of p7c (5.9). -/
abbrev clipExp (p β : ℕ) : ℕ := 4 * (p + 1 + β)

/-- P71 (4.17), pathwise: a normalised joint clipping defect, row by row, to the fourth power, against the row
    average of `(1 + Σ|μ| + Σ|u_i|)^m`. -/
private theorem defect_pow_four_le {a n : ℕ} {F : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
      F (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) L p) (hL : 0 ≤ L)
    {R ν : ℝ} (hν : 1 ≤ ν) (hn : 0 < n) (hnR : (n : ℝ) ≤ R * ν) {K : ℝ} (hK : 1 ≤ K) (β : ℕ)
    (μ : Fin a → ℝ) (u : Fin n → Fin a → ℝ) :
    (‖(WithLp.toLp 2 fun i => F μ (u i) - F (fun b => clip K (μ b)) (fun l => clip K (u i l)) : Vec n)‖ /
        Real.sqrt ν) ^ 4 ≤
      R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) *
        ((∑ i, (1 + (∑ b, |μ b| + ∑ l, |u i l|)) ^ clipExp p β) / n) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hRν : 0 ≤ R * ν := hn'.le.trans hnR
  set d : Vec n := WithLp.toLp 2 fun i => F μ (u i) - F (fun b => clip K (μ b)) (fun l => clip K (u i l))
  set c := (L * 3 ^ p) ^ 4 / K ^ (4 * β)
  set Z := c * ((∑ i, (1 + (∑ b, |μ b| + ∑ l, |u i l|)) ^ clipExp p β) / n)
  have hZ : 0 ≤ Z := by positivity
  have hsum : ∑ i, d i ^ 4 ≤ n * Z := by
    have hr : ∀ i, d i ^ 4 ≤ c * (1 + (∑ b, |μ b| + ∑ l, |u i l|)) ^ clipExp p β := fun i => by
      have h4 := pow_le_pow_left₀ (abs_nonneg _) (jointClip_defect_le hF hL hK β μ (u i)) 4
      rw [pow_abs, div_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm β 4, mul_comm (p + 1 + β) 4] at h4
      refine (le_abs_self _).trans (h4.trans_eq ?_)
      ring
    refine (sum_le_sum fun i _ => hr i).trans_eq ?_
    simp only [Z, ← mul_sum]
    field_simp
  have hsq : ‖d‖ ^ 2 = ∑ i, d i ^ 2 := EuclideanSpace.real_norm_sq_eq _
  have hJ := sum_pow_le univ (f := fun i => d i ^ 2) (fun i _ => sq_nonneg _) 1
  simp only [card_univ, Fintype.card_fin, pow_one, ← pow_mul] at hJ
  have h4 : (‖d‖ / Real.sqrt ν) ^ 4 = (‖d‖ ^ 2) ^ 2 / ν ^ 2 := by
    rw [div_pow, ← pow_mul, show (Real.sqrt ν) ^ 4 = ν ^ 2 by
      rw [show 4 = 2 * 2 by rfl, pow_mul, Real.sq_sqrt (by linarith)]]
  rw [h4, hsq, div_le_iff₀ (by positivity)]
  calc
    (∑ i, d i ^ 2) ^ 2 ≤ n * ∑ i, d i ^ 4 := hJ
    _ ≤ n * (n * Z) := mul_le_mul_of_nonneg_left hsum hn'.le
    _ ≤ (R * ν) * ((R * ν) * Z) := by gcongr
    _ = _ := by simp only [Z, c]; ring

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (N : C → ℕ)

variable (S) in
/-- P71's defect of input `j` on the original inputs: `σφ_j(μ, h_i) - σφ_j(clip μ, clip h_i)`. -/
def clipDefect (K : ℝ) (W : WIdx S N → ℝ) (j : ℕ) : Vec (N (S.inputClass j)) :=
  WithLp.toLp 2 fun i =>
    S.σ j * S.φ j (fun b => outMoment S N W b) (history S (S.inputClass j) (execute S N W j) i) -
      (S.clipped K).σ j * (S.clipped K).φ j (fun b => outMoment S N W b)
        (history S (S.inputClass j) (execute S N W j) i)

variable (S) in
/-- The defect of moment `b` on the original inputs: `ψ_b(μ, h_i) - ψ_b(clip μ, clip h_i)`. -/
def momentDefect (K : ℝ) (W : WIdx S N → ℝ) (b : ℕ) : Vec (N (S.momentClass b)) :=
  WithLp.toLp 2 fun i =>
    S.ψ b (fun a => outMoment S N W a) (history S (S.momentClass b) (execute S N W b) i) -
      (S.clipped K).ψ b (fun a => outMoment S N W a) (history S (S.momentClass b) (execute S N W b) i)

variable (S) in
/-- The moments a map of instruction `j`'s (moments, class-`c` row) reads: `(2j+1)^{m-1} (1 + Σ_{b<j} |μ_b|^m +
    Σ_{l<j, class l = c} (1/n) Σ_i |h_i^l|^m)`. -/
def defectBudget (W : WIdx S N → ℝ) (j : ℕ) (c : C) (m : ℕ) : ℝ :=
  (((j + j : ℕ) : ℝ) + 1) ^ (m - 1) * (1 + ∑ b : Fin j, |outMoment S N W b| ^ m +
    ∑ l : Fin j, if S.outputClass l = c then empMoment S N W l m else 0)

/-- A history column's `m`-th power sum is its predecessor's `n · empMoment` in a matching class, else zero. -/
private theorem history_moment (W : WIdx S N → ℝ) {j : ℕ} {c : C} (hn : 0 < N c) (l : Fin j) {m : ℕ}
    (hm : m ≠ 0) :
    ∑ i : Fin (N c), |history S c (execute S N W j) i l| ^ m =
      N c * if S.outputClass l = c then empMoment S N W l m else 0 := by
  by_cases hc : S.outputClass l = c
  · have key : ∀ a b : C, a = b → 0 < N b → ∀ F : ℕ → ℝ,
        ∑ i : Fin (N b), F i = (N b : ℝ) * ((∑ i : Fin (N a), F i) / N b) := by
      rintro a b rfl hb F
      field_simp
    simp only [history, hc, ite_true, empMoment, outVec, nextE, PiLp.toLp_apply]
    rw [execute_at S N W l]
    exact key _ _ hc hn fun n => |next S N W (execute S N W l) n| ^ m
  · simp [history, hc, hm]

/-- The row average of `(1 + Σ_b |μ_b| + Σ_l |h_il|)^m` over class `c` is at most `defectBudget`. -/
theorem avg_one_add_pow_le (W : WIdx S N → ℝ) {j : ℕ} {c : C} (hn : 0 < N c) {m : ℕ} (hm : 1 ≤ m) :
    (∑ i : Fin (N c), (1 + (∑ b : Fin j, |outMoment S N W b| +
      ∑ l, |history S c (execute S N W j) i l|)) ^ m) / N c ≤ defectBudget S N W j c m := by
  have hn' : (N c : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  set μ := fun b : Fin j => outMoment S N W b
  set E := ∑ b, |μ b| ^ m
  have hr : ∀ i : Fin (N c), (1 + (∑ b, |μ b| + ∑ l, |history S c (execute S N W j) i l|)) ^ m ≤
      (((j + j : ℕ) : ℝ) + 1) ^ (m - 1) * (1 + (E + ∑ l, |history S c (execute S N W j) i l| ^ m)) := by
    intro i
    have hs := one_add_sum_pow_le (x := fun v => |(Fin.append μ (history S c (execute S N W j) i) :
      Fin (j + j) → ℝ) v|) (fun v => abs_nonneg _) (m - 1)
    rw [Nat.sub_add_cancel hm, sum_abs_append] at hs
    simpa only [E, Fin.sum_univ_add, Fin.append_left, Fin.append_right] using hs
  have h1 : ∑ i : Fin (N c), (1 + (E + ∑ l, |history S c (execute S N W j) i l| ^ m)) =
      N c * (1 + E) + ∑ i : Fin (N c), ∑ l, |history S c (execute S N W j) i l| ^ m := by
    rw [sum_add_distrib, sum_add_distrib, sum_const, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
      nsmul_eq_mul]
    ring
  have h2 : ∑ i : Fin (N c), ∑ l : Fin j, |history S c (execute S N W j) i l| ^ m =
      N c * ∑ l : Fin j, if S.outputClass l = c then empMoment S N W l m else 0 := by
    rw [sum_comm, mul_sum]
    exact sum_congr rfl fun l _ => history_moment N W hn l (by omega)
  refine (div_le_div_of_nonneg_right (sum_le_sum fun i _ => hr i) (Nat.cast_nonneg _)).trans_eq ?_
  rw [← mul_sum, h1, h2]
  simp only [defectBudget, μ, E]
  field_simp

/-- A defect of a jointly pseudo-Lipschitz map on the rows of class `c` is bounded by `defectBudget`. -/
private theorem rowDefect_pow_four_le {j : ℕ} {F : (Fin j → ℝ) → (Fin j → ℝ) → ℝ}
    (hF : Limits.PseudoLipschitz (fun v : Fin (j + j) → ℝ =>
      F (fun b => v (Fin.castAdd j b)) (fun c => v (Fin.natAdd j c))) L p) (hL : 0 ≤ L) {R ν : ℝ}
    (hB : Balanced N R ν) {K : ℝ} (hK : 1 ≤ K) (β : ℕ) (W : WIdx S N → ℝ) (c : C) :
    (‖(WithLp.toLp 2 fun i : Fin (N c) =>
      F (fun b => outMoment S N W b) (history S c (execute S N W j) i) -
        F (fun b => clip K (outMoment S N W b)) (fun l => clip K (history S c (execute S N W j) i l)) : Vec _)‖ /
          Real.sqrt ν) ^ 4 ≤
      R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) * defectBudget S N W j c (clipExp p β) := by
  have hn := hB.pos c
  refine (defect_pow_four_le hF hL hB.one_le hn (hB.upper c) hK β _ _).trans ?_
  gcongr
  exact avg_one_add_pow_le N W hn (by simp only [clipExp]; omega)

/-- P71 (4.17) for an input's defect. -/
theorem FeedbackPLProgram.clipDefect_pow_four_le (P : FeedbackPLProgram S T L p) {R ν : ℝ}
    (hB : Balanced N R ν) {K : ℝ} (hK : 1 ≤ K) (β : ℕ) {j : ℕ} (hj : j < T) (W : WIdx S N → ℝ) :
    (‖clipDefect S N K W j‖ / Real.sqrt ν) ^ 4 ≤
      R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) * defectBudget S N W j (S.inputClass j) (clipExp p β) :=
  rowDefect_pow_four_le N (F := fun μ u => S.σ j * S.φ j μ u) (P.input_pl j hj) P.L_nonneg hB hK β W _

/-- P71 (4.17) for a moment's defect. -/
theorem FeedbackPLProgram.momentDefect_pow_four_le (P : FeedbackPLProgram S T L p) {R ν : ℝ}
    (hB : Balanced N R ν) {K : ℝ} (hK : 1 ≤ K) (β : ℕ) {j : ℕ} (hj : j < T) (W : WIdx S N → ℝ) :
    (‖momentDefect S N K W j‖ / Real.sqrt ν) ^ 4 ≤
      R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) * defectBudget S N W j (S.momentClass j) (clipExp p β) :=
  rowDefect_pow_four_le N (P.moment_pl j hj) P.L_nonneg hB hK β W _

/-! ### Moments (P71 (4.20)) -/

section Integrals

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

theorem lintegral_ofReal_mul_le {f : Ω → ℝ} {b c : ℝ} (hc : 0 ≤ c)
    (h : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal b) :
    ∫⁻ ω, ENNReal.ofReal (c * f ω) ∂μ ≤ ENNReal.ofReal (c * b) := by
  simp_rw [ENNReal.ofReal_mul hc]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  gcongr

theorem lintegral_ofReal_add_le {f g : Ω → ℝ} {a b : ℝ} (hf : Measurable f) (hf0 : ∀ ω, 0 ≤ f ω)
    (hg0 : ∀ ω, 0 ≤ g ω) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h1 : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal a)
    (h2 : ∫⁻ ω, ENNReal.ofReal (g ω) ∂μ ≤ ENNReal.ofReal b) :
    ∫⁻ ω, ENNReal.ofReal (f ω + g ω) ∂μ ≤ ENNReal.ofReal (a + b) := by
  simp_rw [ENNReal.ofReal_add (hf0 _) (hg0 _)]
  rw [lintegral_add_left hf.ennreal_ofReal, ENNReal.ofReal_add ha hb]
  exact add_le_add h1 h2

theorem lintegral_ofReal_sum_le {ι : Type*} (s : Finset ι) {f : ι → Ω → ℝ} {b : ι → ℝ}
    (hf : ∀ i ∈ s, Measurable (f i)) (hf0 : ∀ i ∈ s, ∀ ω, 0 ≤ f i ω) (hb : ∀ i ∈ s, 0 ≤ b i)
    (h : ∀ i ∈ s, ∫⁻ ω, ENNReal.ofReal (f i ω) ∂μ ≤ ENNReal.ofReal (b i)) :
    ∫⁻ ω, ENNReal.ofReal (∑ i ∈ s, f i ω) ∂μ ≤ ENNReal.ofReal (∑ i ∈ s, b i) := by
  have e : ∀ ω, ENNReal.ofReal (∑ i ∈ s, f i ω) = ∑ i ∈ s, ENNReal.ofReal (f i ω) :=
    fun ω => ENNReal.ofReal_sum_of_nonneg fun i hi => hf0 i hi ω
  simp_rw [e]
  rw [lintegral_finsetSum s fun i hi => (hf i hi).ennreal_ofReal, ENNReal.ofReal_sum_of_nonneg hb]
  exact sum_le_sum h

end Integrals

omit [DecidableEq C] in
/-- p7c (2.4) as a moment: `E (1 + V)^{4(k+2)} ≤ (1 + K_* + 2√(4(k+2)))^{4(k+2)}`. -/
theorem lintegral_opNormMax_pow_le {R ν J : ℝ} (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J)
    (hJ1 : 1 ≤ J) (k : ℕ) :
    ∫⁻ W, ENNReal.ofReal ((1 + opNormMax S N W) ^ (4 * (k + 2))) ∂law S N ≤
      ENNReal.ofReal ((1 + Kstar R J + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2))) := by
  have h := eLpNorm_add_opNormMax_le S N hB hJ hJ1 (a := 2 * (k + 2)) (by omega) zero_le_one
  have h2 := lintegral_enorm_pow_le (measurable_const.add (measurable_opNormMax S N))
    (by omega : 2 * (2 * (k + 2)) ≠ 0) h
  have := Kstar_nonneg R J
  rw [← ENNReal.ofReal_pow (by positivity)] at h2
  rw [show 4 * (k + 2) = 2 * (2 * (k + 2)) by ring]
  refine (lintegral_congr fun W => ?_).trans_le h2
  rw [Pi.add_apply, Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_pow (abs_nonneg _),
    abs_of_nonneg (by linarith [opNormMax_nonneg S N W])]

/-- The expectation bound of `defectBudget j c m` from the tables `Mo` (vectors' empirical moments) and `Ms`
    (scalars' moments) of the instructions before `j`. -/
def budgetBound (Mo Ms : ℕ → ℕ → ℝ) (j m : ℕ) : ℝ :=
  (((j + j : ℕ) : ℝ) + 1) ^ (m - 1) * (1 + ∑ b : Fin j, |Ms b m| + ∑ l : Fin j, |Mo l m|)

omit [DecidableEq C] in
theorem defectBudget_nonneg [DecidableEq C] (W : WIdx S N → ℝ) (j : ℕ) (c : C) (m : ℕ) :
    0 ≤ defectBudget S N W j c m := by
  unfold defectBudget
  refine mul_nonneg (by positivity) (add_nonneg (add_nonneg zero_le_one (sum_nonneg fun b _ => by positivity))
    (sum_nonneg fun l _ => ?_))
  split_ifs
  · exact empMoment_nonneg N W l m
  · exact le_rfl

/-- `defectBudget` is measurable for a feedback program. -/
theorem FeedbackPLProgram.measurable_defectBudget (P : FeedbackPLProgram S T L p) {j : ℕ} (hj : j ≤ T) (c : C)
    (m : ℕ) : Measurable fun W => defectBudget S N W j c m := by
  have hφ := fun j (hj : j < T) => P.continuous_input hj
  have hψ := fun b (hb : b < T) => P.continuous_moment hb
  refine measurable_const.mul ((measurable_const.add (Finset.measurable_sum _ fun b _ =>
    ((continuous_outMoment_of N hφ hψ (by omega)).abs.pow m).measurable)).add
      (Finset.measurable_sum _ fun l _ => ?_))
  split_ifs
  · exact measurable_empMoment_of N hφ hψ (by omega) m
  · exact measurable_const

/-- `E defectBudget ≤ budgetBound` from the tables of the instructions before `j`. -/
theorem FeedbackPLProgram.lintegral_defectBudget_le (P : FeedbackPLProgram S T L p) {j : ℕ} (hj : j ≤ T)
    {Mo Ms : ℕ → ℕ → ℝ}
    (hMo : ∀ l < j, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (empMoment S N W l r) ∂law S N ≤ ENNReal.ofReal (Mo l r))
    (hMs : ∀ b < j, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (|outMoment S N W b| ^ r) ∂law S N ≤ ENNReal.ofReal (Ms b r)) (c : C) (m : ℕ) :
    ∫⁻ W, ENNReal.ofReal (defectBudget S N W j c m) ∂law S N ≤ ENNReal.ofReal (budgetBound Mo Ms j m) := by
  have hφ := fun j (hj : j < T) => P.continuous_input hj
  have hψ := fun b (hb : b < T) => P.continuous_moment hb
  have hM : ∀ b : Fin j, Measurable fun W => |outMoment S N W b| ^ m := fun b =>
    ((continuous_outMoment_of N hφ hψ (by omega)).abs.pow m).measurable
  have hE : ∀ l : Fin j, Measurable fun W => if S.outputClass l = c then empMoment S N W l m else 0 := by
    intro l
    split_ifs
    · exact measurable_empMoment_of N hφ hψ (by omega) m
    · exact measurable_const
  have hE0 : ∀ W (l : Fin j), 0 ≤ if S.outputClass l = c then empMoment S N W l m else 0 := by
    intro W l
    split_ifs
    · exact empMoment_nonneg N W l m
    · exact le_rfl
  refine lintegral_ofReal_mul_le (by positivity) ?_
  refine lintegral_ofReal_add_le ((measurable_const.add (Finset.measurable_sum _ fun b _ => hM b)))
    (fun W => add_nonneg zero_le_one (sum_nonneg fun b _ => by positivity))
    (fun W => sum_nonneg fun l _ => hE0 W l) (by positivity) (by positivity) ?_ ?_
  · refine lintegral_ofReal_add_le measurable_const (fun _ => zero_le_one)
      (fun W => sum_nonneg fun b _ => by positivity) zero_le_one (by positivity) (by simp) ?_
    refine lintegral_ofReal_sum_le _ (fun b _ => hM b) (fun b _ W => by positivity)
      (fun b _ => abs_nonneg _) (fun b _ => ?_)
    exact (hMs b b.isLt m).trans (ENNReal.ofReal_le_ofReal (le_abs_self _))
  · refine lintegral_ofReal_sum_le _ (fun l _ => hE l) (fun l _ W => hE0 W l)
      (fun l _ => abs_nonneg _) (fun l _ => ?_)
    by_cases hc : S.outputClass l = c
    · simp only [hc, ite_true]
      exact (hMo l l.isLt m).trans (ENNReal.ofReal_le_ofReal (le_abs_self _))
    · simp [hc]

#print axioms FeedbackPLProgram.clipDefect_pow_four_le

end TensorEngine.VardimReal
