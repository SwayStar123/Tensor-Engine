/- The executed–frozen gap on the shipped evaluator: along widths n_c(m) / m → ρ_c > 0, a jointly pseudo-Lipschitz
   feedback program and the program frozen at the limit scalars α (`Spec.alpha`), run on the same weights, agree
   asymptotically: every vector gap vanishes in every empirical Lᵠ, q ≥ 1, and every scalar μ_b → α_b, in
   probability; no rank hypothesis. Instruction order: a map's gap is the transfer bound (`rowGap_sq_le`) of the gaps it
   reads against growth budgets bounded in probability by the uniform moments (executed) and the moment-free bound
   (frozen); a matrix moves the L² gap by its operator norm; higher orders by Cauchy–Schwarz against tight moments; a
   scalar's gap is a transfer gap plus the frozen fluctuation, which vanishes by the moment-free master theorem. -/
import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimPL.Transfer

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- `0 ≤ Z`, `X² ≤ Y Z` with `Y` bounded in probability and `Z → 0`: `X → 0` in probability. -/
theorem cvp_zero_of_sq_le_mul {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)}
    {X Y Z : ∀ m, Ω m → ℝ} (hY : Tight μ Y) (hZ : CvP μ Z 0)
    (h : ∀ᶠ m in atTop, ∀ ω, 0 ≤ Z m ω ∧ X m ω ^ 2 ≤ Y m ω * Z m ω) : CvP μ X 0 := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := hY (δ / 2) (ENNReal.half_pos hδ.ne')
  have hB1 : 0 < |B| + 1 := by positivity
  filter_upwards [h, hB, ENNReal.tendsto_nhds_zero.1 (hZ (ε ^ 2 / (|B| + 1)) (by positivity)) (δ / 2)
    (ENNReal.half_pos hδ.ne')] with m hm h1 h2
  refine (measure_mono (t := {ω | B < Y m ω} ∪ {ω | ε ^ 2 / (|B| + 1) ≤ |Z m ω - 0|}) fun ω hω => ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  have hw : ε ≤ |X m ω - 0| := hω
  obtain ⟨hZ0, hXY⟩ := hm ω
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le, sub_zero] at hc hw
  obtain ⟨hYB, hZs⟩ := hc
  rw [lt_div_iff₀ hB1, abs_of_nonneg hZ0] at hZs
  have h3 : Y m ω * Z m ω ≤ |B| * Z m ω := mul_le_mul_of_nonneg_right (hYB.trans (le_abs_self B)) hZ0
  have h4 : ε ^ 2 ≤ X m ω ^ 2 := by
    rw [← sq_abs (X m ω)]
    exact pow_le_pow_left₀ hε.le hw 2
  nlinarith [abs_nonneg B]

section Freeze

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- The frozen execution up to b reads α only below b. -/
theorem execute_freeze_congr (n : C → ℕ) (W : WIdx S n → ℝ) {α β : ℕ → ℝ} {b : ℕ}
    (h : ∀ t < b, α t = β t) : ∀ k ≤ b, execute (S.freeze α) n W k = execute (S.freeze β) n W k := by
  intro k hk
  induction k with
  | zero => rfl
  | succ k ih =>
    have hφ : (fun t : Fin k => α t) = fun t : Fin k => β t := funext fun t => h t (by omega)
    simp only [execute, ih (by omega)]
    congr 1
    simp only [next, input, Spec.freeze, hφ]
    rfl

section Gap

variable (n : C → ℕ) (W : WIdx S n → ℝ) (α : ℕ → ℝ)

/-- Fluctuation of the frozen moment b around α_b. -/
def frozenGap (b : ℕ) : ℝ :=
  |empiricalAverage S n (execute (S.freeze α) n W b) (S.momentClass b) (S.ψ b fun t => α t) - α b|

variable {S n}

/-- The vector gap is the executed matrix applied to the input gap. -/
theorem next_gap {k : ℕ} {K : ℝ} (hK0 : 0 ≤ K)
    (hK : ∀ v, ‖linearE (factor S n (S.mat k)) (matrix S W (S.mat k)) v‖ ≤ K * ‖v‖)
    (G H : Fin k → ℕ → ℝ) :
    ‖(WithLp.toLp 2 fun i : Fin (n (S.outputClass k)) => next S n W G i - next (S.freeze α) n W H i)‖ ≤
      K * ‖(WithLp.toLp 2 fun i : Fin (n (S.inputClass k)) => input S n G i - input (S.freeze α) n H i)‖ := by
  convert oriented_operator_bound S W k (fun i => input S n G i - input (S.freeze α) n H i) hK0 hK using 3
  ext i
  generalize (i : ℕ) = j
  clear i
  dsimp only [next, Spec.freeze]
  by_cases ht : S.tr k
  all_goals simp only [ht, Programs.eg, Bool.false_eq_true, ite_true, ite_false]
  all_goals split_ifs
  all_goals simp [mul_sub, sub_mul, sum_sub_distrib]
  all_goals rfl

end Gap

omit [DecidableEq C] in
/-- Widths with n_c(m) / m → ρ_c > 0 grow and have eventually bounded ratios. -/
theorem widths_of_ratio [Fintype C] {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    (∀ c, Tendsto (fun m => n m c) atTop atTop) ∧
      ∀ᶠ m in atTop, ∀ c d, (n m c : ℝ) / n m d ≤ ∑ c, ∑ d, (ρ c / ρ d + 1) := by
  have hnn : ∀ c d, 0 ≤ ρ c / ρ d + 1 := fun c d => add_nonneg (div_pos (hρ c) (hρ d)).le zero_le_one
  refine ⟨fun c => tendsto_natCast_atTop_iff.1 (Tendsto.num tendsto_natCast_atTop_atTop (hρ c) (hn c)),
    eventually_all.2 fun c => eventually_all.2 fun d => ?_⟩
  have hr : Tendsto (fun m => (n m c : ℝ) / n m d) atTop (𝓝 (ρ c / ρ d)) :=
    ((hn c).div (hn d) (hρ d).ne').congr' ((eventually_gt_atTop 0).mono fun m hm =>
      div_div_div_cancel_right₀ (Nat.cast_pos.2 hm).ne' _ _)
  have hle : ρ c / ρ d + 1 ≤ ∑ c, ∑ d, (ρ c / ρ d + 1) :=
    (single_le_sum (fun d _ => hnn c d) (mem_univ d)).trans
      (single_le_sum (fun c _ => sum_nonneg fun d _ => hnn c d) (mem_univ c))
  filter_upwards [hr.eventually (gt_mem_nhds (lt_add_one _))] with m hm
  exact hm.le.trans hle

end Freeze

variable {C : Type} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} {R : ℝ} {n : ℕ → C → ℕ}

/-- Width-uniform expectation bounds give boundedness in probability along eventually balanced widths. -/
theorem tight_of_balanced (hB : ∀ᶠ m in atTop, ∃ ν, Balanced (n m) R ν) {Y : ∀ N : C → ℕ, (WIdx S N → ℝ) → ℝ}
    (h0 : ∀ N W, 0 ≤ Y N W) {M : ℝ}
    (hM : ∀ N ν, Balanced N R ν → Integrable (Y N) (law S N) ∧ ∫ W, Y N W ∂law S N ≤ M) :
    Tight (fun m => law S (n m)) fun m => Y (n m) :=
  NoRank.tight_of_integral_le (fun _ W => h0 _ W) (hB.mono fun _ ⟨ν, hν⟩ => hM _ ν hν)

variable [DecidableEq C]

variable (P : FeedbackPLProgram S T L p) (hB : ∀ᶠ m in atTop, ∃ ν, Balanced (n m) R ν)
include P hB

/-- Empirical moments are bounded in probability (`uniform_moments_feedback`). -/
theorem FeedbackPLProgram.tight_empMoment {k : ℕ} (hk : k < T) (q : ℕ) :
    Tight (fun m => law S (n m)) fun m W => empMoment S (n m) W k q := by
  obtain ⟨M, hM⟩ := uniform_moments_feedback (R := R) S P
  exact tight_of_balanced hB (fun N W => empMoment_nonneg N W k q) fun N ν hν => hM N ν hν k hk q

/-- Scalar moments' powers are bounded in probability (`uniform_scalar_moments_feedback`). -/
theorem FeedbackPLProgram.tight_outMoment {b : ℕ} (hb : b < T) (q : ℕ) :
    Tight (fun m => law S (n m)) fun m W => |outMoment S (n m) W b| ^ q := by
  obtain ⟨M, hM⟩ := uniform_scalar_moments_feedback (R := R) S P
  exact tight_of_balanced hB (fun N W => by positivity) fun N ν hν => hM N ν hν b hb q

/-- The growth budget of instruction `j ≤ T` is bounded in probability. -/
theorem FeedbackPLProgram.tight_defectBudget {j : ℕ} (hj : j ≤ T) (c : C) (r : ℕ) :
    Tight (fun m => law S (n m)) fun m W => defectBudget S (n m) W j c r := by
  refine Tight.const_mul (((tight_const 1).add (Tight.sum univ fun b _ =>
    P.tight_outMoment hB (b.isLt.trans_le hj) r)).add (Tight.sum univ fun l _ => ?_)) (by positivity)
  by_cases hc : S.outputClass l = c
  · simpa only [hc, ite_true] using P.tight_empMoment hB (l.isLt.trans_le hj) r
  · simpa only [hc, ite_false] using tight_const (μ := fun m => law S (n m)) 0

omit hB

/-- The frozen fluctuation: the moment-free master theorem at horizon `b`, frozen at α below `b`. -/
theorem frozenGap_cvp_pl [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) {b : ℕ} (hb : b < T) :
    CvP (fun m => law S (n m)) (fun m W => frozenGap S (n m) W (S.alpha ρ) b) 0 := by
  let β := fun t => if t < b then S.alpha ρ t else 0
  have h := (netsor_master_vardim_real_pl (S.freeze β) ((P.freeze_pl β).mono hb.le) (S.momentClass b)
    (S.ψ b fun t : Fin b => S.alpha ρ t) (pseudoLipschitz_freeze (f := S.ψ b) (P.moment_pl b hb) P.L_nonneg _)
    ρ hρ n hn).1.congr_lim (Spec.alpha.eq_1 S ρ b).symm
  have he : ∀ m (W : WIdx S (n m) → ℝ), empiricalAverage (S.freeze β) (n m) (execute (S.freeze β) (n m) W b)
      (S.momentClass b) (S.ψ b fun t : Fin b => S.alpha ρ t) =
      empiricalAverage S (n m) (execute (S.freeze (S.alpha ρ)) (n m) W b) (S.momentClass b)
        (S.ψ b fun t : Fin b => S.alpha ρ t) := fun m W => by
    rw [execute_freeze_congr S (n m) W (β := S.alpha ρ) (fun t ht => by simp [β, ht]) b le_rfl]
    rfl
  have hc := (h.congr he).comp (fun x => |x - S.alpha ρ b|)
    (continuous_abs.comp (continuous_sub_right _)).continuousAt
  rw [sub_self, abs_zero] at hc
  exact hc

variable [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
include hρ hn

/-- The PL transfer (`rowGap_sq_le`) in probability: once the scalar and vector gaps read by instruction `j ≤ T` vanish,
    a jointly pseudo-Lipschitz map's class-`c` gap vanishes in every empirical Lᵠ, `q ≥ 1`. -/
theorem rowGap_cvp {j : ℕ} (hj : j ≤ T)
    (hgap : ∀ l < j, ∀ q : ℕ, 1 ≤ q →
      CvP (fun m => law S (n m)) (fun m W => gapMoment S (n m) W (S.alpha ρ) l q) 0)
    (hmom : ∀ b < j, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b))
    {f : (Fin j → ℝ) → (Fin j → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}
    (hf : Limits.PseudoLipschitz (fun v : Fin (j + j) → ℝ =>
      f (fun b => v (Fin.castAdd j b)) (fun c => v (Fin.natAdd j c))) Lf pf) (c : C) {q : ℕ} (hq : 1 ≤ q) :
    CvP (fun m => law S (n m)) (fun m W => rowGap S (n m) W (S.alpha ρ) j c f q) 0 := by
  obtain ⟨R, hB⟩ := eventually_balanced hρ hn
  set α := S.alpha ρ
  set r := 2 * (2 * pf * q) + 1
  have hq0 : 2 * q ≠ 0 := by omega
  have hY := (((P.tight_defectBudget hB hj c r).add ((P.freeze α).tight_defectBudget hB hj c r)).const_mul
    (a := ((j + j : ℕ) : ℝ) ^ (2 * q - 1)) (by positivity)).const_mul
    (a := Lf ^ (2 * q) * (1 + ∑ b : Fin j, |α b|) ^ (2 * pf * q)) (by
      rw [pow_mul]
      positivity)
  have h1 : CvP (fun m => law S (n m)) (fun m W => ∑ b : Fin j, |outMoment S (n m) W b - α b| ^ (2 * q)) 0 := by
    have h := CvP.finset_sum univ fun (b : Fin j) _ => (hmom b b.isLt).comp (fun x => |x - α b| ^ (2 * q))
      (by fun_prop)
    simpa [hq0] using h
  have h2 : CvP (fun m => law S (n m)) (fun m W => ∑ l : Fin j,
      if S.outputClass l = c then gapMoment S (n m) W α l (2 * q) else 0) 0 := by
    have h := CvP.finset_sum univ fun (l : Fin j) _ => show CvP (fun m => law S (n m)) (fun m W =>
        if S.outputClass l = c then gapMoment S (n m) W α l (2 * q) else 0) 0 by
      by_cases hc : S.outputClass l = c
      · simpa only [hc, ite_true] using hgap l l.isLt (2 * q) (by omega)
      · simpa only [hc, ite_false] using CvP.const (μ := fun m => law S (n m)) 0
    simpa using h
  have hZ : CvP (fun m => law S (n m)) (fun m W => readGap S (n m) W α j c (2 * q)) 0 :=
    (h1.add h2).congr_lim (add_zero 0)
  exact cvp_zero_of_sq_le_mul hY hZ (hB.mono fun m ⟨ν, hν⟩ W =>
    ⟨readGap_nonneg (n m) W α j c (2 * q), rowGap_sq_le hf (n m) W α (hν.pos c) hq⟩)

omit P hρ hn [Fintype C] in
/-- A matrix moves the L² gap by its operator norm: `gapMoment_2 ≤ K² (n_in / n_out) · input gap`. -/
private theorem gapMoment_two_le {N : C → ℕ} (W : WIdx S N → ℝ) (α : ℕ → ℝ) (hN : ∀ c, 0 < N c) {k : ℕ}
    {K Q : ℝ} (hK0 : 0 ≤ K) (hW : W ∈ operatorEvent S N K)
    (hQ : (N (S.inputClass k) : ℝ) / N (S.outputClass k) ≤ Q) :
    gapMoment S N W α k 2 ≤ K ^ 2 * Q * rowGap S N W α k (S.inputClass k) (fun μ u => S.σ k * S.φ k μ u) 2 := by
  have hno : (0 : ℝ) < N (S.outputClass k) := by exact_mod_cast hN _
  have hni : (0 : ℝ) < N (S.inputClass k) := by exact_mod_cast hN _
  have hnext := next_gap W α hK0 (hW (S.mat k)) (execute S N W k) (execute (S.freeze α) N W k)
  have hout : gapMoment S N W α k 2 = ‖(WithLp.toLp 2 fun i : Fin (N (S.outputClass k)) =>
      next S N W (execute S N W k) i - next (S.freeze α) N W (execute (S.freeze α) N W k) i)‖ ^ 2 /
        N (S.outputClass k) := by
    rw [EuclideanSpace.real_norm_sq_eq]
    simp only [gapMoment, sq_abs, outVec, nextE, PiLp.toLp_apply]
  have hinp : rowGap S N W α k (S.inputClass k) (fun μ u => S.σ k * S.φ k μ u) 2 =
      ‖(WithLp.toLp 2 fun i : Fin (N (S.inputClass k)) =>
        input S N (execute S N W k) i - input (S.freeze α) N (execute (S.freeze α) N W k) i)‖ ^ 2 /
          N (S.inputClass k) := by
    rw [EuclideanSpace.real_norm_sq_eq]
    simp only [rowGap, sq_abs, input_execute]
    rfl
  rw [hout, hinp]
  set D := ‖(WithLp.toLp 2 fun i : Fin (N (S.inputClass k)) =>
    input S N (execute S N W k) i - input (S.freeze α) N (execute (S.freeze α) N W k) i)‖
  calc _ ≤ (K * D) ^ 2 / N (S.outputClass k) := by gcongr
    _ = K ^ 2 * ((N (S.inputClass k) : ℝ) / N (S.outputClass k)) * (D ^ 2 / N (S.inputClass k)) := by
      field_simp
    _ ≤ _ := by gcongr

omit P hρ hn [Fintype C] in
/-- Cauchy–Schwarz: `gapMoment_q² ≤ 2^{e-1} (E_n|h|^e + E_n|h̄|^e) · gapMoment_2`, `e = 2(q - 1)`. -/
private theorem gapMoment_sq_le {N : C → ℕ} (W : WIdx S N → ℝ) (α : ℕ → ℝ) {k : ℕ}
    (hN : 0 < N (S.outputClass k)) {q : ℕ} (hq : 1 ≤ q) :
    gapMoment S N W α k q ^ 2 ≤ 2 ^ (2 * (q - 1) - 1) *
      (empMoment S N W k (2 * (q - 1)) + empMoment (S.freeze α) N W k (2 * (q - 1))) * gapMoment S N W α k 2 := by
  set e := 2 * (q - 1)
  set d := fun i : Fin (N (S.outputClass k)) => outVec S N W k i - outVec (S.freeze α) N W k i
  have hn' : (0 : ℝ) < N (S.outputClass k) := by exact_mod_cast hN
  have hcs : (∑ i, |d i| ^ q) ^ 2 ≤ (∑ i, |d i| ^ 2) * ∑ i, |d i| ^ e := by
    have h := sum_mul_sq_le_sq_mul_sq univ (fun i => |d i|) fun i => |d i| ^ (q - 1)
    have hq1 : ∀ i, |d i| * |d i| ^ (q - 1) = |d i| ^ q := fun i => by
      rw [← pow_succ', Nat.sub_add_cancel hq]
    simp only [hq1, ← pow_mul] at h
    rwa [show (q - 1) * 2 = e by omega] at h
  have hpt : ∀ i, |d i| ^ e ≤ 2 ^ (e - 1) * (|outVec S N W k i| ^ e + |outVec (S.freeze α) N W k i| ^ e) :=
    fun i => (pow_le_pow_left₀ (abs_nonneg _) (abs_sub _ _) e).trans (add_pow_le (abs_nonneg _) (abs_nonneg _) e)
  have hsum : (∑ i, |d i| ^ e) / N (S.outputClass k) ≤
      2 ^ (e - 1) * (empMoment S N W k e + empMoment (S.freeze α) N W k e) := by
    refine (div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hn'.le).trans_eq ?_
    rw [← mul_sum, sum_add_distrib, mul_div_assoc, add_div]
    rfl
  calc gapMoment S N W α k q ^ 2 = (∑ i, |d i| ^ q) ^ 2 / (N (S.outputClass k) : ℝ) ^ 2 := div_pow _ _ _
    _ ≤ (∑ i, |d i| ^ 2) * (∑ i, |d i| ^ e) / (N (S.outputClass k) : ℝ) ^ 2 := by gcongr
    _ = (∑ i, |d i| ^ e) / N (S.outputClass k) * gapMoment S N W α k 2 := by
      simp only [gapMoment, d]
      field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_right hsum (gapMoment_nonneg N W α k 2)

/-- The vector step of the executed–frozen gap: instruction `k`'s gap vanishes in every empirical Lᵠ, `q ≥ 1`. -/
private theorem gapMoment_cvp_step {k : ℕ} (hk : k < T)
    (hgap : ∀ l < k, ∀ q : ℕ, 1 ≤ q →
      CvP (fun m => law S (n m)) (fun m W => gapMoment S (n m) W (S.alpha ρ) l q) 0)
    (hmom : ∀ b < k, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b)) (q : ℕ)
    (hq : 1 ≤ q) : CvP (fun m => law S (n m)) (fun m W => gapMoment S (n m) W (S.alpha ρ) k q) 0 := by
  set α := S.alpha ρ
  have hin := rowGap_cvp P ρ hρ hn hk.le hgap hmom (f := fun μ u => S.σ k * S.φ k μ u) (P.input_pl k hk)
    (S.inputClass k) (q := 2) (by norm_num)
  obtain ⟨hg, hQ⟩ := widths_of_ratio hρ hn
  set Q := ∑ c, ∑ d, (ρ c / ρ d + 1)
  have hpos : ∀ᶠ m in atTop, ∀ c, 0 < n m c := eventually_all.2 fun c => (hg c).eventually_gt_atTop 0
  have hop := operator_event_probability S n hpos (hQ.mono fun m hm w => hm _ _)
    fun w => tendsto_atTop_mono (fun m => Nat.le_add_right _ _) (hg (S.source w))
  have h2 : CvP (fun m => law S (n m)) (fun m W => gapMoment S (n m) W α k 2) 0 := by
    have hZ := hin.comp (fun x => (8 * Real.sqrt (1 + Q)) ^ 2 * Q * x) (by fun_prop)
    simp only [mul_zero] at hZ
    refine cvp_zero_of_le_on hZ hop ((hpos.and hQ).mono fun m ⟨hm, hmQ⟩ W hW => ?_)
    rw [abs_of_nonneg (gapMoment_nonneg (n m) W α k 2)]
    exact gapMoment_two_le W α hm (by positivity) hW (hmQ _ _)
  obtain ⟨R, hB⟩ := eventually_balanced hρ hn
  have hY := ((P.tight_empMoment hB hk (2 * (q - 1))).add
    ((P.freeze α).tight_empMoment hB hk (2 * (q - 1)))).const_mul (a := 2 ^ (2 * (q - 1) - 1)) (by positivity)
  exact cvp_zero_of_sq_le_mul hY h2 (hB.mono fun m ⟨ν, hν⟩ W =>
    ⟨gapMoment_nonneg (n m) W α k 2, gapMoment_sq_le W α (hν.pos _) hq⟩)

/-- The scalar step of the executed–frozen gap: `μ_b → α_b`. -/
private theorem outMoment_cvp_step {b : ℕ} (hb : b < T)
    (hgap : ∀ l < b, ∀ q : ℕ, 1 ≤ q →
      CvP (fun m => law S (n m)) (fun m W => gapMoment S (n m) W (S.alpha ρ) l q) 0)
    (hmom : ∀ a < b, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W a) (S.alpha ρ a)) :
    CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b) := by
  set α := S.alpha ρ
  set c := S.momentClass b
  have hZ := (rowGap_cvp P ρ hρ hn hb.le hgap hmom (P.moment_pl b hb) c le_rfl).add
    (frozenGap_cvp_pl P ρ hρ hn hb)
  have hd : CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b - α b) 0 := by
    refine cvp_zero_of_le_on (G := fun _ => Set.univ) (hZ.congr_lim (add_zero 0)) (by simp)
      (Eventually.of_forall fun m W _ => ?_)
    have he : outMoment S (n m) W b - α b = ((∑ i : Fin (n m c), S.ψ b (fun a => outMoment S (n m) W a)
        (history S c (execute S (n m) W b) i)) / n m c - (∑ i : Fin (n m c), S.ψ b (fun a => α a)
          (history S c (execute (S.freeze α) (n m) W b) i)) / n m c) +
        (empiricalAverage S (n m) (execute (S.freeze α) (n m) W b) c (S.ψ b fun t => α t) - α b) := by
      rw [outMoment_eq]
      simp only [empiricalAverage, c]
      ring
    rw [he]
    refine (abs_add_le _ _).trans (add_le_add ((abs_avg_sub_le (fun _ => le_rfl)).trans_eq ?_) le_rfl)
    simp only [rowGap, pow_one]
    rfl
  exact ((hd.add (CvP.const (α b))).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)

/-- **The executed–frozen gap.** Along widths `n_c(m) / m → ρ_c > 0`, a jointly pseudo-Lipschitz feedback program and
    the program frozen at the limit scalars α, run on the same weights, agree asymptotically: every vector gap vanishes
    in every empirical Lᵠ, `q ≥ 1`, and every scalar `μ_b → α_b`, in probability. No rank hypothesis. -/
theorem executed_frozen_gap_tendsto :
    (∀ k < T, ∀ q : ℕ, 1 ≤ q →
      CvP (fun m => law S (n m)) (fun m W => gapMoment S (n m) W (S.alpha ρ) k q) 0) ∧
      ∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b) := by
  suffices h : ∀ k < T, (∀ q : ℕ, 1 ≤ q →
      CvP (fun m => law S (n m)) (fun m W => gapMoment S (n m) W (S.alpha ρ) k q) 0) ∧
      CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W k) (S.alpha ρ k) from
    ⟨fun k hk => (h k hk).1, fun b hb => (h b hb).2⟩
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    have hgap := fun l (hl : l < k) => (ih l hl (hl.trans hk)).1
    have hmom := fun b (hb : b < k) => (ih b hb (hb.trans hk)).2
    exact ⟨gapMoment_cvp_step P ρ hρ hn hk hgap hmom, outMoment_cvp_step P ρ hρ hn hk hgap hmom⟩

#print axioms cvp_zero_of_sq_le_mul
#print axioms execute_freeze_congr
#print axioms next_gap
#print axioms widths_of_ratio
#print axioms FeedbackPLProgram.tight_defectBudget
#print axioms frozenGap_cvp_pl
#print axioms rowGap_cvp
#print axioms executed_frozen_gap_tendsto

end TensorEngine.VardimReal
