/- NETSOR⊤+ at real width ratios, by freezing, for jointly ℓ¹-Lipschitz inputs and moment maps and a degree-1
   pseudo-Lipschitz test: every moment read by an input is replaced by its deterministic limit α_b, computed causally
   from the real-ratio recursion of the frozen (moment-free) program. The actual and frozen programs run on the same
   weights at the same widths; on the operator event their normalised gaps obey a causal linear recursion forced by
   the frozen moment fluctuations, which vanish by the moment-free master theorem. Not covered: pseudo-Lipschitz
   moment maps (the mean-square moment), normalisation by a moment (RMSNorm, LayerNorm), scalar × vector feedback
   such as (1 + μ) u, and the commensurate witness `cdc_moment_feedback_witness`. -/
import TensorEngine.Proofs.VardimReal.Identified

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- The frozen program: each input reads the scalars α in place of its moments. -/
def Spec.freeze (α : ℕ → ℝ) : Spec C := { S with φ := fun k _ u => S.φ k (fun t => α t) u }

/-- Jointly ℓ¹-Lipschitz inputs and moment maps, in the moment and the history arguments. -/
structure JointLipschitzProgram (T : ℕ) (L : ℝ) : Prop where
  L_nonneg : 0 ≤ L
  input : ∀ k < T, ∀ μ μ' u v, |S.σ k * S.φ k μ u - S.σ k * S.φ k μ' v| ≤
    L * (∑ b, |μ b - μ' b| + ∑ j, |u j - v j|)
  moment : ∀ b < T, ∀ μ μ' u v, |S.ψ b μ u - S.ψ b μ' v| ≤
    L * (∑ t, |μ t - μ' t| + ∑ j, |u j - v j|)

omit [DecidableEq C] in
variable {S} in
theorem JointLipschitzProgram.freeze {T : ℕ} {L : ℝ} (J : JointLipschitzProgram S T L) (α : ℕ → ℝ) :
    LipschitzProgram (S.freeze α) T L :=
  ⟨J.L_nonneg, fun _ _ _ _ _ => rfl, fun k hk u v => by
    simpa [Spec.freeze] using J.input k hk (fun t => α t) (fun t => α t) u v⟩

omit [DecidableEq C] in
variable {S} in
/-- A frozen moment map ψ_b(α; ·) is ℓ¹-Lipschitz in the history. -/
theorem JointLipschitzProgram.moment_frozen {T : ℕ} {L : ℝ} (J : JointLipschitzProgram S T L) {b : ℕ}
    (hb : b < T) (a u v : Fin b → ℝ) : |S.ψ b a u - S.ψ b a v| ≤ L * ∑ j, |u j - v j| := by
  simpa using J.moment b hb a a u v

/-- The limit scalars: α_b = E ψ_b(α_{<b}; Z) under the real-ratio recursion of the program frozen at α_{<b}. -/
def Spec.alpha (ρ : C → ℝ) (b : ℕ) : ℝ :=
  (S.freeze fun t => if t < b then Spec.alpha ρ t else 0).realLimit ρ (S.momentClass b)
    (S.ψ b fun t : Fin b => Spec.alpha ρ t)
termination_by b
decreasing_by
  all_goals simp_wf
  all_goals omega

/-- A moment reads only the first b vectors. -/
theorem moments_congr (n : C → ℕ) {a a' : ℕ} (G : Fin a → ℕ → ℝ) (G' : Fin a' → ℕ → ℝ) (b : ℕ)
    (hb : b ≤ a) (hb' : b ≤ a') (h : ∀ t : Fin b, G (Fin.castLE hb t) = G' (Fin.castLE hb' t)) :
    moments S n G b = moments S n G' b := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    rw [moments, moments, dite_eq_left hb, dite_eq_left hb']
    have hm : (fun t : Fin b => moments S n G t) = fun t : Fin b => moments S n G' t := funext fun t =>
      ih t t.isLt (t.isLt.le.trans hb) (t.isLt.le.trans hb') fun s => h (Fin.castLE t.isLt.le s)
    have hh : (fun t => G (Fin.castLE hb t)) = fun t => G' (Fin.castLE hb' t) := funext h
    rw [hm, hh]

theorem moments_execute (n : C → ℕ) (W : WIdx S n → ℝ) {b k : ℕ} (hb : b ≤ k) :
    moments S n (execute S n W k) b = moments S n (execute S n W b) b :=
  moments_congr S n _ _ b hb le_rfl fun t => by
    rw [execute_at, execute_at]
    rfl

private theorem moments_self (n : C → ℕ) {b : ℕ} (G : Fin b → ℕ → ℝ) :
    moments S n G b = empiricalAverage S n G (S.momentClass b) (S.ψ b fun t => moments S n G t) := by
  rw [moments, dite_eq_left le_rfl]
  rfl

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

section Path

variable (n : C → ℕ) (W : WIdx S n → ℝ) (α : ℕ → ℝ)

/-- Normalised gap between the actual and the frozen vector k. -/
def vectorGap (k : ℕ) : ℝ :=
  ‖(WithLp.toLp 2 fun i : Fin (n (S.outputClass k)) =>
    next S n W (execute S n W k) i - next (S.freeze α) n W (execute (S.freeze α) n W k) i)‖ /
    Real.sqrt (n (S.outputClass k))

/-- Gap between the actual moment b and α_b. -/
def momentGap (b : ℕ) : ℝ := |moments S n (execute S n W b) b - α b|

/-- Fluctuation of the frozen moment b around α_b: the forcing of the gap recursion. -/
def frozenGap (b : ℕ) : ℝ :=
  |empiricalAverage S n (execute (S.freeze α) n W b) (S.momentClass b) (S.ψ b fun t => α t) - α b|

variable {S n}

private theorem vectorGap_nonneg (k : ℕ) : 0 ≤ vectorGap S n W α k :=
  div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)

theorem error_eq_vectorGap {k : ℕ} (j : Fin k) :
    error S n n (execute S n W k) (execute (S.freeze α) n W k) j = vectorGap S n W α j := by
  rw [error_self]
  simp only [execute_at S, execute_at (S.freeze α) n W j]
  rfl

private theorem history_gap (hn : ∀ c, 0 < n c) {k : ℕ} (c : C) (j : Fin k) :
    ‖(WithLp.toLp 2 fun i : Fin (n c) =>
      history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j)‖ ≤
      Real.sqrt (n c) * vectorGap S n W α j := by
  let D : Fin k → ℕ → ℝ := fun j i => execute S n W k j i - execute (S.freeze α) n W k j i
  have hD : (WithLp.toLp 2 fun i : Fin (n c) =>
      history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j) =
      WithLp.toLp 2 fun i : Fin (n c) => history S c D i j := by
    ext i
    by_cases hc : S.outputClass j = c
    all_goals simp [history, hc, D]
  rw [hD, ← error_eq_vectorGap, error_self]
  exact history_norm_le S hn D c j

/-- Same-width comparison of an ℓ¹-Lipschitz class average along the actual and the frozen execution. -/
theorem average_gap (hn : ∀ c, 0 < n c) {k : ℕ} (c : C) (g : (Fin k → ℝ) → ℝ) {Lg : ℝ} (hLg : 0 ≤ Lg)
    (hg : ∀ u v, |g u - g v| ≤ Lg * ∑ j, |u j - v j|) :
    |empiricalAverage S n (execute S n W k) c g - empiricalAverage S n (execute (S.freeze α) n W k) c g| ≤
      Lg * ∑ j : Fin k, vectorGap S n W α j := by
  have hn' : (0 : ℝ) < n c := by exact_mod_cast hn c
  have hrow : ∀ j : Fin k, ∑ i : Fin (n c),
      |history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j| ≤
        n c * vectorGap S n W α j := fun j =>
    calc _ ≤ _ := sum_abs_le_sqrt_mul_norm (WithLp.toLp 2 fun i : Fin (n c) =>
          history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j)
      _ ≤ Real.sqrt (n c) * (Real.sqrt (n c) * vectorGap S n W α j) :=
        mul_le_mul_of_nonneg_left (history_gap W α hn c j) (Real.sqrt_nonneg _)
      _ = _ := by rw [← mul_assoc, Real.mul_self_sqrt hn'.le]
  unfold empiricalAverage
  rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hn', div_le_iff₀ hn']
  calc _ ≤ ∑ i : Fin (n c), Lg * ∑ j : Fin k,
        |history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j| :=
        (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => hg _ _)
    _ = Lg * ∑ j : Fin k, ∑ i : Fin (n c),
        |history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j| := by
      rw [← mul_sum, sum_comm]
    _ ≤ Lg * ∑ j : Fin k, n c * vectorGap S n W α j :=
      mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => hrow j) hLg
    _ = _ := by
      rw [← mul_sum]
      ring

/-- The input gap: moment gaps enter every coordinate, history gaps their own class. -/
private theorem input_gap {T : ℕ} {L : ℝ} (J : JointLipschitzProgram S T L) (hn : ∀ c, 0 < n c) {k : ℕ}
    (hk : k < T) :
    ‖(WithLp.toLp 2 fun i : Fin (n (S.inputClass k)) =>
      input S n (execute S n W k) i - input (S.freeze α) n (execute (S.freeze α) n W k) i)‖ ≤
      L * Real.sqrt (n (S.inputClass k)) *
        (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j) := by
  let c := S.inputClass k
  let G := execute S n W k
  let H := execute (S.freeze α) n W k
  let M := ∑ b : Fin k, momentGap S n W α b
  have hM : 0 ≤ M := sum_nonneg fun b _ => abs_nonneg _
  have hmom : ∑ b : Fin k, |moments S n G b - α b| = M :=
    sum_congr rfl fun b _ => by rw [moments_execute S n W b.isLt.le, momentGap]
  let g : Fin (k + 1) → Vec (n c) := Fin.cons (WithLp.toLp 2 fun _ => M)
    fun j => WithLp.toLp 2 fun i => history S c G i j - history S c H i j
  have hf := norm_le_sum (WithLp.toLp 2 fun i : Fin (n c) =>
      input S n G i - input (S.freeze α) n H i) g J.L_nonneg (fun i => by
    rw [Fin.sum_univ_succ]
    change |S.σ k * S.φ k (fun b => moments S n G b) (history S c G i) -
      S.σ k * S.φ k (fun t => α t) (history S c H i)| ≤
      L * (|M| + ∑ j : Fin k, |history S c G i j - history S c H i j|)
    rw [abs_of_nonneg hM, ← hmom]
    exact J.input k hk _ _ _ _)
  have h0 : ‖g 0‖ = M * Real.sqrt (n c) := by
    simp only [g, Fin.cons_zero, norm_const_vec, abs_of_nonneg hM]
  have hs : ∑ j : Fin k, ‖g j.succ‖ ≤ Real.sqrt (n c) * ∑ j : Fin k, vectorGap S n W α j := by
    rw [mul_sum]
    exact sum_le_sum fun j _ => history_gap W α hn c j
  rw [Fin.sum_univ_succ, h0] at hf
  have hL := J.L_nonneg
  calc _ ≤ _ := hf
    _ ≤ L * (M * Real.sqrt (n c) + Real.sqrt (n c) * ∑ j : Fin k, vectorGap S n W α j) := by gcongr
    _ = _ := by ring

/-- The vector gap is the executed matrix applied to the input gap. -/
private theorem next_gap {k : ℕ} {K : ℝ} (hK0 : 0 ≤ K)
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
  all_goals simp only [ht, extend, Bool.false_eq_true, ite_true, ite_false]
  all_goals split_ifs
  all_goals simp [mul_sub, sub_mul, sum_sub_distrib]
  all_goals rfl

/-- One instruction: the vector gap is controlled by all earlier moment and vector gaps. -/
private theorem vector_step {T : ℕ} {L K R : ℝ} (J : JointLipschitzProgram S T L) (hn : ∀ c, 0 < n c)
    (hK0 : 0 ≤ K) (hK : W ∈ operatorEvent S n K) {k : ℕ} (hk : k < T)
    (hR : Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k))) :
    vectorGap S n W α k ≤
      K * R * L * (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j) := by
  have hs : 0 ≤ ∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j :=
    add_nonneg (sum_nonneg fun b _ => abs_nonneg _) (sum_nonneg fun j _ => vectorGap_nonneg W α j)
  have hd : 0 < Real.sqrt (n (S.outputClass k)) := Real.sqrt_pos.2 (by exact_mod_cast hn _)
  rw [vectorGap, div_le_iff₀ hd]
  calc _ ≤ _ := next_gap W α hK0 (hK (S.mat k)) (execute S n W k) (execute (S.freeze α) n W k)
    _ ≤ K * (L * Real.sqrt (n (S.inputClass k)) *
        (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j)) :=
      mul_le_mul_of_nonneg_left (input_gap W α J hn hk) hK0
    _ ≤ K * (L * (R * Real.sqrt (n (S.outputClass k))) *
        (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j)) := by
      have hL := J.L_nonneg
      gcongr
    _ = _ := by ring

/-- One moment: its gap is controlled by the earlier gaps plus its frozen fluctuation. -/
private theorem moment_step {T : ℕ} {L : ℝ} (J : JointLipschitzProgram S T L) (hn : ∀ c, 0 < n c) {b : ℕ}
    (hb : b < T) :
    momentGap S n W α b ≤
      L * (∑ t : Fin b, momentGap S n W α t + ∑ j : Fin b, vectorGap S n W α j) + frozenGap S n W α b := by
  let G := execute S n W b
  let c := S.momentClass b
  let μ := fun t : Fin b => moments S n G t
  let a := fun t : Fin b => α t
  have hc : (0 : ℝ) < n c := by exact_mod_cast hn c
  have h1 : |empiricalAverage S n G c (S.ψ b μ) - empiricalAverage S n G c (S.ψ b a)| ≤
      L * ∑ t : Fin b, momentGap S n W α t := by
    have hμ : ∑ t : Fin b, |μ t - a t| = ∑ t : Fin b, momentGap S n W α t :=
      sum_congr rfl fun t _ => by rw [momentGap, ← moments_execute S n W t.isLt.le]
    unfold empiricalAverage
    rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hc, div_le_iff₀ hc, ← hμ]
    calc _ ≤ ∑ i : Fin (n c), |S.ψ b μ (history S c G i) - S.ψ b a (history S c G i)| :=
          abs_sum_le_sum_abs _ _
      _ ≤ ∑ _i : Fin (n c), L * ∑ t, |μ t - a t| :=
          sum_le_sum fun i _ => by simpa using J.moment b hb μ a (history S c G i) (history S c G i)
      _ = _ := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
  have h2 := average_gap W α hn c (S.ψ b a) J.L_nonneg (J.moment_frozen hb a)
  have h3 := abs_sub_le (empiricalAverage S n G c (S.ψ b μ)) (empiricalAverage S n G c (S.ψ b a)) (α b)
  have h4 := abs_sub_le (empiricalAverage S n G c (S.ψ b a))
    (empiricalAverage S n (execute (S.freeze α) n W b) c (S.ψ b a)) (α b)
  have he : momentGap S n W α b = |empiricalAverage S n G c (S.ψ b μ) - α b| := by
    rw [momentGap, moments_self]
  rw [he, mul_add]
  unfold frozenGap
  linarith

/-- The pathwise gap recursion over the combined vector and moment errors. -/
private theorem gap_recursion {T : ℕ} {L K R : ℝ} (J : JointLipschitzProgram S T L) (hn : ∀ c, 0 < n c)
    (hK0 : 0 ≤ K) (hK : W ∈ operatorEvent S n K)
    (hR : ∀ k < T, Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k))) {k : ℕ} (hk : k < T) :
    vectorGap S n W α k + momentGap S n W α k ≤
      (L + K * R * L) * ∑ j ∈ range k, (vectorGap S n W α j + momentGap S n W α j) + frozenGap S n W α k := by
  have hv := vector_step W α J hn hK0 hK hk (hR k hk)
  have hm := moment_step W α J hn hk
  simp only [Fin.sum_univ_eq_sum_range (momentGap S n W α), Fin.sum_univ_eq_sum_range (vectorGap S n W α)]
    at hv hm
  rw [sum_add_distrib]
  linarith

/-- On the operator event the combined gaps are at most (1 + L + KRL)^T times the frozen fluctuations. -/
theorem freeze_error_bound {T : ℕ} {L K R : ℝ} (J : JointLipschitzProgram S T L) (hn : ∀ c, 0 < n c)
    (hK0 : 0 ≤ K) (hR0 : 0 ≤ R) (hK : W ∈ operatorEvent S n K)
    (hR : ∀ k < T, Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k))) :
    ∑ j ∈ range T, (vectorGap S n W α j + momentGap S n W α j) ≤
      (1 + (L + K * R * L)) ^ T * ∑ j ∈ range T, frozenGap S n W α j :=
  sum_recursion_bound (add_nonneg J.L_nonneg (mul_nonneg (mul_nonneg hK0 hR0) J.L_nonneg))
    (fun _ _ => abs_nonneg _) (fun _ hk => gap_recursion W α J hn hK0 hK hR hk) T le_rfl

end Path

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

/-- The frozen fluctuations vanish: the moment-free master theorem at horizon b, with α frozen below b. -/
theorem frozenGap_cvp [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L : ℝ}
    (J : JointLipschitzProgram S T L) {n : ℕ → C → ℕ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    {b : ℕ} (hb : b < T) : CvP (fun m => law S (n m)) (fun m W => frozenGap S (n m) W (S.alpha ρ) b) 0 := by
  let β := fun t => if t < b then S.alpha ρ t else 0
  have h := (netsor_master_vardim_real_deg1_test (S.freeze β) ρ hρ ((J.freeze β).mono hb.le)
    (S.momentClass b) (S.ψ b fun t : Fin b => S.alpha ρ t) (pl1_of_lipschitz J.L_nonneg (J.moment_frozen hb _))
    n hn).congr_lim
    (Spec.alpha.eq_1 S ρ b).symm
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

/-- **NETSOR⊤+ master theorem at real ratios, by freezing.** For jointly ℓ¹-Lipschitz inputs and moment maps
    (no rank hypothesis), a degree-1 pseudo-Lipschitz test ψ and widths n_c(m) / m → ρ_c > 0, the class average of ψ
    converges in probability to E ψ(Z_ρ) of the program frozen at the limit scalars α, and every moment b < T
    converges in probability to α_b. Not covered: pseudo-Lipschitz moment maps, normalisation by a moment, scalar ×
    vector feedback. -/
theorem netsor_plus_master_vardim_real_lipschitz [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    {T : ℕ} {L Lψ : ℝ} (J : JointLipschitzProgram S T L) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : Limits.PseudoLipschitz ψ Lψ 1) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c ψ) ∧
    ∀ b < T, CvP (fun m => law S (n m)) (fun m W => moments S (n m) (execute S (n m) W T) b) (S.alpha ρ b) := by
  obtain ⟨hg, hQ⟩ := widths_of_ratio hρ hn
  let Q := ∑ c, ∑ d, (ρ c / ρ d + 1)
  let K := 8 * Real.sqrt (1 + Q)
  let R := Real.sqrt Q
  let A := (1 + (L + K * R * L)) ^ T
  let α := S.alpha ρ
  let U := ∑ j : Fin T, normBudget (S.freeze α) T K L R j
  let Z := fun m (W : WIdx S (n m) → ℝ) => A * ∑ b ∈ range T, frozenGap S (n m) W α b
  have hpos : ∀ᶠ m in atTop, ∀ c, 0 < n m c := eventually_all.2 fun c => (hg c).eventually_gt_atTop 0
  have hop := operator_event_probability S n hpos (hQ.mono fun m hm w => hm _ _)
    fun w => tendsto_atTop_mono (fun m => Nat.le_add_right _ _) (hg (S.source w))
  have hZ : CvP (fun m => law S (n m)) Z 0 := by
    have h := CvP.finset_sum (range T) fun b hb => frozenGap_cvp S ρ hρ J hn (mem_range.1 hb)
    simpa using h.comp (fun x => A * x) (continuous_const_mul A).continuousAt
  have hR : ∀ᶠ m in atTop, ∀ k < T,
      Real.sqrt (n m (S.inputClass k)) ≤ R * Real.sqrt (n m (S.outputClass k)) := by
    filter_upwards [hpos, hQ] with m hm hmQ k _
    have hd : (0 : ℝ) < n m (S.outputClass k) := by exact_mod_cast hm _
    rw [← div_le_iff₀ (Real.sqrt_pos.2 hd), ← Real.sqrt_div (Nat.cast_nonneg _)]
    exact Real.sqrt_le_sqrt (hmQ _ _)
  have hbound : ∀ᶠ m in atTop, ∀ W ∈ operatorEvent S (n m) K,
      ∑ j ∈ range T, (vectorGap S (n m) W α j + momentGap S (n m) W α j) ≤ Z m W := by
    filter_upwards [hpos, hR] with m hm hmR W hW
    exact freeze_error_bound W α J hm (mul_nonneg (by norm_num) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _) hW hmR
  constructor
  · have hd : CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ -
        empiricalAverage S (n m) (execute (S.freeze α) (n m) W T) c ψ) 0 := by
      have hZ' := hZ.comp (fun x => 2 * |Lψ| * (1 + 2 * U + x) * x) (by fun_prop)
      simp only [add_zero, mul_zero] at hZ'
      refine cvp_zero_of_le_on hZ' hop ((hbound.and (hpos.and hR)).mono fun m hm W hW => ?_)
      obtain ⟨hb, hm, hmR⟩ := hm
      have hself : ∀ c, 1 - (n m c : ℝ) / n m c ≤ 0 := fun c => by
        rw [div_self (Nat.cast_ne_zero.2 (hm c).ne'), sub_self]
      let P : PropagationAssumptions (S.freeze α) (n m) (n m) W T K L R 0 :=
        ⟨J.freeze α, fun _ => le_rfl, hm, hself, by norm_num, hmR, hW⟩
      have hcmp := empirical_comparison S (fun _ => le_rfl) hm hm (execute S (n m) W T)
        (execute (S.freeze α) (n m) W T) c ψ hψ (hself c) (by norm_num)
      have hU : ∑ j, historySize S (n m) (execute (S.freeze α) (n m) W T) j ≤ U := sum_le_sum fun j _ => by
        refine le_of_eq_of_le ?_ (execution_norm_bound (S.freeze α) P j.isLt)
        simp only [historySize, execute_at (S.freeze α) (n m) W j]
        rfl
      have hE : ∑ j, error S (n m) (n m) (execute S (n m) W T) (execute (S.freeze α) (n m) W T) j ≤ Z m W := by
        simp only [error_eq_vectorGap, Fin.sum_univ_eq_sum_range (vectorGap S (n m) W α)]
        exact (sum_le_sum fun j _ => le_add_of_nonneg_right (abs_nonneg _)).trans (hb W hW)
      have hE0 : 0 ≤ ∑ j, error S (n m) (n m) (execute S (n m) W T) (execute (S.freeze α) (n m) W T) j :=
        sum_nonneg fun j _ => by
          rw [error_eq_vectorGap]
          exact vectorGap_nonneg W α j
      have hU0 : 0 ≤ ∑ j, historySize S (n m) (execute (S.freeze α) (n m) W T) j :=
        sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
      simp only [mul_zero, zero_mul, add_zero] at hcmp
      have h1 : 1 + 2 * ∑ j, historySize S (n m) (execute (S.freeze α) (n m) W T) j +
          ∑ j, error S (n m) (n m) (execute S (n m) W T) (execute (S.freeze α) (n m) W T) j ≤
          1 + 2 * U + Z m W := by linarith
      exact hcmp.trans (mul_le_mul (mul_le_mul_of_nonneg_left h1 (by positivity)) hE hE0
        (mul_nonneg (by positivity) (by linarith)))
    have hF := netsor_master_vardim_real_deg1_test (S.freeze α) ρ hρ (J.freeze α) c ψ hψ n hn
    exact ((hd.add hF).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)
  · intro b hb
    have hd : CvP (fun m => law S (n m)) (fun m W => moments S (n m) (execute S (n m) W T) b - α b) 0 := by
      refine cvp_zero_of_le_on hZ hop (hbound.mono fun m hm W hW => ?_)
      rw [moments_execute S (n m) W hb.le]
      refine le_trans ?_ (hm W hW)
      exact (le_add_of_nonneg_left (vectorGap_nonneg W α b)).trans
        (single_le_sum (f := fun j => vectorGap S (n m) W α j + momentGap S (n m) W α j)
          (fun j _ => add_nonneg (vectorGap_nonneg W α j) (abs_nonneg _)) (mem_range.2 hb))
    exact ((hd.add (CvP.const (α b))).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)

section Witness

/-- Moment feedback through a fresh matrix: A·tanh 1 twice, then Bᵀ applied to the constant vector μ_1, where
    moment 1 averages |u_0| over class true. -/
def feedbackSpec : Spec Bool where
  M := 2
  source := fun _ => false
  target := fun _ => true
  mat := fun k => if k = 2 then 1 else 0
  tr := fun k => decide (k = 2)
  σ := fun _ => 1
  φ := fun k μ _ => if h : 1 < k then μ ⟨1, h⟩ else Real.tanh 1
  ψ := fun _ _ u => ∑ j, |u j|
  momentClass := fun _ => true

private theorem feedbackSpec_jointLipschitz (T : ℕ) : JointLipschitzProgram feedbackSpec T 1 := by
  refine ⟨zero_le_one, fun k _ μ μ' u v => ?_, fun b _ μ μ' u v => ?_⟩
  · have hu := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
    have hμ := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b - μ' b)
    simp only [feedbackSpec, one_mul]
    split_ifs with h
    · linarith [single_le_sum (f := fun b => |μ b - μ' b|) (fun b _ => abs_nonneg _) (mem_univ ⟨1, h⟩)]
    · rw [sub_self, abs_zero]
      linarith
  · have h := (abs_sum_le_sum_abs _ _).trans
      (sum_le_sum fun j (_ : j ∈ univ) => abs_abs_sub_abs_le_abs_sub (u j) (v j))
    simp only [feedbackSpec, ← sum_sub_distrib]
    linarith [sum_nonneg fun t (_ : t ∈ univ) => abs_nonneg (μ t - μ' t)]

/-- Up to instruction 0 the frozen `feedbackSpec` runs the stage recursion of `tanhSpec`. -/
private theorem feedbackSpec_stage_one (ρ : Bool → ℝ) (β : ℕ → ℝ) :
    (feedbackSpec.freeze β).stage ρ 1 = tanhSpec.stage ρ 1 := by
  simp only [Spec.stage, Stage.step]
  congr 1
  · funext i j
    by_cases h : (i = 0 ∧ j ≤ 0) ∨ (j = 0 ∧ i ≤ 0)
    · obtain ⟨rfl, rfl⟩ : i = 0 ∧ j = 0 := by omega
      simp [Stage.input, Spec.rowInput, Spec.freeze, Spec.sameClass, Spec.hatScale, Spec.inputClass, feedbackSpec,
        tanhSpec]
    · simp only [h, ite_false]

/-- α_1 = E|H| for H ~ N(0, tanh² 1), at every positive ratio. -/
private theorem feedbackSpec_alpha_one (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    feedbackSpec.alpha ρ 1 = ∫ x, |x| ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal := by
  rw [Spec.alpha.eq_1, ← tanh_expect_one ρ hρ _ continuous_abs, Spec.realLimit, Stage.expect,
    feedbackSpec_stage_one]
  congr 1
  funext h
  unfold Spec.realRow
  rw [feedbackSpec_stage_one]
  simp [Spec.row, Spec.freeze, feedbackSpec, Spec.outputClass]
  rfl

/-- Z_2 has no correction (B has no reverse use) and hat variance (ρ_true / ρ_false) α_1², so its class-false
    energy limit is that variance. -/
private theorem feedbackSpec_energy_limit (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    (feedbackSpec.freeze (feedbackSpec.alpha ρ)).realLimit (T := 3) ρ false (fun u => u 2 * u 2) =
      ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2 := by
  set S := feedbackSpec.freeze (feedbackSpec.alpha ρ)
  have hcoef : (S.stage ρ 2).coefVec S ρ 2 = 0 := by
    have hb : (S.stage ρ 2).cross S 2 = 0 := funext fun i => by
      fin_cases i
      all_goals simp [Stage.cross, Spec.reverse, S, Spec.freeze, feedbackSpec]
    rw [Stage.coefVec, hb, Matrix.mulVec_zero, smul_zero]
  have hrow : ∀ h : EuclideanSpace ℝ (Fin 3), S.realRow ρ 3 false h 2 = h 2 := fun h => by
    have ho : S.outputClass (2 : Fin 3) = false := by simp [Spec.outputClass, S, Spec.freeze, feedbackSpec]
    simp only [Spec.realRow, ho, ↓reduceIte]
    change S.row _ _ 3 (Fin.last 2) = _
    rw [Spec.row, Fin.snoc_last]
    simp [Spec.stage_succ_coef, hcoef, padHats]
  have hcov : (S.stage ρ 3).hatCov 3 2 2 = ρ true / ρ false * feedbackSpec.alpha ρ 1 ^ 2 := by
    change (S.stage ρ (2 + 1)).cov 2 2 = _
    rw [S.stage_succ_cov_new ρ 2 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Stage.expect, Stage.input, Spec.rowInput, Spec.sameClass, Spec.hatScale, Spec.inputClass, S, Spec.freeze,
      feedbackSpec, sq]
  have hmp := measurePreserving_eval_multivariateGaussian (μ := 0) (i := 2)
    (S.stage_posSemidef ρ ((feedbackSpec_jointLipschitz 3).freeze _) hρ (k := 3) le_rfl)
  have hm := integral_map (μ := multivariateGaussian 0 ((S.stage ρ 3).hatCov 3)) hmp.measurable.aemeasurable
    (f := fun x : ℝ => x * x) (by fun_prop : Continuous fun x : ℝ => x * x).aestronglyMeasurable
  have hv := variance_id_gaussianReal (μ := 0) (v := ((S.stage ρ 3).hatCov 3 2 2).toNNReal)
  rw [variance_eq_integral measurable_id.aemeasurable] at hv
  simp only [hmp.map_eq, WithLp.ofLp_zero, Pi.zero_apply] at hm
  have hnn : 0 ≤ (S.stage ρ 3).hatCov 3 2 2 := by
    rw [hcov]
    exact mul_nonneg (div_pos (hρ true) (hρ false)).le (sq_nonneg _)
  simp only [Spec.realLimit, hrow]
  rw [← hcov, ← hm]
  simpa [Real.coe_toNNReal _ hnn, integral_id_gaussianReal, sq] using hv

/-- **Moment feedback at real ratios.** At ratios (√2, 1) input 2 of `feedbackSpec` is moment 1 alone (the class
    average of |Z_0|) and is multiplied by a fresh Bᵀ: the class-false energy of Z_2 converges in probability to
    (ρ_true / ρ_false) α_1² = (E|H|)² / √2 > 0, H ~ N(0, tanh² 1). -/
theorem moment_feedback_real_ratio_instance (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (tanhRatio c))) :
    CvP (fun m => law feedbackSpec (n m))
      (fun m W => empiricalAverage feedbackSpec (n m) (execute feedbackSpec (n m) W 3) false fun u => u 2 ^ 2)
      ((∫ x, |x| ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal) ^ 2 / Real.sqrt 2) ∧
      0 < (∫ x, |x| ∂gaussianReal 0 (Real.tanh 1 ^ 2).toNNReal) ^ 2 / Real.sqrt 2 := by
  have hpos := integral_pos_of_ne_zero abs_nonneg ((memLp_id_gaussianReal 1).integrable le_rfl).abs
    fun x hx => abs_ne_zero.2 hx
  refine ⟨?_, by positivity⟩
  have h := (netsor_plus_master_vardim_real_lipschitz feedbackSpec tanhRatio tanhRatio_pos
    (feedbackSpec_jointLipschitz 3) false _ (pseudoLipschitz_mul_coord 2 2) n hn).1
  rw [feedbackSpec_energy_limit tanhRatio tanhRatio_pos, feedbackSpec_alpha_one tanhRatio tanhRatio_pos] at h
  simp_rw [sq]
  convert h using 1
  simp [tanhRatio, sq, div_eq_inv_mul]

end Witness

#print axioms JointLipschitzProgram.freeze
#print axioms JointLipschitzProgram.moment_frozen
#print axioms moments_congr
#print axioms moments_execute
#print axioms execute_freeze_congr
#print axioms average_gap
#print axioms freeze_error_bound
#print axioms widths_of_ratio
#print axioms frozenGap_cvp
#print axioms netsor_plus_master_vardim_real_lipschitz
#print axioms error_eq_vectorGap
#print axioms moment_feedback_real_ratio_instance

end TensorEngine.VardimReal
