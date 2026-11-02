/- NETSOR⊤+ at real width ratios, by freezing: every moment read by an input is replaced by its deterministic limit
   α_b, computed causally from the real-ratio recursion of the frozen (moment-free) program. The actual and frozen
   programs run on the same weights at the same widths; on the operator event their normalised gaps obey a causal
   linear recursion forced by the frozen moment fluctuations, which vanish by the moment-free master theorem. -/
import TensorEngine.Proofs.VardimReal.Identified

open MeasureTheory Finset Filter Topology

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

private theorem Spec.alpha_eq (ρ : C → ℝ) (b : ℕ) : S.alpha ρ b =
    (S.freeze fun t => if t < b then S.alpha ρ t else 0).realLimit ρ (S.momentClass b)
      (S.ψ b fun t : Fin b => S.alpha ρ t) := by
  rw [Spec.alpha]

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

/-- Normalised Euclidean gap between two vectors of class c. -/
def classGap (c : C) (x y : ℕ → ℝ) : ℝ :=
  ‖(WithLp.toLp 2 fun i : Fin (n c) => x i - y i)‖ / Real.sqrt (n c)

/-- Gap between the actual and the frozen vector k. -/
def vectorGap (k : ℕ) : ℝ :=
  classGap n (S.outputClass k) (next S n W (execute S n W k))
    (next (S.freeze α) n W (execute (S.freeze α) n W k))

/-- Gap between the actual moment b and α_b. -/
def momentGap (b : ℕ) : ℝ := |moments S n (execute S n W b) b - α b|

/-- Fluctuation of the frozen moment b around α_b: the forcing of the gap recursion. -/
def frozenGap (b : ℕ) : ℝ :=
  |empiricalAverage S n (execute (S.freeze α) n W b) (S.momentClass b) (S.ψ b fun t => α t) - α b|

variable {S n}

private theorem history_gap (hn : ∀ c, 0 < n c) {k : ℕ} (c : C) (j : Fin k) :
    ‖(WithLp.toLp 2 fun i : Fin (n c) =>
      history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j)‖ ≤
      Real.sqrt (n c) * vectorGap S n W α j := by
  by_cases hc : S.outputClass j = c
  · have he : (WithLp.toLp 2 fun i : Fin (n c) =>
        history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j) =
        WithLp.toLp 2 fun i : Fin (n c) =>
          next S n W (execute S n W j) i - next (S.freeze α) n W (execute (S.freeze α) n W j) i := by
      ext i
      simp only [history, hc, ite_true, execute_at S, execute_at (S.freeze α) n W j]
    rw [he, vectorGap, hc, classGap, mul_div_cancel₀ _ (Real.sqrt_pos.2 (by exact_mod_cast hn c)).ne']
  · have he : (WithLp.toLp 2 fun i : Fin (n c) =>
        history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j) = 0 := by
      ext i
      simp [history, hc]
    rw [he, norm_zero]
    exact mul_nonneg (Real.sqrt_nonneg _) (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))

/-- Same-width comparison of a Lipschitz class average along the actual and the frozen execution. -/
theorem average_gap (hn : ∀ c, 0 < n c) {k : ℕ} (c : C) (g : (Fin k → ℝ) → ℝ) {Lg : ℝ} (hLg : 0 ≤ Lg)
    (hg : ∀ u v, |g u - g v| ≤ Lg * ∑ j, |u j - v j|) :
    |empiricalAverage S n (execute S n W k) c g - empiricalAverage S n (execute (S.freeze α) n W k) c g| ≤
      Lg * ∑ j : Fin k, vectorGap S n W α j := by
  have hn' : (0 : ℝ) < n c := by exact_mod_cast hn c
  have hrow : ∀ j : Fin k, ∑ i : Fin (n c),
      |history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j| ≤
        n c * vectorGap S n W α j := by
    intro j
    let v : Vec (n c) := WithLp.toLp 2 fun i =>
      history S c (execute S n W k) i j - history S c (execute (S.freeze α) n W k) i j
    have hcs := Real.sum_mul_le_sqrt_mul_sqrt univ (fun _ => (1 : ℝ)) fun i => |v i|
    have hv : Real.sqrt (∑ i, |v i| ^ 2) = ‖v‖ := by
      simp only [EuclideanSpace.norm_eq, Real.norm_eq_abs]
    simp only [one_mul, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, hv] at hcs
    calc _ = ∑ i, |v i| := rfl
      _ ≤ Real.sqrt (n c) * ‖v‖ := hcs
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
  have hd := Real.sqrt_nonneg (n c)
  have h0 : ‖g 0‖ = M * Real.sqrt (n c) := by
    apply (sq_eq_sq₀ (norm_nonneg _) (mul_nonneg hM hd)).1
    simp [g, EuclideanSpace.real_norm_sq_eq, mul_pow, Real.sq_sqrt, mul_comm]
  have hs : ∑ j : Fin k, ‖g j.succ‖ ≤ Real.sqrt (n c) * ∑ j : Fin k, vectorGap S n W α j := by
    rw [mul_sum]
    exact sum_le_sum fun j _ => history_gap W α hn c j
  rw [Fin.sum_univ_succ, h0] at hf
  have hL := J.L_nonneg
  calc _ ≤ _ := hf
    _ ≤ L * (M * Real.sqrt (n c) + Real.sqrt (n c) * ∑ j : Fin k, vectorGap S n W α j) := by gcongr
    _ = _ := by ring

/-- Both orientations of an executed instruction are linear in the input, with one operator bound. -/
private theorem next_gap {k : ℕ} {K : ℝ} (hK0 : 0 ≤ K)
    (hK : ∀ v, ‖linearE (factor S n (S.mat k)) (matrix S W (S.mat k)) v‖ ≤ K * ‖v‖)
    (G H : Fin k → ℕ → ℝ) :
    ‖(WithLp.toLp 2 fun i : Fin (n (S.outputClass k)) => next S n W G i - next (S.freeze α) n W H i)‖ ≤
      K * ‖(WithLp.toLp 2 fun i : Fin (n (S.inputClass k)) => input S n G i - input (S.freeze α) n H i)‖ := by
  unfold Spec.outputClass Spec.inputClass
  cases ht : S.tr k
  · convert hK (WithLp.toLp 2 fun i => input S n G i - input (S.freeze α) n H i) using 1
    · congr 1
      ext i
      simp [next, ht, extend, linearE, Spec.freeze, mul_sub, sub_mul, sum_sub_distrib]
      rfl
    · rfl
  · convert transpose_operator_bound (factor S n (S.mat k)) (matrix S W (S.mat k)) hK0 hK
      (WithLp.toLp 2 fun i => input S n G i - input (S.freeze α) n H i) using 1
    · congr 1
      ext i
      simp [next, ht, extend, Spec.freeze, sub_mul, sum_sub_distrib]
      rfl
    · rfl

private theorem vector_step {T : ℕ} {L K R : ℝ} (J : JointLipschitzProgram S T L) (hn : ∀ c, 0 < n c)
    (hK0 : 0 ≤ K) (hK : W ∈ operatorEvent S n K) {k : ℕ} (hk : k < T)
    (hR : Real.sqrt (n (S.inputClass k)) ≤ R * Real.sqrt (n (S.outputClass k))) :
    vectorGap S n W α k ≤
      K * R * L * (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j) := by
  have hs : 0 ≤ ∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j :=
    add_nonneg (sum_nonneg fun b _ => abs_nonneg _)
      (sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))
  have hd : 0 < Real.sqrt (n (S.outputClass k)) := Real.sqrt_pos.2 (by exact_mod_cast hn _)
  rw [vectorGap, classGap, div_le_iff₀ hd]
  calc _ ≤ _ := next_gap W α hK0 (hK (S.mat k)) (execute S n W k) (execute (S.freeze α) n W k)
    _ ≤ K * (L * Real.sqrt (n (S.inputClass k)) *
        (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j)) :=
      mul_le_mul_of_nonneg_left (input_gap W α J hn hk) hK0
    _ ≤ K * (L * (R * Real.sqrt (n (S.outputClass k))) *
        (∑ b : Fin k, momentGap S n W α b + ∑ j : Fin k, vectorGap S n W α j)) := by
      have hL := J.L_nonneg
      gcongr
    _ = _ := by ring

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

/-- A variable dominated on events of probability → 1 by one vanishing in probability vanishes in probability. -/
theorem cvp_zero_of_le_on {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)}
    {Y Z : ∀ m, Ω m → ℝ} {G : ∀ m, Set (Ω m)} (hZ : CvP μ Z 0)
    (hG : Tendsto (fun m => μ m (G m)ᶜ) atTop (𝓝 0))
    (h : ∀ᶠ m in atTop, ∀ ω ∈ G m, |Y m ω| ≤ Z m ω) :
    CvP μ Y 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (by simpa using hG.add (hZ ε hε))
    (Eventually.of_forall fun _ => zero_le)
    (h.mono fun m hm => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
  by_cases hg : ω ∈ G m
  · right
    simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
    exact hω.trans ((hm ω hg).trans (le_abs_self _))
  · exact Or.inl hg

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
    (S.alpha_eq ρ b).symm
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

/-- **NETSOR⊤+ master theorem at real ratios (Lipschitz), by freezing.** For jointly Lipschitz inputs and moment
    maps (no rank hypothesis), an ℓ¹-Lipschitz test ψ and widths n_c(m) / m → ρ_c > 0, the class average of ψ
    converges in probability to E ψ(Z_ρ) of the program frozen at the limit scalars α, and every moment b < T
    converges in probability to α_b. -/
theorem netsor_plus_master_vardim_real_lipschitz [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    {T : ℕ} {L Lψ : ℝ} (J : JointLipschitzProgram S T L) (hLψ : 0 ≤ Lψ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c ψ) ∧
    ∀ b < T, CvP (fun m => law S (n m)) (fun m W => moments S (n m) (execute S (n m) W T) b) (S.alpha ρ b) := by
  obtain ⟨hg, hQ⟩ := widths_of_ratio hρ hn
  let Q := ∑ c, ∑ d, (ρ c / ρ d + 1)
  let K := 8 * Real.sqrt (1 + Q)
  let A := (1 + (L + K * Real.sqrt Q * L)) ^ T
  let α := S.alpha ρ
  have hpos : ∀ᶠ m in atTop, ∀ c, 0 < n m c := eventually_all.2 fun c => (hg c).eventually_gt_atTop 0
  have hop := operator_event_probability S n hpos (hQ.mono fun m hm w => hm _ _)
    fun w => tendsto_atTop_mono (fun m => Nat.le_add_right _ _) (hg (S.source w))
  have hZ : ∀ B : ℝ, CvP (fun m => law S (n m)) (fun m W => B * ∑ b ∈ range T, frozenGap S (n m) W α b) 0 := by
    intro B
    have h := CvP.finset_sum (range T) fun b hb => frozenGap_cvp S ρ hρ J hn (mem_range.1 hb)
    simpa using h.comp (fun x => B * x) (continuous_const_mul B).continuousAt
  have hbound : ∀ᶠ m in atTop, ∀ W ∈ operatorEvent S (n m) K,
      ∑ j ∈ range T, (vectorGap S (n m) W α j + momentGap S (n m) W α j) ≤
        A * ∑ b ∈ range T, frozenGap S (n m) W α b := by
    filter_upwards [hpos, hQ] with m hm hmQ W hW
    refine freeze_error_bound W α J hm (mul_nonneg (by norm_num) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _) hW
      fun k _ => ?_
    have hd : (0 : ℝ) < n m (S.outputClass k) := by exact_mod_cast hm _
    rw [← div_le_iff₀ (Real.sqrt_pos.2 hd), ← Real.sqrt_div (Nat.cast_nonneg _)]
    exact Real.sqrt_le_sqrt (hmQ _ _)
  constructor
  · have hd : CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ -
        empiricalAverage S (n m) (execute (S.freeze α) (n m) W T) c ψ) 0 := by
      refine cvp_zero_of_le_on (hZ (Lψ * A)) hop ((hbound.and hpos).mono fun m hm W hW => ?_)
      have hv : ∑ j ∈ range T, vectorGap S (n m) W α j ≤
          ∑ j ∈ range T, (vectorGap S (n m) W α j + momentGap S (n m) W α j) :=
        sum_le_sum fun j _ => le_add_of_nonneg_right (abs_nonneg _)
      have ha := average_gap W α hm.2 c ψ hLψ hψ
      rw [Fin.sum_univ_eq_sum_range (vectorGap S (n m) W α)] at ha
      rw [mul_assoc]
      exact ha.trans (mul_le_mul_of_nonneg_left (hv.trans (hm.1 W hW)) hLψ)
    have hF := netsor_master_vardim_real_deg1_test (S.freeze α) ρ hρ (J.freeze α) c ψ (pl1_of_lipschitz hLψ hψ) n hn
    exact ((hd.add hF).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)
  · intro b hb
    have hd : CvP (fun m => law S (n m)) (fun m W => moments S (n m) (execute S (n m) W T) b - α b) 0 := by
      refine cvp_zero_of_le_on (hZ A) hop (hbound.mono fun m hm W hW => ?_)
      rw [moments_execute S (n m) W hb.le]
      refine le_trans ?_ (hm W hW)
      exact (le_add_of_nonneg_left (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))).trans
        (single_le_sum (f := fun j => vectorGap S (n m) W α j + momentGap S (n m) W α j)
          (fun j _ => add_nonneg (div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)) (abs_nonneg _))
          (mem_range.2 hb))
    exact ((hd.add (CvP.const (α b))).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)

#print axioms JointLipschitzProgram.freeze
#print axioms JointLipschitzProgram.moment_frozen
#print axioms moments_congr
#print axioms moments_execute
#print axioms execute_freeze_congr
#print axioms average_gap
#print axioms freeze_error_bound
#print axioms cvp_zero_of_le_on
#print axioms widths_of_ratio
#print axioms frozenGap_cvp
#print axioms netsor_plus_master_vardim_real_lipschitz

end TensorEngine.VardimReal
