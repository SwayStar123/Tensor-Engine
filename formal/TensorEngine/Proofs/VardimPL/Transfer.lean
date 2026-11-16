/- P71 §5, Lemma 11: pseudo-Lipschitz transfer in empirical norms between the executed program and the program
   frozen at deterministic scalars α (`Spec.freeze`). The frozen program of a jointly pseudo-Lipschitz feedback
   program is moment free and pseudo-Lipschitz; a jointly pseudo-Lipschitz map's empirical gap between the two
   executions is bounded, by Cauchy–Schwarz in place of Hölder, by the growth budgets of both executions times the
   empirical moments of the scalar and vector gaps. -/
import TensorEngine.Proofs.Limits.PLMono
import TensorEngine.Proofs.VardimPL.Moments
import TensorEngine.Proofs.VardimReal.Plus

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

/-- The sup norm of a joint argument is at most the sum of the parts' sup norms. -/
theorem norm_append_le {a : ℕ} (μ u : Fin a → ℝ) : ‖(Fin.append μ u : Fin (a + a) → ℝ)‖ ≤ ‖μ‖ + ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  induction i using Fin.addCases with
  | left b =>
    rw [Fin.append_left]
    exact (norm_le_pi_norm μ b).trans (le_add_of_nonneg_right (norm_nonneg u))
  | right c =>
    rw [Fin.append_right]
    exact (norm_le_pi_norm u c).trans (le_add_of_nonneg_left (norm_nonneg μ))

/-- Joint arguments subtract part by part. -/
theorem append_sub_append {a : ℕ} (μ μ' u u' : Fin a → ℝ) :
    (Fin.append μ u : Fin (a + a) → ℝ) - Fin.append μ' u' = Fin.append (μ - μ') (u - u') := by
  funext i
  induction i using Fin.addCases with
  | left b => simp only [Pi.sub_apply, Fin.append_left]
  | right c => simp only [Pi.sub_apply, Fin.append_right]

/-- A pseudo-Lipschitz map of the history part of a joint argument is jointly pseudo-Lipschitz. -/
theorem pseudoLipschitz_comp_natAdd {a : ℕ} {g : (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : Limits.PseudoLipschitz g L p) (hL : 0 ≤ L) :
    Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ => g fun c => v (Fin.natAdd a c)) L p := fun v v' => by
  have hu : ∀ w : Fin (a + a) → ℝ, ‖fun c => w (Fin.natAdd a c)‖ ≤ ‖w‖ := fun w =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun c => norm_le_pi_norm w _
  refine (hg _ _).trans ?_
  gcongr
  · exact hu v
  · exact hu v'
  · exact hu (v - v')

/-- Frozen at `μ`, a jointly pseudo-Lipschitz map is pseudo-Lipschitz in the history, constant `L (1 + 2 Σ|μ|)^p`. -/
theorem pseudoLipschitz_freeze {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
      f (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) L p) (hL : 0 ≤ L) (μ : Fin a → ℝ) :
    Limits.PseudoLipschitz (f μ) (L * (1 + 2 * ∑ b, |μ b|) ^ p) p := fun u v => by
  have h := hf (Fin.append μ u) (Fin.append μ v)
  simp only [Fin.append_left, Fin.append_right, append_sub_append, sub_self] at h
  have hd : ‖(Fin.append 0 (u - v) : Fin (a + a) → ℝ)‖ ≤ ‖u - v‖ :=
    (norm_append_le 0 (u - v)).trans_eq (by rw [norm_zero, zero_add])
  have hμ := Limits.pi_norm_le_sum_abs μ
  have hw : 1 + ‖(Fin.append μ u : Fin (a + a) → ℝ)‖ + ‖(Fin.append μ v : Fin (a + a) → ℝ)‖ ≤
      (1 + 2 * ∑ b, |μ b|) * (1 + ‖u‖ + ‖v‖) := by
    nlinarith [norm_append_le μ u, norm_append_le μ v, norm_nonneg u, norm_nonneg v, norm_nonneg μ,
      mul_nonneg (norm_nonneg μ) (add_nonneg (norm_nonneg u) (norm_nonneg v))]
  calc |f μ u - f μ v| ≤ _ := h
    _ ≤ L * ((1 + 2 * ∑ b, |μ b|) * (1 + ‖u‖ + ‖v‖)) ^ p * ‖u - v‖ := by gcongr
    _ = _ := by
      rw [mul_pow]
      ring

/-- Two averages differ by at most the average absolute gap. -/
theorem abs_avg_sub_avg_le {N : ℕ} (u v : Fin N → ℝ) :
    |(∑ i, u i) / N - (∑ i, v i) / N| ≤ (∑ i, |u i - v i| ^ 1) / N := by
  rw [← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast]
  simp only [pow_one]
  exact div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) (Nat.cast_nonneg _)

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

/-- The constant of the program frozen at `α`: `L (1 + 2 Σ_{b<T} |α_b|)^p`. -/
def freezeConst (L : ℝ) (p T : ℕ) (α : ℕ → ℝ) : ℝ := L * (1 + 2 * ∑ b ∈ range T, |α b|) ^ p

omit [DecidableEq C] in
/-- Frozen at any `α`, a jointly pseudo-Lipschitz feedback program is a moment-free pseudo-Lipschitz program. -/
theorem FeedbackPLProgram.freeze_pl (P : FeedbackPLProgram S T L p) (α : ℕ → ℝ) :
    PLProgram (S.freeze α) T (freezeConst L p T α) p := by
  have hL := P.L_nonneg
  refine ⟨by unfold freezeConst; positivity, fun _ _ _ _ _ => rfl, fun k hk => ?_⟩
  have hs : ∑ b : Fin k, |α b| ≤ ∑ b ∈ range T, |α b| := by
    rw [Fin.sum_univ_eq_sum_range (fun b => |α b|) k]
    exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 hk.le) fun _ _ _ => abs_nonneg _
  refine Limits.PseudoLipschitz.mono
    (pseudoLipschitz_freeze (f := fun μ u => S.σ k * S.φ k μ u) (P.input_pl k hk) hL fun b => α b) ?_ le_rfl
  rw [abs_of_nonneg (by positivity)]
  unfold freezeConst
  gcongr

omit [DecidableEq C] in
/-- Frozen at any `α`, a jointly pseudo-Lipschitz feedback program keeps joint pseudo-Lipschitz feedback. -/
theorem FeedbackPLProgram.freeze (P : FeedbackPLProgram S T L p) (α : ℕ → ℝ) :
    FeedbackPLProgram (S.freeze α) T (freezeConst L p T α) p := by
  have hF := P.freeze_pl α
  have h1 : 1 ≤ (1 + 2 * ∑ b ∈ range T, |α b|) ^ p :=
    one_le_pow₀ (by linarith [sum_nonneg fun b (_ : b ∈ range T) => abs_nonneg (α b)])
  refine ⟨hF.L_nonneg, fun k hk => pseudoLipschitz_comp_natAdd (hF.pl k hk) hF.L_nonneg, fun b hb =>
    Limits.PseudoLipschitz.mono (P.moment_pl b hb) ?_ le_rfl⟩
  rw [abs_of_nonneg P.L_nonneg]
  exact le_mul_of_one_le_right P.L_nonneg h1

/-- A `MomentFeedback` map is jointly pseudo-Lipschitz of degree 1, constant `2 L k (1 + 2k)`. -/
theorem MomentFeedback.toPL {k : ℕ} {g : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} (h : MomentFeedback g L)
    (hL : 0 ≤ L) : Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
      g (fun b => v (Fin.castAdd k b)) (fun c => v (Fin.natAdd k c))) (2 * L * k * (1 + 2 * k)) 1 := fun v v' => by
  have hs : ∀ (e : Fin k → Fin (k + k)) (w : Fin (k + k) → ℝ), ∑ j, |w (e j)| ≤ k * ‖w‖ := fun e w => by
    simpa using Limits.sum_abs_comp_le e w 0
  have h1 := hs (Fin.castAdd k) v
  have h2 := hs (Fin.castAdd k) v'
  have h3 := hs (Fin.natAdd k) v
  have h4 := hs (Fin.natAdd k) v'
  have h5 := Limits.sum_abs_comp_le (Fin.castAdd k) v v'
  have h6 := Limits.sum_abs_comp_le (Fin.natAdd k) v v'
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have hw : 1 + ∑ t, |v (Fin.castAdd k t)| + ∑ t, |v' (Fin.castAdd k t)| + ∑ j, |v (Fin.natAdd k j)| +
      ∑ j, |v' (Fin.natAdd k j)| ≤ (1 + 2 * k) * (1 + ‖v‖ + ‖v'‖) := by
    nlinarith [norm_nonneg v, norm_nonneg v', mul_nonneg hk (norm_nonneg v), mul_nonneg hk (norm_nonneg v')]
  have hd : 0 ≤ ∑ t, |v (Fin.castAdd k t) - v' (Fin.castAdd k t)| + ∑ j, |v (Fin.natAdd k j) - v' (Fin.natAdd k j)| :=
    by positivity
  calc _ ≤ _ := h _ _ _ _
    _ ≤ L * ((1 + 2 * k) * (1 + ‖v‖ + ‖v'‖)) * (2 * k * ‖v - v'‖) := by
      gcongr
      linarith
    _ = _ := by ring

/-- An `InputFeedback` map is a `MomentFeedback` map with the same constant. -/
theorem InputFeedback.momentFeedback {k : ℕ} {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} (h : InputFeedback f L)
    (hL : 0 ≤ L) : MomentFeedback f L := fun μ μ' u v => by
  have h1 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b)
  have h2 := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ' b)
  have h3 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j)
  have h4 := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (v j)
  have hd := sum_nonneg fun j (_ : j ∈ univ) => abs_nonneg (u j - v j)
  have hm := sum_nonneg fun b (_ : b ∈ univ) => abs_nonneg (μ b - μ' b)
  refine (h μ μ' u v).trans ?_
  nlinarith [mul_nonneg hL (mul_nonneg (add_nonneg h3 h4) hd), mul_nonneg hL (mul_nonneg h3 hm),
    mul_nonneg hL (mul_nonneg (add_nonneg (add_nonneg h1 h2) h4) hd)]

omit [DecidableEq C] in
/-- The ℓ¹ feedback class is jointly pseudo-Lipschitz of degree 1, constant `2 L T (1 + 2T)`. -/
theorem FeedbackProgram.toPL (J : FeedbackProgram S T L) : FeedbackPLProgram S T (2 * L * T * (1 + 2 * T)) 1 := by
  have hL := J.L_nonneg
  have hmono : ∀ k < T, |2 * L * k * (1 + 2 * k)| ≤ 2 * L * T * (1 + 2 * T) := fun k hk => by
    have hk : (k : ℝ) ≤ T := by exact_mod_cast hk.le
    rw [abs_of_nonneg (by positivity)]
    gcongr
  exact ⟨by positivity, fun k hk => Limits.PseudoLipschitz.mono
      (((J.input k hk).momentFeedback hL).toPL hL) (hmono k hk) le_rfl,
    fun b hb => Limits.PseudoLipschitz.mono ((J.moment b hb).toPL hL) (hmono b hb) le_rfl⟩

/-- P71 Lemma 11 on one class, with Cauchy–Schwarz in place of Hölder: the squared empirical `q`-th moment of a jointly
    pseudo-Lipschitz map's gap is at most `L^{2q}` times the empirical `2pq`-th moment of the growth weight times
    the empirical `2q`-th moment of the joint gap. -/
theorem avg_transfer_sq_le {a n : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
      f (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) L p)
    (μ α : Fin a → ℝ) (h h' : Fin n → Fin a → ℝ) (q : ℕ) :
    ((∑ i, |f μ (h i) - f α (h' i)| ^ q) / n) ^ 2 ≤
      L ^ (2 * q) * ((∑ i, (1 + ‖(Fin.append μ (h i) : Fin (a + a) → ℝ)‖ +
        ‖(Fin.append α (h' i) : Fin (a + a) → ℝ)‖) ^ (2 * p * q)) / n) *
      ((∑ i, ‖(Fin.append μ (h i) : Fin (a + a) → ℝ) - Fin.append α (h' i)‖ ^ (2 * q)) / n) := by
  set V := fun i => 1 + ‖(Fin.append μ (h i) : Fin (a + a) → ℝ)‖ + ‖(Fin.append α (h' i) : Fin (a + a) → ℝ)‖
  set e := fun i => ‖(Fin.append μ (h i) : Fin (a + a) → ℝ) - Fin.append α (h' i)‖
  have hpt : ∀ i, |f μ (h i) - f α (h' i)| ^ q ≤ L ^ q * V i ^ (p * q) * e i ^ q := fun i => by
    have h1 := hf (Fin.append μ (h i)) (Fin.append α (h' i))
    simp only [Fin.append_left, Fin.append_right] at h1
    calc |f μ (h i) - f α (h' i)| ^ q ≤ (L * V i ^ p * e i) ^ q := pow_le_pow_left₀ (abs_nonneg _) h1 q
      _ = _ := by rw [mul_pow, mul_pow, ← pow_mul]
  have hV : ∑ i, (L ^ q * V i ^ (p * q)) ^ 2 = L ^ (2 * q) * ∑ i, V i ^ (2 * p * q) := by
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  have he : ∑ i, (e i ^ q) ^ 2 = ∑ i, e i ^ (2 * q) := sum_congr rfl fun i _ => by ring
  calc ((∑ i, |f μ (h i) - f α (h' i)| ^ q) / n) ^ 2 = (∑ i, |f μ (h i) - f α (h' i)| ^ q) ^ 2 / (n : ℝ) ^ 2 :=
        div_pow _ _ _
    _ ≤ (∑ i, L ^ q * V i ^ (p * q) * e i ^ q) ^ 2 / (n : ℝ) ^ 2 := by
        gcongr with i
        exact hpt i
    _ ≤ (∑ i, (L ^ q * V i ^ (p * q)) ^ 2) * (∑ i, (e i ^ q) ^ 2) / (n : ℝ) ^ 2 := by
        gcongr
        exact sum_mul_sq_le_sq_mul_sq _ _ _
    _ = _ := by
        rw [hV, he]
        ring

variable (S) in
/-- Empirical `q`-th absolute moment of the gap between instruction `k`'s executed and frozen vectors. -/
def gapMoment (N : C → ℕ) (W : WIdx S N → ℝ) (α : ℕ → ℝ) (k q : ℕ) : ℝ :=
  (∑ i : Fin (N (S.outputClass k)), |outVec S N W k i - outVec (S.freeze α) N W k i| ^ q) / N (S.outputClass k)

theorem gapMoment_nonneg (N : C → ℕ) (W : WIdx S N → ℝ) (α : ℕ → ℝ) (k q : ℕ) : 0 ≤ gapMoment S N W α k q := by
  unfold gapMoment
  positivity

/-- A history column's gap `m`-th power sum is `n · gapMoment` in a matching class, else zero. -/
theorem history_gap_moment (N : C → ℕ) (W : WIdx S N → ℝ) (α : ℕ → ℝ) {j : ℕ} {c : C} (hn : 0 < N c) (l : Fin j)
    {m : ℕ} (hm : m ≠ 0) :
    ∑ i : Fin (N c), |history S c (execute S N W j) i l - history S c (execute (S.freeze α) N W j) i l| ^ m =
      N c * if S.outputClass l = c then gapMoment S N W α l m else 0 := by
  by_cases hc : S.outputClass l = c
  · have key : ∀ a b : C, a = b → 0 < N b → ∀ F : ℕ → ℝ,
        ∑ i : Fin (N b), F i = (N b : ℝ) * ((∑ i : Fin (N a), F i) / N b) := by
      rintro a b rfl hb F
      field_simp
    simp only [history, hc, ite_true, gapMoment, outVec, nextE, PiLp.toLp_apply]
    rw [execute_at S N W l, execute_at (S.freeze α) N W l]
    exact key _ _ hc hn fun n =>
      |next S N W (execute S N W l) n - next (S.freeze α) N W (execute (S.freeze α) N W l) n| ^ m
  · simp [history, hc, hm]

/-- `(xyz)^r ≤ x^r (y^{2r+1} + z^{2r+1})` for `x ≥ 0` and `y, z ≥ 1`. -/
private theorem mul_three_pow_le {x y z : ℝ} (hx : 0 ≤ x) (hy : 1 ≤ y) (hz : 1 ≤ z) (r : ℕ) :
    (x * y * z) ^ r ≤ x ^ r * (y ^ (2 * r + 1) + z ^ (2 * r + 1)) := by
  have h1 : y ^ (2 * r) ≤ y ^ (2 * r + 1) := pow_le_pow_right₀ hy (Nat.le_succ _)
  have h2 : z ^ (2 * r) ≤ z ^ (2 * r + 1) := pow_le_pow_right₀ hz (Nat.le_succ _)
  have hyz : y ^ r * z ^ r ≤ y ^ (2 * r) + z ^ (2 * r) := by
    rw [pow_mul', pow_mul']
    nlinarith [sq_nonneg (y ^ r - z ^ r), pow_nonneg (zero_le_one.trans hy) r, pow_nonneg (zero_le_one.trans hz) r]
  rw [mul_pow, mul_pow, mul_assoc]
  exact mul_le_mul_of_nonneg_left (hyz.trans (by linarith)) (pow_nonneg hx r)

variable (S) in
/-- The class-`c` empirical `q`-th moment of the gap of a map `f` read by instruction `j`: executed (moments,
    history) against frozen (α, history). -/
def rowGap (N : C → ℕ) (W : WIdx S N → ℝ) (α : ℕ → ℝ) (j : ℕ) (c : C)
    (f : (Fin j → ℝ) → (Fin j → ℝ) → ℝ) (q : ℕ) : ℝ :=
  (∑ i : Fin (N c), |f (fun b => outMoment S N W b) (history S c (execute S N W j) i) -
    f (fun b => α b) (history S c (execute (S.freeze α) N W j) i)| ^ q) / N c

variable (S) in
/-- The scalar and vector gaps read by instruction `j` from class `c`, at order `m`. -/
def readGap (N : C → ℕ) (W : WIdx S N → ℝ) (α : ℕ → ℝ) (j : ℕ) (c : C) (m : ℕ) : ℝ :=
  ∑ b : Fin j, |outMoment S N W b - α b| ^ m + ∑ l : Fin j, if S.outputClass l = c then gapMoment S N W α l m else 0

theorem readGap_nonneg (N : C → ℕ) (W : WIdx S N → ℝ) (α : ℕ → ℝ) (j : ℕ) (c : C) (m : ℕ) :
    0 ≤ readGap S N W α j c m :=
  add_nonneg (sum_nonneg fun _ _ => by positivity) (sum_nonneg fun l _ => by
    split_ifs
    · exact gapMoment_nonneg N W α l m
    · exact le_rfl)

/-- P71 Lemma 11 on the shipped evaluator (5.1), squared: a jointly pseudo-Lipschitz map's class-`c` gap between the
    executed and frozen programs is bounded by both executions' growth budgets times the scalar and vector gaps it
    reads. -/
theorem rowGap_sq_le {j : ℕ} {f : (Fin j → ℝ) → (Fin j → ℝ) → ℝ}
    (hf : Limits.PseudoLipschitz (fun v : Fin (j + j) → ℝ =>
      f (fun b => v (Fin.castAdd j b)) (fun c => v (Fin.natAdd j c))) L p) (N : C → ℕ)
    (W : WIdx S N → ℝ) (α : ℕ → ℝ) {c : C} (hn : 0 < N c) {q : ℕ} (hq : 1 ≤ q) :
    rowGap S N W α j c f q ^ 2 ≤
      L ^ (2 * q) * (1 + ∑ b : Fin j, |α b|) ^ (2 * p * q) * (((j + j : ℕ) : ℝ) ^ (2 * q - 1) *
        (defectBudget S N W j c (2 * (2 * p * q) + 1) +
          defectBudget (S.freeze α) N W j c (2 * (2 * p * q) + 1))) * readGap S N W α j c (2 * q) := by
  set μ := fun b : Fin j => outMoment S N W b
  set μF := fun b : Fin j => outMoment (S.freeze α) N W b
  set a := fun b : Fin j => α b
  set h := fun i : Fin (N c) => history S c (execute S N W j) i
  set h' := fun i : Fin (N c) => history S c (execute (S.freeze α) N W j) i
  set A := ∑ b, |a b|
  set r := 2 * p * q
  set m := 2 * r + 1
  have hn' : (0 : ℝ) < N c := by exact_mod_cast hn
  have hA : 0 ≤ A := sum_nonneg fun _ _ => abs_nonneg _
  -- the growth weight against both executions' budgets
  have hV : (∑ i, (1 + ‖(Fin.append μ (h i) : Fin (j + j) → ℝ)‖ + ‖(Fin.append a (h' i) : Fin (j + j) → ℝ)‖) ^ r)
      / N c ≤ (1 + A) ^ r * (defectBudget S N W j c m + defectBudget (S.freeze α) N W j c m) := by
    have hpt : ∀ i, (1 + ‖(Fin.append μ (h i) : Fin (j + j) → ℝ)‖ + ‖(Fin.append a (h' i) : Fin (j + j) → ℝ)‖) ^ r ≤
        (1 + A) ^ r * ((1 + (∑ b, |μ b| + ∑ l, |h i l|)) ^ m + (1 + (∑ b, |μF b| + ∑ l, |h' i l|)) ^ m) := by
      intro i
      have hx : ‖(Fin.append μ (h i) : Fin (j + j) → ℝ)‖ ≤ ∑ b, |μ b| + ∑ l, |h i l| :=
        (Limits.pi_norm_le_sum_abs _).trans_eq (sum_abs_append _ _)
      have hy : ‖(Fin.append a (h' i) : Fin (j + j) → ℝ)‖ ≤ A + ∑ l, |h' i l| :=
        (Limits.pi_norm_le_sum_abs _).trans_eq (sum_abs_append _ _)
      have hX : 0 ≤ ∑ b, |μ b| + ∑ l, |h i l| := by positivity
      have hF : 0 ≤ ∑ b, |μF b| := by positivity
      have hY : 0 ≤ ∑ l, |h' i l| := by positivity
      refine (pow_le_pow_left₀ (by positivity) ?_ r).trans
        (mul_three_pow_le (by linarith) (le_add_of_nonneg_right hX) (le_add_of_nonneg_right (add_nonneg hF hY)) r)
      nlinarith [mul_nonneg hA hX, mul_nonneg hA hY, mul_nonneg hA hF, mul_nonneg hX hY, mul_nonneg hX hF,
        mul_nonneg (mul_nonneg hA hX) (add_nonneg hF hY)]
    have hS := avg_one_add_pow_le N W (j := j) hn (show 1 ≤ m by omega)
    have hF := avg_one_add_pow_le (S := S.freeze α) N W (j := j) hn (show 1 ≤ m by omega)
    refine (div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hn'.le).trans ?_
    rw [← mul_sum, mul_div_assoc, sum_add_distrib, add_div]
    exact mul_le_mul_of_nonneg_left (add_le_add hS hF) (by positivity)
  -- the joint gap against the read gaps
  have he : (∑ i, ‖(Fin.append μ (h i) : Fin (j + j) → ℝ) - Fin.append a (h' i)‖ ^ (2 * q)) / N c ≤
      ((j + j : ℕ) : ℝ) ^ (2 * q - 1) * readGap S N W α j c (2 * q) := by
    have hpt : ∀ i, ‖(Fin.append μ (h i) : Fin (j + j) → ℝ) - Fin.append a (h' i)‖ ^ (2 * q) ≤
        ((j + j : ℕ) : ℝ) ^ (2 * q - 1) *
          (∑ b, |μ b - a b| ^ (2 * q) + ∑ l, |h i l - h' i l| ^ (2 * q)) := fun i => by
      rw [append_sub_append]
      have hJ := pow_sum_le_card_mul_sum_pow (s := univ)
        (f := fun v => |(Fin.append (μ - a) (h i - h' i) : Fin (j + j) → ℝ) v|) (fun _ _ => abs_nonneg _)
        (2 * q - 1)
      rw [Nat.sub_add_cancel (by omega), card_univ, Fintype.card_fin] at hJ
      simp only [Fin.sum_univ_add, Fin.append_left, Fin.append_right, Pi.sub_apply] at hJ
      refine (pow_le_pow_left₀ (norm_nonneg _) (Limits.pi_norm_le_sum_abs _) _).trans ?_
      simpa only [Fin.sum_univ_add, Fin.append_left, Fin.append_right, Pi.sub_apply] using hJ
    have hcol : ∀ l : Fin j, (∑ i, |h i l - h' i l| ^ (2 * q)) / N c =
        if S.outputClass l = c then gapMoment S N W α l (2 * q) else 0 := fun l => by
      rw [history_gap_moment N W α hn l (by omega), mul_div_cancel_left₀ _ hn'.ne']
    refine (div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hn'.le).trans_eq ?_
    rw [← mul_sum, mul_div_assoc, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sum_comm,
      add_div, mul_div_cancel_left₀ _ hn'.ne', sum_div]
    simp only [readGap, hcol]
    rfl
  have h0 := avg_transfer_sq_le hf μ a h h' q
  have hV0 : 0 ≤ (∑ i, (1 + ‖(Fin.append μ (h i) : Fin (j + j) → ℝ)‖ +
      ‖(Fin.append a (h' i) : Fin (j + j) → ℝ)‖) ^ r) / N c := by positivity
  calc rowGap S N W α j c f q ^ 2 ≤ _ := h0
    _ ≤ L ^ (2 * q) * ((1 + A) ^ r * (defectBudget S N W j c m + defectBudget (S.freeze α) N W j c m)) *
        (((j + j : ℕ) : ℝ) ^ (2 * q - 1) * readGap S N W α j c (2 * q)) := by
      have hL2 : 0 ≤ L ^ (2 * q) := by
        rw [pow_mul]
        positivity
      exact mul_le_mul (mul_le_mul_of_nonneg_left hV hL2) he (by positivity) (mul_nonneg hL2 (hV0.trans hV))
    _ = _ := by ring

#print axioms pseudoLipschitz_freeze
#print axioms FeedbackPLProgram.freeze_pl
#print axioms FeedbackPLProgram.freeze
#print axioms FeedbackProgram.toPL
#print axioms avg_transfer_sq_le
#print axioms history_gap_moment
#print axioms rowGap_sq_le
#print axioms abs_avg_sub_avg_le

end TensorEngine.VardimReal
