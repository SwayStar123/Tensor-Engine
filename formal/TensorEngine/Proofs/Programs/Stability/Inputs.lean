/- Stability of programs (round 3): discharging the input hypothesis `hin` of `gvars_msClose`.

   Array level (G, G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ, rows G_i; column differences → 0 in mean
   square in probability):
   * `ms_rowwise_le` / `msToZero_rowwise`: a rowwise Lipschitz input x_i = φ(G_i), |φ u − φ v| ≤ L ‖u − v‖ (sup
     norm): ms(φ(G) − φ(G')) ≤ L² Σ_s ms(G_s − G'_s), so the input difference → 0.
   * `ms_mul_le` / `msToZero_bddLip_mul`: a bounded Lipschitz factor times a coordinate, x_i = b(G_i) G_ic with
     |b| ≤ B and b L-Lipschitz (the backprop product g · act'(h)): the input difference → 0 when, in addition,
     the FIRST array's column c is empirically uniformly integrable (`EmpUI`): for every η > 0 there is R with
     P((1/n) Σ_i G_ic² 1{|G_ic| > R} ≥ η) → 0. Truncation:
     ms(x − x') ≤ 2B² ms(G_c − G'_c) + 2R²L² Σ_s ms(G_s − G'_s) + 8B² (1/n) Σ_i G_ic² 1{|G_ic| > R}.
   * `empUI_of_tendsto`: `EmpUI` from the master theorem: if for every R the averages of the cutoff
     max(G_ic² − R², 0) (pseudo-Lipschitz of degree 1, `pseudoLipschitz_cutoff`) converge in probability to c_R
     and inf_R c_R = 0; `exists_cutoff_integral_lt`: c_R = E max(Z² − R², 0) → 0 for any square-integrable Z
     (dominated convergence), which is the master theorem's limit.
   Program level (`GenX.gvarsT`):
   * `cols_restrict`: the hypothesis of `hin` (stage-K columns s < k close) gives the stage-k columns close.
   * `hin_of_split`: `hin` holds if X's input map is stable (X applied to the two programs' stage-k arrays is
     close whenever their columns are) and X' agrees with X along the second program up to an error → 0.
   * `hin_rowwise`: the non-vacuity witness: X rowwise Lipschitz (x̃^k_i = φ_k(row_i)), X' = X + error → 0. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Stability.Perturb
import TensorEngine.Proofs.Programs.Stability.Transfer

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Stab

variable {M : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-! ### Helpers -/

lemma le_of_le_mul_abs {δ c Y : ℝ} (hY : 0 ≤ Y) (h : δ ≤ c * Y) : δ / (|c| + 1) ≤ Y := by
  rw [div_le_iff₀ (by positivity)]
  have := mul_nonneg (sub_nonneg.2 (le_abs_self c)) hY
  nlinarith

/-- Domination by a finite sum of vanishing mean squares. -/
lemma msToZero_of_le_sum {K : ℕ} {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ}
    {U : Fin K → (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {c : ℝ}
    (hle : ∀ n Ws, ms (V n Ws) ≤ c * ∑ s, ms (U s n Ws)) (hU : ∀ s, MsToZero (U s) P) :
    MsToZero V P := by
  intro ε hε
  refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ ms (V n Ws)) => ?_)
    (sum_msToZero hU (ε / (|c| + 1)) (by positivity))
  show ε / (|c| + 1) ≤ ∑ s, ms (U s n Ws)
  exact le_of_le_mul_abs (sum_nonneg fun s _ => ms_nonneg _) (hw.trans (hle n Ws))

/-! ### Rowwise Lipschitz inputs -/

lemma ms_rowwise_le {n k : ℕ} (φ : (Fin k → ℝ) → ℝ) {L : ℝ} (hφ : ∀ u v, |φ u - φ v| ≤ L * ‖u - v‖)
    (G G' : Fin n → Fin k → ℝ) :
    ms (fun i => φ (G i) - φ (G' i)) ≤ L ^ 2 * ∑ s, ms (fun i => G i s - G' i s) := by
  unfold ms
  rw [← sum_div, mul_div_assoc']
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [sum_comm, mul_sum]
  refine sum_le_sum fun i _ => ?_
  have h1 : (φ (G i) - φ (G' i)) ^ 2 ≤ (L * ‖G i - G' i‖) ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (hφ _ _) 2
  calc (φ (G i) - φ (G' i)) ^ 2 ≤ (L * ‖G i - G' i‖) ^ 2 := h1
    _ = L ^ 2 * ‖G i - G' i‖ ^ 2 := by ring
    _ ≤ L ^ 2 * ∑ s, (G i - G' i) s ^ 2 :=
        mul_le_mul_of_nonneg_left (norm_sq_le_sum_sq _) (sq_nonneg L)
    _ = L ^ 2 * ∑ s, (G i s - G' i s) ^ 2 := rfl

/-- (a) A rowwise Lipschitz input map preserves closeness in mean square. -/
theorem msToZero_rowwise {k : ℕ} (φ : (Fin k → ℝ) → ℝ) {L : ℝ} (hφ : ∀ u v, |φ u - φ v| ≤ L * ‖u - v‖)
    (G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (hd : ∀ s : Fin k, MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s) P) :
    MsToZero (fun n Ws i => φ (G n Ws i) - φ (G' n Ws i)) P :=
  msToZero_of_le_sum (fun n Ws => ms_rowwise_le φ hφ (G n Ws) (G' n Ws)) hd

/-! ### A bounded Lipschitz factor times a coordinate -/

lemma sq_mul_sub_le {B L R a a' β β' d : ℝ} (hβ : |β| ≤ B) (hβ' : |β'| ≤ B) (hΔ : |β - β'| ≤ L * d) :
    (β * a - β' * a') ^ 2
      ≤ 2 * B ^ 2 * (a - a') ^ 2 + 2 * (R ^ 2 * L ^ 2 * d ^ 2) + 8 * B ^ 2 * (if R < |a| then a ^ 2 else 0) := by
  have e : β * a - β' * a' = β' * (a - a') + a * (β - β') := by ring
  have hB0 : 0 ≤ B := (abs_nonneg β).trans hβ
  have hp : (β' * (a - a')) ^ 2 ≤ B ^ 2 * (a - a') ^ 2 := by
    rw [mul_pow]
    refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) hβ' 2
  have hRLd : 0 ≤ R ^ 2 * L ^ 2 * d ^ 2 := by positivity
  have hq : (a * (β - β')) ^ 2 ≤ R ^ 2 * L ^ 2 * d ^ 2 + 4 * B ^ 2 * (if R < |a| then a ^ 2 else 0) := by
    rw [mul_pow]
    split_ifs with h
    · have h2 : |β - β'| ≤ 2 * B := (abs_sub _ _).trans (by linarith)
      have h3 : (β - β') ^ 2 ≤ (2 * B) ^ 2 := by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) h2 2
      have h4 : a ^ 2 * (β - β') ^ 2 ≤ a ^ 2 * (2 * B) ^ 2 := mul_le_mul_of_nonneg_left h3 (sq_nonneg a)
      nlinarith
    · push Not at h
      have h2 : a ^ 2 ≤ R ^ 2 := by
        rw [← sq_abs a]
        exact pow_le_pow_left₀ (abs_nonneg _) h 2
      have h3 : (β - β') ^ 2 ≤ (L * d) ^ 2 := by
        rw [← sq_abs (β - β')]
        exact pow_le_pow_left₀ (abs_nonneg _) hΔ 2
      have h4 : a ^ 2 * (β - β') ^ 2 ≤ R ^ 2 * (L * d) ^ 2 :=
        mul_le_mul h2 h3 (sq_nonneg _) (sq_nonneg R)
      nlinarith
  rw [e]
  nlinarith [sq_nonneg (β' * (a - a') - a * (β - β'))]

/-- The truncation estimate for x_i = b(G_i) G_ic. -/
lemma ms_mul_le {n k : ℕ} (b : (Fin k → ℝ) → ℝ) {B L : ℝ} (R : ℝ) (hbB : ∀ u, |b u| ≤ B)
    (hbL : ∀ u v, |b u - b v| ≤ L * ‖u - v‖) (c : Fin k) (G G' : Fin n → Fin k → ℝ) :
    ms (fun i => b (G i) * G i c - b (G' i) * G' i c)
      ≤ 2 * B ^ 2 * ms (fun i => G i c - G' i c) + 2 * R ^ 2 * L ^ 2 * ∑ s, ms (fun i => G i s - G' i s)
        + 8 * B ^ 2 * ((∑ i, if R < |G i c| then G i c ^ 2 else 0) / n) := by
  have key : ∀ i, (b (G i) * G i c - b (G' i) * G' i c) ^ 2
      ≤ 2 * B ^ 2 * (G i c - G' i c) ^ 2 + 2 * R ^ 2 * L ^ 2 * ∑ s, (G i s - G' i s) ^ 2
        + 8 * B ^ 2 * (if R < |G i c| then G i c ^ 2 else 0) := by
    intro i
    have h := sq_mul_sub_le (R := R) (a := G i c) (a' := G' i c) (hbB (G i)) (hbB (G' i)) (hbL (G i) (G' i))
    have hn : ‖G i - G' i‖ ^ 2 ≤ ∑ s, (G i s - G' i s) ^ 2 := norm_sq_le_sum_sq (G i - G' i)
    have hm : R ^ 2 * L ^ 2 * ‖G i - G' i‖ ^ 2 ≤ R ^ 2 * L ^ 2 * ∑ s, (G i s - G' i s) ^ 2 :=
      mul_le_mul_of_nonneg_left hn (by positivity)
    linarith
  calc ms (fun i => b (G i) * G i c - b (G' i) * G' i c)
      ≤ (∑ i, (2 * B ^ 2 * (G i c - G' i c) ^ 2 + 2 * R ^ 2 * L ^ 2 * ∑ s, (G i s - G' i s) ^ 2
          + 8 * B ^ 2 * (if R < |G i c| then G i c ^ 2 else 0))) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => key i) (Nat.cast_nonneg n)
    _ = _ := by
        simp only [ms, sum_add_distrib, ← mul_sum]
        rw [sum_comm (f := fun i s => (G i s - G' i s) ^ 2), ← sum_div]
        ring

/-- Empirical uniform integrability (in probability under `P`) of a width-indexed random vector. -/
def EmpUI (A : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ)
    (P : (n : ℕ) → Measure (Idx M n → ℝ) := fun n => matsLaw M n) : Prop :=
  ∀ η : ℝ, 0 < η → ∃ R : ℝ, Tendsto (fun n => P n
    {Ws | η ≤ (∑ i, if R < |A n Ws i| then A n Ws i ^ 2 else 0) / n}) atTop (nhds 0)

/-- (b) x_i = b(G_i) G_ic with b bounded and Lipschitz: the input difference → 0 when the column differences
    do and the first array's column c is empirically uniformly integrable. -/
theorem msToZero_bddLip_mul {k : ℕ} (b : (Fin k → ℝ) → ℝ) {B L : ℝ} (hbB : ∀ u, |b u| ≤ B)
    (hbL : ∀ u v, |b u - b v| ≤ L * ‖u - v‖) (c : Fin k)
    (G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (hd : ∀ s : Fin k, MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s) P)
    (hui : EmpUI (fun n Ws i => G n Ws i c) P) :
    MsToZero (fun n Ws i => b (G n Ws i) * G n Ws i c - b (G' n Ws i) * G' n Ws i c) P := by
  intro ε hε
  set c3 : ℝ := 8 * B ^ 2 with hc3
  have hc30 : 0 ≤ c3 := by positivity
  obtain ⟨R, hR⟩ := hui (ε / (3 * (c3 + 1))) (by positivity)
  set c1 : ℝ := 2 * B ^ 2 with hc1
  set c2 : ℝ := 2 * R ^ 2 * L ^ 2 with hc2
  have h1 := hd c (ε / 3 / (|c1| + 1)) (by positivity)
  have h2 := sum_msToZero hd (ε / 3 / (|c2| + 1)) (by positivity)
  refine tendsto_measure_zero_of_subset (fun n Ws hw => ?_) h1 (tendsto_measure_zero_of_subset
    (fun n Ws hw => hw) h2 hR)
  have hw' : ε ≤ ms (fun i => b (G n Ws i) * G n Ws i c - b (G' n Ws i) * G' n Ws i c) := hw
  have hle := ms_mul_le b R hbB hbL c (G n Ws) (G' n Ws)
  set T1 := ms (fun i => G n Ws i c - G' n Ws i c)
  set T2 := ∑ s, ms (fun i => G n Ws i s - G' n Ws i s)
  set T3 := (∑ i, if R < |G n Ws i c| then G n Ws i c ^ 2 else 0) / n
  have hT1 : 0 ≤ T1 := ms_nonneg _
  have hT2 : 0 ≤ T2 := sum_nonneg fun s _ => ms_nonneg _
  have hT3 : 0 ≤ T3 := div_nonneg (sum_nonneg fun i _ => by split_ifs <;> positivity) (Nat.cast_nonneg n)
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  obtain ⟨hn1, hn2, hn3⟩ := hcon
  have e1 : c1 * T1 < ε / 3 := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < |c1| + 1)).1 hn1
    have := mul_le_mul_of_nonneg_right (le_abs_self c1) hT1
    nlinarith
  have e2 : c2 * T2 < ε / 3 := by
    have := (lt_div_iff₀ (by positivity : (0 : ℝ) < |c2| + 1)).1 hn2
    have := mul_le_mul_of_nonneg_right (le_abs_self c2) hT2
    nlinarith
  have e3 : c3 * T3 ≤ ε / 3 := by
    have h := mul_le_mul_of_nonneg_left hn3.le hc30
    have h' : c3 * (ε / (3 * (c3 + 1))) ≤ ε / 3 := by
      rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith
    linarith
  linarith

/-! ### Empirical uniform integrability from the master theorem -/

/-- The cutoff u ↦ max(u_c² − R², 0) is pseudo-Lipschitz of degree 1 with constant 1. -/
lemma pseudoLipschitz_cutoff {K : ℕ} (c : Fin K) (R : ℝ) :
    Limits.PseudoLipschitz (fun u : Fin K → ℝ => max (u c ^ 2 - R ^ 2) 0) 1 1 := by
  intro u v
  have h1 := abs_max_sub_max_le_abs (u c ^ 2 - R ^ 2) (v c ^ 2 - R ^ 2) 0
  have hu : |u c| ≤ ‖u‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm u c
  have hv : |v c| ≤ ‖v‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm v c
  have hd : |u c - v c| ≤ ‖u - v‖ := by rw [← Real.norm_eq_abs]; exact norm_le_pi_norm (u - v) c
  have he : |u c ^ 2 - R ^ 2 - (v c ^ 2 - R ^ 2)| = |u c - v c| * |u c + v c| := by
    rw [← abs_mul]; ring_nf
  have hs : |u c + v c| ≤ 1 + ‖u‖ + ‖v‖ := by
    have := abs_add_le (u c) (v c)
    linarith
  rw [pow_one, one_mul]
  calc |max (u c ^ 2 - R ^ 2) 0 - max (v c ^ 2 - R ^ 2) 0| ≤ |u c - v c| * |u c + v c| := he ▸ h1
    _ ≤ ‖u - v‖ * (1 + ‖u‖ + ‖v‖) :=
        mul_le_mul hd hs (abs_nonneg _) (norm_nonneg _)
    _ = (1 + ‖u‖ + ‖v‖) * ‖u - v‖ := by ring

/-- `EmpUI` from convergence in probability of the cutoff averages to limits c_R with inf_R c_R = 0. -/
theorem empUI_of_tendsto (A : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ) (cR : ℝ → ℝ)
    (h : ∀ R ε : ℝ, 0 < ε → Tendsto (fun n => P n
      {Ws | ε ≤ |(∑ i, max (A n Ws i ^ 2 - R ^ 2) 0) / n - cR R|}) atTop (nhds 0))
    (hc : ∀ η : ℝ, 0 < η → ∃ R, cR R < η) : EmpUI A P := by
  intro η hη
  obtain ⟨R0, hR0⟩ := hc (η / 2) (by positivity)
  refine ⟨2 * |R0|, tendsto_measure_zero_of_subset' (fun n Ws hw => ?_) (h R0 (η / 4) (by positivity))⟩
  have hw' : η ≤ (∑ i, if 2 * |R0| < |A n Ws i| then A n Ws i ^ 2 else 0) / n := hw
  show η / 4 ≤ |(∑ i, max (A n Ws i ^ 2 - R0 ^ 2) 0) / n - cR R0|
  have hent : ∀ i, (if 2 * |R0| < |A n Ws i| then A n Ws i ^ 2 else 0)
      ≤ 4 / 3 * max (A n Ws i ^ 2 - R0 ^ 2) 0 := by
    intro i
    split_ifs with hi
    · have h4 : (2 * |R0|) ^ 2 < |A n Ws i| ^ 2 := pow_lt_pow_left₀ hi (by positivity) two_ne_zero
      rw [mul_pow, sq_abs, sq_abs] at h4
      have := le_max_left (A n Ws i ^ 2 - R0 ^ 2) 0
      nlinarith
    · have := le_max_right (A n Ws i ^ 2 - R0 ^ 2) 0
      linarith
  have hsum : (∑ i, if 2 * |R0| < |A n Ws i| then A n Ws i ^ 2 else 0) / n
      ≤ 4 / 3 * ((∑ i, max (A n Ws i ^ 2 - R0 ^ 2) 0) / n) := by
    rw [mul_div_assoc', mul_sum]
    exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => hent i) (Nat.cast_nonneg n)
  rw [le_abs]
  left
  linarith

/-- The limit side: E max(Z² − R², 0) → 0 as R → ∞ for any square-integrable Z (dominated convergence). -/
theorem exists_cutoff_integral_lt {α : Type*} [MeasurableSpace α] {μ : Measure α} {f : α → ℝ}
    (hf : Integrable (fun x => f x ^ 2) μ) :
    ∀ η : ℝ, 0 < η → ∃ R : ℝ, ∫ x, max (f x ^ 2 - R ^ 2) 0 ∂μ < η := by
  have ht : Tendsto (fun N : ℕ => ∫ x, max (f x ^ 2 - (N : ℝ) ^ 2) 0 ∂μ) atTop
      (nhds (∫ _x, (0 : ℝ) ∂μ)) := by
    refine tendsto_integral_of_dominated_convergence (fun x => f x ^ 2) (fun N => ?_) hf
      (fun N => Eventually.of_forall fun x => ?_) (Eventually.of_forall fun x => ?_)
    · exact ((continuous_id.sub continuous_const).max continuous_const).comp_aestronglyMeasurable
        hf.aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
      exact max_le (by nlinarith [sq_nonneg (N : ℝ)]) (sq_nonneg _)
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_ge_atTop ⌈|f x|⌉₊] with N hN
      have h1 : |f x| ≤ N := (Nat.le_ceil _).trans (Nat.cast_le.2 hN)
      have h2 : f x ^ 2 ≤ (N : ℝ) ^ 2 := by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) h1 2
      rw [max_eq_right (by linarith)]
  rw [integral_zero] at ht
  intro η hη
  obtain ⟨N, hN⟩ := (ht.eventually (gt_mem_nhds hη)).exists
  exact ⟨N, hN⟩

/-! ### Program level -/

section Program

variable (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- The hypothesis of `hin` (stage-K columns s < k close) gives the stage-k columns close. -/
lemma cols_restrict (X X' : ∀ n, (Idx M n → ℝ) → GenX.InMap) {k K : ℕ} (hk : k ≤ K)
    (hs : ∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
      GenX.gvarsT mat tr (X n Ws) n K Ws i s - GenX.gvarsT mat tr (X' n Ws) n K Ws i s) P) :
    ∀ c : Fin k, MsToZero (fun n Ws i =>
      GenX.gvarsT mat tr (X n Ws) n k Ws i c - GenX.gvarsT mat tr (X' n Ws) n k Ws i c) P := by
  intro c
  have he : (fun n (Ws : Idx M n → ℝ) i =>
        GenX.gvarsT mat tr (X n Ws) n k Ws i c - GenX.gvarsT mat tr (X' n Ws) n k Ws i c)
      = (fun n Ws i => GenX.gvarsT mat tr (X n Ws) n K Ws i (Fin.castLE hk c)
          - GenX.gvarsT mat tr (X' n Ws) n K Ws i (Fin.castLE hk c)) := by
    funext n Ws i
    rw [← congrFun (congrFun (gvars_restrict mat tr (X n Ws) Ws hk) i) c,
      ← congrFun (congrFun (gvars_restrict mat tr (X' n Ws) Ws hk) i) c]
  rw [he]
  exact hs (Fin.castLE hk c) c.isLt

lemma xin_self (X : GenX.InMap) {n k : ℕ} (G : Fin n → Fin k → ℝ) : GenX.xin X G k = X k G := by
  unfold GenX.xin
  split_ifs with h
  · rfl
  · exact absurd le_rfl h

/-- `hin` from (1) stability of X's input map along the two programs and (2) X' ≈ X along the second. -/
theorem hin_of_split (X X' : GenX.InMap) (K : ℕ)
    (hstab : ∀ k < K, (∀ c : Fin k, MsToZero (fun n Ws i =>
        GenX.gvarsT mat tr X n k Ws i c - GenX.gvarsT mat tr X' n k Ws i c) P) →
      MsToZero (fun n Ws i => X k (GenX.gvarsT mat tr X n k Ws) i - X k (GenX.gvarsT mat tr X' n k Ws) i) P)
    (herr : ∀ k < K, MsToZero (fun n Ws i =>
      X k (GenX.gvarsT mat tr X' n k Ws) i - X' k (GenX.gvarsT mat tr X' n k Ws) i) P) :
    ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
          GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P) →
        MsToZero (fun n Ws => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
          - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k) P := by
  intro k hk hs
  have h := msToZero_add (hstab k hk (cols_restrict mat tr (fun _ _ => X) (fun _ _ => X') hk.le hs)) (herr k hk)
  have he : (fun n (Ws : Idx M n → ℝ) => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
        - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k)
      = (fun n Ws => (fun i => X k (GenX.gvarsT mat tr X n k Ws) i - X k (GenX.gvarsT mat tr X' n k Ws) i)
          + (fun i => X k (GenX.gvarsT mat tr X' n k Ws) i - X' k (GenX.gvarsT mat tr X' n k Ws) i)) := by
    funext n Ws i
    rw [xin_self, xin_self]
    simp only [Pi.sub_apply, Pi.add_apply]
    ring
  rw [he]
  exact h

/-- Non-vacuity witness: X rowwise Lipschitz, x̃^k_i = φ_k(g^0_i, ..., g^(k-1)_i) with φ_k L_k-Lipschitz (sup
    norm), and X' = X along the second program up to an error → 0 in mean square in probability. Then `hin`
    holds, so (`gvars_msClose`) every G-var difference → 0. -/
theorem hin_rowwise (X X' : GenX.InMap) (K : ℕ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (L : ℕ → ℝ)
    (hφ : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖)
    (hX : ∀ (n k : ℕ) (G : Fin n → Fin k → ℝ) (i : Fin n), X k G i = φ k (G i))
    (herr : ∀ k < K, MsToZero (fun n Ws i =>
      φ k (GenX.gvarsT mat tr X' n k Ws i) - X' k (GenX.gvarsT mat tr X' n k Ws) i) P) :
    ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
          GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P) →
        MsToZero (fun n Ws => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
          - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k) P := by
  refine hin_of_split mat tr X X' K (fun k _ hc => ?_) (fun k hk => ?_)
  · simp only [hX]
    exact msToZero_rowwise (φ k) (hφ k) (fun n Ws => GenX.gvarsT mat tr X n k Ws)
      (fun n Ws => GenX.gvarsT mat tr X' n k Ws) hc
  · simp only [hX]
    exact herr k hk

end Program

end TensorEngine.Programs.Stab
