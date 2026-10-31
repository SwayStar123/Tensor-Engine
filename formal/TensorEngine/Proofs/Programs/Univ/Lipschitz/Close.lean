/- Universality for Lipschitz nonlinearities (task 41, a2), step 2: quantitative closeness of two programs. For a program
   with Lipschitz nonlinearities φ and a second program with nonlinearities φ' within δ of φ, uniformly, and any law of the
   matrices under which `OpNormBoundC M C` holds: the summed mean squares of the G-var differences are at most
   `δ² * closeT σ L C K + τ` with probability → 1, for every τ > 0 (`gvars_close_lip`, `Stab.gvars_msApprox` with the
   input bound of `ms_input_le`). `avg_diff_lt`: the degree-1 test averages then differ by less than ε
   whenever the mean squared norm is bounded; `msNorm_le`: the mean squared norm moves by at most twice the
   mean-square difference. -/
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.Stability.Inputs

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-! ### Sums of mean squares -/

/-- A finite sum of mean squares, each ≤ η s + o(1) in probability, is ≤ ∑ η + τ in probability. -/
lemma sum_msApprox {k : ℕ} {η : Fin k → ℝ} {V : Fin k → (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ}
    (h : ∀ s, Stab.MsApprox (η s) (V s) P) {τ : ℝ} (hτ : 0 < τ) :
    Tendsto (fun n => P n {Ws | ∑ s, η s + τ ≤ ∑ s, Stab.ms (V s n Ws)}) atTop (𝓝 0) := by
  rcases Nat.eq_zero_or_pos k with hk | hk
  · subst hk
    have hempty : ∀ n, {Ws : Idx M n → ℝ | ∑ s, η s + τ ≤ ∑ s, Stab.ms (V s n Ws)} = ∅ := fun n => by
      ext Ws
      simp [hτ]
    simp only [hempty, measure_empty]
    exact tendsto_const_nhds
  have hsub : ∀ n, {Ws | ∑ s, η s + τ ≤ ∑ s, Stab.ms (V s n Ws)} ⊆ ⋃ s, {Ws | η s + τ / k ≤ Stab.ms (V s n Ws)} := by
    intro n Ws hw
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hc
    have hw' : ∑ s, η s + τ ≤ ∑ s, Stab.ms (V s n Ws) := hw
    have hlt : ∑ s, Stab.ms (V s n Ws) < ∑ s, (η s + τ / k) :=
      sum_lt_sum_of_nonempty (univ_nonempty_iff.2 ⟨⟨0, hk⟩⟩) fun s _ => hc s
    have hKr : (k : ℝ) ≠ 0 := by positivity
    rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel₀ _ hKr] at hlt
    linarith
  have hsum : Tendsto (fun n => ∑ s : Fin k, P n {Ws | η s + τ / k ≤ Stab.ms (V s n Ws)}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum univ fun s _ => h s (τ / k) (by positivity)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le)
    fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _)

/-- The stage-K columns s < k of two programs bound the stage-k columns (`Stab.cols_restrict` with a bound η). -/
lemma cols_restrict_approx (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : GenX.InMap) {k K : ℕ} (hk : k ≤ K)
    (η : ℕ → ℝ) (hs : ∀ s : Fin K, (s : ℕ) < k → Stab.MsApprox (η s) (fun n Ws i =>
      GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P) :
    ∀ c : Fin k, Stab.MsApprox (η c) (fun n Ws i =>
      GenX.gvarsT mat tr X n k Ws i c - GenX.gvarsT mat tr X' n k Ws i c) P := by
  intro c
  have he : (fun n (Ws : Idx M n → ℝ) i => GenX.gvarsT mat tr X n k Ws i c - GenX.gvarsT mat tr X' n k Ws i c)
      = (fun n Ws i => GenX.gvarsT mat tr X n K Ws i (Fin.castLE hk c)
          - GenX.gvarsT mat tr X' n K Ws i (Fin.castLE hk c)) := by
    funext n Ws i
    rw [← congrFun (congrFun (Stab.gvars_restrict mat tr X Ws hk) i) c,
      ← congrFun (congrFun (Stab.gvars_restrict mat tr X' Ws hk) i) c]
  rw [he]
  exact hs (Fin.castLE hk c) c.isLt

/-! ### The input of one instruction -/

lemma ms_smul {n : ℕ} (σ : ℝ) (v : Fin n → ℝ) : Stab.ms (σ • v) = σ ^ 2 * Stab.ms v := by
  simp only [Stab.ms, Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_sum, mul_div_assoc]

lemma ms_le_of_abs_le {n : ℕ} {w : Fin n → ℝ} {δ : ℝ} (h : ∀ i, |w i| ≤ δ) : Stab.ms w ≤ δ ^ 2 := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp [Stab.ms, sq_nonneg]
  have hN : (0 : ℝ) < n := Nat.cast_pos.2 hn
  unfold Stab.ms
  rw [div_le_iff₀ hN]
  calc ∑ i, w i ^ 2 ≤ ∑ _i : Fin n, δ ^ 2 := sum_le_sum fun i _ => by
        rw [← sq_abs (w i)]
        exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
    _ = δ ^ 2 * n := by simp [mul_comm]

/-- The input difference σ φ(G_i) − σ φ'(G'_i) of one instruction, for φ Lipschitz and φ' within δ of φ. -/
lemma ms_input_le {n k : ℕ} (σ : ℝ) {φ φ' : (Fin k → ℝ) → ℝ} {L δ : ℝ} (hL : ∀ u v, |φ u - φ v| ≤ L * ‖u - v‖)
    (hδ : ∀ u, |φ u - φ' u| ≤ δ) (G G' : Fin n → Fin k → ℝ) :
    Stab.ms (fun i => σ * φ (G i) - σ * φ' (G' i))
      ≤ 2 * σ ^ 2 * L ^ 2 * ∑ c, Stab.ms (fun i => G i c - G' i c) + 2 * σ ^ 2 * δ ^ 2 := by
  have he : (fun i => σ * φ (G i) - σ * φ' (G' i))
      = σ • ((fun i => φ (G i) - φ (G' i)) + fun i => φ (G' i) - φ' (G' i)) := by
    funext i
    simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul]
    ring
  rw [he, ms_smul]
  have h1 := Stab.ms_add_le (fun i => φ (G i) - φ (G' i)) fun i => φ (G' i) - φ' (G' i)
  have h2 := Stab.ms_rowwise_le φ hL G G'
  have h3 : Stab.ms (fun i => φ (G' i) - φ' (G' i)) ≤ δ ^ 2 := ms_le_of_abs_le fun i => hδ _
  have hσ := sq_nonneg σ
  calc σ ^ 2 * Stab.ms _ ≤ σ ^ 2 * (2 * (L ^ 2 * ∑ c, Stab.ms (fun i => G i c - G' i c)) + 2 * δ ^ 2) :=
        mul_le_mul_of_nonneg_left (by linarith) hσ
    _ = _ := by ring

/-! ### The error constant -/

/-- The accumulated error: `closeS a b (k + 1) = closeS a b k + (a k * closeS a b k + b k)`. -/
def closeS (a b : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => (1 + a k) * closeS a b k + b k

lemma closeS_nonneg {a b : ℕ → ℝ} (ha : ∀ k, 0 ≤ a k) (hb : ∀ k, 0 ≤ b k) (k : ℕ) : 0 ≤ closeS a b k := by
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
    have := ha k
    have := hb k
    simp only [closeS]
    positivity

lemma sum_closeS (a b : ℕ → ℝ) (δ : ℝ) (k : ℕ) :
    ∑ s ∈ range k, δ ^ 2 * (a s * closeS a b s + b s) = δ ^ 2 * closeS a b k := by
  induction k with
  | zero => simp [closeS]
  | succ k ih =>
    rw [sum_range_succ, ih]
    simp only [closeS]
    ring

/-- The recursion coefficients: the input of instruction k is within `closeA k` times the earlier errors plus
    `closeB k δ²`. -/
def closeA (σ L : ℕ → ℝ) (C : ℝ) (k : ℕ) : ℝ := 2 * σ k ^ 2 * L k ^ 2 * C ^ 2

def closeB (σ : ℕ → ℝ) (k : ℕ) : ℝ := 2 * σ k ^ 2

/-- The bound `θ_s` on the input difference of instruction s. -/
def closeθ (σ L : ℕ → ℝ) (C δ : ℝ) (s : ℕ) : ℝ :=
  δ ^ 2 * (closeA σ L C s * closeS (closeA σ L C) (closeB σ) s + closeB σ s)

/-- The constant T with `Σ_s ms(g_s − g'_s) ≤ δ² T + o(1)`. -/
def closeT (σ L : ℕ → ℝ) (C : ℝ) (K : ℕ) : ℝ := C ^ 2 * closeS (closeA σ L C) (closeB σ) K

lemma closeT_nonneg (σ L : ℕ → ℝ) (C : ℝ) (K : ℕ) : 0 ≤ closeT σ L C K :=
  mul_nonneg (sq_nonneg C) (closeS_nonneg (fun k => by unfold closeA; positivity)
    (fun k => by unfold closeB; positivity) K)

lemma sum_closeθ (σ L : ℕ → ℝ) (C δ : ℝ) (K : ℕ) :
    ∑ s : Fin K, C ^ 2 * closeθ σ L C δ s = δ ^ 2 * closeT σ L C K := by
  rw [← mul_sum, Fin.sum_univ_eq_sum_range (fun s => closeθ σ L C δ s) K]
  unfold closeθ closeT
  rw [sum_closeS]
  ring

/-! ### Closeness of the programs -/

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ φ' : (k : ℕ) → (Fin k → ℝ) → ℝ) (L : ℕ → ℝ)

/-- Two programs on the same matrices, φ Lipschitz and φ' within δ of φ: every G-var difference is within
    `C² θ_s` in mean square, in probability. -/
theorem gvars_close_lip {C : ℝ} (hC : Stab.OpNormBoundC M C P)
    (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) {δ : ℝ} (hδ : ∀ k u, |φ k u - φ' k u| ≤ δ) (K : ℕ) :
    ∀ s : Fin K, Stab.MsApprox (C ^ 2 * closeθ σ L C δ s)
      (fun n Ws i => gvarsT mat tr σ φ n K Ws i s - gvarsT mat tr σ φ' n K Ws i s) P := by
  have h := Stab.gvars_msApprox mat tr (GenX.xM σ (phiMF φ) psi0) (GenX.xM σ (phiMF φ') psi0) K hC
    (closeθ σ L C δ) (fun k hk hs ε hε => ?_)
  · simpa only [gvarsT_eq_genX] using h
  have hcols := cols_restrict_approx mat tr (GenX.xM σ (phiMF φ) psi0) (GenX.xM σ (phiMF φ') psi0) hk.le
    (fun s => C ^ 2 * closeθ σ L C δ s) hs
  set c0 : ℝ := 2 * σ k ^ 2 * L k ^ 2 with hc0
  have hc0n : 0 ≤ c0 := by positivity
  have hτ : 0 < ε / (c0 + 1) := by positivity
  have hsum := sum_msApprox hcols hτ
  refine Stab.tendsto_measure_zero_of_subset' (fun n Ws hw => ?_) hsum
  have hw' : closeθ σ L C δ k + ε ≤ Stab.ms (GenX.xin (GenX.xM σ (phiMF φ) psi0)
      (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k Ws) k
      - GenX.xin (GenX.xM σ (phiMF φ') psi0) (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ') psi0) n k Ws) k) := hw
  show ∑ c : Fin k, C ^ 2 * closeθ σ L C δ c + ε / (c0 + 1) ≤ _
  by_contra hcon
  rw [not_le] at hcon
  have hin := ms_input_le (σ k) (hL k) (hδ k) (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k Ws)
    (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ') psi0) n k Ws)
  have hx : (GenX.xin (GenX.xM σ (phiMF φ) psi0) (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k Ws) k
      - GenX.xin (GenX.xM σ (phiMF φ') psi0) (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ') psi0) n k Ws) k)
      = fun i => σ k * φ k (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k Ws i)
        - σ k * φ' k (GenX.gvarsT mat tr (GenX.xM σ (phiMF φ') psi0) n k Ws i) := by
    funext i
    rw [Pi.sub_apply, Stab.xin_self, Stab.xin_self]
    rfl
  rw [hx] at hw'
  have hsumθ : ∑ c : Fin k, C ^ 2 * closeθ σ L C δ c = δ ^ 2 * closeT σ L C k := sum_closeθ σ L C δ k
  rw [hsumθ] at hcon
  have hmul : c0 * ∑ c : Fin k, Stab.ms (fun i => GenX.gvarsT mat tr (GenX.xM σ (phiMF φ) psi0) n k Ws i c
      - GenX.gvarsT mat tr (GenX.xM σ (phiMF φ') psi0) n k Ws i c)
      ≤ c0 * (δ ^ 2 * closeT σ L C k + ε / (c0 + 1)) := mul_le_mul_of_nonneg_left hcon.le hc0n
  have hcε : c0 * (ε / (c0 + 1)) < ε := by
    rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
    nlinarith
  have hθk : closeθ σ L C δ k = c0 * (δ ^ 2 * closeT σ L C k) + 2 * σ k ^ 2 * δ ^ 2 := by
    simp only [closeθ, closeT, closeA, closeB, hc0]
    ring
  nlinarith

/-- The summed mean squares of the G-var differences are at most `δ² T + τ` with probability → 1. -/
theorem gvars_close_sum {C : ℝ} (hC : Stab.OpNormBoundC M C P)
    (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) {δ : ℝ} (hδ : ∀ k u, |φ k u - φ' k u| ≤ δ) (K : ℕ)
    {τ : ℝ} (hτ : 0 < τ) :
    Tendsto (fun n => P n {Ws | δ ^ 2 * closeT σ L C K + τ ≤ ∑ s : Fin K,
      Stab.ms (fun i => gvarsT mat tr σ φ n K Ws i s - gvarsT mat tr σ φ' n K Ws i s)}) atTop (𝓝 0) := by
  have h := sum_msApprox (gvars_close_lip mat tr σ φ φ' L hC hL hδ K) hτ
  simpa only [sum_closeθ] using h

/-! ### Averages and the mean squared norm -/

/-- Degree-1 test averages of two arrays differ by less than ε when the first array's mean squared norm is at most
    B and the summed mean squares of the column differences are below E + τ. -/
lemma avg_diff_lt {n K : ℕ} (G G' : Fin n → Fin K → ℝ) {f : (Fin K → ℝ) → ℝ} {L : ℝ}
    (hf : Limits.PseudoLipschitz f L 1) {B E τ ε : ℝ} (hε : 0 ≤ ε)
    (hlt : L ^ 2 * (3 * (1 + 4 * B + E + τ)) * (E + τ) < ε ^ 2) (hS : (∑ i, ‖G i‖ ^ 2) / n ≤ B)
    (hΔ : ∑ s, Stab.ms (fun i => G i s - G' i s) < E + τ) :
    |(∑ i, f (G' i)) / n - (∑ i, f (G i)) / n| < ε := by
  have h := Stab.avg_diff_sq_le G G' hf
  have hΔ0 : 0 ≤ ∑ s, Stab.ms (fun i => G i s - G' i s) := sum_nonneg fun s _ => Stab.ms_nonneg _
  have hS0 : 0 ≤ (∑ i, ‖G i‖ ^ 2) / n := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)
  refine abs_lt_of_sq_lt_sq (lt_of_le_of_lt (h.trans ?_) hlt) hε
  have h1 : 3 * (1 + 4 * ((∑ i, ‖G i‖ ^ 2) / n) + ∑ s, Stab.ms (fun i => G i s - G' i s))
      ≤ 3 * (1 + 4 * B + E + τ) := by linarith
  exact mul_le_mul (mul_le_mul_of_nonneg_left h1 (sq_nonneg L)) hΔ.le hΔ0
    (mul_nonneg (sq_nonneg L) (by linarith))

/-- The mean squared norm moves by at most twice the summed mean squares of the column differences. -/
lemma msNorm_le {n K : ℕ} (G G' : Fin n → Fin K → ℝ) :
    (∑ i, ‖G i‖ ^ 2) / n
      ≤ 2 * ((∑ i, ‖G' i‖ ^ 2) / n) + 2 * ∑ s, Stab.ms (fun i => G i s - G' i s) := by
  have hpt : ∀ i, ‖G i‖ ^ 2 ≤ 2 * ‖G' i‖ ^ 2 + 2 * ∑ s, (G i s - G' i s) ^ 2 := fun i => by
    have h1 := norm_sub_norm_le (G i) (G' i)
    have h2 := Stab.norm_sq_le_sum_sq (G i - G' i)
    simp only [Pi.sub_apply] at h2
    have h3 : ‖G i‖ ^ 2 ≤ (‖G' i‖ + ‖G i - G' i‖) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) (by linarith) 2
    nlinarith [sq_nonneg (‖G' i‖ - ‖G i - G' i‖)]
  calc (∑ i, ‖G i‖ ^ 2) / n ≤ (∑ i, (2 * ‖G' i‖ ^ 2 + 2 * ∑ s, (G i s - G' i s) ^ 2)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) (Nat.cast_nonneg n)
    _ = _ := by
        simp only [Stab.ms, sum_add_distrib, ← mul_sum, add_div, mul_div_assoc, ← sum_div]
        rw [sum_comm]

/-- The mean squared norm of the program is bounded in probability if that of a program within 1 is. -/
lemma tight_msNorm {C : ℝ} (hC : Stab.OpNormBoundC M C P) (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖)
    (h1 : ∀ k u, |φ k u - φ' k u| ≤ 1) (K : ℕ) {c2 : ℝ}
    (hm : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => P n
      {Ws | ε ≤ |(∑ i, ‖gvarsT mat tr σ φ' n K Ws i‖ ^ 2) / n - c2|}) atTop (𝓝 0)) :
    Tendsto (fun n => P n {Ws | 2 * (c2 + 1) + 2 * (closeT σ L C K + 1)
      < (∑ i, ‖gvarsT mat tr σ φ n K Ws i‖ ^ 2) / n}) atTop (𝓝 0) := by
  refine Stab.tendsto_measure_zero_of_subset (fun n Ws hw => ?_) (hm 1 one_pos)
    (gvars_close_sum mat tr σ φ φ' L hC hL h1 K one_pos)
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  obtain ⟨hA, hB⟩ := hcon
  have hw' : 2 * (c2 + 1) + 2 * (closeT σ L C K + 1) < (∑ i, ‖gvarsT mat tr σ φ n K Ws i‖ ^ 2) / n := hw
  have := msNorm_le (fun i => gvarsT mat tr σ φ n K Ws i) fun i => gvarsT mat tr σ φ' n K Ws i
  have hA' : (∑ i, ‖gvarsT mat tr σ φ' n K Ws i‖ ^ 2) / n < c2 + 1 := by
    have := (abs_lt.1 hA).2
    linarith
  rw [one_pow, one_mul] at hB
  linarith

end TensorEngine.Programs.Univ
