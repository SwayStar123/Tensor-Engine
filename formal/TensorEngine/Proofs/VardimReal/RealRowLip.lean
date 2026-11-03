/- The rows of the real-ratio recursion of a pseudo-Lipschitz program are prefix-pseudo-Lipschitz in the hats, with
   constants depending only on L, p, a bias bound, a coefficient bound and the length; such a function of the first n
   hats is continuous with polynomial growth, hence square integrable under any Gaussian. -/
import TensorEngine.Proofs.VardimReal.RealRecursion
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimPL.PLCovariance

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

/-! ### Prefix-pseudo-Lipschitz functions of the hats -/

/-- F reads the first n coordinates and is pseudo-Lipschitz there in ℓ¹, with growth of the same order. -/
def PrefixPL (n : ℕ) (K : ℝ) (e : ℕ) (F : (ℕ → ℝ) → ℝ) : Prop :=
  (∀ h h', |F h - F h'| ≤
    K * (1 + ∑ s : Fin n, |h s| + ∑ s : Fin n, |h' s|) ^ e * ∑ s : Fin n, |h s - h' s|) ∧
  ∀ h, |F h| ≤ K * (1 + ∑ s : Fin n, |h s|) ^ (e + 1)

private theorem sum_fin_le_of_le {i k : ℕ} (hik : i ≤ k) (g : ℕ → ℝ) (hg : ∀ n, 0 ≤ g n) :
    ∑ t : Fin i, g t ≤ ∑ t : Fin k, g t := by
  rw [Fin.sum_univ_eq_sum_range g, Fin.sum_univ_eq_sum_range g]
  exact sum_le_sum_of_subset_of_nonneg (range_subset_range.mpr hik) fun n _ _ => hg n

private theorem one_add_pow_le {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) {e e' : ℕ} (he : e ≤ e') :
    (1 + x) ^ e ≤ (1 + y) ^ e' :=
  (pow_le_pow_left₀ (by linarith) (by linarith) e).trans (pow_le_pow_right₀ (by linarith) he)

theorem prefixPL_coord {i n : ℕ} (hi : i < n) : PrefixPL n 1 0 fun h => h i := by
  have hle : ∀ h h' : ℕ → ℝ, |h i - h' i| ≤ ∑ s : Fin n, |h s - h' s| := fun h h' =>
    single_le_sum (f := fun s : Fin n => |h s - h' s|) (fun _ _ => abs_nonneg _) (mem_univ ⟨i, hi⟩)
  refine ⟨fun h h' => by simpa using hle h h', fun h => ?_⟩
  have := hle h 0
  simp only [Pi.zero_apply, sub_zero] at this
  simp only [one_mul, zero_add, pow_one]
  linarith

theorem PrefixPL.nonneg {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ}
    (hF : PrefixPL n K e F) : 0 ≤ K := by
  have h := hF.2 0
  simp only [Pi.zero_apply, abs_zero, sum_const_zero, add_zero, one_pow, mul_one] at h
  exact (abs_nonneg _).trans h

theorem PrefixPL.mono {n n' : ℕ} {K K' : ℝ} {e e' : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F)
    (hn : n ≤ n')
    (hK : K ≤ K') (he : e ≤ e') : PrefixPL n' K' e' F := by
  have hK0 := hF.nonneg
  have hs : ∀ g : ℕ → ℝ, ∑ s : Fin n, |g s| ≤ ∑ s : Fin n', |g s| := fun g =>
    sum_fin_le_of_le hn (fun s => |g s|) fun _ => abs_nonneg _
  have hp : ∀ g : ℕ → ℝ, 0 ≤ ∑ s : Fin n, |g s| := fun g => sum_nonneg fun _ _ => abs_nonneg _
  refine ⟨fun h h' => (hF.1 h h').trans ?_, fun h => (hF.2 h).trans ?_⟩
  · have h1 := one_add_pow_le (add_nonneg (hp h) (hp h')) (add_le_add (hs h) (hs h')) he
    simp only [← add_assoc] at h1
    exact mul_le_mul (mul_le_mul hK h1 (by positivity) (hK0.trans hK)) (hs fun s => h s - h' s) (hp fun s => h s - h' s)
      (mul_nonneg (hK0.trans hK) (by positivity))
  · exact mul_le_mul hK (one_add_pow_le (hp h) (hs h) (by omega)) (by positivity) (hK0.trans hK)

theorem PrefixPL.add {n : ℕ} {K₁ K₂ : ℝ} {e : ℕ} {F₁ F₂ : (ℕ → ℝ) → ℝ}
    (h₁ : PrefixPL n K₁ e F₁)
    (h₂ : PrefixPL n K₂ e F₂) : PrefixPL n (K₁ + K₂) e fun h => F₁ h + F₂ h :=
  ⟨fun h h' => by
    rw [add_sub_add_comm, add_mul, add_mul]
    exact (abs_add_le _ _).trans (add_le_add (h₁.1 h h') (h₂.1 h h')), fun h => by
    rw [add_mul]
    exact (abs_add_le _ _).trans (add_le_add (h₁.2 h) (h₂.2 h))⟩

theorem PrefixPL.const_mul {n : ℕ} {K M c : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F)
    (hc : |c| ≤ M) :
    PrefixPL n (M * K) e fun h => c * F h :=
  ⟨fun h h' => by
    rw [← mul_sub, abs_mul, mul_assoc, mul_assoc]
    exact mul_le_mul hc (by simpa only [mul_assoc] using hF.1 h h') (abs_nonneg _) ((abs_nonneg c).trans hc),
   fun h => by
    rw [abs_mul, mul_assoc]
    exact mul_le_mul hc (hF.2 h) (abs_nonneg _) ((abs_nonneg c).trans hc)⟩

theorem PrefixPL.sum {n k : ℕ} {K : ℝ} {e : ℕ} {F : Fin k → (ℕ → ℝ) → ℝ}
    (hF : ∀ i, PrefixPL n K e (F i)) : PrefixPL n (k * K) e fun h => ∑ i, F i h := by
  have key : ∀ s : Finset (Fin k), PrefixPL n (s.card * K) e fun h => ∑ i ∈ s, F i h := by
    intro s
    induction s using Finset.induction_on with
    | empty => exact ⟨fun h h' => by simp, fun h => by simp⟩
    | insert a s ha ih =>
      simp only [sum_insert ha, card_insert_of_notMem ha, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
      simpa only [add_comm] using (hF a).add ih
  simpa using key univ

/-- The constant of `PrefixPL.comp`: |f 0| + L (1 + 2K)^p K. -/
def compK (L B : ℝ) (p : ℕ) (K : ℝ) : ℝ := B + L * (1 + 2 * K) ^ p * K

/-- The degree of `PrefixPL.comp`: (e + 1)(p + 1) - 1. -/
def compE (p e : ℕ) : ℕ := e * p + e + p

/-- A pseudo-Lipschitz function of prefix-pseudo-Lipschitz functions is prefix-pseudo-Lipschitz. -/
theorem PrefixPL.comp {n k : ℕ} {K L B : ℝ} {e p : ℕ} {F : Fin k → (ℕ → ℝ) → ℝ}
    (hF : ∀ t, PrefixPL n K e (F t))
    (hK : 0 ≤ K) {f : (Fin k → ℝ) → ℝ} (hf : Limits.PseudoLipschitz f L p) (hL : 0 ≤ L) (hb : |f 0| ≤ B) :
    PrefixPL n (compK L B p K) (compE p e) fun h => f fun t => F t h := by
  have hB : 0 ≤ B := (abs_nonneg _).trans hb
  have hp : ∀ g : ℕ → ℝ, 0 ≤ ∑ s : Fin n, |g s| := fun g => sum_nonneg fun _ _ => abs_nonneg _
  have hnorm : ∀ h, ‖fun t => F t h‖ ≤ K * (1 + ∑ s : Fin n, |h s|) ^ (e + 1) := fun h =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun t => (hF t).2 h
  have hexp : (e + 1) * p + e = compE p e := by unfold compE; ring
  have hexp' : (e + 1) * p + (e + 1) = compE p e + 1 := by unfold compE; ring
  -- with z ≥ 1 and x ≤ z: (1 + K x^(e+1) + K x'^(e+1))^p ≤ (1 + 2K)^p z^((e+1)p)
  have hbase : ∀ {x x' z : ℝ}, 1 ≤ x → x ≤ z → x' ≤ z → 0 ≤ x' →
      (1 + K * x ^ (e + 1) + K * x' ^ (e + 1)) ^ p ≤ (1 + 2 * K) ^ p * z ^ ((e + 1) * p) := by
    intro x x' z hx hxz hx'z hx'
    rw [pow_mul, ← mul_pow]
    refine pow_le_pow_left₀ (by positivity) ?_ p
    have hz1 : 1 ≤ z ^ (e + 1) := one_le_pow₀ (hx.trans hxz)
    have h1 : x ^ (e + 1) ≤ z ^ (e + 1) := pow_le_pow_left₀ (by linarith) hxz _
    have h2 : x' ^ (e + 1) ≤ z ^ (e + 1) := pow_le_pow_left₀ hx' hx'z _
    nlinarith [mul_le_mul_of_nonneg_left h1 hK, mul_le_mul_of_nonneg_left h2 hK]
  refine ⟨fun h h' => ?_, fun h => ?_⟩
  · set z := 1 + ∑ s : Fin n, |h s| + ∑ s : Fin n, |h' s|
    have hd : ‖(fun t => F t h) - fun t => F t h'‖ ≤ K * z ^ e * ∑ s : Fin n, |h s - h' s| :=
      (pi_norm_le_iff_of_nonneg (by have := hp fun s => h s - h' s; positivity)).2 fun t => (hF t).1 h h'
    have hz : 1 ≤ z := by linarith [hp h, hp h']
    have hx := hbase (x := 1 + ∑ s : Fin n, |h s|) (x' := 1 + ∑ s : Fin n, |h' s|) (z := z)
      (by linarith [hp h]) (by linarith [hp h']) (by linarith [hp h]) (by linarith [hp h'])
    calc |f (fun t => F t h) - f fun t => F t h'|
        ≤ L * (1 + ‖fun t => F t h‖ + ‖fun t => F t h'‖) ^ p * ‖(fun t => F t h) - fun t => F t h'‖ :=
          hf _ _
      _ ≤ L * ((1 + 2 * K) ^ p * z ^ ((e + 1) * p)) * (K * z ^ e * ∑ s : Fin n, |h s - h' s|) := by
          gcongr
          exact (pow_le_pow_left₀ (by positivity) (by linarith [hnorm h, hnorm h']) p).trans hx
      _ = L * (1 + 2 * K) ^ p * K * z ^ compE p e * ∑ s : Fin n, |h s - h' s| := by rw [← hexp]; ring
      _ ≤ compK L B p K * z ^ compE p e * ∑ s : Fin n, |h s - h' s| :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left hB)
            (pow_nonneg (by linarith) _)) (hp fun s => h s - h' s)
  · set w := 1 + ∑ s : Fin n, |h s|
    have hw : 1 ≤ w := by linarith [hp h]
    have h0 := hf (fun t => F t h) 0
    simp only [norm_zero, add_zero, sub_zero] at h0
    have hx := hbase (x := w) (x' := 0) (z := w) hw le_rfl (by linarith) le_rfl
    simp only [ne_eq, Nat.add_eq_zero_iff, one_ne_zero, and_false, not_false_eq_true, zero_pow, mul_zero,
      add_zero] at hx
    have hpow : (1 + K * w ^ (e + 1)) ^ p ≤ (1 + 2 * K) ^ p * w ^ ((e + 1) * p) :=
      (pow_le_pow_left₀ (by positivity) (by nlinarith [one_le_pow₀ (n := e + 1) hw]) p).trans hx
    calc |f fun t => F t h| ≤ |f 0| + |f (fun t => F t h) - f 0| := by
          have := abs_add_le (f 0) (f (fun t => F t h) - f 0)
          simpa using this
      _ ≤ B * 1 + L * ((1 + 2 * K) ^ p * w ^ ((e + 1) * p)) * (K * w ^ (e + 1)) := by
          rw [mul_one]
          refine add_le_add hb (h0.trans ?_)
          gcongr
          exact (pow_le_pow_left₀ (by positivity) (by linarith [hnorm h]) p).trans hpow
          exact hnorm h
      _ ≤ B * w ^ (compE p e + 1) + L * (1 + 2 * K) ^ p * K * w ^ (compE p e + 1) := by
          rw [← hexp']
          have e1 : L * ((1 + 2 * K) ^ p * w ^ ((e + 1) * p)) * (K * w ^ (e + 1)) =
              L * (1 + 2 * K) ^ p * K * w ^ ((e + 1) * p + (e + 1)) := by rw [pow_add]; ring
          rw [e1]
          exact add_le_add_left (mul_le_mul_of_nonneg_left (one_le_pow₀ hw) hB) _
      _ = compK L B p K * w ^ (compE p e + 1) := by unfold compK; ring

theorem PrefixPL.eq_of_agree {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F)
    {h h' : ℕ → ℝ} (hh : ∀ i < n, h i = h' i) : F h = F h' := by
  have h0 : ∑ s : Fin n, |h s - h' s| = 0 := sum_eq_zero fun s _ => by simp [hh s s.isLt]
  have := hF.1 h h'
  rw [h0, mul_zero] at this
  exact sub_eq_zero.mp (abs_nonpos_iff.mp this)

theorem abs_padHats_sub_le {m : ℕ} (v w : EuclideanSpace ℝ (Fin m)) (s : ℕ) :
    |padHats v s - padHats w s| ≤ ‖v - w‖ := by
  unfold padHats
  split_ifs with hs
  · simpa using PiLp.norm_apply_le (v - w) ⟨s, hs⟩
  · simp

theorem abs_padHats_le {m : ℕ} (v : EuclideanSpace ℝ (Fin m)) (s : ℕ) : |padHats v s| ≤ ‖v‖ := by
  unfold padHats
  split_ifs with hs
  · simpa using PiLp.norm_apply_le v ⟨s, hs⟩
  · simp

private theorem sum_abs_padHats_le {m n : ℕ} (v : EuclideanSpace ℝ (Fin m)) :
    ∑ s : Fin n, |padHats v s| ≤ n * ‖v‖ := by
  simpa using sum_le_sum fun (s : Fin n) (_ : s ∈ univ) => abs_padHats_le v s

/-- On the Euclidean hats a prefix-pseudo-Lipschitz function is pseudo-Lipschitz, with constant K (1 + n)^(e+1). -/
theorem PrefixPL.euclid {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F) {m : ℕ}
    (v w : EuclideanSpace ℝ (Fin m)) :
    |F (padHats v) - F (padHats w)| ≤ K * (1 + n) ^ (e + 1) * (1 + ‖v‖ + ‖w‖) ^ e * ‖v - w‖ := by
  have hK := hF.nonneg
  have hd : ∑ s : Fin n, |padHats v s - padHats w s| ≤ n * ‖v - w‖ := by
    simpa using sum_le_sum fun (s : Fin n) (_ : s ∈ univ) => abs_padHats_sub_le v w s
  have hb : 1 + ∑ s : Fin n, |padHats v s| + ∑ s : Fin n, |padHats w s| ≤ (1 + n) * (1 + ‖v‖ + ‖w‖) := by
    nlinarith [sum_abs_padHats_le (n := n) v, sum_abs_padHats_le (n := n) w, norm_nonneg v, norm_nonneg w,
      (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  refine (hF.1 _ _).trans ?_
  calc K * (1 + ∑ s : Fin n, |padHats v s| + ∑ s : Fin n, |padHats w s|) ^ e *
        ∑ s : Fin n, |padHats v s - padHats w s|
      ≤ K * ((1 + n) * (1 + ‖v‖ + ‖w‖)) ^ e * ((1 + n) * ‖v - w‖) :=
        mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb e) hK)
          (hd.trans (mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)))
          (sum_nonneg fun _ _ => abs_nonneg _) (by positivity)
    _ = _ := by rw [mul_pow, pow_succ]; ring

/-- Coordinates at most d bound a prefix-pseudo-Lipschitz function by K (1 + n)^(e+1) (1 + d)^(e+1). -/
theorem PrefixPL.abs_le_of_dom {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F)
    {h : ℕ → ℝ}
    {d : ℝ} (hd0 : 0 ≤ d) (hd : ∀ s, |h s| ≤ d) : |F h| ≤ K * (1 + n) ^ (e + 1) * (1 + d) ^ (e + 1) := by
  refine (hF.2 _).trans ?_
  rw [mul_assoc, ← mul_pow]
  refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ _) hF.nonneg
  have : ∑ s : Fin n, |h s| ≤ n * d := by simpa using sum_le_sum fun (s : Fin n) (_ : s ∈ univ) => hd s
  nlinarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]

theorem PrefixPL.abs_le_euclid {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F)
    {m : ℕ}
    (v : EuclideanSpace ℝ (Fin m)) : |F (padHats v)| ≤ K * (1 + n) ^ (e + 1) * (1 + ‖v‖) ^ (e + 1) :=
  hF.abs_le_of_dom (norm_nonneg v) (abs_padHats_le v)

theorem PrefixPL.continuous {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F)
    (m : ℕ) :
    Continuous fun v : EuclideanSpace ℝ (Fin m) => F (padHats v) := by
  refine continuous_iff_continuousAt.2 fun v₀ => tendsto_iff_dist_tendsto_zero.2 <|
    squeeze_zero (fun _ => dist_nonneg) (fun w => (Real.dist_eq _ _).trans_le (hF.euclid w v₀)) ?_
  have hc : Continuous fun w : EuclideanSpace ℝ (Fin m) =>
      K * (1 + n) ^ (e + 1) * (1 + ‖w‖ + ‖v₀‖) ^ e * ‖w - v₀‖ := by fun_prop
  simpa using hc.tendsto v₀

/-- A prefix-pseudo-Lipschitz function of the padded hats is in L² of any Gaussian. -/
theorem PrefixPL.memLp_gaussian {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F)
    {m : ℕ}
    (μ : Measure (EuclideanSpace ℝ (Fin m))) [IsGaussian μ] :
    MemLp (fun v : EuclideanSpace ℝ (Fin m) => F (padHats v)) 2 μ := by
  have hg : MemLp (fun v : EuclideanSpace ℝ (Fin m) => K * (1 + n) ^ (e + 1) * (1 + ‖v‖) ^ (e + 1)) 2 μ := by
    refine (memLp_two_iff_integrable_sq (by fun_prop)).2 (((Identify.integrable_one_add_norm_pow μ
      ((e + 1) * 2)).const_mul ((K * (1 + n) ^ (e + 1)) ^ 2)).congr (ae_of_all _ fun v => ?_))
    simp only
    ring
  refine hg.of_le (hF.continuous m).aestronglyMeasurable (ae_of_all _ fun v => ?_)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (a := K * _ * _) (by have := hF.nonneg; positivity)]
  exact hF.abs_le_euclid v

/-! ### The rows -/

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- `rowInput · i` is pseudo-Lipschitz in the rows, with the program's constants. -/
theorem Spec.rowInput_pseudoLipschitz {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) {i : ℕ} (hi : i < T)
    (k : ℕ) : Limits.PseudoLipschitz (fun z : Fin k → ℝ => S.rowInput z i) L p := by
  set m : (Fin k → ℝ) → Fin i → ℝ := fun z t =>
    if h : t.val < k then (if S.outputClass t = S.inputClass i then z ⟨t, h⟩ else 0) else 0
  have hm : ∀ z, ‖m z‖ ≤ ‖z‖ := fun z => (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun t => by
    simp only [m]
    split_ifs
    · exact norm_le_pi_norm z _
    all_goals simp
  have hsub : ∀ z z', m z - m z' = m (z - z') := fun z z' => funext fun t => by
    simp only [m, Pi.sub_apply]
    split_ifs <;> simp
  intro z z'
  refine (P.pl i hi (m z) (m z')).trans ?_
  rw [hsub]
  have := P.L_nonneg
  gcongr
  exacts [hm z, hm z', hm _]

theorem Spec.rowInput_zero {k : ℕ} (i : ℕ) : S.rowInput (0 : Fin k → ℝ) i = S.σ i * S.φ i 0 0 := by
  unfold Spec.rowInput
  congr 2
  funext t
  split_ifs <;> rfl

/-- The constant of the rows of length k (coefficients at most M, biases at most B). -/
def rowK (L B M : ℝ) (p : ℕ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => rowK L B M p k + 1 + k * M * compK L B p (rowK L B M p k)

/-- The degree of the rows of length k. -/
def rowE (p : ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => compE p (rowE p k)

theorem compK_nonneg {L B K : ℝ} (hL : 0 ≤ L) (hB : 0 ≤ B) (hK : 0 ≤ K) (p : ℕ) : 0 ≤ compK L B p K := by
  unfold compK
  positivity

theorem rowK_nonneg {L B M : ℝ} (hL : 0 ≤ L) (hB : 0 ≤ B) (hM : 0 ≤ M) (p k : ℕ) : 0 ≤ rowK L B M p k := by
  induction k with
  | zero => exact le_rfl
  | succ k ih =>
    simp only [rowK]
    have := compK_nonneg hL hB ih p
    positivity

variable {S} {T : ℕ} {L B M : ℝ} {p : ℕ}

/-- The rows of length k ≤ T are prefix-pseudo-Lipschitz with uniform constants, and so are their inputs. -/
theorem Spec.prefixPL_row (P : PLProgram S T L p) (hB : 0 ≤ B) (hb : ∀ i < T, |S.σ i * S.φ i 0 0| ≤ B)
    (hM0 : 0 ≤ M) {a : ℕ → ℕ → ℝ} {k : ℕ} (hk : k ≤ T) (hM : ∀ i < k, ∀ l < i, |a i l| ≤ M) :
    (∀ t : Fin k, PrefixPL k (rowK L B M p k) (rowE p k) fun h => S.row a h k t) ∧
      ∀ i ≤ k, i < T → PrefixPL k (compK L B p (rowK L B M p k)) (compE p (rowE p k))
        fun h => S.rowInput (S.row a h k) i := by
  have hL := P.L_nonneg
  have hin : ∀ {k}, (∀ t : Fin k, PrefixPL k (rowK L B M p k) (rowE p k) fun h => S.row a h k t) →
      ∀ i ≤ k, i < T → PrefixPL k (compK L B p (rowK L B M p k)) (compE p (rowE p k))
        fun h => S.rowInput (S.row a h k) i := fun hrow i _ hi =>
    PrefixPL.comp hrow (rowK_nonneg hL hB hM0 p _) (S.rowInput_pseudoLipschitz P hi _) hL
      (by rw [S.rowInput_zero]; exact hb i hi)
  refine ⟨?_, hin ?_⟩
  all_goals
    induction k with
    | zero => exact fun t => t.elim0
    | succ k ih =>
      have ih := ih (by omega) fun i hi => hM i (by omega)
      have hK := rowK_nonneg hL hB hM0 p k
      have hC := compK_nonneg hL hB hK p
      have hE : rowE p k ≤ compE p (rowE p k) := by unfold compE; omega
      refine Fin.lastCases ?_ (fun t => ?_)
      · have hsum := PrefixPL.sum (k := k) fun i : Fin k =>
          (hin ih i i.isLt.le (by omega)).const_mul (hM k (by omega) i i.isLt)
        have hnew := ((prefixPL_coord (Nat.lt_succ_self k)).mono le_rfl le_rfl (Nat.zero_le _)).add
          (hsum.mono (Nat.le_succ k) le_rfl le_rfl)
        simp only [Spec.row, Fin.snoc_last]
        refine hnew.mono le_rfl ?_ le_rfl
        simp only [rowK]
        nlinarith
      · simp only [Spec.row, Fin.snoc_castSucc]
        refine (ih t).mono (Nat.le_succ k) ?_ hE
        simp only [rowK]
        have : 0 ≤ (k : ℝ) * M * compK L B p (rowK L B M p k) := by positivity
        linarith

/-- Every coefficient array has a bound on its first k rows. -/
theorem exists_coef_bound (a : ℕ → ℕ → ℝ)
    (k : ℕ) : ∃ M, 0 ≤ M ∧ ∀ i < k, ∀ l < i, |a i l| ≤ M := by
  refine ⟨∑ i ∈ range k, ∑ l ∈ range i, |a i l|, sum_nonneg fun _ _ => sum_nonneg fun _ _ => abs_nonneg _,
    fun i hi l hl => ?_⟩
  calc |a i l| ≤ ∑ l ∈ range i, |a i l| :=
        single_le_sum (f := fun l => |a i l|) (fun _ _ => abs_nonneg _) (mem_range.2 hl)
    _ ≤ _ := single_le_sum (f := fun i => ∑ l ∈ range i, |a i l|)
        (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _) (mem_range.2 hi)

omit [DecidableEq C] in
/-- The biases of the first T instructions have a common bound. -/
theorem exists_bias_bound (S : Spec C) (T : ℕ) : ∃ B, 0 ≤ B ∧ ∀ i < T, |S.σ i * S.φ i 0 0| ≤ B :=
  ⟨∑ i ∈ range T, |S.σ i * S.φ i 0 0|, sum_nonneg fun _ _ => abs_nonneg _, fun _ hi =>
    single_le_sum (f := fun i => |S.σ i * S.φ i 0 0|) (fun _ _ => abs_nonneg _) (mem_range.2 hi)⟩

/-- For any coefficients, the input X_i read from the first k rows is prefix-pseudo-Lipschitz in the hats. -/
theorem Spec.exists_prefixPL_rowInput (P : PLProgram S T L p) (a : ℕ → ℕ → ℝ) {k i : ℕ} (hk : k ≤ T)
    (hik : i ≤ k) (hi : i < T) : ∃ K e, PrefixPL k K e fun h => S.rowInput (S.row a h k) i := by
  obtain ⟨M, hM0, hM⟩ := exists_coef_bound a k
  obtain ⟨B, hB, hb⟩ := exists_bias_bound S T
  exact ⟨_, _, (S.prefixPL_row P hB hb hM0 hk hM).2 i hik hi⟩

/-- For any coefficients, each entry of the first k rows is prefix-pseudo-Lipschitz in the hats. -/
theorem Spec.exists_prefixPL_row (P : PLProgram S T L p) (a : ℕ → ℕ → ℝ) {k : ℕ} (hk : k ≤ T)
    (t : Fin k) :
    ∃ K e, PrefixPL k K e fun h => S.row a h k t := by
  obtain ⟨M, hM0, hM⟩ := exists_coef_bound a k
  obtain ⟨B, hB, hb⟩ := exists_bias_bound S T
  exact ⟨_, _, (S.prefixPL_row P hB hb hM0 hk hM).1 t⟩

end TensorEngine.VardimReal
