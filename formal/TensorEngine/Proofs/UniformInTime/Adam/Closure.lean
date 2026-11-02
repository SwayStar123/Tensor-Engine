/- p8 Lemmas 6–9: on the initialization event the executed Adam trajectory contracts geometrically for all time,
   with the envelopes (1.8). Two phases: before the oriented output reaches α the accumulated step stays below
   ε 2⁻²⁰ (Lemma 7); after, ‖a‖ₙ / f^{m*} does not increase (Lemma 8). -/
import TensorEngine.Proofs.UniformInTime.Adam.Secant
import TensorEngine.Proofs.UniformInTime.Adam.Constants
import TensorEngine.Proofs.UniformInTime.Adam.Update

open Finset
open scoped Matrix.Norms.L2Operator

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh

variable {n : ℕ} {η β₁ β₂ ε Y y : ℝ} {θ : ℕ → State n}

/-! ### Norm facts -/

private lemma norm₂_neg (w : Fin n → ℝ) : norm₂ (-w) = norm₂ w := by
  simp [norm₂, normalized]

private lemma norm₄_neg (w : Fin n → ℝ) : norm₄ (-w) = norm₄ w := by
  simp [norm₄]

private lemma norm₂_le_const (hn : 0 < n) {w : Fin n → ℝ} {c : ℝ} (hc : 0 ≤ c) (h : ∀ i, |w i| ≤ c) :
    norm₂ w ≤ c := by
  have hs : norm₂ w ^ 2 ≤ c ^ 2 := by
    rw [norm₂_sq, div_le_iff₀ (by exact_mod_cast hn)]
    calc ∑ i, w i ^ 2 ≤ ∑ _i : Fin n, c ^ 2 :=
          sum_le_sum fun i _ => by simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h i) 2
      _ = c ^ 2 * n := by simp [mul_comm]
  nlinarith [norm₂_nonneg w]

private lemma norm₂_mul_abs {k : ℝ} (hk : 0 ≤ k) (w : Fin n → ℝ) :
    norm₂ (fun i => k * |w i|) ≤ k * norm₂ w := by
  have hs : norm₂ (fun i => k * |w i|) ^ 2 ≤ (k * norm₂ w) ^ 2 := by
    rw [mul_pow, norm₂_sq, norm₂_sq, mul_div_assoc', mul_sum]
    simp [mul_pow]
  nlinarith [norm₂_nonneg (fun i => k * |w i|), mul_nonneg hk (norm₂_nonneg w)]

/-- The fourth norm of a vector entrywise within c of one with ‖·‖ₙ ≤ 5/4 and ‖·‖₄,ₙ ≤ 2. -/
private lemma norm₄_near (hn : 0 < n) {v w : Fin n → ℝ} {c : ℝ} (hc : 0 ≤ c) (hv : norm₂ v ≤ 5 / 4)
    (hv4 : norm₄ v ≤ 2) (h : ∀ i, |w i - v i| ≤ c) : norm₄ w ≤ 2 + c := by
  have hw : ∀ i, w i ^ 2 ≤ v i ^ 2 + 2 * c * |v i| + c ^ 2 := by
    intro i
    have h1 : |w i| ≤ |v i| + c := by
      have := abs_sub_abs_le_abs_sub (w i) (v i)
      linarith [h i]
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
    rw [sq_abs] at h2
    nlinarith [sq_abs (v i)]
  have hsq : norm₂ (fun i => w i ^ 2) ≤
      norm₂ ((fun i => v i ^ 2) + (fun i => 2 * c * |v i|) + fun _ => c ^ 2) := by
    refine norm₂_le_of_sq _ _ fun i => ?_
    simp only [Pi.add_apply]
    exact pow_le_pow_left₀ (sq_nonneg _) (hw i) 2
  have h4 : norm₂ (fun i => v i ^ 2) ≤ 4 := by
    have h2 : norm₄ v ^ 2 = norm₂ (fun i => v i ^ 2) := Real.sq_sqrt (norm₂_nonneg _)
    nlinarith [mul_le_mul hv4 hv4 (Real.sqrt_nonneg _ : (0 : ℝ) ≤ norm₄ v) (by norm_num : (0 : ℝ) ≤ 2)]
  have hm := norm₂_mul_abs (by positivity : 0 ≤ 2 * c) v
  have hk := norm₂_le_const hn (w := fun _ => c ^ 2) (sq_nonneg c) fun _ => (abs_of_nonneg (sq_nonneg c)).le
  have ht := norm₂_add ((fun i => v i ^ 2) + fun i => 2 * c * |v i|) fun _ => c ^ 2
  have ht' := norm₂_add (fun i => v i ^ 2) fun i => 2 * c * |v i|
  have hfin : norm₂ (fun i => w i ^ 2) ≤ (2 + c) ^ 2 := by nlinarith
  calc norm₄ w ≤ Real.sqrt ((2 + c) ^ 2) := Real.sqrt_le_sqrt hfin
    _ = 2 + c := Real.sqrt_sq (by positivity)

private lemma frob_add' (M N : Matrix (Fin n) (Fin n) ℝ) : frob (M + N) ≤ frob M + frob N :=
  norm_add_le (WithLp.toLp 2 (fun ij : Fin n × Fin n => M ij.1 ij.2))
    (WithLp.toLp 2 (fun ij : Fin n × Fin n => N ij.1 ij.2))

/-- Cauchy–Schwarz: f ≤ ‖a‖ₙ ‖z‖ₙ. -/
private lemma out_le (θ : State n) : out θ ≤ norm₂ (a θ) * norm₂ (z θ) := by
  have hcs := sum_mul_sq_le_sq_mul_sq univ (a θ) (z θ)
  have h2 : out θ ^ 2 ≤ (norm₂ (a θ) * norm₂ (z θ)) ^ 2 := by
    rw [mul_pow, norm₂_sq, norm₂_sq, out, div_pow, div_mul_div_comm, ← sq]
    exact div_le_div_of_nonneg_right hcs (sq_nonneg _)
  nlinarith [mul_nonneg (norm₂_nonneg (a θ)) (norm₂_nonneg (z θ))]

/-! ### Accumulated step -/

private lemma Ssum_succ (R : ℕ → ℝ) (t : ℕ) : Ssum η β₁ R (t + 1) = Ssum η β₁ R t + η * Hm β₁ R t :=
  sum_range_succ _ _

private lemma Hm_nonneg (hβ₁ : 0 ≤ β₁) {R : ℕ → ℝ} {t : ℕ} (h : ∀ s ≤ t, 0 < R s) : 0 ≤ Hm β₁ R t :=
  sum_nonneg fun s hs => mul_nonneg (piW_nonneg hβ₁) (h s (Nat.lt_succ_iff.1 (mem_range.1 hs))).le

private lemma Ssum_mono (hη : 0 ≤ η) (hβ₁ : 0 ≤ β₁) {R : ℕ → ℝ} {s t : ℕ} (hst : s ≤ t)
    (h : ∀ j ≤ t, 0 < R j) : Ssum η β₁ R s ≤ Ssum η β₁ R t :=
  sum_le_sum_of_subset_of_nonneg (range_mono hst) fun _ hj _ =>
    mul_nonneg hη (Hm_nonneg hβ₁ fun k hk => h k (hk.trans (mem_range.1 hj).le))

private lemma Ssum_nonneg (hη : 0 ≤ η) (hβ₁ : 0 ≤ β₁) {R : ℕ → ℝ} {t : ℕ} (h : ∀ j ≤ t, 0 < R j) :
    0 ≤ Ssum η β₁ R t :=
  (sum_range_zero _).ge.trans (Ssum_mono hη hβ₁ (Nat.zero_le t) h)

/-- (5.8) summed: the path from θ₀ is controlled by S_t while the envelopes hold before t. -/
private lemma path_bounds (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η) (hβ₁ : 0 ≤ β₁)
    (hβ₂ : 0 ≤ β₂) {Ma Pa : ℝ} {t : ℕ} (hpos : ∀ s < t, 0 < y - out (θ s))
    (ha : ∀ s < t, norm₂ (a (θ s)) ≤ Ma) (hA : ∀ s < t, ‖A (θ s)‖ ≤ Pa) :
    (∀ i, |a (θ t) i - a (θ 0) i| ≤ Ssum η β₁ (fun s => y - out (θ s)) t / ε) ∧
    frob (A (θ t) - A (θ 0)) ≤ Ssum η β₁ (fun s => y - out (θ s)) t / ε * Ma ∧
    norm₂ (u (θ t) - u (θ 0)) ≤ Ssum η β₁ (fun s => y - out (θ s)) t / ε * (Pa * Ma) := by
  induction t with
  | zero =>
    simp [Ssum, frob, norm₂, normalized]
    rfl
  | succ t ih =>
    obtain ⟨ia, iA, iu⟩ := ih (fun s hs => hpos s (hs.trans t.lt_succ_self))
      (fun s hs => ha s (hs.trans t.lt_succ_self)) (fun s hs => hA s (hs.trans t.lt_succ_self))
    obtain ⟨sa, sA, su⟩ := step_bounds hn hT hε hη hβ₁ hβ₂ (fun s hs => hpos s (Nat.lt_succ_of_le hs))
      (fun s hs => ha s (Nat.lt_succ_of_le hs)) (fun s hs => hA s (Nat.lt_succ_of_le hs))
    rw [Ssum_succ, add_div, add_mul]
    refine ⟨fun i => ?_, ?_, ?_⟩
    · have := abs_sub_le (a (θ (t + 1)) i) (a (θ t) i) (a (θ 0) i)
      linarith [sa i, ia i]
    · rw [← sub_add_sub_cancel (A (θ (t + 1))) (A (θ t))]
      linarith [frob_add' (A (θ (t + 1)) - A (θ t)) (A (θ t) - A (θ 0))]
    · rw [← sub_add_sub_cancel (u (θ (t + 1))) (u (θ t))]
      linarith [norm₂_add (u (θ (t + 1)) - u (θ t)) (u (θ t) - u (θ 0))]

/-- Readout and hidden-matrix envelopes along a path that stays within c (entrywise) and c Ma (Frobenius). -/
private lemma near_init (hn : 0 < n) {θ₀ θ' : State n} (hE : InitEvent ε Y θ₀) {c Ma : ℝ} (hc : 0 ≤ c)
    (ha : ∀ i, |a θ' i - a θ₀ i| ≤ c) (hA : frob (A θ' - A θ₀) ≤ c * Ma) :
    norm₂ (a θ') ≤ 5 / 4 + c ∧ norm₄ (a θ') ≤ 2 + c ∧ ‖A θ'‖ ≤ 8 + c * Ma := by
  refine ⟨?_, norm₄_near hn hc hE.readout hE.fourth ha, ?_⟩
  · have h1 := norm₂_add (a θ₀) (a θ' - a θ₀)
    rw [add_sub_cancel] at h1
    linarith [hE.readout, norm₂_le_const hn (w := a θ' - a θ₀) hc ha]
  · have := norm_sub_norm_le (A θ') (A θ₀)
    linarith [hE.operator, op_le_frob (A θ' - A θ₀)]

/-! ### Lemma 7: the small-path estimate -/

private lemma feature_init {θ₀ : State n} (hE : InitEvent ε Y θ₀) : (2 ^ 7 : ℝ)⁻¹ ≤ norm₂ (z θ₀) := by
  have h := hE.feature
  have h0 := norm₂_nonneg (z θ₀)
  nlinarith

/-- p8 Lemma 7: if S_t ≤ ε 2⁻²⁰ then ‖a_t‖ₙ ≤ 2, ‖a_t‖₄,ₙ ≤ 2 + 2⁻²⁰, ‖A_t‖ ≤ 9 and ‖z_t‖ₙ ≥ 2⁻⁸. -/
private lemma small_path (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 ≤ η) (hβ₁ : 0 ≤ β₁)
    (hβ₂ : 0 ≤ β₂) (hE : InitEvent ε Y (θ 0)) {t : ℕ} (hpos : ∀ s ≤ t, 0 < y - out (θ s))
    (hS : Ssum η β₁ (fun s => y - out (θ s)) t ≤ ε * (2 ^ 20 : ℝ)⁻¹) :
    norm₂ (a (θ t)) ≤ 2 ∧ norm₄ (a (θ t)) ≤ 2 + (2 ^ 20 : ℝ)⁻¹ ∧ ‖A (θ t)‖ ≤ 9 ∧
      (2 ^ 8 : ℝ)⁻¹ ≤ norm₂ (z (θ t)) := by
  have hc : ∀ s ≤ t, Ssum η β₁ (fun s => y - out (θ s)) s / ε ≤ (2 ^ 20 : ℝ)⁻¹ := fun s hs => by
    rw [div_le_iff₀ hε]
    linarith [Ssum_mono hη hβ₁ hs hpos]
  have hc0 : ∀ s ≤ t, 0 ≤ Ssum η β₁ (fun s => y - out (θ s)) s / ε := fun s hs =>
    div_nonneg (Ssum_nonneg hη hβ₁ fun j hj => hpos j (hj.trans hs)) hε.le
  have env : ∀ s ≤ t, norm₂ (a (θ s)) ≤ 2 ∧ ‖A (θ s)‖ ≤ 9 := by
    intro s
    induction s using Nat.strong_induction_on with
    | _ s ih =>
      intro hs
      obtain ⟨pa, pA, -⟩ := path_bounds (Ma := 2) (Pa := 9) hn hT hε hη hβ₁ hβ₂
        (fun j hj => hpos j (hj.le.trans hs)) (fun j hj => (ih j hj (hj.le.trans hs)).1)
        (fun j hj => (ih j hj (hj.le.trans hs)).2)
      obtain ⟨n2, -, nA⟩ := near_init hn hE (hc0 s hs) pa pA
      have := hc s hs
      exact ⟨by linarith, by linarith⟩
  obtain ⟨pa, pA, pu⟩ := path_bounds (Ma := 2) (Pa := 9) hn hT hε hη hβ₁ hβ₂ (fun j hj => hpos j hj.le)
    (fun j hj => (env j hj.le).1) (fun j hj => (env j hj.le).2)
  obtain ⟨n2, n4, nA⟩ := near_init hn hE (hc0 t le_rfl) pa pA
  have hct := hc t le_rfl
  have hct0 := hc0 t le_rfl
  set c := Ssum η β₁ (fun s => y - out (θ s)) t / ε
  have he : h (θ t) - h (θ 0) = (fun i => ∑ j, A (θ 0) i j * (x (θ t) j - x (θ 0) j)) +
      fun i => ∑ j, (A (θ t) - A (θ 0)) i j * x (θ t) j := by
    funext i
    simp only [h, Pi.add_apply, Pi.sub_apply, Matrix.sub_apply, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  have hh : norm₂ (h (θ t) - h (θ 0)) ≤ 146 * c := by
    rw [he]
    refine (norm₂_add _ _).trans ?_
    have h1 : norm₂ (fun i => ∑ j, A (θ 0) i j * (x (θ t) j - x (θ 0) j)) ≤
        ‖A (θ 0)‖ * norm₂ (fun j => x (θ t) j - x (θ 0) j) := norm₂_mat _ _
    have h2 : norm₂ (fun i => ∑ j, (A (θ t) - A (θ 0)) i j * x (θ t) j) ≤
        ‖A (θ t) - A (θ 0)‖ * norm₂ (x (θ t)) := norm₂_mat _ _
    have hx : norm₂ (fun j => x (θ t) j - x (θ 0) j) ≤ c * (9 * 2) := (norm₂_tanh_sub _ _).trans pu
    have m1 := mul_le_mul hE.operator hx (norm₂_nonneg _) (by norm_num)
    have hx1 : norm₂ (x (θ t)) ≤ 1 := norm₂_tanh hn _
    have m2 := mul_le_mul ((op_le_frob _).trans pA) hx1 (norm₂_nonneg _)
      (by positivity : 0 ≤ c * 2)
    linarith
  have hz := norm₂_add (z (θ t)) (z (θ 0) - z (θ t))
  rw [add_sub_cancel] at hz
  have hz' : norm₂ (z (θ 0) - z (θ t)) ≤ norm₂ (h (θ t) - h (θ 0)) := by
    rw [← neg_sub (h (θ 0)) (h (θ t)), norm₂_neg]
    exact norm₂_tanh_sub _ _
  have := feature_init hE
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-! ### Lemma 6: progress and slow residual decrease -/

/-- The hypotheses of p8 Lemma 5 through time t, with the envelopes (1.8) and ‖z‖ₙ ≥ ν. -/
private structure Good (β₁ ε Y y : ℝ) (θ : ℕ → State n) (t : ℕ) : Prop where
  pos : ∀ s ≤ t, 0 < y - out (θ s)
  le : ∀ s ≤ t, y - out (θ s) ≤ Rc Y
  ratio : ∀ s < t, (1 - (1 - β₁) / 4) * (y - out (θ s)) ≤ y - out (θ (s + 1)) ∧
    y - out (θ (s + 1)) ≤ y - out (θ s)
  a2 : ∀ s ≤ t, norm₂ (a (θ s)) ≤ Mc ε Y / 2
  a4 : ∀ s ≤ t, norm₄ (a (θ s)) ≤ Lc ε Y
  op : ∀ s ≤ t, ‖A (θ s)‖ ≤ Pc ε Y
  feat : ∀ s ≤ t, nu ε Y ≤ norm₂ (z (θ s))

private lemma forall_le_succ {P : ℕ → Prop} {t : ℕ} (h : ∀ s ≤ t, P s) (h' : P (t + 1)) :
    ∀ s ≤ t + 1, P s := fun s hs =>
  (Nat.of_le_succ hs).elim (h s) fun e => e ▸ h'

/-- p8 Lemma 6: with ℓ = η H_t, 0 ≤ ℓ ≤ ε 2⁻²⁵, the progress (6.1), the readout step (6.2), the ratio (6.4) and
    the contraction (6.5). -/
private lemma progress (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hη : 0 < η) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hY : 1 ≤ Y) (hη0 : η ≤ eta0 ε β₁ Y) {t : ℕ} (hG : Good β₁ ε Y y θ t) :
    0 ≤ η * Hm β₁ (fun s => y - out (θ s)) t ∧ η * Hm β₁ (fun s => y - out (θ s)) t ≤ ε * (2 ^ 25 : ℝ)⁻¹ ∧
    η * Hm β₁ (fun s => y - out (θ s)) t * norm₂ (z (θ t)) ^ 2 / (2 * Ds ε Y) ≤ out (θ (t + 1)) - out (θ t) ∧
    norm₂ (a (θ (t + 1)) - a (θ t)) ≤ 2 * (η * Hm β₁ (fun s => y - out (θ s)) t) * norm₂ (z (θ t)) / ε ∧
    ((1 - (1 - β₁) / 4) * (y - out (θ t)) ≤ y - out (θ (t + 1)) ∧ y - out (θ (t + 1)) ≤ y - out (θ t)) ∧
    y - out (θ (t + 1)) ≤ lam ε Y η * (y - out (θ t)) := by
  obtain ⟨hD, -, -, hM, hν, -⟩ := consts_pos hε hY
  obtain ⟨e1, e2, e3, e4, e5, -⟩ := eta_consequences hε hβ₁' hY hη hη0
  obtain ⟨mR, mRb, m43, -⟩ := momentum_bounds hβ₁ hβ₁' hG.pos hG.le hG.ratio
  have sec := secant hn hT hε hη hβ₁ hβ₁' hβ₂ hG.pos hG.le hG.ratio
    (fun s hs => (hG.a2 s hs).trans (by linarith)) hG.a4 hG.op e1
  have hB : Bf (Mc ε Y) (Pc ε Y) = Bc ε Y := rfl
  have hC : Cf (Mc ε Y) (Lc ε Y) (Pc ε Y) = Cc ε Y := rfl
  have hDs : ε + Rc Y = Ds ε Y := rfl
  rw [hB, hC, hDs] at sec
  obtain ⟨lo, up, st⟩ := sec
  set H := Hm β₁ (fun s => y - out (θ s)) t
  set Z := norm₂ (z (θ t))
  have hR := hG.pos t le_rfl
  have hZ := hG.feat t le_rfl
  have hℓ : 0 ≤ η * H := mul_nonneg hη.le (hR.le.trans mR)
  have hνZ : nu ε Y ^ 2 / (2 * Ds ε Y) ≤ Z ^ 2 / (2 * Ds ε Y) := by gcongr
  have hsplit : Z ^ 2 / (2 * Ds ε Y) = Z ^ 2 / Ds ε Y / 2 := by rw [div_div, mul_comm]
  have hlo : η * H * Z ^ 2 / (2 * Ds ε Y) ≤ out (θ (t + 1)) - out (θ t) :=
    calc η * H * Z ^ 2 / (2 * Ds ε Y) = η * H * (Z ^ 2 / (2 * Ds ε Y)) := by ring
      _ ≤ η * H * (Z ^ 2 / Ds ε Y - Cc ε Y / ε * Real.sqrt (4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁)))) :=
        mul_le_mul_of_nonneg_left (by linarith) hℓ
      _ ≤ _ := lo
  have hlo0 : 0 ≤ η * H * Z ^ 2 / (2 * Ds ε Y) := by positivity
  have hup : out (θ (t + 1)) - out (θ t) ≤ (1 - β₁) / 4 * (y - out (θ t)) := by
    have k : 0 ≤ η * Bc ε Y ^ 2 / ε := by positivity
    have h1 := mul_le_mul_of_nonneg_right m43 k
    have h2 := mul_le_mul_of_nonneg_left e4 hR.le
    have h3 : η * H * Bc ε Y ^ 2 / ε = H * (η * Bc ε Y ^ 2 / ε) := by ring
    have h4 : 4 * η * Bc ε Y ^ 2 / (3 * ε) = 4 / 3 * (η * Bc ε Y ^ 2 / ε) := by ring
    rw [h4] at h2
    nlinarith
  have hcon : η * (y - out (θ t)) * nu ε Y ^ 2 / (2 * Ds ε Y) ≤ η * H * Z ^ 2 / (2 * Ds ε Y) :=
    div_le_div_of_nonneg_right (mul_le_mul (mul_le_mul_of_nonneg_left mR hη.le)
      (pow_le_pow_left₀ hν.le hZ 2) (sq_nonneg _) hℓ) (by positivity)
  have hst : norm₂ (a (θ (t + 1)) - a (θ t)) ≤ 2 * (η * H) * Z / ε :=
    calc _ ≤ η * H / ε * (Z + (Pc ε Y + 1) * (4 * η * Rc Y * Bc ε Y / (ε * (1 - β₁)))) := st
      _ ≤ η * H / ε * (Z + Z) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ = _ := by ring
  refine ⟨hℓ, (mul_le_mul_of_nonneg_left mRb hη.le).trans e5, hlo, hst, ⟨by linarith, by linarith⟩, ?_⟩
  unfold lam
  have : η * nu ε Y ^ 2 / (2 * Ds ε Y) * (y - out (θ t)) = η * (y - out (θ t)) * nu ε Y ^ 2 / (2 * Ds ε Y) := by
    ring
  linarith

/-! ### Lemma 8: the readout invariant after the anchor -/

/-- p8 Lemma 8 (8.2) and Bernoulli: N' ≤ N (f'/f)^m from f ≤ N Z, progress and the readout step. -/
private lemma bernoulli_step {N N' f f' ℓ Z D : ℝ} {m : ℕ} (hε : 0 < ε) (hD : 0 < D) (hf : 0 < f) (hN : 0 ≤ N)
    (hℓ : 0 ≤ ℓ) (hZ : 0 ≤ Z) (hcs : f ≤ N * Z) (hprog : ℓ * Z ^ 2 / (2 * D) ≤ f' - f)
    (hstep : N' ≤ N + 2 * ℓ * Z / ε) (hm : 4 * D / ε ≤ m) : N' ≤ N * (f' / f) ^ m := by
  have hΔ : 0 ≤ f' - f := le_trans (by positivity) hprog
  have h1 : ℓ * Z ^ 2 ≤ 2 * D * (f' - f) := by
    rw [div_le_iff₀ (by positivity)] at hprog
    linarith
  have h2 : 2 * ℓ * Z / ε * f ≤ m * (f' - f) * N := by
    have k : 0 ≤ 2 * ℓ * Z / ε := by positivity
    have hm' : 4 * D ≤ m * ε := by rwa [div_le_iff₀ hε] at hm
    calc 2 * ℓ * Z / ε * f ≤ 2 * ℓ * Z / ε * (N * Z) := mul_le_mul_of_nonneg_left hcs k
      _ = 2 * (ℓ * Z ^ 2) * N / ε := by ring
      _ ≤ 2 * (2 * D * (f' - f)) * N / ε := by gcongr
      _ = 4 * D * ((f' - f) * N) / ε := by ring
      _ ≤ m * ε * ((f' - f) * N) / ε := by gcongr
      _ = m * (f' - f) * N := by field_simp
  have h3 : 2 * ℓ * Z / ε ≤ N * (m * ((f' - f) / f)) := by
    rw [← le_div_iff₀ hf] at h2
    calc _ ≤ m * (f' - f) * N / f := h2
      _ = _ := by ring
  have hb := one_add_mul_le_pow (a := (f' - f) / f) (by linarith [div_nonneg hΔ hf.le]) m
  have he : 1 + (f' - f) / f = f' / f := by
    field_simp
    ring
  rw [he] at hb
  calc N' ≤ N * (1 + m * ((f' - f) / f)) := by linarith
    _ ≤ N * (f' / f) ^ m := mul_le_mul_of_nonneg_left hb hN

/-! ### Lemma 9: the two-phase induction -/

/-- The phase data (8.3) before the anchor and (8.7), (8.9) after it, as per-time bounds. -/
private def Phase (η β₁ ε Y y : ℝ) (θ : ℕ → State n) (t : ℕ) : Prop :=
  (out (θ t) < alpha ε Y ∧
      Ssum η β₁ (fun s => y - out (θ s)) t ≤ 2 ^ 17 * Ds ε Y * (out (θ t) + alpha ε Y / 4)) ∨
    (alpha ε Y ≤ out (θ t) ∧
      Ssum η β₁ (fun s => y - out (θ s)) t ≤
        12 * ε * (2 ^ 26 : ℝ)⁻¹ + 2 * Ds ε Y / nu ε Y ^ 2 * (out (θ t) - alpha ε Y) ∧
      norm₂ (a (θ t)) ≤ 2 * (out (θ t) / alpha ε Y) ^ mstar ε Y)

/-- One step of the induction: the phase data and the envelopes at t + 1. -/
private lemma phase_step (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y)
    (hE : InitEvent ε Y (θ 0)) {t : ℕ} (hG : Good β₁ ε Y y θ t) (hP : Phase η β₁ ε Y y θ t) :
    Phase η β₁ ε Y y θ (t + 1) ∧ norm₂ (a (θ (t + 1))) ≤ Mc ε Y / 2 ∧ norm₄ (a (θ (t + 1))) ≤ Lc ε Y ∧
      ‖A (θ (t + 1))‖ ≤ Pc ε Y ∧ nu ε Y ≤ norm₂ (z (θ (t + 1))) := by
  obtain ⟨hD, hα, -, hM, hν, hν8, hS, hL, hP16, -, -, -, -, hm⟩ := consts_pos hε hY
  obtain ⟨p1, p2, p3, p4, p5⟩ := phase_arith hε hY
  obtain ⟨hℓ, hℓR, hlo, hst, ⟨hr1, -⟩, -⟩ := progress hn hT hε hη hβ₁ hβ₁' hβ₂ hY hη0 hG
  have hR := hG.pos t le_rfl
  have hpos : ∀ s ≤ t + 1, 0 < y - out (θ s) :=
    forall_le_succ hG.pos (by nlinarith [mul_pos (by linarith : (0 : ℝ) < 1 - (1 - β₁) / 4) hR])
  have hSs := Ssum_succ (η := η) (β₁ := β₁) (fun s => y - out (θ s)) t
  have hyY : y ≤ Y := (le_abs_self y).trans hy
  have hfy : out (θ (t + 1)) < y := by linarith [hpos (t + 1) le_rfl]
  have hΔ : 0 ≤ out (θ (t + 1)) - out (θ t) := le_trans (by positivity) hlo
  set S := Ssum η β₁ (fun s => y - out (θ s))
  set ℓ := η * Hm β₁ (fun s => y - out (θ s)) t
  have small : S (t + 1) ≤ ε * (2 ^ 20 : ℝ)⁻¹ → norm₂ (a (θ (t + 1))) ≤ 2 ∧ norm₄ (a (θ (t + 1))) ≤ Lc ε Y ∧
      ‖A (θ (t + 1))‖ ≤ Pc ε Y ∧ nu ε Y ≤ norm₂ (z (θ (t + 1))) := fun h => by
    obtain ⟨a2, a4, aA, az⟩ := small_path hn hT hε hη.le hβ₁ hβ₂ hE hpos h
    exact ⟨a2, by linarith, by linarith, by linarith⟩
  rcases hP with ⟨hfα, hSt⟩ | ⟨hfα, hSt, hN⟩
  · -- Phase I (8.4)–(8.6)
    have hS10 : S t ≤ 10 * ε * (2 ^ 26 : ℝ)⁻¹ := by
      have := mul_le_mul_of_nonneg_left (by linarith : out (θ t) + alpha ε Y / 4 ≤ 5 / 4 * alpha ε Y)
        (by positivity : (0 : ℝ) ≤ 2 ^ 17 * Ds ε Y)
      linarith
    have hz := (small_path hn hT hε hη.le hβ₁ hβ₂ hE hG.pos (by linarith)).2.2.2
    have hℓD : ℓ ≤ 2 ^ 17 * Ds ε Y * (out (θ (t + 1)) - out (θ t)) := by
      rw [div_le_iff₀ (by positivity)] at hlo
      have : (2 ^ 16 : ℝ)⁻¹ ≤ norm₂ (z (θ t)) ^ 2 := by nlinarith
      nlinarith [mul_le_mul_of_nonneg_left this hℓ]
    rcases lt_or_ge (out (θ (t + 1))) (alpha ε Y) with hfα' | hfα'
    · have hS' : S (t + 1) ≤ 2 ^ 17 * Ds ε Y * (out (θ (t + 1)) + alpha ε Y / 4) := by linarith
      obtain ⟨a2, rest⟩ := small (by
        have := mul_le_mul_of_nonneg_left (by linarith : out (θ (t + 1)) + alpha ε Y / 4 ≤ 5 / 4 * alpha ε Y)
          (by positivity : (0 : ℝ) ≤ 2 ^ 17 * Ds ε Y)
        linarith)
      exact ⟨Or.inl ⟨hfα', hS'⟩, by linarith, rest⟩
    · have hS' : S (t + 1) ≤ 12 * ε * (2 ^ 26 : ℝ)⁻¹ := by linarith
      obtain ⟨a2, rest⟩ := small (by linarith)
      have hk : 0 ≤ 2 * Ds ε Y / nu ε Y ^ 2 * (out (θ (t + 1)) - alpha ε Y) :=
        mul_nonneg (by positivity) (by linarith)
      have hpow : 1 ≤ (out (θ (t + 1)) / alpha ε Y) ^ mstar ε Y := one_le_pow₀ ((one_le_div hα).2 hfα')
      exact ⟨Or.inr ⟨hfα', by linarith, by linarith⟩, by linarith, rest⟩
  · -- Phase II (8.7)–(8.11)
    have hz := hG.feat t le_rfl
    have hfα' : alpha ε Y ≤ out (θ (t + 1)) := by linarith
    have hℓD : ℓ ≤ 2 * Ds ε Y / nu ε Y ^ 2 * (out (θ (t + 1)) - out (θ t)) := by
      rw [div_le_iff₀ (by positivity)] at hlo
      rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
      linarith [mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hν.le hz 2) hℓ]
    have hS' : S (t + 1) ≤ 12 * ε * (2 ^ 26 : ℝ)⁻¹ + 2 * Ds ε Y / nu ε Y ^ 2 * (out (θ (t + 1)) - alpha ε Y) := by
      linarith
    have hN' : norm₂ (a (θ (t + 1))) ≤ 2 * (out (θ (t + 1)) / alpha ε Y) ^ mstar ε Y := by
      have hstep := norm₂_add (a (θ t)) (a (θ (t + 1)) - a (θ t))
      rw [add_sub_cancel] at hstep
      have hft : 0 < out (θ t) := by linarith
      have hb := bernoulli_step (N' := norm₂ (a (θ (t + 1)))) hε hD hft (norm₂_nonneg _) hℓ (norm₂_nonneg _)
        (out_le (θ t)) hlo (by linarith) hm
      have he : (out (θ t) / alpha ε Y) ^ mstar ε Y * (out (θ (t + 1)) / out (θ t)) ^ mstar ε Y =
          (out (θ (t + 1)) / alpha ε Y) ^ mstar ε Y := by
        rw [← mul_pow]
        congr 1
        field_simp
      calc _ ≤ norm₂ (a (θ t)) * (out (θ (t + 1)) / out (θ t)) ^ mstar ε Y := hb
        _ ≤ 2 * (out (θ t) / alpha ε Y) ^ mstar ε Y * (out (θ (t + 1)) / out (θ t)) ^ mstar ε Y :=
          mul_le_mul_of_nonneg_right hN (pow_nonneg (div_nonneg (by linarith) hft.le) _)
        _ = _ := by rw [mul_assoc, he]
    have hM2 : norm₂ (a (θ (t + 1))) ≤ Mc ε Y / 2 := by
      rw [p2]
      exact hN'.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (div_nonneg (by linarith) hα.le)
        (div_le_div_of_nonneg_right (by linarith) hα.le) _) (by norm_num))
    have hZ' : nu ε Y ≤ norm₂ (z (θ (t + 1))) := by
      refine le_of_not_gt fun hlt => ?_
      have hνM : nu ε Y * Mc ε Y = alpha ε Y := div_mul_cancel₀ _ (by positivity)
      have := mul_le_mul hM2 hlt.le (norm₂_nonneg _) (by positivity)
      linarith [out_le (θ (t + 1))]
    have hSb : S (t + 1) ≤ Sbar ε Y / 2 := by
      have := mul_le_mul_of_nonneg_left (by linarith : out (θ (t + 1)) - alpha ε Y ≤ Y)
        (by positivity : (0 : ℝ) ≤ 2 * Ds ε Y / nu ε Y ^ 2)
      have : 2 * Ds ε Y / nu ε Y ^ 2 * Y = 2 * Ds ε Y * Y / nu ε Y ^ 2 := by ring
      linarith
    have hS0 : 0 ≤ S (t + 1) := Ssum_nonneg hη.le hβ₁ hpos
    obtain ⟨pa, pA, -⟩ := path_bounds (Ma := Mc ε Y / 2) (Pa := Pc ε Y) hn hT hε hη.le hβ₁ hβ₂
      (fun s hs => hpos s hs.le) (fun s hs => hG.a2 s (Nat.lt_succ_iff.1 hs))
      (fun s hs => hG.op s (Nat.lt_succ_iff.1 hs))
    obtain ⟨-, n4, nA⟩ := near_init hn hE (div_nonneg hS0 hε.le) pa pA
    have hc : S (t + 1) / ε ≤ Sbar ε Y / (2 * ε) :=
      calc S (t + 1) / ε ≤ Sbar ε Y / 2 / ε := div_le_div_of_nonneg_right hSb hε.le
        _ = _ := div_div _ _ _
    have hcM := mul_le_mul_of_nonneg_right hc (by positivity : (0 : ℝ) ≤ Mc ε Y / 2)
    have hMS : Sbar ε Y / (2 * ε) * (Mc ε Y / 2) = Mc ε Y * Sbar ε Y / (2 * ε) / 2 := by ring
    have hMS0 : 0 ≤ Mc ε Y * Sbar ε Y / (2 * ε) := by positivity
    have hA' : ‖A (θ (t + 1))‖ ≤ Pc ε Y := by
      refine nA.trans ((add_le_add le_rfl hcM).trans ?_)
      rw [hMS]
      linarith only [p5, hMS0]
    exact ⟨Or.inr ⟨hfα', hS', hN'⟩, hM2, by linarith only [n4, hc, p4], hA', hZ'⟩

/-- The initial envelopes (1.8) on E_n. -/
private lemma init_env (hε : 0 < ε) (hY : 1 ≤ Y) {θ₀ : State n} (hE : InitEvent ε Y θ₀) :
    norm₂ (a θ₀) ≤ Mc ε Y / 2 ∧ norm₄ (a θ₀) ≤ Lc ε Y ∧ ‖A θ₀‖ ≤ Pc ε Y ∧ nu ε Y ≤ norm₂ (z θ₀) := by
  obtain ⟨-, -, -, hM, -, hν8, -, hL, hP, -⟩ := consts_pos hε hY
  have := feature_init hE
  exact ⟨by linarith [hE.readout], by linarith [hE.fourth], by linarith [hE.operator], by linarith⟩

/-- p8 Lemma 9 in the oriented frame f_0 < y: every time is good and carries its phase data. -/
private lemma oriented_good (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y)
    (hE : InitEvent ε Y (θ 0)) (hlt : out (θ 0) < y) (t : ℕ) :
    Good β₁ ε Y y θ t ∧ Phase η β₁ ε Y y θ t := by
  obtain ⟨hD, hα, hα40, -⟩ := consts_pos hε hY
  have hf0 := abs_le.1 hE.output
  induction t with
  | zero =>
    obtain ⟨e2, e4, eA, ez⟩ := init_env hε hY hE
    have hy' := le_abs_self y
    refine ⟨⟨?_, ?_, fun s hs => absurd hs (Nat.not_lt_zero s), ?_, ?_, ?_, ?_⟩, Or.inl ⟨by linarith, ?_⟩⟩ <;>
      try (intro s hs; obtain rfl := Nat.le_zero.1 hs)
    · linarith
    · unfold Rc
      linarith
    · exact e2
    · exact e4
    · exact eA
    · exact ez
    · rw [Ssum, sum_range_zero]
      exact mul_nonneg (by positivity) (by linarith)
  | succ t ih =>
    obtain ⟨hG, hP⟩ := ih
    obtain ⟨-, -, -, -, hr, -⟩ := progress hn hT hε hη hβ₁ hβ₁' hβ₂ hY hη0 hG
    obtain ⟨hP', a2, a4, aA, az⟩ := phase_step hn hT hε hβ₁ hβ₁' hβ₂ hY hy hη hη0 hE hG hP
    have hR := hG.pos t le_rfl
    refine ⟨⟨forall_le_succ hG.pos ?_, forall_le_succ hG.le ?_,
      fun s hs => (Nat.lt_succ_iff_lt_or_eq.1 hs).elim (hG.ratio s) fun e => e ▸ hr,
      forall_le_succ hG.a2 a2, forall_le_succ hG.a4 a4, forall_le_succ hG.op aA, forall_le_succ hG.feat az⟩, hP'⟩
    · nlinarith [mul_pos (by linarith : (0 : ℝ) < 1 - (1 - β₁) / 4) hR]
    · linarith [hG.le t le_rfl]

/-- The theorem in the oriented frame f_0 < y. -/
private lemma oriented (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y)
    (hE : InitEvent ε Y (θ 0)) (hlt : out (θ 0) < y) (t : ℕ) :
    |out (θ t) - y| ≤ |out (θ 0) - y| * lam ε Y η ^ t ∧
    (out (θ (t + 1)) - out (θ t)) * (y - out (θ 0)) ≥ 0 ∧
    (out (θ 0) ≠ y → (y - out (θ t)) * (y - out (θ 0)) > 0) ∧
    |out (θ t)| ≤ Y ∧
    norm₂ (a (θ t)) ≤ Mc ε Y / 2 ∧ norm₄ (a (θ t)) ≤ Lc ε Y ∧ ‖A (θ t)‖ ≤ Pc ε Y ∧ nu ε Y ≤ norm₂ (z (θ t)) := by
  obtain ⟨-, hα, hα40, -⟩ := consts_pos hε hY
  obtain ⟨-, -, -, -, -, hlam0, hlam1⟩ := eta_consequences hε hβ₁' hY hη hη0
  have good := oriented_good hn hT hε hβ₁ hβ₁' hβ₂ hY hy hη hη0 hE hlt
  have prog := fun s => progress hn hT hε hη hβ₁ hβ₁' hβ₂ hY hη0 (good s).1
  have geo : ∀ s, y - out (θ s) ≤ (y - out (θ 0)) * lam ε Y η ^ s := by
    intro s
    induction s with
    | zero => simp
    | succ s ih =>
      rw [pow_succ]
      nlinarith [(prog s).2.2.2.2.2]
  have hG := (good t).1
  have hR := hG.pos t le_rfl
  have hR0 := hG.pos 0 (Nat.zero_le t)
  have hlamt : lam ε Y η ^ t ≤ 1 := pow_le_one₀ hlam0.le hlam1.le
  have hgt := geo t
  have hΔ : 0 ≤ out (θ (t + 1)) - out (θ t) := le_trans (by
    have := (prog t).1
    have := (consts_pos hε hY).1
    positivity) (prog t).2.2.1
  rw [abs_sub_comm, abs_of_pos hR, abs_sub_comm, abs_of_pos hR0]
  refine ⟨hgt, mul_nonneg hΔ hR0.le, fun _ => mul_pos hR hR0, abs_le.2 ⟨?_, ?_⟩, hG.a2 t le_rfl,
    hG.a4 t le_rfl, hG.op t le_rfl, hG.feat t le_rfl⟩
  · nlinarith [abs_le.1 hE.output, mul_le_mul_of_nonneg_left hlamt hR0.le]
  · linarith [le_abs_self y]

/-! ### The stationary case and the orientation -/

private lemma upd_zero {t : ℕ} {r q : ℕ → ℝ} (h : ∀ s ≤ t, r s = 0) : upd β₁ β₂ ε t (fun s => r s * q s) = 0 := by
  rw [upd, sum_eq_zero fun s hs => by rw [h s (Nat.lt_succ_iff.1 (mem_range.1 hs)), zero_mul, mul_zero], zero_div]

private lemma z_congr {θ θ' : State n} (hu : u θ = u θ') (hA : A θ = A θ') : z θ = z θ' := by
  funext i
  simp only [z, h, x, hu, hA]

private lemma out_congr {θ θ' : State n} (hu : u θ = u θ') (hA : A θ = A θ') (ha : a θ = a θ') :
    out θ = out θ' := by
  rw [out, out, z_congr hu hA, ha]

/-- p8: if f_0 = y every residual vanishes, so every update does. -/
private lemma stationary (hT : IsTraj η β₁ β₂ ε y θ) (h0 : out (θ 0) = y) (t : ℕ) :
    u (θ t) = u (θ 0) ∧ A (θ t) = A (θ 0) ∧ a (θ t) = a (θ 0) := by
  suffices ∀ t, ∀ s ≤ t, u (θ s) = u (θ 0) ∧ A (θ s) = A (θ 0) ∧ a (θ s) = a (θ 0) from this t t le_rfl
  intro t
  induction t with
  | zero =>
    intro s hs
    obtain rfl := Nat.le_zero.1 hs
    exact ⟨rfl, rfl, rfl⟩
  | succ t ih =>
    refine forall_le_succ ih ?_
    have hr : ∀ s ≤ t, res y θ s = 0 := fun s hs => by
      obtain ⟨hu, hA, ha⟩ := ih s hs
      rw [res, out_congr hu hA ha, h0, sub_self]
    obtain ⟨hu, hA, ha⟩ := ih t le_rfl
    refine ⟨funext fun i => ?_, Matrix.ext fun i j => ?_, funext fun i => ?_⟩
    · rw [hT.u_step, upd_zero hr, mul_zero, sub_zero, hu]
    · rw [hT.A_step, upd_zero hr, mul_zero, sub_zero, hA]
    · rw [hT.a_step, upd_zero hr, mul_zero, sub_zero, ha]

/-- p8 (1.7)–(1.8) and monotonicity: |f_t − y| ≤ |f_0 − y| λ^t, f moves monotonically toward y without reaching
    it (unless f_0 = y), |f_t| ≤ Y, ‖a_t‖ₙ ≤ M/2, ‖a_t‖₄,ₙ ≤ L, ‖A_t‖ ≤ P, ‖z_t‖ₙ ≥ ν. -/
theorem deterministic (hn : 0 < n) (hT : IsTraj η β₁ β₂ ε y θ) (hε : 0 < ε) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
    (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hY : 1 ≤ Y) (hy : |y| ≤ Y) (hη : 0 < η) (hη0 : η ≤ eta0 ε β₁ Y)
    (hE : InitEvent ε Y (θ 0)) (t : ℕ) :
    |out (θ t) - y| ≤ |out (θ 0) - y| * lam ε Y η ^ t ∧
    (out (θ (t + 1)) - out (θ t)) * (y - out (θ 0)) ≥ 0 ∧
    (out (θ 0) ≠ y → (y - out (θ t)) * (y - out (θ 0)) > 0) ∧
    |out (θ t)| ≤ Y ∧
    norm₂ (a (θ t)) ≤ Mc ε Y / 2 ∧ norm₄ (a (θ t)) ≤ Lc ε Y ∧ ‖A (θ t)‖ ≤ Pc ε Y ∧ nu ε Y ≤ norm₂ (z (θ t)) := by
  rcases lt_trichotomy (out (θ 0)) y with hlt | heq | hgt
  · exact oriented hn hT hε hβ₁ hβ₁' hβ₂ hY hy hη hη0 hE hlt t
  · obtain ⟨hu, hA, ha⟩ := stationary hT heq t
    obtain ⟨hu', hA', ha'⟩ := stationary hT heq (t + 1)
    have hf : out (θ t) = y := (out_congr hu hA ha).trans heq
    have hf' : out (θ (t + 1)) = y := (out_congr hu' hA' ha').trans heq
    obtain ⟨e2, e4, eA, ez⟩ := init_env hε hY hE
    refine ⟨by simp [hf, heq], by simp [hf, hf'], fun h => absurd heq h, hf ▸ hy, ha ▸ e2, ha ▸ e4, hA ▸ eA,
      z_congr hu hA ▸ ez⟩
  · have fo : ∀ s, out (flipA (θ s)) = -out (θ s) := fun s => (flipA_coords _).2.2.2.2
    have h := oriented hn (isTraj_flipA hT) hε hβ₁ hβ₁' hβ₂ hY (by rwa [abs_neg]) hη hη0 (initEvent_flipA hE)
      (by simp only [fo]; linarith) t
    simp only [fo, (flipA_coords _).2.1, (flipA_coords _).2.2.1, (flipA_coords _).2.2.2.1,
      norm₂_neg, norm₄_neg, abs_neg] at h
    obtain ⟨c1, c2, c3, c4, c5⟩ := h
    refine ⟨?_, by linarith [c2], fun hne => by nlinarith [c3 (by intro e; apply hne; linarith)], c4, c5⟩
    rw [abs_sub_comm (out (θ t)), abs_sub_comm (out (θ 0))]
    simpa only [neg_sub_neg] using c1

end TensorEngine.UniformInTime.Adam
