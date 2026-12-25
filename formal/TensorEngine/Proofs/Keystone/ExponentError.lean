/- Keystone: what a wrong scaling exponent costs the contract "tune the base constants at a small size, transfer the
   coefficient as c n^e", on `Proofs/Transfer.lean`'s `lossAt` (the exponent shift is its `lossAt_add` and
   `isMinOn_shift`, exponent uniqueness its `exponent_unique`; none is restated here). Research credit only: it
   verifies no engine computation. The optimal log-constants `xs n` may depend on the size: a drift of the optimum
   rules out one constant optimal at two sizes even at the right exponents. The drift bound a (1/n₀ - 1/n) is a
   hypothesis; its O(1/n) form is the measured one (fleet/V28: a systematic O(1/n) optimum shift, z 6.6 Adam / 9.4
   SGD). `π` reads the constants modulo gauge, as in `Transfer`.
   - No escape with slack (`BasinLower`): the excess loss is at least g ‖π (x - xs n)‖ - ε, for every x. A training
     loss tends to the finite untrained loss as log lr → -∞, so it meets this only with a bounded profile: the
     capped dead zone `deadZone m R` = m max(min(t, R), 0)². An η-minimiser then lies where g ≤ ε + η
     (`BasinLower.nearMin`: a slack bound, near `xs n` only where g grows past ε + η); with ε = 0 and g positive off
     0 a minimiser is `xs n` as `π` reads it (`BasinLower.unique`).
   - Regret rate: constants exactly tuned at n₀ and reused at n under an exponent error δ have excess loss over
     `xs n` (`regret`: the regret where `xs n` minimises) equal to that of xs n₀ + log (n / n₀) δ
     (`transferRegret_eq`): at least g (‖π δ‖ log (n / n₀) - shift) - ε for a monotone g, at most
     M (‖π δ‖ log (n / n₀) + shift)², shift = ‖π (xs n - xs n₀)‖. With `deadZone m R` and a shift of at most
     a (1/n₀ - 1/n), the lower bound is m min(excess, R)² - ε, excess = ‖π δ‖ log (n / n₀) - a (1/n₀ - 1/n): positive
     only once the excess, and R, pass √(ε / m) (`transferRegret_deadZone`). It is a lower bound only: below that the
     optimum's shift may cancel the error (`transferRegret_eq_zero`) or cost regret by itself.
   - No-escape bound: at one of two sizes any constants lose at least g (gap / 2) - ε, gap the distance between the
     error's log-drift and the optimum's shift (`max_regret_lower`). With a bounded shift and π δ ≠ 0 the regret is
     eventually at least g R - ε for every R (`transferRegret_eventually_ge`: the cap's value for a bounded profile);
     it diverges only for an unbounded profile, a coercive model loss and no training loss
     (`transferRegret_tendsto_atTop`).
   - Witnesses: on the bowl the regret is exactly (d log (n / n₀) - shift)², and with the optimum b / n the dead-zone
     bound holds with a = |b| and is positive at n₀ = 1, n = 3, d = 2 (`bowl_deadZone`, `bowl_deadZone_pos`); a
     plateau and a one-sided loss, which meet no slack-free no-escape hypothesis with a profile positive off 0, hide
     an exponent error (the plateau meets the slack one).
   No network is modelled: `L` is any loss family, so the statements are about the transfer rule. -/
import TensorEngine.Proofs.Transfer

open Filter

noncomputable section

namespace TensorEngine.Keystone

open TensorEngine.Transfer

variable {Q F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The excess loss at size `n` of log-constants `x` used under exponents `e + δ` over the reference `xs` under `e`:
    the regret against retuning where `xs` minimises (its loss is then the retuned optimum's under `e + δ`,
    `Transfer.isMinOn_shift`), otherwise at most that regret. -/
def regret (L : ℕ → (Q → ℝ) → ℝ) (e δ : Q → ℝ) (n : ℕ) (xs x : Q → ℝ) : ℝ := lossAt L (e + δ) n x - lossAt L e n xs

/-- **No escape, with slack ε and profile g.** Under exponents `e` at size `n`, every log-constants `x` lose at least
    g ‖π (x - xs)‖ - ε against `xs`. Global in `x`: a loss bounded along some direction needs a bounded `g`. -/
def BasinLower (π : (Q → ℝ) →ₗ[ℝ] F) (L : ℕ → (Q → ℝ) → ℝ) (e : Q → ℝ) (n : ℕ) (xs : Q → ℝ) (g : ℝ → ℝ) (ε : ℝ) :
    Prop :=
  ∀ x, g ‖π (x - xs)‖ - ε ≤ lossAt L e n x - lossAt L e n xs

/-- A quadratic upper bound on the excess loss. -/
def BasinUpper (π : (Q → ℝ) →ₗ[ℝ] F) (L : ℕ → (Q → ℝ) → ℝ) (e : Q → ℝ) (n : ℕ) (xs : Q → ℝ) (M : ℝ) : Prop :=
  ∀ x, lossAt L e n x - lossAt L e n xs ≤ M * ‖π (x - xs)‖ ^ 2

/-- The capped dead-zone profile m max(min(t, R), 0)²: quadratic growth up to distance `R`, flat beyond. -/
def deadZone (m R t : ℝ) : ℝ := m * max (min t R) 0 ^ 2

variable {π : (Q → ℝ) →ₗ[ℝ] F} {L : ℕ → (Q → ℝ) → ℝ} {e δ xs xs₀ x : Q → ℝ} {g : ℝ → ℝ} {ε η M m a R : ℝ} {n n₀ : ℕ}

/-- **Slack near-minimiser bound** (not uniqueness). Under no escape an η-minimiser lies where the profile is at most
    ε + η. -/
theorem BasinLower.nearMin (h : BasinLower π L e n xs g ε) (hx : lossAt L e n x ≤ lossAt L e n xs + η) :
    g ‖π (x - xs)‖ ≤ ε + η := by
  have h1 := h x
  linarith

/-- Without slack and with a profile positive off 0, a minimiser is `xs` as `π` reads it. -/
theorem BasinLower.unique (h : BasinLower π L e n xs g 0) (hg : ∀ t, 0 < t → 0 < g t)
    (hx : lossAt L e n x ≤ lossAt L e n xs) : π x = π xs := by
  by_contra hne
  have hpos : 0 < ‖π (x - xs)‖ := norm_pos_iff.2 (by rwa [map_sub, sub_ne_zero])
  have h1 := h.nearMin (η := 0) (by simpa using hx)
  linarith [hg _ hpos]

/-! ### The regret of constants that are not retuned -/

/-- **Regret, exact.** Constants tuned at `n₀` (around `xs₀`) and reused at `n` have the excess loss of
    xs₀ + log (n / n₀) δ. No hypothesis on the loss. -/
theorem transferRegret_eq (L : ℕ → (Q → ℝ) → ℝ) (e δ : Q → ℝ) (hn₀ : 0 < n₀) (hn : 0 < n) (xs xs₀ : Q → ℝ) :
    regret L e δ n xs (xs₀ - Real.log n₀ • δ)
      = lossAt L e n (xs₀ + Real.log ((n : ℝ) / n₀) • δ) - lossAt L e n xs := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have hn₀' : (n₀ : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn₀.ne'
  rw [regret, lossAt_add L e δ _ hn, Real.log_div hn' hn₀', sub_smul]
  congr 2
  abel

/-- An exponent error whose log-drift equals the optimum's shift is invisible. -/
theorem transferRegret_eq_zero (L : ℕ → (Q → ℝ) → ℝ) (e : Q → ℝ) (hn₀ : 0 < n₀) (hn : 0 < n)
    (hδ : Real.log ((n : ℝ) / n₀) • δ = xs - xs₀) : regret L e δ n xs (xs₀ - Real.log n₀ • δ) = 0 := by
  rw [transferRegret_eq L e δ hn₀ hn, hδ, add_sub_cancel, sub_self]

private lemma read_shift (π : (Q → ℝ) →ₗ[ℝ] F) (t : ℝ) (δ xs xs₀ : Q → ℝ) :
    π (xs₀ + t • δ - xs) = t • π δ - π (xs - xs₀) := by
  simp only [map_sub, map_add, map_smul]
  abel

/-- **Regret rate, lower.** The regret is at least the profile at the log-drift of the exponent error less the
    optimum's own shift, minus the slack. -/
theorem transferRegret_lower (hg : Monotone g) (hn₀ : 0 < n₀) (hle : n₀ ≤ n) (h : BasinLower π L e n xs g ε)
    (δ xs₀ : Q → ℝ) :
    g (‖π δ‖ * Real.log ((n : ℝ) / n₀) - ‖π (xs - xs₀)‖) - ε ≤ regret L e δ n xs (xs₀ - Real.log n₀ • δ) := by
  have hl : 0 ≤ Real.log ((n : ℝ) / n₀) :=
    Real.log_nonneg ((one_le_div (Nat.cast_pos.2 hn₀)).2 (Nat.cast_le.2 hle))
  rw [transferRegret_eq L e δ hn₀ (hn₀.trans_le hle)]
  refine le_trans (sub_le_sub_right (hg ?_) ε) (h _)
  rw [read_shift]
  have h1 := norm_sub_norm_le (Real.log ((n : ℝ) / n₀) • π δ) (π (xs - xs₀))
  rw [norm_smul, Real.norm_of_nonneg hl] at h1
  linarith

theorem monotone_deadZone (hm : 0 ≤ m) (R : ℝ) : Monotone (deadZone m R) := fun _ _ hst =>
  mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (le_max_right _ _) (max_le_max_right 0 (min_le_min_right R hst)) 2) hm

/-- **Dead zone.** With the capped profile and the optimum shifting by at most a (1/n₀ - 1/n), the regret is at
    least m min(excess, R)² - ε, excess = ‖π δ‖ log (n / n₀) - a (1/n₀ - 1/n) where positive: a positive bound only
    once the excess, and R, pass √(ε / m), and nothing below. A lower bound only: the shift alone can cost regret. -/
theorem transferRegret_deadZone (hm : 0 ≤ m) (hn₀ : 0 < n₀) (hle : n₀ ≤ n)
    (h : BasinLower π L e n xs (deadZone m R) ε) (δ : Q → ℝ)
    (hd : ‖π (xs - xs₀)‖ ≤ a * (1 / (n₀ : ℝ) - 1 / n)) :
    deadZone m R (‖π δ‖ * Real.log ((n : ℝ) / n₀) - a * (1 / (n₀ : ℝ) - 1 / n)) - ε
      ≤ regret L e δ n xs (xs₀ - Real.log n₀ • δ) := by
  have hg := monotone_deadZone hm R
  refine le_trans (sub_le_sub_right (hg ?_) ε) (transferRegret_lower hg hn₀ hle h δ xs₀)
  linarith

/-- **Regret rate, upper** (an upper bound on the regret where `xs` minimises). -/
theorem transferRegret_upper (hM : 0 ≤ M) (hn₀ : 0 < n₀) (hle : n₀ ≤ n) (h : BasinUpper π L e n xs M)
    (δ xs₀ : Q → ℝ) :
    regret L e δ n xs (xs₀ - Real.log n₀ • δ) ≤ M * (‖π δ‖ * Real.log ((n : ℝ) / n₀) + ‖π (xs - xs₀)‖) ^ 2 := by
  have hl : 0 ≤ Real.log ((n : ℝ) / n₀) :=
    Real.log_nonneg ((one_le_div (Nat.cast_pos.2 hn₀)).2 (Nat.cast_le.2 hle))
  rw [transferRegret_eq L e δ hn₀ (hn₀.trans_le hle)]
  refine (h _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) ?_ 2) hM)
  rw [read_shift]
  have h1 := norm_sub_le (Real.log ((n : ℝ) / n₀) • π δ) (π (xs - xs₀))
  rw [norm_smul, Real.norm_of_nonneg hl] at h1
  linarith

/-- **Eventual regret.** With an exponent error `π` reads and a bounded shift of the optimum, the regret of the
    constants tuned at `n₀` is eventually at least g R - ε, for every R: the profile's supremum less the slack. -/
theorem transferRegret_eventually_ge (hg : Monotone g) (hn₀ : 0 < n₀) (hδ : π δ ≠ 0)
    {xs : ℕ → Q → ℝ} {D : ℝ} (hD : ∀ n, n₀ ≤ n → ‖π (xs n - xs n₀)‖ ≤ D)
    (h : ∀ n, n₀ ≤ n → BasinLower π L e n (xs n) g ε) (R : ℝ) :
    ∀ᶠ n : ℕ in atTop, g R - ε ≤ regret L e δ n (xs n) (xs n₀ - Real.log n₀ • δ) := by
  have hlog : Tendsto (fun n : ℕ => Real.log ((n : ℝ) / n₀)) atTop atTop :=
    Real.tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop.atTop_div_const (Nat.cast_pos.2 hn₀))
  have hdrift : Tendsto (fun n : ℕ => ‖π δ‖ * Real.log ((n : ℝ) / n₀) + -D) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (hlog.const_mul_atTop (norm_pos_iff.2 hδ))
  filter_upwards [eventually_ge_atTop n₀, hdrift.eventually_ge_atTop R] with n hn hR
  have h1 := transferRegret_lower hg hn₀ hn (h n hn) δ (xs n₀)
  have h2 := hg (show R ≤ ‖π δ‖ * Real.log ((n : ℝ) / n₀) - ‖π (xs n - xs n₀)‖ by linarith [hD n hn])
  linarith

/-- **Divergence, coercive model losses only.** If moreover the profile is unbounded, the regret is unbounded in the
    size. No training loss meets this: its `BasinLower` profile is bounded. -/
theorem transferRegret_tendsto_atTop (hg : Monotone g) (hgt : Tendsto g atTop atTop) (hn₀ : 0 < n₀) (hδ : π δ ≠ 0)
    {xs : ℕ → Q → ℝ} {D : ℝ} (hD : ∀ n, n₀ ≤ n → ‖π (xs n - xs n₀)‖ ≤ D)
    (h : ∀ n, n₀ ≤ n → BasinLower π L e n (xs n) g ε) :
    Tendsto (fun n : ℕ => regret L e δ n (xs n) (xs n₀ - Real.log n₀ • δ)) atTop atTop := by
  refine tendsto_atTop.2 fun b => ?_
  obtain ⟨R, hR⟩ := (hgt.eventually_ge_atTop (b + ε)).exists
  filter_upwards [transferRegret_eventually_ge hg hn₀ hδ hD h R] with n hn
  linarith

/-- **No escape at two sizes.** Whatever the constants, at one of two sizes the regret is at least the profile at
    half the gap between the exponent error's log-drift and the optimum's shift, minus the slack. -/
theorem max_regret_lower (hg : Monotone g) {n₁ n₂ : ℕ} (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) {xs₁ xs₂ : Q → ℝ}
    (h₁ : BasinLower π L e n₁ xs₁ g ε) (h₂ : BasinLower π L e n₂ xs₂ g ε) (δ x : Q → ℝ) :
    g (‖(Real.log n₂ - Real.log n₁) • π δ - π (xs₂ - xs₁)‖ / 2) - ε
      ≤ max (regret L e δ n₁ xs₁ x) (regret L e δ n₂ xs₂ x) := by
  have r₁ := h₁ (x + Real.log n₁ • δ)
  have r₂ := h₂ (x + Real.log n₂ • δ)
  rw [← lossAt_add L e δ x hn₁] at r₁
  rw [← lossAt_add L e δ x hn₂] at r₂
  have hab : (Real.log n₂ - Real.log n₁) • π δ - π (xs₂ - xs₁)
      = π (x + Real.log n₂ • δ - xs₂) - π (x + Real.log n₁ • δ - xs₁) := by
    simp only [map_sub, map_add, map_smul, sub_smul]
    abel
  rw [hab]
  have hsub := norm_sub_le (π (x + Real.log n₂ • δ - xs₂)) (π (x + Real.log n₁ • δ - xs₁))
  rcases le_total ‖π (x + Real.log n₁ • δ - xs₁)‖ ‖π (x + Real.log n₂ • δ - xs₂)‖ with hle | hle
  · exact le_max_of_le_right ((sub_le_sub_right (hg (by linarith)) ε).trans r₂)
  · exact le_max_of_le_left ((sub_le_sub_right (hg (by linarith)) ε).trans r₁)

/-! ### Witnesses: one coefficient, read by its value -/

/-- The reading of a single constant. -/
def read : (Unit → ℝ) →ₗ[ℝ] ℝ := LinearMap.proj ()

@[simp] theorem read_apply (x : Unit → ℝ) : read x = x () := rfl

/-- The log-quadratic bowl with optimal coefficient exp (xs n) n^e. -/
def bowlLoss (e : ℝ) (xs : ℕ → ℝ) (n : ℕ) (θ : Unit → ℝ) : ℝ := (Real.log (θ ()) - e * Real.log n - xs n) ^ 2

private lemma log_coeff (e : ℝ) (hn : 0 < n) (x : Unit → ℝ) :
    Real.log (coeff (fun _ => e) x n ()) - e * Real.log n = x () := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [coeff, Real.log_mul (Real.exp_ne_zero _) (Real.rpow_pos_of_pos hn' _).ne', Real.log_exp, Real.log_rpow hn']
  ring

theorem bowl_lossAt (e : ℝ) (xs : ℕ → ℝ) (hn : 0 < n) (x : Unit → ℝ) :
    lossAt (bowlLoss e xs) (fun _ => e) n x = (x () - xs n) ^ 2 := by
  rw [lossAt, bowlLoss, log_coeff e hn]

/-- The bowl meets no escape with every capped dead-zone profile `deadZone 1 R` and no slack, and the quadratic
    upper bound with constant 1. -/
theorem bowl_basin (e : ℝ) (xs : ℕ → ℝ) (hn : 0 < n) (R : ℝ) :
    BasinLower read (bowlLoss e xs) (fun _ => e) n (fun _ => xs n) (deadZone 1 R) 0 ∧
      BasinUpper read (bowlLoss e xs) (fun _ => e) n (fun _ => xs n) 1 := by
  constructor <;> intro x
  · have key : max (min |x () - xs n| R) 0 ^ 2 ≤ (x () - xs n) ^ 2 := by
      rw [← sq_abs (x () - xs n)]
      exact pow_le_pow_left₀ (le_max_right _ _) (max_le (min_le_left _ _) (abs_nonneg _)) 2
    rw [bowl_lossAt e xs hn, bowl_lossAt e xs hn]
    simpa [deadZone, Real.norm_eq_abs] using key
  · simp [bowl_lossAt e xs hn, Real.norm_eq_abs]

/-- **The bowl's regret, exact.** The regret of the constant tuned at `n₀` is (d log (n / n₀) - (xs n - xs n₀))²:
    the upper rate M (|d| log (n / n₀) + shift)² is attained (M = 1) when d and xs n₀ - xs n have one sign, and the
    regret is zero when the exponent error's log-drift equals the optimum's shift. -/
theorem bowl_transferRegret (e d : ℝ) (xs : ℕ → ℝ) (hn₀ : 0 < n₀) (hn : 0 < n) :
    regret (bowlLoss e xs) (fun _ => e) (fun _ => d) n (fun _ => xs n) ((fun _ => xs n₀) - Real.log n₀ • fun _ => d)
      = (d * Real.log ((n : ℝ) / n₀) - (xs n - xs n₀)) ^ 2 := by
  rw [transferRegret_eq _ _ _ hn₀ hn, bowl_lossAt e xs hn, bowl_lossAt e xs hn]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- **The dead zone with a drifting optimum.** On the bowl with optimum b / n, `transferRegret_deadZone` applies
    with m = 1, no slack and a = |b|. -/
theorem bowl_deadZone (e d b R : ℝ) (hn₀ : 0 < n₀) (hle : n₀ ≤ n) :
    deadZone 1 R (|d| * Real.log ((n : ℝ) / n₀) - |b| * (1 / (n₀ : ℝ) - 1 / n)) - 0
      ≤ regret (bowlLoss e fun k => b / k) (fun _ => e) (fun _ => d) n (fun _ => b / n)
          ((fun _ => b / n₀) - Real.log n₀ • fun _ => d) := by
  have h0 : 0 ≤ 1 / (n₀ : ℝ) - 1 / n :=
    sub_nonneg.2 (one_div_le_one_div_of_le (Nat.cast_pos.2 hn₀) (Nat.cast_le.2 hle))
  have hr : read ((fun _ : Unit => b / (n : ℝ)) - fun _ => b / (n₀ : ℝ)) = -(b * (1 / (n₀ : ℝ) - 1 / n)) := by
    show b / (n : ℝ) - b / (n₀ : ℝ) = _
    ring
  have hd : ‖read ((fun _ : Unit => b / (n : ℝ)) - fun _ => b / (n₀ : ℝ))‖ ≤ |b| * (1 / (n₀ : ℝ) - 1 / n) := by
    rw [hr, norm_neg, norm_mul, Real.norm_eq_abs, Real.norm_of_nonneg h0]
  have h := transferRegret_deadZone (R := R) zero_le_one hn₀ hle
    (bowl_basin e (fun k => b / k) (hn₀.trans_le hle) R).1 (fun _ => d) hd
  rwa [show ‖read fun _ : Unit => d‖ = |d| from rfl] at h

/-- The bound is positive at a finite size: d = 2, b = R = 1, tuned at n₀ = 1, used at n = 3. -/
theorem bowl_deadZone_pos (e : ℝ) :
    (4 : ℝ) / 9 ≤ regret (bowlLoss e fun k => 1 / k) (fun _ => e) (fun _ => 2) 3 (fun _ => 1 / ((3 : ℕ) : ℝ))
      ((fun _ : Unit => 1 / ((1 : ℕ) : ℝ)) - Real.log (1 : ℕ) • fun _ => (2 : ℝ)) := by
  have h := bowl_deadZone (n₀ := 1) (n := 3) e 2 1 1 one_pos (by norm_num)
  have hlog : (2 : ℝ) / 3 ≤ Real.log 3 := by
    have := Real.one_sub_inv_le_log_of_pos (by norm_num : (0 : ℝ) < 3)
    linarith
  have hx : (2 : ℝ) / 3 ≤ max (min (2 * Real.log 3 - (1 - 1 / 3)) 1) 0 :=
    le_max_of_le_left (le_min (by linarith) (by norm_num))
  have hsq := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2 / 3) hx 2
  refine le_trans ?_ (by simpa [deadZone] using h)
  linarith

/-- A bowl with a flat floor of log-half-width `w` around the size-independent optimum 1. -/
def plateauLoss (e w : ℝ) (n : ℕ) (θ : Unit → ℝ) : ℝ := max (|Real.log (θ ()) - e * Real.log n| - w) 0 ^ 2

theorem plateau_lossAt (e w : ℝ) (hn : 0 < n) (x : Unit → ℝ) :
    lossAt (plateauLoss e w) (fun _ => e) n x = max (|x ()| - w) 0 ^ 2 := by
  rw [lossAt, plateauLoss, log_coeff e hn]

/-- The plateau meets the slack no-escape hypothesis: profile max(t, 0)²/2 (uncapped: a model loss), slack w². -/
theorem plateau_basinLower (e : ℝ) {w : ℝ} (hw : 0 ≤ w) (hn : 0 < n) :
    BasinLower read (plateauLoss e w) (fun _ => e) n 0 (fun t => 1 / 2 * max t 0 ^ 2) (w ^ 2) := by
  intro x
  have h0 : max (|(0 : ℝ)| - w) 0 = 0 := by simpa using hw
  beta_reduce
  rw [max_eq_left (norm_nonneg _), plateau_lossAt e w hn, plateau_lossAt e w hn, Pi.zero_apply, h0, sub_zero,
    read_apply]
  show 1 / 2 * |x ()| ^ 2 - w ^ 2 ≤ max (|x ()| - w) 0 ^ 2 - 0 ^ 2
  have hx := abs_nonneg (x ())
  rcases max_cases (|x ()| - w) 0 with ⟨h, _⟩ | ⟨h, h'⟩ <;> rw [h]
  · nlinarith [sq_nonneg (|x ()| - 2 * w)]
  · nlinarith [mul_self_le_mul_self hx (by linarith : |x ()| ≤ w)]

/-- It meets no slack-free one with a profile positive off 0. -/
theorem plateau_not_basinLower (e : ℝ) {w : ℝ} (hw : 0 < w) (hn : 0 < n) (hg : ∀ t, 0 < t → 0 < g t) :
    ¬BasinLower read (plateauLoss e w) (fun _ => e) n 0 g 0 := fun h => by
  have h1 := h.unique hg (x := fun _ => w) (by
    rw [plateau_lossAt e w hn, plateau_lossAt e w hn]
    simp [abs_of_pos hw, hw.le])
  simp at h1
  exact hw.ne' h1

/-- **The hypothesis is needed (two sizes).** On the plateau one constant has zero regret at both sizes under a wrong
    exponent, as long as the error's log-drift |d log (n₂ / n₁)| fits in the floor's width 2 w. -/
theorem plateau_common_constant (e d : ℝ) {w : ℝ} {n₁ n₂ : ℕ} (hn₁ : 0 < n₁) (hn₂ : 0 < n₂)
    (hw : |d * (Real.log n₂ - Real.log n₁)| ≤ 2 * w) :
    ∃ x : Unit → ℝ, regret (plateauLoss e w) (fun _ => e) (fun _ => d) n₁ 0 x = 0 ∧
      regret (plateauLoss e w) (fun _ => e) (fun _ => d) n₂ 0 x = 0 := by
  have hw0 : 0 ≤ w := by linarith [abs_nonneg (d * (Real.log n₂ - Real.log n₁))]
  have h0 : max (|(0 : ℝ)| - w) 0 = 0 := by simpa using hw0
  obtain ⟨hl, hr⟩ := abs_le.1 hw
  refine ⟨fun _ => -(d * (Real.log n₁ + Real.log n₂) / 2), ?_, ?_⟩ <;>
  · rw [regret, lossAt_add _ _ _ _ (by assumption), plateau_lossAt e w (by assumption),
      plateau_lossAt e w (by assumption), Pi.zero_apply, h0]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rw [max_eq_right (sub_nonpos.2 (abs_le.2 ⟨by linarith, by linarith⟩))]
    ring

/-- A one-sided bowl: only coefficients above n^e are penalised. -/
def hingeLoss (e : ℝ) (n : ℕ) (θ : Unit → ℝ) : ℝ := max (Real.log (θ ()) - e * Real.log n) 0 ^ 2

theorem hinge_lossAt (e : ℝ) (hn : 0 < n) (x : Unit → ℝ) :
    lossAt (hingeLoss e) (fun _ => e) n x = max (x ()) 0 ^ 2 := by
  rw [lossAt, hingeLoss, log_coeff e hn]

/-- **The hypothesis is needed (all sizes).** On the one-sided bowl an exponent that is too small costs nothing:
    every constant at most the optimum has zero regret at every size. -/
theorem hinge_regret_eq_zero (e : ℝ) {d : ℝ} (hd : d ≤ 0) (hn : 0 < n) {x : Unit → ℝ} (hx : x () ≤ 0) :
    regret (hingeLoss e) (fun _ => e) (fun _ => d) n 0 x = 0 := by
  have hl : 0 ≤ Real.log n := Real.log_natCast_nonneg n
  rw [regret, lossAt_add _ _ _ _ hn, hinge_lossAt e hn, hinge_lossAt e hn]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
  rw [max_eq_right (by nlinarith [mul_nonneg hl (neg_nonneg.2 hd)]), max_self]
  ring

/-- The one-sided bowl meets no slack-free no-escape hypothesis with a profile positive off 0. -/
theorem hinge_not_basinLower (e : ℝ) (hn : 0 < n) (hg : ∀ t, 0 < t → 0 < g t) :
    ¬BasinLower read (hingeLoss e) (fun _ => e) n 0 g 0 := fun h => by
  have h1 := h.unique hg (x := fun _ => -1) (by
    rw [hinge_lossAt e hn, hinge_lossAt e hn]
    simp)
  simp at h1

end TensorEngine.Keystone
