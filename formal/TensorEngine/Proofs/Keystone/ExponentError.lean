/- Keystone: what a wrong scaling exponent costs the contract "tune the base constants at a small size, transfer the
   coefficient as c n^e", on `Proofs/Transfer.lean`'s `lossAt` (the exponent shift is its `lossAt_add` and
   `isMinOn_shift`, exponent uniqueness its `exponent_unique`; none is restated here). The optimal log-constants
   `xs n` may depend on the size: a finite-size drift of the optimum (measured O(1/n)) rules out one constant optimal
   at two sizes even at the right exponents. `π` reads the constants modulo gauge, as in `Transfer`.
   - No escape with slack (`BasinLower`): the excess loss is at least g ‖π (x - xs n)‖ - ε. Then near-minimisers are
     near `xs n` (`BasinLower.nearMin`), exactly `xs n` as `π` reads them when ε = 0 (`BasinLower.unique`).
   - Regret rate: constants exactly tuned at n₀ and reused at n under an exponent error δ have excess loss over
     `xs n` (`regret`: the regret where `xs n` minimises) equal to that of xs n₀ + log (n / n₀) δ
     (`transferRegret_eq`): at least g (‖π δ‖ log (n / n₀) - drift) - ε for a monotone g, at most
     M (‖π δ‖ log (n / n₀) + drift)², drift = ‖π (xs n - xs n₀)‖. With the dead-zone profile m max(t, 0)² and drift
     at most a (1/n₀ - 1/n), the lower bound is positive only once ‖π δ‖ log (n / n₀) exceeds a (1/n₀ - 1/n)
     (`transferRegret_deadZone`); below that it says nothing: the drift may cancel the error
     (`transferRegret_eq_zero`) or cost regret by itself.
   - No-escape bound: at one of two sizes any constants lose at least g (gap / 2) - ε, gap the distance between the
     error's log-drift and the optimum's (`max_regret_lower`); for an unbounded monotone profile, a bounded drift and
     π δ ≠ 0 the regret diverges with the size (`transferRegret_tendsto_atTop`).
   - Witnesses: on the bowl the regret is exactly (d log (n / n₀) - drift)²; a plateau and a one-sided loss, which
     meet no slack-free no-escape hypothesis with a profile positive off 0, hide an exponent error (the plateau
     meets the slack one).
   No network is modelled: `L` is any loss family, so the statements are about the transfer rule. -/
import TensorEngine.Proofs.Transfer

open Filter

noncomputable section

namespace TensorEngine.Keystone

open TensorEngine.Transfer

variable {Q F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The excess loss at size `n` of log-constants `x` used under exponents `e + δ` over the reference `xs` under `e`:
    the regret against retuning where `xs` minimises (its loss is then the retuned optimum's under `e + δ`,
    `tuned_isMinOn`), otherwise at most that regret. -/
def regret (L : ℕ → (Q → ℝ) → ℝ) (e δ : Q → ℝ) (n : ℕ) (xs x : Q → ℝ) : ℝ := lossAt L (e + δ) n x - lossAt L e n xs

/-- **No escape, with slack ε and profile g.** Under exponents `e` at size `n`, log-constants `x` lose at least
    g ‖π (x - xs)‖ - ε against `xs`. -/
def BasinLower (π : (Q → ℝ) →ₗ[ℝ] F) (L : ℕ → (Q → ℝ) → ℝ) (e : Q → ℝ) (n : ℕ) (xs : Q → ℝ) (g : ℝ → ℝ) (ε : ℝ) :
    Prop :=
  ∀ x, g ‖π (x - xs)‖ - ε ≤ lossAt L e n x - lossAt L e n xs

/-- A quadratic upper bound on the excess loss. -/
def BasinUpper (π : (Q → ℝ) →ₗ[ℝ] F) (L : ℕ → (Q → ℝ) → ℝ) (e : Q → ℝ) (n : ℕ) (xs : Q → ℝ) (M : ℝ) : Prop :=
  ∀ x, lossAt L e n x - lossAt L e n xs ≤ M * ‖π (x - xs)‖ ^ 2

variable {π : (Q → ℝ) →ₗ[ℝ] F} {L : ℕ → (Q → ℝ) → ℝ} {e δ xs xs₀ x : Q → ℝ} {g : ℝ → ℝ} {ε η M m a : ℝ} {n n₀ : ℕ}

/-- **Slack uniqueness.** Under no escape an η-minimiser lies where the profile is at most ε + η. -/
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

/-- The constants tuned at size `n` under exponents `e + δ` are the optimum under `e` moved by -δ log n. -/
theorem tuned_isMinOn (L : ℕ → (Q → ℝ) → ℝ) (e δ : Q → ℝ) (hn : 0 < n) (h : IsMinOn (lossAt L e n) Set.univ xs) :
    IsMinOn (lossAt L (e + δ) n) Set.univ (xs - Real.log n • δ) := by
  rw [isMinOn_shift L e δ hn, sub_add_cancel]
  exact h.on_subset (Set.subset_univ _)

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

/-- An exponent error equal to the optimum's drift is invisible. -/
theorem transferRegret_eq_zero (L : ℕ → (Q → ℝ) → ℝ) (e : Q → ℝ) (hn₀ : 0 < n₀) (hn : 0 < n)
    (hδ : Real.log ((n : ℝ) / n₀) • δ = xs - xs₀) : regret L e δ n xs (xs₀ - Real.log n₀ • δ) = 0 := by
  rw [transferRegret_eq L e δ hn₀ hn, hδ, add_sub_cancel, sub_self]

private lemma read_shift (π : (Q → ℝ) →ₗ[ℝ] F) (t : ℝ) (δ xs xs₀ : Q → ℝ) :
    π (xs₀ + t • δ - xs) = t • π δ - π (xs - xs₀) := by
  simp only [map_sub, map_add, map_smul]
  abel

/-- **Regret rate, lower.** The regret is at least the profile at the log-drift of the exponent error less the
    optimum's own drift, minus the slack. -/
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

/-- The dead-zone profile is monotone on ℝ. -/
theorem monotone_deadZone (hm : 0 ≤ m) : Monotone fun t : ℝ => m * max t 0 ^ 2 := fun _ _ hst =>
  mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (le_max_right _ _) (max_le_max_right 0 hst) 2) hm

/-- **Dead zone.** With profile m max(t, 0)² and the optimum drifting by at most a (1/n₀ - 1/n), the lower bound on
    the regret is positive only by what ‖π δ‖ log (n / n₀) exceeds a (1/n₀ - 1/n); below that it gives nothing. -/
theorem transferRegret_deadZone (hm : 0 ≤ m) (hn₀ : 0 < n₀) (hle : n₀ ≤ n)
    (h : BasinLower π L e n xs (fun t => m * max t 0 ^ 2) ε) (δ : Q → ℝ)
    (hd : ‖π (xs - xs₀)‖ ≤ a * (1 / (n₀ : ℝ) - 1 / n)) :
    m * max (‖π δ‖ * Real.log ((n : ℝ) / n₀) - a * (1 / (n₀ : ℝ) - 1 / n)) 0 ^ 2 - ε
      ≤ regret L e δ n xs (xs₀ - Real.log n₀ • δ) := by
  have hg := monotone_deadZone hm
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

/-- **Divergence.** With an exponent error `π` reads, an unbounded profile and a bounded drift of the optimum, the
    regret of the constants tuned at `n₀` is unbounded in the size. -/
theorem transferRegret_tendsto_atTop (hg : Monotone g) (hgt : Tendsto g atTop atTop) (hn₀ : 0 < n₀) (hδ : π δ ≠ 0)
    {xs : ℕ → Q → ℝ} {D : ℝ} (hD : ∀ n, n₀ ≤ n → ‖π (xs n - xs n₀)‖ ≤ D)
    (h : ∀ n, n₀ ≤ n → BasinLower π L e n (xs n) g ε) :
    Tendsto (fun n : ℕ => regret L e δ n (xs n) (xs n₀ - Real.log n₀ • δ)) atTop atTop := by
  have hlog : Tendsto (fun n : ℕ => Real.log ((n : ℝ) / n₀)) atTop atTop :=
    Real.tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop.atTop_div_const (Nat.cast_pos.2 hn₀))
  have hdrift : Tendsto (fun n : ℕ => ‖π δ‖ * Real.log ((n : ℝ) / n₀) + -D) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (hlog.const_mul_atTop (norm_pos_iff.2 hδ))
  refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_right _ (-ε) (hgt.comp hdrift))
  filter_upwards [eventually_ge_atTop n₀] with n hn
  have h1 := transferRegret_lower hg hn₀ hn (h n hn) δ (xs n₀)
  have h2 := hg (show ‖π δ‖ * Real.log ((n : ℝ) / n₀) + -D
    ≤ ‖π δ‖ * Real.log ((n : ℝ) / n₀) - ‖π (xs n - xs n₀)‖ by linarith [hD n hn])
  simp only [Function.comp_apply]
  linarith

/-- **No escape at two sizes.** Whatever the constants, at one of two sizes the regret is at least the profile at
    half the gap between the exponent error's log-drift and the optimum's, minus the slack. -/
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

/-- The bowl meets no escape with the dead-zone profile max(t, 0)² (monotone, so the lower bounds apply) and no
    slack, and the quadratic upper bound with constant 1. -/
theorem bowl_basin (e : ℝ) (xs : ℕ → ℝ) (hn : 0 < n) :
    BasinLower read (bowlLoss e xs) (fun _ => e) n (fun _ => xs n) (fun t => 1 * max t 0 ^ 2) 0 ∧
      BasinUpper read (bowlLoss e xs) (fun _ => e) n (fun _ => xs n) 1 := by
  constructor <;> intro x
  · beta_reduce
    rw [max_eq_left (norm_nonneg _)]
    simp [bowl_lossAt e xs hn, Real.norm_eq_abs]
  · simp [bowl_lossAt e xs hn, Real.norm_eq_abs]

/-- **The rate is attained.** On the bowl the regret of the constant tuned at `n₀` is exactly
    (d log (n / n₀) - (xs n - xs n₀))²: zero when the exponent error's log-drift equals the optimum's drift. -/
theorem bowl_transferRegret (e d : ℝ) (xs : ℕ → ℝ) (hn₀ : 0 < n₀) (hn : 0 < n) :
    regret (bowlLoss e xs) (fun _ => e) (fun _ => d) n (fun _ => xs n) ((fun _ => xs n₀) - Real.log n₀ • fun _ => d)
      = (d * Real.log ((n : ℝ) / n₀) - (xs n - xs n₀)) ^ 2 := by
  rw [transferRegret_eq _ _ _ hn₀ hn, bowl_lossAt e xs hn, bowl_lossAt e xs hn]
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- A bowl with a flat floor of log-half-width `w` around the size-independent optimum 1. -/
def plateauLoss (e w : ℝ) (n : ℕ) (θ : Unit → ℝ) : ℝ := max (|Real.log (θ ()) - e * Real.log n| - w) 0 ^ 2

theorem plateau_lossAt (e w : ℝ) (hn : 0 < n) (x : Unit → ℝ) :
    lossAt (plateauLoss e w) (fun _ => e) n x = max (|x ()| - w) 0 ^ 2 := by
  rw [lossAt, plateauLoss, log_coeff e hn]

/-- The plateau meets the slack no-escape hypothesis: dead-zone profile max(t, 0)²/2, slack w². -/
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
    exponent, as long as the drift |d log (n₂ / n₁)| fits in the floor's width 2 w. -/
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
