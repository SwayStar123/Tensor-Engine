/- Keystone: what a wrong scaling exponent costs the library's contract "tune the O(1) constant at a small size, transfer
   the coefficient as `c * n ^ e`". Abstract in the loss family `ℓ n θ` (size `n`, coefficient `θ`): no network is
   modelled, so every statement is about the transfer rule itself.
   (2A) the optimal constant drifts exactly as `n ^ (e* - e)`, and the true exponent is unique;
   (2B) the regret of a constant tuned at `n₀` is the excess loss at mis-scale `(n / n₀) ^ (e - e*)`: at least
        `g |(e - e*) log (n / n₀)|` for a loss with basin profile `g`, exactly `(e - e*)² log² (n / n₀)` on the bowl;
   (2C) under the no-escape hypothesis (a positive basin profile) no single constant serves two sizes; a one-sided
        loss escapes at every size, a plateau over any size ratio its floor covers. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Order.Filter.AtTopBot.Field

namespace TensorEngine.Keystone

open Real Filter

variable (ℓ : ℝ → ℝ → ℝ) {e e' estar c c' cstar m M n n₀ n₁ n₂ w : ℝ}

/-- The size-`n` loss as a function of the constant `c` when the coefficient is transferred as `c * n ^ e`. -/
noncomputable def paramLoss (e n c : ℝ) : ℝ := ℓ n (c * n ^ e)

/-- `c` is a positive constant minimising the size-`n` loss over positive constants, under exponent `e`. -/
def IsOpt (e n c : ℝ) : Prop := 0 < c ∧ ∀ c', 0 < c' → paramLoss ℓ e n c ≤ paramLoss ℓ e n c'

/-- `c` is the only optimal constant at size `n` under exponent `e`. -/
def UniqueOpt (e n c : ℝ) : Prop := ∀ c', IsOpt ℓ e n c' ↔ c' = c

private lemma mul_rpow_cancel (hn : 0 < n) (x : ℝ) {a b : ℝ} (h : a + b = 0) : x * n ^ a * n ^ b = x := by
  rw [mul_assoc, ← rpow_add hn, h, rpow_zero, mul_one]

private lemma eq_zero_of_rpow_eq {d : ℝ} (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hne : n₁ ≠ n₂) (h : n₁ ^ d = n₂ ^ d) :
    d = 0 := by
  by_contra hd
  have hlog := congrArg Real.log h
  rw [log_rpow hn₁, log_rpow hn₂] at hlog
  exact hne (log_injOn_pos (Set.mem_Ioi.2 hn₁) (Set.mem_Ioi.2 hn₂) (mul_left_cancel₀ hd hlog))

/-! ### 2A: the optimum drifts exactly as `n ^ (e* - e)` -/

/-- Changing the exponent from `e` to `e'` is the change of constant `c ↦ c * n ^ (e - e')`. -/
theorem paramLoss_reparam (hn : 0 < n) (e e' c : ℝ) :
    paramLoss ℓ e n c = paramLoss ℓ e' n (c * n ^ (e - e')) := by
  rw [paramLoss, paramLoss, mul_assoc, ← rpow_add hn, sub_add_cancel]

private lemma IsOpt.reparam {ℓ : ℝ → ℝ → ℝ} (hn : 0 < n) (e' : ℝ) (h : IsOpt ℓ e n c) :
    IsOpt ℓ e' n (c * n ^ (e - e')) := by
  refine ⟨mul_pos h.1 (rpow_pos_of_pos hn _), fun c' hc' => ?_⟩
  have h1 := h.2 (c' * n ^ (e' - e)) (mul_pos hc' (rpow_pos_of_pos hn _))
  rwa [paramLoss_reparam ℓ hn e e' c, paramLoss_reparam ℓ hn e e' (c' * n ^ (e' - e)),
    mul_rpow_cancel hn c' (by ring)] at h1

/-- Optimal constants under two exponents correspond exactly through the factor `n ^ (e - e')`. -/
theorem isOpt_reparam (hn : 0 < n) (e e' c : ℝ) : IsOpt ℓ e n c ↔ IsOpt ℓ e' n (c * n ^ (e - e')) := by
  refine ⟨IsOpt.reparam hn e', fun h => ?_⟩
  have h1 := h.reparam hn e
  rwa [mul_rpow_cancel hn c (by ring)] at h1

/-- **2A.** If `cstar` is the unique optimal constant at size `n` under the exponent `estar`, then under the engine's
    exponent `e` the unique optimal constant is `cstar * n ^ (estar - e)`. -/
theorem uniqueOpt_drift (hn : 0 < n) (h : UniqueOpt ℓ estar n cstar) (e : ℝ) :
    UniqueOpt ℓ e n (cstar * n ^ (estar - e)) := by
  intro c'
  rw [isOpt_reparam ℓ hn e estar, h]
  constructor
  · intro hc
    rw [← hc, mul_rpow_cancel hn c' (by ring)]
  · rintro rfl
    exact mul_rpow_cancel hn cstar (by ring)

/-- **2A, between sizes.** With a size-independent optimum `cstar` under `estar`, the optimal constants under `e` at
    sizes `n₀` and `n` differ by exactly `(n / n₀) ^ (estar - e)`. -/
theorem isOpt_ratio (hn₀ : 0 < n₀) (hn : 0 < n) (h₀ : UniqueOpt ℓ estar n₀ cstar) (h : UniqueOpt ℓ estar n cstar)
    {c₀ : ℝ} (hc₀ : IsOpt ℓ e n₀ c₀) (hc : IsOpt ℓ e n c) : c = c₀ * (n / n₀) ^ (estar - e) := by
  rw [(uniqueOpt_drift ℓ hn₀ h₀ e c₀).1 hc₀, (uniqueOpt_drift ℓ hn h e c).1 hc, div_rpow hn.le hn₀.le]
  have hpos := (rpow_pos_of_pos hn₀ (estar - e)).ne'
  field_simp

/-- **2A, the true exponent is unique.** Two exponents that each give a size-independent unique optimum at two
    different sizes are equal. -/
theorem trueExponent_unique (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hne : n₁ ≠ n₂)
    (h₁ : UniqueOpt ℓ e n₁ c) (h₂ : UniqueOpt ℓ e n₂ c) (h₁' : UniqueOpt ℓ e' n₁ c') (h₂' : UniqueOpt ℓ e' n₂ c') :
    e = e' := by
  have hc : 0 < c := ((h₁ c).2 rfl).1
  have e₁ := (h₁' _).1 ((uniqueOpt_drift ℓ hn₁ h₁ e' _).2 rfl)
  have e₂ := (h₂' _).1 ((uniqueOpt_drift ℓ hn₂ h₂ e' _).2 rfl)
  exact sub_eq_zero.1 (eq_zero_of_rpow_eq hn₁ hn₂ hne (mul_left_cancel₀ hc.ne' (e₁.trans e₂.symm)))

/-! ### 2B: the regret of a constant that is not retuned -/

/-- Excess loss at size `n` when the coefficient is the optimum `cstar * n ^ estar` mis-scaled by the factor `ρ`. -/
noncomputable def excess (estar cstar n ρ : ℝ) : ℝ := ℓ n (cstar * n ^ estar * ρ) - ℓ n (cstar * n ^ estar)

/-- Regret of the constant `c` at size `n` under exponent `e`, against the retuned constant of `uniqueOpt_drift`. -/
noncomputable def regret (e estar cstar n c : ℝ) : ℝ := paramLoss ℓ e n c - paramLoss ℓ e n (cstar * n ^ (estar - e))

/-- The regret is the excess loss at mis-scale `c / cstar * n ^ (e - estar)`. -/
theorem regret_eq_excess (hn : 0 < n) (hc : cstar ≠ 0) (e c : ℝ) :
    regret ℓ e estar cstar n c = excess ℓ estar cstar n (c / cstar * n ^ (e - estar)) := by
  have key : cstar * n ^ estar * (c / cstar * n ^ (e - estar)) = c * n ^ e := by
    rw [rpow_sub hn]
    have hpos := (rpow_pos_of_pos hn estar).ne'
    field_simp
  rw [regret, excess, key, paramLoss, paramLoss, mul_assoc cstar, ← rpow_add hn, sub_add_cancel]

/-- The regret is nonnegative when `cstar` is optimal under `estar`: it is a regret against the true optimum. -/
theorem regret_nonneg (hn : 0 < n) (h : IsOpt ℓ estar n cstar) (hc : 0 < c) (e : ℝ) :
    0 ≤ regret ℓ e estar cstar n c :=
  sub_nonneg.2 (((isOpt_reparam ℓ hn estar e cstar).1 h).2 c hc)

/-- **2B, exact.** A constant tuned at size `n₀` (where it is `cstar * n₀ ^ (estar - e)` by 2A) and reused at size `n`
    has regret equal to the excess loss at mis-scale `(n / n₀) ^ (e - estar)`. No hypothesis on the loss. -/
theorem transferRegret_eq (hn₀ : 0 < n₀) (hn : 0 < n) (hc : cstar ≠ 0) (e : ℝ) :
    regret ℓ e estar cstar n (cstar * n₀ ^ (estar - e)) = excess ℓ estar cstar n ((n / n₀) ^ (e - estar)) := by
  rw [regret_eq_excess ℓ hn hc, div_rpow hn.le hn₀.le, show estar - e = -(e - estar) by ring, rpow_neg hn₀.le]
  have hpos := (rpow_pos_of_pos hn₀ (e - estar)).ne'
  congr 1
  field_simp

/-- **The no-escape hypothesis**, with profile `g`: at every mis-scale `ρ` the size-`n` excess loss is at least
    `g |log ρ|`. A `g` positive off 0 leaves no flat direction for the constant to hide an exponent error in;
    `g t = m * min t R ^ 2` is a local bowl (bounded losses qualify), `g t = m * t ^ 2` a global one. -/
def BasinLower (g : ℝ → ℝ) (estar cstar n : ℝ) : Prop := ∀ ρ, 0 < ρ → g |log ρ| ≤ excess ℓ estar cstar n ρ

/-- A global log-quadratic upper bound: at every mis-scale the excess loss is at most `M * log² ρ`. -/
def LogBasinUpper (estar cstar M n : ℝ) : Prop := ∀ ρ, 0 < ρ → excess ℓ estar cstar n ρ ≤ M * log ρ ^ 2

/-- No escape with a profile positive off 0 makes `cstar` the unique optimal constant under `estar`. -/
theorem BasinLower.uniqueOpt {ℓ : ℝ → ℝ → ℝ} {g : ℝ → ℝ} (hc : 0 < cstar) (hg : ∀ t, 0 < t → 0 < g t)
    (h0 : 0 ≤ g 0) (h : BasinLower ℓ g estar cstar n) : UniqueOpt ℓ estar n cstar := by
  have key : ∀ c', 0 < c' → g |log (c' / cstar)| ≤ paramLoss ℓ estar n c' - paramLoss ℓ estar n cstar := by
    intro c' hc'
    have h1 := h (c' / cstar) (div_pos hc' hc)
    rwa [excess, show cstar * n ^ estar * (c' / cstar) = c' * n ^ estar by field_simp] at h1
  have hnn : ∀ t, 0 ≤ t → 0 ≤ g t := fun t ht => ht.eq_or_lt.elim (fun h => h ▸ h0) (fun h => (hg t h).le)
  intro c'
  constructor
  · rintro ⟨hc', hmin⟩
    have h1 := key c' hc'
    have h2 := hmin cstar hc
    by_contra hne
    have hlog : log (c' / cstar) ≠ 0 := fun h4 =>
      hne ((div_eq_one_iff_eq hc.ne').1 (eq_one_of_pos_of_log_eq_zero (div_pos hc' hc) h4))
    linarith [hg _ (abs_pos.2 hlog)]
  · intro heq
    rw [heq]
    exact ⟨hc, fun c'' hc'' => by linarith [key c'' hc'', hnn _ (abs_nonneg (log (c'' / cstar)))]⟩

/-- The regret of any constant under no escape, in terms of its log-offset and the exponent error. -/
theorem regret_lower {g : ℝ → ℝ} (hn : 0 < n) (hcs : 0 < cstar) (hc : 0 < c) (h : BasinLower ℓ g estar cstar n)
    (e : ℝ) : g |log (c / cstar) + (e - estar) * log n| ≤ regret ℓ e estar cstar n c := by
  have h1 := h _ (mul_pos (div_pos hc hcs) (rpow_pos_of_pos hn (e - estar)))
  rwa [log_mul (div_pos hc hcs).ne' (rpow_pos_of_pos hn _).ne', log_rpow hn, ← regret_eq_excess ℓ hn hcs.ne'] at h1

/-- **2B, rate (lower).** The untuned constant's regret is at least the profile at the log-drift
    `|(e - estar) * log (n / n₀)|`. -/
theorem transferRegret_lower {g : ℝ → ℝ} (hn₀ : 0 < n₀) (hn : 0 < n) (hc : cstar ≠ 0)
    (h : BasinLower ℓ g estar cstar n) (e : ℝ) :
    g |(e - estar) * log (n / n₀)| ≤ regret ℓ e estar cstar n (cstar * n₀ ^ (estar - e)) := by
  have h1 := h _ (rpow_pos_of_pos (div_pos hn hn₀) (e - estar))
  rwa [log_rpow (div_pos hn hn₀), ← transferRegret_eq ℓ hn₀ hn hc] at h1

/-- **2B, rate (lower), global bowl.** With profile `m * t ^ 2` the regret is at least
    `m * ((e - estar) * log (n / n₀))²`. -/
theorem transferRegret_lower_sq (hn₀ : 0 < n₀) (hn : 0 < n) (hc : cstar ≠ 0)
    (h : BasinLower ℓ (fun t => m * t ^ 2) estar cstar n) (e : ℝ) :
    m * ((e - estar) * log (n / n₀)) ^ 2 ≤ regret ℓ e estar cstar n (cstar * n₀ ^ (estar - e)) := by
  have h1 := transferRegret_lower ℓ hn₀ hn hc h e
  rwa [sq_abs] at h1

/-- **2B, rate (upper).** The untuned constant's regret is at most `M * ((e - estar) * log (n / n₀))²`. -/
theorem transferRegret_upper (hn₀ : 0 < n₀) (hn : 0 < n) (hc : cstar ≠ 0) (h : LogBasinUpper ℓ estar cstar M n)
    (e : ℝ) : regret ℓ e estar cstar n (cstar * n₀ ^ (estar - e)) ≤ M * ((e - estar) * log (n / n₀)) ^ 2 := by
  have h1 := h _ (rpow_pos_of_pos (div_pos hn hn₀) (e - estar))
  rwa [log_rpow (div_pos hn hn₀), ← transferRegret_eq ℓ hn₀ hn hc] at h1

/-- **2B, divergence.** With any exponent error, and no escape at every size from `n₀` on with an unbounded
    profile, the regret of the constant tuned at `n₀` is unbounded in the size. -/
theorem transferRegret_tendsto_atTop {g : ℝ → ℝ} (hn₀ : 0 < n₀) (hc : cstar ≠ 0) (hg : Tendsto g atTop atTop)
    (he : e ≠ estar) (h : ∀ n, n₀ ≤ n → BasinLower ℓ g estar cstar n) :
    Tendsto (fun n => regret ℓ e estar cstar n (cstar * n₀ ^ (estar - e))) atTop atTop := by
  have hlog : Tendsto (fun n : ℝ => log (n / n₀)) atTop atTop :=
    tendsto_log_atTop.comp (tendsto_id.atTop_div_const hn₀)
  have hdrift : Tendsto (fun n : ℝ => |e - estar| * log (n / n₀)) atTop atTop :=
    hlog.const_mul_atTop (abs_pos.2 (sub_ne_zero.2 he))
  refine tendsto_atTop_mono' _ ?_ (hg.comp hdrift)
  filter_upwards [eventually_ge_atTop n₀] with n hn
  have h1 := transferRegret_lower ℓ hn₀ (hn₀.trans_le hn) hc (h n hn) e
  rwa [abs_mul, abs_of_nonneg (log_nonneg ((one_le_div hn₀).2 hn))] at h1

/-! ### 2C: an exponent error the constant cannot compensate -/

/-- **2C, qualitative.** If the optimum under `estar` is unique and size-independent at two different sizes, then under
    any other exponent no single constant is optimal at both. -/
theorem no_common_constant (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hne : n₁ ≠ n₂) (h₁ : UniqueOpt ℓ estar n₁ cstar)
    (h₂ : UniqueOpt ℓ estar n₂ cstar) (he : e ≠ estar) : ¬ ∃ c, IsOpt ℓ e n₁ c ∧ IsOpt ℓ e n₂ c := by
  rintro ⟨c, a, b⟩
  have hc : 0 < cstar := ((h₁ cstar).2 rfl).1
  have e₁ := (uniqueOpt_drift ℓ hn₁ h₁ e c).1 a
  have e₂ := (uniqueOpt_drift ℓ hn₂ h₂ e c).1 b
  have hd := eq_zero_of_rpow_eq hn₁ hn₂ hne (mul_left_cancel₀ hc.ne' (e₁.symm.trans e₂))
  exact he (sub_eq_zero.1 hd).symm

/-- **2C, quantitative.** Under no escape at two sizes with a profile monotone on `[0, ∞)`, every constant pays at
    one of them a regret of at least the profile at half the log-drift: the exponent error cannot be tuned away. -/
theorem max_regret_lower {g : ℝ → ℝ} (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hcs : 0 < cstar) (hc : 0 < c)
    (hg : MonotoneOn g (Set.Ici 0)) (h₁ : BasinLower ℓ g estar cstar n₁) (h₂ : BasinLower ℓ g estar cstar n₂)
    (e : ℝ) : g (|(e - estar) * log (n₂ / n₁)| / 2) ≤
      max (regret ℓ e estar cstar n₁ c) (regret ℓ e estar cstar n₂ c) := by
  have r₁ := regret_lower ℓ hn₁ hcs hc h₁ e
  have r₂ := regret_lower ℓ hn₂ hcs hc h₂ e
  rw [log_div hn₂.ne' hn₁.ne']
  set a := log (c / cstar) + (e - estar) * log n₁
  set b := log (c / cstar) + (e - estar) * log n₂
  have hab : (e - estar) * (log n₂ - log n₁) = b - a := by
    simp only [a, b]
    ring
  rw [hab]
  have hsub := abs_sub b a
  have h0 : (0 : ℝ) ≤ |b - a| / 2 := by positivity
  rcases le_total |a| |b| with hle | hle
  · exact le_max_of_le_right ((hg (Set.mem_Ici.2 h0) (Set.mem_Ici.2 (abs_nonneg b)) (by linarith)).trans r₂)
  · exact le_max_of_le_left ((hg (Set.mem_Ici.2 h0) (Set.mem_Ici.2 (abs_nonneg a)) (by linarith)).trans r₁)

/-! ### Witnesses -/

/-- The log-quadratic bowl with optimum `cstar * n ^ estar`. -/
noncomputable def logSqLoss (estar cstar n θ : ℝ) : ℝ := log (θ / (cstar * n ^ estar)) ^ 2

/-- The bowl's excess is exactly `log² ρ`, so it satisfies both basin bounds with constant 1. -/
theorem logSqLoss_excess (hn : 0 < n) (hc : 0 < cstar) (ρ : ℝ) :
    excess (logSqLoss estar cstar) estar cstar n ρ = log ρ ^ 2 := by
  have hpos : cstar * n ^ estar ≠ 0 := (mul_pos hc (rpow_pos_of_pos hn _)).ne'
  simp [excess, logSqLoss, mul_div_cancel_left₀ _ hpos, div_self hpos]

theorem logSqLoss_basinLower (hn : 0 < n) (hc : 0 < cstar) :
    BasinLower (logSqLoss estar cstar) (fun t => t ^ 2) estar cstar n :=
  fun ρ _ => by simp only [logSqLoss_excess hn hc, sq_abs, le_refl]

theorem logSqLoss_basinUpper (hn : 0 < n) (hc : 0 < cstar) : LogBasinUpper (logSqLoss estar cstar) estar cstar 1 n :=
  fun ρ _ => by rw [logSqLoss_excess hn hc, one_mul]

/-- **2B is attained.** On the bowl the untuned constant's regret is exactly `((e - estar) * log (n / n₀))²`. -/
theorem logSqLoss_transferRegret (hn₀ : 0 < n₀) (hn : 0 < n) (hc : 0 < cstar) (e : ℝ) :
    regret (logSqLoss estar cstar) e estar cstar n (cstar * n₀ ^ (estar - e)) = ((e - estar) * log (n / n₀)) ^ 2 := by
  rw [transferRegret_eq _ hn₀ hn hc.ne', logSqLoss_excess hn hc, log_rpow (div_pos hn hn₀)]

/-- The bowl with a flat floor of log-half-width `w`: the no-escape hypothesis fails for `w > 0`. -/
noncomputable def plateauLoss (estar cstar w n θ : ℝ) : ℝ := max 0 (|log (θ / (cstar * n ^ estar))| - w) ^ 2

private lemma log_ratio (hn : 0 < n) (hcs : 0 < cstar) (hc : 0 < c) (e estar : ℝ) :
    log (c * n ^ e / (cstar * n ^ estar)) = log c - log cstar + (e - estar) * log n := by
  rw [log_div (mul_pos hc (rpow_pos_of_pos hn _)).ne' (mul_pos hcs (rpow_pos_of_pos hn _)).ne',
    log_mul hc.ne' (rpow_pos_of_pos hn _).ne', log_mul hcs.ne' (rpow_pos_of_pos hn _).ne', log_rpow hn, log_rpow hn]
  ring

/-- Every constant whose coefficient lies on the floor is optimal. -/
theorem plateauLoss_isOpt (hc : 0 < c) (h : |log (c * n ^ e / (cstar * n ^ estar))| ≤ w) :
    IsOpt (plateauLoss estar cstar w) e n c := by
  refine ⟨hc, fun c' _ => ?_⟩
  rw [paramLoss, plateauLoss, max_eq_left (sub_nonpos.2 h), zero_pow two_ne_zero]
  exact sq_nonneg (max 0 (|log (c' * n ^ e / (cstar * n ^ estar))| - w))

/-- The plateau's optimum under `estar` is not unique. -/
theorem plateauLoss_not_uniqueOpt (hn : 0 < n) (hc : 0 < cstar) (hw : 0 < w) :
    ¬ UniqueOpt (plateauLoss estar cstar w) estar n cstar := by
  intro h
  have hopt : IsOpt (plateauLoss estar cstar w) estar n (cstar * exp w) := by
    refine plateauLoss_isOpt (mul_pos hc (exp_pos w)) ?_
    rw [log_ratio hn hc (mul_pos hc (exp_pos w)), log_mul hc.ne' (exp_pos w).ne', log_exp]
    simp [abs_of_pos hw]
  have h1 : exp w = 1 := by
    have h2 := (h _).1 hopt
    field_simp at h2
    exact h2
  exact hw.ne' (exp_eq_one_iff w |>.1 h1)

/-- The plateau satisfies no no-escape hypothesis with a profile positive off 0. -/
theorem plateauLoss_not_basinLower {g : ℝ → ℝ} (hn : 0 < n) (hc : 0 < cstar) (hw : 0 < w)
    (hg : ∀ t, 0 < t → 0 < g t) (h0 : 0 ≤ g 0) : ¬ BasinLower (plateauLoss estar cstar w) g estar cstar n :=
  fun h => plateauLoss_not_uniqueOpt hn hc hw (h.uniqueOpt hc hg h0)

/-- **2C, the hypothesis is needed (two sizes).** On the plateau one constant is optimal at both sizes under a wrong exponent
    `e`, as long as the drift `|(e - estar) * log (n₂ / n₁)|` fits in the floor's width `2 * w`. -/
theorem plateauLoss_common_constant (hn₁ : 0 < n₁) (hn₂ : 0 < n₂) (hc : 0 < cstar)
    (hw : |(e - estar) * log (n₂ / n₁)| ≤ 2 * w) :
    ∃ c, IsOpt (plateauLoss estar cstar w) e n₁ c ∧ IsOpt (plateauLoss estar cstar w) e n₂ c := by
  have hpos : 0 < cstar * exp (-((e - estar) * (log n₁ + log n₂) / 2)) := mul_pos hc (exp_pos _)
  rw [log_div hn₂.ne' hn₁.ne', abs_le] at hw
  refine ⟨_, plateauLoss_isOpt hpos ?_, plateauLoss_isOpt hpos ?_⟩ <;>
  · rw [log_ratio (by assumption) hc hpos, log_mul hc.ne' (exp_pos _).ne', log_exp, abs_le]
    constructor <;> linarith

/-- A one-sided bowl: only coefficients above the optimum `cstar * n ^ estar` are penalised. -/
noncomputable def hingeLoss (estar cstar n θ : ℝ) : ℝ := max 0 (log (θ / (cstar * n ^ estar))) ^ 2

/-- **2C, the hypothesis is needed (all sizes).** On the one-sided bowl an exponent that is too small costs nothing:
    every constant `c ≤ cstar` is optimal at every size `n ≥ 1`. -/
theorem hingeLoss_isOpt (hn : 1 ≤ n) (hcs : 0 < cstar) (hc : 0 < c) (hle : c ≤ cstar) (he : e ≤ estar) :
    IsOpt (hingeLoss estar cstar) e n c := by
  have hlog : log (c * n ^ e / (cstar * n ^ estar)) ≤ 0 := by
    rw [log_ratio (zero_lt_one.trans_le hn) hcs hc]
    linarith [log_le_log hc hle, mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 he) (log_nonneg hn)]
  refine ⟨hc, fun c' _ => ?_⟩
  rw [paramLoss, hingeLoss, max_eq_left hlog, zero_pow two_ne_zero]
  exact sq_nonneg (max 0 (log (c' * n ^ e / (cstar * n ^ estar))))

/-- The one-sided bowl satisfies no no-escape hypothesis with a profile positive off 0. -/
theorem hingeLoss_not_basinLower {g : ℝ → ℝ} (hn : 1 ≤ n) (hc : 0 < cstar) (hg : ∀ t, 0 < t → 0 < g t)
    (h0 : 0 ≤ g 0) : ¬ BasinLower (hingeLoss estar cstar) g estar cstar n := fun h => by
  have h1 := (h.uniqueOpt hc hg h0 (cstar / 2)).1 (hingeLoss_isOpt hn hc (half_pos hc) (half_le_self hc.le) le_rfl)
  linarith

end TensorEngine.Keystone
