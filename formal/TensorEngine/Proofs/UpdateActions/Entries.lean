/- The worst-case ("aligned") action of a step with bounded entries or bounded Frobenius norm, and the step
   directions of the executed optimizers whose entries are bounded (Adam, sign descent / Lion, and any direction
   with a uniform entry bound): the `actions` field with the update gain Gq = n² (the engine's "aligned" gain
   fan_in), for every input and change however they depend on the weights. Also: when the engine's "sign" gains
   are at least the worst case (bounded positions). -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.Actions
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp Claims

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **The worst-case action of a step with bounded Frobenius norm** (the aligned reading, Gq = n², entry scale
    qmu = q): if for every draw the step's entries have mean square at most q (ΣΣ ΔW² ≤ m n q) and the grown part's
    at most Tg² q (Tg ≥ 1: the grown part is a sum of at most Tg steps), then the `actions` field holds with
    Gq = n² for ANY input and changes, however they depend on the step. The model's scales: q ~ μ, q ~ gr, and
    n² ~ the gains `gs` (`hgs`). -/
theorem actions_of_frobenius {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    (q : ℝ → ℝ) (Tg : ℝ) (hT : 1 ≤ Tg) (hq0 : Nonneg q)
    (hΔ : ∀ N ω, ∑ i, ∑ j, L.ΔW N ω i j ^ 2 ≤ m N * nn N * q N)
    (hG : ∀ N ω, ∑ i, ∑ j, L.G N ω i j ^ 2 ≤ m N * nn N * (Tg ^ 2 * q N))
    (hmu : Upper A r q μ) (hgr : Upper A r q gr) (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) :
    ActionsField L A r X DX μ gr gs := by
  have hT2 : 1 ≤ Tg ^ 2 := one_le_pow₀ hT
  refine actions_of_opBound L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm (fun N => m N * nn N * q N)
    (fun N => m N * nn N * (Tg ^ 2 * q N)) (fun N ω => opBound_of_frobenius_le (hΔ N ω))
    (fun N ω => opBound_of_frobenius_le (hG N ω)) (fun N hN => ?_) q (fun N => Tg ^ 2 * q N)
    (fun N => (nn N : ℝ) ^ 2) 1 hmu (upper_cmul (sq_nonneg Tg) hgr) hgs le_rfl hq0
    (fun N hN => mul_nonneg (sq_nonneg Tg) (hq0 N hN)) (fun N _ => sq_nonneg _) (fun N hN => ?_) (fun N hN => ?_)
  · have hmn : (0 : ℝ) ≤ m N * nn N := mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
    have := hq0 N hN
    nlinarith [mul_nonneg hmn this]
  · have hm0 : (m N : ℝ) ≠ 0 := (Nat.cast_pos.2 (hm N)).ne'
    have : (m N : ℝ) * nn N * q N * ((nn N : ℝ) / m N) = 1 * ((nn N : ℝ) ^ 2 * q N) := by
      field_simp
    exact this.le
  · have hm0 : (m N : ℝ) ≠ 0 := (Nat.cast_pos.2 (hm N)).ne'
    have : (m N : ℝ) * nn N * (Tg ^ 2 * q N) * ((nn N : ℝ) / m N) = 1 * ((nn N : ℝ) ^ 2 * (Tg ^ 2 * q N)) := by
      field_simp
    exact this.le

/-- Entries squared at most q give Frobenius mean square at most q. -/
theorem frobenius_le_of_entries {m n : ℕ} (W : Fin m → Fin n → ℝ) (q : ℝ) (h : ∀ i j, W i j ^ 2 ≤ q) :
    ∑ i, ∑ j, W i j ^ 2 ≤ m * n * q := by
  calc ∑ i, ∑ j, W i j ^ 2 ≤ ∑ _i : Fin m, ∑ _j : Fin n, q :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h i j
    _ = m * n * q := by simp [mul_assoc]

/-- **The worst-case action of steps with bounded entries.** The step at count t ≥ 1 is ΔW = −η_t u_t and the grown
    part is the sum of the earlier steps, G = −Σ_{1 ≤ s < t} η_s u_s, where the unit-learning-rate direction u_s has
    every entry at most cB in absolute value (for every draw: whatever the gradients) and the learning rates are at
    most ηm in absolute value. Then the `actions` field holds with Gq = n², qmu = (ηm cB)², for any input and
    changes. `hmu`: (ηm)² has the scale μ (the model's step scale, the learning rate times the O(1) entry). -/
theorem actions_of_directions {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    (u : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (cB : ℝ) (hu : ∀ N ω i j s, |u N ω i j s| ≤ cB)
    (t : ℕ) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * u N ω i j t)
    (hG : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * u N ω i j s) (ht : 1 ≤ t)
    (hmu : Upper A r (fun N => ηm N ^ 2) μ) (hgr : Upper A r (fun N => ηm N ^ 2) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) :
    ActionsField L A r X DX μ gr gs := by
  set Tg : ℝ := max 1 ((t : ℝ) - 1) with hTg
  have hT : 1 ≤ Tg := le_max_left _ _
  have hentry : ∀ N ω i j, |L.ΔW N ω i j| ≤ ηm N * cB := fun N ω i j => by
    rw [hΔ, abs_mul, abs_neg]
    exact mul_le_mul (hη t ht le_rfl N) (hu N ω i j t) (abs_nonneg _) ((abs_nonneg _).trans (hη t ht le_rfl N))
  have hGent : ∀ N ω i j, |L.G N ω i j| ≤ ((t : ℝ) - 1) * (ηm N * cB) := fun N ω i j => by
    rw [hG, abs_neg]
    calc |∑ s ∈ Finset.Ico 1 t, η s N * u N ω i j s| ≤ ∑ s ∈ Finset.Ico 1 t, |η s N * u N ω i j s| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _s ∈ Finset.Ico 1 t, ηm N * cB := Finset.sum_le_sum fun s hs => by
          obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
          rw [abs_mul]
          exact mul_le_mul (hη s h1 h2.le N) (hu N ω i j s) (abs_nonneg _)
            ((abs_nonneg _).trans (hη s h1 h2.le N))
      _ = ((t : ℝ) - 1) * (ηm N * cB) := by
          rw [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul, Nat.cast_sub ht]; simp
  have hq0 : Nonneg (fun N => (ηm N * cB) ^ 2) := fun N _ => sq_nonneg _
  refine actions_of_frobenius L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm (fun N => (ηm N * cB) ^ 2) Tg hT hq0
    (fun N ω => frobenius_le_of_entries _ _ fun i j => ?_) (fun N ω => frobenius_le_of_entries _ _ fun i j => ?_)
    ?_ ?_ hgs
  · exact (sq_le_sq' (neg_le_of_abs_le (hentry N ω i j)) (le_of_abs_le (hentry N ω i j)))
  · have h1 := hGent N ω i j
    have h0 : 0 ≤ ((t : ℝ) - 1) * (ηm N * cB) := (abs_nonneg _).trans h1
    have hle : ((t : ℝ) - 1) ≤ Tg := le_max_right _ _
    have h2 : |L.G N ω i j| ≤ Tg * |ηm N * cB| := by
      refine h1.trans ?_
      have hη0 : 0 ≤ ((t : ℝ) - 1) := by
        rcases eq_or_lt_of_le ht with h | h
        · rw [← h]; simp
        · have : (1 : ℝ) < t := by exact_mod_cast h
          linarith
      calc ((t : ℝ) - 1) * (ηm N * cB) ≤ ((t : ℝ) - 1) * |ηm N * cB| :=
            mul_le_mul_of_nonneg_left (le_abs_self _) hη0
        _ ≤ Tg * |ηm N * cB| := mul_le_mul_of_nonneg_right hle (abs_nonneg _)
    calc L.G N ω i j ^ 2 = |L.G N ω i j| ^ 2 := (sq_abs _).symm
      _ ≤ (Tg * |ηm N * cB|) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h2 2
      _ = Tg ^ 2 * (ηm N * cB) ^ 2 := by rw [mul_pow, sq_abs]
  · obtain ⟨C, hC⟩ := hmu
    exact ⟨cB ^ 2 * C, fun N hN => by
      have := hC N hN
      calc (ηm N * cB) ^ 2 = cB ^ 2 * ηm N ^ 2 := by ring
        _ ≤ cB ^ 2 * (C * N ^ (2 * val A r μ)) := mul_le_mul_of_nonneg_left this (sq_nonneg _)
        _ = _ := by ring⟩
  · obtain ⟨C, hC⟩ := hgr
    exact ⟨cB ^ 2 * C, fun N hN => by
      have := hC N hN
      calc (ηm N * cB) ^ 2 = cB ^ 2 * ηm N ^ 2 := by ring
        _ ≤ cB ^ 2 * (C * N ^ (2 * val A r gr)) := mul_le_mul_of_nonneg_left this (sq_nonneg _)
        _ = _ := by ring⟩

/-! ### The engine's gains cover the worst case -/

/-- The run of a `pure` computation. -/
theorem run_of_pure {α : Type} {x : RuleM α} {a : α} (h : x = pure a) (s : Effects) : x.run s = .ok (a, s) := by
  rw [h]; rfl

/-- **The aligned gains** (`updateGains … "aligned" …`, the update gain fan_in): Gq = n² has the scale of the gains,
    for a fan-in n of order at most N^fi (`SizeUpper`: n ≤ c N^fi; sizes are integers, never exact powers). -/
theorem upperSum_sq_aligned {fi fo pos : Exp} {rk : Option Exp} {gs : List Exp} {nn : ℝ → ℕ}
    (hug : updateGains fi fo "aligned" pos rk = pure gs) (hn : SizeUpper A r nn fi) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs := by
  obtain ⟨cn, hcn, hn⟩ := hn
  exact updateGains_aligned_sound fi fo pos rk gs {} {} (run_of_pure hug {}) _ (fun N => N ^ val A r fi)
    (fun N _ => rfl) (cn ^ 2) fun N hN =>
      (pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2).trans (le_of_eq (by ring))

/-- **The sign gains cover the worst case when the positions are bounded**: with P = N^positions at most Cp (e.g.
    one position, or `val positions ≤ 0`), n² ≤ Cp (n²/P + n) up to a constant, so the engine's "sign" gains
    (`updateGains … "sign" …`: n²/P + n) are at least the worst-case aligned gain n². With growing positions
    they are smaller and the worst case does not give them (`SignCoherence`). -/
theorem upperSum_sq_sign {fi fo pos : Exp} {rk : Option Exp} {gs : List Exp} {nn : ℝ → ℕ} (hr : ∀ a, 0 ≤ r a)
    (hug : updateGains fi fo "sign" pos rk = pure gs) (hn : SizeUpper A r nn fi) {P : ℝ → ℝ}
    (hP : ∀ N : ℝ, 1 ≤ N → P N = N ^ val A r pos) {Cp : ℝ} (hCp : ∀ N : ℝ, 1 ≤ N → P N ≤ Cp) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs := by
  obtain ⟨cn, hcn, hn⟩ := hn
  refine updateGains_sign_sound hr fi fo pos rk gs {} {} (run_of_pure hug {}) _ (fun N => N ^ val A r fi) P
    (fun N _ => rfl) hP (cn ^ 2 * Cp) fun N hN => ?_
  have hP0 : 0 < P N := by rw [hP N hN]; exact Real.rpow_pos_of_pos (by linarith) _
  have hn0 : 0 ≤ N ^ val A r fi := Real.rpow_nonneg (by linarith) _
  refine le_trans (pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2) ?_
  have h1 : (N ^ val A r fi) ^ 2 ≤ Cp * ((N ^ val A r fi) ^ 2 / P N) := by
    have e : (N ^ val A r fi) ^ 2 = P N * ((N ^ val A r fi) ^ 2 / P N) := by field_simp
    calc (N ^ val A r fi) ^ 2 = P N * ((N ^ val A r fi) ^ 2 / P N) := e
      _ ≤ Cp * ((N ^ val A r fi) ^ 2 / P N) :=
          mul_le_mul_of_nonneg_right (hCp N hN) (div_nonneg (sq_nonneg _) hP0.le)
  have hCp0 : 0 ≤ Cp := hP0.le.trans (hCp N hN)
  have h2 : 0 ≤ N ^ val A r fi := hn0
  calc (cn * N ^ val A r fi) ^ 2 = cn ^ 2 * (N ^ val A r fi) ^ 2 := by ring
    _ ≤ cn ^ 2 * (Cp * ((N ^ val A r fi) ^ 2 / P N)) := mul_le_mul_of_nonneg_left h1 (sq_nonneg _)
    _ ≤ cn ^ 2 * Cp * ((N ^ val A r fi) ^ 2 / P N + N ^ val A r fi) := by
        have : 0 ≤ cn ^ 2 * Cp * N ^ val A r fi := mul_nonneg (mul_nonneg (sq_nonneg _) hCp0) h2
        nlinarith

end TensorEngine.Rules.Actions
