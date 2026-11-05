/- Muon's step and grown part act at most with the flat gain: ‖orthogonalise(d)‖_op ≤ 1.21 for every input
   (NewtonSchulz.lean), so ΔW = −η_t O_t has operator norm at most 1.21 ηm and the grown part G = −Σ_{s<t} η_s O_s
   at most (t − 1) 1.21 ηm: ms(k ΔW u) ≤ k² (1.21 ηm)² (n/m) ms(u) for every u, however u depends on the weights.
   The model's flat reading splits this as qmu · Gq with the rank r: entry scale (1.21 ηm)² r/(m n) and gain n²/r
   (the product, the only thing the action depends on, is independent of r). -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Proofs.UpdateActions.Entries
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp Claims

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **Muon's step and grown part act at most with the flat gain, for every input and change.** The step at count
    t ≥ 1 is ΔW = −η_t · `Ops.orthogonalise ks eps d_t` (the executed Newton-Schulz direction of ANY matrix d_t, in
    the optimizer the Nesterov combination of the gradient and the momentum), the grown part the sum of the earlier
    steps, |η_s| ≤ ηm, eps ≥ 0. With σ = 1.21 ηm, a rank scale rk > 0 (a count; the model's rank
    r = min(R, fan_in, fan_out)), qmu = σ² rk/(m n) (the flat entry scale) and Gq = n²/rk (the flat gain): the
    `actions` field holds with Ka = 1. Hypotheses: `hmu`, `hgr` (qmu has the scales μ, gr), `hgs` (Gq the gains). -/
theorem actions_of_muon {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    (ks : ℕ) (eps : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N) (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ)
    (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * Ops.orthogonalise ks (eps N) (d N ω t) i j)
    (hG : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j)
    (rk : ℝ → ℝ) (hrk : ∀ N : ℝ, 1 ≤ N → 0 < rk N)
    (hmu : Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N)) μ)
    (hgr : Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N)) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2 / rk N) gs) :
    ActionsField L A r X DX μ gr gs := by
  set Tg : ℝ := max 1 ((t : ℝ) - 1) with hTg
  have hT : 1 ≤ Tg := le_max_left _ _
  have hT2 : 1 ≤ Tg ^ 2 := one_le_pow₀ hT
  have hηm : ∀ N, 0 ≤ ηm N := fun N => (abs_nonneg _).trans (hη t ht le_rfl N)
  have hη0 : 0 ≤ ((t : ℝ) - 1) := by
    rcases eq_or_lt_of_le ht with h | h
    · rw [← h]; simp
    · have : (1 : ℝ) < t := by exact_mod_cast h
      linarith
  -- operator-norm bounds of the step and the grown part
  have hO : ∀ N ω s, OpBound (Ops.orthogonalise ks (eps N) (d N ω s)) ((121 / 100) ^ 2) := fun N ω s =>
    orthogonalise_opBound ks (eps N) (heps N) _
  have hstep : ∀ N ω, OpBound (L.ΔW N ω) ((121 / 100 * ηm N) ^ 2) := fun N ω => by
    have h1 := opBound_smul (-(η t N)) (hO N ω t)
    have e : L.ΔW N ω = fun i j => -(η t N) * Ops.orthogonalise ks (eps N) (d N ω t) i j := funext fun i =>
      funext fun j => hΔ N ω i j
    rw [e]
    refine h1.mono ?_
    have := hη t ht le_rfl N
    have h2 : (η t N) ^ 2 ≤ ηm N ^ 2 := by
      calc (η t N) ^ 2 = |η t N| ^ 2 := (sq_abs _).symm
        _ ≤ ηm N ^ 2 := pow_le_pow_left₀ (abs_nonneg _) this 2
    calc (-(η t N)) ^ 2 * (121 / 100) ^ 2 = (η t N) ^ 2 * (121 / 100) ^ 2 := by ring
      _ ≤ ηm N ^ 2 * (121 / 100) ^ 2 := mul_le_mul_of_nonneg_right h2 (sq_nonneg _)
      _ = (121 / 100 * ηm N) ^ 2 := by ring
  have hgrown : ∀ N ω, OpBound (L.G N ω) (Tg ^ 2 * (121 / 100 * ηm N) ^ 2) := fun N ω => by
    have hs : ∀ s ∈ Finset.Ico 1 t, OpBound (fun i j => -(η s N) * Ops.orthogonalise ks (eps N) (d N ω s) i j)
        ((121 / 100 * ηm N) ^ 2) := fun s hs => by
      obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
      refine (opBound_smul (-(η s N)) (hO N ω s)).mono ?_
      have := hη s h1 h2.le N
      have h2' : (η s N) ^ 2 ≤ ηm N ^ 2 := by
        calc (η s N) ^ 2 = |η s N| ^ 2 := (sq_abs _).symm
          _ ≤ ηm N ^ 2 := pow_le_pow_left₀ (abs_nonneg _) this 2
      calc (-(η s N)) ^ 2 * (121 / 100) ^ 2 = (η s N) ^ 2 * (121 / 100) ^ 2 := by ring
        _ ≤ ηm N ^ 2 * (121 / 100) ^ 2 := mul_le_mul_of_nonneg_right h2' (sq_nonneg _)
        _ = (121 / 100 * ηm N) ^ 2 := by ring
    have h1 := opBound_sum (Finset.Ico 1 t) (fun s i j => -(η s N) * Ops.orthogonalise ks (eps N) (d N ω s) i j)
      (fun _ => (121 / 100 * ηm N) ^ 2) hs
    have e : L.G N ω = fun i j => ∑ s ∈ Finset.Ico 1 t,
        -(η s N) * Ops.orthogonalise ks (eps N) (d N ω s) i j := funext fun i => funext fun j => by
      rw [hG N ω i j, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun s _ => by ring
    rw [e]
    refine h1.mono ?_
    rw [Finset.sum_const, nsmul_eq_mul, Nat.card_Ico, Nat.cast_sub ht]
    have hle : ((t : ℝ) - 1) ≤ Tg := le_max_right _ _
    have hc : ((((t : ℝ) - 1) : ℝ) ) ^ 2 ≤ Tg ^ 2 := pow_le_pow_left₀ hη0 hle 2
    calc (((t : ℝ) - ((1 : ℕ) : ℝ)) * (((t : ℝ) - ((1 : ℕ) : ℝ)) * (121 / 100 * ηm N) ^ 2))
        = ((t : ℝ) - 1) ^ 2 * (121 / 100 * ηm N) ^ 2 := by push_cast; ring
      _ ≤ Tg ^ 2 * (121 / 100 * ηm N) ^ 2 := mul_le_mul_of_nonneg_right hc (sq_nonneg _)
  -- the model's values
  have hq0 : Nonneg (fun N => (121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N)) := fun N hN =>
    div_nonneg (mul_nonneg (sq_nonneg _) (hrk N hN).le) (mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  refine actions_of_opBound L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm (fun N => (121 / 100 * ηm N) ^ 2)
    (fun N => Tg ^ 2 * (121 / 100 * ηm N) ^ 2) hstep hgrown (fun N hN => ?_)
    (fun N => (121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N))
    (fun N => Tg ^ 2 * ((121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N))) (fun N => (nn N : ℝ) ^ 2 / rk N) 1 hmu
    (upper_cmul (sq_nonneg Tg) hgr) hgs le_rfl hq0 (fun N hN => mul_nonneg (sq_nonneg Tg) (hq0 N hN))
    (fun N hN => div_nonneg (sq_nonneg _) (hrk N hN).le) (fun N hN => ?_) (fun N hN => ?_)
  · have : (121 / 100 * ηm N) ^ 2 ≤ Tg ^ 2 * (121 / 100 * ηm N) ^ 2 := by
      nlinarith [sq_nonneg (121 / 100 * ηm N)]
    exact this
  · have hm0 : (m N : ℝ) ≠ 0 := (Nat.cast_pos.2 (hm N)).ne'
    have hn0 : (nn N : ℝ) ≠ 0 := (Nat.cast_pos.2 (hn N)).ne'
    have h0 := (hrk N hN).ne'
    have : (121 / 100 * ηm N) ^ 2 * ((nn N : ℝ) / m N)
        = 1 * ((nn N : ℝ) ^ 2 / rk N * ((121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N))) := by
      field_simp
    exact this.le
  · have hm0 : (m N : ℝ) ≠ 0 := (Nat.cast_pos.2 (hm N)).ne'
    have hn0 : (nn N : ℝ) ≠ 0 := (Nat.cast_pos.2 (hn N)).ne'
    have h0 := (hrk N hN).ne'
    have : Tg ^ 2 * (121 / 100 * ηm N) ^ 2 * ((nn N : ℝ) / m N)
        = 1 * ((nn N : ℝ) ^ 2 / rk N * (Tg ^ 2 * ((121 / 100 * ηm N) ^ 2 * rk N / (m N * nn N)))) := by
      field_simp
    exact this.le

/-! ### The flat gains and entry scale from the model's rank -/

/-- The rank scale of the engine's flat rule: N^val(min(fan_in, fan_out)), capped by N^val R when the update's rank is
    capped at R (`Orthogonal(rank=R)`), or N^val r for an exact rank r (`assumptions.ExactRank`). -/
noncomputable def flatRank (A : Finset String) (r : String → ℝ) (fi fo : Exp) (rk : Option RankSetting) (N : ℝ) : ℝ :=
  match rk with
  | none => N ^ val A r (fi.min fo)
  | some (.cap R) => min (N ^ val A r (fi.min fo)) (N ^ val A r R)
  | some (.exact R) => N ^ val A r R

/-- `flatRank`'s exponent: N^`flatRankVal` = `flatRank` for N ≥ 1 (`flatRank_eq`). -/
noncomputable def flatRankVal (A : Finset String) (r : String → ℝ) (fi fo : Exp) : Option RankSetting → ℝ
  | none => val A r (fi.min fo)
  | some (.cap R) => min (val A r (fi.min fo)) (val A r R)
  | some (.exact R) => val A r R

theorem flatRank_eq (fi fo : Exp) (rk : Option RankSetting) {N : ℝ} (hN : 1 ≤ N) :
    flatRank A r fi fo rk N = N ^ flatRankVal A r fi fo rk := by
  rcases rk with _ | (R | R)
  · rfl
  · simp only [flatRank, flatRankVal]
    rcases le_total (val A r (fi.min fo)) (val A r R) with h | h
    · rw [min_eq_left h, min_eq_left (Real.rpow_le_rpow_of_exponent_le hN h)]
    · rw [min_eq_right h, min_eq_right (Real.rpow_le_rpow_of_exponent_le hN h)]
  · rfl

theorem flatRank_pos (fi fo : Exp) (rk : Option RankSetting) {N : ℝ} (hN : 1 ≤ N) : 0 < flatRank A r fi fo rk N := by
  rw [flatRank_eq fi fo rk hN]
  exact Real.rpow_pos_of_pos (by linarith) _

/-- The capped (or uncapped) case of `upperSum_flat`. -/
theorem upperSum_flat_cap {fi fo pos : Exp} {rk : Option Exp} {gs : List Exp} {nn : ℝ → ℕ} (hr : ∀ a, 0 ≤ r a)
    (hug : updateGains fi fo "flat" pos (rk.map .cap) = pure gs) (hn : SizeUpper A r nn fi) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2 / flatRank A r fi fo (rk.map .cap) N) gs := by
  obtain ⟨cn, hcn, hn⟩ := hn
  refine updateGains_flat_sound hr fi fo pos rk gs {} {} (run_of_pure hug {}) _ (fun N => N ^ val A r fi)
    (fun N => N ^ val A r (fi.min fo)) (fun N => N ^ val A r (match rk with | some R => R | none => fi))
    (fun N _ => rfl) (lower_count (fun N _ => rfl)) (fun R hR => ?_) (fun N hN => Real.rpow_pos_of_pos (by linarith) _)
    (fun N hN => Real.rpow_pos_of_pos (by linarith) _) (cn ^ 2) (fun N hN => ?_)
  · subst hR
    exact lower_count (fun N _ => rfl)
  · have hN0 : (0 : ℝ) < N := by linarith
    have hx : 0 < N ^ val A r (fi.min fo) := Real.rpow_pos_of_pos hN0 _
    refine le_trans (div_le_div_of_nonneg_right (pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2)
      (flatRank_pos fi fo _ hN).le) ?_
    have e : (cn * N ^ val A r fi) ^ 2 = cn ^ 2 * (N ^ val A r fi) ^ 2 := by ring
    rw [e, mul_div_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg cn)
    cases rk with
    | none => simp [flatRank]
    | some R =>
      have hy : 0 < N ^ val A r R := Real.rpow_pos_of_pos hN0 _
      simp only [Option.map_some, flatRank, Option.isSome_some, if_true]
      have hn2 : 0 ≤ (N ^ val A r fi) ^ 2 := sq_nonneg _
      rcases le_total (N ^ val A r (fi.min fo)) (N ^ val A r R) with h | h
      · rw [min_eq_left h]
        exact le_add_of_nonneg_right (div_nonneg hn2 hy.le)
      · rw [min_eq_right h]
        exact le_add_of_nonneg_left (div_nonneg hn2 hx.le)

/-- **The flat gains cover n²/rk**: with the rank scale `flatRank` and a fan-in n of order at most N^fi (`SizeUpper`), Gq = n²/rk has the scale
    of the engine's "flat" update gains (`updateGains … "flat" …`: fan_in − rank/2, one term per cap; at an exact rank
    r, fan_in − r/2). -/
theorem upperSum_flat {fi fo pos : Exp} {rk : Option RankSetting} {gs : List Exp} {nn : ℝ → ℕ} (hr : ∀ a, 0 ≤ r a)
    (hug : updateGains fi fo "flat" pos rk = pure gs) (hn : SizeUpper A r nn fi) :
    UpperSum A r (fun N => (nn N : ℝ) ^ 2 / flatRank A r fi fo rk N) gs := by
  rcases rk with _ | (R | R)
  · exact upperSum_flat_cap (rk := none) hr hug hn
  · exact upperSum_flat_cap (rk := some R) hr hug hn
  · obtain ⟨cn, hcn, hn⟩ := hn
    refine updateGains_flat_exact_sound fi fo pos R gs {} {} (run_of_pure hug {}) _ (fun N => N ^ val A r fi)
      (fun N => N ^ val A r R) (fun N _ => rfl) (lower_count (fun N _ => rfl))
      (fun N hN => Real.rpow_pos_of_pos (by linarith) _) (cn ^ 2) (fun N hN => ?_)
    refine le_trans (div_le_div_of_nonneg_right (pow_le_pow_left₀ (Nat.cast_nonneg _) (hn N hN) 2)
      (flatRank_pos fi fo _ hN).le) (le_of_eq ?_)
    simp only [flatRank]
    ring

/-- **The flat entry scale**: qmu = σ² rk/(m n) with σ² at most C ηm² and the sizes m, n of order at least N^fo, N^fi
    (`SizeLower`), rk = `flatRank`, has the scale μ whenever 2 val μ ≥ the exponent
    2 val(ηm) + val(rank) − val fi − val fo (the engine's `Orthogonal.entry`: sing + (rank − fan_in − fan_out)/2). -/
theorem upper_flatEntry {fi fo : Exp} {rkc : Option RankSetting} {μ : Exp} {m nn : ℝ → ℕ} (hr : ∀ a, 0 ≤ r a)
    {ηm : ℝ → ℝ} {s : Exp} (hs : Upper A r (fun N => ηm N ^ 2) s)
    (hn : SizeLower A r nn fi) (hm : SizeLower A r m fo)
    (hμ : 2 * val A r s + flatRankVal A r fi fo rkc - val A r fi - val A r fo ≤ 2 * val A r μ) :
    Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * flatRank A r fi fo rkc N / (m N * nn N)) μ := by
  obtain ⟨C, hC⟩ := hs
  obtain ⟨cn, hcn, hn⟩ := hn
  obtain ⟨cm, hcm, hm⟩ := hm
  have hC0 : 0 ≤ C := by
    have := hC 1 le_rfl
    simp at this
    exact le_trans (sq_nonneg _) this
  refine ⟨(121 / 100) ^ 2 * C / (cm * cn), fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  beta_reduce
  rw [flatRank_eq fi fo rkc hN]
  set ρ := flatRankVal A r fi fo rkc with hρ
  have hden : 0 < cm * N ^ val A r fo * (cn * N ^ val A r fi) := by positivity
  have hmn : cm * N ^ val A r fo * (cn * N ^ val A r fi) ≤ (m N : ℝ) * nn N :=
    mul_le_mul (hm N hN) (hn N hN) (by positivity) (Nat.cast_nonneg _)
  refine le_trans (div_le_div_of_nonneg_left (by positivity) hden hmn) ?_
  rw [div_le_iff₀ hden]
  have h1 : (121 / 100 * ηm N) ^ 2 = (121 / 100) ^ 2 * ηm N ^ 2 := by ring
  have hpow : N ^ ρ * N ^ (2 * val A r s) ≤ N ^ (2 * val A r μ) * (N ^ val A r fo * N ^ val A r fi) := by
    have hexp : ρ + 2 * val A r s ≤ 2 * val A r μ + (val A r fo + val A r fi) := by linarith
    calc N ^ ρ * N ^ (2 * val A r s) = N ^ (ρ + 2 * val A r s) := (Real.rpow_add hN0 _ _).symm
      _ ≤ N ^ (2 * val A r μ + (val A r fo + val A r fi)) := Real.rpow_le_rpow_of_exponent_le hN hexp
      _ = N ^ (2 * val A r μ) * (N ^ val A r fo * N ^ val A r fi) := by
          rw [Real.rpow_add hN0, Real.rpow_add hN0]
  have hηb := hC N hN
  calc (121 / 100 * ηm N) ^ 2 * N ^ ρ = (121 / 100) ^ 2 * (ηm N ^ 2 * N ^ ρ) := by rw [h1]; ring
    _ ≤ (121 / 100) ^ 2 * ((C * N ^ (2 * val A r s)) * N ^ ρ) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hηb (Real.rpow_nonneg hN0.le _)) (sq_nonneg _)
    _ = (121 / 100) ^ 2 * C * (N ^ ρ * N ^ (2 * val A r s)) := by ring
    _ ≤ (121 / 100) ^ 2 * C * (N ^ (2 * val A r μ) * (N ^ val A r fo * N ^ val A r fi)) :=
        mul_le_mul_of_nonneg_left hpow (mul_nonneg (sq_nonneg _) hC0)
    _ = (121 / 100) ^ 2 * C / (cm * cn) * N ^ (2 * val A r μ) * (cm * N ^ val A r fo * (cn * N ^ val A r fi)) := by
        field_simp

end TensorEngine.Rules.Actions
