import Mathlib.Algebra.BigOperators.NatAntidiagonal
import Mathlib.Algebra.Polynomial.Derivative
import Mathlib.RingTheory.PowerSeries.Basic
import TensorEngine.Proofs.MuonBatch.Sums
import TensorEngine.Proofs.Programs.BPLikePlus.YangDerivative
import TensorEngine.Proofs.ProgramsModes.VarDim
import TensorEngine.Proofs.TPCor.RMT.Semicircle

open Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

def marchenkoPastur (ρ : ℝ) : Measure ℝ :=
  let a := (1 - Real.sqrt ρ) ^ 2
  let b := (1 + Real.sqrt ρ) ^ 2
  ENNReal.ofReal (1 - ρ⁻¹) • Measure.dirac 0 +
    volume.withDensity (fun x : ℝ =>
      ENNReal.ofReal (Real.sqrt ((b - x) * (x - a)) / (2 * Real.pi * ρ * x)))

def narayanaMoment (ρ : ℝ) (k : ℕ) : ℝ :=
  if k = 0 then 1 else
    ∑ j : Fin k, ((k.choose (j.val + 1) : ℝ) * (k.choose j.val : ℝ) / k) * ρ ^ j.val

/-- The first matmul samples the row-class probe and later uses alternate Aᵀ and A [MP:33–37]. -/
def wishartProgram : VardimReal.Spec Bool where
  M := 2
  source w := decide (w = 0)
  target _ := true
  mat k := if k = 0 then 0 else 1
  tr k := decide (k % 2 = 1)
  σ _ := 1
  φ k := match k with
    | 0 => fun _ _ => 1
    | j + 1 => fun _ u => u (Fin.last j)
  ψ _ _ _ := 0
  momentClass _ := true

def wishartLimit (ρ : ℝ) (k : ℕ) : ℝ :=
  wishartProgram.realLimit (fun c => if c then ρ else 1) true
    (fun u : Fin (2 * k + 1) → ℝ => u 0 * u (Fin.last (2 * k)))

def wishart {m n : ℕ} (G : Fin m → Fin n → ℝ) : Square m :=
  let A : Matrix (Fin m) (Fin n) ℝ := (Real.sqrt n)⁻¹ • Matrix.of G
  A * A.conjTranspose

theorem wishart_hermitian {m n : ℕ} (G : Fin m → Fin n → ℝ) : (wishart G).IsHermitian :=
  Matrix.isHermitian_mul_conjTranspose_self _

/-- Each row-class endpoint is the corresponding Gram power on the original probe [MP:33–39]. -/
theorem wishart_program_power (k : ℕ) (N : Bool → ℕ)
    (W : VardimReal.WIdx wishartProgram N → ℝ) (i : Fin (N true)) :
    let G := VardimReal.matrix wishartProgram (n := N) W (1 : Fin 2)
    let run := VardimReal.execute wishartProgram N W
    run (2 * k + 1) (Fin.last (2 * k)) i =
      ((wishart G ^ k).mulVec (fun j => run 1 0 j)) i := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {m : ℕ → ℕ}

structure RectDraw (P : Measure Ω) (m : ℕ → ℕ) where
  raw : (n : ℕ) → Ω → Fin (m n) → Fin (n + 1) → ℝ
  law : ∀ n, MeasurePreserving (raw n) P (Limits.weightLaw (m n) (n + 1))

def Aspect (m : ℕ → ℕ) (ρ : ℝ) : Prop :=
  (∀ n, 0 < m n) ∧ 0 < ρ ∧ Tendsto (fun n => (m n : ℝ) / (n + 1 : ℕ)) atTop (𝓝 ρ)

/-- The row-class conditional mean in the proportional VarDim master theorem [MP:37–51]. -/
theorem wishart_trace_to_program (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (wishartLimit ρ k) := by
  sorry

/-- The two hat expansions have different reverse-use coefficients [MP:98–137]. -/
def WishartRecurrence (ρ : ℝ) (a b : ℕ → ℕ → ℝ) : Prop :=
  (∀ i, a i i = 1 ∧ (0 < i → b i i = 1)) ∧
  (∀ i l, l < i → a i l =
    ∑ j : Fin i, if l ≤ j.val then a j.val l * b i (j.val + 1) else 0) ∧
  (∀ i l, 0 < l → l < i → b i l =
    ρ * ∑ j : Fin i, if l ≤ j.val then b j.val l * a (i - 1) j.val else 0)

section WishartHats

open VardimReal

local notation "S" => wishartProgram

/-- Widths relative to the column class. -/
private abbrev wishartRatio (ρ : ℝ) (c : Bool) : ℝ := if c then ρ else 1

/-- The fresh probe is excluded from the two alternating reverse histories. -/
private lemma wishart_reverse (t r : ℕ) :
    (S).reverse t r ↔ 0 < t ∧ 0 < r ∧ t % 2 ≠ r % 2 := by
  by_cases ht : t = 0 <;> by_cases hr : r = 0 <;>
    by_cases et : t % 2 = 1 <;> by_cases er : r % 2 = 1 <;>
    simp [Spec.reverse, wishartProgram, ht, hr, et, er] <;> omega

/-- Expand in formal hat coordinates before evaluating on their Gaussian law. -/
private def wishartHatCoeff (ρ : ℝ) : ℕ → ℕ → ℝ
  | 0, s => if s = 0 then 1 else 0
  | n + 1, s => (if s = n + 1 then 1 else 0) +
      ∑ r : Fin (n + 1), if (S).reverse (n + 1) r then
        (S).hatScale (wishartRatio ρ) (n + 1) * wishartHatCoeff ρ n r *
          wishartHatCoeff ρ (r.val - 1) s else 0
termination_by t _ => t
decreasing_by all_goals omega

/-- Only the new hat contributes at or above the diagonal. -/
private lemma wishartHatCoeff_top (ρ : ℝ) (t s : ℕ) (hs : t ≤ s) :
    wishartHatCoeff ρ t s = if s = t then 1 else 0 := by
  induction t using Nat.strong_induction_on generalizing s with
  | h t ih =>
    cases t with
    | zero => rw [wishartHatCoeff]
    | succ n =>
      have hz (r : Fin (n + 1)) : wishartHatCoeff ρ (r.val - 1) s = 0 := by
        rw [ih (r.val - 1) (by omega) s (by omega), if_neg (show s ≠ r.val - 1 by omega)]
      rw [wishartHatCoeff]
      simp [hz]

/-- The reversed history contributes only below the new hat. -/
private lemma wishartHatCoeff_lt (ρ : ℝ) {t s : ℕ} (h : s < t) :
    wishartHatCoeff ρ t s = ∑ r : Fin t, if (S).reverse t r then
      (S).hatScale (wishartRatio ρ) t * wishartHatCoeff ρ (t - 1) r *
        wishartHatCoeff ρ (r.val - 1) s else 0 := by
  cases t with
  | zero => omega
  | succ n => simp only [wishartHatCoeff.eq_2, if_neg h.ne, zero_add, Nat.add_sub_cancel]

/-- Group consecutive transposed and forward uses. -/
private lemma wishart_pairs (g : ℕ → ℝ) (i : ℕ) :
    (∑ r : Fin (2 * i), g r) = ∑ j : Fin i, (g (2 * j.val) + g (2 * j.val + 1)) := by
  simpa [Nat.mul_comm, Fin.sum_univ_two] using Programs.GenX.MuonBatch.sum_fin_blocks g 2 i

/-- Restricting the formal expansion to each orientation yields the two TP3 recurrences. -/
private lemma wishartHatCoeff_recurrence (ρ : ℝ) :
    WishartRecurrence ρ (fun i l => wishartHatCoeff ρ (2 * i) (2 * l))
      (fun i l => wishartHatCoeff ρ (2 * i - 1) (2 * l - 1)) := by
  let c := wishartHatCoeff ρ
  have off {t s : ℕ} (h : t < s) : c t s = 0 := by
    exact (wishartHatCoeff_top ρ t s h.le).trans (if_neg h.ne')
  refine ⟨fun i => ⟨?_, fun _ => ?_⟩, ?_, ?_⟩
  · simp [wishartHatCoeff_top]
  · simp [wishartHatCoeff_top]
  · intro i l hl
    let g (r : ℕ) := if (S).reverse (2 * i) r then
      (S).hatScale (wishartRatio ρ) (2 * i) * c (2 * i - 1) r * c (r - 1) (2 * l) else 0
    rw [wishartHatCoeff_lt ρ (show 2 * l < 2 * i by omega)]
    change (∑ r : Fin (2 * i), g r) = _
    rw [wishart_pairs g i]
    have scale : (S).hatScale (wishartRatio ρ) (2 * i) = 1 := by
      simp [Spec.hatScale, Spec.inputClass, wishartProgram, wishartRatio,
        show 2 * i ≠ 0 by omega, show (2 * i) % 2 ≠ 1 by omega]
    refine Finset.sum_congr rfl fun j _ => ?_
    have even : ¬ (S).reverse (2 * i) (2 * j.val) := by
      rw [wishart_reverse]
      omega
    have odd : (S).reverse (2 * i) (2 * j.val + 1) := by
      rw [wishart_reverse]
      omega
    simp only [g, if_neg even, if_pos odd, zero_add, scale, one_mul, Nat.add_sub_cancel]
    rw [show 2 * (j.val + 1) - 1 = 2 * j.val + 1 by omega]
    by_cases h : l ≤ j.val
    · rw [if_pos h, mul_comm]
    · rw [if_neg h, off (show 2 * j.val < 2 * l by omega), mul_zero]
  · intro i l hp hl
    let t := 2 * i - 1
    let g (r : ℕ) := if (S).reverse t r then
      (S).hatScale (wishartRatio ρ) t * c (t - 1) r * c (r - 1) (2 * l - 1) else 0
    have ht : t + 1 = 2 * i := by
      dsimp [t]
      omega
    have hg : g t = 0 := by simp [g, wishart_reverse]
    have pairs : (∑ r : Fin t, g r) = ∑ j : Fin i, (g (2 * j.val) + g (2 * j.val + 1)) := by
      calc
        _ = ∑ r : Fin (t + 1), g r := by
          rw [Fin.sum_univ_castSucc]
          simp [hg]
        _ = _ := by rw [ht, wishart_pairs]
    rw [wishartHatCoeff_lt ρ (show 2 * l - 1 < 2 * i - 1 by omega), Finset.mul_sum]
    change (∑ r : Fin t, g r) = _
    rw [pairs]
    have ht0 : t ≠ 0 := by omega
    have ht1 : t % 2 = 1 := by omega
    have scale : (S).hatScale (wishartRatio ρ) t = ρ := by
      simp [Spec.hatScale, Spec.inputClass, wishartProgram, wishartRatio, ht0, ht1]
    refine Finset.sum_congr rfl fun j _ => ?_
    have odd : ¬ (S).reverse t (2 * j.val + 1) := by
      rw [wishart_reverse]
      omega
    simp only [g, if_neg odd, add_zero, scale]
    have ht' : t - 1 = 2 * (i - 1) := by omega
    rw [ht']
    by_cases h : l ≤ j.val
    · have even : (S).reverse t (2 * j.val) := by
        rw [wishart_reverse]
        omega
      rw [if_pos even, if_pos h]
      ring
    · simp [h, off (show 2 * j.val - 1 < 2 * l - 1 by omega)]

/-- Projection and constant instructions are jointly Lipschitz in all their arguments. -/
private lemma wishart_regular (T : ℕ) : FeedbackPLProgram S T 1 0 := by
  refine ⟨zero_le_one, ?_, ?_⟩
  · intro k _ u v
    cases k with
    | zero => simp [wishartProgram]
    | succ n =>
      simpa [wishartProgram, Real.norm_eq_abs] using
        norm_le_pi_norm (u - v) (Fin.natAdd (n + 1) (Fin.last n))
  · intro k _ u v
    simp [wishartProgram]

/-- Each multiplication after the probe reads the preceding output. -/
private lemma wishart_previous {T : ℕ} (ρ : ℝ) (r : Fin T) (hr : 0 < r.val)
    (h : EuclideanSpace ℝ (Fin T)) :
    (S).feedbackInput (wishartRatio ρ) r h =
      (S).feedbackRow (wishartRatio ρ) T ((S).outputClass (r.val - 1)) h
        ⟨r.val - 1, by omega⟩ := by
  rcases r with ⟨_ | n, hn⟩
  · exact (Nat.lt_irrefl 0 hr).elim
  · have hc : (S).inputClass (n + 1) = (S).outputClass n := by
      by_cases hz : n = 0
      · subst n
        rfl
      · by_cases he : n % 2 = 1
        · simp [Spec.inputClass, Spec.outputClass, wishartProgram, hz, he,
            show (n + 1) % 2 ≠ 1 by omega]
        · simp [Spec.inputClass, Spec.outputClass, wishartProgram, hz, he,
            show (n + 1) % 2 = 1 by omega]
    change 1 * (S).feedbackRow (wishartRatio ρ) T ((S).inputClass (n + 1)) h _ =
      (S).feedbackRow (wishartRatio ρ) T ((S).outputClass n) h _
    rw [one_mul, hc]

/-- Discard the zero coefficients beyond the prefix used in a derivative. -/
private lemma wishart_prefix {n T : ℕ} (ρ : ℝ) (hn : n + 1 ≤ T) (h : Fin T → ℝ) :
    (∑ s : Fin T, wishartHatCoeff ρ n s * h s) =
      ∑ s : Fin (n + 1), wishartHatCoeff ρ n s * h (Fin.castLE hn s) := by
  obtain ⟨d, rfl⟩ : ∃ d, T = n + 1 + d := ⟨T - (n + 1), by omega⟩
  have hz (s : Fin d) : wishartHatCoeff ρ n (n + 1 + s.val) = 0 := by
    rw [wishartHatCoeff_top ρ n (n + 1 + s.val) (by omega),
      if_neg (show n + 1 + s.val ≠ n by omega)]
  rw [Fin.sum_univ_add]
  simp [Fin.castAdd, Fin.natAdd, Fin.castLE, hz]

/-- Evaluating a coefficient row distributes each reverse-use correction over the earlier hats. -/
private lemma wishart_expand_succ {T n : ℕ} (ρ : ℝ) (hk : n + 1 < T) (h : Fin T → ℝ) :
    (∑ s : Fin T, wishartHatCoeff ρ (n + 1) s * h s) = h ⟨n + 1, hk⟩ +
      ∑ r : Fin (n + 1), if (S).reverse (n + 1) r then
        (S).hatScale (wishartRatio ρ) (n + 1) * wishartHatCoeff ρ n r *
          (∑ s : Fin T, wishartHatCoeff ρ (r.val - 1) s * h s) else 0 := by
  have he (s : Fin T) : s.val = n + 1 ↔ s = ⟨n + 1, hk⟩ := Fin.ext_iff.symm
  have seed : (∑ s : Fin T, (if s.val = n + 1 then (1 : ℝ) else 0) * h s) =
      h ⟨n + 1, hk⟩ := by simp [he, ite_mul]
  simp_rw [wishartHatCoeff.eq_2, add_mul, Finset.sum_mul]
  rw [Finset.sum_add_distrib, seed, Finset.sum_comm]
  apply congrArg (h ⟨n + 1, hk⟩ + ·)
  refine Finset.sum_congr rfl fun r _ => ?_
  by_cases hr : (S).reverse (n + 1) r <;> simp [hr, Finset.mul_sum, mul_assoc]

/-- Stein's formula evaluates the formal expansion, including under a singular hat law. -/
private lemma wishart_row_expansion {ρ : ℝ} (hρ : 0 < ρ) {T : ℕ} (t : Fin T) :
    ∀ᵐ h ∂(S).feedbackHats (wishartRatio ρ) T,
      (S).feedbackRow (wishartRatio ρ) T ((S).outputClass t) h t =
        ∑ s : Fin T, wishartHatCoeff ρ t s * h s := by
  let R := wishartRatio ρ
  have pos (c : Bool) : 0 < R c := by cases c <;> simp [R, wishartRatio, hρ]
  suffices H : ∀ n (hn : n < T), ∀ᵐ h ∂(S).feedbackHats R T,
      (S).feedbackRow R T ((S).outputClass n) h ⟨n, hn⟩ =
        ∑ s : Fin T, wishartHatCoeff ρ n s * h s from H t.val t.isLt
  intro t
  induction t using Nat.strong_induction_on with
  | h t ih =>
    intro ht
    cases t with
    | zero =>
      apply ae_of_all
      intro h
      have eq0 := feedback_dot_fit S R (wishart_regular T) pos (⟨0, ht⟩ : Fin T) h
      have he (s : Fin T) : s.val = 0 ↔ s = ⟨0, ht⟩ := Fin.ext_iff.symm
      simpa [Spec.feedbackDot, wishartHatCoeff, he, ite_mul, sub_eq_zero] using eq0
    | succ n =>
      let k : Fin T := ⟨n + 1, ht⟩
      let e : Fin (n + 1) → Fin T := Fin.castLE ht.le
      let L : (Fin (n + 1) → ℝ) →L[ℝ] ℝ :=
        ∑ j : Fin (n + 1), wishartHatCoeff ρ n j • ContinuousLinearMap.proj j
      have applyL (u : Fin (n + 1) → ℝ) : L u = ∑ j, wishartHatCoeff ρ n j * u j := by
        simp [L, ContinuousLinearMap.sum_apply, smul_eq_mul]
      have basis (j : Fin (n + 1)) : L (Pi.single j 1) = wishartHatCoeff ρ n j := by
        simp [applyL, Pi.single_apply, mul_ite]
      have pl : Limits.PseudoLipschitz (fun u => L u) ‖L‖ 0 := by
        intro u v
        simpa [Real.norm_eq_abs] using L.le_opNorm (u - v)
      have input (r : Fin T) (hr : 0 < r.val) (hlt : r.val - 1 < n + 1) :
          ∀ᵐ h ∂(S).feedbackHats R T, (S).feedbackInput R r h =
            ∑ s : Fin T, wishartHatCoeff ρ (r.val - 1) s * h s := by
        filter_upwards [ih _ hlt (show r.val - 1 < T by omega)] with h hh
        exact (wishart_previous ρ r hr h).trans hh
      have hu : ∀ᵐ h ∂(S).feedbackHats R T, (S).feedbackInput R k h = L (fun j => h (e j)) := by
        have hk : k.val - 1 < n + 1 := Nat.sub_lt (Nat.succ_pos n) Nat.zero_lt_one
        filter_upwards [input k (Nat.succ_pos n) hk] with h hh
        rw [hh, applyL]
        exact wishart_prefix ρ ht.le (fun s => h s)
      have hd := feedback_dot_of_unwinding S R (wishart_regular T) pos k
        (fun u => L u) L.differentiable pl hu
      have partialHat (j : Fin (n + 1)) : (S).hatPartial R k (fun u => L u) j =
          wishartHatCoeff ρ n j := by simp [Spec.hatPartial, L.fderiv, basis]
      have history (j : Fin (n + 1)) : ∀ᵐ h ∂(S).feedbackHats R T, (S).reverse k j →
          (S).feedbackInput R (e j) h = ∑ s : Fin T, wishartHatCoeff ρ (j.val - 1) s * h s := by
        by_cases hr : (S).reverse k j
        · have hj : (e j).val - 1 < n + 1 := (Nat.sub_le _ _).trans_lt j.isLt
          exact (input (e j) ((wishart_reverse _ _).mp hr).2.1 hj).mono fun _ hh _ => hh
        · exact ae_of_all _ fun _ h => (hr h).elim
      filter_upwards [hd, ae_all_iff.2 history] with h hdot hist
      rw [wishart_expand_succ ρ ht (fun s => h s), add_comm (h k)]
      apply sub_eq_iff_eq_add.mp
      refine hdot.trans (Finset.sum_congr rfl fun j _ => ?_)
      by_cases hr : (S).reverse k j
      · simpa only [if_pos hr, partialHat, hist j hr]
      · simp only [if_neg hr]

theorem wishart_limit_coefficients {ρ : ℝ} (hρ : 0 < ρ) :
    ∃ a b, WishartRecurrence ρ a b ∧ ∀ k, wishartLimit ρ k = a k 0 := by
  refine ⟨_, _, wishartHatCoeff_recurrence ρ, fun k => ?_⟩
  let T := 2 * k + 1
  let R := wishartRatio ρ
  let z : Fin T := 0
  let t : Fin T := Fin.last (2 * k)
  let ν := (S).feedbackHats R T
  have pos (c : Bool) : 0 < R c := by cases c <;> simp [R, wishartRatio, hρ]
  have freeze : (S).freeze ((S).alpha R) = S := by
    have he : (fun n (_ : Fin n → ℝ) (u : Fin n → ℝ) =>
        (S).φ n (fun j => (S).alpha R j) u) = (S).φ := by
      funext n
      cases n <;> rfl
    rw [Spec.freeze, he]
  have hout : (S).outputClass t = true := by
    simp [t, Spec.outputClass, wishartProgram, show (2 * k) % 2 ≠ 1 by omega]
  have probe (h : EuclideanSpace ℝ (Fin T)) : (S).feedbackRow R T true h z = h z := by
    have eq0 := feedback_dot_fit S R (wishart_regular T) pos z h
    simpa [Spec.feedbackDot, z, T, Spec.outputClass, wishartProgram, sub_eq_zero] using eq0
  have cov (s : Fin T) : (∫ h, h z * h s ∂ν) = if s = z then 1 else 0 := by
    rw [TransposeBounds.integral_coord_mul
      (((S).freeze ((S).alpha R)).stage_posSemidef R ((wishart_regular T).freeze_pl _) pos le_rfl),
      feedback_hat_cov S R (wishart_regular T) pos]
    by_cases hs : s = z
    · subst s
      simp [z, Spec.sameClass, Spec.hatScale, Spec.inputClass, Spec.feedbackInput, wishartProgram,
        R, wishartRatio, hρ.ne']
    · have hs0 : s.val ≠ 0 := fun h => hs (Fin.ext h)
      simp [Spec.sameClass, z, wishartProgram, hs0, hs]
  have limitEq : wishartLimit ρ k = ∫ h, (S).feedbackRow R T true h z *
      (S).feedbackRow R T true h t ∂ν := by
    dsimp only [ν, Spec.feedbackHats, Spec.feedbackRow]
    rw [freeze] <;> rfl
  rw [limitEq]
  calc
    _ = ∫ h, ∑ s : Fin T, wishartHatCoeff ρ t s * (h z * h s) ∂ν := by
      apply integral_congr_ae
      filter_upwards [wishart_row_expansion hρ t] with h hh
      rw [hout] at hh
      rw [probe, hh, Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
    _ = ∑ s : Fin T, wishartHatCoeff ρ t s * ∫ h, h z * h s ∂ν := by
      rw [integral_finsetSum (f := fun (s : Fin T) (h : EuclideanSpace ℝ (Fin T)) =>
        wishartHatCoeff ρ t s * (h z * h s)) Finset.univ fun s _ =>
        ((TransposeBounds.memLp_coord z).integrable_mul (TransposeBounds.memLp_coord s)).const_mul
          (wishartHatCoeff ρ t s)]
      simp_rw [integral_const_mul]
    _ = _ := by simp [cov, mul_ite, z, t]

end WishartHats

section Narayana

open Polynomial

/-- Finite coefficient inversion for the equation Y = z F(Y). -/
private lemma implicit_series_coeff (F : Polynomial ℝ) (E : Polynomial ℝ →+* PowerSeries ℝ)
    (hC : ∀ c, E (C c) = PowerSeries.C c) (hX : E X = PowerSeries.X * E F)
    (n : ℕ) (p : Polynomial ℝ) :
    ((n : ℝ) + 1) * PowerSeries.coeff (n + 1) (E p) =
      (p.derivative * F ^ (n + 1)).coeff n := by
  have splitE (q : Polynomial ℝ) :
      E q = PowerSeries.X * E (q.divX * F) + PowerSeries.C (q.coeff 0) := by
    calc
      E q = E (q.divX * X + C (q.coeff 0)) := congrArg E (divX_mul_X_add q).symm
      _ = _ := by
        rw [map_add, map_mul, hX, hC, map_mul]
        ring
  have shift (q : Polynomial ℝ) (m : ℕ) :
      PowerSeries.coeff (m + 1) (E q) = PowerSeries.coeff m (E (q.divX * F)) := by
    rw [splitE q]
    simp [PowerSeries.coeff_succ_X_mul, PowerSeries.coeff_C]
  induction n generalizing p with
  | zero =>
    rw [shift, splitE (p.divX * F)]
    simp [PowerSeries.coeff_C, coeff_mul, coeff_derivative, coeff_divX]
  | succ n ih =>
    let q := p.divX
    have hp : p.derivative = q.derivative * X + q := by
      simpa only [map_add, derivative_mul, derivative_X, mul_one, derivative_C, add_zero, q] using
        (congrArg derivative (divX_mul_X_add p)).symm
    have h₁ : (q * F).derivative * F ^ (n + 1) =
        q.derivative * F ^ (n + 2) + q * F.derivative * F ^ (n + 1) := by
      rw [derivative_mul, pow_succ F (n + 1)]
      ring
    have h₂ : (q * F ^ (n + 2)).derivative =
        q.derivative * F ^ (n + 2) + C ((n : ℝ) + 2) * (q * F.derivative * F ^ (n + 1)) := by
      rw [derivative_mul, derivative_pow_succ F (n + 1)]
      rw [show ((n + 1 : ℕ) : ℝ) + 1 = (n : ℝ) + 2 by norm_num [Nat.cast_add] <;> ring]
      ring
    have h₃ : p.derivative * F ^ (n + 2) =
        q * F ^ (n + 2) + (q.derivative * F ^ (n + 2)) * X := by
      rw [hp]
      ring
    have hi := ih (q * F)
    rw [h₁, coeff_add] at hi
    have hd := coeff_derivative (q * F ^ (n + 2)) n
    rw [h₂, coeff_add, coeff_C_mul] at hd
    rw [shift, h₃, coeff_add, coeff_mul_X]
    change ((n.succ : ℝ) + 1) * PowerSeries.coeff (n + 1) (E (q * F)) = _
    rw [Nat.cast_succ]
    apply mul_right_cancel₀ (show (n : ℝ) + 1 ≠ 0 by positivity)
    linear_combination ((n : ℝ) + 2) * hi + hd

/-- The two binomial factors select complementary subset sizes in degree k. -/
private lemma narayana_kernel_coeff (ρ : ℝ) (k : ℕ) :
    (((1 + C ρ * X) * (1 + X) : Polynomial ℝ) ^ (k + 1)).coeff k =
      ((k : ℝ) + 1) * narayanaMoment ρ (k + 1) := by
  have scaled (n j : ℕ) : ((1 + C ρ * X) ^ n).coeff j =
      (n.choose j : ℝ) * ρ ^ j := by
    induction n generalizing j with
    | zero => cases j <;> simp [coeff_one]
    | succ n ih =>
      rw [pow_succ, mul_add, mul_one, ← mul_assoc, coeff_add]
      cases j with
      | zero => simp [ih]
      | succ j =>
        rw [coeff_mul_X, coeff_mul_C, ih, ih, Nat.choose_succ_succ, Nat.cast_add, pow_succ]
        ring
  simp only [mul_pow, coeff_mul, Finset.Nat.sum_antidiagonal_eq_sum_range_succ, scaled,
    coeff_one_add_X_pow, narayanaMoment, Nat.succ_ne_zero, if_false, Nat.cast_succ, Finset.mul_sum]
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [show k - j.val = (k + 1) - (j.val + 1) by omega,
    Nat.choose_symm (show j.val + 1 ≤ k + 1 by omega)]
  field_simp [show (k : ℝ) + 1 ≠ 0 by positivity] <;> ring

/-- The zero-constant solution is constructed one degree at a time. -/
private def narayanaTail (ρ : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => ∑ j : Fin (n + 1),
      ((if j.val = 0 then 1 else 0) + narayanaTail ρ j.val) *
        ((if n - j.val = 0 then 1 else 0) + ρ * narayanaTail ρ (n - j.val))
termination_by n => n
decreasing_by all_goals omega

/-- The Narayana coefficient formula satisfies the convolution in [MP:145], including M₁ = 1. -/
theorem narayana_convolution (ρ : ℝ) (k : ℕ) :
    narayanaMoment ρ (k + 1) = ∑ j : Fin (k + 1), narayanaMoment ρ j.val *
      (if k = j.val then 1 else ρ * narayanaMoment ρ (k - j.val)) := by
  let Y : PowerSeries ℝ := PowerSeries.mk (narayanaTail ρ)
  let F : Polynomial ℝ := (1 + C ρ * X) * (1 + X)
  let E := eval₂RingHom PowerSeries.C Y
  have hC (c : ℝ) : E (C c) = PowerSeries.C c := eval₂_C ..
  have hY : E X = Y := eval₂_X ..
  have root : E X = PowerSeries.X * E F := by
    rw [hY]
    simp only [F, map_mul, map_add, map_one, hC, hY]
    rw [mul_comm (1 + PowerSeries.C ρ * Y) (1 + Y)]
    apply PowerSeries.ext
    intro m
    cases m with
    | zero => simp [Y, narayanaTail]
    | succ n =>
      rw [PowerSeries.coeff_succ_X_mul, PowerSeries.coeff_mul,
        Finset.Nat.sum_antidiagonal_eq_sum_range_succ, ← Fin.sum_univ_eq_sum_range]
      simp only [Y, PowerSeries.coeff_mk, map_add, PowerSeries.coeff_one, PowerSeries.coeff_C_mul]
      rw [narayanaTail]
  have positive (n : ℕ) : narayanaTail ρ (n + 1) = narayanaMoment ρ (n + 1) := by
    have H := implicit_series_coeff F E hC root n X
    rw [hY, derivative_X, one_mul, narayana_kernel_coeff ρ n] at H
    exact mul_left_cancel₀ (by positivity : (n : ℝ) + 1 ≠ 0) (by simpa [Y] using H)
  have left (n : ℕ) :
      (if n = 0 then 1 else 0) + narayanaTail ρ n = narayanaMoment ρ n := by
    cases n with
    | zero => simp [narayanaMoment, narayanaTail]
    | succ n => simpa using positive n
  rw [← positive k, narayanaTail]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [left]
  by_cases hj : k = j.val
  · simp [if_pos hj, show k - j.val = 0 by omega, narayanaTail]
  · have hn : k - j.val ≠ 0 := by omega
    have hM : narayanaTail ρ (k - j.val) = narayanaMoment ρ (k - j.val) := by
      simpa [hn] using left (k - j.val)
    simp [hj, hn, hM]

end Narayana

/-- Both triangular arrays are determined on the indices in the hat expansions [MP:101–105,141]. -/
theorem wishart_coefficients_narayana {ρ : ℝ} {a b} (h : WishartRecurrence ρ a b)
    (i j : ℕ) (hj : j ≤ i) :
    a i j = narayanaMoment ρ (i - j) ∧
      (0 < j → b i j = if j = i then 1 else ρ * narayanaMoment ρ (i - j)) := by
  have tail (l n : ℕ) (f : ℕ → ℝ) :
      (∑ t : Fin (l + n), if l ≤ t.val then f t.val else 0) =
        ∑ t : Fin n, f (l + t.val) := by
    have off (t : Fin l) : ¬ l ≤ t.val := not_le.mpr t.isLt
    rw [Fin.sum_univ_add]
    simp [Fin.castAdd, Fin.natAdd, off]
  suffices H : ∀ d x l : ℕ, l ≤ x → x - l = d →
      a x l = narayanaMoment ρ d ∧
        (0 < l → b x l = if l = x then 1 else ρ * narayanaMoment ρ d) by
    exact H _ i j hj rfl
  intro d
  induction d using Nat.strong_induction_on with
  | h d ih =>
    intro x l hl hd
    cases d with
    | zero =>
      have hlx : l = x := by omega
      subst l
      simpa [narayanaMoment] using h.1 x
    | succ k =>
      have hx : x = l + (k + 1) := by omega
      have earlier (u v : ℕ) (hv : v ≤ u) (hu : u - v < k + 1) :=
        ih (u - v) hu u v hv rfl
      have shift (f : ℕ → ℝ) :
          (∑ t : Fin x, if l ≤ t.val then f t.val else 0) =
            ∑ t : Fin (k + 1), f (l + t.val) := by simpa only [hx] using tail l (k + 1) f
      constructor
      · rw [h.2.1 x l (by omega), shift (fun r => a r l * b x (r + 1)), narayana_convolution ρ k]
        refine Finset.sum_congr rfl fun t _ => ?_
        have ht := t.isLt
        rw [(earlier (l + t.val) l (by omega) (by omega)).1,
          (earlier x (l + t.val + 1) (by omega) (by omega)).2 (by omega)]
        simp only [show l + t.val - l = t.val by omega,
          show x - (l + t.val + 1) = k - t.val by omega,
          show (l + t.val + 1 = x) ↔ (k = t.val) by omega]
      · intro hpos
        rw [if_neg (show l ≠ x by omega), h.2.2 x l hpos (by omega), shift (fun r => b r l * a (x - 1) r),
          narayana_convolution ρ k]
        congr 1
        let f (t : Fin (k + 1)) := narayanaMoment ρ t.val *
          (if k = t.val then 1 else ρ * narayanaMoment ρ (k - t.val))
        change _ = ∑ t, f t
        rw [← Equiv.sum_comp (Fin.revPerm (n := k + 1)) f]
        refine Finset.sum_congr rfl fun t _ => ?_
        have ht := t.isLt
        rw [(earlier (l + t.val) l (by omega) (by omega)).2 hpos,
          (earlier (x - 1) (l + t.val) (by omega) (by omega)).1]
        have hrev : (Fin.revPerm t).val = k - t.val := by
          simp only [Fin.revPerm_apply, Fin.rev] <;> omega
        simp only [f, hrev,
          show l + t.val - l = t.val by omega,
          show x - 1 - (l + t.val) = k - t.val by omega,
          show k - (k - t.val) = t.val by omega,
          show (k = k - t.val) ↔ (l = l + t.val) by omega]
        exact mul_comm _ _

/-- The row-normalized Gaussian Gram traces converge almost surely [MP:25–39, eq:MPMomentConverge corrected]. -/
theorem marchenkoPastur_trace_moments (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (narayanaMoment ρ k) := by
  obtain ⟨a, b, hab, he⟩ := wishart_limit_coefficients h.2.1
  simpa only [he k, (wishart_coefficients_narayana hab k 0 (Nat.zero_le k)).1, Nat.sub_zero] using
    wishart_trace_to_program X h k

/-- Normalization of the atom and density includes the integrable edge at ρ = 1 [MP:18–21]. -/
theorem marchenkoPastur_compact {ρ : ℝ} (h : 0 < ρ) : CompactLaw (marchenkoPastur ρ) := by
  sorry

/-- Multiplying the MP density by x gives a translated, scaled semicircle probability [MP:149]. -/
theorem marchenkoPastur_tilt {ρ : ℝ} (h : 0 < ρ) (k : ℕ) :
    moment (marchenkoPastur ρ) (k + 1) =
      ∫ x, (1 + ρ + Real.sqrt ρ * x) ^ k ∂semicircleLaw := by
  sorry

/-- The atom and the continuous part together realize every Narayana moment [MP:18–21, MP:149–153]. -/
theorem marchenkoPastur_density_moments {ρ : ℝ} (h : 0 < ρ) :
    CompactLaw (marchenkoPastur ρ) ∧ ∀ k, moment (marchenkoPastur ρ) k = narayanaMoment ρ k := by
  sorry

/-- Almost-sure weak convergence of the Gaussian Gram ESD [MP:11–21, eqn:MPdefn]. -/
theorem marchenkoPastur_esd (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) :
    WeakAS P (fun n ω => esd (wishart_hermitian (X.raw n ω))) (marchenkoPastur ρ) := by
  obtain ⟨hp, hm⟩ := marchenkoPastur_density_moments h.2.1
  apply weakAS_of_trace_moments h.1 (fun n ω => wishart (X.raw n ω))
    (fun n ω => wishart_hermitian (X.raw n ω)) hp
  intro k
  rw [hm k]
  exact marchenkoPastur_trace_moments X h k

/- [MP:27] “\frac{1}{n}\tr\left(AA^{\trsp}\right)^{k}\to\EV_{\lambda\sim\mump}\lambda^{k}”.
   Here m = 2n and the entries of A are iid N(0,1/n), exactly [MP:14]; M₁ = 1. -/
theorem wishart_column_normalization (X : RectDraw P (fun n => 2 * (n + 1))) :
    let T := fun n ω => (wishart (X.raw n ω)).trace / (n + 1 : ℕ)
    ASLimit P T 2 ∧ ¬ ASLimit P T (moment (marchenkoPastur 2) 1) := by
  sorry

end TensorEngine.TPCor.RMT
