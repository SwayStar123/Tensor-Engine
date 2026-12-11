/- P51 §2.2 Lemma 3: the Gram form of a projected Gaussian table `P E` concentrates on all `c` at once
   (χ² tails per point, union over a ¼-net of 9^r points, `quad_le_of_net`), plus the transposed Gram bound and
   openness of the bad set in (P, E). -/
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.InnerProductSpace.PiL2
import TensorEngine.Proofs.Programs.Stability.Net
import TensorEngine.Proofs.TransposeBounds.Chi
import TensorEngine.Proofs.TransposeBounds.ProjLaw

open Finset MeasureTheory ProbabilityTheory

namespace TensorEngine.TransposeBounds

section Net

variable {r : ℕ} (Mq : Fin r → Fin r → ℝ)

/-- The bilinear form of `Mq`. -/
private def bil (x y : Fin r → ℝ) : ℝ := ∑ i, ∑ j, x i * Mq i j * y j

private lemma bil_comm (hM : ∀ i j, Mq i j = Mq j i) (x y : Fin r → ℝ) : bil Mq x y = bil Mq y x := by
  unfold bil
  rw [sum_comm]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [hM]
  ring

private lemma bil_smul_left (k : ℝ) (x y : Fin r → ℝ) : bil Mq (k • x) y = k * bil Mq x y := by
  simp only [bil, Pi.smul_apply, smul_eq_mul, mul_sum]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  ring

private lemma bil_smul_right (hM : ∀ i j, Mq i j = Mq j i) (k : ℝ) (x y : Fin r → ℝ) :
    bil Mq x (k • y) = k * bil Mq x y := by
  rw [bil_comm Mq hM, bil_smul_left, bil_comm Mq hM]

private lemma bil_add_left (x y z : Fin r → ℝ) : bil Mq (x + y) z = bil Mq x z + bil Mq y z := by
  simp only [bil, Pi.add_apply, add_mul, sum_add_distrib]

private lemma bil_sub_left (x y z : Fin r → ℝ) : bil Mq (x - y) z = bil Mq x z - bil Mq y z := by
  simp only [bil, Pi.sub_apply, sub_mul, sum_sub_distrib]

private lemma bil_add_right (hM : ∀ i j, Mq i j = Mq j i) (x y z : Fin r → ℝ) :
    bil Mq x (y + z) = bil Mq x y + bil Mq x z := by
  rw [bil_comm Mq hM, bil_add_left, bil_comm Mq hM, bil_comm Mq hM z]

private lemma bil_sub_right (hM : ∀ i j, Mq i j = Mq j i) (x y z : Fin r → ℝ) :
    bil Mq x (y - z) = bil Mq x y - bil Mq x z := by
  rw [bil_comm Mq hM, bil_sub_left, bil_comm Mq hM, bil_comm Mq hM z]

private lemma sq_add_sub (x y : Fin r → ℝ) :
    ∑ l, (x + y) l ^ 2 + ∑ l, (x - y) l ^ 2 = 2 * (∑ l, x l ^ 2 + ∑ l, y l ^ 2) := by
  simp only [Pi.add_apply, Pi.sub_apply, mul_add, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun l _ => by ring

variable {Mq}

/-- Deterministic ¼-net reduction for a symmetric quadratic form (P51 §2.2). -/
theorem quad_le_of_net (hM : ∀ i j, Mq i j = Mq j i) {τ : ℝ}
    (N : Finset (Fin r → ℝ)) (hN1 : ∀ a ∈ N, ∑ l, a l ^ 2 ≤ 1)
    (hcov : ∀ c : Fin r → ℝ, ∑ l, c l ^ 2 ≤ 1 → ∃ a ∈ N, ∑ l, (c l - a l) ^ 2 ≤ (1/4) ^ 2)
    (hN : ∀ a ∈ N, |∑ i, ∑ j, a i * Mq i j * a j| ≤ τ) :
    ∀ c : Fin r → ℝ, |∑ i, ∑ j, c i * Mq i j * c j| ≤ 2 * τ * ∑ l, c l ^ 2 := by
  set σ : ℝ := sSup {s | ∃ c : Fin r → ℝ, ∑ l, c l ^ 2 ≤ 1 ∧ s = |bil Mq c c|} with hσ
  have hbdd : BddAbove {s | ∃ c : Fin r → ℝ, ∑ l, c l ^ 2 ≤ 1 ∧ s = |bil Mq c c|} := by
    refine ⟨∑ i, ∑ j, |Mq i j|, ?_⟩
    rintro s ⟨c, hc, rfl⟩
    have hci : ∀ i, |c i| ≤ 1 := fun i => by
      have : c i ^ 2 ≤ 1 := (single_le_sum (f := fun l => c l ^ 2) (fun l _ => sq_nonneg _) (mem_univ i)).trans hc
      exact abs_le_one_iff_mul_self_le_one.2 (by nlinarith)
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => (abs_sum_le_sum_abs _ _).trans
      (sum_le_sum fun j _ => ?_))
    rw [abs_mul, abs_mul]
    have hp : |c i| * |c j| ≤ 1 := by
      simpa using mul_le_mul (hci i) (hci j) (abs_nonneg _) zero_le_one
    nlinarith [abs_nonneg (Mq i j)]
  have hle : ∀ c : Fin r → ℝ, ∑ l, c l ^ 2 ≤ 1 → |bil Mq c c| ≤ σ := fun c hc =>
    le_csSup hbdd ⟨c, hc, rfl⟩
  have hσ0 : 0 ≤ σ := (abs_nonneg _).trans (hle 0 (by simp))
  -- homogeneity
  have hhom : ∀ v : Fin r → ℝ, |bil Mq v v| ≤ σ * ∑ l, v l ^ 2 := by
    intro v
    by_cases hv : ∑ l, v l ^ 2 = 0
    · have : v = 0 := funext fun l => by
        have := (sum_eq_zero_iff_of_nonneg (fun l _ => sq_nonneg (v l))).1 hv l (mem_univ l)
        simpa using this
      subst this
      simp [bil]
    · have hpos : 0 < ∑ l, v l ^ 2 := lt_of_le_of_ne (sum_nonneg fun l _ => sq_nonneg _) (Ne.symm hv)
      set s := ∑ l, v l ^ 2
      have hk : (√s)⁻¹ ^ 2 * s = 1 := by
        rw [inv_pow, Real.sq_sqrt hpos.le]
        field_simp
      have h1 : ∑ l, ((√s)⁻¹ • v) l ^ 2 ≤ 1 := by
        simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_sum]
        exact hk.le
      have h2 := hle _ h1
      rw [bil_smul_left, bil_smul_right Mq hM, ← mul_assoc, abs_mul, abs_of_nonneg (by positivity)] at h2
      have h3 : |bil Mq v v| = ((√s)⁻¹ * (√s)⁻¹ * |bil Mq v v|) * s := by
        have : (√s)⁻¹ * (√s)⁻¹ * s = 1 := by
          rw [← sq]
          exact hk
        linear_combination (-|bil Mq v v|) * this
      rw [h3]
      exact mul_le_mul_of_nonneg_right h2 hpos.le
  have hdiff : ∀ x y : Fin r → ℝ, |bil Mq x y| ≤ σ / 4 * (∑ l, (x + y) l ^ 2 + ∑ l, (x - y) l ^ 2) := by
    intro x y
    have h4 : bil Mq (x + y) (x + y) - bil Mq (x - y) (x - y) = 4 * bil Mq x y := by
      simp only [bil_add_left, bil_sub_left, bil_add_right Mq hM, bil_sub_right Mq hM]
      rw [bil_comm Mq hM y x]
      ring
    have := abs_sub (bil Mq (x + y) (x + y)) (bil Mq (x - y) (x - y))
    have h5 := hhom (x + y)
    have h6 := hhom (x - y)
    rw [h4, abs_mul] at this
    norm_num at this
    nlinarith
  have hstep : ∀ c : Fin r → ℝ, ∑ l, c l ^ 2 ≤ 1 → |bil Mq c c| ≤ τ + σ / 2 := by
    intro c hc
    obtain ⟨a, haN, hca⟩ := hcov c hc
    have ha := hN1 a haN
    have hx : ∑ l, (c - a) l ^ 2 ≤ (1/4) ^ 2 := by simpa using hca
    have hy : ∑ l, (c + a) l ^ 2 ≤ 4 := by
      have := sq_add_sub c a
      have : 0 ≤ ∑ l, (c - a) l ^ 2 := sum_nonneg fun l _ => sq_nonneg _
      linarith
    have hxy : bil Mq c c - bil Mq a a = bil Mq (c - a) (c + a) := by
      rw [bil_sub_left, bil_add_right Mq hM, bil_add_right Mq hM, bil_comm Mq hM a c]
      ring
    have ht : (0 : ℝ) < √8 := by positivity
    have ht2 : √8 * √8 = 8 := Real.mul_self_sqrt (by norm_num)
    have hb : bil Mq (c - a) (c + a) = bil Mq (√8 • (c - a)) ((√8)⁻¹ • (c + a)) := by
      rw [bil_smul_left, bil_smul_right Mq hM]
      field_simp
    have hS : ∀ (k : ℝ) (w : Fin r → ℝ), ∑ l, (k • w) l ^ 2 = k ^ 2 * ∑ l, w l ^ 2 := by
      intro k w
      simp [mul_pow, mul_sum]
    have h1 := hdiff (√8 • (c - a)) ((√8)⁻¹ • (c + a))
    have h2 := sq_add_sub (√8 • (c - a)) ((√8)⁻¹ • (c + a))
    rw [hS, hS] at h2
    have h8 : √8 ^ 2 = 8 := by
      rw [sq]
      exact ht2
    have h8' : ((√8)⁻¹) ^ 2 = 1 / 8 := by
      rw [inv_pow, h8]
      simp
    rw [h8, h8'] at h2
    have h3 : |bil Mq c c - bil Mq a a| ≤ σ / 2 := by
      rw [hxy, hb]
      nlinarith
    have h4 : |bil Mq a a| ≤ τ := hN a haN
    have : |bil Mq c c| ≤ |bil Mq a a| + |bil Mq c c - bil Mq a a| := by
      simpa using abs_add_le (bil Mq a a) (bil Mq c c - bil Mq a a)
    linarith
  have hσle : σ ≤ τ + σ / 2 :=
    csSup_le ⟨0, 0, by simp, by simp [bil]⟩ (by
      rintro s ⟨c, hc, rfl⟩
      exact hstep c hc)
  intro c
  have := hhom c
  have h0 : 0 ≤ ∑ l, c l ^ 2 := sum_nonneg fun l _ => sq_nonneg _
  have : |bil Mq c c| ≤ 2 * τ * ∑ l, c l ^ 2 :=
    this.trans (mul_le_mul_of_nonneg_right (by linarith) h0)
  exact this

end Net

section Gram

variable {d r : ℕ}

private lemma form_eq (B : Fin d → Fin r → ℝ) (D : ℝ) (c : Fin r → ℝ) :
    ∑ l, ∑ l', c l * (∑ i, B i l * B i l' - if l = l' then D else 0) * c l' =
      ∑ i, (∑ l, B i l * c l) ^ 2 - D * ∑ l, c l ^ 2 := by
  have h1 : ∀ l l', c l * (∑ i, B i l * B i l' - if l = l' then D else 0) * c l' =
      ∑ i, (B i l * c l) * (B i l' * c l') - if l = l' then D * (c l * c l') else 0 := by
    intro l l'
    have e1 : c l * (∑ i, B i l * B i l') * c l' = ∑ i, (B i l * c l) * (B i l' * c l') := by
      rw [mul_sum, sum_mul]
      exact sum_congr rfl fun i _ => by ring
    have e2 : c l * (if l = l' then D else 0) * c l' = if l = l' then D * (c l * c l') else 0 := by
      split_ifs <;> ring
    rw [mul_sub, sub_mul, e1, e2]
  simp only [h1, sum_sub_distrib]
  have e3 : ∑ l, ∑ l', ∑ i, (B i l * c l) * (B i l' * c l') = ∑ i, (∑ l, B i l * c l) ^ 2 := by
    simp only [sq, sum_mul_sum]
    exact (sum_congr rfl fun l _ => sum_comm).trans sum_comm
  have e4 : ∑ l, ∑ l' : Fin r, (if l = l' then D * (c l * c l') else 0) = D * ∑ l, c l ^ 2 := by
    rw [mul_sum]
    refine sum_congr rfl fun l _ => ?_
    simp [sq]
  rw [e3, e4]

/-- Squared norm of the projected column `P (E c)`. -/
private def colSq (P : Fin d → Fin d → ℝ) (E : Fin d → Fin r → ℝ) (c : Fin r → ℝ) : ℝ :=
  ∑ i, (∑ j, P i j * ∑ l, E j l * c l) ^ 2

private lemma colSq_smul (P : Fin d → Fin d → ℝ) (E : Fin d → Fin r → ℝ) (k : ℝ) (c : Fin r → ℝ) :
    colSq P E (k • c) = k ^ 2 * colSq P E c := by
  unfold colSq
  rw [mul_sum]
  refine sum_congr rfl fun i _ => ?_
  have : ∑ j, P i j * ∑ l, E j l * (k • c) l = k * ∑ j, P i j * ∑ l, E j l * c l := by
    simp only [Pi.smul_apply, smul_eq_mul, mul_sum]
    refine sum_congr rfl fun j _ => sum_congr rfl fun l _ => ?_
    ring
  rw [this, mul_pow]

/-- A band `[lo, hi]` on unit columns' squared norms scales to `[lo ‖a‖², hi ‖a‖²]` for every `a`. -/
private lemma point_tail {P : Fin d → Fin d → ℝ} {lo hi δ : ℝ}
    (hpt : ∀ c : Fin r → ℝ, ∑ l, c l ^ 2 = 1 →
      Limits.weightLaw d r {E | colSq P E c < lo ∨ hi < colSq P E c} ≤ ENNReal.ofReal δ)
    (a : Fin r → ℝ) :
    Limits.weightLaw d r {E | colSq P E a < lo * ∑ l, a l ^ 2 ∨ hi * ∑ l, a l ^ 2 < colSq P E a}
      ≤ ENNReal.ofReal δ := by
  set s := ∑ l, a l ^ 2 with hs
  by_cases h0 : s = 0
  · have : a = 0 := funext fun l => by
      have := (sum_eq_zero_iff_of_nonneg (fun l _ => sq_nonneg (a l))).1 h0 l (mem_univ l)
      simpa using this
    have hE : {E : Fin d → Fin r → ℝ | colSq P E a < lo * s ∨ hi * s < colSq P E a} = ∅ := by
      ext E
      simp [h0, this, colSq]
    rw [hE]
    simp
  · have hpos : 0 < s := lt_of_le_of_ne (sum_nonneg fun l _ => sq_nonneg _) (Ne.symm h0)
    have hsq : (√s) ^ 2 = s := Real.sq_sqrt hpos.le
    have hc : ∑ l, ((√s)⁻¹ • a) l ^ 2 = 1 := by
      simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_sum, inv_pow, hsq]
      exact inv_mul_cancel₀ h0
    refine le_trans (measure_mono fun E hE => ?_) (hpt _ hc)
    have ha : a = √s • ((√s)⁻¹ • a) := by
      rw [smul_smul, mul_inv_cancel₀ (by positivity), one_smul]
    simp only [Set.mem_ofPred_eq] at hE ⊢
    rw [ha, colSq_smul, hsq, mul_comm lo s, mul_comm hi s] at hE
    rcases hE with h | h
    · exact Or.inl (lt_of_mul_lt_mul_left h hpos.le)
    · exact Or.inr (lt_of_mul_lt_mul_left h hpos.le)

/-- The Gram form of the projected table minus `D · I`. -/
private def gramForm (P : Fin d → Fin d → ℝ) (E : Fin d → Fin r → ℝ) (D : ℝ) (l l' : Fin r) : ℝ :=
  ∑ i, (∑ j, P i j * E j l) * (∑ j, P i j * E j l') - if l = l' then D else 0

private lemma gramForm_symm (P : Fin d → Fin d → ℝ) (E : Fin d → Fin r → ℝ) (D : ℝ) (l l' : Fin r) :
    gramForm P E D l l' = gramForm P E D l' l := by
  unfold gramForm
  simp only [mul_comm, eq_comm]

private lemma gramForm_quad (P : Fin d → Fin d → ℝ) (E : Fin d → Fin r → ℝ) (D : ℝ) (c : Fin r → ℝ) :
    ∑ l, ∑ l', c l * gramForm P E D l l' * c l' = colSq P E c - D * ∑ l, c l ^ 2 := by
  have h : ∀ i, ∑ l, (∑ j, P i j * E j l) * c l = ∑ j, P i j * ∑ l, E j l * c l := by
    intro i
    simp only [mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => sum_congr rfl fun l _ => by ring
  simp only [gramForm]
  rw [form_eq (fun i l => ∑ j, P i j * E j l) D c]
  simp only [h]
  rfl

private lemma gram_tail_aux {P : Fin d → Fin d → ℝ} {D τ₀ δ : ℝ} (hτ : 0 ≤ τ₀)
    (hpt : ∀ c : Fin r → ℝ, ∑ l, c l ^ 2 = 1 →
      Limits.weightLaw d r {E | colSq P E c < D - τ₀ ∨ D + τ₀ < colSq P E c} ≤ ENNReal.ofReal δ) :
    Limits.weightLaw d r {E | ∃ c : Fin r → ℝ, 2 * τ₀ * ∑ l, c l ^ 2 <
        |colSq P E c - D * ∑ l, c l ^ 2|} ≤ ENNReal.ofReal (9 ^ r * δ) := by
  classical
  obtain ⟨N, hN1, hcov, hcard⟩ := Programs.Stab.exists_net (n := r) (ε := (1 / 4 : ℝ)) (by norm_num)
  set N' : Finset (Fin r → ℝ) := N.image fun x => x.ofLp with hN'
  have hnorm : ∀ x : EuclideanSpace ℝ (Fin r), ‖x‖ ^ 2 = ∑ l, x.ofLp l ^ 2 := fun x => EuclideanSpace.real_norm_sq_eq x
  have hN'1 : ∀ a ∈ N', ∑ l, a l ^ 2 ≤ 1 := by
    intro a ha
    obtain ⟨x, hx, rfl⟩ := Finset.mem_image.1 ha
    rw [← hnorm]
    have := hN1 x hx
    nlinarith [norm_nonneg x]
  have hN'cov : ∀ c : Fin r → ℝ, ∑ l, c l ^ 2 ≤ 1 → ∃ a ∈ N', ∑ l, (c l - a l) ^ 2 ≤ (1 / 4) ^ 2 := by
    intro c hc
    obtain ⟨y, hy, hxy⟩ := hcov (WithLp.toLp 2 c) (by
      have : ‖WithLp.toLp 2 c‖ ^ 2 ≤ 1 := by
        rw [hnorm]
        simpa using hc
      nlinarith [norm_nonneg (WithLp.toLp 2 c)])
    refine ⟨y.ofLp, Finset.mem_image_of_mem _ hy, ?_⟩
    have h := hnorm (WithLp.toLp 2 c - y)
    simp only [WithLp.ofLp_sub, Pi.sub_apply] at h
    rw [← h]
    nlinarith [norm_nonneg (WithLp.toLp 2 c - y)]
  have hsub : {E : Fin d → Fin r → ℝ | ∃ c : Fin r → ℝ, 2 * τ₀ * ∑ l, c l ^ 2 <
      |colSq P E c - D * ∑ l, c l ^ 2|} ⊆
      ⋃ a ∈ N', {E | colSq P E a < (D - τ₀) * ∑ l, a l ^ 2 ∨ (D + τ₀) * ∑ l, a l ^ 2 < colSq P E a} := by
    rintro E ⟨c, hc⟩
    by_contra hnot
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_or, not_lt] at hnot
    have key := quad_le_of_net (Mq := gramForm P E D) (gramForm_symm P E D) (τ := τ₀) N' hN'1 hN'cov
      (fun a ha => by
        rw [gramForm_quad]
        obtain ⟨h1, h2⟩ := hnot a ha
        exact (abs_le.2 ⟨by linarith, by linarith⟩).trans (mul_le_of_le_one_right hτ (hN'1 a ha))) c
    rw [gramForm_quad] at key
    linarith
  refine (measure_mono hsub).trans ((measure_biUnion_finset_le _ _).trans ?_)
  refine (sum_le_sum fun a _ => point_tail hpt a).trans ?_
  rw [sum_const, nsmul_eq_mul, ENNReal.ofReal_mul (by positivity)]
  gcongr
  have : (N'.card : ℝ) ≤ 9 ^ r := by
    refine (Nat.cast_le.2 card_image_le).trans (hcard.trans (le_of_eq ?_))
    norm_num
  rw [← ENNReal.ofReal_natCast]
  exact ENNReal.ofReal_le_ofReal this

/-- The bad set of `gram_tail` is open in the pair (P, E) for every `β`. -/
theorem isOpen_gram_bad (β : ℝ) :
    IsOpen {p : (Fin d → Fin d → ℝ) × (Fin d → Fin r → ℝ) | ∃ c : Fin r → ℝ, β * ∑ l, c l ^ 2 <
      |∑ i, (∑ j, p.1 i j * ∑ l, p.2 j l * c l) ^ 2 - (∑ i, p.1 i i) * ∑ l, c l ^ 2|} := by
  have : {p : (Fin d → Fin d → ℝ) × (Fin d → Fin r → ℝ) | ∃ c : Fin r → ℝ, β * ∑ l, c l ^ 2 <
      |∑ i, (∑ j, p.1 i j * ∑ l, p.2 j l * c l) ^ 2 - (∑ i, p.1 i i) * ∑ l, c l ^ 2|} =
      ⋃ c : Fin r → ℝ, {p | β * ∑ l, c l ^ 2 <
        |∑ i, (∑ j, p.1 i j * ∑ l, p.2 j l * c l) ^ 2 - (∑ i, p.1 i i) * ∑ l, c l ^ 2|} := by
    ext p
    simp
  rw [this]
  exact isOpen_iUnion fun c => isOpen_lt continuous_const (by fun_prop)

/-- Transposing a Gram bound `‖B c‖² ≤ λ‖c‖²` gives `‖Bᵀ y‖² ≤ λ‖y‖²`. -/
theorem transpose_bound (B : Fin d → Fin r → ℝ) {lam : ℝ} (hlam : 0 ≤ lam)
    (h : ∀ c : Fin r → ℝ, ∑ i, (∑ l, B i l * c l) ^ 2 ≤ lam * ∑ l, c l ^ 2) (y : Fin d → ℝ) :
    ∑ l, (∑ i, B i l * y i) ^ 2 ≤ lam * ∑ i, y i ^ 2 := by
  set c : Fin r → ℝ := fun l => ∑ i, B i l * y i with hc
  set T := ∑ l, c l ^ 2 with hT
  have hT0 : 0 ≤ T := sum_nonneg fun l _ => sq_nonneg _
  have hTy : T = ∑ i, y i * ∑ l, B i l * c l := by
    have e : ∀ l, c l ^ 2 = ∑ i, y i * (B i l * c l) := fun l => by
      rw [sq]
      nth_rewrite 1 [hc]
      simp only [sum_mul]
      exact sum_congr rfl fun i _ => by ring
    simp only [hT, e, mul_sum]
    exact sum_comm
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq univ y fun i => ∑ l, B i l * c l
  rw [← hTy] at hcs
  have hw := h c
  rw [← hT] at hw
  show T ≤ _
  rcases hT0.eq_or_lt with h0 | hpos
  · rw [← h0]
    exact mul_nonneg hlam (sum_nonneg fun i _ => sq_nonneg _)
  · have h1 : T * T ≤ (∑ i, y i ^ 2) * (lam * T) :=
      calc T * T = T ^ 2 := (sq T).symm
        _ ≤ _ := hcs
        _ ≤ _ := mul_le_mul_of_nonneg_left hw (sum_nonneg fun i _ => sq_nonneg _)
    nlinarith

/-- A unit column's squared norm leaves `[D − 2√(Du), D + 2√(Du) + 2u]` with probability at most `2 e^{-u}`. -/
private lemma point_chi {P : Fin d → Fin d → ℝ} {D : ℕ} (hPt : ∀ i j, P i j = P j i)
    (hPP : ∀ i j, ∑ k, P i k * P k j = P i j) (htr : ∑ i, P i i = D) {u : ℝ} (hu : 0 ≤ u)
    (c : Fin r → ℝ) (hc : ∑ l, c l ^ 2 = 1) :
    Limits.weightLaw d r {E | colSq P E c < D - 2 * √(D * u) ∨ D + 2 * √(D * u) + 2 * u < colSq P E c} ≤
      ENNReal.ofReal (2 * Real.exp (-u)) := by
  have hf : Measurable fun E : Fin d → Fin r → ℝ => colSq P E c := by
    unfold colSq
    fun_prop
  have hA : MeasurableSet {y : ℝ | y < D - 2 * √(D * u) ∨ D + 2 * √(D * u) + 2 * u < y} :=
    (measurableSet_lt measurable_id measurable_const).union (measurableSet_lt measurable_const measurable_id)
  have hlaw := proj_sq_law P hPt hPP htr c hc
  change (Limits.weightLaw d r).map (fun E => colSq P E c) = _ at hlaw
  have h1 : Limits.weightLaw d r {E | colSq P E c < D - 2 * √(D * u) ∨ D + 2 * √(D * u) + 2 * u < colSq P E c} =
      (Measure.pi fun _ : Fin D => gaussianReal 0 1)
        ({z | ∑ i, z i ^ 2 < (D : ℝ) - 2 * √(D * u)} ∪ {z | (D : ℝ) + 2 * √(D * u) + 2 * u < ∑ i, z i ^ 2}) := by
    have e : ({z | ∑ i, z i ^ 2 < (D : ℝ) - 2 * √(D * u)} ∪ {z | (D : ℝ) + 2 * √(D * u) + 2 * u < ∑ i, z i ^ 2})
        = (fun z : Fin D → ℝ => ∑ i, z i ^ 2) ⁻¹' {y | y < D - 2 * √(D * u) ∨ D + 2 * √(D * u) + 2 * u < y} := by
      ext z
      simp
    rw [e, ← Measure.map_apply (by fun_prop) hA, ← hlaw, Measure.map_apply hf hA]
    rfl
  rw [h1, show 2 * Real.exp (-u) = Real.exp (-u) + Real.exp (-u) by ring,
    ENNReal.ofReal_add (by positivity) (by positivity)]
  exact (measure_union_le _ _).trans (add_le_add (chi_sq_lower D hu) (chi_sq_upper D hu))

/-- For a rank-`D` orthogonal projection `P` and any `a`, `‖P E a‖²` leaves
`[(D − 2√(Du)) ‖a‖², (D + 2√(Du) + 2u) ‖a‖²]` with probability at most `2 e^{-u}`. -/
theorem chi_band {D : ℕ} (P : Fin d → Fin d → ℝ) (hPt : ∀ i j, P i j = P j i)
    (hPP : ∀ i j, ∑ k, P i k * P k j = P i j) (htr : ∑ i, P i i = D) {u : ℝ} (hu : 0 ≤ u) (a : Fin r → ℝ) :
    Limits.weightLaw d r {E | ∑ i, (∑ j, P i j * ∑ l, E j l * a l) ^ 2 < (D - 2 * √(D * u)) * ∑ l, a l ^ 2 ∨
      (D + 2 * √(D * u) + 2 * u) * ∑ l, a l ^ 2 < ∑ i, (∑ j, P i j * ∑ l, E j l * a l) ^ 2}
      ≤ ENNReal.ofReal (2 * Real.exp (-u)) :=
  point_tail (fun c hc => point_chi hPt hPP htr hu c hc) a

/-- Lemma 3 (P51 §2.2): for a rank-`D` orthogonal projection `P` and a Gaussian table `E`, all `c` at once
satisfy `|‖P E c‖² - D‖c‖²| ≤ (4√(Du) + 4u)‖c‖²` outside probability `2·9^r e^{-u}`. -/
theorem gram_tail {D : ℕ} (P : Fin d → Fin d → ℝ) (hPt : ∀ i j, P i j = P j i)
    (hPP : ∀ i j, ∑ k, P i k * P k j = P i j) (htr : ∑ i, P i i = D) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw d r {E | ∃ c : Fin r → ℝ, (4 * √(D * u) + 4 * u) * ∑ l, c l ^ 2 <
        |∑ i, (∑ j, P i j * ∑ l, E j l * c l) ^ 2 - D * ∑ l, c l ^ 2|}
      ≤ ENNReal.ofReal (2 * 9 ^ r * Real.exp (-u)) := by
  have hpt : ∀ c : Fin r → ℝ, ∑ l, c l ^ 2 = 1 → Limits.weightLaw d r {E | colSq P E c < D - (2 * √(D * u) + 2 * u) ∨
      D + (2 * √(D * u) + 2 * u) < colSq P E c} ≤ ENNReal.ofReal (2 * Real.exp (-u)) := by
    intro c hc
    refine (measure_mono fun E hE => ?_).trans (point_chi hPt hPP htr hu c hc)
    simp only [Set.mem_ofPred_eq] at hE ⊢
    rcases hE with h | h
    · exact Or.inl (by linarith)
    · exact Or.inr (by linarith)
  have h := gram_tail_aux (r := r) (P := P) (D := D) (τ₀ := 2 * √(D * u) + 2 * u) (δ := 2 * Real.exp (-u))
    (by positivity) hpt
  have e : 9 ^ r * (2 * Real.exp (-u)) = 2 * 9 ^ r * Real.exp (-u) := by ring
  rw [e, show 2 * (2 * √(D * u) + 2 * u) = 4 * √(D * u) + 4 * u by ring] at h
  exact h

end Gram

end TensorEngine.TransposeBounds
