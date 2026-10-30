/- Moments of the G-vars of a general NETSOR⊤ program, bounded in probability (round 4, degree ≥ 2).

   `mom q v = (1/n) Σ_i |v_i|^q`. In the resampled program (`GenX.resGen`) the new G-var of instruction k is
   `newCoord` of the answers a_s, and a_s = Π e^s is a projection of a fresh iid N(0, 1) column, independent of the
   directions of the earlier uses. The deterministic bound `mom_newCoord_le` needs only the Gram-Schmidt
   directions of the opposite class: no pivot appears. `gvar_mom_bdd`: the q-th empirical moment of g^k is
   bounded in probability when the Gram entry ⟨x^k, x^k⟩ and the moments of the opposite-class directions are.
   `gsDir_mom_bdd`: the directions' moments are bounded when the inputs' moments and the inverse pivots are. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.StableDegree.Defs

open MeasureTheory ProbabilityTheory Filter Topology Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.StableDeg

/-- The empirical q-th absolute moment (1/n) Σ_i |v_i|^q. -/
def mom {n : ℕ} (q : ℕ) (v : Fin n → ℝ) : ℝ := (∑ i, |v i| ^ q) / n

section Mom

variable {n : ℕ}

lemma mom_nonneg (q : ℕ) (v : Fin n → ℝ) : 0 ≤ mom q v :=
  div_nonneg (sum_nonneg fun _ _ => by positivity) (Nat.cast_nonneg n)

lemma mom_zero_of_ne {q : ℕ} (hq : q ≠ 0) : mom q (0 : Fin n → ℝ) = 0 := by simp [mom, hq]

lemma mom_zero_exp_le (v : Fin n → ℝ) : mom 0 v ≤ 1 := by
  simp only [mom, pow_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  exact div_self_le_one _

lemma mom_smul (q : ℕ) (c : ℝ) (v : Fin n → ℝ) : mom q (c • v) = |c| ^ q * mom q v := by
  simp only [mom, Pi.smul_apply, smul_eq_mul, abs_mul, mul_pow]
  rw [← mul_sum, mul_div_assoc]

lemma mom_neg (q : ℕ) (v : Fin n → ℝ) : mom q (-v) = mom q v := by simp [mom]

/-- Power mean: the 2r-th moment of a sum of m vectors is at most m^(2r) times the sum of their moments. -/
lemma mom_sum_le {ι : Type*} (S : Finset ι) (v : ι → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (∑ j ∈ S, v j) ≤ (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, mom (2 * r) (v j) := by
  have key : ∀ i, |(∑ j ∈ S, v j) i| ^ (2 * r) ≤ (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, |v j i| ^ (2 * r) := by
    intro i
    rw [Finset.sum_apply]
    rcases S.eq_empty_or_nonempty with rfl | hS
    · simp [show 2 * r ≠ 0 by omega]
    have h1 : |∑ j ∈ S, v j i| ≤ ∑ j ∈ S, |v j i| := Finset.abs_sum_le_sum_abs _ _
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 (2 * r)
    have h3 := pow_sum_le_card_mul_sum_pow (s := S) (f := fun j => |v j i|) (fun j _ => abs_nonneg _) (2 * r - 1)
    rw [show 2 * r - 1 + 1 = 2 * r by omega] at h3
    have hc : (1 : ℝ) ≤ S.card := by exact_mod_cast hS.card_pos
    have h4 : (S.card : ℝ) ^ (2 * r - 1) ≤ (S.card : ℝ) ^ (2 * r) := pow_le_pow_right₀ hc (by omega)
    calc |∑ j ∈ S, v j i| ^ (2 * r) ≤ (∑ j ∈ S, |v j i|) ^ (2 * r) := h2
      _ ≤ (S.card : ℝ) ^ (2 * r - 1) * ∑ j ∈ S, |v j i| ^ (2 * r) := h3
      _ ≤ (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, |v j i| ^ (2 * r) :=
          mul_le_mul_of_nonneg_right h4 (sum_nonneg fun _ _ => by positivity)
  unfold mom
  calc (∑ i, |(∑ j ∈ S, v j) i| ^ (2 * r)) / n
      ≤ (∑ i, (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, |v j i| ^ (2 * r)) / n := by
        gcongr with i
        exact key i
    _ = (S.card : ℝ) ^ (2 * r) * ∑ j ∈ S, (∑ i, |v j i| ^ (2 * r)) / n := by
        rw [← mul_sum, mul_div_assoc, Finset.sum_comm, sum_div]

/-- Power mean for a vector plus a sum of vectors. -/
lemma mom_add_sum_le {ι : Type*} (a : Fin n → ℝ) (S : Finset ι) (v : ι → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (a + ∑ j ∈ S, v j)
      ≤ ((S.card : ℝ) + 1) ^ (2 * r) * (mom (2 * r) a + ∑ j ∈ S, mom (2 * r) (v j)) := by
  classical
  have h := mom_sum_le S.insertNone (fun o : Option ι => o.elim a v) hr
  rw [Finset.sum_insertNone, Finset.sum_insertNone, Finset.card_insertNone] at h
  simpa using h

/-- Power mean for a vector minus a sum of vectors. -/
lemma mom_sub_sum_le {ι : Type*} (a : Fin n → ℝ) (S : Finset ι) (v : ι → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (a - ∑ j ∈ S, v j)
      ≤ ((S.card : ℝ) + 1) ^ (2 * r) * (mom (2 * r) a + ∑ j ∈ S, mom (2 * r) (v j)) := by
  have h := mom_add_sum_le a S (fun j => -v j) hr
  simpa [sub_eq_add_neg, Finset.sum_neg_distrib, mom_neg] using h

end Mom

/-! ### Bounded in probability under a measure family -/

section Tight

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- Bounded in probability under the family μ (`Stab.BddInProb` is `Tight` for `matsLaw`). -/
def Tight (μ : ∀ n, Measure (Ω n)) (Y : ∀ n, Ω n → ℝ) : Prop :=
  ∀ δ : ENNReal, 0 < δ → ∃ B : ℝ, ∀ᶠ n in atTop, μ n {ω | B < Y n ω} ≤ δ

lemma Tight.mono {Y Y' : ∀ n, Ω n → ℝ} (h : ∀ᶠ n in atTop, ∀ ω, Y n ω ≤ Y' n ω) (hY' : Tight μ Y') :
    Tight μ Y := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY' δ hδ
  refine ⟨B, ?_⟩
  filter_upwards [h, hB] with n hn hB'
  exact (measure_mono fun ω (hω : B < Y n ω) => hω.trans_le (hn ω)).trans hB'

lemma tight_const (a : ℝ) : Tight μ fun _ _ => a := fun δ _ => ⟨a, Eventually.of_forall fun n => by simp⟩

lemma Tight.add {Y Z : ∀ n, Ω n → ℝ} (hY : Tight μ Y) (hZ : Tight μ Z) :
    Tight μ fun n ω => Y n ω + Z n ω := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨B', hB'⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  refine ⟨B + B', ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {ω | B < Y n ω} ∪ {ω | B' < Z n ω}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro ω hω
  have hω' : B + B' < Y n ω + Z n ω := hω
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
  linarith [hc.1, hc.2]

lemma Tight.mul {Y Z : ∀ n, Ω n → ℝ} (hY : Tight μ Y) (hZ : Tight μ Z) (h0 : ∀ n ω, 0 ≤ Z n ω) :
    Tight μ fun n ω => Y n ω * Z n ω := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨B', hB'⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  refine ⟨|B| * |B'|, ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {ω | B < Y n ω} ∪ {ω | B' < Z n ω}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro ω hω
  have hω' : |B| * |B'| < Y n ω * Z n ω := hω
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
  have := mul_le_mul (hc.1.trans (le_abs_self B)) (hc.2.trans (le_abs_self B')) (h0 n ω) (abs_nonneg B)
  linarith

lemma Tight.pow {Y : ∀ n, Ω n → ℝ} (hY : Tight μ Y) (h0 : ∀ n ω, 0 ≤ Y n ω) (p : ℕ) :
    Tight μ fun n ω => Y n ω ^ p := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY δ hδ
  refine ⟨|B| ^ p, hB.mono fun n hn => (measure_mono fun ω (hω : |B| ^ p < Y n ω ^ p) => ?_).trans hn⟩
  show B < Y n ω
  by_contra hc
  push Not at hc
  have := pow_le_pow_left₀ (h0 n ω) (hc.trans (le_abs_self B)) p
  linarith

lemma Tight.sum {ι : Type*} (S : Finset ι) {Y : ι → ∀ n, Ω n → ℝ} (h : ∀ i ∈ S, Tight μ (Y i)) :
    Tight μ fun n ω => ∑ i ∈ S, Y i n ω := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using tight_const (μ := μ) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (h j (mem_insert_self j S)).add (ih fun i hi => h i (mem_insert_of_mem hi))

/-- Tightness from tail bounds at every level ε > 0 (reals). -/
lemma tight_of_tail {Y : ∀ n, Ω n → ℝ}
    (h : ∀ ε : ℝ, 0 < ε → ∃ B : ℝ, ∀ᶠ n in atTop, μ n {ω | B < Y n ω} ≤ ENNReal.ofReal ε) :
    Tight μ Y := by
  intro δ hδ
  obtain ⟨ε, hε0, hεδ⟩ := ENNReal.lt_iff_exists_nnreal_btwn.1 hδ
  obtain ⟨B, hB⟩ := h ε (NNReal.coe_pos.2 (ENNReal.coe_pos.1 hε0))
  refine ⟨B, hB.mono fun n hn => hn.trans ?_⟩
  rw [ENNReal.ofReal_coe_nnreal]
  exact hεδ.le

end Tight

lemma bddInProb_iff_tight {M : ℕ} {Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} :
    Stab.BddInProb Y ↔ Tight (fun n => matsLaw M n) Y := Iff.rfl

/-! ### The deterministic bounds -/

section Det

variable {n : ℕ}

lemma sum_mul_self_eq (a : Fin n → ℝ) : ∑ i, a i * a i = n * ip a a := by
  unfold ip
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · field_simp

lemma ip_sq_le (a b : Fin n → ℝ) : ip a b ^ 2 ≤ ip a a * ip b b := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq univ a b
  unfold ip
  rw [div_pow, div_mul_div_comm, ← sq]
  refine div_le_div_of_nonneg_right ?_ (sq_nonneg _)
  simpa [sq] using h

lemma dot_sq_le {u : Fin n → ℝ} (hu : ∑ i, u i * u i ≤ 1) (a : Fin n → ℝ) : dot a u ^ 2 ≤ n * ip a a := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq univ a u
  have h1 : ∑ i, a i ^ 2 = n * ip a a := by
    rw [← sum_mul_self_eq]
    simp [sq]
  have h2 : ∑ i, u i ^ 2 ≤ 1 := by simpa [sq] using hu
  calc dot a u ^ 2 ≤ (∑ i, a i ^ 2) * ∑ i, u i ^ 2 := h
    _ ≤ (∑ i, a i ^ 2) * 1 := mul_le_mul_of_nonneg_left h2 (sum_nonneg fun _ _ => sq_nonneg _)
    _ = n * ip a a := by rw [mul_one, h1]

/-- (ip v v)^r ≤ mom (2r) v (Jensen). -/
lemma ip_pow_le_mom (v : Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) : ip v v ^ r ≤ mom (2 * r) v := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [ip, mom, show r ≠ 0 by omega]
  have h := pow_sum_div_card_le_sum_pow (s := (univ : Finset (Fin n))) (f := fun i => v i * v i)
    (fun i _ => mul_self_nonneg _) (r - 1)
  rw [show r - 1 + 1 = r by omega, card_univ, Fintype.card_fin] at h
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h' : (∑ i, v i * v i) ^ r ≤ (∑ i, (v i * v i) ^ r) * (n : ℝ) ^ (r - 1) := by
    rwa [div_le_iff₀ (pow_pos hn' _)] at h
  have e : ip v v ^ r = (∑ i, v i * v i) ^ r / (n : ℝ) ^ r := by rw [ip, div_pow]
  have e2 : mom (2 * r) v = (∑ i, (v i * v i) ^ r) / n := by
    unfold mom
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [pow_mul, sq_abs, sq]
  have e3 : (n : ℝ) ^ r = (n : ℝ) ^ (r - 1) * n := by rw [← pow_succ, show r - 1 + 1 = r by omega]
  rw [e, e2, div_le_div_iff₀ (pow_pos hn' r) hn', e3]
  calc (∑ i, v i * v i) ^ r * n ≤ (∑ i, (v i * v i) ^ r) * (n : ℝ) ^ (r - 1) * n :=
        mul_le_mul_of_nonneg_right h' hn'.le
    _ = _ := by ring

lemma mom_smul_le {u : Fin n → ℝ} (hu : ∑ i, u i * u i ≤ 1) (c : ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (c • u) ≤ c ^ (2 * r) / n := by
  have hui : ∀ i, |u i| ≤ 1 := fun i => by
    have : u i * u i ≤ 1 :=
      (single_le_sum (f := fun i => u i * u i) (fun _ _ => mul_self_nonneg _) (mem_univ i)).trans hu
    nlinarith [abs_nonneg (u i), sq_abs (u i)]
  have hmu : mom (2 * r) u ≤ 1 / n := by
    unfold mom
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
    refine le_trans (sum_le_sum fun i _ => ?_) hu
    exact (pow_le_pow_of_le_one (abs_nonneg _) (hui i) (by omega : 2 ≤ 2 * r)).trans_eq (by rw [sq_abs, sq])
  rw [mom_smul, (even_two_mul r).pow_abs]
  calc c ^ (2 * r) * mom (2 * r) u ≤ c ^ (2 * r) * (1 / n) :=
        mul_le_mul_of_nonneg_left hmu ((even_two_mul r).pow_nonneg c)
    _ = c ^ (2 * r) / n := by ring

end Det

section Prog

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) {n : ℕ}

lemma sum_qd_sq_le {k : ℕ} (G : Fin n → Fin k → ℝ) (t : ℕ) :
    ∑ i, GenX.qd (cls mat tr) X G t i * GenX.qd (cls mat tr) X G t i ≤ 1 := by
  unfold GenX.qd
  rw [sum_smul_mul_smul, ip_dir_self]
  split_ifs <;> norm_num

lemma mom_qd {k : ℕ} (G : Fin n → Fin k → ℝ) (t r : ℕ) :
    mom (2 * r) (GenX.qd (cls mat tr) X G t)
      = ((n : ℝ)⁻¹) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) := by
  unfold GenX.qd
  rw [mom_smul, abs_of_nonneg (by positivity), pow_mul, inv_pow, Real.sq_sqrt (Nat.cast_nonneg n)]

/-- G0a: one revealed direction contributes at most (coefficient)^(2r) / n. -/
lemma mom_dot_qd_le {k : ℕ} (G : Fin n → Fin k → ℝ) (e : Fin n → ℝ) (t : ℕ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (dot (GenX.qd (cls mat tr) X G t) e • GenX.qd (cls mat tr) X G t)
      ≤ dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n :=
  mom_smul_le (sum_qd_sq_le mat tr X G t) _ hr

/-- G0b: the resampled answer of use k. -/
lemma mom_ansStepS_le {k : ℕ} (G : Fin n → Fin k → ℝ) (e : Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (GenX.ansStepS mat tr X G e) ≤ ((k : ℝ) + 1) ^ (2 * r) *
      (mom (2 * r) e + ∑ t ∈ range k, dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n) := by
  have hd : ∀ t : ℕ, 0 ≤ dot (GenX.qd (cls mat tr) X G t) e ^ (2 * r) / n :=
    fun t => div_nonneg ((even_two_mul r).pow_nonneg _) (Nat.cast_nonneg n)
  unfold GenX.ansStepS
  split_ifs with h0
  · rw [mom_zero_of_ne (by omega)]
    exact mul_nonneg (by positivity) (add_nonneg (mom_nonneg _ _) (sum_nonneg fun t _ => hd t))
  · unfold GenX.projOut
    refine (mom_sub_sum_le e univ _ hr).trans ?_
    rw [card_univ, Fintype.card_fin, Finset.sum_range]
    refine mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun t _ => ?_)) (by positivity)
    split_ifs
    · exact mom_dot_qd_le mat tr X G e t hr
    · rw [mom_zero_of_ne (by omega)]
      exact hd t

end Prog

section Gram

variable {n : ℕ}

/-- A Gram-Schmidt coefficient is at most the norm of the vector: ⟨x, dir⟩² ≤ ⟨x, x⟩. -/
lemma ip_gsDir_sq_le {N : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ) (t s : ℕ) :
    ip (x t) (gsDir c x s) ^ 2 ≤ ip (x t) (x t) := by
  calc ip (x t) (gsDir c x s) ^ 2 ≤ ip (x t) (x t) * ip (gsDir c x s) (gsDir c x s) := ip_sq_le _ _
    _ ≤ ip (x t) (x t) * 1 := by
        refine mul_le_mul_of_nonneg_left ?_ (ip_self_nonneg _)
        rw [ip_dir_self]
        split_ifs <;> norm_num
    _ = _ := mul_one _

/-- Every Cholesky coefficient of row k is at most the norm of x k: L_ks² ≤ ⟨x k, x k⟩. -/
lemma cholRec_sq_le {N : ℕ} (c : ℕ → Fin N) (x : ℕ → Fin n → ℝ) {k s : ℕ} (hs : s ≤ k) :
    cholRec c (fun a b => ip (x a) (x b)) k s ^ 2 ≤ ip (x k) (x k) := by
  rcases hs.lt_or_eq with hlt | rfl
  · by_cases hm : c s = c k
    · rw [← (gs_chol c x k).1 s hlt, gsCoef_of_lt c x hlt hm]
      exact ip_gsDir_sq_le c x k s
    · rw [cholRec_lt_ne c _ hlt hm]
      simpa using ip_self_nonneg (x k)
  · have key := cholRec_diag c (fun a b => ip (x a) (x b)) s
    beta_reduce at key
    rw [key]
    have hsum : 0 ≤ ∑ t : Fin s, if c t = c s then cholRec c (fun a b => ip (x a) (x b)) s t ^ 2 else 0 :=
      sum_nonneg fun t _ => by split_ifs <;> positivity
    by_cases hy : 0 ≤ ip (x s) (x s) - ∑ t : Fin s, if c t = c s then cholRec c (fun a b => ip (x a) (x b)) s t ^ 2 else 0
    · rw [Real.sq_sqrt hy]
      linarith
    · rw [Real.sqrt_eq_zero_of_nonpos (not_le.1 hy).le]
      simpa using ip_self_nonneg (x s)

/-- The 2r-th moment of a Gram-Schmidt direction in terms of the inverse pivot and the earlier directions. -/
lemma mom_gsDir_le {N : ℕ} (cl : ℕ → Fin N) (x : ℕ → Fin n → ℝ) (t : ℕ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (gsDir cl x t) ≤ ((gsNrm cl x t)⁻¹) ^ (2 * r) * (((t : ℝ) + 1) ^ (2 * r) *
      (mom (2 * r) (x t) + ∑ s ∈ range t,
        if cl s = cl t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir cl x s) else 0)) := by
  have hc : ∀ s ∈ range t, mom (2 * r) (gsCoef cl x t s • gsDir cl x s)
      ≤ if cl s = cl t then ip (x t) (x t) ^ r * mom (2 * r) (gsDir cl x s) else 0 := by
    intro s hs
    rw [mom_smul]
    by_cases hm : cl s = cl t
    · rw [if_pos hm, gsCoef_of_lt cl x (mem_range.1 hs) hm, pow_mul, sq_abs]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (sq_nonneg _) (ip_gsDir_sq_le cl x t s) r)
        (mom_nonneg _ _)
    · rw [if_neg hm, gsCoef_of_ne cl x hm]
      simp [show 2 * r ≠ 0 by omega]
  have hnn : 0 ≤ gsNrm cl x t := Real.sqrt_nonneg _
  rw [gsDir_eq, mom_smul, abs_of_nonneg (inv_nonneg.2 hnn), gsRes]
  refine mul_le_mul_of_nonneg_left ((mom_sub_sum_le (x t) _ _ hr).trans ?_) (by positivity)
  rw [card_range]
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum hc)) (by positivity)

end Gram

section Prog2

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) {n : ℕ}

lemma oppClass_eq_of_cls_eq {s k : ℕ} (h : cls mat tr s = cls mat tr k) : oppClass mat tr s = oppClass mat tr k := by
  have hv := congrArg Fin.val h
  unfold oppClass
  simp only [cls] at hv
  cases hs : tr s <;> cases hk : tr k <;> simp [hs, hk] at hv ⊢ <;>
    first | omega | rw [Fin.ext (by omega : (mat s : ℕ) = mat k)]

lemma mom_dot_smul_qd_le (hn : 0 < n) {k : ℕ} (G : Fin n → Fin k → ℝ) (a : Fin n → ℝ) (s t : ℕ) {r : ℕ} :
    mom (2 * r) (dot a (GenX.qd (cls mat tr) X G s) • GenX.qd (cls mat tr) X G t)
      ≤ ip a a ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [mom_smul, mom_qd]
  have h1 : |dot a (GenX.qd (cls mat tr) X G s)| ^ (2 * r) ≤ ((n : ℝ) * ip a a) ^ r := by
    rw [pow_mul, sq_abs]
    exact pow_le_pow_left₀ (sq_nonneg _) (dot_sq_le (sum_qd_sq_le mat tr X G s) a) r
  calc |dot a (GenX.qd (cls mat tr) X G s)| ^ (2 * r) * (((n : ℝ)⁻¹) ^ r *
        mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t))
      ≤ ((n : ℝ) * ip a a) ^ r * (((n : ℝ)⁻¹) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t)) :=
        mul_le_mul_of_nonneg_right h1 (mul_nonneg (by positivity) (mom_nonneg _ _))
    _ = ip a a ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) := by
        have : (n : ℝ) * ip a a * (n : ℝ)⁻¹ = ip a a := by field_simp
        rw [← mul_assoc, ← mul_pow, this]

/-- The revealed column of use s. -/
lemma mom_gam_le (hn : 0 < n) {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) (s : ℕ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (GenX.gam mat tr X G a s) ≤ ((s : ℝ) + 1) ^ (2 * r) * (mom (2 * r) (a s) +
      ∑ t ∈ range s, if cls mat tr t = oppClass mat tr s then
        ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0) := by
  unfold GenX.gam
  refine (mom_add_sum_le (a s) univ _ hr).trans ?_
  rw [card_univ, Fintype.card_fin, Finset.sum_range]
  refine mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun t _ => ?_)) (by positivity)
  split_ifs
  · exact mom_dot_smul_qd_le mat tr X hn G (a t) s t
  · rw [mom_zero_of_ne (by omega)]

/-- G0c: the new G-var of instruction k from the answers; no pivot appears. -/
lemma mom_newCoord_le (hn : 0 < n) {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ → Fin n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (GenX.newCoord mat tr X G a) ≤ ((k : ℝ) + 1) ^ (6 * r) *
      ip (GenX.xin X G k) (GenX.xin X G k) ^ r *
      (∑ s ∈ range (k + 1), mom (2 * r) (a s) + ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
        ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0) := by
  set P := ip (GenX.xin X G k) (GenX.xin X G k) with hPdef
  set A := ∑ s ∈ range (k + 1), mom (2 * r) (a s) with hAdef
  set B := ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
    ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0 with hBdef
  set K : ℝ := (k : ℝ) + 1 with hKdef
  have hP : 0 ≤ P := ip_self_nonneg _
  have hA : 0 ≤ A := sum_nonneg fun s _ => mom_nonneg _ _
  have hBt : ∀ t : ℕ, 0 ≤ (if cls mat tr t = oppClass mat tr k then
      ip (a t) (a t) ^ r * mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t) else 0) := fun t => by
    split_ifs
    · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (mom_nonneg _ _)
    · exact le_rfl
  have hB : 0 ≤ B := sum_nonneg fun t _ => hBt t
  have hK : 1 ≤ K := by simp [hKdef]
  have hterm : ∀ s : Fin (k + 1), mom (2 * r) (cholRec (cls mat tr) (GenX.empGram X G) k s •
      GenX.gam mat tr X G a s) ≤ P ^ r * (K ^ (2 * r) * (mom (2 * r) (a s) + B)) := by
    intro s
    rw [mom_smul]
    by_cases hc : cls mat tr s = cls mat tr k
    · have hs : (s : ℕ) ≤ k := Nat.lt_succ_iff.1 s.isLt
      have hL : |cholRec (cls mat tr) (GenX.empGram X G) k s| ^ (2 * r) ≤ P ^ r := by
        rw [pow_mul, sq_abs]
        exact pow_le_pow_left₀ (sq_nonneg _) (cholRec_sq_le (cls mat tr) (GenX.xin X G) hs) r
      have hg := mom_gam_le mat tr X hn G a s hr
      rw [oppClass_eq_of_cls_eq mat tr hc] at hg
      have hg2 : mom (2 * r) (GenX.gam mat tr X G a s) ≤ K ^ (2 * r) * (mom (2 * r) (a s) + B) := by
        refine hg.trans (mul_le_mul (pow_le_pow_left₀ (by positivity) ?_ _) (add_le_add le_rfl ?_)
          (add_nonneg (mom_nonneg _ _) (sum_nonneg fun t _ => ?_)) (by positivity))
        · simpa [hKdef] using hs
        · exact sum_le_sum_of_subset_of_nonneg (range_mono hs) fun t _ _ => hBt t
        · exact hBt t
      exact mul_le_mul hL hg2 (mom_nonneg _ _) (pow_nonneg hP _)
    · rw [cholRec_eq_zero_of_ne _ _ hc]
      simp only [abs_zero, zero_pow (show 2 * r ≠ 0 by omega), zero_mul]
      exact mul_nonneg (pow_nonneg hP _) (mul_nonneg (by positivity) (add_nonneg (mom_nonneg _ _) hB))
  unfold GenX.newCoord
  refine (mom_sum_le univ _ hr).trans ?_
  rw [card_univ, Fintype.card_fin]
  push_cast
  have hA' : ∑ s : Fin (k + 1), mom (2 * r) (a s) = A := (Finset.sum_range fun s => mom (2 * r) (a s)).symm
  calc K ^ (2 * r) * ∑ s : Fin (k + 1), mom (2 * r) (cholRec (cls mat tr) (GenX.empGram X G) k s •
        GenX.gam mat tr X G a s)
      ≤ K ^ (2 * r) * ∑ s : Fin (k + 1), P ^ r * (K ^ (2 * r) * (mom (2 * r) (a s) + B)) :=
        mul_le_mul_of_nonneg_left (sum_le_sum fun s _ => hterm s) (by positivity)
    _ = (K ^ (2 * r) * K ^ (2 * r)) * P ^ r * (A + K * B) := by
        rw [← mul_sum, ← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, hA']
        push_cast
        ring
    _ ≤ (K ^ (2 * r) * K ^ (2 * r)) * P ^ r * (K * (A + B)) :=
        mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
    _ = (K ^ (2 * r) * K ^ (2 * r) * K) * P ^ r * (A + B) := by ring
    _ ≤ K ^ (6 * r) * P ^ r * (A + B) := by
        refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right ?_ (pow_nonneg hP _)) (add_nonneg hA hB)
        rw [← pow_add, ← pow_succ]
        exact pow_le_pow_right₀ hK (by omega)

end Prog2

/-! ### Flatness of the directions from bounded inverse pivots (G2) -/

/-- **G2.** The 2r-th moments of the Gram-Schmidt directions of one class are bounded in probability when the
    inputs' moments (and norms) and the inverse pivots are. Lean's 0⁻¹ = 0 covers an executed zero pivot. -/
theorem gsDir_mom_bdd {M N : ℕ} {x : ∀ n, (Idx M n → ℝ) → ℕ → Fin n → ℝ} (cl : ℕ → Fin N) (t r : ℕ)
    (hin : ∀ u ≤ t, cl u = cl t → Stab.BddInProb (fun n Ws => mom (2 * r) (x n Ws u)) ∧
      Stab.BddInProb (fun n Ws => ip (x n Ws u) (x n Ws u)))
    (hpiv : ∀ u ≤ t, cl u = cl t → Stab.BddInProb fun n Ws => (gsNrm cl (x n Ws) u)⁻¹) :
    Stab.BddInProb fun n Ws => mom (2 * r) (gsDir cl (x n Ws) t) := by
  refine bddInProb_iff_tight.2 ?_
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (tight_const 1).mono (Eventually.of_forall fun n Ws => mom_zero_exp_le _)
  revert hin hpiv
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hin hpiv
  have hsum : Tight (fun n => matsLaw M n) fun n Ws => ∑ s ∈ range t,
      if cl s = cl t then ip (x n Ws t) (x n Ws t) ^ r * mom (2 * r) (gsDir cl (x n Ws) s) else 0 := by
    refine Tight.sum _ fun s hs => ?_
    by_cases hm : cl s = cl t
    · simp only [hm, if_true]
      have hst : s < t := mem_range.1 hs
      exact ((bddInProb_iff_tight.1 (hin t le_rfl rfl).2).pow (fun n Ws => ip_self_nonneg _) r).mul
        (ih s hst (fun u hu hu' => hin u (hu.trans hst.le) (hu'.trans hm))
          (fun u hu hu' => hpiv u (hu.trans hst.le) (hu'.trans hm))) (fun n Ws => mom_nonneg _ _)
    · simp only [hm, if_false]
      exact tight_const 0
  have hnn : ∀ n Ws, 0 ≤ mom (2 * r) (x n Ws t) + ∑ s ∈ range t,
      if cl s = cl t then ip (x n Ws t) (x n Ws t) ^ r * mom (2 * r) (gsDir cl (x n Ws) s) else 0 :=
    fun n Ws => add_nonneg (mom_nonneg _ _) (sum_nonneg fun s _ => by
      split_ifs
      · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (mom_nonneg _ _)
      · exact le_rfl)
  refine Tight.mono (Eventually.of_forall fun n Ws => mom_gsDir_le cl (x n Ws) t hr)
    (((bddInProb_iff_tight.1 (hpiv t le_rfl rfl)).pow
      (fun n Ws => inv_nonneg.2 (Real.sqrt_nonneg _)) (2 * r)).mul
      ((tight_const (((t : ℝ) + 1) ^ (2 * r))).mul ((bddInProb_iff_tight.1 (hin t le_rfl rfl).1).add hsum)
        hnn)
      fun n Ws => mul_nonneg (by positivity) (hnn n Ws))

/-! ### Moments from empirical uniform integrability -/

lemma mom_le_add_tailPow {n k : ℕ} (q : ℕ) (R : ℝ) (G : Fin n → Fin k → ℝ) (j : Fin k) :
    mom q (fun i => G i j) ≤ max R 0 + tailPow q R G := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [mom, tailPow]
  unfold mom tailPow
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hterm : ∀ i, |G i j| ^ q ≤ max R 0 + (if R < ‖G i‖ ^ q then ‖G i‖ ^ q else 0) := by
    intro i
    have h1 : |G i j| ^ q ≤ ‖G i‖ ^ q := by
      have := norm_le_pi_norm (G i) j
      rw [Real.norm_eq_abs] at this
      exact pow_le_pow_left₀ (abs_nonneg _) this q
    split_ifs with h
    · linarith [le_max_right R 0]
    · linarith [le_max_left R 0, not_lt.1 h]
  rw [div_le_iff₀ hn']
  calc ∑ i, |G i j| ^ q ≤ ∑ i, (max R 0 + (if R < ‖G i‖ ^ q then ‖G i‖ ^ q else 0)) := sum_le_sum fun i _ => hterm i
    _ = (max R 0 + (∑ i, if R < ‖G i‖ ^ q then ‖G i‖ ^ q else 0) / n) * n := by
        rw [sum_add_distrib]
        simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

/-- A column of an array with empirically uniformly integrable q-th powers has a bounded q-th moment. -/
lemma bddInProb_mom_of_tailUI {M k : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} {q : ℕ}
    (h : TailUI q G) (j : Fin k) : Stab.BddInProb fun n Ws => mom q fun i => G n Ws i j := by
  obtain ⟨R, hR⟩ := h 1 one_pos
  intro δ hδ
  refine ⟨max R 0 + 1, ?_⟩
  filter_upwards [ENNReal.tendsto_nhds_zero.1 hR δ hδ] with n hn
  refine (measure_mono fun Ws (hw : max R 0 + 1 < mom q fun i => G n Ws i j) => ?_).trans hn
  show 1 ≤ tailPow q R (G n Ws)
  linarith [mom_le_add_tailPow q R (G n Ws) j]

/-! ### Transport to the resampled program and the Gaussian columns -/

/-- The last column of an n × (s+1) array. -/
def lastCol {n s : ℕ} (E : Fin n → Fin (s + 1) → ℝ) : Fin n → ℝ := fun i => E i (Fin.last s)

/-- The first c columns of an n × m array. -/
def firstCols {n c m : ℕ} (h : c ≤ m) (E : Fin n → Fin m → ℝ) : Fin n → Fin c → ℝ :=
  fun i b => E i (Fin.castLE h b)

lemma measurable_mom {Ω : Type*} [MeasurableSpace Ω] {n : ℕ} (q : ℕ) {v : Ω → Fin n → ℝ} (hv : Measurable v) :
    Measurable fun ω => mom q (v ω) :=
  (Finset.measurable_sum _ fun i _ => (((measurable_pi_apply i).comp hv).abs).pow_const q).div_const _

section Transport

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) {X : GenX.InMap} (hX : GenX.Meas X)
include hX

lemma measurable_gvarsT_X {n : ℕ} (k : ℕ) : Measurable (GenX.gvarsT mat tr X (M := M) n k) := by
  have e : GenX.gvarsT mat tr X (M := M) n k
      = GenX.Fprog mat tr X k ∘ GenX.ansR mat tr X (M := M) (n := n) k :=
    funext fun W => (GenX.gvarsT_eq_Fprog mat tr X W k).1
  rw [e]
  exact (GenX.measurable_Fprog mat tr X hX k).comp (GenX.measurable_ansR mat tr X hX k)

/-- Exact resampling transports tightness of a measurable functional of the G-vars. -/
lemma tight_gvarsT_iff {m : ℕ} {f : ∀ n, (Fin n → Fin m → ℝ) → ℝ} (hf : ∀ n, Measurable (f n)) :
    Tight (fun n => matsLaw M n) (fun n Ws => f n (GenX.gvarsT mat tr X n m Ws)) ↔
      Tight (fun n => Limits.weightLaw n m) (fun n E => f n (GenX.resGen mat tr X m E)) := by
  have key : ∀ n (B : ℝ), matsLaw M n {Ws | B < f n (GenX.gvarsT mat tr X n m Ws)}
      = Limits.weightLaw n m {E | B < f n (GenX.resGen mat tr X m E)} := by
    intro n B
    have hS : MeasurableSet {G : Fin n → Fin m → ℝ | B < f n G} := measurableSet_lt measurable_const (hf n)
    rw [show {Ws | B < f n (GenX.gvarsT mat tr X n m Ws)} = GenX.gvarsT mat tr X n m ⁻¹' {G | B < f n G} from rfl,
      show {E | B < f n (GenX.resGen mat tr X m E)} = GenX.resGen mat tr X m ⁻¹' {G | B < f n G} from rfl,
      ← Measure.map_apply (measurable_gvarsT_X mat tr hX m) hS,
      ← Measure.map_apply (GenX.measurable_resGen mat tr X hX m) hS, GenX.resampleGen_law mat tr X hX m]
  simp only [Tight, key]

end Transport

lemma measurable_firstCols {n c m : ℕ} (h : c ≤ m) : Measurable (firstCols (n := n) h) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => (measurable_pi_apply _).comp (measurable_pi_apply i)

lemma measurable_lastCol (n s : ℕ) : Measurable (lastCol (n := n) (s := s)) :=
  measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)

@[simp] lemma lastCol_snocCol {n s : ℕ} (E : Fin n → Fin s → ℝ) (e : Fin n → ℝ) : lastCol (snocCol (E, e)) = e := by
  funext i
  simp [lastCol, snocCol]

lemma weightLaw_map_firstCols {n c m : ℕ} (h : c ≤ m) :
    (Limits.weightLaw n m).map (firstCols h) = Limits.weightLaw n c := by
  induction m, h using Nat.le_induction with
  | base => exact Measure.map_id
  | succ m h ih =>
      have e : firstCols (n := n) (h.trans (Nat.le_succ m)) = firstCols h ∘ initCol := rfl
      rw [e, ← Measure.map_map (measurable_firstCols h) (measurable_initCol n m), weightLaw_map_initCol, ih]

/-- A functional of the first c columns is tight under the width-m arrays if it is under the width-c arrays. -/
lemma tight_firstCols {c m : ℕ} (h : c ≤ m) {f : ∀ n, (Fin n → Fin c → ℝ) → ℝ} (hf : ∀ n, Measurable (f n))
    (hT : Tight (fun n => Limits.weightLaw n c) f) :
    Tight (fun n => Limits.weightLaw n m) fun n E => f n (firstCols h E) := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hT δ hδ
  refine ⟨B, hB.mono fun n hn => le_of_eq_of_le ?_ hn⟩
  have hS : MeasurableSet {G : Fin n → Fin c → ℝ | B < f n G} := measurableSet_lt measurable_const (hf n)
  show Limits.weightLaw n m {E | B < f n (firstCols h E)} = Limits.weightLaw n c {G | B < f n G}
  rw [← weightLaw_map_firstCols h (n := n), Measure.map_apply (measurable_firstCols h) hS]
  rfl

/-- Markov: the 2r-th empirical moment of a column of an iid N(0, 1) array is tight. -/
lemma tight_mom_col (m : ℕ) (j : Fin m) (r : ℕ) :
    Tight (fun n => Limits.weightLaw n m) fun _ E => mom (2 * r) fun i => E i j := by
  set c : ℝ := ∫ x, |x| ^ (2 * r) ∂gaussianReal 0 1 with hc
  have hc0 : 0 ≤ c := integral_nonneg fun x => by positivity
  refine tight_of_tail fun ε hε => ⟨(c + 1) / ε, ?_⟩
  filter_upwards [eventually_gt_atTop 0] with n hn
  set μ := Limits.weightLaw n m with hμ
  have hmp : ∀ i : Fin n, MeasurePreserving (fun E : Fin n → Fin m → ℝ => E i j) μ (gaussianReal 0 1) := fun i =>
    (measurePreserving_eval (fun _ : Fin m => gaussianReal 0 1) j).comp
      (measurePreserving_eval (fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 1) i)
  have hint : ∀ i : Fin n, Integrable (fun E : Fin n → Fin m → ℝ => |E i j| ^ (2 * r)) μ := fun i =>
    (hmp i).integrable_comp_of_integrable (Limits.integrable_abs_pow_gaussian (2 * r) 1)
  have hI : ∀ i : Fin n, ∫ E, |E i j| ^ (2 * r) ∂μ = c := fun i => by
    rw [hc, ← (hmp i).map_eq, integral_map (hmp i).aemeasurable (by fun_prop)]
  have hf : Integrable (fun E : Fin n → Fin m → ℝ => mom (2 * r) fun i => E i j) μ :=
    (integrable_finset_sum _ fun i _ => hint i).div_const _
  have hfI : ∫ E, mom (2 * r) (fun i => E i j) ∂μ = c := by
    unfold mom
    rw [integral_div, integral_finset_sum _ fun i _ => hint i]
    simp only [hI, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hB : 0 < (c + 1) / ε := by positivity
  have hM := mul_meas_ge_le_integral_of_nonneg (μ := μ)
    (f := fun E : Fin n → Fin m → ℝ => mom (2 * r) fun i => E i j)
    (ae_of_all _ fun E => mom_nonneg _ (fun i => E i j)) hf ((c + 1) / ε)
  rw [hfI] at hM
  have hr : μ.real {E | (c + 1) / ε ≤ mom (2 * r) fun i => E i j} ≤ ε := by
    by_contra h
    push Not at h
    have := mul_lt_mul_of_pos_left h hB
    rw [div_mul_cancel₀ _ hε.ne'] at this
    linarith
  calc μ {E | (c + 1) / ε < mom (2 * r) fun i => E i j}
      ≤ μ {E | (c + 1) / ε ≤ mom (2 * r) fun i => E i j} :=
        measure_mono fun E (hE : (c + 1) / ε < mom (2 * r) fun i => E i j) => hE.le
    _ = ENNReal.ofReal (μ.real {E | (c + 1) / ε ≤ mom (2 * r) fun i => E i j}) :=
        (ofReal_measureReal (measure_ne_top μ _)).symm
    _ ≤ ENNReal.ofReal ε := ENNReal.ofReal_le_ofReal hr

/-- A fixed vector of squared norm ≤ 1 meets an iid N(0, 1) vector in a Gaussian-tailed variable. -/
lemma stdPi_dot_tail {n : ℕ} (v : Fin n → ℝ) (hv : ∑ i, v i * v i ≤ 1) {R : ℝ} (hR : 0 ≤ R) :
    stdPi n {e | R ≤ |dot v e|} ≤ 2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
  have hside : ∀ w : Fin n → ℝ, ∑ i, w i * w i ≤ 1 →
      stdPi n {e | R ≤ ∑ k, e k * w k} ≤ ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
    intro w hw
    have hm : Measurable fun e : Fin n → ℝ => ∑ k, e k * w k :=
      Finset.measurable_sum _ fun k _ => (measurable_pi_apply k).mul_const _
    have h2 : stdPi n {e | R ≤ ∑ k, e k * w k} = gaussianReal 0 (∑ k, w k ^ 2).toNNReal {x | R ≤ x} := by
      rw [← Stab.map_sum_gaussian w]
      exact (Measure.map_apply hm (measurableSet_Ici (a := R))).symm
    rw [h2]
    refine Stab.gaussian_tail ?_ hR
    rw [Real.coe_toNNReal']
    exact max_le (by simpa [sq] using hw) one_pos.le
  have hneg : ∑ i, (-v) i * (-v) i ≤ 1 := by simpa using hv
  refine (measure_mono (t := {e | R ≤ ∑ k, e k * v k} ∪ {e | R ≤ ∑ k, e k * (-v) k}) fun e he => ?_).trans
    ((measure_union_le _ _).trans ?_)
  · have he' : R ≤ |dot v e| := he
    rcases le_abs.1 he' with h | h
    · left
      simpa [dot, mul_comm] using h
    · right
      simpa [dot, mul_comm, Finset.sum_neg_distrib] using h
  · rw [two_mul]
    exact add_le_add (hside v hv) (hside (-v) hneg)

/-- G1a. A direction built from the first s columns of an iid array is nearly orthogonal to the next column:
    the inner product has a Gaussian tail. -/
lemma dot_indep_tail {n s : ℕ} {u : (Fin n → Fin s → ℝ) → Fin n → ℝ} (hu : Measurable u)
    (hu1 : ∀ E, ∑ i, u E i * u E i ≤ 1) {R : ℝ} (hR : 0 ≤ R) :
    Limits.weightLaw n (s + 1) {E | R ≤ |dot (u (initCol E)) (lastCol E)|}
      ≤ 2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
  have hS : MeasurableSet {E : Fin n → Fin (s + 1) → ℝ | R ≤ |dot (u (initCol E)) (lastCol E)|} :=
    measurableSet_le measurable_const
      (GenX.measurable_dot_of (hu.comp (measurable_initCol n s)) (measurable_lastCol n s)).abs
  rw [weightLaw_eq_snocCol, Measure.map_apply (measurable_snocCol n s) hS,
    Measure.prod_apply ((measurable_snocCol n s) hS)]
  refine le_trans (lintegral_mono (g := fun _ => 2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2))) fun E' => ?_) ?_
  · have e : Prod.mk E' ⁻¹' (snocCol ⁻¹' {E : Fin n → Fin (s + 1) → ℝ | R ≤ |dot (u (initCol E)) (lastCol E)|})
        = {e | R ≤ |dot (u E') e|} := by
      ext e
      simp
    rw [e]
    exact stdPi_dot_tail _ (hu1 E') hR
  · simp

lemma exp_tail_le {ε : ℝ} (hε : 0 < ε) : ∃ R : ℝ, 0 ≤ R ∧ 2 * Real.exp (-(R ^ 2) / 2) ≤ ε := by
  refine ⟨4 / ε + 1, by positivity, ?_⟩
  set R : ℝ := 4 / ε + 1 with hR
  have hR1 : 1 ≤ R := by
    have : 0 < 4 / ε := by positivity
    linarith
  have hεR : 4 ≤ ε * R ^ 2 := by
    have h1 : ε * R = 4 + ε := by
      rw [hR]
      field_simp
    nlinarith
  have hy : 0 < R ^ 2 / 2 := by positivity
  have h2 : Real.exp (-(R ^ 2) / 2) ≤ (R ^ 2 / 2)⁻¹ := by
    rw [show -(R ^ 2) / 2 = -(R ^ 2 / 2) by ring, Real.exp_neg]
    exact inv_anti₀ hy (by linarith [Real.add_one_le_exp (R ^ 2 / 2)])
  calc 2 * Real.exp (-(R ^ 2) / 2) ≤ 2 * (R ^ 2 / 2)⁻¹ := by linarith
    _ = 4 / R ^ 2 := by
        field_simp
        ring
    _ ≤ ε := by
        rw [div_le_iff₀ (by positivity)]
        linarith

section Struct

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) {X : GenX.InMap} (hX : GenX.Meas X) {n : ℕ}

include hX in
lemma measurable_qd_resGen (s t : ℕ) :
    Measurable fun F : Fin n → Fin s → ℝ => GenX.qd (cls mat tr) X (GenX.resGen mat tr X s F) t :=
  GenX.measurable_qd_of (cls mat tr) hX (GenX.measurable_resGen mat tr X hX s) t

include hX in
/-- G1a for the directions of the resampled program: the opposite-class direction t of stage s is nearly
    orthogonal to the fresh column s. -/
lemma tight_dot_atom (s t : ℕ) :
    Tight (fun n => Limits.weightLaw n (s + 1)) fun _ F =>
      (dot (GenX.qd (cls mat tr) X (GenX.resGen mat tr X s (initCol F)) t) (lastCol F)) ^ 2 := by
  refine tight_of_tail fun ε hε => ?_
  obtain ⟨R, hR0, hRε⟩ := exp_tail_le hε
  refine ⟨R ^ 2, Eventually.of_forall fun n => ?_⟩
  refine (measure_mono fun F (hF : R ^ 2 < (dot (GenX.qd (cls mat tr) X (GenX.resGen mat tr X s (initCol F)) t)
      (lastCol F)) ^ 2) => ?_).trans
    ((dot_indep_tail (measurable_qd_resGen mat tr hX s t) (fun G => sum_qd_sq_le mat tr X _ t) hR0).trans ?_)
  · show R ≤ |dot (GenX.qd (cls mat tr) X (GenX.resGen mat tr X s (initCol F)) t) (lastCol F)|
    exact (lt_of_pow_lt_pow_left₀ 2 (abs_nonneg _) (by rwa [sq_abs])).le
  · rw [← ENNReal.ofReal_ofNat 2, ← ENNReal.ofReal_mul (by norm_num)]
    exact ENNReal.ofReal_le_ofReal hRε

lemma resGen_succ {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) :
    GenX.resGen mat tr X (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ) (GenX.resGen mat tr X k (initCol E) i)
      (GenX.newCoord mat tr X (GenX.resGen mat tr X k (initCol E))
        (GenX.colOf (GenX.ansS mat tr X (k + 1) E)) i) := by
  have h : GenX.ansS mat tr X (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ)
      (GenX.ansS mat tr X k (initCol E) i)
      (GenX.ansStepS mat tr X (GenX.Fprog mat tr X k (GenX.ansS mat tr X k (initCol E))) (lastCol E) i) := rfl
  unfold GenX.resGen
  conv_lhs => rw [h]
  rw [GenX.Fprog_snoc]
  rfl

lemma xin_resGen_succ {k a : ℕ} (ha : a ≤ k) (E : Fin n → Fin (k + 1) → ℝ) :
    GenX.xin X (GenX.resGen mat tr X (k + 1) E) a = GenX.xin X (GenX.resGen mat tr X k (initCol E)) a := by
  rw [resGen_succ]
  exact GenX.xin_snoc X _ _ ha

lemma gsDir_resGen_succ {k t : ℕ} (ht : t ≤ k) (E : Fin n → Fin (k + 1) → ℝ) :
    gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t
      = gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X k (initCol E))) t :=
  (gs_congr (cls mat tr) (x := GenX.xin X (GenX.resGen mat tr X (k + 1) E))
    (x' := GenX.xin X (GenX.resGen mat tr X k (initCol E))) t fun _ ha => xin_resGen_succ mat tr (ha.trans ht) E).1

/-- Column s of the resampled answers is the step-s answer of the stage-(s+1) prefix of E. -/
lemma colOf_ansS {s m : ℕ} (hs : s + 1 ≤ m) (E : Fin n → Fin m → ℝ) :
    GenX.colOf (GenX.ansS mat tr X m E) s = GenX.ansStepS mat tr X
      (GenX.resGen mat tr X s (initCol (firstCols hs E))) (lastCol (firstCols hs E)) := by
  induction m, hs using Nat.le_induction with
  | base =>
      funext i
      have h : GenX.ansS mat tr X (s + 1) E i = Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X s (initCol E) i)
          (GenX.ansStepS mat tr X (GenX.Fprog mat tr X s (GenX.ansS mat tr X s (initCol E))) (lastCol E) i) := rfl
      simp only [GenX.colOf, dif_pos (Nat.lt_succ_self s)]
      rw [h]
      exact Fin.snoc_last _ _
  | succ m hs ih =>
      have h : GenX.colOf (GenX.ansS mat tr X (m + 1) E) s = GenX.colOf (GenX.ansS mat tr X m (initCol E)) s := by
        funext i
        have h' : GenX.ansS mat tr X (m + 1) E i = Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X m (initCol E) i)
            (GenX.ansStepS mat tr X (GenX.Fprog mat tr X m (GenX.ansS mat tr X m (initCol E))) (lastCol E) i) := rfl
        have hsm : s < m := hs
        simp only [GenX.colOf, dif_pos hsm, dif_pos (Nat.lt_succ_of_lt hsm)]
        rw [h']
        exact Fin.snoc_castSucc (α := fun _ => ℝ) _ _ (⟨s, hsm⟩ : Fin m)
      rw [h]
      exact ih (initCol E)

lemma pow_div_le (x : ℝ) (n r : ℕ) : x ^ (2 * r) / n ≤ (x ^ 2) ^ r := by
  rw [pow_mul]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using pow_nonneg (sq_nonneg x) r
  · exact div_le_self (pow_nonneg (sq_nonneg x) r) (by exact_mod_cast hn)

include hX in
/-- The 2r-th moment of a resampled answer is tight. -/
lemma tight_mom_ans {m s : ℕ} (hs : s < m) {r : ℕ} (hr : 1 ≤ r) :
    Tight (fun n => Limits.weightLaw n m) fun _ E => mom (2 * r) (GenX.colOf (GenX.ansS mat tr X m E) s) := by
  have hatoms : Tight (fun n => Limits.weightLaw n m) fun n E => ((s : ℝ) + 1) ^ (2 * r) *
      (mom (2 * r) (lastCol (firstCols hs E)) + ∑ t ∈ range s, ((dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (initCol (firstCols hs E))) t) (lastCol (firstCols hs E))) ^ 2) ^ r) := by
    refine (tight_const _).mul ((tight_mom_col m ⟨s, hs⟩ r).add (Tight.sum _ fun t _ => ?_))
      (fun n E => add_nonneg (mom_nonneg _ _) (sum_nonneg fun t _ => pow_nonneg (sq_nonneg _) _))
    refine (tight_firstCols hs (f := fun n F => (dot (GenX.qd (cls mat tr) X
      (GenX.resGen mat tr X s (initCol F)) t) (lastCol F)) ^ 2) (fun n => ?_)
      (tight_dot_atom mat tr hX s t)).pow (fun n E => sq_nonneg _) r
    exact (GenX.measurable_dot_of ((measurable_qd_resGen mat tr hX s t).comp (measurable_initCol n s))
      (measurable_lastCol n s)).pow_const 2
  refine hatoms.mono (Eventually.of_forall fun n E => ?_)
  rw [colOf_ansS mat tr hs E]
  refine (mom_ansStepS_le mat tr X _ _ hr).trans ?_
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun t _ => pow_div_le _ n r)) (by positivity)

end Struct

/-! ### Moments of the G-vars (G1) -/

section G1

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) {X : GenX.InMap} (hX : GenX.Meas X)

lemma Tight.congr {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {Y Y' : ∀ n, Ω n → ℝ} (h : ∀ n ω, Y n ω = Y' n ω) (hY : Tight μ Y) : Tight μ Y' :=
  hY.mono (Eventually.of_forall fun n ω => (h n ω).ge)

include hX in
/-- **G1.** In any program, the 2r-th empirical moment of the G-var g^k is bounded in probability when the Gram
    entry ⟨x^k, x^k⟩ and the 2r-th moments of the opposite-class Gram-Schmidt directions of the earlier inputs are.
    Resampling gives g^k = Σ_s L_ks (a_s + Σ_t ⟨a_t, q_s⟩ q_t) with a_s a projection of a fresh N(0, 1) column,
    so no pivot enters. -/
theorem gvar_mom_bdd {K k : ℕ} (hk : k < K) (r : ℕ)
    (hx : Stab.BddInProb fun n Ws => ip (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k)
      (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k))
    (hdir : ∀ t < k, cls mat tr t = oppClass mat tr k → Stab.BddInProb fun n Ws =>
      mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.gvarsT mat tr X n K Ws)) t)) :
    Stab.BddInProb fun n Ws => mom (2 * r) fun i => GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩ := by
  refine bddInProb_iff_tight.2 ?_
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (tight_const 1).mono (Eventually.of_forall fun n Ws => mom_zero_exp_le _)
  have hk1 : k + 1 ≤ K := hk
  have hmx : ∀ a n, Measurable fun G : Fin n → Fin (k + 1) → ℝ => GenX.xin X G a :=
    fun a n => GenX.measurable_xin_of hX measurable_id a
  -- the stage-(k+1) functionals, transported to the resampled program
  have hxE : Tight (fun n => Limits.weightLaw n (k + 1)) fun n E =>
      ip (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) := by
    refine (tight_gvarsT_iff mat tr hX (f := fun n G => ip (GenX.xin X G k) (GenX.xin X G k))
      (fun n => measurable_ip (hmx k n) (hmx k n))).1 ?_
    refine Tight.congr (fun n Ws => ?_) (bddInProb_iff_tight.1 hx)
    simp only [GenX.xin_gvarsT_stage mat tr X (Nat.le_succ k) hk1 Ws]
  have hdE : ∀ t < k, cls mat tr t = oppClass mat tr k → Tight (fun n => Limits.weightLaw n (k + 1)) fun n E =>
      mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) := by
    intro t ht hc
    refine (tight_gvarsT_iff mat tr hX (f := fun n G => mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t))
      (fun n => measurable_mom _ (measurable_gsDir (cls mat tr) (hmx · n) t))).1 ?_
    refine Tight.congr (fun n Ws => ?_) (bddInProb_iff_tight.1 (hdir t ht hc))
    rw [(gs_congr (cls mat tr) (x := GenX.xin X (GenX.gvarsT mat tr X n K Ws))
      (x' := GenX.xin X (GenX.gvarsT mat tr X n (k + 1) Ws)) t fun a ha =>
        GenX.xin_gvarsT_stage mat tr X (by omega) hk1 Ws).1]
  -- the column k of the stage-(k+1) program
  have hfm : ∀ n, Measurable fun G : Fin n → Fin (k + 1) → ℝ => mom (2 * r) fun i => G i (Fin.last k) :=
    fun n => measurable_mom _ (measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i))
  have e1 : (fun (n : ℕ) (Ws : Idx M n → ℝ) => mom (2 * r) fun i => GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩)
      = fun n Ws => mom (2 * r) fun i => GenX.gvarsT mat tr X n (k + 1) Ws i (Fin.last k) := by
    funext n Ws
    congr 1
    funext i
    exact congrFun (congrFun (GenX.gvarsT_restrictD mat tr X hk1 Ws) i) (Fin.last k)
  rw [e1, tight_gvarsT_iff mat tr hX (f := fun n G => mom (2 * r) fun i => G i (Fin.last k)) hfm]
  -- the deterministic bound and its tight right-hand side
  have hans : ∀ s ≤ k, Tight (fun n => Limits.weightLaw n (k + 1)) fun _ E =>
      mom (2 * r) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) s) :=
    fun s hs => tight_mom_ans mat tr hX (Nat.lt_succ_of_le hs) hr
  have hBt : ∀ t ∈ range k, Tight (fun n => Limits.weightLaw n (k + 1)) fun n E =>
      if cls mat tr t = oppClass mat tr k then ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t)
        (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r * mom (2 * r)
          (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) else 0 := by
    intro t ht
    by_cases hc : cls mat tr t = oppClass mat tr k
    · simp only [hc, if_true]
      exact ((hans t (mem_range.1 ht).le).mono (Eventually.of_forall fun n E => ip_pow_le_mom _ hr)).mul
        (hdE t (mem_range.1 ht) hc) (fun n E => mom_nonneg _ _)
    · simp only [hc, if_false]
      exact tight_const 0
  refine Tight.mono (Y' := fun n E => ((k : ℝ) + 1) ^ (6 * r) *
      ip (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) ^ r *
      (∑ s ∈ range (k + 1), mom (2 * r) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) s) +
        ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
          ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r *
            mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) else 0)) ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with n hn E
    have hcol : (fun i => GenX.resGen mat tr X (k + 1) E i (Fin.last k)) = GenX.newCoord mat tr X
        (GenX.resGen mat tr X k (initCol E)) (GenX.colOf (GenX.ansS mat tr X (k + 1) E)) := by
      funext i
      rw [resGen_succ]
      exact Fin.snoc_last _ _
    rw [hcol]
    refine (mom_newCoord_le mat tr X hn _ _ hr).trans (le_of_eq ?_)
    have hB : (∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
          ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r *
            mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X k (initCol E))) t) else 0)
        = ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
          ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r *
            mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) else 0 :=
      sum_congr rfl fun t ht => by rw [gsDir_resGen_succ mat tr (mem_range.1 ht).le E]
    rw [hB, xin_resGen_succ mat tr (le_refl k) E]
  · refine ((tight_const _).mul (hxE.pow (fun n E => ip_self_nonneg _) r)
      (fun n E => pow_nonneg (ip_self_nonneg _) r)).mul
      ((Tight.sum _ fun s hs => hans s (Nat.lt_succ_iff.1 (mem_range.1 hs))).add (Tight.sum _ hBt)) ?_
    intro n E
    refine add_nonneg (sum_nonneg fun s _ => mom_nonneg _ _) (sum_nonneg fun t _ => ?_)
    split_ifs
    · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (mom_nonneg _ _)
    · exact le_rfl

end G1

end TensorEngine.Programs.StableDeg
