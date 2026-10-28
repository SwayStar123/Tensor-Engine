/- Deterministic steps of the normalised-stream transport argument (`NORMALIZED_STREAM_TRANSPORT`,
   `docs/research/hdepth_one_step.md`): the perturbation expansion of a trained product of tangent maps
   ("Perturbation reduction and executable probe") and the summation by parts of the frame-rotation term
   ("Trained weighted-insertion lemma"). Stated in any (normed) ring: matrices with an operator norm and bounded
   operators on a normed space are instances. -/
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Group.Finset.Powerset

open Finset

namespace TensorEngine.StreamTransport

variable {R : Type*}

/-- `seg A l k = A (l+k-1) * ... * A l`: the ordered product of the `k` factors from index `l` (block `l` acts
first); `seg A l 0 = 1` is the empty product. -/
def seg [Monoid R] (A : ℕ → R) (l : ℕ) : ℕ → R
  | 0 => 1
  | k + 1 => A (l + k) * seg A l k

section Monoid

variable [Monoid R]

@[simp] lemma seg_zero (A : ℕ → R) (l : ℕ) : seg A l 0 = 1 := rfl

lemma seg_succ (A : ℕ → R) (l k : ℕ) : seg A l (k + 1) = A (l + k) * seg A l k := rfl

lemma seg_congr {A B : ℕ → R} {l k : ℕ} (h : ∀ i < k, A (l + i) = B (l + i)) : seg A l k = seg B l k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [seg_succ, seg_succ, h k (Nat.lt_succ_self k), ih fun i hi => h i (Nat.lt_succ_of_lt hi)]

/-- Splitting a segment: the later `b` factors after the first `a`. -/
lemma seg_add (A : ℕ → R) (l a b : ℕ) : seg A l (a + b) = seg A (l + a) b * seg A l a := by
  induction b with
  | zero => simp
  | succ b ih => rw [← add_assoc, seg_succ, ih, seg_succ, ← mul_assoc, add_assoc l a b]

lemma seg_shift (A : ℕ → R) (l a k : ℕ) : seg (fun j => A (l + j)) a k = seg A (l + a) k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [seg_succ, seg_succ, ih, add_assoc]

end Monoid

/-- Factor `j` of the insertion term for the set `S`: the perturbation `E j` if `j ∈ S`, else `A j`. -/
def pick (A E : ℕ → R) (S : Finset ℕ) (j : ℕ) : R := if j ∈ S then E j else A j

/-- **Insertion expansion.** The trained product `Π_j (A_j + E_j)` (`j < L`, ordered) is the sum, over the sets `S` of
positions where the perturbation is selected, of the ordered products with `E_j` at `S` and `A_j` elsewhere.
Verifies the expansion step of "Perturbation reduction" (`NORMALIZED_STREAM_TRANSPORT`). -/
theorem seg_add_eq_sum_powerset [Ring R] (A E : ℕ → R) (L : ℕ) :
    seg (A + E) 0 L = ∑ S ∈ (range L).powerset, seg (pick A E S) 0 L := by
  induction L with
  | zero => simp
  | succ L ih =>
    have hL : L ∉ range L := notMem_range_self
    rw [range_add_one, sum_powerset_insert hL, seg_succ, ih, Pi.add_apply, add_mul, mul_sum, mul_sum]
    congr 1
    · refine sum_congr rfl fun S hS => ?_
      have : L ∉ S := fun h => hL (mem_powerset.1 hS h)
      simp [seg_succ, pick, this]
    · refine sum_congr rfl fun S hS => ?_
      have hS' : L ∉ S := fun h => hL (mem_powerset.1 hS h)
      rw [seg_succ, zero_add, show pick A E (insert L S) L = E L by simp [pick]]
      congr 1
      refine seg_congr fun i hi => ?_
      have : i ≠ L := by omega
      simp [pick, this]

section Normed

variable [NormedRing R]

private lemma bound_nonneg {A : ℕ → R} {L : ℕ} {K : ℝ} (hK : ∀ l k, l + k ≤ L → ‖seg A l k‖ ≤ K) : 0 ≤ K :=
  (norm_nonneg _).trans (hK 0 0 (Nat.zero_le L))

/-- One insertion term with `r = |S|` selections is at most `K^(r+1) Π_(j ∈ S) ||E_j||`, when every contiguous product
of the `A_j` (including the empty one) has norm at most `K`: the term is `r + 1` such products interleaved with the
selected `E_j`. The per-term bound of "Perturbation reduction" (`NORMALIZED_STREAM_TRANSPORT`). -/
theorem norm_seg_pick_le {A E : ℕ → R} {L : ℕ} {K : ℝ} (hK : ∀ l k, l + k ≤ L → ‖seg A l k‖ ≤ K)
    {S : Finset ℕ} (hS : S ⊆ range L) : ‖seg (pick A E S) 0 L‖ ≤ K ^ (S.card + 1) * ∏ j ∈ S, ‖E j‖ := by
  have hK0 := bound_nonneg hK
  -- with a trailing block of `k` unselected factors after position `m`
  have key : ∀ m k, m + k ≤ L → ‖seg A m k * seg (pick A E S) 0 m‖ ≤
      K ^ ((S ∩ range m).card + 1) * ∏ j ∈ S ∩ range m, ‖E j‖ := by
    intro m
    induction m with
    | zero => exact fun k hk => by simpa using hK 0 k hk
    | succ m ih =>
      intro k hk
      rw [seg_succ, zero_add, range_add_one]
      by_cases hm : m ∈ S
      · rw [inter_insert_of_mem hm, card_insert_of_notMem (by simp), prod_insert (by simp), pick,
          ite_eq_left_of_eq_true _ _ (eq_true hm), ← mul_assoc, ← mul_assoc]
        calc ‖seg A (m + 1) k * E m * seg (pick A E S) 0 m‖
            ≤ ‖seg A (m + 1) k‖ * ‖E m‖ * ‖seg (pick A E S) 0 m‖ :=
              (norm_mul_le _ _).trans (mul_le_mul_of_nonneg_right (norm_mul_le _ _) (norm_nonneg _))
          _ ≤ K * ‖E m‖ * (K ^ ((S ∩ range m).card + 1) * ∏ j ∈ S ∩ range m, ‖E j‖) := by
              gcongr
              · exact hK _ _ hk
              · simpa using ih 0 (by omega)
          _ = _ := by ring
      · rw [inter_insert_of_notMem hm, pick, ite_eq_right_of_eq_false _ _ (eq_false hm), ← mul_assoc]
        have : seg A (m + 1) k * A m = seg A m (k + 1) := by
          rw [add_comm k, seg_add, add_comm m 1]
          simp [seg_succ]
        rw [this]
        exact ih (k + 1) (by omega)
  simpa [inter_eq_left.2 hS] using key L 0 (by omega)

/-- The coherent bound `K^(r+1) e_r(||E||)` on `B_r`, the norm of the `r`-insertion part (all ordered terms with
exactly `r` selections); `e_r` is the elementary symmetric polynomial of the `||E_j||`, `j < L`
("Perturbation reduction", `NORMALIZED_STREAM_TRANSPORT`). -/
theorem norm_insertion_part_le {A E : ℕ → R} {L : ℕ} {K : ℝ} (hK : ∀ l k, l + k ≤ L → ‖seg A l k‖ ≤ K) (r : ℕ) :
    ‖∑ S ∈ (range L).powersetCard r, seg (pick A E S) 0 L‖ ≤
      K ^ (r + 1) * ∑ S ∈ (range L).powersetCard r, ∏ j ∈ S, ‖E j‖ := by
  rw [mul_sum]
  refine (norm_sum_le _ _).trans (sum_le_sum fun S hS => ?_)
  obtain ⟨hsub, hcard⟩ := mem_powersetCard.1 hS
  simpa [hcard] using norm_seg_pick_le hK hsub (E := E)

/-- **Insertion-part bound.** `||Π_j (A_j + E_j)|| <= K + Σ_(r >= 1) B_r`, `B_r` the norm of the `r`-insertion part:
the incoherent route of "Perturbation reduction" (`NORMALIZED_STREAM_TRANSPORT`), which the measured `B_r` feed. -/
theorem norm_seg_add_le_insertion_parts {A E : ℕ → R} {L : ℕ} {K : ℝ}
    (hK : ∀ l k, l + k ≤ L → ‖seg A l k‖ ≤ K) :
    ‖seg (A + E) 0 L‖ ≤ K + ∑ r ∈ range L, ‖∑ S ∈ (range L).powersetCard (r + 1), seg (pick A E S) 0 L‖ := by
  have hcard : ∑ S ∈ (range L).powerset, seg (pick A E S) 0 L =
      ∑ r ∈ range (L + 1), ∑ S ∈ (range L).powersetCard r, seg (pick A E S) 0 L := by
    rw [← sum_fiberwise_of_maps_to (g := card) (t := range (L + 1)) fun S hS => by
      simpa [Nat.lt_succ_iff] using card_le_card (mem_powerset.1 hS)]
    exact sum_congr rfl fun r _ => by rw [powersetCard_eq_filter]
  rw [seg_add_eq_sum_powerset, hcard, sum_range_succ', powersetCard_zero, sum_singleton, add_comm]
  refine (norm_add_le _ _).trans (add_le_add ?_ (norm_sum_le _ _))
  rw [show pick A E ∅ = A from funext fun j => by simp [pick]]
  exact hK 0 L (by omega)

/-- **Perturbation bound.** If every contiguous product of the `A_j`, `j < L`, including the empty one, has norm at most
`K`, then `||Π_j (A_j + E_j)|| <= K Π_j (1 + K ||E_j||)`. The coherent bound of "Perturbation reduction"
(`NORMALIZED_STREAM_TRANSPORT`): `A_j` the initial tangent maps, `E_j` their trained perturbations. -/
theorem norm_seg_add_le {A E : ℕ → R} {L : ℕ} {K : ℝ} (hK : ∀ l k, l + k ≤ L → ‖seg A l k‖ ≤ K) :
    ‖seg (A + E) 0 L‖ ≤ K * ∏ j ∈ range L, (1 + K * ‖E j‖) := by
  rw [seg_add_eq_sum_powerset]
  calc ‖∑ S ∈ (range L).powerset, seg (pick A E S) 0 L‖
      ≤ ∑ S ∈ (range L).powerset, K ^ (S.card + 1) * ∏ j ∈ S, ‖E j‖ :=
        (norm_sum_le _ _).trans (sum_le_sum fun S hS => norm_seg_pick_le hK (mem_powerset.1 hS))
    _ = K * ∏ j ∈ range L, (K * ‖E j‖ + 1) := by
        rw [prod_add, mul_sum]
        refine sum_congr rfl fun S _ => ?_
        rw [prod_const_one, mul_one, prod_mul_distrib, prod_const]
        ring
    _ = _ := by simp_rw [add_comm (K * _) 1]

/-- The exponential form `||Π_j (A_j + E_j)|| <= K exp(K Σ_j ||E_j||)`: the coherent route needs
`Σ_j ||E_j|| = O(1)`. -/
theorem norm_seg_add_le_exp {A E : ℕ → R} {L : ℕ} {K : ℝ} (hK : ∀ l k, l + k ≤ L → ‖seg A l k‖ ≤ K) :
    ‖seg (A + E) 0 L‖ ≤ K * Real.exp (K * ∑ j ∈ range L, ‖E j‖) := by
  have hK0 := bound_nonneg hK
  refine (norm_seg_add_le hK).trans (mul_le_mul_of_nonneg_left ?_ hK0)
  rw [mul_sum, Real.exp_sum]
  exact prod_le_prod₀ (fun j _ => by positivity) fun j _ => by
    linarith [Real.add_one_le_exp (K * ‖E j‖)]

/-- Every trained interval product `T'_(m<-l)`, `l <= m <= L`, obeys the same bound over its own factors: the form in
which `NORMALIZED_STREAM_TRANSPORT` takes the supremum over `l < m`. -/
theorem norm_seg_add_interval_le {A E : ℕ → R} {L : ℕ} {K : ℝ} (hK : ∀ l k, l + k ≤ L → ‖seg A l k‖ ≤ K)
    {l m : ℕ} (hlm : l ≤ m) (hm : m ≤ L) :
    ‖seg (A + E) l (m - l)‖ ≤ K * ∏ j ∈ Ico l m, (1 + K * ‖E j‖) := by
  have h := norm_seg_add_le (A := fun j => A (l + j)) (E := fun j => E (l + j)) (L := m - l)
    fun a k hak => by rw [seg_shift]; exact hK _ _ (by omega)
  rw [prod_Ico_eq_prod_range]
  rwa [show (fun j => A (l + j)) + (fun j => E (l + j)) = fun j => (A + E) (l + j) from rfl, seg_shift,
    add_zero] at h

end Normed

/-- **Summation by parts of the frame-rotation term.** For `L = n + 1` blocks with suffix products
`A_(>j) = A_n ... A_(j+1)`, prefix products `A_(<j) = A_(j-1) ... A_0` and `D_j = A_j - 1`,
`Σ_(j<L) A_(>j)(Ω_j - Ω_(j+1))A_(<j) = A_(>0) Ω_0 - Ω_L A_(<L-1)
  - Σ_(j<L-1) A_(>j+1)(D_(j+1) Ω_(j+1) - Ω_(j+1) D_j) A_(<j)`.
The identity used for `T_j` in "Trained weighted-insertion lemma" (`NORMALIZED_STREAM_TRANSPORT`): the rotation
increments telescope into two boundary terms and commutator terms with the block increments `D_j`. -/
theorem rotation_summation_by_parts [Ring R] (A Ω : ℕ → R) (n : ℕ) :
    ∑ j ∈ range (n + 1), seg A (j + 1) (n - j) * (Ω j - Ω (j + 1)) * seg A 0 j =
      seg A 1 n * Ω 0 - Ω (n + 1) * seg A 0 n -
        ∑ j ∈ range n, seg A (j + 2) (n - 1 - j) *
          ((A (j + 1) - 1) * Ω (j + 1) - Ω (j + 1) * (A j - 1)) * seg A 0 j := by
  -- the term carrying `Ω_(j+1)` at `j < n` is the next `Ω`-term plus a commutator term
  have step : ∀ j ∈ range n, seg A (j + 1) (n - j) * Ω (j + 1) * seg A 0 j =
      seg A (j + 1 + 1) (n - (j + 1)) * Ω (j + 1) * seg A 0 (j + 1) +
        seg A (j + 2) (n - 1 - j) * ((A (j + 1) - 1) * Ω (j + 1) - Ω (j + 1) * (A j - 1)) * seg A 0 j := by
    intro j hj
    obtain ⟨k, rfl⟩ : ∃ k, n = j + 1 + k := ⟨n - (j + 1), by simp at hj; omega⟩
    rw [show j + 1 + k - j = 1 + k by omega, show j + 1 + k - (j + 1) = k by omega,
      show j + 1 + k - 1 - j = k by omega, seg_add, seg_succ A 0 j, show j + 2 = j + 1 + 1 by rfl]
    simp only [seg_succ, seg_zero, add_zero, zero_add, mul_one]
    noncomm_ring
  rw [sum_congr rfl fun j _ => by rw [mul_sub, sub_mul], sum_sub_distrib,
    sum_range_succ (fun j => seg A (j + 1) (n - j) * Ω (j + 1) * seg A 0 j), sum_congr rfl step, sum_add_distrib,
    sum_range_succ' (fun j => seg A (j + 1) (n - j) * Ω j * seg A 0 j)]
  simp only [Nat.sub_self, Nat.sub_zero, seg_zero, mul_one, one_mul, zero_add]
  set s₁ := ∑ j ∈ range n, seg A (j + 1 + 1) (n - (j + 1)) * Ω (j + 1) * seg A 0 (j + 1)
  set s₂ := ∑ j ∈ range n, seg A (j + 2) (n - 1 - j) * ((A (j + 1) - 1) * Ω (j + 1) - Ω (j + 1) * (A j - 1)) *
    seg A 0 j
  abel

end TensorEngine.StreamTransport
